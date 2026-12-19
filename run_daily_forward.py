"""XTONY QUANT MAX V9.8.2 — P0-05: Real End-to-End Local Daily Forward Pipeline.

Never modifies historical ForwardArchive rows or promotes champions (champion_promoted=0).
Loads real frozen `.joblib`/`.json` artifacts from `models/v982_frozen/`, verifies full
64-char SHA-256 digests (fails hard on tamper), generates outcome-free predictions via
`v982_prediction_api.predict_universe()`, and performs idempotent settlement strictly
separating:
  - TRUE_FORWARD_PRE_OPEN
  - BACKFILLED_HISTORICAL
  - SYNTHETIC_TEST
  - PENDING_OUTCOME / SETTLED
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import warnings
from datetime import date, datetime, timezone
from market_rules import TZ, completed_session, next_session, is_calendar_verified
import math
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output" / "xtony"
FROZEN_DIR = ROOT / "models" / "v982_frozen"
MANIFEST_PATH = FROZEN_DIR / "manifest.json"
REGISTRY_DB = DATA_DIR / "v979_challenger_registry.sqlite"
MARKET_DB = DATA_DIR / "market.sqlite"
FORWARD_DB = DATA_DIR / "v982_forward_pipeline.sqlite"
LOG_PATH = OUT_DIR / "daily_forward_runner_log.jsonl"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _init_forward_db(db_path: Path = FORWARD_DB) -> sqlite3.Connection:
    con = sqlite3.connect(db_path)
    con.execute(
        """CREATE TABLE IF NOT EXISTS forward_predictions (
            run_id TEXT NOT NULL,
            signal_day TEXT NOT NULL,
            artifact_id TEXT NOT NULL,
            artifact_sha256 TEXT NOT NULL,
            symbol TEXT NOT NULL,
            score REAL NOT NULL,
            rank_pct REAL NOT NULL,
            record_type TEXT NOT NULL,
            settlement_status TEXT NOT NULL,
            created_at_utc TEXT NOT NULL,
            UNIQUE(signal_day, artifact_id, symbol, record_type)
        )"""
    )
    con.execute(
        """CREATE TABLE IF NOT EXISTS forward_settlements (
            signal_day TEXT NOT NULL,
            settle_day TEXT NOT NULL,
            artifact_id TEXT NOT NULL,
            symbol TEXT NOT NULL,
            record_type TEXT NOT NULL,
            gross_ret REAL NOT NULL,
            net_ret_25bps REAL NOT NULL,
            settled_at_utc TEXT NOT NULL,
            UNIQUE(signal_day, artifact_id, symbol, record_type)
        )"""
    )
    con.commit()
    return con


def _append_log(event: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def verify_frozen_manifest(manifest_path: Path = MANIFEST_PATH) -> dict:
    """Loads manifest and verifies full 64-char SHA-256 of EVERY frozen artifact."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing frozen manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("artifacts", [])
    if (not entries or len(entries) != manifest.get("frozen_artifacts_count")
            or len({e["artifact_id"] for e in entries}) != len(entries)
            or manifest.get("champion_promoted") != 0):
        raise ValueError("Invalid frozen manifest")
    for ent in entries:
        rel = ent["relative_path"]
        exp = ent["sha256_64"]
        if len(exp) != 64:
            raise ValueError(f"Artifact {ent['artifact_id']} hash is not 64-char SHA-256")
        fpath = ROOT / rel
        if not fpath.resolve().is_relative_to(FROZEN_DIR.resolve()):
            raise ValueError("Artifact outside the frozen model directory")
        if not fpath.exists():
            raise FileNotFoundError(f"Frozen artifact missing: {rel}")
        actual = _sha256_file(fpath)
        if actual != exp:
            raise RuntimeError(
                f"TAMPER DETECTED for {ent['artifact_id']}: expected {exp}, got {actual}"
            )
    return manifest


def live_guard(signal_day, now, coverage):
    local = now.astimezone(TZ)
    if not is_calendar_verified(local.date()):
        raise ValueError("Unverified exchange calendar")
    if (next_session(date.fromisoformat(signal_day)) != local.date().isoformat()
            or local.hour >= 10 or completed_session(local) != signal_day):
        raise ValueError("Not the pre-open window for this signal")
    if coverage < 0.90:
        raise ValueError("Insufficient close coverage for live inference")


def day_coverage(con, day):
    universe = set(json.loads((ROOT/"universe_all.json").read_text())["symbols"])
    present = {r[0] for r in con.execute(
        "SELECT symbol FROM bars WHERE day=? AND open>0 AND close>0 AND high>=low", (day,))}
    if not universe or "XU100.IS" not in present:
        return 0.0
    return len(universe & present) / len(universe)


def cmd_status() -> int:
    market_ok = MARKET_DB.exists()
    reg_ok = REGISTRY_DB.exists()
    latest_day = None
    coverage = 0.0
    n_bars = 0
    n_dq = 0
    n_challengers = 0
    n_frozen_v982 = 0
    manifest_ok = False
    if market_ok:
        con = sqlite3.connect(MARKET_DB)
        try:
            latest_day = con.execute("SELECT MAX(day) FROM bars").fetchone()[0]
            coverage = day_coverage(con, latest_day)
            n_bars = con.execute("SELECT COUNT(*) FROM bars").fetchone()[0]
            n_dq = con.execute("SELECT COUNT(*) FROM data_quality").fetchone()[0]
        finally:
            con.close()
    if reg_ok:
        con = sqlite3.connect(REGISTRY_DB)
        try:
            n_challengers = con.execute(
                "SELECT COUNT(*) FROM challenger_registry WHERE champion_promoted = 0"
            ).fetchone()[0]
        finally:
            con.close()
    try:
        m = verify_frozen_manifest()
        n_frozen_v982 = len(m.get("artifacts", []))
        manifest_ok = True
    except Exception:
        manifest_ok = False

    status = {
        "utc": _utc_now(),
        "mode": "status",
        "market_db_exists": market_ok,
        "market_latest_day": latest_day,
        "close_coverage": coverage,
        "coverage_ok": coverage >= 0.90,
        "bars_count": n_bars,
        "data_quality_count": n_dq,
        "parity_ok": (n_bars == n_dq) and market_ok,
        "challenger_registry_exists": reg_ok,
        "legacy_registry_records_unpromoted": n_challengers,
        "v982_frozen_manifest_ok": manifest_ok,
        "v982_frozen_artifacts_verified": n_frozen_v982,
        "external_scheduler_active": False,
        "champion_promoted": 0,
    }
    print(json.dumps(status, indent=2, ensure_ascii=False))
    return 0 if (status["parity_ok"] and manifest_ok) else 1


def cmd_preopen_run(record_type: str = "BACKFILLED_HISTORICAL", db_path: Path = FORWARD_DB) -> int:
    """Runs real outcome-free inference using verified frozen V9.8.2 artifacts."""
    import joblib
    import v960_alpha_ml_and_perf as v60
    from v968_core_and_research import build_prediction_matrix
    from v970_daily_divergence_and_indicators import compute_extra_indicators
    from v982_prediction_api import predict_universe

    if record_type not in ("TRUE_FORWARD_PRE_OPEN", "BACKFILLED_HISTORICAL", "SYNTHETIC_TEST"):
        raise ValueError(f"Invalid record_type: {record_type}")

    manifest = verify_frozen_manifest()
    ts_utc = _utc_now()
    if record_type == "TRUE_FORWARD_PRE_OPEN":
        import sklearn
        with sqlite3.connect(f"file:{MARKET_DB}?mode=ro", uri=True) as db:
            expected = db.execute("SELECT MAX(day) FROM bars").fetchone()[0]
            coverage = day_coverage(db, expected)
        live_guard(expected, datetime.now(timezone.utc), coverage)
        for e in manifest["artifacts"]:
            if e["kind"].startswith("ml_") and e["dependencies"]["scikit_learn"] != sklearn.__version__:
                raise ValueError("Frozen model scikit-learn mismatch")
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    base_feats, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    extra_feats = compute_extra_indicators(O, H, L, C, V)
    all_feats = {**base_feats, **extra_feats}

    last_idx = int(len(dates_idx) - 1)
    signal_day = dates_idx[last_idx].strftime("%Y-%m-%d")
    run_id = hashlib.sha256(f"{signal_day}|{record_type}|v982".encode("utf-8")).hexdigest()[:16]

    if record_type == "TRUE_FORWARD_PRE_OPEN":
        if signal_day != expected or not liq_mask[last_idx].any():
            raise ValueError("Market changed or no eligible live signals")
    con = _init_forward_db(db_path)
    inserted = 0
    per_model = {}

    for ent in manifest["artifacts"]:
        if not ent["kind"].startswith("ml_"):
            continue
        aid = ent["artifact_id"]
        sha64 = ent["sha256_64"]
        schema = ent["feature_schema"]
        sub_dict = {fn: all_feats[fn] for fn in schema}
        X_day, t_day, s_day = build_prediction_matrix(sub_dict, liq_mask, np.array([last_idx]))
        if len(t_day) == 0:
            per_model[aid] = 0
            continue
        model = joblib.load(ROOT / ent["relative_path"])
        is_clf = ent["kind"] == "ml_classifier"
        pf = predict_universe(model, X_day, t_day, s_day, ts_utc, mode=record_type, is_classifier=is_clf)

        rows = [
            (run_id, signal_day, aid, sha64, syms[int(si)], float(sc), float(rk), record_type, "PENDING_OUTCOME", ts_utc)
            for si, sc, rk in zip(pf.s_idx, pf.score, pf.rank_pct)
        ]
        before = con.total_changes
        con.executemany(
            """INSERT OR IGNORE INTO forward_predictions
               (run_id, signal_day, artifact_id, artifact_sha256, symbol, score, rank_pct, record_type, settlement_status, created_at_utc)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            rows,
        )
        added = con.total_changes - before
        inserted += added
        per_model[aid] = added

    if record_type == "TRUE_FORWARD_PRE_OPEN":
        try:
            finished = datetime.now(timezone.utc)
            live_guard(signal_day, finished, coverage)
            ts_utc = finished.strftime("%Y-%m-%dT%H:%M:%SZ")
            if inserted:
                expected_rows = sum(e["kind"].startswith("ml_") for e in manifest["artifacts"]) * int(liq_mask[last_idx].sum())
                if inserted != expected_rows:
                    raise ValueError("Refusing to mix live snapshots")
                con.execute("UPDATE forward_predictions SET created_at_utc=? WHERE run_id=?", (ts_utc,run_id))
        except Exception:
            con.rollback()
            con.close()
            raise
    con.commit()
    con.close()

    evt = {
        "utc": ts_utc,
        "mode": "preopen-run",
        "record_type": record_type,
        "signal_day": signal_day,
        "run_id": run_id,
        "rows_inserted": inserted,
        "per_model_inserted": per_model,
        "champion_promoted": 0,
    }
    _append_log(evt)
    print(json.dumps(evt, indent=2, ensure_ascii=False))
    return 0


def cmd_settle_run(db_path: Path = FORWARD_DB) -> int:
    """Idempotently settles PENDING_OUTCOME rows whose next trading day bar exists."""
    con = _init_forward_db(db_path)
    pending = con.execute(
        """SELECT signal_day, artifact_id, symbol, record_type
           FROM forward_predictions
           WHERE settlement_status = 'PENDING_OUTCOME'"""
    ).fetchall()
    if not pending:
        con.close()
        evt = {"utc": _utc_now(), "mode": "settle-run", "pending_checked": 0, "newly_settled": 0}
        print(json.dumps(evt, indent=2, ensure_ascii=False))
        return 0

    mcon = sqlite3.connect(f"file:{MARKET_DB}?mode=ro", uri=True)
    last_complete = completed_session(datetime.now(timezone.utc))
    ts_utc = _utc_now()
    newly_settled = 0
    for sig_day, aid, sym, rtype in pending:
        target = next_session(date.fromisoformat(sig_day))
        if target > last_complete:
            continue
        nxt = mcon.execute(
            "SELECT day, open, close FROM bars WHERE symbol = ? AND day = ?",
            (sym, target),
        ).fetchone()
        if not nxt or not all(isinstance(x, (float, int)) and math.isfinite(x) and x > 0 for x in nxt[1:]):
            continue
        sday, op, cl = str(nxt[0]), float(nxt[1]), float(nxt[2])
        gross = (cl / op) - 1.0
        net = gross - 0.0025
        before = con.total_changes
        con.execute(
            """INSERT OR IGNORE INTO forward_settlements
               (signal_day, settle_day, artifact_id, symbol, record_type, gross_ret, net_ret_25bps, settled_at_utc)
               VALUES (?,?,?,?,?,?,?,?)""",
            (sig_day, sday, aid, sym, rtype, gross, net, ts_utc),
        )
        if con.total_changes > before:
            newly_settled += 1
        con.execute(
            """UPDATE forward_predictions SET settlement_status = 'SETTLED'
               WHERE signal_day = ? AND artifact_id = ? AND symbol = ? AND record_type = ?""",
            (sig_day, aid, sym, rtype),
        )
    mcon.close()
    con.commit()
    con.close()

    evt = {
        "utc": ts_utc,
        "mode": "settle-run",
        "pending_checked": len(pending),
        "newly_settled": newly_settled,
        "champion_promoted": 0,
    }
    _append_log(evt)
    print(json.dumps(evt, indent=2, ensure_ascii=False))
    return 0


def cmd_preopen_legacy(dry_run: bool = True) -> int:
    if not REGISTRY_DB.exists() or not MARKET_DB.exists():
        print("ERROR: missing market.sqlite or v979_challenger_registry.sqlite", file=sys.stderr)
        return 1
    manifest = verify_frozen_manifest()
    payload = json.dumps({"utc": _utc_now(), "n_frozen": len(manifest["artifacts"])}, sort_keys=True)
    snap_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    evt = {
        "utc": _utc_now(),
        "mode": "preopen",
        "dry_run": dry_run,
        "n_frozen_verified": len(manifest["artifacts"]),
        "snapshot_sha256": snap_hash,
        "champion_promoted": 0,
    }
    if not dry_run:
        _append_log(evt)
    print(json.dumps(evt, indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="XTONY V9.8.2 daily forward pipeline")
    ap.add_argument("--mode", choices=["status", "preopen", "preopen-run", "settle-run"], default="status")
    ap.add_argument("--record-type", choices=["TRUE_FORWARD_PRE_OPEN", "BACKFILLED_HISTORICAL", "SYNTHETIC_TEST"], default="BACKFILLED_HISTORICAL")
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()
    if args.mode == "status":
        return cmd_status()
    if args.mode == "preopen":
        return cmd_preopen_legacy(dry_run=not args.live)
    if args.mode == "preopen-run":
        return cmd_preopen_run(record_type=args.record_type)
    return cmd_settle_run()


if __name__ == "__main__":
    raise SystemExit(main())
