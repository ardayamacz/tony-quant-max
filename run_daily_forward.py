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
from contextlib import closing
from market_rules import FROZEN_982, PRODUCTION, net_return
from datetime import date, datetime, timezone
from market_rules import TZ, completed_session, next_session, is_calendar_verified
import math
from pathlib import Path

import numpy as np
import pandas as pd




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
    con = sqlite3.connect(db_path, timeout=10)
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
    # Separate production-style comparison. The historical 25 bp label is immutable.
    con.execute("""CREATE TABLE IF NOT EXISTS settlement_costs (
        signal_day TEXT, artifact_id TEXT, symbol TEXT, record_type TEXT, cost_version TEXT,
        side_bps REAL NOT NULL, net_return REAL NOT NULL,
        PRIMARY KEY(signal_day, artifact_id, symbol, record_type, cost_version))""")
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
    if _sha256_file(manifest_path) != "bdafe6a3427de93eb99d2900386a104023c2495c2c5e30909ebf89fbba44139a":
        raise RuntimeError("Unreviewed frozen release or feature schema")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("artifacts", [])
    if (not entries or len(entries) != manifest.get("frozen_artifacts_count")
            or len({e["artifact_id"] for e in entries}) != len(entries)
            or manifest.get("champion_promoted") != 0):
        raise ValueError("Invalid frozen manifest")
    for ent in entries:
        if ent.get("champion_promoted") != 0:
            raise ValueError("Promotion disabled")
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
        "SELECT symbol FROM bars WHERE day=? AND low>0 AND open BETWEEN low AND high AND close BETWEEN low AND high AND source NOT LIKE '%SYNTHETIC%' AND (volume>0 OR symbol='XU100.IS')", (day,))}
    if not universe or "XU100.IS" not in present:
        return 0.0
    return len(universe & present) / len(universe)


def load_model(entry):
    import joblib
    import sklearn
    schema = entry["feature_schema"]
    versions = {"numpy":np.__version__, "pandas":pd.__version__,
                "joblib":joblib.__version__, "scikit_learn":sklearn.__version__}
    if any(entry["dependencies"][k] != v for k,v in versions.items()):
        raise ValueError("Incompatible frozen model environment")
    if len(schema) != entry["n_features"] or len(set(schema)) != len(schema):
        raise ValueError("Invalid feature schema")
    # Verify exactly the bytes to be deserialized, even on concurrent file replacement.
    from io import BytesIO
    payload = (ROOT / entry["relative_path"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != entry["sha256_64"]:
        raise RuntimeError("Model content changed")
    model = joblib.load(BytesIO(payload))
    if model.n_features_in_ != len(schema):
        raise ValueError("Feature count mismatch")
    if entry["kind"] == "ml_classifier" and list(model.classes_) != [0, 1]:
        raise ValueError("Class order mismatch")
    return model


def inspect_market(path):
    info = {"market_db_exists":path.is_file(), "market_latest_day":None,
            "bars_count":0, "data_quality_count":None, "close_coverage":0.,
            "parity_ok":False, "coverage_ok":False, "errors":[]}
    try:
        with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            missing = {"bars","data_quality","corporate_actions"} - tables
            info["errors"].extend("missing table: "+k for k in sorted(missing))
            if "bars" in tables:
                last, n = db.execute("SELECT MAX(day), COUNT(*) FROM bars").fetchone()
                cov = day_coverage(db, last)
                info.update(market_latest_day=last, bars_count=n, close_coverage=cov, coverage_ok=cov>=.90)
                if "data_quality" in tables:
                    count = db.execute("SELECT COUNT(*) FROM data_quality").fetchone()[0]
                    parity = n > 0 and count == n and not db.execute(
                        """SELECT 1 FROM bars b LEFT JOIN data_quality q USING(symbol,day)
                           WHERE q.day IS NULL LIMIT 1""").fetchone()
                    info.update(data_quality_count=count, parity_ok=parity)
    except (sqlite3.Error, OSError, ValueError) as e:
        info["errors"].append(str(e))
    return info


def cmd_status() -> int:
    status = inspect_market(MARKET_DB)
    status.update(utc=_utc_now(), mode="status", champion_promoted=0,
                  external_scheduler_active=False, v982_frozen_manifest_ok=False,
                  v982_frozen_artifacts_verified=0, challenger_registry_exists=REGISTRY_DB.is_file())
    try:
        entries = verify_frozen_manifest()["artifacts"]
        status.update(v982_frozen_manifest_ok=True, v982_frozen_artifacts_verified=len(entries))
        if REGISTRY_DB.is_file():
            with closing(sqlite3.connect(REGISTRY_DB.resolve().as_uri()+"?mode=ro", uri=True)) as db:
                status["legacy_registry_records_unpromoted"] = db.execute(
                    "SELECT COUNT(*) FROM challenger_registry WHERE champion_promoted=0").fetchone()[0]
        for entry in entries:
            if entry["kind"].startswith("ml_"):
                load_model(entry)
    except (ImportError, RuntimeError, ValueError, OSError, sqlite3.Error) as e:
        status["errors"].append(str(e))
    status["fresh"] = status["market_latest_day"] == completed_session(datetime.now(timezone.utc))
    status["ready"] = all(status[k] for k in ("fresh","parity_ok","coverage_ok",
                                             "v982_frozen_manifest_ok")) and not status["errors"]
    print(json.dumps(status, indent=2, ensure_ascii=False))
    return 0 if status["ready"] else 1


def cmd_preopen_run(record_type: str = "BACKFILLED_HISTORICAL", db_path: Path = FORWARD_DB) -> int:
    """Runs real outcome-free inference using verified frozen V9.8.2 artifacts."""
    import v960_alpha_ml_and_perf as v60
    from v968_core_and_research import build_prediction_matrix
    from v970_daily_divergence_and_indicators import compute_extra_indicators
    from v982_prediction_api import predict_universe

    if record_type not in ("TRUE_FORWARD_PRE_OPEN", "BACKFILLED_HISTORICAL", "SYNTHETIC_TEST"):
        raise ValueError(f"Invalid record_type: {record_type}")

    manifest = verify_frozen_manifest()
    ts_utc = _utc_now()
    market = inspect_market(MARKET_DB)
    if market["errors"] or not market["parity_ok"]:
        raise ValueError("Forward data unavailable: " + str(market["errors"] or "quality parity"))
    expected, coverage = market["market_latest_day"], market["close_coverage"]
    if record_type == "TRUE_FORWARD_PRE_OPEN":
        live_guard(expected, datetime.now(timezone.utc), coverage)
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
    snapshot = []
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
            raise ValueError("No eligible predictions")
        model = load_model(ent)
        is_clf = ent["kind"] == "ml_classifier"
        pf = predict_universe(model, X_day, t_day, s_day, ts_utc, mode=record_type, is_classifier=is_clf)

        rows = [
            (run_id, signal_day, aid, sha64, syms[int(si)], float(sc), float(rk), record_type, "PENDING_OUTCOME", ts_utc)
            for si, sc, rk in zip(pf.s_idx, pf.score, pf.rank_pct)
        ]
        snapshot.extend(rows)
        per_model[aid] = len(rows)

    if not snapshot:
        raise ValueError("Empty model snapshot")
    with closing(_init_forward_db(db_path)) as con, con:
        con.execute("BEGIN IMMEDIATE")
        prior = con.execute("""SELECT artifact_id,artifact_sha256,symbol,score,rank_pct
            FROM forward_predictions WHERE signal_day=? AND record_type=?""",
            (signal_day,record_type)).fetchall()
        if prior:
            if sorted(prior) != sorted(r[2:7] for r in snapshot):
                raise ValueError("Conflicting frozen snapshot")
            inserted = 0
            per_model = dict.fromkeys(per_model, 0)
        else:
            con.executemany("""INSERT INTO forward_predictions
                (run_id,signal_day,artifact_id,artifact_sha256,symbol,score,rank_pct,
                 record_type,settlement_status,created_at_utc) VALUES (?,?,?,?,?,?,?,?,?,?)""", snapshot)
            inserted = len(snapshot)
            if record_type == "TRUE_FORWARD_PRE_OPEN":
                finished = datetime.now(timezone.utc)
                live_guard(signal_day, finished, coverage)
                ts_utc = finished.strftime("%Y-%m-%dT%H:%M:%SZ")
                con.execute("UPDATE forward_predictions SET created_at_utc=? WHERE run_id=?", (ts_utc,run_id))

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
    with closing(_init_forward_db(db_path)) as con, con:
        con.execute("BEGIN IMMEDIATE")
        with closing(sqlite3.connect(MARKET_DB.resolve().as_uri()+"?mode=ro", uri=True)) as mcon:
            mcon.execute("BEGIN")
            evt = _settle(con, mcon)
    _append_log(evt)
    print(json.dumps(evt, indent=2, ensure_ascii=False))
    return 0


def _settle(con, mcon):
    fields = {r[1] for r in mcon.execute("PRAGMA table_info(bars)")}
    if not {"symbol","day","open","close"} <= fields:
        raise ValueError("Missing bars or settlement columns")
    pending = con.execute(
        """SELECT signal_day, artifact_id, symbol, record_type
           FROM forward_predictions
           WHERE settlement_status = 'PENDING_OUTCOME'"""
    ).fetchall()
    last_complete = completed_session(datetime.now(timezone.utc))
    ts_utc = _utc_now()
    newly_settled = 0
    for sig_day, aid, sym, rtype in pending:
        target = next_session(date.fromisoformat(sig_day))
        if target > last_complete:
            continue
        if rtype != "SYNTHETIC_TEST":
            if not {"volume","high","low","source","adj_close"} <= fields:
                raise ValueError("Missing execution evidence")
            valid = mcon.execute("""SELECT 1 FROM bars b JOIN bars p ON p.symbol=b.symbol
                WHERE p.day=? AND b.symbol=? AND b.day=? AND b.volume>0 AND b.high>b.low
                AND b.low>0 AND b.open BETWEEN b.low AND b.high AND b.close BETWEEN b.low AND b.high
                AND b.source NOT LIKE '%SYNTHETIC%' AND p.source NOT LIKE '%SYNTHETIC%'
                AND b.adj_close>0 AND p.adj_close>0 AND abs(b.adj_close/b.close*p.close/p.adj_close-1)<=.001
                AND b.open/p.close < 1.095 AND b.close/p.close > 0.905""",(sig_day,sym,target)).fetchone()
            if not valid:
                continue
        nxt = mcon.execute(
            "SELECT day, open, close FROM bars WHERE symbol = ? AND day = ?",
            (sym, target),
        ).fetchone()
        if not nxt or not all(isinstance(x, (float, int)) and math.isfinite(x) and x > 0 for x in nxt[1:]):
            continue
        sday, op, cl = str(nxt[0]), float(nxt[1]), float(nxt[2])
        gross = (cl / op) - 1.0
        net = gross - FROZEN_982.round_trip_bps/10000  # preserve original ML label
        con.execute(
            """INSERT INTO forward_settlements
               (signal_day, settle_day, artifact_id, symbol, record_type, gross_ret, net_ret_25bps, settled_at_utc)
               VALUES (?,?,?,?,?,?,?,?)""",
            (sig_day, sday, aid, sym, rtype, gross, net, ts_utc),
        )
        con.execute("INSERT INTO settlement_costs VALUES (?,?,?,?,?,?,?)",
                    (sig_day, aid, sym, rtype, PRODUCTION.version, PRODUCTION.side_bps, net_return(op,cl)))
        newly_settled += 1
        con.execute(
            """UPDATE forward_predictions SET settlement_status = 'SETTLED'
               WHERE signal_day = ? AND artifact_id = ? AND symbol = ? AND record_type = ?""",
            (sig_day, aid, sym, rtype),
        )
    return dict(utc=ts_utc, mode="settle-run", pending_checked=len(pending),
                newly_settled=newly_settled, champion_promoted=0)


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
