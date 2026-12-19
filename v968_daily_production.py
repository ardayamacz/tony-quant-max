"""XTONY QUANT MAX V9.6.8 — Real Production Daily ForwardArchive Entrypoint.

Replaces V9.6.7's `SELECT * LIMIT 1` re-insert stub with a REAL end-to-end daily pipeline:
1. Loads live market.sqlite panel.
2. Checks data freshness (tags STALE_DATA if no bar newer than last recorded signal_day).
3. Builds strictly causal prediction universe (ZERO access to future labels y[t]!).
4. Loads (or freezes once from <= 2024-12-01) a real joblib ExtraTrees model artifact.
5. Generates REAL predictions & Top-10 rankings.
6. Writes immutable records to data/v968_production_live.sqlite (triggers block UPDATE/DELETE).
7. Attempts real settlement for any matured pending rows (strictly [O[t+1], bm_O[t+1]] -> [C[t+1], bm_C[t+1]]).
8. Verifies strict idempotency on second run (0 duplicate rows!).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

import v960_alpha_ml_and_perf as v60
from v967_aligned_lab import compute_aligned_labels
from v968_core_and_research import build_prediction_matrix

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = DATA_DIR / "v968_frozen_et_h1.joblib"
DB_PATH = DATA_DIR / "v968_production_live.sqlite"


def _init_db(con: sqlite3.Connection) -> None:
    con.execute("""
        CREATE TABLE IF NOT EXISTS model_artifacts (
            model_id TEXT PRIMARY KEY,
            model_hash TEXT,
            feature_schema_hash TEXT,
            train_end_day TEXT,
            label_def TEXT,
            created_utc TEXT
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS live_predictions (
            pred_id TEXT PRIMARY KEY,
            model_id TEXT,
            signal_day TEXT,
            earliest_exec_day TEXT,
            symbol TEXT,
            rank_pos INTEGER,
            prob_pos_beat REAL,
            status TEXT,
            created_utc TEXT
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS live_settlements (
            pred_id TEXT PRIMARY KEY,
            settled_day TEXT,
            stock_ret REAL,
            bm_ret REAL,
            excess_ret REAL,
            hit_pos_beat INTEGER,
            settled_utc TEXT
        )
    """)
    con.execute("""
        CREATE TRIGGER IF NOT EXISTS trg_lp_no_update
        BEFORE UPDATE OF signal_day, model_id, symbol, prob_pos_beat
        ON live_predictions
        BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_LIVE_PREDICTION'); END
    """)
    con.execute("""
        CREATE TRIGGER IF NOT EXISTS trg_lp_no_delete
        BEFORE DELETE ON live_predictions
        BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_LIVE_PREDICTION'); END
    """)


def run_daily_production(force_retrain: bool = False) -> dict[str, Any]:
    dates_idx, syms, arr, ca_set = v60.load_panel()
    dates = [d.strftime("%Y-%m-%d") for d in dates_idx]
    O, C = arr["O"], arr["C"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    feats, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    feat_names = list(feats.keys())
    schema_hash = hashlib.sha256(",".join(sorted(feat_names)).encode()).hexdigest()[:16]
    now_utc = datetime.now(timezone.utc).isoformat()
    model_id = "V968_FROZEN_ET_H1_ALIGNED"

    # Train/freeze model artifact ONCE strictly on <= 2024-12-01
    if force_retrain or not MODEL_PATH.exists():
        lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
        tr_idx = np.where((dates_idx >= pd.Timestamp("2020-01-02")) & (dates_idx < pd.Timestamp("2024-12-01")))[0]
        X_tr, t_tr, s_tr = build_prediction_matrix(feats, liq_mask, tr_idx)
        y_tr = lbl1["pos_beat"][t_tr, s_tr]
        ok = np.isfinite(y_tr)
        X_tr = np.nan_to_num(X_tr[ok], nan=0.0, posinf=0.0, neginf=0.0)
        y_tr = y_tr[ok].astype(int)
        clf = ExtraTreesClassifier(n_estimators=120, max_depth=6, min_samples_leaf=50, random_state=42, n_jobs=4)
        clf.fit(X_tr, y_tr)
        joblib.dump({"model": clf, "feat_names": feat_names, "train_end": "2024-11-30"}, MODEL_PATH)

    bundle = joblib.load(MODEL_PATH)
    clf = bundle["model"]
    model_hash = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()[:16]

    con = sqlite3.connect(DB_PATH)
    _init_db(con)
    con.execute(
        "INSERT OR IGNORE INTO model_artifacts VALUES (?,?,?,?,?,?)",
        (model_id, model_hash, schema_hash, bundle["train_end"], "aligned_pos_beat_h1_O_to_C", now_utc),
    )

    # Latest available market date -> build strictly causal prediction universe (NO y!)
    last_t = len(dates) - 1
    sig_day = dates[last_t]
    existing_days = {r[0] for r in con.execute("SELECT DISTINCT signal_day FROM live_predictions").fetchall()}
    freshness = "STALE_DATA_ALREADY_LOGGED" if sig_day in existing_days else "NEW_SIGNAL_DAY"

    X_last, _, s_last = build_prediction_matrix(feats, liq_mask, np.array([last_t]))
    X_last = np.nan_to_num(X_last, nan=0.0, posinf=0.0, neginf=0.0)
    probs = clf.predict_proba(X_last)[:, 1]
    order = np.argsort(-probs)[:10]

    inserted = 0
    for rank_i, oi in enumerate(order, 1):
        sym = syms[int(s_last[oi])]
        pid = f"{model_id}|{sig_day}|{sym}"
        cur = con.execute(
            "INSERT OR IGNORE INTO live_predictions VALUES (?,?,?,?,?,?,?,?,?)",
            (pid, model_id, sig_day, "NEXT_OPEN_PENDING", sym, rank_i, float(probs[oi]), "PENDING_FUTURE_BARS", now_utc),
        )
        inserted += cur.rowcount

    # Real settlement for any matured pending rows (strictly requires t+1 bar in market.sqlite!)
    day_to_idx = {d: i for i, d in enumerate(dates)}
    sym_to_idx = {s: i for i, s in enumerate(syms)}
    pending = con.execute(
        "SELECT pred_id, signal_day, symbol FROM live_predictions WHERE status='PENDING_FUTURE_BARS'"
    ).fetchall()
    settled_now = 0
    for pid, sd, sym in pending:
        ti = day_to_idx.get(sd)
        si = sym_to_idx.get(sym)
        if ti is None or si is None or ti + 1 >= len(dates):
            continue
        oe, ce = float(O[ti + 1, si]), float(C[ti + 1, si])
        boe, bce = float(bm_O[ti + 1]), float(bm_C[ti + 1])
        if all(np.isfinite(x) and x > 0 for x in (oe, ce, boe, bce)):
            sr = ce / oe - 1.0
            br = bce / boe - 1.0
            ex = sr - br
            hit = int((sr > 0.0) and (sr > br))
            con.execute(
                "INSERT OR IGNORE INTO live_settlements VALUES (?,?,?,?,?,?,?)",
                (pid, dates[ti + 1], sr, br, ex, hit, now_utc),
            )
            con.execute("UPDATE live_predictions SET status='SETTLED' WHERE pred_id=?", (pid,))
            settled_now += 1

    con.commit()
    total_preds = con.execute("SELECT COUNT(*) FROM live_predictions").fetchone()[0]
    total_settled = con.execute("SELECT COUNT(*) FROM live_settlements").fetchone()[0]
    con.close()
    return {
        "model_id": model_id,
        "model_hash": model_hash,
        "schema_hash": schema_hash,
        "signal_day": sig_day,
        "freshness": freshness,
        "candidates_scored": len(probs),
        "inserted_this_run": inserted,
        "settled_this_run": settled_now,
        "total_predictions": total_preds,
        "total_settled": total_settled,
    }


if __name__ == "__main__":
    r1 = run_daily_production()
    r2 = run_daily_production()  # Idempotency check!
    print("RUN 1:", json.dumps(r1, indent=2))
    print("RUN 2 (IDEMPOTENCY):", json.dumps(r2, indent=2))
    assert r2["inserted_this_run"] == 0, "IDEMPOTENCY VIOLATION!"
    assert r2["total_predictions"] == r1["total_predictions"]
    print("PRODUCTION_WORKFLOW_IDEMPOTENT=OK")
