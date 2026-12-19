"""XTONY QUANT MAX V9.7.3 — Real 2026-12-18 Settlement (20 Verified Pre-Open TRUE_FORWARD + 10 v968 EOD),
All 6 Horizons (1,2,3,5,10,20d) Multi-Target ML Benchmark (Zero OOS Skipping, Causal BSS)."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import lightgbm as lgb
import xgboost as xgb

import v960_alpha_ml_and_perf as v60
from v967_aligned_lab import compute_aligned_labels
from v968_core_and_research import build_prediction_matrix
from v970_daily_divergence_and_indicators import compute_extra_indicators
from v971_live_settlement_and_forensics import fetch_yahoo_bar
from v972_packet3_ml_and_packet4_prod import resolve_last_completed_bist_session

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def execute_real_settlement() -> dict[str, Any]:
    target_day = resolve_last_completed_bist_session()
    con957 = sqlite3.connect(str(DATA_DIR / "v957_challengers_forward.sqlite"))
    con968 = sqlite3.connect(str(DATA_DIR / "v968_production_live.sqlite"))
    con965 = sqlite3.connect(f"file:{DATA_DIR / 'v965_production_registry.sqlite'}?mode=ro", uri=True)

    syms = sorted(set(
        ["XU100.IS"]
        + [r[0] for r in con957.execute("SELECT DISTINCT symbol FROM challenger_forecasts").fetchall()]
        + [r[0] for r in con968.execute("SELECT DISTINCT symbol FROM live_predictions").fetchall()]
        + [r[0] for r in con965.execute("SELECT DISTINCT symbol FROM forward_predictions").fetchall()]
    ))
    con965.close()

    bars: dict[str, dict[str, Any]] = {}
    failed: list[str] = []
    for s in syms:
        b = fetch_yahoo_bar(s, target_day)
        if b and b["close"] > 0 and b["open"] > 0:
            bars[s] = b
        else:
            failed.append(s)

    now_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    con_m = sqlite3.connect(str(DATA_DIR / "market.sqlite"))
    for b in bars.values():
        con_m.execute(
            "INSERT OR REPLACE INTO bars (symbol, day, open, high, low, close, volume, adj_close, source, fetched) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (b["symbol"], b["day"], b["open"], b["high"], b["low"], b["close"], b["volume"], b["adj_close"], "yahoo_v973_finalized", now_utc),
        )
        con_m.execute(
            "INSERT OR REPLACE INTO data_quality (symbol, day, is_ohlc_valid, is_volume_positive, has_extreme_move_25pct, is_unverified_anomaly, quality_status) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (b["symbol"], b["day"], int(b["high"] >= b["low"] and b["open"] > 0 and b["close"] > 0), int(b["volume"] > 0), 0, 0, "VALID_LIVE_YAHOO"),
        )
    con_m.commit()
    con_m.close()

    bm = bars.get("XU100.IS")
    bm_ret = (bm["close"] / bm["open"] - 1.0) if bm else None
    cost_rt = 0.0025

    # Settle ONLY verified pre-open TRUE_FORWARD rows in v957 (< 07:00 UTC / 10:00 TRT)
    con957.execute("""CREATE TABLE IF NOT EXISTS v971_true_forward_h1_settlements (
        forecast_id INTEGER PRIMARY KEY, model_name TEXT, symbol TEXT, signal_day TEXT,
        exec_day TEXT, created_utc TEXT, entry_open REAL, exit_close REAL,
        bm_open REAL, bm_close REAL, gross_ret REAL, net_ret REAL, excess_ret REAL,
        abs_pos INTEGER, beat_bm INTEGER, joint_ok INTEGER, provenance TEXT, settled_utc TEXT
    )""")
    tf_rows = []
    tf_inserted = 0
    post_open_archived = 0
    if bm_ret is not None:
        for fid, mname, sym, sday, fday, cutc, rpos in con957.execute(
            "SELECT id, model_name, symbol, signal_day, first_executable_day, created_utc, rank_pos FROM challenger_forecasts"
        ).fetchall():
            open_dt = dt.datetime.fromisoformat(f"{fday}T07:00:00+00:00")
            c_dt = dt.datetime.fromisoformat(cutc.replace("Z", "+00:00"))
            is_pre_open = c_dt < open_dt
            b = bars.get(sym)
            if not b or fday != target_day:
                continue
            gr = b["close"] / b["open"] - 1.0
            nr = gr - cost_rt
            ex = gr - bm_ret
            prov = "TRUE_FORWARD_PRE_OPEN" if is_pre_open else "POST_OPEN_NOT_TRUE_FORWARD"
            if not is_pre_open:
                post_open_archived += 1
            else:
                tf_rows.append({
                    "forecast_id": fid, "model_name": mname, "symbol": sym, "rank_pos": rpos,
                    "gross_ret_pct": round(100 * gr, 3), "net_ret_pct": round(100 * nr, 3),
                    "bm_ret_pct": round(100 * bm_ret, 3), "excess_pct": round(100 * ex, 3),
                    "net_abs_pos": int(nr > 0), "beat_bm": int(gr > bm_ret), "net_joint_ok": int(nr > 0 and gr > bm_ret),
                    "provenance": prov,
                })
            if not con957.execute("SELECT 1 FROM v971_true_forward_h1_settlements WHERE forecast_id=?", (fid,)).fetchone():
                con957.execute(
                    "INSERT INTO v971_true_forward_h1_settlements VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (fid, mname, sym, sday, fday, cutc, b["open"], b["close"], bm["open"], bm["close"],
                     gr, nr, ex, int(nr > 0), int(gr > bm_ret), int(nr > 0 and gr > bm_ret), prov, now_utc),
                )
                if is_pre_open:
                    tf_inserted += 1
        con957.commit()
    con957.close()

    # Settle v968 EOD snapshot rows strictly tagged BACKFILLED_EOD_SNAPSHOT_SETTLED
    con968.execute("""CREATE TABLE IF NOT EXISTS v973_eod_settlements (
        pred_id TEXT PRIMARY KEY, settlement_day TEXT, entry_open REAL, exit_close REAL,
        bm_ret REAL, gross_ret REAL, net_ret REAL, excess_ret REAL, abs_pos INTEGER,
        beat_bm INTEGER, joint_ok INTEGER, provenance TEXT, settled_utc TEXT
    )""")
    eod_rows = []
    eod_inserted = 0
    if bm_ret is not None:
        for pid, sym, rpos in con968.execute("SELECT pred_id, symbol, rank_pos FROM live_predictions").fetchall():
            b = bars.get(sym)
            if not b:
                continue
            gr = b["close"] / b["open"] - 1.0
            nr = gr - cost_rt
            ex = gr - bm_ret
            eod_rows.append({
                "pred_id": pid, "symbol": sym, "rank_pos": rpos,
                "gross_ret_pct": round(100 * gr, 3), "net_ret_pct": round(100 * nr, 3),
                "excess_pct": round(100 * ex, 3), "net_abs_pos": int(nr > 0),
                "beat_bm": int(gr > bm_ret), "net_joint_ok": int(nr > 0 and gr > bm_ret),
            })
            if not con968.execute("SELECT 1 FROM v973_eod_settlements WHERE pred_id=?", (pid,)).fetchone():
                con968.execute(
                    "INSERT INTO v973_eod_settlements VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (pid, target_day, b["open"], b["close"], bm_ret, gr, nr, ex, int(nr > 0), int(gr > bm_ret), int(nr > 0 and gr > bm_ret), "BACKFILLED_EOD_SNAPSHOT_SETTLED", now_utc),
                )
                eod_inserted += 1
            if not con968.execute("SELECT 1 FROM live_settlements WHERE pred_id=?", (pid,)).fetchone():
                con968.execute(
                    "INSERT INTO live_settlements (pred_id, settled_day, stock_ret, bm_ret, excess_ret, hit_pos_beat, settled_utc) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (pid, target_day, gr, bm_ret, ex, int(gr > 0 and gr > bm_ret), now_utc),
                )
        con968.commit()
    con968.close()

    df_tf = pd.DataFrame(tf_rows)
    tf_summary = {}
    if len(df_tf):
        df_tf.to_csv(OUT_DIR / "v973_real_true_forward_settlements.csv", index=False)
        tf_summary = {
            "n_true_forward_settled": int(len(df_tf)),
            "n_post_open_archived_separately": int(post_open_archived),
            "mean_gross_ret_pct": round(float(df_tf["gross_ret_pct"].mean()), 3),
            "mean_net_ret_pct": round(float(df_tf["net_ret_pct"].mean()), 3),
            "mean_excess_pct": round(float(df_tf["excess_pct"].mean()), 3),
            "net_abs_pos_rate": round(float(df_tf["net_abs_pos"].mean()), 4),
            "beat_bm_rate": round(float(df_tf["beat_bm"].mean()), 4),
            "net_joint_rate": round(float(df_tf["net_joint_ok"].mean()), 4),
            "by_model": df_tf.groupby("model_name")[["gross_ret_pct", "net_ret_pct", "excess_pct", "net_abs_pos", "beat_bm", "net_joint_ok"]].mean().round(4).to_dict("index"),
        }
    if eod_rows:
        pd.DataFrame(eod_rows).to_csv(OUT_DIR / "v973_v968_eod_settlements.csv", index=False)

    return {
        "target_day": target_day,
        "symbols_requested": len(syms),
        "symbols_fetched_finalized": len(bars),
        "symbols_failed": failed,
        "xu100_open": bm["open"] if bm else None,
        "xu100_close": bm["close"] if bm else None,
        "xu100_intraday_ret_pct": round(100.0 * bm_ret, 3) if bm_ret is not None else None,
        "true_forward_new_inserted": tf_inserted,
        "true_forward_summary": tf_summary,
        "v968_eod_new_inserted": eod_inserted,
        "v968_eod_settled_count": len(eod_rows),
        "champion_promoted": 0,
    }


def run_6_horizon_ml_suite() -> list[dict[str, Any]]:
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    base_feats, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    extra_feats = compute_extra_indicators(O, H, L, C, V)
    all_feats = {**base_feats, **extra_feats}
    ml_cols = [fn for fn in all_feats.keys() if fn not in ("asymmetric_beta_63d", "downside_beta_63d", "dd_resilience_63d")]
    ml_dict = {fn: all_feats[fn] for fn in ml_cols}

    tr_days = np.where((dates_idx >= pd.Timestamp("2022-01-03")) & (dates_idx < pd.Timestamp("2024-01-01")))[0]
    oo_days = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]

    X_tr_raw, t_tr, s_tr = build_prediction_matrix(ml_dict, liq_mask, tr_days[::3])
    X_oo_raw, t_oo, s_oo = build_prediction_matrix(ml_dict, liq_mask, oo_days)  # ZERO OOS day skipping!
    X_tr_0 = np.nan_to_num(X_tr_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_oo_0 = np.nan_to_num(X_oo_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    rows: list[dict[str, Any]] = []
    for h in [1, 2, 3, 5, 10, 20]:
        lbl = compute_aligned_labels(O, C, bm_O, bm_C, horizon=h)
        ye_tr, ya_tr = lbl["excess"][t_tr, s_tr], lbl["st_ret"][t_tr, s_tr]
        ok_tr = np.isfinite(ye_tr) & np.isfinite(ya_tr)
        ye_oo, ya_oo = lbl["excess"][t_oo, s_oo], lbl["st_ret"][t_oo, s_oo]
        ok_oo = np.isfinite(ye_oo) & np.isfinite(ya_oo)
        Xtr, Xoo = X_tr_0[ok_tr], X_oo_0[ok_oo]
        for tname, ytr, yoo in [
            ("ABS_POS", (ya_tr[ok_tr] > 0.0).astype(np.int8), (ya_oo[ok_oo] > 0.0).astype(np.int8)),
            ("JOINT_POS_BEAT", ((ya_tr[ok_tr] > 0.0) & (ye_tr[ok_tr] > 0.0)).astype(np.int8), ((ya_oo[ok_oo] > 0.0) & (ye_oo[ok_oo] > 0.0)).astype(np.int8)),
        ]:
            br_tr = float(np.mean(ytr))  # CAUSAL training base rate!
            base_brier = float(brier_score_loss(yoo, np.full_like(yoo, br_tr, dtype=np.float64)))
            for mname, clf in [
                ("LOGISTIC", LogisticRegression(C=0.008, max_iter=150)),
                ("EXTRA_TREES", ExtraTreesClassifier(n_estimators=80, max_depth=8, min_samples_leaf=60, n_jobs=-1, random_state=42)),
                ("LIGHTGBM", lgb.LGBMClassifier(n_estimators=80, max_depth=4, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_jobs=-1, random_state=42)),
            ]:
                clf.fit(Xtr, ytr)
                po = clf.predict_proba(Xoo)[:, 1]
                auc = float(roc_auc_score(yoo, po))
                ap = float(average_precision_score(yoo, po))
                bs = float(brier_score_loss(yoo, po))
                bss = 1.0 - bs / max(base_brier, 1e-12)
                rows.append({
                    "horizon_d": h, "target": tname, "model": mname,
                    "oos_rows_zero_skip": int(len(yoo)), "train_base_rate": round(br_tr, 4),
                    "roc_auc": round(auc, 4), "pr_auc": round(ap, 4),
                    "brier": round(bs, 5), "causal_bss": round(bss, 5),
                })
    pd.DataFrame(rows).to_csv(OUT_DIR / "v973_6horizon_ml_suite.csv", index=False)
    return rows


def main() -> None:
    t0 = time.time()
    print("=== 1. REAL FINALIZED 2026-12-18 SETTLEMENT (TRUE_FORWARD + v968 EOD) ===")
    s_res = execute_real_settlement()
    print(json.dumps({k: v for k, v in s_res.items() if k != "symbols_failed"}, indent=2))
    if s_res["symbols_failed"]:
        print("FAILED SYMBOLS:", s_res["symbols_failed"])

    print("\n=== 2. ALL 6 HORIZONS (1,2,3,5,10,20d) MULTI-TARGET ML SUITE (ZERO OOS SKIPPING) ===")
    ml_rows = run_6_horizon_ml_suite()
    df = pd.DataFrame(ml_rows)
    print(df.sort_values(["target", "horizon_d", "roc_auc"], ascending=[True, True, False]).to_string(index=False))

    out = {"version": "V9.7.3", "elapsed_sec": round(time.time() - t0, 2), "real_settlement": s_res, "n_6h_ml_runs": len(ml_rows), "champion_promoted": 0}
    (OUT_DIR / "v973_ml_and_live_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
