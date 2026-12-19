"""XTONY V9.6.4 — Financial Reality, Fragile Alpha Attribution, LightGBM subsample_freq=1 Check,
Portfolio Defense Engine (Vol Targeting + DD Brake) & Local ForwardArchive E2E Lifecycle Test.

Zero look-ahead. Strictly time-separated MARKET_OPEN vs MARKET_CLOSE. Zero Champion promotion.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb

from v960_alpha_ml_and_perf import (
    load_panel,
    compute_features,
    TRAIN_END,
    OOS_START,
    PURGE_SESSIONS,
)
from v961_risk_intelligence import compute_risk_components
from v962_forensic_audit_and_validation import build_rank_data, predict_matrix
from v964_execution_and_reconcile import run_v964_backtest

REPO = Path(__file__).resolve().parent
OUT_DIR = REPO / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def cs_rank(m: np.ndarray) -> np.ndarray:
    return pd.DataFrame(m).rank(axis=1, pct=True).to_numpy()


def main() -> None:
    t0 = time.perf_counter()
    dates_idx, syms, arr, ca_set = load_panel()
    dates = [d.strftime("%Y-%m-%d") for d in dates_idx]
    O, H, L, C, bm_C = arr["O"], arr["H"], arr["L"], arr["C"], arr["bm_C"]

    feats, y_exc_20, _, liq_mask = compute_features(dates_idx, syms, arr, ca_set)
    risk = compute_risk_components(dates_idx, syms, arr, ca_set)
    train_idx = [i for i, d in enumerate(dates) if d <= TRAIN_END][:-PURGE_SESSIONS]
    oos_idx = [i for i, d in enumerate(dates) if d >= OOS_START]
    s_i, e_i = oos_idx[0], oos_idx[-1]

    X_rk, y_rk, g_rk = build_rank_data(feats, y_exc_20, liq_mask, train_idx)

    # 1. Verify LightGBM subsample_freq bug (without vs with subsample_freq=1)
    lgb_nofreq_hashes, lgb_freq_hashes = [], []
    lgb_freq_stack = []
    xgb_stack = []
    seeds = [42, 7, 13, 99, 2025, 101, 202, 303, 404, 505]
    for sd in seeds:
        # Old buggy LightGBM (subsample=0.8 WITHOUT subsample_freq=1)
        if sd in (42, 7, 13):
            lm_old = lgb.LGBMRanker(n_estimators=120, max_depth=3, num_leaves=7, learning_rate=0.03,
                                    min_child_samples=80, subsample=0.8, colsample_bytree=0.8, random_state=sd, verbose=-1)
            lm_old.fit(X_rk, y_rk, group=g_rk)
            p_old = predict_matrix(lm_old, feats, liq_mask, oos_idx[:10])
            lgb_nofreq_hashes.append(hashlib.sha256(np.nan_to_num(p_old, nan=-999.0).tobytes()).hexdigest()[:12])

        # Fixed LightGBM (subsample_freq=1 ACTUALLY enables row subsampling!)
        lm_new = lgb.LGBMRanker(n_estimators=120, max_depth=3, num_leaves=7, learning_rate=0.03,
                                min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=sd, verbose=-1)
        lm_new.fit(X_rk, y_rk, group=g_rk)
        p_new = predict_matrix(lm_new, feats, liq_mask, oos_idx)
        if sd in (42, 7, 13):
            lgb_freq_hashes.append(hashlib.sha256(np.nan_to_num(p_new[oos_idx[:10]], nan=-999.0).tobytes()).hexdigest()[:12])
        lgb_freq_stack.append(cs_rank(p_new))

        xm = xgb.XGBRanker(objective="rank:ndcg", n_estimators=120, max_depth=3, learning_rate=0.03,
                           subsample=0.8, colsample_bytree=0.8, random_state=sd, n_jobs=2, verbosity=0)
        xm.fit(X_rk, y_rk, group=g_rk)
        xgb_stack.append(cs_rank(predict_matrix(xm, feats, liq_mask, oos_idx)))

    print("=== LIGHTGBM subsample_freq=1 SEED DIVERSITY CHECK ===")
    print(f"  WITHOUT subsample_freq unique hashes (3 seeds): {len(set(lgb_nofreq_hashes))} -> {lgb_nofreq_hashes}")
    print(f"  WITH    subsample_freq=1 unique hashes (3 seeds): {len(set(lgb_freq_hashes))} -> {lgb_freq_hashes}")

    with np.errstate(all="ignore"):
        xgb_bag10 = np.nanmean(np.stack(xgb_stack, axis=0), axis=0)
        lgb_bag10 = np.nanmean(np.stack(lgb_freq_stack, axis=0), axis=0)
    ens_bag10 = 0.5 * xgb_bag10 + 0.5 * lgb_bag10

    # 2. Run V9.6.4 strict reality + Portfolio Defense Engine comparison
    p_lv = cs_rank(np.where(liq_mask, -risk["vol_20"], np.nan))
    configs = [
        ("BENCH_LOW_VOL_20D", np.where(liq_mask, -risk["vol_20"], np.nan), None, None, None),
        ("XGB_BAG10_UNCAPPED", xgb_bag10, None, None, None),
        ("XGB_BAG10_RISK50", np.where(risk["risk_score"] <= 50.0, xgb_bag10, np.nan), None, None, None),
        ("LGBM_BAG10_SFREQ1_RISK50", np.where(risk["risk_score"] <= 50.0, lgb_bag10, np.nan), None, None, None),
        ("ENS_XGB_LGBM_SF1_RISK50", np.where(risk["risk_score"] <= 50.0, ens_bag10, np.nan), None, None, None),
        # Portfolio Defense Engine: Volatility Targeting + Drawdown Brake (NO leverage, NO forced stop-loss!)
        ("ENS_RISK50_VOLT_25", np.where(risk["risk_score"] <= 50.0, ens_bag10, np.nan), None, 0.25, None),
        ("ENS_RISK50_VOLT_20", np.where(risk["risk_score"] <= 50.0, ens_bag10, np.nan), None, 0.20, None),
        ("ENS_RISK50_VOLT_15", np.where(risk["risk_score"] <= 50.0, ens_bag10, np.nan), None, 0.15, None),
        ("ENS_RISK50_DDBRAKE_15", np.where(risk["risk_score"] <= 50.0, ens_bag10, np.nan), None, None, 0.15),
        ("ENS_RISK50_DDBRAKE_10", np.where(risk["risk_score"] <= 50.0, ens_bag10, np.nan), None, None, 0.10),
        ("ENS_RISK50_VOLT20_DD15", np.where(risk["risk_score"] <= 50.0, ens_bag10, np.nan), None, 0.20, 0.15),
        ("ENS_RISK50_LV_MIX_VOLT20", np.where(risk["risk_score"] <= 50.0, 0.6 * ens_bag10 + 0.4 * p_lv, np.nan), None, 0.20, 0.15),
    ]

    rows = []
    for nm, sc_u, sl, vt, ddb in configs:
        r = run_v964_backtest(
            sc_u, dates, syms, O, H, L, C, bm_C, s_i, e_i,
            stop_loss=sl, vol_target_ann=vt, dd_brake_pct=ddb,
            rf_annual=0.40, defer_open_limit_down=True, lot_integer=True,
        )
        fragile = "FRAGILE_ALPHA" if (r["ret_pct"] > 30.0 and r["ex_top5_trades_ret_pct"] < r["ret_pct"] * 0.40) else "ROBUST_MULTI_TRADE"
        rows.append({
            "strategy": nm,
            "ret_pct": r["ret_pct"],
            "excess_bm_pct": r["excess_pct"],
            "cagr_pct": r["cagr_pct"],
            "sharpe_rf0": r["sharpe_rf0"],
            "sharpe_rf40": r["sharpe_rf40"],
            "sortino_std": r["sortino_std"],
            "mdd_daily_pct": r["mdd_daily_pct"],
            "calmar": r["calmar"],
            "avg_exposure_pct": r["avg_exposure_pct"],
            "down_beat_pct": r["down_beat_pct"],
            "down_pos_pct": r["down_pos_pct"],
            "ex_top5_ret_pct": r["ex_top5_trades_ret_pct"],
            "ex_top10_ret_pct": r["ex_top10_trades_ret_pct"],
            "alpha_fragility": fragile,
            "reconcile_failures": r["reconcile_failures"],
            "max_rec_diff_tl": r["max_reconcile_diff_tl"],
            "deferred_sells": r["deferred_sells"],
            "open_at_end": r["open_at_end"],
        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(REPO / "V964_REALITY_AND_DEFENSE_RESULTS.csv", index=False)
    print("\n=== V9.6.4 STRICT REALITY, RECONCILIATION & PORTFOLIO DEFENSE (REUSED_HISTORICAL_BENCHMARK) ===")
    print(df_out[["strategy", "ret_pct", "sharpe_rf0", "sharpe_rf40", "sortino_std", "mdd_daily_pct", "avg_exposure_pct", "ex_top5_ret_pct", "alpha_fragility", "reconcile_failures"]].to_string(index=False))

    # 3. Local ForwardArchive E2E Lifecycle Test (isolated SYNTHETIC temp DB — NEVER touches live archive!)
    with tempfile.TemporaryDirectory() as td:
        tdb = Path(td) / "synthetic_forward_archive.sqlite"
        con = sqlite3.connect(str(tdb))
        con.execute("""
            CREATE TABLE forecasts (
                forecast_id TEXT PRIMARY KEY,
                model_version TEXT NOT NULL,
                artifact_hash TEXT NOT NULL,
                signal_day TEXT NOT NULL,
                exec_day TEXT NOT NULL,
                symbol TEXT NOT NULL,
                rank_pos INTEGER NOT NULL,
                status TEXT NOT NULL
            )
        """)
        con.execute("""
            CREATE TRIGGER trg_no_modify BEFORE UPDATE OF model_version, artifact_hash, signal_day, symbol ON forecasts
            BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_CORE_FIELDS'); END;
        """)
        con.execute("""
            CREATE TABLE settlements (
                forecast_id TEXT NOT NULL,
                horizon_days INTEGER NOT NULL,
                realized_ret_pct REAL NOT NULL,
                tag TEXT NOT NULL,
                PRIMARY KEY (forecast_id, horizon_days)
            )
        """)
        # Insert frozen forecast
        con.execute("INSERT INTO forecasts VALUES ('FC-001','ENS_XGB_LGBM_SF1_RISK50','sha256:demo','2026-12-17','2026-12-18','THYAO.IS',1,'PENDING_EXECUTION')")
        con.commit()
        # Run settlement twice (idempotency check)
        for _ in range(2):
            con.execute("INSERT OR IGNORE INTO settlements VALUES ('FC-001', 5, 2.34, 'SYNTHETIC_TEST')")
            con.execute("UPDATE forecasts SET status='SETTLED' WHERE forecast_id='FC-001'")
            con.commit()
        n_set = con.execute("SELECT COUNT(*) FROM settlements").fetchone()[0]
        # Verify immutability trigger blocks update of core fields
        immut_ok = False
        try:
            con.execute("UPDATE forecasts SET symbol='FAKE.IS' WHERE forecast_id='FC-001'")
        except sqlite3.IntegrityError:
            immut_ok = True
        con.close()
    print(f"\n=== LOCAL FORWARDARCHIVE E2E LIFECYCLE TEST (SYNTHETIC_TEST) ===")
    print(f"  settlement_rows_after_2_runs={n_set} (idempotent={n_set==1}) | immutability_blocked={immut_ok}")

    meta = {
        "version": "V9.6.4",
        "benchmark_label": "REUSED_HISTORICAL_BENCHMARK",
        "champion_promoted": 0,
        "rf_annual_proxy": 0.40,
        "lgbm_nofreq_unique_hashes": len(set(lgb_nofreq_hashes)),
        "lgbm_freq1_unique_hashes": len(set(lgb_freq_hashes)),
        "max_reconcile_diff_tl": float(df_out["max_rec_diff_tl"].max()),
        "total_reconcile_failures": int(df_out["reconcile_failures"].sum()),
        "forward_e2e_idempotent": bool(n_set == 1),
        "forward_e2e_immutable": bool(immut_ok),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "v964_metrics.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved V9.6.4 artifacts in {meta['elapsed_sec']:.2f}s (reconcile_failures={meta['total_reconcile_failures']}, champion_promoted=0)")


if __name__ == "__main__":
    main()
