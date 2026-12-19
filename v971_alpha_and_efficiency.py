"""XTONY QUANT MAX V9.7.1 — Severe-Down Opportunity Ceiling, Holding Period / Rebalance Optimization,
Capital Protection (Exposure + Vol Target), 1d ML Hyperparameter Search + 5-Seed Stability & Portfolio Audit."""
from __future__ import annotations

import json
import sqlite3
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

import lightgbm as lgb
import xgboost as xgb

import v960_alpha_ml_and_perf as v60
from v965_core_engines import build_tr_rf_daily, run_v965_backtest
from v967_aligned_lab import compute_aligned_labels
from v968_core_and_research import build_prediction_matrix
from v969_full_coverage_and_exec import compute_dynamic_weighted_score
from v970_daily_divergence_and_indicators import compute_extra_indicators

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.time()
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    T, N = C.shape
    V_tl = np.where(np.isfinite(V) & np.isfinite(C), V * C, np.nan)
    dates_str = [str(d.date()) for d in dates_idx]
    rf_daily, _ = build_tr_rf_daily(dates_str)

    base_feats, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    extra_feats = compute_extra_indicators(O, H, L, C, V)
    all_feats = {**base_feats, **extra_feats}

    start_idx = int(np.searchsorted(dates_idx, pd.Timestamp("2025-01-02")))
    val_days_5 = [int(t) for t in np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2024-12-01")))[0] if t + 5 < T]
    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    lbl5 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=5)

    clean_10 = ["vol_20d", "vol_63d", "down_day_vol_accum_21d", "downside_vol_63d", "vol_compression",
                "mom_5d", "amihud_liq_20d", "dist_high_63d", "trend_efficiency_21d", "rev_5d_vs_63d"]
    signs = {}
    for fn in clean_10:
        ics = []
        for t in val_days_5:
            m = liq_mask[t] & np.isfinite(base_feats[fn][t]) & np.isfinite(lbl5["excess"][t])
            if np.sum(m) >= 30:
                c = spearmanr(base_feats[fn][t, m], lbl5["excess"][t, m]).statistic
                if np.isfinite(c):
                    ics.append(float(c))
        signs[fn] = 1.0 if (np.mean(ics) if ics else 0.0) >= 0 else -1.0
    w_eq = {fn: 1.0 / len(clean_10) for fn in clean_10}

    p_clean10 = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(start_idx, T):
        s_ok, sc, _ = compute_dynamic_weighted_score(base_feats, clean_10, signs, w_eq, liq_mask, t, min_factors=3)
        p_clean10[t, s_ok] = sc

    # 1. Severe Down-Market Opportunity Ceiling (1d aligned, post-hoc regimes only!)
    print("=== 1. SEVERE DOWN-MARKET OPPORTUNITY CEILING (1d OOS) ===")
    oos1 = [t for t in range(start_idx, T - 1) if np.isfinite(lbl1["bm_ret"][t])]
    buckets = [
        ("0_to_-0.5%", -0.005, 0.0),
        ("-0.5_to_-1%", -0.010, -0.005),
        ("-1_to_-2%", -0.020, -0.010),
        ("-2_to_-3%", -0.030, -0.020),
        ("-3_to_-5%", -0.050, -0.030),
        ("<=-5%", -1.0, -0.050),
    ]
    sev_rows = []
    for bname, lo, hi in buckets:
        b_days = [t for t in oos1 if (lbl1["bm_ret"][t] <= hi) and (lbl1["bm_ret"][t] > lo)]
        if not b_days:
            continue
        u_pos, u_npos, t5_pos, t5_beat, t5_joint, n_elig = [], [], [], [], [], []
        for t in b_days:
            m = liq_mask[t] & np.isfinite(lbl1["st_ret"][t]) & np.isfinite(lbl1["excess"][t]) & np.isfinite(p_clean10[t])
            if np.sum(m) < 30:
                continue
            ya = lbl1["st_ret"][t, m]
            ye = lbl1["excess"][t, m]
            sc = p_clean10[t, m]
            n_elig.append(int(np.sum(m)))
            u_pos.append(float(np.mean(ya > 0.0)))
            u_npos.append(float(np.mean(ya > 0.0025)))
            ord5 = np.argsort(-sc)[:5]
            t5_pos.append(float(np.mean(ya[ord5] > 0.0)))
            t5_beat.append(float(np.mean(ye[ord5] > 0.0)))
            t5_joint.append(float(np.mean((ya[ord5] > 0.0) & (ye[ord5] > 0.0))))
        sev_rows.append({
            "bm_1d_bucket": bname, "n_days": len(u_pos),
            "avg_eligible_stocks": round(float(np.mean(n_elig)), 1),
            "universe_pos_pct": round(100.0 * float(np.mean(u_pos)), 2),
            "universe_net_pos_pct": round(100.0 * float(np.mean(u_npos)), 2),
            "xtony_top5_pos_pct": round(100.0 * float(np.mean(t5_pos)), 2),
            "xtony_top5_beat_pct": round(100.0 * float(np.mean(t5_beat)), 2),
            "xtony_top5_joint_pct": round(100.0 * float(np.mean(t5_joint)), 2),
            "lift_vs_universe_pp": round(100.0 * (float(np.mean(t5_pos)) - float(np.mean(u_pos))), 2),
        })
    df_sev = pd.DataFrame(sev_rows)
    df_sev.to_csv(OUT_DIR / "v971_severe_down_opportunity_ceiling.csv", index=False)
    print(df_sev.to_string(index=False))

    # 2. Holding Period / Rebalance Optimization (REAL event-driven ledger!)
    print("\n=== 2. HOLDING PERIOD / REBALANCE OPTIMIZATION (EQUAL_10F_CLEAN_10, 100K TL, 25 bps RT) ===")
    hp_rows = []
    for step in [1, 2, 3, 5, 7, 10, 15, 20, 30, 42]:
        r = run_v965_backtest(
            p_clean10, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
            start_idx=start_idx, top_k=10, rebal_step=step,
            initial_capital=100_000.0, cost_one_way=0.00125,
        )
        hp_rows.append({
            "rebal_step_d": step, "net_return_pct": r["ret_pct"], "cagr_pct": r["cagr_pct"],
            "sharpe_rf0": r["sharpe_rf0"], "sharpe_rf_tcmb": r["sharpe_rf_tcmb"],
            "mdd_pct": r["mdd_pct"], "turnover_ann_pct": r["turnover_ann_pct"],
            "total_costs_tl": r["total_costs_tl"], "n_trades": len(r["trade_log"]),
            "reconcile_max_diff": r["max_reconcile_diff_tl"],
        })
    df_hp = pd.DataFrame(hp_rows)
    df_hp.to_csv(OUT_DIR / "v971_holding_period_opt.csv", index=False)
    print(df_hp.to_string(index=False))

    # 3. Capital Protection: Exposure & Volatility Targeting (REAL event-driven ledger!)
    print("\n=== 3. CAPITAL PROTECTION: EXPOSURE & VOL TARGET (rebal=20, 100K TL, 25 bps RT) ===")
    best_step = int(df_hp.sort_values("sharpe_rf_tcmb", ascending=False).iloc[0]["rebal_step_d"])
    cp_rows = []
    for exp in [0.20, 0.30, 0.40, 0.50, 0.60, 0.75, 1.00]:
        r = run_v965_backtest(
            p_clean10, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
            start_idx=start_idx, top_k=10, rebal_step=best_step,
            initial_capital=100_000.0, cost_one_way=0.00125, fixed_exposure=exp,
        )
        cp_rows.append({
            "mode": f"FIXED_EXP_{int(exp*100)}", "ret_pct": r["ret_pct"],
            "sharpe_rf0": r["sharpe_rf0"], "sharpe_rf_tcmb": r["sharpe_rf_tcmb"],
            "mdd_pct": r["mdd_pct"], "actual_exp_pct": r["actual_exp_pct"],
            "total_costs_tl": r["total_costs_tl"],
        })
    for vt in [0.10, 0.125, 0.15, 0.20, 0.25, 0.30]:
        r = run_v965_backtest(
            p_clean10, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
            start_idx=start_idx, top_k=10, rebal_step=best_step,
            initial_capital=100_000.0, cost_one_way=0.00125,
            vol_target_ann=vt, dd_brake_soft=0.10, dd_brake_hard=0.18,
        )
        cp_rows.append({
            "mode": f"VT_{int(vt*1000)/10}_DDB10_18", "ret_pct": r["ret_pct"],
            "sharpe_rf0": r["sharpe_rf0"], "sharpe_rf_tcmb": r["sharpe_rf_tcmb"],
            "mdd_pct": r["mdd_pct"], "actual_exp_pct": r["actual_exp_pct"],
            "total_costs_tl": r["total_costs_tl"],
        })
    df_cp = pd.DataFrame(cp_rows)
    df_cp.to_csv(OUT_DIR / "v971_capital_protection_grid.csv", index=False)
    print(f"  Using best holding period rebal_step={best_step}d:")
    print(df_cp.to_string(index=False))

    # 4. Real 1-Day ML Hyperparameter Search (VAL selects -> OOS evaluates) + 5-Seed Stability!
    print("\n=== 4. 1D ML HYPERPARAMETER SEARCH (VAL-SELECTED) & 5-SEED STABILITY ===")
    ml_cols = [fn for fn in all_feats.keys() if fn not in ("asymmetric_beta_63d", "downside_beta_63d", "dd_resilience_63d")]
    ml_dict = {fn: all_feats[fn] for fn in ml_cols}
    tr_idx = np.where((dates_idx >= pd.Timestamp("2022-01-03")) & (dates_idx < pd.Timestamp("2024-01-01")))[0]
    va_idx = np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2024-12-01")))[0]
    oo_idx = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]

    def make_xy(t_arr: np.ndarray, step: int = 2):
        X, ti, si = build_prediction_matrix(ml_dict, liq_mask, t_arr[::step])
        ye, ya = lbl1["excess"][ti, si], lbl1["st_ret"][ti, si]
        ok = np.isfinite(ye) & np.isfinite(ya)
        yb = ((ya[ok] > 0.0) & (ye[ok] > 0.0)).astype(int)
        return np.nan_to_num(X[ok], nan=0.0, posinf=0.0, neginf=0.0), yb

    X_tr, y_tr = make_xy(tr_idx, step=3)
    X_va, y_va = make_xy(va_idx, step=2)
    X_oo, y_oo = make_xy(oo_idx, step=2)

    candidates = [
        ("ET_d6_l60", lambda s: ExtraTreesClassifier(n_estimators=120, max_depth=6, min_samples_leaf=60, n_jobs=-1, random_state=s)),
        ("ET_d8_l40", lambda s: ExtraTreesClassifier(n_estimators=120, max_depth=8, min_samples_leaf=40, n_jobs=-1, random_state=s)),
        ("ET_d10_l80", lambda s: ExtraTreesClassifier(n_estimators=120, max_depth=10, min_samples_leaf=80, n_jobs=-1, random_state=s)),
        ("RF_d6_l60", lambda s: RandomForestClassifier(n_estimators=120, max_depth=6, min_samples_leaf=60, n_jobs=-1, random_state=s)),
        ("RF_d8_l40", lambda s: RandomForestClassifier(n_estimators=120, max_depth=8, min_samples_leaf=40, n_jobs=-1, random_state=s)),
        ("LOG_C001", lambda s: LogisticRegression(C=0.005, max_iter=200)),
        ("LOG_C010", lambda s: LogisticRegression(C=0.10, max_iter=200)),
        ("HGB_d3_lr03", lambda s: HistGradientBoostingClassifier(max_iter=100, max_depth=3, learning_rate=0.03, random_state=s)),
        ("HGB_d4_lr05", lambda s: HistGradientBoostingClassifier(max_iter=100, max_depth=4, learning_rate=0.05, random_state=s)),
        ("LGB_d3_lr03", lambda s: lgb.LGBMClassifier(n_estimators=120, max_depth=3, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=s, verbose=-1, n_jobs=-1)),
        ("LGB_d5_lr05", lambda s: lgb.LGBMClassifier(n_estimators=120, max_depth=5, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=s, verbose=-1, n_jobs=-1)),
        ("XGB_d3_lr03", lambda s: xgb.XGBClassifier(n_estimators=120, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7, random_state=s, verbosity=0, n_jobs=-1)),
        ("XGB_d5_lr05", lambda s: xgb.XGBClassifier(n_estimators=120, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, random_state=s, verbosity=0, n_jobs=-1)),
    ]
    hp_ml_rows = []
    fn_map = {}
    for name, ctor in candidates:
        fn_map[name] = ctor
        clf = ctor(42)
        clf.fit(X_tr, y_tr)
        pv = clf.predict_proba(X_va)[:, 1]
        po = clf.predict_proba(X_oo)[:, 1]
        hp_ml_rows.append({
            "config": name,
            "val_auc": round(float(roc_auc_score(y_va, pv)), 4),
            "oos_auc": round(float(roc_auc_score(y_oo, po)), 4),
            "oos_brier": round(float(brier_score_loss(y_oo, po)), 5),
        })
    df_hpml = pd.DataFrame(hp_ml_rows).sort_values("val_auc", ascending=False)
    df_hpml.to_csv(OUT_DIR / "v971_ml_hyperparam_search.csv", index=False)
    print(df_hpml.head(6).to_string(index=False))

    # 5-Seed Stability on VAL-selected winner
    win_name = str(df_hpml.iloc[0]["config"])
    seed_aucs = []
    for sd in [7, 21, 42, 77, 101]:
        clf = fn_map[win_name](sd)
        clf.fit(X_tr, y_tr)
        seed_aucs.append(round(float(roc_auc_score(y_oo, clf.predict_proba(X_oo)[:, 1])), 5))
    seed_summary = {
        "val_selected_winner": win_name,
        "seeds": [7, 21, 42, 77, 101],
        "oos_aucs": seed_aucs,
        "mean_auc": round(float(np.mean(seed_aucs)), 5),
        "std_auc": round(float(np.std(seed_aucs, ddof=1)), 5),
        "min_auc": round(float(np.min(seed_aucs)), 5),
        "max_auc": round(float(np.max(seed_aucs)), 5),
    }
    print("5-SEED STABILITY:", seed_summary)

    # Save summary
    summary = {
        "version": "V9.7.1",
        "elapsed_sec": round(time.time() - t0, 2),
        "best_holding_period_by_sharpe_tcmb": df_hp.sort_values("sharpe_rf_tcmb", ascending=False).iloc[0].to_dict(),
        "best_capital_protection": df_cp.sort_values("sharpe_rf_tcmb", ascending=False).iloc[0].to_dict(),
        "ml_hparam_configs_tested": len(candidates),
        "ml_5seed_stability": seed_summary,
        "champion_promoted": 0,
    }
    (OUT_DIR / "v971_alpha_and_efficiency.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE in {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
