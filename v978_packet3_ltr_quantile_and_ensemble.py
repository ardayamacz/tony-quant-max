"""XTONY QUANT MAX V9.7.8 — PAKET 3, 5 & 7:
1. Learning-to-Rank (LightGBM LambdaRank & XGBoost Ranker) with exact daily query groups.
2. Return Distribution Quantile Modeling (Q10, Q50, Q90) with crossing check & empirical 80% coverage.
3. Controlled Ensemble & Soft Risk Penalty on ElasticNet (including VAL-selected eda76f9ce820!).
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import BayesianRidge, ElasticNet, Ridge

import lightgbm as lgb
import xgboost as xgb

import v960_alpha_ml_and_perf as v60
from v965_core_engines import build_tr_rf_daily, run_v965_backtest
from v967_aligned_lab import compute_aligned_labels
from v968_core_and_research import build_prediction_matrix
from v970_daily_divergence_and_indicators import compute_extra_indicators

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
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
    ml_cols = [fn for fn in all_feats.keys() if fn not in ("asymmetric_beta_63d", "downside_beta_63d", "dd_resilience_63d")]
    ml_dict = {fn: all_feats[fn] for fn in ml_cols}

    tr_days = np.where((dates_idx >= pd.Timestamp("2022-01-03")) & (dates_idx < pd.Timestamp("2024-01-01")))[0]
    oo_days = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]
    oos_start = int(oo_days[0])
    cost_rt = 0.0025

    X_tr_r, t_tr, s_tr = build_prediction_matrix(ml_dict, liq_mask, tr_days[::3])
    X_oo_r, t_oo, s_oo = build_prediction_matrix(ml_dict, liq_mask, oo_days)
    X_tr = np.nan_to_num(X_tr_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_oo = np.nan_to_num(X_oo_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    ok_tr = np.isfinite(lbl1["st_ret"][t_tr, s_tr])
    ok_oo = np.isfinite(lbl1["excess"][t_oo, s_oo]) & np.isfinite(lbl1["st_ret"][t_oo, s_oo])
    X_tr, t_tr, s_tr = X_tr[ok_tr], t_tr[ok_tr], s_tr[ok_tr]
    X_oo, t_oo, s_oo = X_oo[ok_oo], t_oo[ok_oo], s_oo[ok_oo]
    nr_tr = lbl1["st_ret"][t_tr, s_tr] - cost_rt
    nr_oo = lbl1["st_ret"][t_oo, s_oo] - cost_rt

    # Sort train by day for exact Learning-to-Rank query groups
    ord_tr = np.argsort(t_tr, kind="stable")
    X_tr, t_tr, s_tr, nr_tr = X_tr[ord_tr], t_tr[ord_tr], s_tr[ord_tr], nr_tr[ord_tr]
    _, grp_counts = np.unique(t_tr, return_counts=True)
    y_rel_tr = pd.Series(nr_tr).groupby(t_tr).transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False)).astype(np.int32).values

    # 1. LEARNING-TO-RANK (LightGBM LambdaRank & XGBoost Ranker)
    print("=== 1. LEARNING-TO-RANK (EXACT DAILY QUERY GROUPS) ===")
    ltr_models = [
        ("LGBM_LAMBDARANK", lgb.LGBMRanker(n_estimators=80, max_depth=4, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, objective="lambdarank", verbose=-1, n_jobs=-1, random_state=42)),
        ("XGB_RANK_PAIRWISE", xgb.XGBRanker(n_estimators=80, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, objective="rank:pairwise", n_jobs=-1, random_state=42)),
    ]
    ltr_rows = []
    for mname, rk in ltr_models:
        if "LGBM" in mname:
            rk.fit(X_tr, y_rel_tr, group=grp_counts.tolist())
        else:
            qid = np.repeat(np.arange(len(grp_counts)), grp_counts)
            rk.fit(X_tr, y_rel_tr, qid=qid)
        po = rk.predict(X_oo)
        pm = np.full((T, N), np.nan, dtype=np.float64)
        pm[t_oo, s_oo] = po
        ro = run_v965_backtest(pm, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx=oos_start, top_k=10, rebal_step=10, initial_capital=100_000.0, cost_one_way=0.00125)
        tmp = pd.DataFrame({"d": t_oo, "p": po, "r": nr_oo}).sort_values(["d", "p"], ascending=[True, False])
        p1 = tmp.groupby("d", sort=False).head(1)
        p5 = tmp.groupby("d", sort=False).head(5)
        ltr_rows.append({
            "model": mname,
            "top1_net_pos_pct": round(float((p1["r"] > 0).mean() * 100.0), 2),
            "top5_net_pos_pct": round(float((p5["r"] > 0).mean() * 100.0), 2),
            "top5_mean_net_pct": round(float(p5["r"].mean() * 100.0), 3),
            "oos_ret_pct": ro["ret_pct"], "mdd_pct": ro["mdd_pct"],
            "sharpe_rf0": ro["sharpe_rf0"], "reconcile_max_diff": ro["max_reconcile_diff_tl"],
        })
    df_ltr = pd.DataFrame(ltr_rows)
    df_ltr.to_csv(OUT_DIR / "v978_learning_to_rank.csv", index=False)
    print(df_ltr.to_string(index=False))

    # 2. QUANTILE RETURN DISTRIBUTION (Q10, Q50, Q90 — crossing & coverage check!)
    print("\n=== 2. RETURN DISTRIBUTION QUANTILE MODELING (Q10, Q50, Q90) ===")
    q_preds = {}
    for q in [0.10, 0.50, 0.90]:
        qm = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=60, max_depth=4, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_jobs=-1, random_state=42)
        qm.fit(X_tr, np.clip(nr_tr, -0.10, 0.10))
        q_preds[q] = qm.predict(X_oo)
    cross_10_50 = float(np.mean(q_preds[0.10] > q_preds[0.50]) * 100.0)
    cross_50_90 = float(np.mean(q_preds[0.50] > q_preds[0.90]) * 100.0)
    q10_s = np.minimum(q_preds[0.10], q_preds[0.50])
    q90_s = np.maximum(q_preds[0.90], q_preds[0.50])
    cov_80 = float(np.mean((nr_oo >= q10_s) & (nr_oo <= q90_s)) * 100.0)
    q_summary = {
        "n_oos_rows": int(len(nr_oo)),
        "raw_crossing_q10_gt_q50_pct": round(cross_10_50, 3),
        "raw_crossing_q50_gt_q90_pct": round(cross_50_90, 3),
        "sorted_interval_q10_q90_coverage_pct": round(cov_80, 2),
        "target_nominal_coverage_pct": 80.0,
        "mean_q10_pct": round(float(np.mean(q10_s) * 100.0), 3),
        "mean_q50_pct": round(float(np.mean(q_preds[0.50]) * 100.0), 3),
        "mean_q90_pct": round(float(np.mean(q90_s) * 100.0), 3),
    }
    print(json.dumps(q_summary, indent=2))
    (OUT_DIR / "v978_quantile_distribution.json").write_text(json.dumps(q_summary, indent=2), encoding="utf-8")

    # 3. CONTROLLED ENSEMBLE & SOFT RISK ON ELASTICNET (including VAL-selected eda76f9ce820!)
    print("\n=== 3. CONTROLLED ENSEMBLE & SOFT RISK ON ELASTICNET (rebal=10d, 100K TL, 25 bps RT) ===")
    en_val = ElasticNet(alpha=0.0005, l1_ratio=0.05, random_state=42, max_iter=1500).fit(X_tr, np.clip(nr_tr, -0.06, 0.06))
    en_02 = ElasticNet(alpha=0.0005, l1_ratio=0.20, random_state=42, max_iter=1500).fit(X_tr, np.clip(nr_tr, -0.10, 0.10))
    br = BayesianRidge().fit(X_tr, np.clip(nr_tr, -0.10, 0.10))
    rg = Ridge(alpha=500.0).fit(X_tr, np.clip(nr_tr, -0.10, 0.10))
    d976 = np.load(OUT_DIR / "v976_dual_engine_oos_signals.npz")
    p_crash = d976["crash_prob_oo"]
    p_win = d976["alpha_topdec_oo"]

    def rk(x: np.ndarray) -> np.ndarray:
        return pd.Series(x).groupby(t_oo).rank(pct=True).values - 0.5

    z_env = rk(en_val.predict(X_oo))
    z_en02 = rk(en_02.predict(X_oo))
    z_br = rk(br.predict(X_oo))
    z_rg = rk(rg.predict(X_oo))
    z_cr = rk(p_crash)
    z_wi = rk(p_win)

    ens_cfgs = [
        ("A_EN_VAL_SEL_NO_BRAKE", z_env, dict()),
        ("B_EN_L1_02_NO_BRAKE", z_en02, dict()),
        ("C_LINEAR_ENS_EN_BR_RG", (z_en02 + z_br + z_rg) / 3.0, dict()),
        ("D_EN_SOFT_LINEAR_CRASH_015", z_en02 - 0.15 * z_cr, dict()),
        ("E_EN_SOFT_NONLIN_CRASH2", z_en02 - 0.35 * (p_crash ** 2), dict()),
        ("F_EN_PLUS_WIN_PLUS_SOFT_CR", 0.60 * z_en02 + 0.25 * z_wi - 0.15 * z_cr, dict()),
        ("G_EN_VAL_SOFT_NONLIN_CRASH2", z_env - 0.35 * (p_crash ** 2), dict()),
        ("H_EN_VT18_DDB10_18", z_en02, dict(vol_target_ann=0.18, dd_brake_soft=0.10, dd_brake_hard=0.18)),
        ("I_EN_SOFT_CR2_VT18_DDB10_18", z_en02 - 0.35 * (p_crash ** 2), dict(vol_target_ann=0.18, dd_brake_soft=0.10, dd_brake_hard=0.18)),
    ]
    e_rows = []
    for ename, sc, kw in ens_cfgs:
        pm = np.full((T, N), np.nan, dtype=np.float64)
        pm[t_oo, s_oo] = sc
        ro = run_v965_backtest(pm, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx=oos_start, top_k=10, rebal_step=10, initial_capital=100_000.0, cost_one_way=0.00125, **kw)
        e_rows.append({
            "variant": ename, "oos_ret_pct": ro["ret_pct"], "cagr_pct": ro["cagr_pct"],
            "mdd_pct": ro["mdd_pct"], "sharpe_rf0": ro["sharpe_rf0"], "sharpe_tcmb": ro["sharpe_rf_tcmb"],
            "down_pos_pct": ro["down_pos_pct"], "down_beat_pct": ro["down_beat_pct"],
            "turnover_ann_pct": ro["turnover_ann_pct"], "total_costs_tl": ro["total_costs_tl"],
            "reconcile_max_diff": ro["max_reconcile_diff_tl"],
        })
    df_e = pd.DataFrame(e_rows)
    df_e.to_csv(OUT_DIR / "v978_elasticnet_ensemble_soft_risk.csv", index=False)
    print(df_e.to_string(index=False))
    print(f"\nDONE in {round(time.time() - t0, 2)}s")


if __name__ == "__main__":
    main()
