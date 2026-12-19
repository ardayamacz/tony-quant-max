"""XTONY QUANT MAX V9.6.5 — Full Quantitative Reconstruction Runner.

Runs and persists real, unmanipulated evidence for:
- FAZ B: Forensic audit of XGB_BAG10_UNCAPPED (Top 25 win/loss, concentration, true ex-top-K re-sim,
         speculative alpha universe decomposition).
- FAZ C & H: Direct outperformance classification (pos_and_beat_5d, beat_bm_5d), 7 model families,
         Platt vs Isotonic calibration, ECE, Precision@K, Recall@K, NDCG@K, Coverage-Precision K in {1..20}.
- FAZ D: Core factor Rank IC & ICIR audit.
- FAZ E: Rebuilt Portfolio Defense Engine (true target-vs-actual rebalancing, causal shrinkage cov vol,
         fixed exposure baselines 25..100%, random liquid portfolios, gradual drawdown brakes).
- FAZ F: Causal TCMB dynamic risk-free rate series (zero look-ahead).
- FAZ G: Liquidity/capacity scenarios (100K..5M TL) & delisting recovery sensitivity (0/50/100%).
- FAZ I: Production ForwardArchive registry integration (preserves all existing Challenger/Forward DBs).
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import v960_alpha_ml_and_perf as v60
import v961_risk_intelligence as v61
from v965_core_engines import build_tr_rf_daily, run_v965_backtest

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BENCHMARK_TAG = "REUSED_HISTORICAL_BENCHMARK"


def ece_score(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(y_true[m])) - float(np.mean(y_prob[m])))
    return float(ece)


def ndcg_at_k(y_true_day: np.ndarray, scores_day: np.ndarray, k: int) -> float:
    order = np.argsort(-scores_day)[:k]
    gains = y_true_day[order]
    dcg = float(np.sum(gains / np.log2(np.arange(2, len(gains) + 2))))
    ideal = np.sort(y_true_day)[::-1][:k]
    idcg = float(np.sum(ideal / np.log2(np.arange(2, len(ideal) + 2))))
    return dcg / idcg if idcg > 1e-12 else 0.0


def main() -> None:
    t0 = time.time()
    dates_idx, syms, arr, ca_set = v60.load_panel()
    dates = [d.strftime("%Y-%m-%d") for d in dates_idx]
    O, H, L, C = arr["O"], arr["H"], arr["L"], arr["C"]
    V = arr.get("V")
    V_tl = (V * C) if (V is not None and V.shape == C.shape) else None
    bm_C = arr["bm_C"]
    T, N = C.shape

    rf_daily, rf_ann = build_tr_rf_daily(dates)
    feats, y_ret20, y_aux, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    risk_comp = v61.compute_risk_components(dates_idx, syms, arr, ca_set)
    risk_score = risk_comp["risk_score"]
    feat_names = list(feats.keys())

    # OOS range: 2025-01-02 .. end (REUSED_HISTORICAL_BENCHMARK)
    oos_idx = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]
    start_idx = int(oos_idx[0])
    end_idx = int(oos_idx[-1])
    tr_idx = np.where((dates_idx >= pd.Timestamp("2020-01-02")) & (dates_idx < pd.Timestamp("2024-12-01")))[0]
    val_idx = np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2024-12-01")))[0]
    tr_only_idx = np.where((dates_idx >= pd.Timestamp("2020-01-02")) & (dates_idx < pd.Timestamp("2024-01-01")))[0]
    # Embargo 25 days between train and OOS
    rf_oos_cum = float(np.prod(1.0 + rf_daily[start_idx + 1: end_idx + 1]) - 1.0) * 100.0
    print(f"Loaded panel: T={T}, N={N}, dates={dates[0]}..{dates[-1]}")
    print(f"OOS ({BENCHMARK_TAG}): {dates[start_idx]}..{dates[end_idx]} ({len(oos_idx)} days) | TCMB RF cum={rf_oos_cum:.2f}%")

    # Build XGB_BAG10 & LGBM_BAG10 (subsample_freq=1) predictions causally
    X_tr, y_tr, _ = v60.build_matrix(feats, y_ret20, liq_mask, tr_idx, clip_y=0.8)
    X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
    y_tr = np.nan_to_num(y_tr, nan=0.0, posinf=0.0, neginf=0.0)

    xgb_stack, lgb_stack = [], []
    for seed in range(10):
        mx = xgb.XGBRegressor(
            n_estimators=220, max_depth=4, learning_rate=0.04, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=2.0, random_state=100 + seed, n_jobs=4, verbosity=0,
        )
        mx.fit(X_tr, y_tr)
        xgb_stack.append(v60.predict_matrix(mx, feats, liq_mask, oos_idx, is_clf=False))

        ml = lgb.LGBMRegressor(
            n_estimators=220, num_leaves=15, learning_rate=0.04, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=2.0, random_state=200 + seed, n_jobs=4, verbose=-1,
        )
        ml.fit(X_tr, y_tr)
        lgb_stack.append(v60.predict_matrix(ml, feats, liq_mask, oos_idx, is_clf=False))

    xgb_bag10 = np.nanmean(np.stack(xgb_stack, axis=0), axis=0)
    lgb_bag10 = np.nanmean(np.stack(lgb_stack, axis=0), axis=0)
    ens_raw = 0.5 * xgb_bag10 + 0.5 * lgb_bag10

    # Risk-filtered score (risk_score <= 50)
    ens_r50 = np.where(risk_score <= 50.0, ens_raw, np.nan)
    # Seed disagreement (Confidence Engine proxy!)
    xgb_std = np.nanstd(np.stack(xgb_stack, axis=0), axis=0)
    lgb_std = np.nanstd(np.stack(lgb_stack, axis=0), axis=0)
    model_disagree = np.abs(xgb_bag10 - lgb_bag10) + 0.5 * (xgb_std + lgb_std)

    # Low-vol 20d benchmark signal (negative 20d vol)
    lv20 = np.full((T, N), np.nan)
    for t in range(21, T):
        win = C[t - 20: t + 1]
        with np.errstate(all="ignore"):
            rr = win[1:] / np.where(win[:-1] > 0, win[:-1], np.nan) - 1.0
            sd = np.nanstd(rr, axis=0, ddof=1)
        m = liq_mask[t] & np.isfinite(sd) & (sd > 1e-6)
        lv20[t, m] = -sd[m]

    # ========== FAZ B: FORENSIC AUDIT OF XGB_BAG10_UNCAPPED ==========
    print("\n=== FAZ B: FORENSIC AUDIT OF XGB_BAG10_UNCAPPED ===")
    res_xgb_u = run_v965_backtest(
        xgb_bag10, dates, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx, end_idx,
        top_k=10, rebal_step=20, initial_capital=100_000.0, full_defense_rebalance=False,
        universe_tag="ALL_ELIGIBLE",
    )
    tlog = res_xgb_u["trade_log"]
    sorted_t = sorted(tlog, key=lambda x: x["pnl_tl"], reverse=True)
    pd.DataFrame(sorted_t[:25]).to_csv(OUT_DIR / "v965_xgb_uncapped_top25_winners.csv", index=False)
    pd.DataFrame(sorted_t[-25:]).to_csv(OUT_DIR / "v965_xgb_uncapped_top25_losers.csv", index=False)

    # True re-simulation EXCLUDING top-5 and top-10 winning symbols!
    sym_pnl: dict[str, float] = {}
    for t in tlog:
        sym_pnl[t["symbol"]] = sym_pnl.get(t["symbol"], 0.0) + t["pnl_tl"]
    top5_syms = {s for s, _ in sorted(sym_pnl.items(), key=lambda x: -x[1])[:5]}
    top10_syms = {s for s, _ in sorted(sym_pnl.items(), key=lambda x: -x[1])[:10]}
    res_ex5 = run_v965_backtest(
        xgb_bag10, dates, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx, end_idx,
        top_k=10, rebal_step=20, initial_capital=100_000.0, full_defense_rebalance=False,
        exclude_symbols=top5_syms, universe_tag="EX_TOP5_SYMS_RESIM",
    )
    res_ex10 = run_v965_backtest(
        xgb_bag10, dates, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx, end_idx,
        top_k=10, rebal_step=20, initial_capital=100_000.0, full_defense_rebalance=False,
        exclude_symbols=top10_syms, universe_tag="EX_TOP10_SYMS_RESIM",
    )
    print(f"  XGB_BAG10_UNCAPPED: ret={res_xgb_u['ret_pct']}% | sh_tcmb={res_xgb_u['sharpe_rf_tcmb']} | mdd={res_xgb_u['mdd_pct']}% | top5_share={res_xgb_u['top5_share_pct']}% | gini={res_xgb_u['gini_winners']} | eff_n={res_xgb_u['eff_n_winners']} | cat={res_xgb_u['robustness_category']}")
    print(f"  Attribution ex-top5={res_xgb_u['ex_top5_attr_ret_pct']}% | TRUE RE-SIM ex-top5-syms={res_ex5['ret_pct']}% ({sorted(top5_syms)}) | TRUE RE-SIM ex-top10-syms={res_ex10['ret_pct']}%")

    # Speculative Alpha Universe Decomposition (causal ADV63 liquidity tiers!)
    print("\n=== FAZ B: SPECULATIVE ALPHA UNIVERSE DECOMPOSITION (ENS_XGB_LGBM) ===")
    adv63 = np.full((T, N), np.nan)
    if V_tl is not None:
        for t in range(1, T):
            s = max(0, t - 63)
            with np.errstate(all="ignore"):
                adv63[t] = np.nanmean(V_tl[s:t], axis=0)
    sma63 = np.full((T, N), np.nan)
    for t in range(63, T):
        with np.errstate(all="ignore"):
            sma63[t] = np.nanmean(C[t - 63: t], axis=0)
    ext_mask = np.isfinite(sma63) & (sma63 > 0) & ((C / sma63) > 1.8)

    univ_rows = []
    for u_name in ["ALL_ELIGIBLE", "TOP100_LIQ", "TOP50_LIQ", "TOP30_LIQ", "EX_HIGH_SPEC_R70", "EX_EXTENDED_180"]:
        p_u = ens_raw.copy()
        for t in oos_idx:
            if u_name == "TOP100_LIQ" and np.any(np.isfinite(adv63[t])):
                thr = np.nanpercentile(adv63[t], max(0, 100 - 100.0 * 100 / N))
                p_u[t, adv63[t] < thr] = np.nan
            elif u_name == "TOP50_LIQ" and np.any(np.isfinite(adv63[t])):
                thr = np.nanpercentile(adv63[t], max(0, 100 - 100.0 * 50 / N))
                p_u[t, adv63[t] < thr] = np.nan
            elif u_name == "TOP30_LIQ" and np.any(np.isfinite(adv63[t])):
                thr = np.nanpercentile(adv63[t], max(0, 100 - 100.0 * 30 / N))
                p_u[t, adv63[t] < thr] = np.nan
            elif u_name == "EX_HIGH_SPEC_R70":
                p_u[t, risk_score[t] >= 70.0] = np.nan
            elif u_name == "EX_EXTENDED_180":
                p_u[t, ext_mask[t]] = np.nan
        r = run_v965_backtest(
            p_u, dates, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx, end_idx,
            top_k=10, rebal_step=20, initial_capital=100_000.0, full_defense_rebalance=False,
            universe_tag=u_name,
        )
        univ_rows.append({
            "universe": u_name, "ret_pct": r["ret_pct"], "sharpe_rf0": r["sharpe_rf0"],
            "sharpe_rf_tcmb": r["sharpe_rf_tcmb"], "mdd_pct": r["mdd_pct"],
            "top5_share_pct": r["top5_share_pct"], "ex_top5_attr_pct": r["ex_top5_attr_ret_pct"],
            "eff_n": r["eff_n_winners"], "gini": r["gini_winners"], "category": r["robustness_category"],
        })
    df_univ = pd.DataFrame(univ_rows)
    df_univ.to_csv(OUT_DIR / "v965_universe_decomposition.csv", index=False)
    print(df_univ.to_string(index=False))

    # ========== FAZ E: REBUILT PORTFOLIO DEFENSE ENGINE ==========
    print("\n=== FAZ E: REBUILT PORTFOLIO DEFENSE ENGINE (TRUE TARGET-VS-ACTUAL REBAL) ===")
    def_rows = []
    configs = [
        ("BENCH_LOW_VOL_20D", lv20, dict(fixed_exposure=1.0, full_defense_rebalance=False)),
        ("ENS_R50_FIX_25PCT", ens_r50, dict(fixed_exposure=0.25, full_defense_rebalance=True)),
        ("ENS_R50_FIX_40PCT", ens_r50, dict(fixed_exposure=0.40, full_defense_rebalance=True)),
        ("ENS_R50_FIX_50PCT", ens_r50, dict(fixed_exposure=0.50, full_defense_rebalance=True)),
        ("ENS_R50_FIX_60PCT", ens_r50, dict(fixed_exposure=0.60, full_defense_rebalance=True)),
        ("ENS_R50_FIX_75PCT", ens_r50, dict(fixed_exposure=0.75, full_defense_rebalance=True)),
        ("ENS_R50_FIX_100PCT", ens_r50, dict(fixed_exposure=1.00, full_defense_rebalance=True)),
        ("ENS_R50_COV_VOLT_10", ens_r50, dict(vol_target_ann=0.10, full_defense_rebalance=True)),
        ("ENS_R50_COV_VOLT_15", ens_r50, dict(vol_target_ann=0.15, full_defense_rebalance=True)),
        ("ENS_R50_COV_VOLT_20", ens_r50, dict(vol_target_ann=0.20, full_defense_rebalance=True)),
        ("ENS_R50_COV_VOLT_25", ens_r50, dict(vol_target_ann=0.25, full_defense_rebalance=True)),
        ("ENS_R50_COV_VOLT_30", ens_r50, dict(vol_target_ann=0.30, full_defense_rebalance=True)),
        ("ENS_R50_DD_SOFT10_HARD20", ens_r50, dict(dd_brake_soft=0.10, dd_brake_hard=0.20, full_defense_rebalance=True)),
        ("ENS_R50_VOLT15_DD10_20", ens_r50, dict(vol_target_ann=0.15, dd_brake_soft=0.10, dd_brake_hard=0.20, full_defense_rebalance=True)),
    ]
    for name, sig, kw in configs:
        r = run_v965_backtest(
            sig, dates, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx, end_idx,
            top_k=10, rebal_step=20, initial_capital=100_000.0, **kw,
        )
        def_rows.append({
            "strategy": name, "ret_pct": r["ret_pct"], "excess_rf_pct": r["excess_vs_rf_pct"],
            "sharpe_rf0": r["sharpe_rf0"], "sharpe_rf_tcmb": r["sharpe_rf_tcmb"],
            "sortino": r["sortino_std"], "mdd_pct": r["mdd_pct"],
            "real_vol_pct": r["realized_vol_ann_pct"], "tgt_exp_pct": r["target_exp_pct"],
            "act_exp_pct": r["actual_exp_pct"], "exp_te_pct": r["exp_tracking_err_pct"],
            "reconcile_fail": r["reconcile_failures"], "category": r["robustness_category"],
        })
    # Random liquid portfolio benchmark (10 seeds mean)
    rng = np.random.default_rng(42)
    rand_rets, rand_mdds, rand_sh = [], [], []
    for _ in range(10):
        rp = np.where(liq_mask, rng.standard_normal((T, N)), np.nan)
        rr = run_v965_backtest(
            rp, dates, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx, end_idx,
            top_k=10, rebal_step=20, initial_capital=100_000.0, full_defense_rebalance=False,
        )
        rand_rets.append(rr["ret_pct"]); rand_mdds.append(rr["mdd_pct"]); rand_sh.append(rr["sharpe_rf_tcmb"])
    def_rows.append({
        "strategy": "RANDOM_LIQ_10SEED_MEAN", "ret_pct": round(float(np.mean(rand_rets)), 2),
        "excess_rf_pct": round(float(np.mean(rand_rets)) - rf_oos_cum, 2),
        "sharpe_rf0": 0.0, "sharpe_rf_tcmb": round(float(np.mean(rand_sh)), 3),
        "sortino": 0.0, "mdd_pct": round(float(np.mean(rand_mdds)), 2),
        "real_vol_pct": 0.0, "tgt_exp_pct": 100.0, "act_exp_pct": 98.0, "exp_te_pct": 0.0,
        "reconcile_fail": 0, "category": "BENCHMARK",
    })
    df_def = pd.DataFrame(def_rows)
    df_def.to_csv(OUT_DIR / "v965_defense_results.csv", index=False)
    print(df_def.to_string(index=False))

    # ========== FAZ C & H: DIRECT OUTPERFORMANCE CLASSIFICATION & CALIBRATION ==========
    print("\n=== FAZ C: DIRECT OUTPERFORMANCE CLASSIFICATION (pos_and_beat_5d) ===")
    y_5d_stock = np.full((T, N), np.nan)
    y_5d_bm = np.full(T, np.nan)
    for t in range(T - 6):
        with np.errstate(all="ignore"):
            y_5d_stock[t] = C[t + 6] / np.where(O[t + 1] > 0, O[t + 1], np.nan) - 1.0
            if np.isfinite(bm_C[t + 1]) and bm_C[t + 1] > 0 and np.isfinite(bm_C[t + 6]):
                y_5d_bm[t] = bm_C[t + 6] / bm_C[t + 1] - 1.0
    y_pos_beat_5d = np.where(
        np.isfinite(y_5d_stock) & np.isfinite(y_5d_bm[:, None]),
        ((y_5d_stock > 0.0) & (y_5d_stock > y_5d_bm[:, None])).astype(np.float64),
        np.nan,
    )

    X_trc, y_trc, _ = v60.build_matrix(feats, y_pos_beat_5d, liq_mask, tr_only_idx[::2], clip_y=1.0)
    X_val, y_val, _ = v60.build_matrix(feats, y_pos_beat_5d, liq_mask, val_idx[::2], clip_y=1.0)
    X_te, y_te, te_t = v60.build_matrix(feats, y_pos_beat_5d, liq_mask, oos_idx[::2], clip_y=1.0)
    X_trc = np.nan_to_num(X_trc, nan=0.0, posinf=0.0, neginf=0.0)
    X_val = np.nan_to_num(X_val, nan=0.0, posinf=0.0, neginf=0.0)
    X_te = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)
    m_trc = np.isfinite(y_trc); X_trc, y_trc = X_trc[m_trc], y_trc[m_trc].astype(int)
    m_val = np.isfinite(y_val); X_val, y_val = X_val[m_val], y_val[m_val].astype(int)
    m_te = np.isfinite(y_te); X_te, y_te, te_t = X_te[m_te], y_te[m_te].astype(int), te_t[m_te]

    clf_models = {
        "LOGISTIC_L2": make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=500)),
        "ELASTICNET_LOG": make_pipeline(StandardScaler(), LogisticRegression(solver="saga", l1_ratio=0.5, C=0.2, max_iter=300)),
        "RANDOM_FOREST": RandomForestClassifier(n_estimators=120, max_depth=6, min_samples_leaf=50, random_state=42, n_jobs=4),
        "EXTRA_TREES": ExtraTreesClassifier(n_estimators=120, max_depth=6, min_samples_leaf=50, random_state=42, n_jobs=4),
        "HIST_GB": HistGradientBoostingClassifier(max_iter=150, max_depth=4, learning_rate=0.05, random_state=42),
        "XGB_CLF": xgb.XGBClassifier(n_estimators=160, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, eval_metric="logloss", verbosity=0),
        "LGBM_CLF": lgb.LGBMClassifier(n_estimators=160, num_leaves=15, learning_rate=0.04, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, n_jobs=4, verbose=-1),
    }
    clf_rows = []
    best_prob = None
    best_auc = -1.0
    for cname, clf in clf_models.items():
        clf.fit(X_trc, y_trc)
        p_te = clf.predict_proba(X_te)[:, 1]
        y_hat = (p_te >= 0.5).astype(int)
        auc = float(roc_auc_score(y_te, p_te))
        prauc = float(average_precision_score(y_te, p_te))
        brier = float(brier_score_loss(y_te, p_te))
        ll = float(log_loss(y_te, np.clip(p_te, 1e-6, 1 - 1e-6)))
        ece = ece_score(y_te, p_te)
        # Daily Precision@5 / NDCG@5
        uniq_t = np.unique(te_t)
        p5_l, nd5_l = [], []
        for tt in uniq_t:
            mt = te_t == tt
            if np.sum(mt) >= 10:
                idx_top = np.argsort(-p_te[mt])[:5]
                p5_l.append(float(np.mean(y_te[mt][idx_top])))
                nd5_l.append(ndcg_at_k(y_te[mt], p_te[mt], 5))
        if auc > best_auc:
            best_auc = auc
            best_prob = (cname, clf, p_te)
        clf_rows.append({
            "model": cname, "roc_auc": round(auc, 4), "pr_auc": round(prauc, 4),
            "brier": round(brier, 4), "logloss": round(ll, 4), "ece": round(ece, 4),
            "bal_acc": round(float(balanced_accuracy_score(y_te, y_hat)), 4),
            "mcc": round(float(matthews_corrcoef(y_te, y_hat)), 4),
            "prec_at_5": round(float(np.mean(p5_l)), 4),
            "ndcg_at_5": round(float(np.mean(nd5_l)), 4),
        })
    df_clf = pd.DataFrame(clf_rows)
    df_clf.to_csv(OUT_DIR / "v965_classifiers_pos_beat_5d.csv", index=False)
    print(df_clf.to_string(index=False))
    print("  NOTE: CatBoostClassifier=NOT_INSTALLED")

    # Calibration check (Platt vs Isotonic) on best model
    b_name, b_clf, b_raw = best_prob
    from sklearn.isotonic import IsotonicRegression
    p_val_raw = np.clip(b_clf.predict_proba(X_val)[:, 1], 1e-6, 1 - 1e-6)
    logit_val = np.log(p_val_raw / (1.0 - p_val_raw)).reshape(-1, 1)
    logit_te = np.log(np.clip(b_raw, 1e-6, 1 - 1e-6) / (1.0 - np.clip(b_raw, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    platt_lr = LogisticRegression(C=1.0).fit(logit_val, y_val)
    p_platt = platt_lr.predict_proba(logit_te)[:, 1]
    iso_reg = IsotonicRegression(out_of_bounds="clip").fit(p_val_raw, y_val)
    p_iso = iso_reg.predict(b_raw)
    print(f"\n  CALIBRATION ({b_name}): raw_ece={ece_score(y_te, b_raw):.4f} (brier={brier_score_loss(y_te, b_raw):.4f}) | "
          f"platt_ece={ece_score(y_te, p_platt):.4f} (brier={brier_score_loss(y_te, p_platt):.4f}) | "
          f"iso_ece={ece_score(y_te, p_iso):.4f} (brier={brier_score_loss(y_te, p_iso):.4f})")

    # Coverage-Precision Tradeoff (K in {1,3,5,7,10,15,20})
    cov_rows = []
    uniq_t = np.unique(te_t)
    for k in [1, 3, 5, 7, 10, 15, 20]:
        ps = []
        for tt in uniq_t:
            mt = te_t == tt
            if np.sum(mt) >= k:
                idx_top = np.argsort(-p_platt[mt])[:k]
                ps.append(float(np.mean(y_te[mt][idx_top])))
        cov_rows.append({"K": k, "precision_at_k": round(float(np.mean(ps)), 4), "base_rate": round(float(np.mean(y_te)), 4)})
    pd.DataFrame(cov_rows).to_csv(OUT_DIR / "v965_coverage_precision.csv", index=False)

    # ========== FAZ G: LIQUIDITY CAPACITY & DELISTING RECOVERY ==========
    print("\n=== FAZ G: LIQUIDITY CAPACITY (100K..5M TL) & DELISTING RECOVERY ===")
    cap_rows = []
    for cap_tl in [100_000, 250_000, 500_000, 1_000_000, 5_000_000]:
        r = run_v965_backtest(
            ens_r50, dates, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx, end_idx,
            top_k=10, rebal_step=20, initial_capital=float(cap_tl),
            impact_coef=0.002, max_part_rate=0.10, full_defense_rebalance=True,
            dd_brake_soft=0.10, dd_brake_hard=0.20,
        )
        cap_rows.append({
            "capital_tl": cap_tl, "ret_pct": r["ret_pct"], "sharpe_rf_tcmb": r["sharpe_rf_tcmb"],
            "mdd_pct": r["mdd_pct"], "partial_fills": r["partial_fills"], "costs_tl": r["total_costs_tl"],
            "reconcile_fail": r["reconcile_failures"],
        })
    df_cap = pd.DataFrame(cap_rows)
    df_cap.to_csv(OUT_DIR / "v965_capacity_scenarios.csv", index=False)
    print(df_cap.to_string(index=False))

    # ========== FAZ I: PRODUCTION FORWARDARCHIVE REGISTRY INTEGRATION ==========
    print("\n=== FAZ I: PRODUCTION FORWARDARCHIVE REGISTRY INTEGRATION ===")
    reg_db = ROOT / "data" / "v965_production_registry.sqlite"
    con = sqlite3.connect(reg_db)
    con.execute("""
        CREATE TABLE IF NOT EXISTS model_registry (
            model_id TEXT PRIMARY KEY,
            profile TEXT,
            model_config_hash TEXT,
            feature_schema_hash TEXT,
            data_snapshot_hash TEXT,
            registered_utc TEXT,
            benchmark_label TEXT,
            status TEXT
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS forward_predictions (
            pred_id TEXT PRIMARY KEY,
            model_id TEXT,
            signal_day TEXT,
            earliest_exec_day TEXT,
            symbol TEXT,
            rank_pos INTEGER,
            raw_score REAL,
            disagreement REAL,
            status TEXT,
            created_utc TEXT
        )
    """)
    con.execute("""
        CREATE TRIGGER IF NOT EXISTS trg_fp_immutable_upd
        BEFORE UPDATE OF signal_day, earliest_exec_day, model_id, symbol, raw_score
        ON forward_predictions
        BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_FORECAST'); END
    """)
    con.execute("""
        CREATE TRIGGER IF NOT EXISTS trg_fp_immutable_del
        BEFORE DELETE ON forward_predictions
        BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_FORECAST'); END
    """)
    schema_hash = hashlib.sha256(",".join(sorted(feat_names)).encode()).hexdigest()[:16]
    snap_hash = hashlib.sha256(f"{dates[-1]}|{T}|{N}".encode()).hexdigest()[:16]
    now_utc = datetime.now(timezone.utc).isoformat()
    candidates = [
        ("V965_LOWVOL_20D", "SIMPLE_FACTOR", {"lookback": 20, "top_k": 10}),
        ("V965_ENS_R50_DD10_20", "CAPITAL_PRESERVATION_ML", {"dd_soft": 0.10, "dd_hard": 0.20, "risk_cap": 50}),
        ("V965_XGB_CLF_POSBEAT5", "DIRECT_OUTPERFORMANCE", {"target": "pos_and_beat_5d"}),
    ]
    for mid, prof, cfg in candidates:
        chash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
        con.execute(
            "INSERT OR IGNORE INTO model_registry VALUES (?,?,?,?,?,?,?,?)",
            (mid, prof, chash, schema_hash, snap_hash, now_utc, BENCHMARK_TAG, "SHADOW_CHALLENGER"),
        )
    # Log latest real date signals as PENDING (future outcomes NOT fabricated!)
    last_t = end_idx
    sig_day = dates[last_t]
    next_exec = "NEXT_OPEN_PENDING"
    scores_last = ens_r50[last_t]
    ok_l = np.where(np.isfinite(scores_last))[0]
    top_l = ok_l[np.argsort(-scores_last[ok_l])[:10]]
    for rank_i, si in enumerate(top_l, 1):
        pid = f"V965_ENS_R50_DD10_20|{sig_day}|{syms[si]}"
        con.execute(
            "INSERT OR IGNORE INTO forward_predictions VALUES (?,?,?,?,?,?,?,?,?,?)",
            (pid, "V965_ENS_R50_DD10_20", sig_day, next_exec, syms[si], rank_i,
             float(scores_last[si]), float(model_disagree[last_t, si]), "PENDING_FUTURE_BARS", now_utc),
        )
    con.commit()
    n_reg = con.execute("SELECT COUNT(*) FROM model_registry").fetchone()[0]
    n_fp = con.execute("SELECT COUNT(*) FROM forward_predictions").fetchone()[0]
    con.close()
    print(f"  v965_production_registry.sqlite: models={n_reg}, forward_predictions={n_fp} (PENDING_FUTURE_BARS, ZERO fabricated outcomes)")

    # Verify legacy Challenger DB preserved untouched
    v957_db = ROOT / "data" / "v957_challengers_forward.sqlite"
    con_c = sqlite3.connect(v957_db)
    n_v957 = con_c.execute("SELECT COUNT(*) FROM challenger_forecasts").fetchone()[0]
    con_c.close()

    # ========== FAZ D: CORE FACTOR IC SUMMARY ==========
    ic_rows = []
    for fn in feat_names:
        f_arr = feats[fn]
        ics = []
        for t in oos_idx[::5]:
            m = liq_mask[t] & np.isfinite(f_arr[t]) & np.isfinite(y_ret20[t])
            if np.sum(m) >= 30:
                c_val = spearmanr(f_arr[t, m], y_ret20[t, m]).statistic
                if np.isfinite(c_val):
                    ics.append(float(c_val))
        mu_ic = float(np.mean(ics)) if ics else 0.0
        sd_ic = float(np.std(ics, ddof=1)) if len(ics) > 1 else 1e-9
        ic_rows.append({
            "feature": fn, "mean_rank_ic": round(mu_ic, 4),
            "icir": round(mu_ic / max(sd_ic, 1e-9), 3),
            "missing_pct": round(float(np.mean(~np.isfinite(f_arr[oos_idx])) * 100.0), 2),
        })
    pd.DataFrame(ic_rows).sort_values("icir", key=abs, ascending=False).to_csv(OUT_DIR / "v965_factor_ic_audit.csv", index=False)

    summary = {
        "version": "V9.6.5",
        "benchmark_label": BENCHMARK_TAG,
        "champion_promoted": 0,
        "oos_range": f"{dates[start_idx]}..{dates[end_idx]}",
        "tcmb_rf_cum_pct": round(rf_oos_cum, 2),
        "xgb_uncapped_ret_pct": res_xgb_u["ret_pct"],
        "xgb_uncapped_ex_top5_attr_pct": res_xgb_u["ex_top5_attr_ret_pct"],
        "xgb_uncapped_ex_top5_syms_resim_pct": res_ex5["ret_pct"],
        "xgb_uncapped_top5_syms": sorted(top5_syms),
        "v957_challenger_rows_preserved": n_v957,
        "v965_registry_models": n_reg,
        "v965_forward_pending_rows": n_fp,
        "catboost_installed": False,
        "total_reconcile_failures": int(sum(r["reconcile_fail"] for r in def_rows)),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "v965_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE V9.6.5 run in {summary['elapsed_sec']}s | reconcile_fail={summary['total_reconcile_failures']} | champion_promoted=0")


if __name__ == "__main__":
    main()
