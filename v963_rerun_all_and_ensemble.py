"""XTONY V9.6.3 — FAZ B/C/D: Full Event-Driven Rerun, V9.6.2 vs V9.6.3 Diff,
BAG3/BAG5/BAG10/BAG20 Seed Stability, Multi-Model LTR Ensemble & Daily Equity Curves.

All historical results (2025-01-02..2026-12-17) are explicitly tagged REUSED_HISTORICAL_BENCHMARK.
Zero Champion promotion (`champion_promoted=0`).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import lightgbm as lgb
import xgboost as xgb

from v960_alpha_ml_and_perf import (
    load_panel,
    compute_features,
    build_matrix,
    TRAIN_END,
    OOS_START,
    PURGE_SESSIONS,
    FACTOR_COLS,
)
from v961_risk_intelligence import compute_risk_components
from v962_forensic_audit_and_validation import build_rank_data, predict_matrix
from v963_event_driven_engine import run_event_driven_backtest
from v963_reference_sim import reference_simulate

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

    # Mask strictly using day <= t liquidity
    def liq_only(m: np.ndarray) -> np.ndarray:
        return np.where(liq_mask, m, np.nan)

    # 1. Train classic ML baselines (strictly on purged TRAIN)
    X_tr, y_tr, _ = build_matrix(feats, y_exc_20, liq_mask, train_idx[::2])
    y_tr_bin = (y_tr > 0.0).astype(int)
    ridge = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=500.0))]).fit(X_tr, y_tr)
    logit = Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=0.1, max_iter=500))]).fit(X_tr, y_tr_bin)
    p_ridge = predict_matrix(ridge, feats, liq_mask, oos_idx)
    p_logit = np.full_like(C, np.nan)
    for t in oos_idx:
        idx = np.where(liq_mask[t])[0]
        if len(idx) < 10:
            continue
        mat = np.column_stack([feats[c][t, idx] for c in FACTOR_COLS])
        keep = np.isfinite(mat).sum(axis=1) >= 12
        if keep.sum() >= 5:
            p_logit[t, idx[keep]] = logit.predict_proba(np.where(np.isfinite(mat[keep]), mat[keep], 0.0))[:, 1]

    # 2. Train XGBRanker across 20 pre-specified fixed seeds (BAG3 / BAG5 / BAG10 / BAG20)
    seeds_20 = [42, 7, 13, 99, 2025, 101, 202, 303, 404, 505, 606, 707, 808, 909, 111, 222, 333, 444, 555, 666]
    X_rk, y_rk, g_rk = build_rank_data(feats, y_exc_20, liq_mask, train_idx)

    xgb_rank_stack = []
    lgb_rank_stack = []
    t_tr0 = time.perf_counter()
    for i, sd in enumerate(seeds_20):
        xm = xgb.XGBRanker(
            objective="rank:ndcg", n_estimators=120, max_depth=3, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, random_state=sd, n_jobs=2, verbosity=0,
        )
        xm.fit(X_rk, y_rk, group=g_rk)
        xgb_rank_stack.append(cs_rank(predict_matrix(xm, feats, liq_mask, oos_idx)))
        if i < 10:
            lm = lgb.LGBMRanker(
                n_estimators=120, max_depth=3, num_leaves=7, learning_rate=0.03,
                min_child_samples=80, subsample=0.8, colsample_bytree=0.8, random_state=sd, verbose=-1,
            )
            lm.fit(X_rk, y_rk, group=g_rk)
            lgb_rank_stack.append(cs_rank(predict_matrix(lm, feats, liq_mask, oos_idx)))
    t_tr = time.perf_counter() - t_tr0
    print(f"Trained 20 XGBRanker + 10 LGBMRanker seeds in {t_tr:.2f}s")

    def bag_avg(stack, k):
        with np.errstate(all="ignore"):
            return np.nanmean(np.stack(stack[:k], axis=0), axis=0)

    bag_rows = []
    for k in (1, 3, 5, 10, 20):
        pm = bag_avg(xgb_rank_stack, k)
        for tag, sc_u, sl in (
            (f"XGB_BAG{k}_UNCAPPED", pm, None),
            (f"XGB_BAG{k}_RISK50", np.where(risk["risk_score"] <= 50.0, pm, np.nan), None),
            (f"XGB_BAG{k}_RISK50_STOP8", np.where(risk["risk_score"] <= 50.0, pm, np.nan), 0.08),
        ):
            r = run_event_driven_backtest(sc_u, dates, syms, O, H, L, C, bm_C, s_i, e_i, stop_loss=sl, defer_on_limit_lock=True)
            bag_rows.append({
                "model": tag,
                "n_seeds": k,
                "ret_pct": r["ret_pct"],
                "bm_ret_pct": r["bm_ret_pct"],
                "excess_pct": r["excess_pct"],
                "sharpe_daily": r["sharpe_daily"],
                "mdd_daily_pct": r["mdd_daily_pct"],
                "down_beat_pct": r["down_day_beat_bm_pct"],
                "down_pos_pct": r["down_day_pos_ret_pct"],
                "deferred_sell_days": r["deferred_sell_days"],
                "min_intraday_cash_tl": r["min_intraday_cash_tl"],
                "open_at_end": r["open_positions_at_end"],
            })
    df_bag = pd.DataFrame(bag_rows)
    df_bag.to_csv(REPO / "V963_BAG_SCALING_STUDY.csv", index=False)
    print("\n=== V9.6.3 BAG1/BAG3/BAG5/BAG10/BAG20 (DAILY EVENT-DRIVEN, CONSERVATIVE) ===")
    print(df_bag[["model", "ret_pct", "excess_pct", "sharpe_daily", "mdd_daily_pct", "down_beat_pct", "deferred_sell_days"]].to_string(index=False))

    # 3. Full Strategy Revalidation (V9.6.3 Canonical Event-Driven Engine)
    xgb_s42 = xgb_rank_stack[0]
    xgb_bag10 = bag_avg(xgb_rank_stack, 10)
    xgb_bag20 = bag_avg(xgb_rank_stack, 20)
    lgb_bag10 = bag_avg(lgb_rank_stack, 10)
    ens_xgb_lgb = 0.5 * xgb_bag10 + 0.5 * lgb_bag10

    p_lv = cs_rank(liq_only(-risk["vol_20"]))
    p_rm63 = cs_rank(liq_only(feats["residual_mom_63d"]))
    p_rq = cs_rank(liq_only(100.0 - risk["risk_score"]))
    p_db = cs_rank(liq_only(-risk["down_beta_63"]))
    p_te = cs_rank(liq_only(feats["trend_efficiency_21d"]))
    xtony_bal = 0.25 * p_lv + 0.30 * p_rm63 + 0.20 * p_rq + 0.15 * p_db + 0.10 * p_te

    # Disagreement / confidence score between XGB_BAG10 & LGB_BAG10
    disagree = np.abs(xgb_bag10 - lgb_bag10)
    conf_penalized = ens_xgb_lgb - 0.15 * np.where(np.isfinite(disagree), disagree, 0.2)

    strats = [
        ("BENCH_LOW_VOL_20D", liq_only(-risk["vol_20"]), None, 0.0),
        ("BENCH_RESID_MOM_63D", liq_only(feats["residual_mom_63d"]), None, 0.0),
        ("LV_60_RESID_40", 0.60 * p_lv + 0.40 * p_rm63, None, 0.0),
        ("XTONY_BALANCED_NOSTOP", xtony_bal, None, 0.0),
        ("XTONY_BALANCED_STOP8", xtony_bal, 0.08, 0.0),
        ("RIDGE_18F_UNCAPPED", p_ridge, None, 0.0),
        ("RIDGE_18F_RISK50", np.where(risk["risk_score"] <= 50.0, p_ridge, np.nan), None, 0.0),
        ("LOGISTIC_18F_RISK50", np.where(risk["risk_score"] <= 50.0, p_logit, np.nan), None, 0.0),
        ("XGB_S42_UNCAPPED", xgb_s42, None, 283.34),
        ("XGB_S42_RISK50", np.where(risk["risk_score"] <= 50.0, xgb_s42, np.nan), None, 149.37),
        ("XGB_BAG20_UNCAPPED", xgb_bag20, None, 0.0),
        ("XGB_BAG20_RISK50", np.where(risk["risk_score"] <= 50.0, xgb_bag20, np.nan), None, 0.0),
        ("XGB_BAG20_RISK50_STOP8", np.where(risk["risk_score"] <= 50.0, xgb_bag20, np.nan), 0.08, 0.0),
        ("LGBM_BAG10_RISK50", np.where(risk["risk_score"] <= 50.0, lgb_bag10, np.nan), None, 0.0),
        ("ENS_XGB_LGBM_RISK50", np.where(risk["risk_score"] <= 50.0, ens_xgb_lgb, np.nan), None, 0.0),
        ("ENS_XGB_LGBM_RISK50_STOP8", np.where(risk["risk_score"] <= 50.0, ens_xgb_lgb, np.nan), 0.08, 0.0),
        ("ENS_CONF_PEN_RISK50_STOP8", np.where(risk["risk_score"] <= 50.0, conf_penalized, np.nan), 0.08, 0.0),
        ("ENS_XGB_LGBM_LV_MIX", np.where(risk["risk_score"] <= 50.0, 0.6 * ens_xgb_lgb + 0.4 * p_lv, np.nan), 0.08, 0.0),
    ]

    res_rows = []
    eq_df_dict = {"day": dates[s_i : e_i + 1]}
    for nm, sc_u, sl, old_v962 in strats:
        r = run_event_driven_backtest(sc_u, dates, syms, O, H, L, C, bm_C, s_i, e_i, stop_loss=sl, defer_on_limit_lock=True)
        res_rows.append({
            "strategy": nm,
            "status": "REVALIDATED_V963_DAILY_EVENT",
            "benchmark_label": "REUSED_HISTORICAL_BENCHMARK",
            "exec_mode": "CONSERVATIVE_LIMIT_LOCK_DEFER",
            "ret_pct": r["ret_pct"],
            "bm_ret_pct": r["bm_ret_pct"],
            "excess_pct": r["excess_pct"],
            "cagr_pct": r["cagr_pct"],
            "ann_vol_pct": r["ann_vol_pct"],
            "sharpe_daily": r["sharpe_daily"],
            "sortino_daily": r["sortino_daily"],
            "mdd_daily_pct": r["mdd_daily_pct"],
            "calmar": r["calmar"],
            "down_day_beat_bm_pct": r["down_day_beat_bm_pct"],
            "down_day_pos_ret_pct": r["down_day_pos_ret_pct"],
            "avg_exposure_pct": r["avg_exposure_pct"],
            "min_intraday_cash_tl": r["min_intraday_cash_tl"],
            "total_costs_tl": r["total_costs_tl"],
            "deferred_sell_days": r["deferred_sell_days"],
            "open_positions_at_end": r["open_positions_at_end"],
            "legacy_v962_ret_pct": old_v962 if old_v962 != 0.0 else "",
        })
        if nm in ("BENCH_LOW_VOL_20D", "BENCH_RESID_MOM_63D", "ENS_XGB_LGBM_RISK50_STOP8", "XGB_BAG20_RISK50_STOP8"):
            eq_df_dict[nm] = np.round(r["daily_equity"], 2)
    eq_df_dict["XU100_BENCH"] = np.round(r["daily_bm"], 2)

    df_res = pd.DataFrame(res_rows).sort_values("sharpe_daily", ascending=False)
    df_res.to_csv(REPO / "V963_REVALIDATED_STRATEGIES.csv", index=False)
    pd.DataFrame(eq_df_dict).to_csv(REPO / "V963_DAILY_EQUITY_CURVES.csv", index=False)

    print("\n=== V9.6.3 REVALIDATED STRATEGIES (DAILY MTM, ZERO LOOK-AHEAD, CONSERVATIVE) ===")
    print(df_res[["strategy", "ret_pct", "excess_pct", "sharpe_daily", "mdd_daily_pct", "down_day_beat_bm_pct", "down_day_pos_ret_pct", "deferred_sell_days", "open_positions_at_end"]].to_string(index=False))

    # 4. Cross-verify main engine vs independent scalar reference simulator on a real 60-day OOS slice (10 stocks)
    sub_syms = list(range(min(20, O.shape[1])))
    r_main = run_event_driven_backtest(
        xgb_bag20[:, sub_syms], dates, [syms[j] for j in sub_syms],
        O[:, sub_syms], H[:, sub_syms], L[:, sub_syms], C[:, sub_syms], bm_C,
        s_i, min(e_i, s_i + 60), top_k=3, rebal_step=10, stop_loss=0.08, defer_on_limit_lock=True,
    )
    r_ref = reference_simulate(
        xgb_bag20[:, sub_syms].tolist(),
        O[:, sub_syms].tolist(), H[:, sub_syms].tolist(), L[:, sub_syms].tolist(), C[:, sub_syms].tolist(),
        start_day=s_i, end_day=min(e_i, s_i + 60), top_k=3, rebal_every=10, stop_pct=0.08,
    )
    max_eq_diff = float(np.max(np.abs(r_main["daily_equity"] - np.array(r_ref["equity_curve"]))))
    print(f"\n=== INDEPENDENT REFERENCE SIMULATOR CROSS-CHECK (61 real days, 20 stocks, STOP8) ===")
    print(f"MAX DAILY EQUITY DIFF = {max_eq_diff:.8f} TL (EXACT MATCH = {max_eq_diff < 1e-4})")

    meta = {
        "version": "V9.6.3",
        "benchmark_label": "REUSED_HISTORICAL_BENCHMARK",
        "exec_standard": "CONSERVATIVE_LIMIT_LOCK_DEFER_DAILY_EVENT",
        "champion_promoted": 0,
        "reference_max_eq_diff_tl": round(max_eq_diff, 8),
        "reference_exact_match": bool(max_eq_diff < 1e-4),
        "top_strategy": df_res.iloc[0].to_dict(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "v963_metrics.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved V9.6.3 artifacts in {meta['elapsed_sec']:.2f}s (champion_promoted=0)")


if __name__ == "__main__":
    main()
