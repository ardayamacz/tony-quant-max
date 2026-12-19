"""XTONY V9.6.1 — Comprehensive Robust Alpha, Risk Filter, LTR, Portfolio, Stop-Loss, Cost & Stress Suite.

Strictly causal, zero look-ahead, 20-session purge gap before REUSED_HISTORICAL_BENCHMARK (2025-01-02..2026-12-17).
Zero Champion promotion (`champion_promoted=0`).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import lightgbm as lgb
import xgboost as xgb

from v960_alpha_ml_and_perf import (
    load_panel,
    compute_features,
    build_matrix,
    predict_matrix,
    eval_portfolio,
    FACTOR_COLS,
    START_DATE,
    TRAIN_END,
    OOS_START,
    PURGE_SESSIONS,
)
from v961_risk_intelligence import compute_risk_components

REPO = Path(__file__).resolve().parent
OUT_DIR = REPO / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def eval_custom(
    preds: np.ndarray,
    dates: pd.DatetimeIndex,
    syms: list[str],
    arr: dict[str, np.ndarray],
    ca_set: set[tuple[str, str]],
    oos_idx: list[int],
    top_k: int = 10,
    rebal_step: int = 20,
    cost_rt: float = 0.0025,
    weighting: str = "EQUAL_WEIGHT",
    stop_loss: float | None = None,
    cash_regime: np.ndarray | None = None,
) -> dict:
    O, H, L, C = arr["O"], arr["H"], arr["L"], arr["C"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    eq, bm_eq, pr, br, down_beat, down_pos, down_tot = [1.0], [1.0], [], [], 0, 0, 0
    unv_ca = 0
    rebal_points = list(range(oos_idx[0], oos_idx[-1] - rebal_step, rebal_step))
    for t in rebal_points:
        sc = preds[t]
        gap = (O[t + 1] / np.where(C[t] > 0, C[t], np.nan)) - 1.0
        ok = np.isfinite(sc) & np.isfinite(O[t + 1]) & (O[t + 1] > 0) & np.isfinite(C[t + rebal_step]) & (gap < 0.095)
        if ok.sum() < top_k:
            continue
        cand = np.where(ok)[0]
        sel = cand[np.argsort(sc[cand])[::-1][:top_k]]

        hold_days = {dates[d].strftime("%Y-%m-%d") for d in range(t + 1, t + rebal_step + 1)}
        for si in sel:
            if any((syms[si], hd) in ca_set for hd in hold_days):
                unv_ca += 1

        # Compute realized stock returns (with conservative gap-aware stop-loss if enabled)
        sel_r = np.zeros(top_k)
        for k, si in enumerate(sel):
            entry = O[t + 1, si]
            exit_px = C[t + rebal_step, si]
            if stop_loss is not None:
                stop_px = entry * (1.0 - stop_loss)
                stopped = False
                for d in range(t + 1, t + rebal_step + 1):
                    # Conservative: check gap open first, then low (never assume stop fills better than open)
                    if np.isfinite(O[d, si]) and O[d, si] <= stop_px:
                        exit_px = O[d, si]
                        stopped = True
                        break
                    if np.isfinite(L[d, si]) and L[d, si] <= stop_px:
                        exit_px = stop_px
                        stopped = True
                        break
                sel_r[k] = (exit_px / entry - 1.0)
            else:
                sel_r[k] = (exit_px / entry - 1.0)

        bm_r = float(bm_C[t + rebal_step] / bm_O[t + 1] - 1.0)

        if weighting == "INVERSE_VOL":
            vols = []
            for si in sel:
                sub = C[max(0, t - 20):t + 1, si]
                rr = np.diff(sub) / np.where(sub[:-1] > 0, sub[:-1], np.nan)
                v = float(np.nanstd(rr))
                vols.append(v if (np.isfinite(v) and v > 1e-4) else 0.03)
            iv = 1.0 / np.array(vols)
            w = iv / iv.sum()
        elif weighting == "SCORE_WEIGHTED":
            ss = sc[sel] - np.min(sc[sel]) + 1e-6
            w = ss / ss.sum()
        else:
            w = np.full(top_k, 1.0 / top_k)

        eq_share = 1.0 if cash_regime is None else float(cash_regime[t])
        # Cash return assumed 0% conservatively (no fabricated money-market yield!)
        port_r = eq_share * (float(np.sum(w * sel_r)) - cost_rt)
        eq.append(eq[-1] * (1.0 + port_r))
        bm_eq.append(bm_eq[-1] * (1.0 + bm_r))
        pr.append(port_r)
        br.append(bm_r)

        for d in range(t + 1, t + rebal_step):
            if np.isfinite(bm_C[d + 1]) and np.isfinite(bm_C[d]) and bm_C[d] > 0:
                bm_d = bm_C[d + 1] / bm_C[d] - 1.0
                if bm_d < 0:
                    sd = C[d + 1, sel] / np.where(C[d, sel] > 0, C[d, sel], np.nan) - 1.0
                    vd = np.isfinite(sd)
                    down_tot += int(vd.sum())
                    down_pos += int(np.sum(sd[vd] > 0))
                    down_beat += int(np.sum(sd[vd] > bm_d))

    pr_a = np.array(pr)
    eq_a = np.array(eq)
    tot = (eq_a[-1] - 1.0) * 100.0
    bm_tot = (bm_eq[-1] - 1.0) * 100.0
    ann_fac = 252.0 / rebal_step
    mu, sd = float(np.mean(pr_a)), float(np.std(pr_a, ddof=1)) if len(pr_a) > 1 else 1e-9
    sharpe = (mu / max(sd, 1e-9)) * math.sqrt(ann_fac)
    neg_sd = float(np.std(pr_a[pr_a < 0], ddof=1)) if np.sum(pr_a < 0) > 1 else sd
    sortino = (mu / max(neg_sd, 1e-9)) * math.sqrt(ann_fac)
    mdd = float(np.min(eq_a / np.maximum.accumulate(eq_a) - 1.0)) * 100.0
    years = max(len(pr_a) / ann_fac, 1e-6)
    cagr = (eq_a[-1] ** (1.0 / years) - 1.0) * 100.0 if eq_a[-1] > 0 else -100.0
    calmar = cagr / abs(mdd) if abs(mdd) > 1e-6 else 0.0
    return {
        "ret_pct": round(tot, 2),
        "bm_pct": round(bm_tot, 2),
        "excess_pct": round(tot - bm_tot, 2),
        "cagr_pct": round(cagr, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "mdd_pct": round(mdd, 2),
        "calmar": round(calmar, 3),
        "down_beat_pct": round(100.0 * down_beat / max(down_tot, 1), 2),
        "down_pos_pct": round(100.0 * down_pos / max(down_tot, 1), 2),
        "unverified_ca_hits": unv_ca,
        "n_periods": len(pr_a),
    }


def main() -> None:
    t0 = time.perf_counter()
    dates, syms, arr, ca_set = load_panel()
    feats, y_exc_20, y_exc_5, liq_mask = compute_features(dates, syms, arr, ca_set)
    risk = compute_risk_components(dates, syms, arr, ca_set)
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    train_idx = [i for i, d in enumerate(date_strs) if d <= TRAIN_END][:-PURGE_SESSIONS]
    oos_idx = [i for i, d in enumerate(date_strs) if d >= OOS_START]

    # Causal market regime: XU100 > SMA63 -> 1.0 (bull/risk-on), else 0.5 (50% cash defensive)
    bm_s = pd.Series(arr["bm_C"])
    bm_sma63 = bm_s.rolling(63, min_periods=20).mean().to_numpy()
    regime_eq_share = np.where(np.isfinite(bm_sma63) & (arr["bm_C"] >= bm_sma63), 1.0, 0.5)

    # Helpers: cross-sectional percentile rank
    def prk(m):
        return pd.DataFrame(m).rank(axis=1, pct=True).to_numpy()

    def masked(m, mask):
        return np.where(mask & liq_mask, m, np.nan)

    # Base signals
    low_vol = -risk["vol_20"]
    resid_63 = feats["residual_mom_63d"]
    risk_qual = 100.0 - risk["risk_score"]
    p_lv = prk(masked(low_vol, np.ones_like(liq_mask)))
    p_rm = prk(masked(resid_63, np.ones_like(liq_mask)))
    p_rs = prk(masked(feats["rs_vs_bm_20d"], np.ones_like(liq_mask)))
    p_rq = prk(masked(risk_qual, np.ones_like(liq_mask)))
    p_te = prk(masked(feats["trend_efficiency_21d"], np.ones_like(liq_mask)))
    p_db = prk(masked(-risk["down_beta_63"], np.ones_like(liq_mask)))

    # 1. VOLATILITY THRESHOLD & WINDOW OPTIMIZATION (on Ridge 18F base)
    X_tr, y_tr, t_tr = build_matrix(feats, y_exc_20, liq_mask, train_idx[::2])
    ridge = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=500.0))]).fit(X_tr, y_tr)
    p_ridge = predict_matrix(ridge, feats, liq_mask, oos_idx)

    vol_rows = []
    for z_th in (-0.75, -0.50, -0.25, 0.00, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00):
        m = eval_custom(np.where(feats["vol_20d"] <= z_th, p_ridge, np.nan), dates, syms, arr, ca_set, oos_idx)
        vol_rows.append({"filter_type": "Z_VOL20", "threshold": z_th, **m})
    for pct in (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70):
        v_pct = prk(masked(risk["vol_20"], np.ones_like(liq_mask)))
        m = eval_custom(np.where(v_pct <= pct, p_ridge, np.nan), dates, syms, arr, ca_set, oos_idx)
        vol_rows.append({"filter_type": "PCT_VOL20", "threshold": pct, **m})
    for w_nm, v_arr in (("VOL_5", risk["vol_5"]), ("VOL_10", risk["vol_10"]), ("VOL_20", risk["vol_20"]), ("VOL_63", risk["vol_63"]), ("VOL_126", risk["vol_126"]), ("PARKINSON_20", risk["parkinson_20"]), ("EWMA", risk["ewma_vol"]), ("DOWNSIDE_63", risk["downside_vol_63"]), ("RISK_SCORE_LT50", risk["risk_score"])):
        if w_nm == "RISK_SCORE_LT50":
            sc_use = np.where(v_arr <= 50.0, p_ridge, np.nan)
        else:
            sc_use = np.where(prk(masked(v_arr, np.ones_like(liq_mask))) <= 0.50, p_ridge, np.nan)
        m = eval_custom(sc_use, dates, syms, arr, ca_set, oos_idx)
        vol_rows.append({"filter_type": w_nm, "threshold": 0.50, **m})
    pd.DataFrame(vol_rows).to_csv(REPO / "V961_VOL_FILTER_OPTIMIZATION.csv", index=False)

    # 2. LOW VOLATILITY + RESIDUAL MOMENTUM + DUAL-ENGINE COMBINATIONS
    combo_defs = {
        "BENCH_LOW_VOL_20D": masked(low_vol, np.ones_like(liq_mask)),
        "BENCH_RESID_MOM_63D": masked(resid_63, np.ones_like(liq_mask)),
        "LV_50_RESID_50": 0.50 * p_lv + 0.50 * p_rm,
        "LV_60_RESID_40": 0.60 * p_lv + 0.40 * p_rm,
        "LV_40_RESID_60": 0.40 * p_lv + 0.60 * p_rm,
        "LV_50_RS20_50": 0.50 * p_lv + 0.50 * p_rs,
        "LV_50_DOWN_BETA_50": 0.50 * p_lv + 0.50 * p_db,
        "LV_50_TREND_EFF_50": 0.50 * p_lv + 0.50 * p_te,
        "DUAL_RESID_X_RISKQUAL": p_rm * p_rq,
        "DUAL_RESID_RISK_CAP_50": np.where(risk["risk_score"] <= 50.0, resid_63, np.nan),
        "DUAL_RESID_RISK_CAP_40": np.where(risk["risk_score"] <= 40.0, resid_63, np.nan),
        "TRIPLE_LV_RESID_RQ": 0.35 * p_lv + 0.35 * p_rm + 0.30 * p_rq,
        "QUAD_LV_RESID_RQ_TE": 0.30 * p_lv + 0.30 * p_rm + 0.25 * p_rq + 0.15 * p_te,
        "XTONY_V961_BALANCED": 0.25 * p_lv + 0.30 * p_rm + 0.20 * p_rq + 0.15 * p_db + 0.10 * p_te,
        "REGIME_ADAPTIVE_LV_RESID": np.where(regime_eq_share[:, None] >= 1.0, 0.30 * p_lv + 0.70 * p_rm, 0.70 * p_lv + 0.30 * p_rm),
    }

    # 3. LEARNING-TO-RANK (LightGBM LambdaRank & XGBoost Ranker) + RISK-ADJUSTED TARGET
    # Build integer relevance grades 0..4 per day on TRAIN
    def build_rank_data(indices):
        Xs, ys_rel, groups = [], [], []
        for t in indices[::3]:
            ok = liq_mask[t] & np.isfinite(y_exc_20[t])
            if ok.sum() < 40:
                continue
            mat = np.column_stack([feats[c][t, ok] for c in FACTOR_COLS])
            keep = np.isfinite(mat).sum(axis=1) >= 12
            if keep.sum() < 30:
                continue
            yv = y_exc_20[t, ok][keep]
            # 5 quantile bins 0..4
            rel = pd.qcut(pd.Series(yv).rank(method="first"), 5, labels=False).to_numpy(dtype=int)
            Xs.append(np.where(np.isfinite(mat[keep]), mat[keep], 0.0))
            ys_rel.append(rel)
            groups.append(int(keep.sum()))
        return np.vstack(Xs), np.concatenate(ys_rel), groups

    X_rk, y_rk, g_rk = build_rank_data(train_idx)
    lgb_ranker = lgb.LGBMRanker(n_estimators=120, max_depth=3, num_leaves=7, learning_rate=0.03, min_child_samples=80, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1)
    lgb_ranker.fit(X_rk, y_rk, group=g_rk)
    p_lgb_rk = predict_matrix(lgb_ranker, feats, liq_mask, oos_idx)

    xgb_ranker = xgb.XGBRanker(objective="rank:ndcg", n_estimators=120, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=2, verbosity=0)
    xgb_ranker.fit(X_rk, y_rk, group=g_rk)
    p_xgb_rk = predict_matrix(xgb_ranker, feats, liq_mask, oos_idx)

    # Risk-adjusted forward target Ridge: y_ra = y_exc_20 / vol_20d
    y_ra = y_exc_20 / np.where(risk["vol_20"] > 0.01, risk["vol_20"], np.nan)
    X_ra, y_ra_v, _ = build_matrix(feats, y_ra, liq_mask, train_idx[::2], clip_y=15.0)
    ridge_ra = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=500.0))]).fit(X_ra, y_ra_v)
    p_ridge_ra = predict_matrix(ridge_ra, feats, liq_mask, oos_idx)

    combo_defs["LTR_LGBM_RANKER_UNCAPPED"] = p_lgb_rk
    combo_defs["LTR_LGBM_RANKER_RISK50"] = np.where(risk["risk_score"] <= 50.0, p_lgb_rk, np.nan)
    combo_defs["LTR_XGB_RANKER_UNCAPPED"] = p_xgb_rk
    combo_defs["LTR_XGB_RANKER_RISK50"] = np.where(risk["risk_score"] <= 50.0, p_xgb_rk, np.nan)
    combo_defs["RIDGE_RISKADJ_TARGET_UNCAPPED"] = p_ridge_ra
    combo_defs["RIDGE_RISKADJ_TARGET_RISK50"] = np.where(risk["risk_score"] <= 50.0, p_ridge_ra, np.nan)
    combo_defs["DUAL_RIDGE_RA_X_RQ"] = prk(masked(p_ridge_ra, np.ones_like(liq_mask))) * p_rq

    combo_rows = []
    for nm, sc_m in combo_defs.items():
        m = eval_custom(sc_m, dates, syms, arr, ca_set, oos_idx)
        combo_rows.append({"strategy": nm, "benchmark_label": "REUSED_HISTORICAL_BENCHMARK", **m})
    df_c = pd.DataFrame(combo_rows).sort_values("sharpe", ascending=False)
    df_c.to_csv(REPO / "V961_STRATEGY_AND_LTR_COMPARISON.csv", index=False)
    print("=== V9.6.1 TOP STRATEGIES, DUAL-ENGINE & LTR (REUSED_HISTORICAL_BENCHMARK) ===")
    print(df_c[["strategy", "ret_pct", "excess_pct", "sharpe", "sortino", "mdd_pct", "calmar", "down_beat_pct", "down_pos_pct", "unverified_ca_hits"]].head(16).to_string(index=False))

    # 4. PORTFOLIO SIZE, WEIGHTING, DYNAMIC CASH, STOP-LOSS & COST SENSITIVITY on XTONY_V961_BALANCED
    best_sc = combo_defs["XTONY_V961_BALANCED"]
    p_rows = []
    for k in (5, 7, 10, 15, 20):
        m = eval_custom(best_sc, dates, syms, arr, ca_set, oos_idx, top_k=k)
        p_rows.append({"axis": "TOP_K", "setting": str(k), **m})
    for wt in ("EQUAL_WEIGHT", "INVERSE_VOL", "SCORE_WEIGHTED"):
        m = eval_custom(best_sc, dates, syms, arr, ca_set, oos_idx, weighting=wt)
        p_rows.append({"axis": "WEIGHTING", "setting": wt, **m})
    for sl in (None, 0.08, 0.12, 0.15, 0.20):
        m = eval_custom(best_sc, dates, syms, arr, ca_set, oos_idx, stop_loss=sl)
        p_rows.append({"axis": "STOP_LOSS", "setting": "NONE" if sl is None else f"{int(sl*100)}%", **m})
    for label, cr in (("ALWAYS_100_EQ", None), ("REGIME_100_50", regime_eq_share), ("FIXED_75_EQ", np.full(len(dates), 0.75)), ("FIXED_50_EQ", np.full(len(dates), 0.50))):
        m = eval_custom(best_sc, dates, syms, arr, ca_set, oos_idx, cash_regime=cr)
        p_rows.append({"axis": "CASH_REGIME", "setting": label, **m})
    for bps in (10, 25, 50, 75, 100, 150):
        m = eval_custom(best_sc, dates, syms, arr, ca_set, oos_idx, cost_rt=bps / 10000.0)
        p_rows.append({"axis": "COST_BPS", "setting": f"{bps}bps", **m})
    pd.DataFrame(p_rows).to_csv(REPO / "V961_PORTFOLIO_RISK_SENSITIVITY.csv", index=False)

    # 5. RESIDUAL MOMENTUM HORIZON SWEEP (20, 42, 63, 126)
    bm_ret1 = np.full(len(dates), np.nan)
    bm_ret1[1:] = arr["bm_C"][1:] / np.where(arr["bm_C"][:-1] > 0, arr["bm_C"][:-1], np.nan) - 1.0
    ret1 = np.full_like(arr["C"], np.nan)
    ret1[1:] = arr["C"][1:] / np.where(arr["C"][:-1] > 0, arr["C"][:-1], np.nan) - 1.0
    ret1_c = np.where(np.abs(ret1) > 0.25, np.nan, ret1)
    rm_rows = []
    for hw in (20, 42, 63, 126):
        bm_c = bm_ret1[:, None]
        cov = pd.DataFrame(ret1_c * bm_c).rolling(hw, min_periods=max(10, hw // 2)).mean().to_numpy() - pd.DataFrame(ret1_c).rolling(hw, min_periods=max(10, hw // 2)).mean().to_numpy() * pd.DataFrame(bm_c).rolling(hw, min_periods=max(10, hw // 2)).mean().to_numpy()
        var = pd.DataFrame(bm_c ** 2).rolling(hw, min_periods=max(10, hw // 2)).mean().to_numpy() - pd.DataFrame(bm_c).rolling(hw, min_periods=max(10, hw // 2)).mean().to_numpy() ** 2
        beta = np.clip(cov / np.where(var > 1e-8, var, np.nan), -2.0, 4.0)
        res = ret1_c - beta * bm_c
        rm_h = pd.DataFrame(res).rolling(hw, min_periods=max(10, hw // 2)).mean().to_numpy() / np.where(pd.DataFrame(res).rolling(hw, min_periods=max(10, hw // 2)).std().to_numpy() > 1e-6, pd.DataFrame(res).rolling(hw, min_periods=max(10, hw // 2)).std().to_numpy(), np.nan)
        for flt, sc_use in (("UNCAPPED", masked(rm_h, np.ones_like(liq_mask))), ("RISK_LE_50", np.where(risk["risk_score"] <= 50.0, masked(rm_h, np.ones_like(liq_mask)), np.nan))):
            m = eval_custom(sc_use, dates, syms, arr, ca_set, oos_idx)
            rm_rows.append({"window_days": hw, "risk_filter": flt, **m})
    pd.DataFrame(rm_rows).to_csv(REPO / "V961_RESIDUAL_MOM_OPTIMIZATION.csv", index=False)

    # Summary JSON
    best_row = df_c.iloc[0].to_dict()
    summary = {
        "version": "V9.6.1",
        "benchmark_label": "REUSED_HISTORICAL_BENCHMARK",
        "champion_promoted": 0,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "best_strategy": best_row,
        "xtony_v961_balanced": df_c[df_c["strategy"] == "XTONY_V961_BALANCED"].iloc[0].to_dict(),
    }
    (OUT_DIR / "v961_research_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nCompleted V9.6.1 full research suite in {summary['elapsed_sec']:.2f}s (top={best_row['strategy']}, Sh={best_row['sharpe']}, champion_promoted=0)")


if __name__ == "__main__":
    main()
