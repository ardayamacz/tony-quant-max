"""XTONY V9.6.1 — Causal Risk Intelligence Engine, Crash Detection & Loss Attribution.

Strictly causal (day t uses only data <= day t). Zero look-ahead leakage.
Saves:
- V961_LOSS_ATTRIBUTION_8STOCKS.csv
- V961_RISK_SCORE_CALIBRATION.csv
- V961_CRASH_MODEL_EVAL.csv
- output/xtony/v961_risk_metrics.json
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from v960_alpha_ml_and_perf import (
    load_panel,
    compute_features,
    FACTOR_COLS,
    START_DATE,
    TRAIN_END,
    OOS_START,
    PURGE_SESSIONS,
)

REPO = Path(__file__).resolve().parent
OUT_DIR = REPO / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CRASH_NAMES = [
    "OZATD.IS",
    "DSTKF.IS",
    "IEYHO.IS",
    "TEHOL.IS",
    "ALKLC.IS",
    "ANELE.IS",
    "MANAS.IS",
    "UFUK.IS",
]

RISK_TIERS = [
    (0.0, 20.0, "LOW_RISK"),
    (20.0, 40.0, "MODERATE_RISK"),
    (40.0, 60.0, "ELEVATED_RISK"),
    (60.0, 80.0, "HIGH_RISK"),
    (80.0, 100.01, "EXTREME_RISK"),
]


def _rmean(a: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(a).rolling(w, min_periods=max(3, w // 2)).mean().to_numpy()


def _rstd(a: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(a).rolling(w, min_periods=max(5, w // 2)).std().to_numpy()


def _pct_rank_cs(a: np.ndarray) -> np.ndarray:
    return pd.DataFrame(a).rank(axis=1, pct=True).to_numpy()


def compute_risk_components(dates: pd.DatetimeIndex, syms: list[str], arr: dict[str, np.ndarray], ca_set: set[tuple[str, str]]) -> dict[str, np.ndarray]:
    """Compute strictly causal risk indicators across all stocks & days."""
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_C = arr["bm_C"]
    T, N = C.shape

    ret1 = np.full((T, N), np.nan)
    ret1[1:] = C[1:] / np.where(C[:-1] > 0, C[:-1], np.nan) - 1.0
    ret1_c = np.where(np.abs(ret1) > 0.25, np.nan, ret1)
    bm_ret1 = np.full(T, np.nan)
    bm_ret1[1:] = bm_C[1:] / np.where(bm_C[:-1] > 0, bm_C[:-1], np.nan) - 1.0

    # Multi-horizon volatility
    vol_5 = _rstd(ret1_c, 5)
    vol_10 = _rstd(ret1_c, 10)
    vol_20 = _rstd(ret1_c, 20)
    vol_63 = _rstd(ret1_c, 63)
    vol_126 = _rstd(ret1_c, 126)
    vol_accel = vol_10 / np.where(vol_63 > 1e-6, vol_63, np.nan)

    # EWMA volatility (lambda=0.94 -> span ~32)
    ewma_vol = pd.DataFrame(ret1_c).ewm(alpha=0.06, min_periods=10).std().to_numpy()

    # Parkinson intraday volatility (20d)
    hl = np.where((H > 0) & (L > 0) & (H >= L), np.log(H / L), np.nan)
    park_var = _rmean((hl ** 2) / (4.0 * np.log(2.0)), 20)
    parkinson_20 = np.sqrt(np.clip(park_var, 0.0, None))

    # Downside volatility (63d) & historical 5% CVaR proxy (63d)
    neg_r = np.where(np.isnan(ret1_c), np.nan, np.where(ret1_c < 0, ret1_c, 0.0))
    downside_vol_63 = np.sqrt(_rmean(neg_r ** 2, 63))
    q05 = pd.DataFrame(ret1_c).rolling(63, min_periods=20).quantile(0.05).to_numpy()
    tail_risk = -np.clip(q05, -0.25, 0.0)

    # Gap risk & limit-up/down frequency (20d)
    gap = np.full((T, N), np.nan)
    gap[1:] = np.abs(O[1:] / np.where(C[:-1] > 0, C[:-1], np.nan) - 1.0)
    gap_risk_20 = _rmean(np.where(gap < 0.25, gap, np.nan), 20)
    limit_hit = (np.abs(ret1) >= 0.092).astype(np.float64)
    limit_hit = np.where(np.isnan(ret1), np.nan, limit_hit)
    limit_freq_20 = _rmean(limit_hit, 20)

    # Parabolic overextension: distance from 63d SMA & 126d max drawdown
    sma_63 = _rmean(C, 63)
    ext_sma63 = np.clip(C / np.where(sma_63 > 0, sma_63, np.nan) - 1.0, -0.6, 3.0)
    rmax_126 = pd.DataFrame(C).rolling(126, min_periods=20).max().to_numpy()
    hist_dd_126 = -(C / np.where(rmax_126 > 0, rmax_126, np.nan) - 1.0)

    # Amihud illiquidity (20d)
    dvol = C * V
    amihud = np.log1p(np.clip(_rmean(np.abs(ret1_c) / np.where(dvol > 1.0, dvol / 1e6, np.nan), 20), 0.0, 50.0))

    # Downside beta (63d)
    bm_col = bm_ret1[:, None]
    bm_dn = np.where(bm_col < 0, bm_col, np.nan)
    r_dn = np.where(bm_col < 0, ret1_c, np.nan)
    num = _rmean(r_dn * bm_dn, 63) - _rmean(r_dn, 63) * _rmean(bm_dn, 63)
    den = _rmean(bm_dn ** 2, 63) - (_rmean(bm_dn, 63) ** 2)
    down_beta_63 = np.clip(num / np.where(den > 1e-8, den, np.nan), -2.0, 4.0)

    # Composite 0-100 Risk Score (percentile-rank averaged across orthogonal pillars)
    p_vol = _pct_rank_cs(vol_20)
    p_down = _pct_rank_cs(downside_vol_63)
    p_tail = _pct_rank_cs(tail_risk)
    p_lim = _pct_rank_cs(limit_freq_20)
    p_ext = _pct_rank_cs(np.abs(ext_sma63))
    p_illiq = _pct_rank_cs(amihud)
    p_accel = _pct_rank_cs(vol_accel)
    p_gap = _pct_rank_cs(gap_risk_20)
    stack = np.stack([p_vol, p_down, p_tail, p_lim, p_ext, p_illiq, p_accel, p_gap], axis=0)
    with np.errstate(all="ignore"):
        risk_score = 100.0 * np.nanmean(stack, axis=0)
    risk_score = np.clip(risk_score, 0.0, 100.0)

    return {
        "vol_5": vol_5,
        "vol_10": vol_10,
        "vol_20": vol_20,
        "vol_63": vol_63,
        "vol_126": vol_126,
        "vol_accel": vol_accel,
        "ewma_vol": ewma_vol,
        "parkinson_20": parkinson_20,
        "downside_vol_63": downside_vol_63,
        "tail_risk": tail_risk,
        "gap_risk_20": gap_risk_20,
        "limit_freq_20": limit_freq_20,
        "ext_sma63": ext_sma63,
        "hist_dd_126": hist_dd_126,
        "amihud": amihud,
        "down_beta_63": down_beta_63,
        "risk_score": risk_score,
        "dollar_vol_20": _rmean(dvol, 20),
    }


def compute_future_max_dd(O: np.ndarray, L: np.ndarray, C: np.ndarray, horizon: int = 20) -> np.ndarray:
    """Strictly for evaluation / target label: future max drawdown from t+1 OPEN over [t+1..t+horizon]."""
    T, N = C.shape
    mdd = np.full((T, N), np.nan)
    for t in range(T - horizon - 1):
        entry = O[t + 1]
        fut_low = np.nanmin(L[t + 1 : t + horizon + 1], axis=0)
        mdd[t] = fut_low / np.where(entry > 0, entry, np.nan) - 1.0
    return mdd


def main() -> None:
    import lightgbm as lgb
    t0 = time.perf_counter()
    dates, syms, arr, ca_set = load_panel()
    risk = compute_risk_components(dates, syms, arr, ca_set)
    sym_idx = {s: i for i, s in enumerate(syms)}
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]

    # 1. Forensic Loss Attribution for the 8 October 2026 crashing stocks (as of 2026-10-06, strictly BEFORE entry!)
    sig_day = "2026-10-06"
    si_d = date_strs.index(sig_day)
    exit_day = "2026-11-04"
    ex_d = date_strs.index(exit_day)
    loss_rows = []
    for s in CRASH_NAMES:
        if s not in sym_idx:
            continue
        j = sym_idx[s]
        entry_px = float(arr["O"][si_d + 1, j])
        exit_px = float(arr["C"][ex_d, j])
        real_ret = (exit_px / entry_px - 1.0) * 100.0 if entry_px > 0 else np.nan
        rs = float(risk["risk_score"][si_d, j])
        tier = next((nm for lo, hi, nm in RISK_TIERS if lo <= rs < hi), "UNKNOWN")
        ca_in_win = any((s, date_strs[d]) in ca_set for d in range(si_d + 1, ex_d + 1))
        loss_rows.append({
            "symbol": s,
            "signal_day": sig_day,
            "entry_day": date_strs[si_d + 1],
            "exit_day": exit_day,
            "realized_ret_pct": round(real_ret, 2),
            "risk_score_0_100": round(rs, 1),
            "risk_tier": tier,
            "vol_20d_pct": round(float(risk["vol_20"][si_d, j]) * 100.0, 2),
            "vol_accel": round(float(risk["vol_accel"][si_d, j]), 2),
            "ext_sma63_pct": round(float(risk["ext_sma63"][si_d, j]) * 100.0, 1),
            "limit_freq_20d_pct": round(float(risk["limit_freq_20"][si_d, j]) * 100.0, 1),
            "tail_cvar5_pct": round(float(risk["tail_risk"][si_d, j]) * 100.0, 2),
            "turnover_20d_mln_tl": round(float(risk["dollar_vol_20"][si_d, j]) / 1e6, 2),
            "ca_anomaly_in_window": int(ca_in_win),
        })
    pd.DataFrame(loss_rows).to_csv(REPO / "V961_LOSS_ATTRIBUTION_8STOCKS.csv", index=False)
    print("=== LOSS ATTRIBUTION (AS OF 2026-10-06, STRICTLY BEFORE 2026-10-07..2026-11-04 CRASH) ===")
    print(pd.DataFrame(loss_rows)[["symbol", "realized_ret_pct", "risk_score_0_100", "risk_tier", "vol_20d_pct", "ext_sma63_pct", "limit_freq_20d_pct", "ca_anomaly_in_window"]].to_string(index=False))

    # 2. Risk Tier Calibration on OOS (2025-01-02..2026-12-17) vs future 20d max drawdown
    fut_mdd20 = compute_future_max_dd(arr["O"], arr["L"], arr["C"], horizon=20)
    oos_idx = [i for i, d in enumerate(date_strs) if d >= OOS_START]
    train_idx = [i for i, d in enumerate(date_strs) if d <= TRAIN_END][:-PURGE_SESSIONS]
    liq_mask = np.isfinite(risk["dollar_vol_20"]) & (risk["dollar_vol_20"] >= 5_000_000.0)

    tier_rows = []
    for lo, hi, nm in RISK_TIERS:
        vals = []
        for t in oos_idx[::5]:
            m = liq_mask[t] & (risk["risk_score"][t] >= lo) & (risk["risk_score"][t] < hi) & np.isfinite(fut_mdd20[t])
            if m.any():
                vals.append(fut_mdd20[t, m])
        if vals:
            cat = np.concatenate(vals)
            tier_rows.append({
                "risk_tier": nm,
                "score_range": f"{int(lo)}-{int(min(hi,100))}",
                "n_obs": int(len(cat)),
                "mean_fwd20_mdd_pct": round(float(np.mean(cat)) * 100.0, 2),
                "prob_dd_ge_15pct": round(float(np.mean(cat <= -0.15)) * 100.0, 2),
                "prob_dd_ge_20pct": round(float(np.mean(cat <= -0.20)) * 100.0, 2),
                "cvar_05_mdd_pct": round(float(np.quantile(cat, 0.05)) * 100.0, 2),
            })
    pd.DataFrame(tier_rows).to_csv(REPO / "V961_RISK_SCORE_CALIBRATION.csv", index=False)
    print("\n=== RISK TIER CALIBRATION (OOS REUSED_HISTORICAL_BENCHMARK) ===")
    print(pd.DataFrame(tier_rows).to_string(index=False))

    # 3. Dedicated Momentum Crash Detection Classifier (predicts fut_mdd20 <= -15%)
    crash_feats = ["vol_5", "vol_10", "vol_20", "vol_63", "vol_accel", "parkinson_20", "downside_vol_63", "tail_risk", "gap_risk_20", "limit_freq_20", "ext_sma63", "hist_dd_126", "amihud", "down_beta_63"]

    def build_xy(indices):
        Xs, ys = [], []
        for t in indices[::3]:
            ok = liq_mask[t] & np.isfinite(fut_mdd20[t])
            if ok.sum() < 20:
                continue
            mat = np.column_stack([risk[c][t, ok] for c in crash_feats])
            keep = np.isfinite(mat).sum(axis=1) >= 10
            if keep.sum() < 10:
                continue
            mat = np.where(np.isfinite(mat[keep]), mat[keep], 0.0)
            y = (fut_mdd20[t, ok][keep] <= -0.15).astype(int)
            Xs.append(mat)
            ys.append(y)
        return np.vstack(Xs), np.concatenate(ys)

    X_tr, y_tr = build_xy(train_idx)
    X_oo, y_oo = build_xy(oos_idx)

    clf_res = []
    for nm, clf in (
        ("CRASH_LOGISTIC", Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=0.2, max_iter=500))])),
        ("CRASH_LIGHTGBM", lgb.LGBMClassifier(n_estimators=120, max_depth=3, num_leaves=7, learning_rate=0.03, min_child_samples=100, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=42, verbose=-1)),
    ):
        clf.fit(X_tr, y_tr)
        pr = clf.predict_proba(X_oo)[:, 1]
        auc = float(roc_auc_score(y_oo, pr))
        ap = float(average_precision_score(y_oo, pr))
        # Recall in top 20% highest predicted crash risk
        q80 = np.quantile(pr, 0.80)
        crash_rate_hi = float(np.mean(y_oo[pr >= q80])) * 100.0
        crash_rate_lo = float(np.mean(y_oo[pr < np.quantile(pr, 0.20)])) * 100.0
        clf_res.append({
            "model": nm,
            "target": "FWD_20D_MDD_GE_15PCT",
            "train_rows": int(len(y_tr)),
            "oos_rows": int(len(y_oo)),
            "base_crash_rate_pct": round(float(np.mean(y_oo)) * 100.0, 2),
            "oos_roc_auc": round(auc, 4),
            "oos_pr_auc": round(ap, 4),
            "top20_risk_crash_rate_pct": round(crash_rate_hi, 2),
            "bot20_risk_crash_rate_pct": round(crash_rate_lo, 2),
            "separation_ratio": round(crash_rate_hi / max(crash_rate_lo, 0.01), 2),
        })
    pd.DataFrame(clf_res).to_csv(REPO / "V961_CRASH_MODEL_EVAL.csv", index=False)
    print("\n=== MOMENTUM CRASH DETECTION MODEL EVAL (OOS) ===")
    print(pd.DataFrame(clf_res).to_string(index=False))

    # Summary JSON
    summary = {
        "version": "V9.6.1",
        "loss_attribution_8stocks_mean_risk_score": round(float(np.mean([r["risk_score_0_100"] for r in loss_rows])), 1),
        "crash_models": clf_res,
        "risk_tiers": tier_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "v961_risk_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved V9.6.1 Risk Intelligence artifacts in {summary['elapsed_sec']:.2f}s")


if __name__ == "__main__":
    main()
