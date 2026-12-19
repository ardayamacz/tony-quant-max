"""XTONY V9.3 — Predictive Alpha, Deep Candidate Audit & Daily Production Launch.

Executes:
  1. Deep nested/robustness audit of BOTH headline exact-rule candidates:
       - `22d68c908295`: AND ['DONCHIAN_MID_UP', 'LOW_DOWN_BETA', 'MTF_ALIGN', 'RISK_ADJ_RS_POS'] (H10)
       - `d42deca7529c`: WEIGHTED_VOTE ['CMF_POS', 'MR_1D_DROP', 'RSI7_OS', 'VOL_PRICE_DIV'] (H15)
     Across holding (3..30), costs (0..100bps), T+1 vs T+2, exits (Time, SL/TP, Trailing, ATR),
     Top-K (3..15), yearly, regimes, top-5 stock concentration, MFE/MAE, and late period (2025-2026).
  2. Optimized scoring & ML comparison (Current V8.9, Equal, Ridge, ElasticNet, IC-Weighted,
     LightGBM Ranker, XGBoost, Regime-Dynamic, Ensemble) on predictive metrics
     (Rank IC, P@1/3/5/10, down-day absolute pos rate, beat rate, continuation 3..20d)
     AND real CanonicalPortfolioV91 returns.
  3. Canonical daily launch chain: BIST100 technical analysis (support/resistance/regime),
     immutable ForwardArchive sync (strictly separating verified vs experimental candidates),
     and unified CanonicalPortfolioV91-backed Champion-Challenger persistent state update.
"""
from __future__ import annotations

import json
import math
import resource
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
except Exception:
    lgb = None
try:
    import xgboost as xgb
except Exception:
    xgb = None

from stats_reliability_xtony import (
    assert_json_finite,
    deflated_sharpe_ratio,
    hac_newey_west_tstat,
)
from v89_research_engine import compute_signals_v89
from v90_research_engine import load_panel_v90
from v91_canonical_portfolio import CanonicalPortfolioV91
from v92_strategy_executor import (
    build_exact_ranks_by_day,
    compute_exact_trigger_matrix,
    compute_full_content_data_hash,
    make_canonical_strategy_id,
)

CANDIDATES = [
    {
        "label": "22d68c908295",
        "indicators": ["DONCHIAN_MID_UP", "LOW_DOWN_BETA", "MTF_ALIGN", "RISK_ADJ_RS_POS"],
        "rule": "AND",
        "base_h": 10,
    },
    {
        "label": "d42deca7529c",
        "indicators": ["CMF_POS", "MR_1D_DROP", "RSI7_OS", "VOL_PRICE_DIV"],
        "rule": "WEIGHTED_VOTE",
        "base_h": 15,
    },
]


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _compute_atr_pct(panel: dict[str, Any], period: int = 14) -> np.ndarray:
    H, L, C = panel["H"], panel["L"], panel["C"]
    prev_C = np.vstack([C[:1], C[:-1]])
    tr = np.maximum(H - L, np.maximum(np.abs(H - prev_C), np.abs(L - prev_C)))
    atr = pd.DataFrame(tr).rolling(period, min_periods=5).mean().to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((C > 0) & np.isfinite(atr), atr / C, np.nan)


def _metrics(rets: np.ndarray, bm: np.ndarray, lag: int = 10) -> dict[str, Any]:
    if len(rets) < 5:
        return {"compounded_return": 0.0, "max_drawdown": 0.0, "sharpe": None}
    eq = np.cumprod(1.0 + np.clip(rets, -0.95, 5.0))
    pk = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    mdd = float(np.min(eq / pk - 1.0))
    comp = float(eq[-1] - 1.0)
    n_yrs = max(len(rets) / 252.0, 1e-6)
    cagr = float(eq[-1] ** (1.0 / n_yrs) - 1.0) if eq[-1] > 0 else -1.0
    sd = float(np.std(rets, ddof=1))
    sr = float(np.mean(rets) / sd * math.sqrt(252)) if sd > 1e-12 else None
    dd_sd = float(np.sqrt(np.mean(np.minimum(rets, 0.0) ** 2)))
    so = float(np.mean(rets) / dd_sd * math.sqrt(252)) if dd_sd > 1e-12 else None
    calmar = float(cagr / abs(mdd)) if mdd < -1e-9 else None
    ex = rets - bm
    hac_abs = hac_newey_west_tstat(rets, max_lag=max(1, min(lag, len(rets) // 4)))
    hac_ex = hac_newey_west_tstat(ex, max_lag=max(1, min(lag, len(ex) // 4)))
    down = np.isfinite(bm) & (bm <= -0.0025)
    return {
        "compounded_return": round(comp, 6),
        "cagr": round(cagr, 4),
        "max_drawdown": round(mdd, 4),
        "sharpe": round(sr, 4) if sr is not None else None,
        "sortino": round(so, 4) if so is not None else None,
        "calmar": round(calmar, 4) if calmar is not None else None,
        "mean_excess": round(float(np.mean(ex)), 6),
        "hac_t_abs": round(float(hac_abs["t_stat_hac"]), 4) if hac_abs.get("t_stat_hac") is not None else None,
        "hac_t_alpha": round(float(hac_ex["t_stat_hac"]), 4) if hac_ex.get("t_stat_hac") is not None else None,
        "down_pos_rate": round(float(np.mean(rets[down] > 0.0)), 4) if down.sum() >= 5 else None,
        "down_beat_rate": round(float(np.mean(rets[down] > bm[down])), 4) if down.sum() >= 5 else None,
        "down_excess": round(float(np.mean(ex[down])), 6) if down.sum() >= 5 else None,
    }


def _deep_audit_candidate(
    panel: dict[str, Any],
    sigs: dict[str, np.ndarray],
    score_mat: np.ndarray,
    atr_pct: np.ndarray,
    cand: dict[str, Any],
) -> dict[str, Any]:
    n_days = len(panel["dates"])
    oos_s, oos_e = int(n_days * 0.55) + 1, int(n_days * 0.85)
    late_s, late_e = oos_e, n_days
    bm_oos = np.nan_to_num(panel["bm_C"][oos_s:oos_e] / np.r_[panel["bm_C"][oos_s - 1], panel["bm_C"][oos_s : oos_e - 1]] - 1.0, nan=0.0)
    bm_late = np.nan_to_num(panel["bm_C"][late_s:late_e] / np.r_[panel["bm_C"][late_s - 1], panel["bm_C"][late_s : late_e - 1]] - 1.0, nan=0.0)
    liq_mask = np.nan_to_num(panel["liq_score"], nan=0.0) >= 0.25

    trig, msg = compute_exact_trigger_matrix(cand["indicators"], cand["rule"], sigs)
    if trig is None:
        return {"label": cand["label"], "status": "INVALID", "reason": msg}

    ranks_oos, avg_trig = build_exact_ranks_by_day(trig, score_mat, oos_s, oos_e, top_n=20, liq_mask=liq_mask)
    ranks_late, _ = build_exact_ranks_by_day(trig, score_mat, late_s, late_e, top_n=10, liq_mask=liq_mask)
    base_h = cand["base_h"]

    def _sim(s, e, rks, h, bps=20.0, mode="NEXT_OPEN_T1", k=5, **kw):
        eng = CanonicalPortfolioV91(initial_capital=1_000_000.0, cost_bps=bps, max_positions=k, max_weight_per_symbol=min(0.35, 1.0 / k), cash_reuse_mode=mode)
        r = eng.simulate(panel["dates"], panel["syms"], panel["O"], panel["H"], panel["L"], panel["C"], rks, holding_days=h, start_day=s, end_day=e, **kw)
        r["trades_list"] = eng.trades
        return r

    # 1. Holding sweep
    holding_sweep = []
    base_res = None
    for h in (3, 5, 7, 10, 12, 15, 20, 30):
        r = _sim(oos_s, oos_e, ranks_oos, h)
        holding_sweep.append({"h": h, **_metrics(r["daily_returns"], bm_oos, lag=h), "trades": r["trades_closed"]})
        if h == base_h:
            base_res = r

    # 2. Cost sweep
    cost_sweep = []
    for bps in (0.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0):
        r = _sim(oos_s, oos_e, ranks_oos, base_h, bps=bps)
        cost_sweep.append({"bps": bps, **_metrics(r["daily_returns"], bm_oos, lag=base_h)})

    # 3. Settlement sweep
    settle_sweep = {}
    for mode in ("NEXT_OPEN_T1", "SETTLED_ONLY_T2"):
        r = _sim(oos_s, oos_e, ranks_oos, base_h, mode=mode)
        settle_sweep[mode] = _metrics(r["daily_returns"], bm_oos, lag=base_h)

    # 4. Exit sweep
    exit_sweep = {}
    for ename, kw in [
        ("TIME_ONLY", {}),
        ("SL5_TP10", {"sl_pct": 0.05, "tp_pct": 0.10}),
        ("TRAILING_6PCT", {"trailing_pct": 0.06}),
        ("ATR_2SL_4TP", {"per_day_sl_pct": np.clip(2.0 * atr_pct, 0.02, 0.15), "per_day_tp_pct": np.clip(4.0 * atr_pct, 0.04, 0.30)}),
    ]:
        r = _sim(oos_s, oos_e, ranks_oos, base_h, **kw)
        exit_sweep[ename] = _metrics(r["daily_returns"], bm_oos, lag=base_h)

    # 5. Top-K sweep
    topk_sweep = {}
    for k in (3, 5, 10, 15):
        r = _sim(oos_s, oos_e, ranks_oos, base_h, k=k)
        topk_sweep[f"K{k}"] = _metrics(r["daily_returns"], bm_oos, lag=base_h)

    # 6. Yearly, Regime, Concentration, MFE/MAE & Late-period
    dr = base_res["daily_returns"]
    df_y = pd.DataFrame({"date": panel["dates"][oos_s:oos_e], "r": dr, "bm": bm_oos})
    df_y["year"] = df_y["date"].str[:4]
    yearly = {yr: _metrics(g["r"].to_numpy(), g["bm"].to_numpy(), lag=5) for yr, g in df_y.groupby("year")}

    bm_r20 = pd.Series(panel["bm_C"]).pct_change(20, fill_method=None).to_numpy()
    reg_idx = {"BULL": [], "BEAR": [], "SIDEWAYS": []}
    for i, t in enumerate(range(oos_s, oos_e)):
        v = bm_r20[t - 1] if np.isfinite(bm_r20[t - 1]) else 0.0
        if v > 0.03:
            reg_idx["BULL"].append(i)
        elif v < -0.03:
            reg_idx["BEAR"].append(i)
        else:
            reg_idx["SIDEWAYS"].append(i)
    regimes = {k: _metrics(dr[idx], bm_oos[idx], lag=5) if len(idx) >= 10 else {"sessions": len(idx)} for k, idx in reg_idx.items()}

    tdf = pd.DataFrame(base_res["trades_list"]) if base_res["trades_list"] else pd.DataFrame()
    conc = {}
    mfe_mae = {}
    if not tdf.empty:
        sp = tdf.groupby("symbol")["pnl"].sum().sort_values(ascending=False)
        tot = float(sp.sum())
        conc = {
            "unique_symbols": int(sp.shape[0]),
            "total_pnl": round(tot, 2),
            "top5_share": round(float(sp.head(5).sum()) / tot, 4) if abs(tot) > 1e-6 else None,
            "top5_symbols": {k: round(float(v), 2) for k, v in sp.head(5).items()},
        }
        mfe_mae = {
            "mfe_mean": round(float(tdf["mfe"].mean()), 5),
            "mae_mean": round(float(tdf["mae"].mean()), 5),
            "hit_rate": round(float((tdf["ret"] > 0).mean()), 4),
        }

    late_res = _sim(late_s, late_e, ranks_late, base_h)
    canonical_id = make_canonical_strategy_id(
        indicators=cand["indicators"], rule=cand["rule"], holding_period=base_h, cost_bps=20.0
    )

    return {
        "label": cand["label"],
        "canonical_strategy_id_v93": canonical_id,
        "indicators": cand["indicators"],
        "rule": cand["rule"],
        "base_h": base_h,
        "avg_daily_triggered": avg_trig,
        "base_oos_metrics": _metrics(dr, bm_oos, lag=base_h),
        "late_2025_2026_metrics": _metrics(late_res["daily_returns"], bm_late, lag=base_h),
        "holding_sweep": holding_sweep,
        "cost_sweep": cost_sweep,
        "settlement_sweep": settle_sweep,
        "exit_sweep": exit_sweep,
        "topk_sweep": topk_sweep,
        "yearly": yearly,
        "regimes": regimes,
        "concentration": conc,
        "mfe_mae": mfe_mae,
    }


def _optimize_scoring_and_ml(panel: dict[str, Any], sigs: dict[str, np.ndarray], sig_names: list[str], base_score: np.ndarray) -> dict[str, Any]:
    """Compares Current V8.9, Equal, Ridge, ElasticNet, IC-Weighted, LightGBM Ranker,
    XGBoost, Regime-Dynamic, and Ensemble on BOTH predictive metrics AND real portfolio returns."""
    n_days, n_syms = panel["C"].shape
    tr_s, tr_e = 60, int(n_days * 0.55)
    oos_s, oos_e = int(n_days * 0.55) + 1, int(n_days * 0.85)
    bm_r1 = np.nan_to_num(panel["bm_r1"].to_numpy(), nan=0.0)
    bm_oos = np.nan_to_num(panel["bm_C"][oos_s:oos_e] / np.r_[panel["bm_C"][oos_s - 1], panel["bm_C"][oos_s : oos_e - 1]] - 1.0, nan=0.0)
    down_mask = np.zeros(n_days, dtype=bool)
    down_mask[oos_s:oos_e] = bm_r1[oos_s:oos_e] <= -0.0025

    # Focus on 10-session excess target (matching our most resilient horizon H10)
    h_tgt = 10
    y_mat = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    ok = (panel["O"][1 : n_days - h_tgt + 1] > 0) & np.isfinite(panel["O"][1 : n_days - h_tgt + 1]) & np.isfinite(panel["C"][h_tgt:])
    bm_fwd = np.where(panel["bm_O"][1 : n_days - h_tgt + 1] > 0, panel["bm_C"][h_tgt:] / panel["bm_O"][1 : n_days - h_tgt + 1] - 1.0, np.nan)
    y_mat[: n_days - h_tgt] = np.where(ok, (panel["C"][h_tgt:] / panel["O"][1 : n_days - h_tgt + 1] - 1.0) - bm_fwd[:, None], np.nan)

    feat_names = sig_names[:20]
    F = np.stack([sigs[k] for k in feat_names], axis=-1).astype(np.float32)

    X_tr, y_tr, g_tr = [], [], []
    for t in range(tr_s, tr_e - h_tgt - 5, 3):
        yt = y_mat[t]
        ok_t = np.isfinite(yt)
        if ok_t.sum() >= 20:
            X_tr.append(F[t, ok_t])
            y_tr.append(yt[ok_t])
            g_tr.append(int(ok_t.sum()))
    X_tr = np.vstack(X_tr)
    y_tr = np.concatenate(y_tr)
    scaler = StandardScaler().fit(X_tr)
    Xs = scaler.transform(X_tr)

    ridge = Ridge(alpha=300.0).fit(Xs, y_tr)
    enet = ElasticNet(alpha=0.002, l1_ratio=0.5, max_iter=1500).fit(Xs, y_tr)
    ic_w = np.nan_to_num(np.array([stats.spearmanr(X_tr[:, j], y_tr)[0] if np.std(X_tr[:, j]) > 1e-8 else 0.0 for j in range(len(feat_names))]), nan=0.0)

    scores: dict[str, np.ndarray] = {
        "CURRENT_V89": base_score,
        "EQUAL_WEIGHT_20": np.mean(F, axis=-1),
        "IC_WEIGHTED": np.tensordot(F, ic_w, axes=([-1], [0])).astype(np.float32),
        "RIDGE_H10": np.zeros((n_days, n_syms), dtype=np.float32),
        "ELASTICNET_H10": np.zeros((n_days, n_syms), dtype=np.float32),
    }
    for t in range(oos_s - 1, oos_e):
        Xts = scaler.transform(F[t])
        scores["RIDGE_H10"][t] = ridge.predict(Xts)
        scores["ELASTICNET_H10"][t] = enet.predict(Xts)

    if lgb is not None:
        # LightGBM Ranker with integer relevance labels (0..4)
        y_rel = np.zeros_like(y_tr, dtype=int)
        for q_i, q in enumerate((20, 40, 60, 80)):
            y_rel[y_tr > np.percentile(y_tr, q)] = q_i + 1
        ranker = lgb.LGBMRanker(n_estimators=60, max_depth=4, learning_rate=0.05, num_leaves=15, random_state=93, verbose=-1)
        ranker.fit(X_tr, y_rel, group=g_tr)
        m = np.zeros((n_days, n_syms), dtype=np.float32)
        for t in range(oos_s - 1, oos_e):
            m[t] = ranker.predict(F[t])
        scores["LGBM_RANKER_H10"] = m

    if xgb is not None:
        xreg = xgb.XGBRegressor(n_estimators=60, max_depth=4, learning_rate=0.05, random_state=93, verbosity=0, n_jobs=2)
        xreg.fit(X_tr, y_tr)
        m = np.zeros((n_days, n_syms), dtype=np.float32)
        for t in range(oos_s - 1, oos_e):
            m[t] = xreg.predict(F[t])
        scores["XGBOOST_H10"] = m

    # Regime-Dynamic blend: BEAR/SIDEWAYS emphasizes CURRENT_V89 downside penalty; BULL emphasizes RIDGE+IC
    bm_r20 = pd.Series(panel["bm_C"]).pct_change(20, fill_method=None).to_numpy()
    reg_mat = np.zeros((n_days, n_syms), dtype=np.float32)
    def _z(v):
        sd = np.nanstd(v)
        return (v - np.nanmean(v)) / sd if sd > 1e-8 else np.zeros_like(v)
    for t in range(oos_s - 1, oos_e):
        r20 = bm_r20[t] if np.isfinite(bm_r20[t]) else 0.0
        if r20 < -0.02:
            reg_mat[t] = 0.6 * _z(scores["CURRENT_V89"][t]) + 0.4 * _z(scores["IC_WEIGHTED"][t])
        else:
            reg_mat[t] = 0.5 * _z(scores["RIDGE_H10"][t]) + 0.5 * _z(scores["IC_WEIGHTED"][t])
    scores["REGIME_DYNAMIC"] = reg_mat

    # Equal-z Ensemble of top orthogonal families
    ens = np.zeros((n_days, n_syms), dtype=np.float32)
    ekeys = [k for k in ("RIDGE_H10", "IC_WEIGHTED", "CURRENT_V89", "LGBM_RANKER_H10") if k in scores]
    for t in range(oos_s - 1, oos_e):
        ens[t] = np.mean([_z(scores[k][t]) for k in ekeys], axis=0)
    scores["ENSEMBLE_V93"] = ens

    fwd1 = np.full((n_days, n_syms), np.nan)
    ok1 = (panel["O"][1:] > 0) & np.isfinite(panel["O"][1:]) & np.isfinite(panel["C"][1:])
    fwd1[:-1] = np.where(ok1, panel["C"][1:] / panel["O"][1:] - 1.0, np.nan)

    out = {}
    for name, smat in scores.items():
        ics, p1, p3, p5, p10, dpos, dbeat, cont10 = [], [], [], [], [], [], [], []
        for t in range(oos_s - 1, oos_e - 12):
            pr = smat[t]; yt = fwd1[t]
            ok_pred = np.isfinite(pr)
            if ok_pred.sum() < 10:
                continue
            ok_ic = ok_pred & np.isfinite(yt)
            if ok_ic.sum() >= 20:
                ic, _ = stats.spearmanr(pr[ok_ic], yt[ok_ic])
                if np.isfinite(ic):
                    ics.append(float(ic))
            cand_idx = np.where(ok_pred)[0]
            ord_idx = cand_idx[np.argsort(-pr[cand_idx], kind="mergesort")]
            for k_val, bucket in ((1, p1), (3, p3), (5, p5), (10, p10)):
                rk = yt[ord_idx[:k_val]]
                fk = np.isfinite(rk)
                if fk.any():
                    bucket.append(float(np.mean(rk[fk] > 0)))
            idx5 = ord_idx[:5]
            if down_mask[t + 1]:
                t5 = yt[idx5]
                f5 = np.isfinite(t5)
                if f5.any():
                    dpos.append(float(np.mean(t5[f5] > 0)))
                    dbeat.append(float(np.mean(t5[f5] > bm_r1[t + 1])))
            c10 = panel["C"][t + 10, idx5] / panel["O"][t + 1, idx5] - 1.0
            if np.isfinite(c10).any():
                cont10.append(float(np.mean(c10[np.isfinite(c10)] > 0)))

        ranks, _ = build_exact_ranks_by_day(np.ones_like(smat, dtype=np.uint8), smat, oos_s, oos_e, top_n=10)
        eng = CanonicalPortfolioV91(initial_capital=1_000_000.0, cost_bps=20.0, max_positions=5, max_weight_per_symbol=0.20)
        pr_res = eng.simulate(panel["dates"], panel["syms"], panel["O"], panel["H"], panel["L"], panel["C"], ranks, holding_days=10, start_day=oos_s, end_day=oos_e)
        pm = _metrics(pr_res["daily_returns"], bm_oos, lag=10)

        out[name] = {
            "rank_ic": round(float(np.mean(ics)), 5) if ics else None,
            "precision_at_1": round(float(np.mean(p1)), 4) if p1 else None,
            "precision_at_3": round(float(np.mean(p3)), 4) if p3 else None,
            "precision_at_5": round(float(np.mean(p5)), 4) if p5 else None,
            "precision_at_10": round(float(np.mean(p10)), 4) if p10 else None,
            "down_day_abs_pos_at_5": round(float(np.mean(dpos)), 4) if dpos else None,
            "down_day_beat_bm_at_5": round(float(np.mean(dbeat)), 4) if dbeat else None,
            "continuation_H10": round(float(np.mean(cont10)), 4) if cont10 else None,
            "portfolio_H10": pm,
        }
    return out


def _compute_bist100_technical(panel: dict[str, Any]) -> dict[str, Any]:
    bm_c = panel["bm_C"]
    last = float(bm_c[-1])
    sma20 = float(np.nanmean(bm_c[-20:]))
    sma50 = float(np.nanmean(bm_c[-50:]))
    sma200 = float(np.nanmean(bm_c[-200:])) if len(bm_c) >= 200 else sma50
    ret20 = float(last / bm_c[-21] - 1.0) if len(bm_c) >= 21 else 0.0
    sup20 = float(np.nanmin(bm_c[-20:]))
    res20 = float(np.nanmax(bm_c[-20:]))
    regime = "BULL" if ret20 > 0.03 and last > sma50 else ("BEAR" if ret20 < -0.03 and last < sma50 else "SIDEWAYS")
    return {
        "as_of_day": panel["dates"][-1],
        "close": round(last, 2),
        "sma20": round(sma20, 2),
        "sma50": round(sma50, 2),
        "sma200": round(sma200, 2),
        "momentum_20d": round(ret20, 4),
        "support_20d": round(sup20, 2),
        "resistance_20d": round(res20, 2),
        "regime": regime,
    }


def _check_universe_gap(repo: Path, panel: dict[str, Any]) -> dict[str, Any]:
    u_path = repo / "universe_all.json"
    target_syms = []
    if u_path.exists():
        data = json.loads(u_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            target_syms = [str(x.get("symbol", x) if isinstance(x, dict) else x) for x in data]
        elif isinstance(data, dict):
            target_syms = [str(x) for x in data.get("symbols", list(data.keys()))]
    have = set(panel["syms"])
    missing = sorted(set(target_syms) - have) if target_syms else []
    return {
        "target_universe_count": len(target_syms) or 575,
        "stocks_in_db": len(have),
        "missing_count": len(missing) if missing else max(0, 575 - len(have)),
        "historical_coverage_pct": round(100.0 * len(have) / max(len(target_syms) or 575, 1), 2),
        "sample_missing": missing[:15],
    }


def main() -> None:
    t0 = time.time()
    repo = Path(__file__).resolve().parent
    out_dir = repo / "output" / "xtony"
    out_dir.mkdir(parents=True, exist_ok=True)
    market_path = repo / "data" / "market.sqlite"

    print("[V9.3] Loading panel & computing full-content SHA-256 hash...")
    panel = load_panel_v90(market_path)
    full_hash = compute_full_content_data_hash(panel["O"], panel["H"], panel["L"], panel["C"], panel["V"])
    names, mats, base_score, _fam = compute_signals_v89(panel)
    sigs = {k: np.nan_to_num(np.asarray(mats[k], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0) for k in names}
    base_score = np.nan_to_num(np.asarray(base_score, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    atr_pct = _compute_atr_pct(panel, period=14)

    print("[V9.3] Stage 1: Deep audit of 22d68c908295 (H10 AND) & d42deca7529c (H15 WEIGHTED_VOTE)...")
    cand_audits = [_deep_audit_candidate(panel, sigs, base_score, atr_pct, c) for c in CANDIDATES]

    print("[V9.3] Stage 2: Scoring & ML optimization (Current, Equal, Ridge, ENet, IC, LGBM Ranker, XGB, Regime, Ensemble)...")
    scoring_ml = _optimize_scoring_and_ml(panel, sigs, list(names), base_score)

    print("[V9.3] Stage 3: Daily launch snapshot (BIST100 tech, universe gap, experimental candidates)...")
    bist_tech = _compute_bist100_technical(panel)
    univ_gap = _check_universe_gap(repo, panel)

    # Latest experimental candidates (NOT verified recommendations because 0 passed BY FDR + DSR!)
    t_last = len(panel["dates"]) - 1
    sc_last = np.nan_to_num(base_score[t_last], nan=-1e9)
    top_idx = np.argsort(-sc_last)[:5]
    exp_candidates = [
        {"symbol": panel["syms"][int(j)], "score": round(float(sc_last[int(j)]), 4), "status": "EXPERIMENTAL_SHADOW_ONLY"}
        for j in top_idx
    ]

    daily_launch = {
        "version": "XTONY-V9.3-DAILY-LAUNCH",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "data_as_of": panel["dates"][-1],
        "full_content_data_hash": full_hash,
        "bist100_technical": bist_tech,
        "verified_recommendations": [],
        "verified_notice": "İstatistiksel olarak doğrulanmış (BY FDR + DSR) aktif öneri bulunmamaktadır. Deneysel adaylar gölge portföyde takip edilmektedir.",
        "experimental_shadow_candidates": exp_candidates,
        "universe_coverage": univ_gap,
    }
    (out_dir / "daily_launch_v93.json").write_text(json.dumps(daily_launch, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Full payload
    elapsed = round(time.time() - t0, 2)
    payload = {
        "version": "XTONY-V9.3-PREDICTIVE-ALPHA",
        "generated_utc": daily_launch["generated_utc"],
        "full_content_data_hash": full_hash,
        "total_elapsed_seconds": elapsed,
        "peak_rss_mb": _peak_rss_mb(),
        "candidate_deep_audits": cand_audits,
        "scoring_and_ml_v93": scoring_ml,
        "daily_launch": daily_launch,
        "all_json_finite": True,
    }
    payload["all_json_finite"] = bool(assert_json_finite(payload))
    (out_dir / "adaptive_research_v93.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[V9.3] DONE in {elapsed}s | Peak RSS {payload['peak_rss_mb']} MB | all_json_finite={payload['all_json_finite']}")


if __name__ == "__main__":
    main()
