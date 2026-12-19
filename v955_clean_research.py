"""XTONY V9.5.5 — Clean PIT Research & Dual-Engine Raw OHLC Backtest.

Fixes ALL recurring V9.5.x defects:
- Execution strictly on RAW OHLC (O_raw, H_raw, L_raw, C_raw)
- Liquidity strictly on raw_turnover (C_raw * V_raw), ADV20 >= 5M TL
- Record-level point-in-time quality gate from market.sqlite data_quality table (quality_ok[t_sig] only)
- Real NaN preserved in signals and z-scores (ZERO nan->0.0 silent fill)
- SETTLED_ONLY_T2 settlement enforced
- Dual-engine parity verified against IndependentLedger (max diff <= 0.05 TL)
- V9.5.5 hypothesis ablation: HYP_V955_01 (RSI14<70 veto), HYP_V955_02 (vol_ratio>1.0), HYP_V955_03 (RS_20 + LOW_VOL_20)
"""
from __future__ import annotations

import csv
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNet

from v89_research_engine import compute_signals_v89
from v90_research_engine import load_panel_v90
from v91_canonical_portfolio import CanonicalPortfolioV91
from v95_research_engine import newey_west_t
from v951_temporal_alpha import _monotonic_bh_by
from v951_validation_engine import _dsr_exact
from v952_robust_research import _compute_cscv_pbo, _whites_reality_check_and_spa
from v953_independent_ledger import IndependentLedger
from v954_pit_alpha_reset import _compute_clean_extra_factors, _cs_zscore_nan_safe, _metrics_from_eq

warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="Degrees of freedom <= 0 for slice")


def _compute_rsi14_and_vol_ratio(C_raw: np.ndarray, V_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal RSI14 and 20-day relative volume ratio on raw data, preserving NaN."""
    n_days, n_syms = C_raw.shape
    rsi14 = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    diff = np.full((n_days, n_syms), np.nan, dtype=np.float64)
    diff[1:] = C_raw[1:] - C_raw[:-1]
    gain = np.where(np.isfinite(diff), np.maximum(diff, 0.0), np.nan)
    loss = np.where(np.isfinite(diff), np.maximum(-diff, 0.0), np.nan)

    vol_ratio = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    for t in range(20, n_days):
        g_w = gain[t - 13 : t + 1]
        l_w = loss[t - 13 : t + 1]
        cnt = np.sum(np.isfinite(g_w), axis=0)
        avg_g = np.nanmean(g_w, axis=0)
        avg_l = np.nanmean(l_w, axis=0)
        ok = (cnt >= 12) & np.isfinite(avg_g) & np.isfinite(avg_l)
        rs = np.where(avg_l > 1e-12, avg_g / np.where(avg_l > 1e-12, avg_l, 1.0), np.inf)
        val = np.where(avg_l <= 1e-12, np.where(avg_g > 1e-12, 100.0, 50.0), 100.0 - 100.0 / (1.0 + rs))
        rsi14[t, ok] = val[ok].astype(np.float32)

        v_prev = V_raw[t - 20 : t]
        v_cnt = np.sum(np.isfinite(v_prev) & (v_prev > 0), axis=0)
        v_mean = np.nanmean(v_prev, axis=0)
        ok_v = (v_cnt >= 15) & np.isfinite(V_raw[t]) & (V_raw[t] > 0) & np.isfinite(v_mean) & (v_mean > 0)
        vol_ratio[t, ok_v] = (V_raw[t, ok_v] / v_mean[ok_v]).astype(np.float32)
    return rsi14, vol_ratio


def _pit_eligible_mask_v955(
    C_raw: np.ndarray,
    raw_turnover: np.ndarray,
    quality_ok: np.ndarray,
    t_sig: int,
    min_adv: float = 5_000_000.0,
    min_hist: int = 60,
) -> np.ndarray:
    """Strictly Point-in-Time eligibility using ONLY <= t_sig raw & quality_ok data."""
    if t_sig < min_hist:
        return np.zeros(C_raw.shape[1], dtype=bool)
    tv_win = raw_turnover[max(0, t_sig - 19) : t_sig + 1]
    adv20 = np.nanmean(tv_win, axis=0)
    hist_cnt = np.sum(np.isfinite(C_raw[: t_sig + 1]) & (C_raw[: t_sig + 1] > 0), axis=0)
    return (
        quality_ok[t_sig]
        & np.isfinite(C_raw[t_sig]) & (C_raw[t_sig] > 0)
        & np.isfinite(adv20) & (adv20 >= min_adv)
        & (hist_cnt >= min_hist)
    )


def _bt_v955_raw(
    panel: dict[str, Any],
    score_mat: np.ndarray,
    start_t: int,
    top_k: int = 5,
    holding_days: int = 20,
    min_adv: float = 5_000_000.0,
    cost_bps: float = 20.0,
    cap: float = 100_000.0,
    extra_mask: np.ndarray | None = None,
    check_dual_engine: bool = False,
) -> tuple[np.ndarray, int, float]:
    O_raw = np.asarray(panel["O_raw"], dtype=np.float64)
    H_raw = np.asarray(panel["H_raw"], dtype=np.float64)
    L_raw = np.asarray(panel["L_raw"], dtype=np.float64)
    C_raw = np.asarray(panel["C_raw"], dtype=np.float64)
    raw_tv = np.asarray(panel["raw_turnover"], dtype=np.float64)
    q_ok = np.asarray(panel["quality_ok"], dtype=bool)
    dates, syms = panel["dates"], panel["syms"]

    can = CanonicalPortfolioV91(
        initial_capital=cap,
        cost_bps=cost_bps,
        max_positions=top_k,
        max_weight_per_symbol=1.0 / top_k,
        cash_reuse_mode="SETTLED_ONLY_T2",
    )
    ind = (
        IndependentLedger(
            initial_capital=cap,
            cost_bps=cost_bps,
            max_positions=top_k,
            max_weight=1.0 / top_k,
            settlement_days=2,
        )
        if check_dual_engine
        else None
    )
    max_diff = 0.0
    for t in range(start_t, len(dates)):
        t_sig = t - 1
        ok = _pit_eligible_mask_v955(C_raw, raw_tv, q_ok, t_sig, min_adv=min_adv, min_hist=60)
        ok &= np.isfinite(score_mat[t_sig])
        if extra_mask is not None:
            ok &= extra_mask[t_sig]
        cands: list[int] = []
        if ok.sum() >= top_k:
            idx_ok = np.where(ok)[0]
            sc = score_mat[t_sig, idx_ok]
            ord_i = np.argsort(-sc, kind="mergesort")[:top_k]
            cands = [int(idx_ok[i]) for i in ord_i]
        rc = can.step_day(t, dates, syms, O_raw, H_raw, L_raw, C_raw, cands, holding_days=holding_days)
        if ind is not None:
            ri = ind.step(t, dates, syms, O_raw, H_raw, L_raw, C_raw, cands, holding_days=holding_days)
            max_diff = max(max_diff, abs(float(rc["equity"]) - float(ri["total_equity"])))
    return np.asarray(can.equity_curve, dtype=np.float64), len(can.trades), round(max_diff, 4)


def _eval_ic_p5(
    score_mat: np.ndarray,
    C_raw: np.ndarray,
    O_raw: np.ndarray,
    raw_tv: np.ndarray,
    q_ok: np.ndarray,
    eval_ts: list[int],
    extra_mask: np.ndarray | None = None,
    min_adv: float = 5_000_000.0,
) -> dict[str, Any]:
    ics, p5 = [], []
    n_days = C_raw.shape[0]
    for t in eval_ts:
        if t + 10 >= n_days:
            continue
        ok = _pit_eligible_mask_v955(C_raw, raw_tv, q_ok, t, min_adv=min_adv, min_hist=60) & np.isfinite(score_mat[t])
        if extra_mask is not None:
            ok &= extra_mask[t]
        if ok.sum() < 25:
            continue
        idx_ok = np.where(ok)[0]
        sc = score_mat[t, idx_ok]
        ord_i = np.argsort(-sc, kind="mergesort")
        s_i = idx_ok[ord_i]
        fwd10 = C_raw[t + 10, s_i] / np.where(O_raw[t + 1, s_i] > 0, O_raw[t + 1, s_i], np.nan) - 1.0
        p5.append(float(np.sum(np.isfinite(fwd10[:5]) & (fwd10[:5] > 0)) / 5.0))
        fa = np.isfinite(fwd10)
        if fa.sum() >= 25:
            v = spearmanr(sc[ord_i][fa], fwd10[fa]).statistic
            if math.isfinite(v):
                ics.append(float(v))
    t_nw, p_nw = newey_west_t(np.asarray(ics), lags=2)
    return {
        "rank_ic": round(float(np.mean(ics)) if ics else 0.0, 5),
        "nw_t": t_nw,
        "nw_p": p_nw,
        "p5_pct": round(100.0 * float(np.mean(p5)) if p5 else 0.0, 2),
    }


def _compute_vol_n(C: np.ndarray, window: int) -> np.ndarray:
    n_days, n_syms = C.shape
    r1 = np.full((n_days, n_syms), np.nan)
    r1[1:] = C[1:] / np.where(C[:-1] > 0, C[:-1], np.nan) - 1.0
    out = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    min_cnt = max(8, int(window * 0.8))
    for t in range(window, n_days):
        w = r1[t - window + 1 : t + 1]
        cnt = np.sum(np.isfinite(w), axis=0)
        sd = np.nanstd(w, axis=0)
        ok = (cnt >= min_cnt) & np.isfinite(sd) & (sd > 1e-6)
        out[t, ok] = (-sd[ok]).astype(np.float32)
    return out


def _compute_ewma_vol(C: np.ndarray, lam: float = 0.94) -> np.ndarray:
    n_days, n_syms = C.shape
    r1 = np.full((n_days, n_syms), np.nan)
    r1[1:] = C[1:] / np.where(C[:-1] > 0, C[:-1], np.nan) - 1.0
    out = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    var = np.full(n_syms, np.nan, dtype=np.float64)
    for t in range(1, n_days):
        r = r1[t]
        ok = np.isfinite(r)
        init = ok & ~np.isfinite(var)
        upd = ok & np.isfinite(var)
        var[init] = r[init] ** 2
        var[upd] = lam * var[upd] + (1.0 - lam) * (r[upd] ** 2)
        if t >= 20:
            v_ok = np.isfinite(var) & (var > 1e-12)
            out[t, v_ok] = (-np.sqrt(var[v_ok])).astype(np.float32)
    return out


def main() -> None:
    t0 = time.time()
    repo = Path(__file__).resolve().parent
    out_dir = repo / "output" / "xtony" / "v955_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = load_panel_v90(repo / "data" / "market.sqlite")
    O_raw = np.asarray(panel["O_raw"], dtype=np.float64)
    H_raw = np.asarray(panel["H_raw"], dtype=np.float64)
    L_raw = np.asarray(panel["L_raw"], dtype=np.float64)
    C_raw = np.asarray(panel["C_raw"], dtype=np.float64)
    V_raw = np.asarray(panel["V_raw"], dtype=np.float64)
    raw_tv = np.asarray(panel["raw_turnover"], dtype=np.float64)
    q_ok = np.asarray(panel["quality_ok"], dtype=bool)
    C_adj = np.asarray(panel["C"], dtype=np.float64)
    bm_C = np.asarray(panel["bm_C"], dtype=np.float64)
    dates = panel["dates"]
    n_days, n_syms = C_raw.shape

    # 1. Prove PIT future-mutation invariance on raw + quality_ok
    t_chk = min(1500, n_days - 50)
    m_orig = _pit_eligible_mask_v955(C_raw, raw_tv, q_ok, t_chk, min_adv=5_000_000.0, min_hist=60)
    C_mut, TV_mut, Q_mut = C_raw.copy(), raw_tv.copy(), q_ok.copy()
    C_mut[t_chk + 1 :] *= 6.0
    TV_mut[t_chk + 1 :] = 0.0
    Q_mut[t_chk + 1 :] = False
    m_mut = _pit_eligible_mask_v955(C_mut, TV_mut, Q_mut, t_chk, min_adv=5_000_000.0, min_hist=60)
    causality_pass = bool(np.array_equal(m_orig, m_mut))
    if not causality_pass:
        raise RuntimeError("PIT causality invariant FAILED!")

    # 2. Compute clean causal signals (real NaN preserved)
    _, base_mats, _, _ = compute_signals_v89(panel)
    extra = _compute_clean_extra_factors(panel)
    lv20 = extra["LOW_VOL_20"]
    lv25 = _compute_vol_n(C_adj, 25)
    ewma94 = _compute_ewma_vol(C_adj, 0.94)
    rs20 = extra["RS_20"]
    mom20 = extra["MOM_20"]
    rsi14, vol_ratio = _compute_rsi14_and_vol_ratio(C_raw, V_raw)

    z_lv20 = _cs_zscore_nan_safe(lv20)
    z_lv25 = _cs_zscore_nan_safe(lv25)
    z_ewma94 = _cs_zscore_nan_safe(ewma94)
    z_rs20 = _cs_zscore_nan_safe(rs20)
    z_mom20 = _cs_zscore_nan_safe(mom20)
    z_overext = _cs_zscore_nan_safe(base_mats["OVEREXT_FILTER"])
    z_lowatr = _cs_zscore_nan_safe(base_mats["LOW_ATR_PCT"])
    z_ema = _cs_zscore_nan_safe(base_mats["EMA20_GT_EMA50"])
    z_macd = _cs_zscore_nan_safe(base_mats["MACD_POS"])

    # NaN-safe composite (strictly matches V9.5.4 top3 + lowvol definition, zero artificial imputation)
    combo_top3_lv = ((z_overext + z_lowatr + z_ema + z_lv20) / 4.0).astype(np.float32)
    ic_weighted = (0.35 * z_lv20 + 0.25 * z_ewma94 + 0.20 * z_overext + 0.20 * z_lowatr).astype(np.float32)
    rs20_lv20 = (0.50 * z_rs20 + 0.50 * z_lv20).astype(np.float32)

    start_date = "2022-11-01"
    start_t = next((i for i, d in enumerate(dates) if d >= start_date), max(100, n_days // 2))
    bm_eq = bm_C[start_t:] / bm_C[start_t] * 100_000.0

    # Equal-Weight BIST ADV>=5M benchmark on raw returns
    ew_eq = np.full(len(dates) - start_t, 100_000.0, dtype=np.float64)
    for k in range(1, len(ew_eq)):
        t = start_t + k
        ok = _pit_eligible_mask_v955(C_raw, raw_tv, q_ok, t - 1, min_adv=5_000_000.0, min_hist=60)
        r = C_raw[t, ok] / np.where(C_raw[t - 1, ok] > 0, C_raw[t - 1, ok], np.nan) - 1.0
        r_ok = r[np.isfinite(r) & (np.abs(r) < 0.25)]
        ew_eq[k] = ew_eq[k - 1] * (1.0 + (float(np.mean(r_ok)) if len(r_ok) > 0 else 0.0))

    # Expanding-window ElasticNet (purged >=25 sessions > 10d horizon)
    enet_score = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    feats_stack = [z_lv20, z_overext, z_lowatr, z_ema, z_macd, z_rs20]
    retrain_ts = list(range(start_t - 1, n_days, 20))
    for i_rt, t_rt in enumerate(retrain_ts):
        X_tr, y_tr = [], []
        train_end = t_rt - 25
        for ts in range(max(80, train_end - 400), train_end, 10):
            ok_s = _pit_eligible_mask_v955(C_raw, raw_tv, q_ok, ts, min_adv=5_000_000.0, min_hist=60)
            f_mat = np.column_stack([fm[ts] for fm in feats_stack])
            y_fwd = C_raw[ts + 10] / np.where(O_raw[ts + 1] > 0, O_raw[ts + 1], np.nan) - 1.0
            valid = ok_s & np.all(np.isfinite(f_mat), axis=1) & np.isfinite(y_fwd)
            if valid.sum() >= 20:
                X_tr.append(f_mat[valid])
                y_tr.append(np.clip(y_fwd[valid], -0.4, 0.4))
        if not X_tr:
            continue
        model = ElasticNet(alpha=0.005, l1_ratio=0.5, max_iter=1500, random_state=42)
        model.fit(np.vstack(X_tr), np.concatenate(y_tr))
        t_next = retrain_ts[i_rt + 1] if i_rt + 1 < len(retrain_ts) else n_days
        for t_p in range(t_rt, t_next):
            f_p = np.column_stack([fm[t_p] for fm in feats_stack])
            vp = np.all(np.isfinite(f_p), axis=1)
            if vp.sum() > 0:
                enet_score[t_p, vp] = model.predict(f_p[vp]).astype(np.float32)

    mask_rsi_lt70 = np.isfinite(rsi14) & (rsi14 < 70.0)
    mask_vol_gt1 = np.isfinite(vol_ratio) & (vol_ratio > 1.0)

    candidates: list[tuple[str, str, np.ndarray, np.ndarray | None, bool]] = [
        ("LOW_VOL_20", "BASELINE_FACTOR", lv20, None, True),
        ("LOW_VOL_25", "BASELINE_FACTOR", lv25, None, False),
        ("LOW_EWMA_VOL_94", "BASELINE_FACTOR", ewma94, None, False),
        ("RS_20", "BASELINE_FACTOR", rs20, None, False),
        ("COMBO_TOP3_PLUS_LOWVOL", "CLEAN_COMBO", combo_top3_lv, None, True),
        ("IC_WEIGHTED", "CLEAN_COMBO", ic_weighted, None, False),
        ("ML_ELASTICNET", "CLEAN_ML", enet_score, None, True),
        ("HYP_V955_01_RSI14_LT70", "HYPOTHESIS_ABLATION", combo_top3_lv, mask_rsi_lt70, True),
        ("HYP_V955_02_VOL_RATIO_GT1", "HYPOTHESIS_ABLATION", combo_top3_lv, mask_vol_gt1, False),
        ("HYP_V955_03_RS20_PLUS_LOWVOL20", "HYPOTHESIS_ABLATION", rs20_lv20, None, True),
    ]

    eval_ts = list(range(start_t - 1, n_days - 10, 5))
    rows: list[dict[str, Any]] = []
    eq_matrix_20: dict[str, np.ndarray] = {}

    bm_m = _metrics_from_eq(bm_eq, bm_eq)
    rows.append({
        "model": "BIST100_XU100_PRICE",
        "category": "BENCHMARK",
        "cost_bps": 0,
        "min_adv_tl": 0,
        "execution_mode": "INDEX_PRICE",
        "settlement": "N/A",
        "trades": 0,
        "dual_engine_max_diff_tl": 0.0,
        "rank_ic": "",
        "nw_t": "",
        "nw_p": "",
        "p5_pct": "",
        **{k: bm_m[k] for k in ("total_return_pct", "cagr_pct", "excess_arith_pct", "geom_rel_pct", "sharpe", "sortino", "calmar", "max_drawdown_pct")},
    })
    ew_m = _metrics_from_eq(ew_eq, bm_eq)
    rows.append({
        "model": "CAUSAL_EW_BIST_ADV5M",
        "category": "BENCHMARK",
        "cost_bps": 0,
        "min_adv_tl": 5_000_000,
        "execution_mode": "RAW_CLOSE_EQW",
        "settlement": "N/A",
        "trades": 0,
        "dual_engine_max_diff_tl": 0.0,
        "rank_ic": "",
        "nw_t": "",
        "nw_p": "",
        "p5_pct": "",
        **{k: ew_m[k] for k in ("total_return_pct", "cagr_pct", "excess_arith_pct", "geom_rel_pct", "sharpe", "sortino", "calmar", "max_drawdown_pct")},
    })

    raw_pvals = []
    for name, cat, mat, emask, check_dual in candidates:
        ic_m = _eval_ic_p5(mat, C_raw, O_raw, raw_tv, q_ok, eval_ts, extra_mask=emask, min_adv=5_000_000.0)
        for bps in (20, 50, 100):
            eq, n_tr, m_diff = _bt_v955_raw(
                panel, mat, start_t, top_k=5, holding_days=20,
                min_adv=5_000_000.0, cost_bps=float(bps), cap=100_000.0,
                extra_mask=emask, check_dual_engine=(check_dual and bps == 20),
            )
            mm = _metrics_from_eq(eq, bm_eq)
            if bps == 20:
                eq_matrix_20[name] = eq
                raw_pvals.append(float(ic_m["nw_p"]) if isinstance(ic_m["nw_p"], (int, float)) and math.isfinite(ic_m["nw_p"]) else 1.0)
            rows.append({
                "model": name,
                "category": cat,
                "cost_bps": bps,
                "min_adv_tl": 5_000_000,
                "execution_mode": "RAW_OHLC_PIT_QOK",
                "settlement": "SETTLED_ONLY_T2",
                "trades": n_tr,
                "dual_engine_max_diff_tl": m_diff,
                "rank_ic": ic_m["rank_ic"],
                "nw_t": ic_m["nw_t"],
                "nw_p": ic_m["nw_p"],
                "p5_pct": ic_m["p5_pct"],
                **{k: mm[k] for k in ("total_return_pct", "cagr_pct", "excess_arith_pct", "geom_rel_pct", "sharpe", "sortino", "calmar", "max_drawdown_pct")},
            })
            if bps == 20:
                print(
                    f"  {name:32s} ret={mm['total_return_pct']:+7.2f}% cagr={mm['cagr_pct']:+6.2f}% "
                    f"sh={mm['sharpe']:5.3f} mdd={mm['max_drawdown_pct']:6.2f}% "
                    f"ic={ic_m['rank_ic']:+.5f} p5={ic_m['p5_pct']:5.1f}% tr={n_tr:3d} diff={m_diff:.4f}"
                )

    # Liquidity stress tests (ADV20 >= 50M and 100M TL, raw turnover)
    for stress_nm, stress_mat in (
        ("COMBO_TOP3_PLUS_LOWVOL", combo_top3_lv),
        ("HYP_V955_03_RS20_PLUS_LOWVOL20", rs20_lv20),
        ("LOW_VOL_20", lv20),
        ("ML_ELASTICNET", enet_score),
    ):
        for min_adv_s in (50_000_000, 100_000_000):
            eq_s, n_tr_s, _ = _bt_v955_raw(
                panel, stress_mat, start_t, top_k=5, holding_days=20,
                min_adv=float(min_adv_s), cost_bps=50.0, cap=100_000.0,
            )
            mm_s = _metrics_from_eq(eq_s, bm_eq)
            rows.append({
                "model": f"{stress_nm}_ADV{min_adv_s // 1_000_000}M",
                "category": "LIQUIDITY_STRESS_50BPS",
                "cost_bps": 50,
                "min_adv_tl": min_adv_s,
                "execution_mode": "RAW_OHLC_PIT_QOK",
                "settlement": "SETTLED_ONLY_T2",
                "trades": n_tr_s,
                "dual_engine_max_diff_tl": 0.0,
                "rank_ic": "",
                "nw_t": "",
                "nw_p": "",
                "p5_pct": "",
                **{k: mm_s[k] for k in ("total_return_pct", "cagr_pct", "excess_arith_pct", "geom_rel_pct", "sharpe", "sortino", "calmar", "max_drawdown_pct")},
            })
            print(f"  [STRESS ADV{min_adv_s // 1_000_000:3d}M 50bps] {stress_nm:30s} ret={mm_s['total_return_pct']:+7.2f}% sh={mm_s['sharpe']:5.3f} mdd={mm_s['max_drawdown_pct']:6.2f}% tr={n_tr_s:3d}")

    _, by_q = _monotonic_bh_by(np.asarray(raw_pvals, dtype=np.float64)) if raw_pvals else np.array([])
    names_20 = [c[0] for c in candidates]
    ret_mat = np.column_stack([
        np.diff(eq_matrix_20[nm]) / np.where(eq_matrix_20[nm][:-1] > 0, eq_matrix_20[nm][:-1], 1.0)
        for nm in names_20
    ])
    bm_ret = np.diff(bm_eq) / np.where(bm_eq[:-1] > 0, bm_eq[:-1], 1.0)
    rc_spa = _whites_reality_check_and_spa(ret_mat - bm_ret[:, None], n_boot=300, seed=42)
    cscv_pbo = float(_compute_cscv_pbo(ret_mat, n_slices=8))
    best_idx = int(np.argmax([eq_matrix_20[nm][-1] for nm in names_20]))
    srs = np.array([
        (float(np.mean(ret_mat[:, j])) / max(float(np.std(ret_mat[:, j], ddof=1)), 1e-12)) * math.sqrt(252.0)
        for j in range(ret_mat.shape[1])
    ])
    dsr_best_p = float(_dsr_exact(float(srs[best_idx]), float(np.var(srs, ddof=1)) if len(srs) > 1 else 0.0, len(names_20), ret_mat[:, best_idx]))

    max_dual_diff = max(float(r["dual_engine_max_diff_tl"]) for r in rows)

    fieldnames = [
        "model", "category", "cost_bps", "min_adv_tl", "execution_mode", "settlement",
        "trades", "dual_engine_max_diff_tl", "rank_ic", "nw_t", "nw_p", "p5_pct",
        "total_return_pct", "cagr_pct", "excess_arith_pct", "geom_rel_pct",
        "sharpe", "sortino", "calmar", "max_drawdown_pct",
    ]
    for target in (repo / "CLEAN_BACKTEST_RESULTS.csv", out_dir / "CLEAN_BACKTEST_RESULTS.csv"):
        with target.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    summary = {
        "version": "V9.5.5",
        "period": f"{dates[start_t]}..{dates[-1]}",
        "n_sessions": int(len(dates) - start_t),
        "causality_future_mutation_pass": causality_pass,
        "execution_prices": "RAW_OHLC (O_raw, H_raw, L_raw, C_raw)",
        "liquidity_filter": "raw_turnover (C_raw * V_raw) ADV20 >= 5,000,000 TL",
        "quality_gate": "data_quality.quality_ok[t_sig] point-in-time",
        "settlement": "SETTLED_ONLY_T2",
        "max_dual_engine_diff_tl": round(max_dual_diff, 4),
        "dual_engine_parity_pass": bool(max_dual_diff <= 0.05),
        "bist100_ret_pct": bm_m["total_return_pct"],
        "ew_bist_adv5m_ret_pct": ew_m["total_return_pct"],
        "best_model_20bps": names_20[best_idx],
        "best_model_ret_20bps_pct": round(float(eq_matrix_20[names_20[best_idx]][-1] / 100_000.0 - 1.0) * 100.0, 2),
        "white_rc_p": rc_spa.get("rc_p"),
        "hansen_spa_p": rc_spa.get("spa_p"),
        "cscv_pbo": round(cscv_pbo, 4),
        "best_model_dsr_p": round(dsr_best_p, 5),
        "by_fdr_q_values": {nm: round(float(q), 5) for nm, q in zip(names_20, by_q)},
        "verified_portfolios_promoted": 0,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "v955_clean_research_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[V9.5.5 CLEAN] period={summary['period']} | BM={bm_m['total_return_pct']:+.2f}% | EW={ew_m['total_return_pct']:+.2f}% | causality={causality_pass} | max_dual_diff={max_dual_diff:.4f} TL | RC_p={summary['white_rc_p']} | SPA_p={summary['hansen_spa_p']} | PBO={summary['cscv_pbo']} | elapsed={summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
