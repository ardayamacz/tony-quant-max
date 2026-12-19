"""XTONY QUANT MAX V9.8.0 — Packet 2: Momentum Intelligence Engine.

1. 21 Momentum Periods (MOM2..MOM252) with IC, Rank IC, HAC-ICIR, Top-1/3/5/10
   net positive, down-day positive, unbraked & BM100+PPF metrics.
2. Advanced Momentum Factors: residual, risk-adjusted, skip-period,
   acceleration, curvature, consistency, volume-confirmed, breakout-confirmed.
3. Controlled Momentum Combinations on identical BM100 + net 17.5% PPF + T+1 ledger.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import v960_alpha_ml_and_perf as v60
from v965_core_engines import build_tr_rf_daily
from v967_aligned_lab import compute_aligned_labels
from v979_forensic_audit_suite import (
    PPF_FEE_ANN,
    PPF_STOPAJ_INDIV,
    compute_net_ppf_daily,
    make_causal_ma_weights,
    run_event_driven_ppf_overlay,
    run_staggered_returns,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def newey_west_icir(ic_series: np.ndarray, max_lag: int = 5) -> float:
    x = ic_series[np.isfinite(ic_series)]
    n = len(x)
    if n < 20:
        return 0.0
    mu = float(np.mean(x))
    xc = x - mu
    g0 = float(np.dot(xc, xc) / n)
    var_lr = g0
    for lag in range(1, min(max_lag, n - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        gl = float(np.dot(xc[lag:], xc[:-lag]) / n)
        var_lr += 2.0 * w * gl
    if var_lr <= 1e-12:
        return 0.0
    return float((mu / np.sqrt(var_lr)) * np.sqrt(252.0))


def score_ic_and_topk(sig: np.ndarray, st_ret1: np.ndarray, bm_ret1: np.ndarray, liq_mask: np.ndarray, days: np.ndarray, cost_rt: float = 0.0025) -> dict:
    ics = []
    t1_pos, t3_pos, t5_pos, t10_pos, dn_pos = [], [], [], [], []
    for t in days:
        m = liq_mask[t] & np.isfinite(sig[t]) & np.isfinite(st_ret1[t])
        if np.sum(m) < 15:
            continue
        x = sig[t, m]
        y = st_ret1[t, m] - cost_rt
        xr = pd.Series(x).rank().values
        yr = pd.Series(y).rank().values
        if np.std(xr) > 0 and np.std(yr) > 0:
            ics.append(float(np.corrcoef(xr, yr)[0, 1]))
        ord_idx = np.argsort(-x)
        t1_pos.append(float(y[ord_idx[0]] > 0))
        t3_pos.append(float(np.mean(y[ord_idx[:3]] > 0)))
        t5_pos.append(float(np.mean(y[ord_idx[:5]] > 0)))
        t10_pos.append(float(np.mean(y[ord_idx[:10]] > 0)))
        if np.isfinite(bm_ret1[t]) and bm_ret1[t] < 0:
            dn_pos.append(float(np.mean(y[ord_idx[:5]] > 0)))
    ic_arr = np.asarray(ics, dtype=np.float64)
    return {
        "rank_ic": round(float(np.mean(ic_arr)) if len(ic_arr) else 0.0, 4),
        "hac_icir": round(newey_west_icir(ic_arr, max_lag=5), 3),
        "top1_net_pos_pct": round(float(np.mean(t1_pos) * 100.0) if t1_pos else 0.0, 2),
        "top3_net_pos_pct": round(float(np.mean(t3_pos) * 100.0) if t3_pos else 0.0, 2),
        "top5_net_pos_pct": round(float(np.mean(t5_pos) * 100.0) if t5_pos else 0.0, 2),
        "top10_net_pos_pct": round(float(np.mean(t10_pos) * 100.0) if t10_pos else 0.0, 2),
        "down_top5_pos_pct": round(float(np.mean(dn_pos) * 100.0) if dn_pos else 0.0, 2),
    }


def make_mom(C: np.ndarray, p: int, skip: int = 0) -> np.ndarray:
    T, N = C.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    with np.errstate(all="ignore"):
        if skip == 0:
            out[p:] = C[p:] / C[:-p] - 1.0
        else:
            out[p:] = C[skip : T - p + skip] / C[: T - p] - 1.0 if p > skip else np.nan
    return out


def make_mom_skip(C: np.ndarray, lookback: int, skip: int) -> np.ndarray:
    T, N = C.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    with np.errstate(all="ignore"):
        if lookback > skip:
            out[lookback:] = C[skip : T - (lookback - skip)] / C[: T - lookback] - 1.0
    return out


def cs_rank(mat: np.ndarray, liq_mask: np.ndarray) -> np.ndarray:
    df = pd.DataFrame(np.where(liq_mask, mat, np.nan))
    return df.rank(axis=1, pct=True).values - 0.5


def main() -> None:
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    T, N = C.shape
    V_tl = np.where(np.isfinite(V) & np.isfinite(C), V * C, np.nan)
    dates_str = [str(d.date()) for d in dates_idx]
    rf_gross, _ = build_tr_rf_daily(dates_str)
    rf_ppf = compute_net_ppf_daily(rf_gross, PPF_FEE_ANN, PPF_STOPAJ_INDIV)
    _, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)

    va_days = np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2025-01-01")))[0]
    oo_days = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]
    oos_start = int(oo_days[0])
    val_start, val_end = int(va_days[0]), int(va_days[-1])

    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    st_ret1, bm_ret1 = lbl1["st_ret"], lbl1["bm_ret"]

    # Helper returns & vol
    with np.errstate(all="ignore"):
        ret1 = np.full((T, N), np.nan)
        ret1[1:] = C[1:] / C[:-1] - 1.0
        bm_r1 = np.full(T, np.nan)
        bm_r1[1:] = bm_C[1:] / bm_C[:-1] - 1.0
    vol20 = pd.DataFrame(ret1).rolling(20, min_periods=10).std().values
    vol63 = pd.DataFrame(ret1).rolling(63, min_periods=20).std().values
    v_ma20 = pd.DataFrame(V_tl).rolling(20, min_periods=10).mean().values
    v_ma63 = pd.DataFrame(V_tl).rolling(63, min_periods=20).mean().values
    rel_vol = np.where(v_ma63 > 0, v_ma20 / v_ma63, np.nan)

    # 1. 21 Momentum Periods (MOM2..MOM252)
    print("=== 1. 21 MOMENTUM PERIODS (VAL 2024 SELECTION + OOS 2025-2026) ===")
    periods = [2, 3, 5, 7, 10, 14, 15, 20, 25, 30, 42, 50, 63, 75, 90, 100, 126, 150, 189, 200, 252]
    p_rows = []
    mom_cache = {}
    for p in periods:
        m = make_mom(C, p)
        mom_cache[p] = m
        pm = np.where(liq_mask & np.isfinite(m), m, np.nan)
        val_ic = score_ic_and_topk(m, st_ret1, bm_ret1, liq_mask, va_days)["rank_ic"]
        oo_st = score_ic_and_topk(m, st_ret1, bm_ret1, liq_mask, oo_days)
        pr_o, idxs_o, _, to_o = run_staggered_returns(pm, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_gross, oos_start)
        unbr_ret = (float(np.prod(1.0 + pr_o[1:])) - 1.0) * 100.0
        eq_u = np.cumprod(1.0 + pr_o)
        unbr_mdd = float(np.min(eq_u / np.maximum.accumulate(eq_u) - 1.0) * 100.0)
        w100 = make_causal_ma_weights(bm_C, idxs_o, 100, "sma", 0.20, False)
        ev_o = run_event_driven_ppf_overlay(pr_o, w100, rf_ppf[idxs_o], switch_cost_1w=0.00125, settlement_lag_days=1)
        p_rows.append({
            "period": p, "val_rank_ic": val_ic, **oo_st,
            "unbr_ret_pct": round(unbr_ret, 2), "unbr_mdd_pct": round(unbr_mdd, 2),
            "bm100_ppf_ret_pct": ev_o["ret_pct"], "bm100_ppf_mdd_pct": ev_o["mdd_pct"],
            "bm100_ppf_sh_ppf": ev_o["sharpe_ppf"], "turnover_ann_pct": round(to_o, 1),
        })
    df_p = pd.DataFrame(p_rows)
    df_p.to_csv(OUT_DIR / "v980_momentum_21periods.csv", index=False)
    print(df_p[["period", "val_rank_ic", "rank_ic", "hac_icir", "top1_net_pos_pct", "top5_net_pos_pct", "down_top5_pos_pct", "unbr_ret_pct", "bm100_ppf_ret_pct", "bm100_ppf_mdd_pct", "bm100_ppf_sh_ppf"]].to_string(index=False))

    val_best_p = int(df_p.loc[df_p["val_rank_ic"].idxmax(), "period"])
    print(f"\nVAL-selected momentum period (strictly by 2024 Rank IC): MOM{val_best_p}")

    # 2. Advanced Momentum Factors
    print("\n=== 2. ADVANCED MOMENTUM FACTORS & CONTROLLED COMBINATIONS (BM100 + NET 17.5% PPF, T+1) ===")
    m20 = mom_cache[20]
    m63 = mom_cache[63]
    m126 = mom_cache[126]
    m5 = mom_cache[5]
    # Residual momentum (excess vs market over 20d & 63d)
    with np.errstate(all="ignore"):
        bm_m20 = np.full(T, np.nan); bm_m20[20:] = bm_C[20:] / bm_C[:-20] - 1.0
        bm_m63 = np.full(T, np.nan); bm_m63[63:] = bm_C[63:] / bm_C[:-63] - 1.0
        resid20 = m20 - bm_m20[:, None]
        resid63 = m63 - bm_m63[:, None]
        risk_adj_m20 = np.where(vol20 > 1e-6, m20 / vol20, np.nan)
        risk_adj_m63 = np.where(vol63 > 1e-6, m63 / vol63, np.nan)
        mom_accel = m20 - m63 / 3.0
        mom_curv = (m5 * 4.0) - m20
        mom_consistency = pd.DataFrame((ret1 > 0).astype(float)).rolling(20, min_periods=10).mean().values
        mom_vol_conf = cs_rank(m20, liq_mask) + 0.35 * cs_rank(rel_vol, liq_mask)
        mom_skip_20_5 = make_mom_skip(C, 20, 5)
        mom_skip_63_5 = make_mom_skip(C, 63, 5)
        mom_skip_126_21 = make_mom_skip(C, 126, 21)
        # Trend efficiency (Kaufman-like ratio over 20d)
        abs_diff = pd.DataFrame(np.abs(np.diff(C, prepend=np.nan, axis=0))).rolling(20, min_periods=10).sum().values
        net_chg = np.full((T, N), np.nan); net_chg[20:] = np.abs(C[20:] - C[:-20])
        er20 = np.where(abs_diff > 1e-6, net_chg / abs_diff, np.nan)
        mom_eff = cs_rank(m20, liq_mask) + 0.40 * cs_rank(er20, liq_mask)
        # Multi-horizon equal rank
        mh_mom = (cs_rank(m20, liq_mask) + cs_rank(m63, liq_mask) + cs_rank(m126, liq_mask)) / 3.0
        # Crash-penalized MOM20
        d976 = np.load(OUT_DIR / "v976_dual_engine_oos_signals.npz")
        # Rebuild exact mask for d976 crash prob
        import v968_core_and_research as v68
        base_feats, _, _, _ = v60.compute_features(dates_idx, syms, arr, ca_set)
        from v970_daily_divergence_and_indicators import compute_extra_indicators
        all_f = {**base_feats, **compute_extra_indicators(O, H, L, C, V)}
        ml_d = {k: v for k, v in all_f.items() if k not in ("asymmetric_beta_63d", "downside_beta_63d", "dd_resilience_63d")}
        _, t_oo, s_oo = v68.build_prediction_matrix(ml_d, liq_mask, oo_days)
        ok_oo1 = np.isfinite(lbl1["excess"][t_oo, s_oo]) & np.isfinite(lbl1["st_ret"][t_oo, s_oo])
        t_oo1, s_oo1 = t_oo[ok_oo1], s_oo[ok_oo1]
        p_crash_mat = np.full((T, N), np.nan)
        p_crash_mat[t_oo1, s_oo1] = d976["crash_prob_oo"]
        mom_crash_pen = cs_rank(m20, liq_mask) - 0.50 * (p_crash_mat ** 2)
        alpha_td_mat = np.full((T, N), np.nan)
        alpha_td_mat[t_oo1, s_oo1] = d976["alpha_topdec_oo"]
        mom_winner = cs_rank(m20, liq_mask) + 0.50 * cs_rank(alpha_td_mat, liq_mask)

    combos = [
        ("A_MOM20_BASE", m20),
        ("B_VAL_SELECTED_MOM", mom_cache[val_best_p]),
        ("C_RESIDUAL_MOM20", resid20),
        ("D_RESIDUAL_MOM63", resid63),
        ("E_RISK_ADJ_MOM20", risk_adj_m20),
        ("F_RISK_ADJ_MOM63", risk_adj_m63),
        ("G_MOM20_SKIP5", mom_skip_20_5),
        ("H_MOM63_SKIP5", mom_skip_63_5),
        ("I_MOM126_SKIP21", mom_skip_126_21),
        ("J_MOM20_ACCEL", cs_rank(m20, liq_mask) + 0.35 * cs_rank(mom_accel, liq_mask)),
        ("K_MOM20_CURVATURE", cs_rank(m20, liq_mask) + 0.35 * cs_rank(mom_curv, liq_mask)),
        ("L_MOM20_CONSISTENCY", cs_rank(m20, liq_mask) + 0.35 * cs_rank(mom_consistency, liq_mask)),
        ("M_MOM20_VOL_CONFIRM", mom_vol_conf),
        ("N_MOM20_EFFICIENCY", mom_eff),
        ("O_MULTI_HORIZON_20_63_126", mh_mom),
        ("P_MOM20_CRASH_PENALTY", mom_crash_pen),
        ("Q_MOM20_PLUS_WINNER_ET", mom_winner),
    ]
    c_rows = []
    for name, mat in combos:
        pm = np.where(liq_mask & np.isfinite(mat), mat, np.nan)
        st = score_ic_and_topk(mat, st_ret1, bm_ret1, liq_mask, oo_days)
        pr_o, idxs_o, _, to_o = run_staggered_returns(pm, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_gross, oos_start)
        w100 = make_causal_ma_weights(bm_C, idxs_o, 100, "sma", 0.20, False)
        ev_o = run_event_driven_ppf_overlay(pr_o, w100, rf_ppf[idxs_o], switch_cost_1w=0.00125, settlement_lag_days=1)
        c_rows.append({
            "model": name, **st,
            "bm100_ppf_ret_pct": ev_o["ret_pct"],
            "bm100_ppf_mdd_pct": ev_o["mdd_pct"],
            "bm100_ppf_sh_rf0": ev_o["sharpe_rf0"],
            "bm100_ppf_sh_ppf": ev_o["sharpe_ppf"],
            "turnover_ann_pct": round(to_o, 1),
        })
    df_c = pd.DataFrame(c_rows)
    df_c.to_csv(OUT_DIR / "v980_momentum_combos.csv", index=False)
    print(df_c[["model", "rank_ic", "top1_net_pos_pct", "top5_net_pos_pct", "down_top5_pos_pct", "bm100_ppf_ret_pct", "bm100_ppf_mdd_pct", "bm100_ppf_sh_ppf", "turnover_ann_pct"]].to_string(index=False))

    meta = {"val_selected_period": val_best_p, "n_periods_tested": len(periods), "n_combos_tested": len(combos)}
    (OUT_DIR / "v980_packet2_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
