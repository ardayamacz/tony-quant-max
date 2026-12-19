"""Deep forensic diagnostics & structural fixes for XTONY QUANT MAX.

Investigates:
1. Why EN_H1D (+86.62%) vs EN_H2D (-52.04%) diverges so sharply:
   - True 1d/2d/5d/10d Spearman IC & top-10 spread on their OWN aligned labels
   - Correlation of feature weights across horizons (sign flips!)
   - Execution delay sensitivity (signal shift = 0, +1, +2, +3 days)
2. Turnover reduction via causal signal EMA smoothing (span=1, 2, 3, 5, 10)
   and rank-buffer/hysteresis on the REALISTIC 10-tranche staggered portfolio
3. Risk-adjusted improvement (Sharpe_TCMB & MDD) via:
   - Causal risk-off sleeve earning TCMB policy rate (`rf_daily`)
   - Vol-targeting + drawdown brake + nonlinear crash penalty on 10-tranche
4. Cost/slippage stress test (10, 25, 50, 75, 100 bps round-trip) on 10-tranche
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet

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


def staggered_with_rf_overlay(
    preds: np.ndarray,
    dates_str: list[str],
    syms: list[str],
    O: np.ndarray,
    H: np.ndarray,
    L: np.ndarray,
    C: np.ndarray,
    V_tl: np.ndarray,
    bm_C: np.ndarray,
    rf_daily: np.ndarray,
    oos_start: int,
    rebal_step: int = 10,
    n_tranches: int = 10,
    cost_one_way: float = 0.00125,
    top_k: int = 10,
    no_trade_band: float = 0.02,
    vol_target_ann: float | None = None,
    dd_brake_soft: float | None = None,
    dd_brake_hard: float | None = None,
    bm_trend_filter: bool = False,
    bm_ma_win: int = 50,
) -> dict:
    """Runs staggered n-tranche portfolio; computes real equity curve + optional
    STRICTLY CAUSAL TCMB-earning risk-off overlay based on lagged BM trend / vol / DD."""
    eq_list = []
    turn_list = []
    # Run each tranche with unit capital = 100_000 / n_tranches
    tr_cap = 100_000.0 / n_tranches
    for k in range(n_tranches):
        off = k * (rebal_step // n_tranches) if n_tranches < rebal_step else k
        r = run_v965_backtest(
            preds, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
            start_idx=oos_start + off, top_k=top_k, rebal_step=rebal_step,
            initial_capital=tr_cap, cost_one_way=cost_one_way,
            no_trade_band=no_trade_band,
        )
        # Daily equity series from oos_start onward
        # Reconstruct aligned series
        st_i = oos_start + off
        eq_df = pd.DataFrame({"date": dates_str[st_i : st_i + len(r["daily_eq"])], "eq": r["daily_eq"]})
        eq_list.append(eq_df.set_index("date")["eq"])
        turn_list.append(r["turnover_ann_pct"])

    # Union of dates, fill leading days before tranche starts with tr_cap
    all_dates = sorted(set().union(*[s.index for s in eq_list]))
    mat = pd.DataFrame(index=all_dates)
    for i, s in enumerate(eq_list):
        mat[i] = s.reindex(all_dates).ffill().fillna(tr_cap)
    tot_eq = mat.sum(axis=1).values.astype(np.float64)
    port_ret = np.zeros_like(tot_eq)
    port_ret[1:] = tot_eq[1:] / tot_eq[:-1] - 1.0

    # Align rf_daily and bm_C to all_dates
    date_to_idx = {d: i for i, d in enumerate(dates_str)}
    idxs = np.array([date_to_idx[d] for d in all_dates], dtype=int)
    rf_al = rf_daily[idxs]
    bm_al = bm_C[idxs]
    bm_ret = np.zeros_like(bm_al)
    bm_ret[1:] = bm_al[1:] / bm_al[:-1] - 1.0

    # Apply strictly causal overlay using ONLY info up to t-1!
    eq_ov = np.empty_like(tot_eq)
    eq_ov[0] = 100_000.0
    exp_hist = np.ones_like(tot_eq)
    peak = eq_ov[0]
    for t in range(1, len(tot_eq)):
        w = 1.0
        # Causal BM trend filter (using bm_C up to idx-1)
        if bm_trend_filter:
            gi = idxs[t] - 1
            if gi >= bm_ma_win:
                ma = float(np.nanmean(bm_C[gi - bm_ma_win + 1 : gi + 1]))
                if np.isfinite(ma) and bm_C[gi] < ma:
                    w = min(w, 0.20)
        # Causal portfolio vol targeting (last 20 days realized vol)
        if vol_target_ann is not None and t >= 21:
            rv = float(np.nanstd(port_ret[t - 20 : t], ddof=1) * np.sqrt(252.0))
            if rv > 1e-6:
                w = min(w, float(np.clip(vol_target_ann / rv, 0.15, 1.0)))
        # Causal DD brake (using eq_ov up to t-1)
        if dd_brake_soft is not None and dd_brake_hard is not None:
            dd = eq_ov[t - 1] / peak - 1.0
            if dd <= -dd_brake_hard:
                w = min(w, 0.15)
            elif dd <= -dd_brake_soft:
                frac = (abs(dd) - dd_brake_soft) / max(1e-6, dd_brake_hard - dd_brake_soft)
                w = min(w, max(0.15, 1.0 - 0.85 * frac))
        exp_hist[t] = w
        # Invested portion earns equity portfolio return; risk-off earns TCMB policy rate!
        r_net = w * port_ret[t] + (1.0 - w) * rf_al[t]
        eq_ov[t] = eq_ov[t - 1] * (1.0 + r_net)
        if eq_ov[t] > peak:
            peak = eq_ov[t]

    r_ov = np.zeros_like(eq_ov)
    r_ov[1:] = eq_ov[1:] / eq_ov[:-1] - 1.0
    n_days = len(eq_ov) - 1
    tot_ret = (eq_ov[-1] / eq_ov[0] - 1.0) * 100.0
    cagr = ((eq_ov[-1] / eq_ov[0]) ** (252.0 / max(1, n_days)) - 1.0) * 100.0
    peaks = np.maximum.accumulate(eq_ov)
    mdd = float(np.min(eq_ov / peaks - 1.0) * 100.0)
    sd = float(np.std(r_ov[1:], ddof=1))
    sharpe_rf0 = float((np.mean(r_ov[1:]) / sd) * np.sqrt(252.0)) if sd > 1e-12 else 0.0
    ex = r_ov[1:] - rf_al[1:]
    ex_sd = float(np.std(ex, ddof=1))
    sharpe_tcmb = float((np.mean(ex) / ex_sd) * np.sqrt(252.0)) if ex_sd > 1e-12 else 0.0
    ann_vol = float(sd * np.sqrt(252.0) * 100.0)
    avg_exp = float(np.mean(exp_hist[1:]) * 100.0)
    down_m = bm_ret[1:] < 0
    down_pos = float(np.mean(r_ov[1:][down_m] > 0) * 100.0) if np.any(down_m) else 0.0
    down_beat = float(np.mean(r_ov[1:][down_m] > bm_ret[1:][down_m]) * 100.0) if np.any(down_m) else 0.0
    tcmb_tot = (float(np.prod(1.0 + rf_al[1:])) - 1.0) * 100.0
    bm_tot = (bm_al[-1] / bm_al[0] - 1.0) * 100.0

    return {
        "oos_ret_pct": round(tot_ret, 2),
        "cagr_pct": round(cagr, 2),
        "mdd_pct": round(mdd, 2),
        "sharpe_rf0": round(sharpe_rf0, 3),
        "sharpe_tcmb": round(sharpe_tcmb, 3),
        "ann_vol_pct": round(ann_vol, 2),
        "avg_exposure_pct": round(avg_exp, 1),
        "down_pos_pct": round(down_pos, 2),
        "down_beat_pct": round(down_beat, 2),
        "avg_turnover_ann_pct": round(float(np.mean(turn_list)), 1),
        "tcmb_cum_pct": round(tcmb_tot, 2),
        "bm_cum_pct": round(bm_tot, 2),
    }


def apply_ema_signal(pm: np.ndarray, span: int) -> np.ndarray:
    if span <= 1:
        return pm
    df = pd.DataFrame(pm)
    return df.ewm(span=span, min_periods=1, adjust=False).mean().values


def apply_delay_signal(pm: np.ndarray, delay: int) -> np.ndarray:
    if delay <= 0:
        return pm
    out = np.full_like(pm, np.nan)
    out[delay:] = pm[:-delay]
    return out


def main() -> None:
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
    ok_oo1 = np.isfinite(lbl1["excess"][t_oo, s_oo]) & np.isfinite(lbl1["st_ret"][t_oo, s_oo])
    X_oo1, t_oo1, s_oo1 = X_oo[ok_oo1], t_oo[ok_oo1], s_oo[ok_oo1]

    def rk(x: np.ndarray) -> np.ndarray:
        return pd.Series(x).groupby(t_oo1).rank(pct=True).values - 0.5

    # === 1. DIAGNOSTIC: WHY DID EN_H1D (+86.62%) COLLAPSE AT EN_H2D (-52.04%)? ===
    print("=== 1. FORENSIC DIAGNOSIS: EN_H1D vs EN_H2D/3D/5D/10D/20D ===")
    coefs = {}
    hz_diag = []
    p_h1 = None
    for h in [1, 2, 3, 5, 10, 20]:
        lbl_h = compute_aligned_labels(O, C, bm_O, bm_C, horizon=h)
        ok_tr_h = np.isfinite(lbl_h["st_ret"][t_tr, s_tr])
        nr_tr_h = lbl_h["st_ret"][t_tr[ok_tr_h], s_tr[ok_tr_h]] - cost_rt
        clip_h = min(0.25, 0.08 * np.sqrt(h))
        m_h = ElasticNet(alpha=0.0005, l1_ratio=0.20, random_state=42, max_iter=1500).fit(
            X_tr[ok_tr_h], np.clip(nr_tr_h, -clip_h, clip_h)
        )
        coefs[h] = m_h.coef_.copy()
        po = m_h.predict(X_oo1)
        if h == 1:
            p_h1 = rk(po)
        # Compute OWN-horizon Spearman IC & intraday-only vs overnight gap!
        st_h_oo = lbl_h["st_ret"][t_oo1, s_oo1]
        ok_h = np.isfinite(st_h_oo)
        df_ic = pd.DataFrame({"t": t_oo1[ok_h], "p": po[ok_h], "y": st_h_oo[ok_h]})
        ic_h = df_ic.groupby("t").apply(lambda g: g["p"].corr(g["y"], method="spearman") if len(g) >= 10 else np.nan)
        # Also evaluate predicting h=1 intraday with THIS horizon's model
        st_1_oo = lbl1["st_ret"][t_oo1, s_oo1]
        df_ic1 = pd.DataFrame({"t": t_oo1, "p": po, "y": st_1_oo})
        ic_on_h1 = df_ic1.groupby("t").apply(lambda g: g["p"].corr(g["y"], method="spearman") if len(g) >= 10 else np.nan)
        # Overnight gap correlation (C[t+1] -> O[t+2])
        gap_next = np.full(len(t_oo1), np.nan)
        ok_g = (t_oo1 + 2 < T) & np.isfinite(C[np.minimum(t_oo1 + 1, T - 1), s_oo1]) & np.isfinite(O[np.minimum(t_oo1 + 2, T - 1), s_oo1])
        gap_next[ok_g] = O[t_oo1[ok_g] + 2, s_oo1[ok_g]] / C[t_oo1[ok_g] + 1, s_oo1[ok_g]] - 1.0
        ok_gm = np.isfinite(gap_next)
        df_gap = pd.DataFrame({"t": t_oo1[ok_gm], "p": po[ok_gm], "y": gap_next[ok_gm]})
        ic_gap = df_gap.groupby("t").apply(lambda g: g["p"].corr(g["y"], method="spearman") if len(g) >= 10 else np.nan)
        # Cosine similarity of coefficients with h=1
        cos1 = float(np.dot(coefs[h], coefs[1]) / (np.linalg.norm(coefs[h]) * np.linalg.norm(coefs[1]) + 1e-12))
        hz_diag.append({
            "h": h,
            "own_ic_mean": round(float(ic_h.mean()), 4),
            "ic_on_h1_intraday": round(float(ic_on_h1.mean()), 4),
            "ic_on_overnight_gap": round(float(ic_gap.mean()), 4),
            "coef_cos_vs_h1": round(cos1, 3),
            "top_feat": ml_cols[int(np.argmax(np.abs(coefs[h])))],
            "top_coef": round(float(coefs[h][int(np.argmax(np.abs(coefs[h])))]), 5),
        })
    df_hd = pd.DataFrame(hz_diag)
    print(df_hd.to_string(index=False))

    # Print top 5 coefficient diffs between h=1 and h=2
    diff12 = pd.DataFrame({"feat": ml_cols, "h1": coefs[1], "h2": coefs[2], "h10": coefs[10], "h20": coefs[20]})
    diff12["sign_flip_h1_h2"] = np.sign(diff12["h1"]) != np.sign(diff12["h2"])
    print("\nTop features where h=1 vs h=2 diverge/flip:")
    diff12["abs_diff"] = (diff12["h1"] - diff12["h2"]).abs()
    print(diff12.sort_values("abs_diff", ascending=False).head(8)[["feat", "h1", "h2", "h10", "h20", "sign_flip_h1_h2"]].to_string(index=False))

    # Build soft-risk signal E_EN_SOFT_CR2
    d976 = np.load(OUT_DIR / "v976_dual_engine_oos_signals.npz")
    p_crash = d976["crash_prob_oo"]
    sig_e = p_h1 - 0.35 * (p_crash ** 2)
    pm_e = np.full((T, N), np.nan, dtype=np.float64)
    pm_e[t_oo1, s_oo1] = sig_e

    # === 2. EXECUTION DELAY SENSITIVITY (T+0, +1, +2, +3 DAYS) ===
    print("\n=== 2. EXECUTION DELAY SENSITIVITY (10-TRANCHE E_EN_SOFT_CR2) ===")
    delay_rows = []
    for dly in [0, 1, 2, 3]:
        pm_d = apply_delay_signal(pm_e, dly)
        res = staggered_with_rf_overlay(pm_d, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, oos_start, rebal_step=10, n_tranches=10)
        delay_rows.append({"delay_days": dly, **res})
    df_dly = pd.DataFrame(delay_rows)
    print(df_dly[["delay_days", "oos_ret_pct", "mdd_pct", "sharpe_rf0", "sharpe_tcmb", "ann_vol_pct", "avg_turnover_ann_pct"]].to_string(index=False))

    # === 3. TURNOVER REDUCTION: SIGNAL EMA SMOOTHING + NO-TRADE BAND ===
    print("\n=== 3. SIGNAL EMA SMOOTHING & BAND (10-TRANCHE E_EN_SOFT_CR2) ===")
    ema_rows = []
    for sp, band in [(1, 0.02), (2, 0.02), (3, 0.02), (5, 0.02), (10, 0.02), (3, 0.05), (5, 0.05)]:
        pm_s = apply_ema_signal(pm_e, sp)
        res = staggered_with_rf_overlay(pm_s, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, oos_start, rebal_step=10, n_tranches=10, no_trade_band=band)
        ema_rows.append({"ema_span": sp, "band": band, **res})
    df_ema = pd.DataFrame(ema_rows)
    print(df_ema[["ema_span", "band", "oos_ret_pct", "mdd_pct", "sharpe_rf0", "sharpe_tcmb", "ann_vol_pct", "avg_turnover_ann_pct"]].to_string(index=False))

    # === 4. TCMB RISK-OFF CASH SLEEVE & MDD CONTROL (10-TRANCHE E_EN_SOFT_CR2) ===
    print("\n=== 4. CAUSAL RISK-OFF SLEEVE EARNING TCMB RATE (10-TRANCHE) ===")
    ov_rows = []
    configs = [
        ("BASE_10T_NO_OVERLAY", dict(vol_target_ann=None, dd_brake_soft=None, dd_brake_hard=None, bm_trend_filter=False)),
        ("VOL_TARGET_18_RF", dict(vol_target_ann=0.18, dd_brake_soft=None, dd_brake_hard=None, bm_trend_filter=False)),
        ("VOL_TARGET_15_RF", dict(vol_target_ann=0.15, dd_brake_soft=None, dd_brake_hard=None, bm_trend_filter=False)),
        ("DD_BRAKE_10_20_RF", dict(vol_target_ann=None, dd_brake_soft=0.10, dd_brake_hard=0.20, bm_trend_filter=False)),
        ("BM_MA50_TREND_RF", dict(vol_target_ann=None, dd_brake_soft=None, dd_brake_hard=None, bm_trend_filter=True, bm_ma_win=50)),
        ("BM_MA100_TREND_RF", dict(vol_target_ann=None, dd_brake_soft=None, dd_brake_hard=None, bm_trend_filter=True, bm_ma_win=100)),
        ("VT15_DD10_20_RF", dict(vol_target_ann=0.15, dd_brake_soft=0.10, dd_brake_hard=0.20, bm_trend_filter=False)),
        ("VT15_BM50_RF", dict(vol_target_ann=0.15, dd_brake_soft=None, dd_brake_hard=None, bm_trend_filter=True, bm_ma_win=50)),
        ("VT15_DD10_20_BM50_RF", dict(vol_target_ann=0.15, dd_brake_soft=0.10, dd_brake_hard=0.20, bm_trend_filter=True, bm_ma_win=50)),
    ]
    for name, kw in configs:
        res = staggered_with_rf_overlay(pm_e, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, oos_start, rebal_step=10, n_tranches=10, **kw)
        ov_rows.append({"config": name, **res})
    df_ov = pd.DataFrame(ov_rows)
    print(df_ov[["config", "oos_ret_pct", "mdd_pct", "sharpe_rf0", "sharpe_tcmb", "ann_vol_pct", "avg_exposure_pct", "down_beat_pct"]].to_string(index=False))
    print(f"\nBenchmark XU100 cum: {df_ov['bm_cum_pct'].iloc[0]}% | TCMB Policy Rate cum: {df_ov['tcmb_cum_pct'].iloc[0]}%")

    # === 5. COST / SLIPPAGE STRESS ON BEST REALISTIC 10-TRANCHE ===
    print("\n=== 5. ROUND-TRIP COST / SLIPPAGE STRESS (10-TRANCHE VT15_BM50_RF) ===")
    cost_rows = []
    for bps_rt in [10, 25, 50, 75, 100]:
        c1w = (bps_rt / 10000.0) / 2.0
        r_base = staggered_with_rf_overlay(pm_e, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, oos_start, rebal_step=10, n_tranches=10, cost_one_way=c1w)
        r_ov = staggered_with_rf_overlay(pm_e, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, oos_start, rebal_step=10, n_tranches=10, cost_one_way=c1w, vol_target_ann=0.15, bm_trend_filter=True, bm_ma_win=50)
        cost_rows.append({
            "cost_rt_bps": bps_rt,
            "base_ret_pct": r_base["oos_ret_pct"],
            "base_sharpe_tcmb": r_base["sharpe_tcmb"],
            "base_mdd_pct": r_base["mdd_pct"],
            "ov_ret_pct": r_ov["oos_ret_pct"],
            "ov_sharpe_tcmb": r_ov["sharpe_tcmb"],
            "ov_mdd_pct": r_ov["mdd_pct"],
        })
    df_cost = pd.DataFrame(cost_rows)
    print(df_cost.to_string(index=False))

    # Save JSON/CSV outputs
    df_hd.to_csv(OUT_DIR / "v979_diag_horizon_rootcause.csv", index=False)
    df_dly.to_csv(OUT_DIR / "v979_diag_execution_delay.csv", index=False)
    df_ema.to_csv(OUT_DIR / "v979_diag_ema_turnover.csv", index=False)
    df_ov.to_csv(OUT_DIR / "v979_diag_rf_overlays_10t.csv", index=False)
    df_cost.to_csv(OUT_DIR / "v979_diag_cost_stress_10t.csv", index=False)
    print("\nSaved all v979_diag_*.csv artifacts.")


if __name__ == "__main__":
    main()
