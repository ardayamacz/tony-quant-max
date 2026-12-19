"""XTONY QUANT MAX V9.8.0 — Packet 1: MOM20 Independent Forensic Audit,
Independent Reference Ledger, Expanded Future-Mutation Suite & V9.7.8/V9.7.9 Full Diff Closure."""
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


def independent_reference_ledger(
    port_ret: np.ndarray,
    target_w: np.ndarray,
    rf_net_daily: np.ndarray,
    initial_capital: float = 100_000.0,
    switch_cost_1w: float = 0.00125,
    settlement_lag_days: int = 1,
) -> dict:
    """Completely independent, minimal, auditable Python-list reference ledger.

    Uses NO helper code from run_event_driven_ppf_overlay or run_v965_backtest.
    Tracks: equity_tl, ppf_tl, pending_tl, fee_tl, total_nav_tl row-by-row.
    """
    n = len(port_ret)
    eq = float(initial_capital * float(target_w[0]))
    ppf = float(initial_capital * (1.0 - float(target_w[0])))
    pend = [0.0] * max(1, settlement_lag_days)
    nav_series = [eq + ppf + sum(pend)]
    fees_total = 0.0
    for t in range(1, n):
        # Mature pending settlement
        if settlement_lag_days > 0:
            ppf += pend.pop(0)
            pend.append(0.0)
        nav_pre = eq + ppf + sum(pend)
        goal_eq = nav_pre * max(0.0, min(1.0, float(target_w[t])))
        delta = goal_eq - eq
        if abs(delta) > 0.02 * nav_pre:
            if delta > 0.0:
                buy_amt = min(delta, ppf)
                c = buy_amt * switch_cost_1w
                fees_total += c
                ppf -= buy_amt
                eq += max(0.0, buy_amt - c)
            else:
                sell_amt = min(-delta, eq)
                c = sell_amt * switch_cost_1w
                fees_total += c
                eq -= sell_amt
                proceeds = max(0.0, sell_amt - c)
                if settlement_lag_days > 0:
                    pend[-1] += proceeds
                else:
                    ppf += proceeds
        eq = eq * (1.0 + float(port_ret[t]))
        ppf = ppf * (1.0 + float(rf_net_daily[t]))
        nav_series.append(eq + ppf + sum(pend))
    nav_arr = np.asarray(nav_series, dtype=np.float64)
    tot_ret = (nav_arr[-1] / nav_arr[0] - 1.0) * 100.0
    peaks = np.maximum.accumulate(nav_arr)
    mdd = float(np.min(nav_arr / peaks - 1.0) * 100.0)
    return {
        "ref_ret_pct": round(tot_ret, 2),
        "ref_mdd_pct": round(mdd, 2),
        "ref_fees_tl": round(fees_total, 2),
        "ref_nav": nav_arr,
    }


def main() -> None:
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    T, N = C.shape
    V_tl = np.where(np.isfinite(V) & np.isfinite(C), V * C, np.nan)
    dates_str = [str(d.date()) for d in dates_idx]
    rf_gross, _ = build_tr_rf_daily(dates_str)
    rf_ppf = compute_net_ppf_daily(rf_gross, PPF_FEE_ANN, PPF_STOPAJ_INDIV)

    base_feats, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    extra_feats = compute_extra_indicators(O, H, L, C, V)
    all_feats = {**base_feats, **extra_feats}
    ml_cols = [fn for fn in all_feats.keys() if fn not in ("asymmetric_beta_63d", "downside_beta_63d", "dd_resilience_63d")]
    ml_dict = {fn: all_feats[fn] for fn in ml_cols}

    tr_days = np.where((dates_idx >= pd.Timestamp("2022-01-03")) & (dates_idx < pd.Timestamp("2024-01-01")))[0]
    oo_days = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]
    oos_start = int(oo_days[0])

    # 1. MOM20 independent forensic reproduction & cost/capital stress
    print("=== 1. MOM20_BM100_PPF INDEPENDENT FORENSIC REPRODUCTION ===")
    with np.errstate(all="ignore"):
        mom20_raw = np.full((T, N), np.nan, dtype=np.float64)
        mom20_raw[20:] = C[20:] / C[:-20] - 1.0
    # Strict causal mask: only eligible liquid stocks with valid price at t
    pm_mom20 = np.where(liq_mask & np.isfinite(mom20_raw), mom20_raw, np.nan)
    # Use SAME mask as v979_forensic_audit_suite (without future filtering check!)
    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    X_oo_r, t_oo, s_oo = build_prediction_matrix(ml_dict, liq_mask, oo_days)
    ok_oo1 = np.isfinite(lbl1["excess"][t_oo, s_oo]) & np.isfinite(lbl1["st_ret"][t_oo, s_oo])
    t_oo1, s_oo1 = t_oo[ok_oo1], s_oo[ok_oo1]
    pm_mom20_same = np.full((T, N), np.nan, dtype=np.float64)
    pm_mom20_same[t_oo1, s_oo1] = mom20_raw[t_oo1, s_oo1]

    # Compare CAUSAL (no future label filter!) vs v979 ok_oo1 mask!
    pr_m20_causal, idxs_m, dates_m, to_m_c = run_staggered_returns(pm_mom20, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_gross, oos_start)
    pr_m20_same, _, _, to_m_s = run_staggered_returns(pm_mom20_same, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_gross, oos_start)
    w_bm100 = make_causal_ma_weights(bm_C, idxs_m, 100, "sma", 0.20, False)
    rf_al = rf_ppf[idxs_m]

    ev_c = run_event_driven_ppf_overlay(pr_m20_causal, w_bm100, rf_al, switch_cost_1w=0.00125, settlement_lag_days=1)
    ev_s = run_event_driven_ppf_overlay(pr_m20_same, w_bm100, rf_al, switch_cost_1w=0.00125, settlement_lag_days=1)
    ref_c = independent_reference_ledger(pr_m20_causal, w_bm100, rf_al, switch_cost_1w=0.00125, settlement_lag_days=1)
    ref_diff = float(np.max(np.abs(ev_c["daily_nav"] - ref_c["ref_nav"])))

    # Also test unbraked MOM20 (100% equity, no overlay)
    r_m20_100eq = (float(np.prod(1.0 + pr_m20_causal[1:])) - 1.0) * 100.0
    eq_m20_100 = np.cumprod(1.0 + pr_m20_causal)
    mdd_m20_100 = float(np.min(eq_m20_100 / np.maximum.accumulate(eq_m20_100) - 1.0) * 100.0)

    # Also test MOM20 with 1-day execution delay
    pm_m20_d1 = np.full_like(pm_mom20, np.nan)
    pm_m20_d1[1:] = pm_mom20[:-1]
    pr_m20_d1, _, _, _ = run_staggered_returns(pm_m20_d1, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_gross, oos_start)
    ev_d1 = run_event_driven_ppf_overlay(pr_m20_d1, w_bm100, rf_al, switch_cost_1w=0.00125, settlement_lag_days=1)

    # Capital & Cost Stress on MOM20_BM100_PPF
    m20_cost_rows = []
    for bps in [10, 25, 50, 75, 100, 150]:
        c1w = (bps / 10000.0) / 2.0
        pr_b, _, _, _ = run_staggered_returns(pm_mom20, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_gross, oos_start, cost_1w=c1w)
        ev_b = run_event_driven_ppf_overlay(pr_b, w_bm100, rf_al, switch_cost_1w=c1w, settlement_lag_days=1)
        m20_cost_rows.append({"cost_rt_bps": bps, "ret_pct": ev_b["ret_pct"], "mdd_pct": ev_b["mdd_pct"], "sharpe_ppf": ev_b["sharpe_ppf"]})
    df_m20c = pd.DataFrame(m20_cost_rows)
    df_m20c.to_csv(OUT_DIR / "v980_mom20_cost_stress.csv", index=False)

    # Return concentration: best 5/10/20 days removed from MOM20_BM100_PPF
    nav_c = ev_c["daily_nav"]
    r_c = np.zeros_like(nav_c)
    r_c[1:] = nav_c[1:] / nav_c[:-1] - 1.0
    srt = np.sort(r_c[1:])
    ex5 = (float(np.prod(1.0 + srt[:-5])) - 1.0) * 100.0
    ex10 = (float(np.prod(1.0 + srt[:-10])) - 1.0) * 100.0
    ex20 = (float(np.prod(1.0 + srt[:-20])) - 1.0) * 100.0

    # 2. Expanded Future-Mutation Test (prices, volumes, index, PPF)
    cut = int(oos_start + 120)
    C_mut = C.copy(); C_mut[cut:] *= 0.2
    V_mut = V.copy(); V_mut[cut:] *= 5.0
    bm_mut = bm_C.copy(); bm_mut[cut:] *= 0.3
    rf_mut = rf_ppf.copy(); rf_mut[np.where(idxs_m >= cut)[0]] = 0.01
    with np.errstate(all="ignore"):
        mom20_mut = np.full((T, N), np.nan)
        mom20_mut[20:] = C_mut[20:] / C_mut[:-20] - 1.0
    diff_feat = float(np.nanmax(np.abs(np.nan_to_num(mom20_raw[:cut]) - np.nan_to_num(mom20_mut[:cut]))))
    w_mut = make_causal_ma_weights(bm_mut, idxs_m, 100, "sma", 0.20, False)
    cut_pos = int(np.searchsorted(idxs_m, cut))
    diff_w = float(np.max(np.abs(w_bm100[: cut_pos + 1] - w_mut[: cut_pos + 1])))

    # 3. Full V9.7.8 (+142.64% base / +170.21% soft) vs V9.7.9 (+86.62% base / +95.57% soft) diff closure!
    X_tr_r, t_tr, s_tr = build_prediction_matrix(ml_dict, liq_mask, tr_days[::3])
    X_tr = np.nan_to_num(X_tr_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_oo = np.nan_to_num(X_oo_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)[ok_oo1]
    ok_tr1 = np.isfinite(lbl1["st_ret"][t_tr, s_tr])
    nr_tr1 = lbl1["st_ret"][t_tr[ok_tr1], s_tr[ok_tr1]] - 0.0025
    d976 = np.load(OUT_DIR / "v976_dual_engine_oos_signals.npz")
    p_crash = d976["crash_prob_oo"]
    diff_rows = []
    for cl in [0.08, 0.10]:
        m = ElasticNet(alpha=0.0005, l1_ratio=0.20, random_state=42, max_iter=1500).fit(X_tr[ok_tr1], np.clip(nr_tr1, -cl, cl))
        z = pd.Series(m.predict(X_oo)).groupby(t_oo1).rank(pct=True).values - 0.5
        for tag, sc in [("EN_BASE", z), ("E_EN_SOFT_CR2", z - 0.35 * (p_crash ** 2))]:
            pm = np.full((T, N), np.nan); pm[t_oo1, s_oo1] = sc
            ro = run_v965_backtest(pm, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_gross, start_idx=oos_start, top_k=10, rebal_step=10, initial_capital=100_000.0, cost_one_way=0.00125)
            diff_rows.append({"model": tag, "clip": cl, "off0_ret_pct": ro["ret_pct"], "off0_mdd_pct": ro["mdd_pct"], "off0_sharpe_rf0": ro["sharpe_rf0"]})
    df_diff = pd.DataFrame(diff_rows)
    df_diff.to_csv(OUT_DIR / "v980_v978_v979_diff_closure.csv", index=False)

    audit = {
        "mom20_causal_no_future_filter_bm100_ppf_ret_pct": ev_c["ret_pct"],
        "mom20_causal_mdd_pct": ev_c["mdd_pct"],
        "mom20_causal_sharpe_rf0": ev_c["sharpe_rf0"],
        "mom20_causal_sharpe_ppf": ev_c["sharpe_ppf"],
        "mom20_causal_turnover_ann_pct": round(to_m_c, 1),
        "mom20_same_ok_oo1_mask_ret_pct": ev_s["ret_pct"],
        "mom20_mask_diff_pp": round(ev_c["ret_pct"] - ev_s["ret_pct"], 2),
        "mom20_100eq_unbraked_ret_pct": round(r_m20_100eq, 2),
        "mom20_100eq_unbraked_mdd_pct": round(mdd_m20_100, 2),
        "mom20_delay1d_bm100_ppf_ret_pct": ev_d1["ret_pct"],
        "mom20_ex_best5d_pct": round(ex5, 2),
        "mom20_ex_best10d_pct": round(ex10, 2),
        "mom20_ex_best20d_pct": round(ex20, 2),
        "independent_ref_ledger_max_diff_tl": round(ref_diff, 10),
        "future_mutation_feature_max_diff": round(diff_feat, 12),
        "future_mutation_overlay_max_diff": round(diff_w, 12),
        "ppf_cum_net_indiv175_pct": ev_c["ppf_cum_pct"],
    }
    (OUT_DIR / "v980_packet1_mom20_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    print("\nMOM20 Cost Stress:")
    print(df_m20c.to_string(index=False))
    print("\nV9.7.8 vs V9.7.9 Full Diff Closure:")
    print(df_diff.to_string(index=False))


if __name__ == "__main__":
    main()
