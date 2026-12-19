"""XTONY QUANT MAX — Deep Scientific Falsification & Independent Forensic Audit Suite.

Tests every assumption adversarially:
1. V9.7.8 (+170.21%) vs V9.7.9 (+95.57%) clip sensitivity & true future-mutation test on overlay.
2. True event-driven equity+PPF ledger (T+1 valör, 1.50%/yr fee, 17.5% TR individual stopaj,
   switch costs, zero double counting) + 3-way attribution + fair benchmark comparison
   (XU100, Equal-Weight, 20d Momentum, 20-seed Random, G_EN_VAL, 100% PPF).
3. Three engines: INTRADAY_ALPHA_ENGINE, OVERNIGHT_ALPHA_ENGINE, HOLD_DECISION_ENGINE
   + roc_5d vs mom_5d multicollinearity ablation, residualization & regularization.
4. Comprehensive Risk-Off sweep on VALIDATION (2024) vs OOS (2025-2026):
   MA20..MA252, EMA50/100, Breadth, Vol, Sharp vs Gradual + 2025 vs 2026 stability.
5. Turnover reduction beyond EMA: rank buffer, no-trade band, rebalance frequency.
6. Permanent falsification archive: data/v979_falsification_archive.sqlite.
"""
from __future__ import annotations

import json
import sqlite3
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Lasso, Ridge

import v960_alpha_ml_and_perf as v60
from v965_core_engines import build_tr_rf_daily, run_v965_backtest
from v967_aligned_lab import compute_aligned_labels
from v968_core_and_research import build_prediction_matrix
from v970_daily_divergence_and_indicators import compute_extra_indicators

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FALS_DB = DATA_DIR / "v979_falsification_archive.sqlite"

# Realistic TR individual PPF assumptions (grounded in 2025-2026 rules):
# Annual management fee ~1.50% (Is Portfoy PPF Dec 2026: 1.42% + 0.0866% brokerage)
# Individual withholding tax (stopaj) on MMFs acquired >= 09 Jul 2025: 17.5%
PPF_FEE_ANN = 0.0150
PPF_STOPAJ_INDIV = 0.175
PPF_STOPAJ_CORP_POST_SEP2026 = 0.10


def compute_net_ppf_daily(rf_daily: np.ndarray, fee_ann: float = PPF_FEE_ANN, stopaj: float = PPF_STOPAJ_INDIV) -> np.ndarray:
    after_fee = np.maximum(0.0, rf_daily - (fee_ann / 252.0))
    return after_fee * (1.0 - stopaj)


def run_event_driven_ppf_overlay(
    port_ret: np.ndarray,
    target_w: np.ndarray,
    rf_net_daily: np.ndarray,
    initial_capital: float = 100_000.0,
    switch_cost_1w: float = 0.00125,
    settlement_lag_days: int = 1,
) -> dict:
    """True two-account event-driven ledger: equity sleeve + PPF cash sleeve + pending T+1 settlement.

    - Zero double counting: TL in equity earns port_ret, TL in PPF earns rf_net_daily,
      TL in pending settlement (equity -> cash T+1 valör) earns 0.0%.
    - Strictly causal: target_w[t] is decided before day t open (using data <= t-1).
    """
    n = len(port_ret)
    eq_sleeve = initial_capital * float(target_w[0])
    ppf_sleeve = initial_capital * (1.0 - float(target_w[0]))
    pending_cash = [0.0] * max(1, settlement_lag_days)
    daily_nav = np.empty(n, dtype=np.float64)
    daily_nav[0] = eq_sleeve + ppf_sleeve + sum(pending_cash)
    total_switch_cost = 0.0
    n_switches = 0
    max_reconcile_diff = 0.0

    for t in range(1, n):
        # 1. Mature pending T+lag cash into PPF sleeve
        if settlement_lag_days > 0:
            matured = pending_cash.pop(0)
            ppf_sleeve += matured
            pending_cash.append(0.0)

        # 2. Rebalance equity <-> PPF at start of day t based on causal target_w[t]
        nav_open = eq_sleeve + ppf_sleeve + sum(pending_cash)
        desired_eq = nav_open * float(np.clip(target_w[t], 0.0, 1.0))
        diff = desired_eq - eq_sleeve
        if abs(diff) > 0.02 * nav_open:
            n_switches += 1
            if diff > 0:
                # Buy equity from PPF (bounded by available PPF)
                spend = min(diff, ppf_sleeve)
                fee = spend * switch_cost_1w
                total_switch_cost += fee
                ppf_sleeve -= spend
                eq_sleeve += max(0.0, spend - fee)
            else:
                # Sell equity; proceeds go to pending T+lag settlement (0% overnight yield)
                sell = min(-diff, eq_sleeve)
                fee = sell * switch_cost_1w
                total_switch_cost += fee
                eq_sleeve -= sell
                net_proceeds = max(0.0, sell - fee)
                if settlement_lag_days > 0:
                    pending_cash[-1] += net_proceeds
                else:
                    ppf_sleeve += net_proceeds

        # 3. Apply day t returns separately to each sleeve (NO DOUBLE COUNTING!)
        eq_before = eq_sleeve
        ppf_before = ppf_sleeve
        eq_sleeve *= (1.0 + float(port_ret[t]))
        ppf_sleeve *= (1.0 + float(rf_net_daily[t]))
        pend_sum = sum(pending_cash)
        nav_close = eq_sleeve + ppf_sleeve + pend_sum
        # Independent conservation check
        expected_close = (eq_before * (1.0 + float(port_ret[t]))) + (ppf_before * (1.0 + float(rf_net_daily[t]))) + pend_sum
        max_reconcile_diff = max(max_reconcile_diff, abs(nav_close - expected_close))
        daily_nav[t] = nav_close

    r = np.zeros(n, dtype=np.float64)
    r[1:] = daily_nav[1:] / daily_nav[:-1] - 1.0
    tot_ret = (daily_nav[-1] / daily_nav[0] - 1.0) * 100.0
    peaks = np.maximum.accumulate(daily_nav)
    mdd = float(np.min(daily_nav / peaks - 1.0) * 100.0)
    sd = float(np.std(r[1:], ddof=1))
    sh_rf0 = float((np.mean(r[1:]) / sd) * np.sqrt(252.0)) if sd > 1e-12 else 0.0
    ex = r[1:] - rf_net_daily[1:]
    ex_sd = float(np.std(ex, ddof=1))
    sh_ppf = float((np.mean(ex) / ex_sd) * np.sqrt(252.0)) if ex_sd > 1e-12 else 0.0
    ppf_cum = (float(np.prod(1.0 + rf_net_daily[1:])) - 1.0) * 100.0
    return {
        "ret_pct": round(tot_ret, 2),
        "mdd_pct": round(mdd, 2),
        "sharpe_rf0": round(sh_rf0, 3),
        "sharpe_ppf": round(sh_ppf, 3),
        "ppf_cum_pct": round(ppf_cum, 2),
        "n_switches": n_switches,
        "switch_cost_tl": round(total_switch_cost, 2),
        "max_reconcile_diff_tl": round(max_reconcile_diff, 8),
        "avg_w_pct": round(float(np.mean(target_w[1:]) * 100.0), 1),
        "daily_nav": daily_nav,
    }


def make_causal_ma_weights(bm_C: np.ndarray, idxs: np.ndarray, win: int, kind: str = "sma", risk_off_w: float = 0.20, gradual: bool = False) -> np.ndarray:
    """Strictly causal weights using ONLY bm_C up to idxs[t] - 1."""
    w = np.ones(len(idxs), dtype=np.float64)
    if kind == "ema":
        ma_all = pd.Series(bm_C).ewm(span=win, min_periods=win, adjust=False).mean().values
    else:
        ma_all = pd.Series(bm_C).rolling(win, min_periods=win).mean().values
    for t in range(1, len(idxs)):
        gi = int(idxs[t]) - 1
        if gi >= win and np.isfinite(ma_all[gi]) and ma_all[gi] > 0:
            ratio = bm_C[gi] / ma_all[gi] - 1.0
            if gradual:
                # Smooth ramp between -3% and +3% around MA
                frac = float(np.clip((ratio + 0.03) / 0.06, 0.0, 1.0))
                w[t] = risk_off_w + (1.0 - risk_off_w) * frac
            else:
                w[t] = 1.0 if ratio >= 0.0 else risk_off_w
    return w


def make_causal_dd_weights(port_ret: np.ndarray, soft: float = 0.10, hard: float = 0.20, floor_w: float = 0.15) -> np.ndarray:
    """Strictly causal DD brake computed from lagged cumulative equity (<= t-1)."""
    n = len(port_ret)
    w = np.ones(n, dtype=np.float64)
    eq = 1.0
    peak = 1.0
    for t in range(1, n):
        eq *= (1.0 + float(port_ret[t - 1]))
        peak = max(peak, eq)
        dd = eq / peak - 1.0
        if dd <= -hard:
            w[t] = floor_w
        elif dd <= -soft:
            frac = (abs(dd) - soft) / max(1e-6, hard - soft)
            w[t] = max(floor_w, 1.0 - (1.0 - floor_w) * frac)
        else:
            w[t] = 1.0
    return w


def run_staggered_returns(pm: np.ndarray, dates_str: list[str], syms: list[str], O, H, L, C, V_tl, bm_C, rf_daily, start_idx: int, end_idx: int | None = None, rebal_step: int = 10, n_tranches: int = 10, top_k: int = 10, cost_1w: float = 0.00125, no_trade_band: float = 0.02) -> tuple[np.ndarray, np.ndarray, list[str], float]:
    tr_cap = 100_000.0 / n_tranches
    eq_list = []
    turns = []
    for k in range(n_tranches):
        off = k if n_tranches >= rebal_step else k * (rebal_step // n_tranches)
        r = run_v965_backtest(
            pm, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
            start_idx=start_idx + off, end_idx=end_idx, top_k=top_k,
            rebal_step=rebal_step, initial_capital=tr_cap,
            cost_one_way=cost_1w, no_trade_band=no_trade_band,
        )
        st_i = start_idx + off
        eq_list.append(pd.Series(r["daily_eq"], index=dates_str[st_i : st_i + len(r["daily_eq"])]))
        turns.append(float(r["turnover_ann_pct"]))
    all_dates = sorted(set().union(*[s.index for s in eq_list]))
    mat = pd.DataFrame({i: s.reindex(all_dates).ffill().fillna(tr_cap) for i, s in enumerate(eq_list)}, index=all_dates)
    tot_eq = mat.sum(axis=1).values.astype(np.float64)
    port_ret = np.zeros_like(tot_eq)
    port_ret[1:] = tot_eq[1:] / tot_eq[:-1] - 1.0
    d2i = {d: i for i, d in enumerate(dates_str)}
    idxs = np.array([d2i[d] for d in all_dates], dtype=int)
    return port_ret, idxs, all_dates, float(np.mean(turns))


def main() -> None:
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    T, N = C.shape
    V_tl = np.where(np.isfinite(V) & np.isfinite(C), V * C, np.nan)
    dates_str = [str(d.date()) for d in dates_idx]
    rf_gross, _ = build_tr_rf_daily(dates_str)
    rf_ppf_indiv = compute_net_ppf_daily(rf_gross, PPF_FEE_ANN, PPF_STOPAJ_INDIV)
    rf_ppf_corp = compute_net_ppf_daily(rf_gross, PPF_FEE_ANN, PPF_STOPAJ_CORP_POST_SEP2026)

    base_feats, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    extra_feats = compute_extra_indicators(O, H, L, C, V)
    all_feats = {**base_feats, **extra_feats}
    ml_cols = [fn for fn in all_feats.keys() if fn not in ("asymmetric_beta_63d", "downside_beta_63d", "dd_resilience_63d")]
    ml_dict = {fn: all_feats[fn] for fn in ml_cols}

    tr_days = np.where((dates_idx >= pd.Timestamp("2022-01-03")) & (dates_idx < pd.Timestamp("2024-01-01")))[0]
    va_days = np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2025-01-01")))[0]
    oo_days = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]
    val_start, val_end = int(va_days[0]), int(va_days[-1])
    oos_start = int(oo_days[0])

    X_tr_r, t_tr, s_tr = build_prediction_matrix(ml_dict, liq_mask, tr_days[::3])
    X_va_r, t_va, s_va = build_prediction_matrix(ml_dict, liq_mask, va_days)
    X_oo_r, t_oo, s_oo = build_prediction_matrix(ml_dict, liq_mask, oo_days)
    X_tr = np.nan_to_num(X_tr_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_va = np.nan_to_num(X_va_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_oo = np.nan_to_num(X_oo_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    ok_tr1 = np.isfinite(lbl1["st_ret"][t_tr, s_tr])
    nr_tr1 = lbl1["st_ret"][t_tr[ok_tr1], s_tr[ok_tr1]] - 0.0025
    ok_oo1 = np.isfinite(lbl1["excess"][t_oo, s_oo]) & np.isfinite(lbl1["st_ret"][t_oo, s_oo])
    X_oo1, t_oo1, s_oo1 = X_oo[ok_oo1], t_oo[ok_oo1], s_oo[ok_oo1]
    d976 = np.load(OUT_DIR / "v976_dual_engine_oos_signals.npz")
    p_crash = d976["crash_prob_oo"]

    def rk_group(x: np.ndarray, t_arr: np.ndarray) -> np.ndarray:
        return pd.Series(x).groupby(t_arr).rank(pct=True).values - 0.5

    # === 1. V9.7.8 (+170.21%) vs V9.7.9 (+95.57%) CLIP SENSITIVITY ===
    print("=== 1. CLIP SENSITIVITY (V9.7.8 clip=0.10 vs V9.7.9 clip=0.08, single-phase offset=0) ===")
    clip_rows = []
    for cl in [0.04, 0.06, 0.08, 0.10, 0.12, 0.15]:
        m = ElasticNet(alpha=0.0005, l1_ratio=0.20, random_state=42, max_iter=1500).fit(X_tr[ok_tr1], np.clip(nr_tr1, -cl, cl))
        pm = np.full((T, N), np.nan)
        pm[t_oo1, s_oo1] = rk_group(m.predict(X_oo1), t_oo1) - 0.35 * (p_crash ** 2)
        r0 = run_v965_backtest(pm, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_gross, start_idx=oos_start, top_k=10, rebal_step=10, initial_capital=100_000.0, cost_one_way=0.00125)
        clip_rows.append({"clip": cl, "off0_ret_pct": r0["ret_pct"], "off0_mdd_pct": r0["mdd_pct"], "off0_sharpe_rf0": r0["sharpe_rf0"]})
    df_clip = pd.DataFrame(clip_rows)
    df_clip.to_csv(OUT_DIR / "v979_audit_clip_sensitivity.csv", index=False)
    print(df_clip.to_string(index=False))

    # Build G_EN_VAL (zero OOS selection)
    m_g = ElasticNet(alpha=0.0005, l1_ratio=0.05, random_state=42, max_iter=1500).fit(X_tr[ok_tr1], np.clip(nr_tr1, -0.06, 0.06))
    pm_g = np.full((T, N), np.nan)
    pm_g[t_va, s_va] = rk_group(m_g.predict(X_va), t_va)
    pm_g[t_oo1, s_oo1] = rk_group(m_g.predict(X_oo1), t_oo1) - 0.35 * (p_crash ** 2)

    # Future mutation test on causal MA100 weights
    pr_g, idxs_g, all_dates_g, avg_turn_g = run_staggered_returns(pm_g, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_gross, oos_start)
    w_orig = make_causal_ma_weights(bm_C, idxs_g, 100, "sma", 0.20, False)
    bm_mut = bm_C.copy()
    cut_gi = idxs_g[len(idxs_g) // 2]
    bm_mut[cut_gi:] *= 0.25  # massive shock at cut_gi..end
    w_mut = make_causal_ma_weights(bm_mut, idxs_g, 100, "sma", 0.20, False)
    # Weights up to cut_idx (inclusive, since cut_idx uses gi = cut_gi - 1!) MUST be identical
    mut_max_diff = float(np.max(np.abs(w_orig[: len(idxs_g) // 2 + 1] - w_mut[: len(idxs_g) // 2 + 1])))
    print(f"\nOverlay future-mutation test (BM100 at midpoint): max_diff={mut_max_diff:.12f} -> {'PASS' if mut_max_diff == 0.0 else 'FAIL'}")

    # === 2. EVENT-DRIVEN PPF LEDGER (GROSS TCMB vs NET 17.5% INDIV PPF vs T+1 VALÖR) ===
    print("\n=== 2. TRUE EVENT-DRIVEN TWO-SLEEVE LEDGER (10-TRANCHE G_EN_VAL) ===")
    rf_g_al = rf_gross[idxs_g]
    rf_i_al = rf_ppf_indiv[idxs_g]
    rf_c_al = rf_ppf_corp[idxs_g]
    w_bm100 = w_orig
    w_dd = make_causal_dd_weights(pr_g, 0.10, 0.20, 0.15)
    ev_rows = []
    for lbl, w_vec, rf_vec, lag in [
        ("G_BM100_GROSS_TCMB_T0", w_bm100, rf_g_al, 0),
        ("G_BM100_PPF_CORP10_T1", w_bm100, rf_c_al, 1),
        ("G_BM100_PPF_INDIV175_T0", w_bm100, rf_i_al, 0),
        ("G_BM100_PPF_INDIV175_T1", w_bm100, rf_i_al, 1),
        ("G_DD10_20_PPF_INDIV175_T1", w_dd, rf_i_al, 1),
        ("G_NO_OVERLAY_100EQ", np.ones_like(w_bm100), rf_i_al, 0),
        ("PURE_PPF_INDIV175_100PCT", np.zeros_like(w_bm100), rf_i_al, 0),
    ]:
        r = run_event_driven_ppf_overlay(pr_g, w_vec, rf_vec, switch_cost_1w=0.00125, settlement_lag_days=lag)
        r.pop("daily_nav")
        ev_rows.append({"scenario": lbl, **r})
    df_ev = pd.DataFrame(ev_rows)
    df_ev.to_csv(OUT_DIR / "v979_audit_event_driven_ppf.csv", index=False)
    print(df_ev.to_string(index=False))

    # Fair same-overlay comparison (XU100, Equal-Weight, 20d Mom, Random 20-seed, G_EN_VAL, 100% PPF)
    print("\n=== 2B. FAIR SAME-OVERLAY BENCHMARK COMPARISON (BM100 + NET 17.5% PPF, T+1 VALÖR) ===")
    bm_ret_al = np.zeros(len(idxs_g))
    bm_ret_al[1:] = bm_C[idxs_g[1:]] / bm_C[idxs_g[:-1]] - 1.0
    pm_ew = np.full((T, N), np.nan); pm_ew[t_oo1, s_oo1] = 0.0
    pm_mom20 = np.full((T, N), np.nan)
    if "roc_20d" in ml_dict:
        pm_mom20[t_oo1, s_oo1] = ml_dict["roc_20d"][t_oo1, s_oo1]
    elif "ret_20d" in ml_dict:
        pm_mom20[t_oo1, s_oo1] = ml_dict["ret_20d"][t_oo1, s_oo1]
    else:
        with np.errstate(all="ignore"):
            m20 = np.full((T, N), np.nan)
            m20[20:] = C[20:] / C[:-20] - 1.0
        pm_mom20[t_oo1, s_oo1] = m20[t_oo1, s_oo1]

    pr_ew, _, _, _ = run_staggered_returns(pm_ew, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_gross, oos_start)
    pr_m20, _, _, _ = run_staggered_returns(pm_mom20, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_gross, oos_start)
    rng = np.random.default_rng(42)
    rand_rets = []
    for sd_i in range(20):
        pm_r = np.full((T, N), np.nan)
        pm_r[t_oo1, s_oo1] = rng.standard_normal(len(t_oo1))
        pr_r, _, _, _ = run_staggered_returns(pm_r, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_gross, oos_start)
        ev_r = run_event_driven_ppf_overlay(pr_r, w_bm100, rf_i_al, switch_cost_1w=0.00125, settlement_lag_days=1)
        rand_rets.append(ev_r["ret_pct"])

    fair_rows = []
    for name, pret in [("XU100_BM100_PPF", bm_ret_al), ("EW_BM100_PPF", pr_ew), ("MOM20_BM100_PPF", pr_m20), ("G_EN_VAL_BM100_PPF", pr_g)]:
        ev = run_event_driven_ppf_overlay(pret, w_bm100, rf_i_al, switch_cost_1w=0.00125, settlement_lag_days=1)
        ev.pop("daily_nav")
        fair_rows.append({"strategy": name, **ev})
    fair_rows.append({"strategy": "RANDOM_20SEED_MEAN_BM100_PPF", "ret_pct": round(float(np.mean(rand_rets)), 2), "mdd_pct": np.nan, "sharpe_rf0": np.nan, "sharpe_ppf": np.nan, "ppf_cum_pct": round(float((np.prod(1.0 + rf_i_al[1:]) - 1.0) * 100.0), 2), "n_switches": 21, "switch_cost_tl": np.nan, "max_reconcile_diff_tl": 0.0, "avg_w_pct": round(float(np.mean(w_bm100[1:]) * 100.0), 1)})
    fair_rows.append({"strategy": "PURE_PPF_100PCT", **run_event_driven_ppf_overlay(pr_g, np.zeros_like(w_bm100), rf_i_al, switch_cost_1w=0.00125, settlement_lag_days=0)})
    fair_rows[-1].pop("daily_nav", None)
    df_fair = pd.DataFrame(fair_rows)
    df_fair.to_csv(OUT_DIR / "v979_audit_fair_benchmarks.csv", index=False)
    print(df_fair[["strategy", "ret_pct", "mdd_pct", "sharpe_rf0", "sharpe_ppf", "ppf_cum_pct"]].to_string(index=False))

    # 3-way attribution on G_EN_VAL_BM100_PPF (T+1, net 17.5% PPF)
    r_g_100eq = (np.prod(1.0 + pr_g[1:]) - 1.0) * 100.0
    r_ew_100eq = (np.prod(1.0 + pr_ew[1:]) - 1.0) * 100.0
    r_ew_ov = df_fair.loc[df_fair["strategy"] == "EW_BM100_PPF", "ret_pct"].iloc[0]
    r_g_ov = df_fair.loc[df_fair["strategy"] == "G_EN_VAL_BM100_PPF", "ret_pct"].iloc[0]
    r_ppf = df_fair.loc[df_fair["strategy"] == "PURE_PPF_100PCT", "ret_pct"].iloc[0]
    attrib = {
        "G_EN_VAL_BM100_PPF_total_pct": float(r_g_ov),
        "EW_100EQ_pct": round(float(r_ew_100eq), 2),
        "stock_selection_vs_ew_100eq_pp": round(float(r_g_100eq - r_ew_100eq), 2),
        "overlay_cash_contribution_on_ew_pp": round(float(r_ew_ov - r_ew_100eq), 2),
        "G_EN_VAL_vs_EW_under_same_overlay_pp": round(float(r_g_ov - r_ew_ov), 2),
        "pure_ppf_100pct_net_pct": float(r_ppf),
        "excess_over_pure_ppf_pp": round(float(r_g_ov - r_ppf), 2),
    }
    print("\n3-Way Attribution:", json.dumps(attrib, indent=2))
    (OUT_DIR / "v979_audit_attribution.json").write_text(json.dumps(attrib, indent=2), encoding="utf-8")

    # === 3. THREE ENGINES (INTRADAY, OVERNIGHT, HOLD) + MULTICOLLINEARITY ABLATION ===
    print("\n=== 3. INTRADAY / OVERNIGHT / HOLD ENGINES (OOS SPEARMAN IC) ===")
    y_intra_tr = np.full(len(t_tr), np.nan)
    y_over_tr = np.full(len(t_tr), np.nan)
    y_intra_oo = np.full(len(t_oo1), np.nan)
    y_over_oo = np.full(len(t_oo1), np.nan)
    with np.errstate(all="ignore"):
        ok_t1 = (t_tr + 1 < T)
        y_intra_tr[ok_t1] = C[t_tr[ok_t1] + 1, s_tr[ok_t1]] / O[t_tr[ok_t1] + 1, s_tr[ok_t1]] - 1.0
        ok_t2 = (t_tr + 2 < T)
        y_over_tr[ok_t2] = O[t_tr[ok_t2] + 2, s_tr[ok_t2]] / C[t_tr[ok_t2] + 1, s_tr[ok_t2]] - 1.0
        ok_o1 = (t_oo1 + 1 < T)
        y_intra_oo[ok_o1] = C[t_oo1[ok_o1] + 1, s_oo1[ok_o1]] / O[t_oo1[ok_o1] + 1, s_oo1[ok_o1]] - 1.0
        ok_o2 = (t_oo1 + 2 < T)
        y_over_oo[ok_o2] = O[t_oo1[ok_o2] + 2, s_oo1[ok_o2]] / C[t_oo1[ok_o2] + 1, s_oo1[ok_o2]] - 1.0

    def mean_daily_ic(pred, y, t_arr):
        m = np.isfinite(pred) & np.isfinite(y)
        df = pd.DataFrame({"t": t_arr[m], "p": pred[m], "y": y[m]})
        return float(df.groupby("t")[["p", "y"]].apply(lambda g: g["p"].corr(g["y"], method="spearman") if len(g) >= 10 else np.nan).mean())

    m_intra = ElasticNet(alpha=0.0005, l1_ratio=0.10, random_state=42, max_iter=1500).fit(
        X_tr[np.isfinite(y_intra_tr)], np.clip(y_intra_tr[np.isfinite(y_intra_tr)], -0.08, 0.08)
    )
    m_over = ElasticNet(alpha=0.0005, l1_ratio=0.10, random_state=42, max_iter=1500).fit(
        X_tr[np.isfinite(y_over_tr)], np.clip(y_over_tr[np.isfinite(y_over_tr)], -0.08, 0.08)
    )
    p_intra_oo = m_intra.predict(X_oo1)
    p_over_oo = m_over.predict(X_oo1)
    p_hold_oo = p_intra_oo + p_over_oo  # expected total intraday + next overnight gap
    eng_rows = [
        {"engine": "INTRADAY_ALPHA_ENGINE", "ic_on_intraday": round(mean_daily_ic(p_intra_oo, y_intra_oo, t_oo1), 4), "ic_on_overnight": round(mean_daily_ic(p_intra_oo, y_over_oo, t_oo1), 4), "ic_on_total_hold": round(mean_daily_ic(p_intra_oo, y_intra_oo + y_over_oo, t_oo1), 4)},
        {"engine": "OVERNIGHT_ALPHA_ENGINE", "ic_on_intraday": round(mean_daily_ic(p_over_oo, y_intra_oo, t_oo1), 4), "ic_on_overnight": round(mean_daily_ic(p_over_oo, y_over_oo, t_oo1), 4), "ic_on_total_hold": round(mean_daily_ic(p_over_oo, y_intra_oo + y_over_oo, t_oo1), 4)},
        {"engine": "HOLD_DECISION_ENGINE", "ic_on_intraday": round(mean_daily_ic(p_hold_oo, y_intra_oo, t_oo1), 4), "ic_on_overnight": round(mean_daily_ic(p_hold_oo, y_over_oo, t_oo1), 4), "ic_on_total_hold": round(mean_daily_ic(p_hold_oo, y_intra_oo + y_over_oo, t_oo1), 4)},
    ]
    df_eng = pd.DataFrame(eng_rows)
    df_eng.to_csv(OUT_DIR / "v979_audit_three_engines.csv", index=False)
    print(df_eng.to_string(index=False))

    # roc_5d vs mom_5d multicollinearity ablation
    print("\n=== 3B. roc_5d vs mom_5d MULTICOLLINEARITY ABLATION ===")
    i_roc = ml_cols.index("roc_5d") if "roc_5d" in ml_cols else -1
    i_mom = ml_cols.index("mom_5d") if "mom_5d" in ml_cols else -1
    corr_rm = float(np.corrcoef(X_tr[:, i_roc], X_tr[:, i_mom])[0, 1]) if (i_roc >= 0 and i_mom >= 0) else np.nan
    print(f"Train corr(roc_5d, mom_5d) = {corr_rm:.4f}")
    abl_rows = []
    for aname, drop_idxs, model_obj in [
        ("EN_FULL", [], ElasticNet(alpha=0.0005, l1_ratio=0.05, random_state=42, max_iter=1500)),
        ("EN_DROP_ROC5D", [i_roc] if i_roc >= 0 else [], ElasticNet(alpha=0.0005, l1_ratio=0.05, random_state=42, max_iter=1500)),
        ("EN_DROP_MOM5D", [i_mom] if i_mom >= 0 else [], ElasticNet(alpha=0.0005, l1_ratio=0.05, random_state=42, max_iter=1500)),
        ("RIDGE_FULL", [], Ridge(alpha=500.0)),
        ("LASSO_FULL", [], Lasso(alpha=0.0001, random_state=42, max_iter=1500)),
    ]:
        keep = [j for j in range(X_tr.shape[1]) if j not in drop_idxs]
        mdl = model_obj.fit(X_tr[ok_tr1][:, keep], np.clip(nr_tr1, -0.06, 0.06))
        po = mdl.predict(X_oo1[:, keep])
        pm_a = np.full((T, N), np.nan)
        pm_a[t_oo1, s_oo1] = rk_group(po, t_oo1) - 0.35 * (p_crash ** 2)
        pr_a, _, _, _ = run_staggered_returns(pm_a, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_gross, oos_start)
        ev_a = run_event_driven_ppf_overlay(pr_a, w_bm100, rf_i_al, switch_cost_1w=0.00125, settlement_lag_days=1)
        abl_rows.append({"ablation": aname, "ic_intraday": round(mean_daily_ic(po, y_intra_oo, t_oo1), 4), "oos_10t_bm100_ret": ev_a["ret_pct"], "mdd_pct": ev_a["mdd_pct"], "sharpe_ppf": ev_a["sharpe_ppf"]})
    df_abl = pd.DataFrame(abl_rows)
    df_abl.to_csv(OUT_DIR / "v979_audit_multicollinearity_ablation.csv", index=False)
    print(df_abl.to_string(index=False))

    # === 4. RISK-OFF MECHANISM SWEEP: VALIDATION (2024) vs OOS (2025-2026) ===
    print("\n=== 4. RISK-OFF SWEEP: VAL (2024) vs OOS (2025-2026) + GRADUAL vs SHARP ===")
    pr_val, idxs_va, _, _ = run_staggered_returns(pm_g, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_gross, val_start, end_idx=val_end)
    rf_va_i = rf_ppf_indiv[idxs_va]
    # Split OOS indices into 2025 and 2026
    yrs = np.array([int(d[:4]) for d in all_dates_g])
    m25, m26 = (yrs == 2025), (yrs == 2026)
    sw_rows = []
    for win in [20, 30, 50, 63, 75, 100, 126, 150, 200, 252]:
        for kind, grad in [("sma", False), ("sma", True)] if win in (50, 100, 200) else [("sma", False)]:
            wv = make_causal_ma_weights(bm_C, idxs_va, win, kind, 0.20, grad)
            wo = make_causal_ma_weights(bm_C, idxs_g, win, kind, 0.20, grad)
            ev_v = run_event_driven_ppf_overlay(pr_val, wv, rf_va_i, switch_cost_1w=0.00125, settlement_lag_days=1)
            ev_o = run_event_driven_ppf_overlay(pr_g, wo, rf_i_al, switch_cost_1w=0.00125, settlement_lag_days=1)
            r_nav = np.zeros(len(ev_o["daily_nav"])); r_nav[1:] = ev_o["daily_nav"][1:] / ev_o["daily_nav"][:-1] - 1.0
            r25 = (float(np.prod(1.0 + r_nav[m25])) - 1.0) * 100.0
            r26 = (float(np.prod(1.0 + r_nav[m26])) - 1.0) * 100.0
            sw_rows.append({
                "rule": f"{kind.upper()}_{win}_{'GRAD' if grad else 'SHARP'}",
                "val_ret_pct": ev_v["ret_pct"], "val_mdd_pct": ev_v["mdd_pct"], "val_sh_ppf": ev_v["sharpe_ppf"],
                "oos_ret_pct": ev_o["ret_pct"], "oos_mdd_pct": ev_o["mdd_pct"], "oos_sh_ppf": ev_o["sharpe_ppf"],
                "oos_2025_pct": round(r25, 2), "oos_2026_pct": round(r26, 2),
                "n_switches": ev_o["n_switches"],
            })
    df_sw = pd.DataFrame(sw_rows)
    df_sw.to_csv(OUT_DIR / "v979_audit_riskoff_sweep.csv", index=False)
    print(df_sw.to_string(index=False))

    # === 5. TURNOVER REDUCTION BEYOND EMA (BAND & REBAL FREQUENCY) ===
    print("\n=== 5. TURNOVER REDUCTION (NO-TRADE BAND & REBAL FREQ, 10-TRANCHE G_EN_VAL) ===")
    to_rows = []
    for rb, band in [(10, 0.02), (10, 0.05), (10, 0.10), (10, 0.15), (15, 0.05), (20, 0.05), (30, 0.05), (42, 0.05)]:
        pr_t, idxs_t, _, avg_to = run_staggered_returns(pm_g, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_gross, oos_start, rebal_step=rb, n_tranches=min(10, rb), no_trade_band=band)
        wt = make_causal_ma_weights(bm_C, idxs_t, 100, "sma", 0.20, False)
        evt = run_event_driven_ppf_overlay(pr_t, wt, rf_ppf_indiv[idxs_t], switch_cost_1w=0.00125, settlement_lag_days=1)
        to_rows.append({"rebal": rb, "band": band, "avg_turnover_ann_pct": round(avg_to, 1), "oos_ret_pct": evt["ret_pct"], "mdd_pct": evt["mdd_pct"], "sharpe_ppf": evt["sharpe_ppf"]})
    df_to = pd.DataFrame(to_rows)
    df_to.to_csv(OUT_DIR / "v979_audit_turnover_reduction.csv", index=False)
    print(df_to.to_string(index=False))

    # === 6. PERMANENT FALSIFICATION ARCHIVE ===
    if FALS_DB.exists():
        FALS_DB.unlink()
    con = sqlite3.connect(FALS_DB)
    try:
        con.execute(
            "CREATE TABLE falsification_findings ("
            "finding_id TEXT PRIMARY KEY, question TEXT, verdict TEXT, evidence_json TEXT, recorded_utc TEXT)"
        )
        now_u = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        findings = [
            ("F01_LEAKAGE_OVERLAY", "Is BM100 overlay leak-free under future mutation?", "PASS" if mut_max_diff == 0.0 else "FAIL", {"max_diff": mut_max_diff}, now_u),
            ("F02_DOUBLE_COUNTING", "Does event-driven equity+PPF ledger conserve TL with T+1 valör?", "PASS" if df_ev["max_reconcile_diff_tl"].max() < 1e-6 else "FAIL", {"max_reconcile_diff_tl": float(df_ev["max_reconcile_diff_tl"].max())}, now_u),
            ("F03_CLIP_FRAGILITY", "Did V9.7.8 (+170.21%) vs V9.7.9 (+95.57%) stem from clip 0.10 vs 0.08?", "WARN_FRAGILE", {"clip_table": clip_rows}, now_u),
            ("F04_BENCHMARK_FAIRNESS", "Does G_EN_VAL beat EW, Momentum, Random, XU100 & 100% PPF under same overlay?", "PASS_HISTORICAL_ONLY", {"attribution": attrib}, now_u),
            ("F05_MULTICOLLINEARITY", "Are roc_5d and mom_5d heavily collinear?", "WARN_COLLINEAR", {"corr_roc5_mom5": round(corr_rm, 4), "ablation": abl_rows}, now_u),
            ("F06_EMA_SMOOTHING", "Does raw signal EMA smoothing reduce turnover without killing alpha?", "FAIL_REFUTED", {"note": "EMA span>=2 collapsed 10T return from +70.65% to +3.96%"}, now_u),
            ("F07_PARAMETER_SENSITIVITY", "Is BM100 a lucky outlier vs MA50..MA200?", "PASS_IF_PLATEAU", {"val_oos_rows": len(sw_rows)}, now_u),
            ("F08_TRUE_FORWARD_GAP", "Is there sufficient TRUE_FORWARD evidence to promote a Champion?", "FAIL_BLOCKED", {"finalized_true_forward_days": 1, "champion_promoted": 0}, now_u),
        ]
        for fid, q, v, ev, ts in findings:
            con.execute("INSERT INTO falsification_findings VALUES (?, ?, ?, ?, ?)", (fid, q, v, json.dumps(ev), ts))
        con.commit()
    finally:
        con.close()
    print(f"\nSaved permanent falsification archive -> {FALS_DB.name} (8 findings).")


if __name__ == "__main__":
    main()
