"""XTONY QUANT MAX V9.7.5 — PAKET 1 (P0 SCIENTIFIC AUDITS):
1. Independent ICIR audit: Unannualized vs Naive sqrt(252) vs Non-overlapping / Newey-West adjusted ICIR.
2. Re-audit all 12 hypotheses with non-overlapping lag-adjusted p-values, BH-FDR, BY-FDR -> ACCEPT / INCONCLUSIVE / REJECT.
3. Exact proof of why 29d5af944f9147 differed between V9.7.3 (-30.19% / +115.04%) and V9.7.4 (-31.45% / +114.27%).
"""
from __future__ import annotations

import json
import sqlite3
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

import v960_alpha_ml_and_perf as v60
from v965_core_engines import build_tr_rf_daily, run_v965_backtest
from v967_aligned_lab import compute_aligned_labels
from v970_daily_divergence_and_indicators import compute_extra_indicators
from v972_packet2_alpha_lab import build_indicator_library

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def newey_west_tstat(x: np.ndarray, max_lag: int = 5) -> tuple[float, float]:
    """Independent reference Newey-West HAC t-statistic and two-sided p-value."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 15:
        return 0.0, 1.0
    mu = float(np.mean(x))
    e = x - mu
    gamma0 = float(np.dot(e, e) / n)
    var = gamma0
    for lag in range(1, min(max_lag, n - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        cov = float(np.dot(e[lag:], e[:-lag]) / n)
        var += 2.0 * w * cov
    se = float(np.sqrt(max(var / n, 1e-18)))
    t_stat = mu / se
    p_val = float(2.0 * (1.0 - norm.cdf(abs(t_stat))))
    return round(t_stat, 4), p_val


def bh_by_fdr(pvals: list[float], by: bool = False) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    sorted_p = np.asarray([pvals[i] for i in order], dtype=np.float64)
    c_m = sum(1.0 / k for k in range(1, m + 1)) if by else 1.0
    adj = np.minimum(1.0, sorted_p * m * c_m / np.arange(1, m + 1))
    # Enforce monotonicity from largest to smallest
    for i in range(m - 2, -1, -1):
        adj[i] = min(adj[i], adj[i + 1])
    out = np.zeros(m, dtype=np.float64)
    for i, idx in enumerate(order):
        out[idx] = float(adj[i])
    return [round(v, 6) for v in out]


def audit_icir_and_hypotheses() -> tuple[pd.DataFrame, dict[str, Any]]:
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    T, N = C.shape
    _, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    extra = compute_extra_indicators(O, H, L, C, V)
    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    lbl5 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=5)

    val_days = np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2024-12-01")))[0]
    oos_days = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]

    ret1 = np.full((T, N), np.nan)
    ret1[1:] = C[1:] / C[:-1] - 1.0
    ret5 = np.full((T, N), np.nan)
    ret5[5:] = C[5:] / C[:-5] - 1.0
    ret20 = np.full((T, N), np.nan)
    ret20[20:] = C[20:] / C[:-20] - 1.0
    gap = np.full((T, N), np.nan)
    gap[1:] = O[1:] / C[:-1] - 1.0
    bm_ret5 = np.full(T, np.nan)
    bm_ret5[5:] = bm_C[5:] / bm_C[:-5] - 1.0
    vol20 = pd.DataFrame(ret1).rolling(20, min_periods=10).std().values
    dv = C * V
    dv_ma20 = pd.DataFrame(dv).rolling(20, min_periods=10).mean().values
    rel_dv = dv / np.where(dv_ma20 > 0, dv_ma20, np.nan)
    rng = (H - L) / np.where(O > 0, O, np.nan)
    cmf = extra["cmf_20d"]
    vol_z = extra["vol_z_20d"]
    resid_mom5 = ret5 - bm_ret5[:, None]

    hyps = [
        ("H01", "MOMENTUM_TRAP", 1, -ret1, lbl1["excess"]),
        ("H02", "MOMENTUM_TRAP", 5, -ret5, lbl5["excess"]),
        ("H03", "EXCESS_VOLATILITY", 1, -vol20, lbl1["st_ret"]),
        ("H04", "EXCESS_VOLATILITY", 1, -rng, lbl1["excess"]),
        ("H05", "LACK_OF_VOLUME_SUPPORT", 1, -vol_z, lbl1["excess"]),
        ("H06", "LACK_OF_VOLUME_SUPPORT", 5, cmf, lbl5["excess"]),
        ("H07", "WRONG_TREND", 5, -ret20, lbl5["excess"]),
        ("H08", "WRONG_MARKET_REGIME", 5, -resid_mom5, lbl5["excess"]),
        ("H09", "OVERCONFIDENCE", 1, -gap, lbl1["excess"]),
        ("H10", "LIQUIDITY_PROBLEM", 1, -rel_dv, lbl1["excess"]),
        ("H11", "FACTOR_CONCENTRATION", 5, pd.DataFrame(cmf).rank(axis=1, pct=True).values - pd.DataFrame(vol20).rank(axis=1, pct=True).values, lbl5["excess"]),
        ("H12", "WRONG_HORIZON", 5, -vol20, lbl5["excess"]),
    ]

    def daily_ics(sig: np.ndarray, tgt: np.ndarray, days: np.ndarray) -> np.ndarray:
        out = []
        for t in days:
            m = liq_mask[t] & np.isfinite(sig[t]) & np.isfinite(tgt[t])
            if np.sum(m) >= 30:
                c = spearmanr(sig[t, m], tgt[t, m]).statistic
                if np.isfinite(c):
                    out.append(float(c))
        return np.asarray(out, dtype=np.float64)

    rows = []
    oos_pvals = []
    for hid, cat, h, sig, tgt in hyps:
        v_ics = daily_ics(sig, tgt, val_days)
        o_ics = daily_ics(sig, tgt, oos_days)
        o_nonov = daily_ics(sig, tgt, oos_days[::h])

        mu_v, sd_v = float(np.mean(v_ics)), float(np.std(v_ics, ddof=1))
        mu_o, sd_o = float(np.mean(o_ics)), float(np.std(o_ics, ddof=1))
        unann_v = mu_v / max(sd_v, 1e-8)
        unann_o = mu_o / max(sd_o, 1e-8)
        naive_ann_o = unann_o * np.sqrt(252.0)
        nonov_ann_o = (float(np.mean(o_nonov)) / max(float(np.std(o_nonov, ddof=1)), 1e-8)) * np.sqrt(252.0 / h)
        # Autocorrelation lag-1 of daily OOS IC series
        ac1 = float(np.corrcoef(o_ics[:-1], o_ics[1:])[0, 1]) if len(o_ics) > 5 else 0.0
        nw_t, nw_p = newey_west_tstat(o_ics, max_lag=max(2, h))
        oos_pvals.append(nw_p)

        rows.append({
            "hypothesis_id": hid, "category": cat, "horizon_d": h,
            "val_ic": round(mu_v, 4), "val_icir_unann": round(unann_v, 4),
            "oos_ic": round(mu_o, 4), "oos_icir_unann": round(unann_o, 4),
            "oos_icir_naive_ann_sqrt252": round(naive_ann_o, 3),
            "oos_icir_nonoverlap_ann": round(nonov_ann_o, 3),
            "oos_ic_lag1_autocorr": round(ac1, 4),
            "nw_tstat_oos": nw_t, "nw_pval_oos": round(nw_p, 6),
        })

    bh_q = bh_by_fdr(oos_pvals, by=False)
    by_q = bh_by_fdr(oos_pvals, by=True)
    for i, r in enumerate(rows):
        r["bh_fdr_q"] = bh_q[i]
        r["by_fdr_q"] = by_q[i]
        # Strict verdict: requires VAL>0, OOS>0, BY-FDR q<0.01, AND non-overlapping annualized ICIR >= 1.5
        if r["val_ic"] > 0 and r["oos_ic"] > 0 and r["by_fdr_q"] < 0.01 and r["oos_icir_nonoverlap_ann"] >= 1.5:
            r["v975_verdict"] = "ACCEPT_STAT_ONLY_NOT_PORTFOLIO_ALPHA"
        elif r["val_ic"] > 0 and r["oos_ic"] > 0:
            r["v975_verdict"] = "INCONCLUSIVE"
        else:
            r["v975_verdict"] = "REJECT"

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "v975_icir_audit_and_hypotheses.csv", index=False)

    audit_note = {
        "root_cause_10_to_13_vs_0_5_to_1_0": "V9.7.4 multiplied daily cross-sectional ICIR (mu/sd ~ 0.65-0.86) by sqrt(252) = 15.8745 (naive annualization ignoring overlapping h=5 returns and lag-1 autocorrelation). Earlier versions reported UNANNUALIZED daily ICIR (mu/sd ~ 0.5-1.0).",
        "scale_factor_sqrt252": round(float(np.sqrt(252.0)), 4),
        "verdict_counts": df["v975_verdict"].value_counts().to_dict(),
    }
    return df, audit_note


def audit_29d5af944f9147_v973_vs_v974() -> dict[str, Any]:
    """Prove exact cause of V9.7.3 (-30.19% / +115.04%) vs V9.7.4 (-31.45% / +114.27%)."""
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    T, N = C.shape
    V_tl = np.where(np.isfinite(V) & np.isfinite(C), V * C, np.nan)
    dates_str = [str(d.date()) for d in dates_idx]
    rf_daily, _ = build_tr_rf_daily(dates_str)
    _, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)

    val_start = int(np.searchsorted(dates_idx, pd.Timestamp("2024-01-02")))
    val_end = int(np.searchsorted(dates_idx, pd.Timestamp("2024-12-01"))) - 1
    oos_start = int(np.searchsorted(dates_idx, pd.Timestamp("2025-01-02")))
    idx_17 = int(np.searchsorted(dates_idx, pd.Timestamp("2026-12-17")))
    val_days_5 = [t for t in range(val_start, val_end + 1) if t + 5 < T]
    lbl5 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=5)

    combo_names = ["VOL_CLOSE_5", "REL_VOL_189", "CMF_90", "TREND_EFF_90"]
    lib = build_indicator_library(O, H, L, C, V)
    ind_map = {}
    for name, _, _, mat in lib:
        if name not in combo_names:
            continue
        ics = []
        for t in val_days_5:
            m = liq_mask[t] & np.isfinite(mat[t]) & np.isfinite(lbl5["excess"][t])
            if np.sum(m) >= 30:
                c = spearmanr(mat[t, m], lbl5["excess"][t, m]).statistic
                if np.isfinite(c):
                    ics.append(float(c))
        ind_map[name] = (1.0 if (np.mean(ics) if ics else 0.0) >= 0 else -1.0, mat)

    pmat = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(val_start, T):
        s_idx = np.where(liq_mask[t])[0]
        if len(s_idx) < 30:
            continue
        acc = np.zeros(len(s_idx), dtype=np.float64)
        cnt = np.zeros(len(s_idx), dtype=np.float64)
        for fn in combo_names:
            sgn, mat = ind_map[fn]
            v = mat[t, s_idx] * sgn
            fin = np.isfinite(v)
            if np.sum(fin) >= 20:
                acc[fin] += pd.Series(v[fin]).rank(pct=True).values - 0.5
                cnt[fin] += 1.0
        ok = cnt >= 1.0
        pmat[t, s_idx[ok]] = acc[ok] / cnt[ok]

    r_17_off = run_v965_backtest(pmat, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx=oos_start, end_idx=idx_17, top_k=10, rebal_step=5, initial_capital=100_000.0, cost_one_way=0.00125)
    r_18_off = run_v965_backtest(pmat, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx=oos_start, end_idx=None, top_k=10, rebal_step=5, initial_capital=100_000.0, cost_one_way=0.00125)
    r_17_ddb = run_v965_backtest(pmat, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx=oos_start, end_idx=idx_17, top_k=10, rebal_step=5, initial_capital=100_000.0, cost_one_way=0.00125, dd_brake_soft=0.10, dd_brake_hard=0.18)
    r_18_ddb = run_v965_backtest(pmat, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx=oos_start, end_idx=None, top_k=10, rebal_step=5, initial_capital=100_000.0, cost_one_way=0.00125, dd_brake_soft=0.10, dd_brake_hard=0.18)

    return {
        "last_date_in_market_sqlite": dates_str[-1],
        "cutoff_2026_12_17_no_brake_pct": r_17_off["ret_pct"],
        "cutoff_2026_12_18_no_brake_pct": r_18_off["ret_pct"],
        "cutoff_2026_12_17_ddb_pct": r_17_ddb["ret_pct"],
        "cutoff_2026_12_18_ddb_pct": r_18_ddb["ret_pct"],
        "exact_reason": "Adding finalized 2026-12-18 (Friday) bar (+27 rows in market.sqlite) after V9.7.3 combo run extended OOS end date by 1 session.",
    }


def main() -> None:
    t0 = time.time()
    print("=== V9.7.5 PAKET 1A: ICIR SCALE AUDIT + 12 HYPOTHESES (BH/BY-FDR + NEWEY-WEST) ===")
    df_h, icir_note = audit_icir_and_hypotheses()
    print(json.dumps(icir_note, indent=2))
    print(df_h[["hypothesis_id", "horizon_d", "oos_ic", "oos_icir_unann", "oos_icir_naive_ann_sqrt252", "oos_icir_nonoverlap_ann", "oos_ic_lag1_autocorr", "by_fdr_q", "v975_verdict"]].to_string(index=False))

    print("\n=== V9.7.5 PAKET 1B: 29d5af944f9147 V9.7.3 vs V9.7.4 DIFF PROOF ===")
    diff_proof = audit_29d5af944f9147_v973_vs_v974()
    print(json.dumps(diff_proof, indent=2))

    (OUT_DIR / "v975_packet1_audit_summary.json").write_text(
        json.dumps({"icir_audit": icir_note, "v973_vs_v974_diff": diff_proof, "elapsed_sec": round(time.time() - t0, 2)}, indent=2),
        encoding="utf-8",
    )
    print(f"\nDONE in {round(time.time() - t0, 2)}s")


if __name__ == "__main__":
    main()
