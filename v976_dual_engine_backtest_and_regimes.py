"""XTONY QUANT MAX V9.7.6 — CONTROLLED DUAL-ENGINE BACKTESTS (A..J),
6-BIN XU100 DOWN-DAY POSITIVE DIVERGENCE, AND CAPITAL x COST MATRIX."""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import v960_alpha_ml_and_perf as v60
from v965_core_engines import build_tr_rf_daily, run_v965_backtest

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _apply_risk_mask(alpha: np.ndarray, risk_safe: np.ndarray, t_oo: np.ndarray, drop_pct: float = 0.20) -> np.ndarray:
    """Keep only stocks with risk_safe rank >= drop_pct (higher risk_safe = safer!)."""
    rk_safe = pd.Series(risk_safe).groupby(t_oo).rank(pct=True).values
    out = alpha.copy()
    out[rk_safe < drop_pct] = np.nan
    return out


def main() -> None:
    t0 = time.time()
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_C = arr["bm_C"]
    T, N = C.shape
    V_tl = np.where(np.isfinite(V) & np.isfinite(C), V * C, np.nan)
    dates_str = [str(d.date()) for d in dates_idx]
    rf_daily, _ = build_tr_rf_daily(dates_str)
    oos_start = int(np.searchsorted(dates_idx, pd.Timestamp("2025-01-02")))

    d = np.load(OUT_DIR / "v976_dual_engine_oos_signals.npz")
    t_oo = d["t_oo"]
    s_oo = d["s_oo"]
    gr_oo = d["gr_oo"]
    nr_oo = d["nr_oo"]
    ex_oo = d["ex_oo"]
    bm_oo_row = d["bm_oo_row"]
    xtony_safe = d["xtony_risk_oo"]          # higher = safer
    crash_safe = 1.0 - d["crash_prob_oo"]    # higher = safer
    comb_safe = 0.5 * pd.Series(xtony_safe).groupby(t_oo).rank(pct=True).values + 0.5 * pd.Series(crash_safe).groupby(t_oo).rank(pct=True).values

    alpha_ridge = d["alpha_ridge_oo"]
    alpha_abs = d["alpha_abs_pos_oo"]
    alpha_td = d["alpha_topdec_oo"]

    configs = [
        ("A_RIDGE_NO_FILTER", alpha_ridge, 10, dict()),
        ("B_RIDGE_PLUS_XTONY_RISK20", _apply_risk_mask(alpha_ridge, xtony_safe, t_oo, 0.20), 10, dict()),
        ("C_RIDGE_PLUS_ML_CRASH20", _apply_risk_mask(alpha_ridge, crash_safe, t_oo, 0.20), 10, dict()),
        ("D_RIDGE_PLUS_COMBINED_RISK20", _apply_risk_mask(alpha_ridge, comb_safe, t_oo, 0.20), 10, dict()),
        ("E_ABS_POS_ET_NO_FILTER", alpha_abs, 10, dict()),
        ("F_ABS_POS_ET_PLUS_XTONY_RISK20", _apply_risk_mask(alpha_abs, xtony_safe, t_oo, 0.20), 10, dict()),
        ("G_TOPDEC_ET_NO_FILTER", alpha_td, 10, dict()),
        ("H_TOPDEC_ET_PLUS_XTONY_RISK20", _apply_risk_mask(alpha_td, xtony_safe, t_oo, 0.20), 10, dict()),
        ("I_EXISTING_XTONY_SCORE_BASELINE", xtony_safe, 10, dict()),
        ("J_RIDGE_RISK20_VT18_DDB10_18", _apply_risk_mask(alpha_ridge, xtony_safe, t_oo, 0.20), 10, dict(vol_target_ann=0.18, dd_brake_soft=0.10, dd_brake_hard=0.18)),
        ("K_ABS_POS_RISK20_VT18_DDB10_18", _apply_risk_mask(alpha_abs, xtony_safe, t_oo, 0.20), 10, dict(vol_target_ann=0.18, dd_brake_soft=0.10, dd_brake_hard=0.18)),
    ]

    print("=== 1. CONTROLLED DUAL-ENGINE BACKTESTS (A..K, rebal=10d, 100K TL, 25 bps RT) ===")
    rows = []
    pmats = {}
    for name, sig, reb, kw in configs:
        pmat = np.full((T, N), np.nan, dtype=np.float64)
        pmat[t_oo, s_oo] = sig
        pmats[name] = pmat
        ro = run_v965_backtest(
            pmat, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
            start_idx=oos_start, top_k=10, rebal_step=reb,
            initial_capital=100_000.0, cost_one_way=0.00125, **kw,
        )
        rows.append({
            "variant": name, "oos_ret_pct": ro["ret_pct"], "cagr_pct": ro["cagr_pct"],
            "mdd_pct": ro["mdd_pct"], "sharpe_rf0": ro["sharpe_rf0"], "sharpe_tcmb": ro["sharpe_rf_tcmb"],
            "down_pos_pct": ro["down_pos_pct"], "down_beat_pct": ro["down_beat_pct"],
            "turnover_ann_pct": ro["turnover_ann_pct"], "total_costs_tl": ro["total_costs_tl"],
            "n_trades": len(ro["trade_log"]), "reconcile_max_diff": ro["max_reconcile_diff_tl"],
        })
    df_bt = pd.DataFrame(rows)
    df_bt.to_csv(OUT_DIR / "v976_dual_engine_backtests.csv", index=False)
    print(df_bt.to_string(index=False))

    # 2. 6-BIN XU100 DOWN-DAY POSITIVE DIVERGENCE (strictly NET ret > 0!)
    print("\n=== 2. 6-BIN XU100 DOWN-DAY POSITIVE DIVERGENCE (B_RIDGE_PLUS_XTONY_RISK20 TOP-5 vs UNIVERSE) ===")
    sig_b = _apply_risk_mask(alpha_ridge, xtony_safe, t_oo, 0.20)
    df_oo = pd.DataFrame({"day": t_oo, "sig": sig_b, "gr": gr_oo, "nr": nr_oo, "ex": ex_oo, "bm": bm_oo_row})
    top5 = df_oo.dropna(subset=["sig"]).sort_values(["day", "sig"], ascending=[True, False]).groupby("day", sort=False).head(5)

    bins = [
        ("0.0% to -0.5%", -0.005, 0.0),
        ("-0.5% to -1.0%", -0.010, -0.005),
        ("-1.0% to -2.0%", -0.020, -0.010),
        ("-2.0% to -3.0%", -0.030, -0.020),
        ("-3.0% to -5.0%", -0.050, -0.030),
        ("<= -5.0%", -1.0, -0.050),
    ]
    bin_rows = []
    for blabel, lo, hi in bins:
        u_m = (df_oo["bm"] > lo) & (df_oo["bm"] <= hi)
        p_m = (top5["bm"] > lo) & (top5["bm"] <= hi)
        n_days = int(df_oo.loc[u_m, "day"].nunique())
        if n_days == 0:
            continue
        bin_rows.append({
            "xu100_bin": blabel, "n_days": n_days,
            "uni_net_pos_pct": round(float((df_oo.loc[u_m, "nr"] > 0.0).mean() * 100.0), 2),
            "dual_top5_net_pos_pct": round(float((top5.loc[p_m, "nr"] > 0.0).mean() * 100.0), 2),
            "dual_top5_beat_bm_pct": round(float((top5.loc[p_m, "gr"] > top5.loc[p_m, "bm"]).mean() * 100.0), 2),
            "dual_top5_net_joint_pct": round(float(((top5.loc[p_m, "nr"] > 0.0) & (top5.loc[p_m, "gr"] > top5.loc[p_m, "bm"])).mean() * 100.0), 2),
            "dual_top5_mean_net_pct": round(float(top5.loc[p_m, "nr"].mean() * 100.0), 3),
            "edge_net_pos_pp": round(float(((top5.loc[p_m, "nr"] > 0.0).mean() - (df_oo.loc[u_m, "nr"] > 0.0).mean()) * 100.0), 2),
        })
    df_bins = pd.DataFrame(bin_rows)
    df_bins.to_csv(OUT_DIR / "v976_down_day_6bins.csv", index=False)
    print(df_bins.to_string(index=False))

    # 3. Capital x Cost Stress Matrix on B_RIDGE_PLUS_XTONY_RISK20 (NO BRAKE & WITH BRAKE)
    print("\n=== 3. CAPITAL x COST STRESS MATRIX (B_RIDGE_PLUS_XTONY_RISK20, rebal=10d) ===")
    p_win = pmats["B_RIDGE_PLUS_XTONY_RISK20"]
    cc_rows = []
    for cap in [100_000.0, 1_000_000.0, 5_000_000.0]:
        for bps in [10, 25, 50, 75, 100, 150]:
            rc = run_v965_backtest(
                p_win, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
                start_idx=oos_start, top_k=10, rebal_step=10,
                initial_capital=cap, cost_one_way=(bps / 2.0) / 10000.0,
                impact_coef=0.05 if cap >= 1_000_000.0 else 0.0,
            )
            cc_rows.append({
                "capital_tl": int(cap), "rt_bps": bps,
                "net_ret_no_brake_pct": rc["ret_pct"], "mdd_pct": rc["mdd_pct"],
                "sharpe_rf0": rc["sharpe_rf0"], "total_costs_tl": rc["total_costs_tl"],
            })
    df_cc = pd.DataFrame(cc_rows)
    df_cc.to_csv(OUT_DIR / "v976_capital_cost_matrix.csv", index=False)
    print(df_cc[df_cc["capital_tl"] == 100000].to_string(index=False))
    print(f"\nDONE in {round(time.time() - t0, 2)}s")


if __name__ == "__main__":
    main()
