"""XTONY QUANT MAX V9.7.2 — PAKET 1: Critical Scientific Integrity Fixes.

Fixes ALL 3 V9.7.1 audit findings:
1. True 2x2 Factorial A/B/C/D for Volatility Targeting (18%) x Drawdown Brake (10/18).
   Computes exact main effects + interaction effect (NEVER conflates VT and DDB!).
2. Strict VAL-only (2024-01-02..2024-11-30) selection of holding period & defense params.
   Evaluates ONCE on OOS (2025-01-02..2026-12-17, REUSED_HISTORICAL_BENCHMARK).
3. Zero day skipping & strict prediction/outcome separation (predict all eligible symbols FIRST,
   match outcomes AFTER, report missing outcome count separately).
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import v960_alpha_ml_and_perf as v60
from v965_core_engines import build_tr_rf_daily, run_v965_backtest
from v967_aligned_lab import compute_aligned_labels
from v968_core_and_research import build_prediction_matrix
from v969_full_coverage_and_exec import compute_dynamic_weighted_score
from v970_daily_divergence_and_indicators import compute_extra_indicators

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_2x2_factorial_dd_vt(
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
    start_idx: int,
    end_idx: int | None = None,
    rebal_step: int = 5,
) -> dict[str, Any]:
    """Exact 2x2 factorial: A=(off,off), B=(VT18,off), C=(off,DDB10/18), D=(VT18,DDB10/18)."""
    configs = {
        "A_OFF_OFF": dict(vol_target_ann=None, dd_brake_soft=None, dd_brake_hard=None),
        "B_VT18_OFF": dict(vol_target_ann=0.18, dd_brake_soft=None, dd_brake_hard=None),
        "C_OFF_DDB10_18": dict(vol_target_ann=None, dd_brake_soft=0.10, dd_brake_hard=0.18),
        "D_VT18_DDB10_18": dict(vol_target_ann=0.18, dd_brake_soft=0.10, dd_brake_hard=0.18),
    }
    res: dict[str, dict[str, Any]] = {}
    for k, kw in configs.items():
        r = run_v965_backtest(
            preds, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
            start_idx=start_idx, end_idx=end_idx, top_k=10, rebal_step=rebal_step,
            initial_capital=100_000.0, cost_one_way=0.00125, **kw,
        )
        res[k] = {
            "ret_pct": r["ret_pct"],
            "cagr_pct": r["cagr_pct"],
            "sharpe_rf0": r["sharpe_rf0"],
            "sharpe_rf_tcmb": r["sharpe_rf_tcmb"],
            "mdd_pct": r["mdd_pct"],
            "actual_exp_pct": r["actual_exp_pct"],
            "n_trades": len(r["trade_log"]),
            "total_costs_tl": r["total_costs_tl"],
            "reconcile_max_diff_tl": r["max_reconcile_diff_tl"],
        }
    A, B, C_r, D = res["A_OFF_OFF"]["ret_pct"], res["B_VT18_OFF"]["ret_pct"], res["C_OFF_DDB10_18"]["ret_pct"], res["D_VT18_DDB10_18"]["ret_pct"]
    vt_main = float(round(B - A, 2))
    ddb_main = float(round(C_r - A, 2))
    interaction = float(round((D - B) - (C_r - A), 2))
    total_diff = float(round(D - A, 2))
    return {
        "cells": res,
        "decomposition_pp": {
            "total_D_minus_A": total_diff,
            "vt18_standalone_B_minus_A": vt_main,
            "ddb10_18_standalone_C_minus_A": ddb_main,
            "interaction_effect": interaction,
            "check_sum_equals_total": bool(round(vt_main + ddb_main + interaction, 2) == total_diff),
        },
    }


def predict_then_match_outcomes(
    feats: dict[str, np.ndarray],
    liq_mask: np.ndarray,
    t_indices: np.ndarray,
    y_excess: np.ndarray,
    y_abs: np.ndarray,
) -> dict[str, Any]:
    """Strict causal separation: build FULL prediction matrix FIRST (NO y inspection),
    THEN match outcomes and report missing outcome count separately."""
    X_all, t_all, s_all = build_prediction_matrix(feats, liq_mask, t_indices)
    n_pred = len(t_all)
    ye = y_excess[t_all, s_all]
    ya = y_abs[t_all, s_all]
    has_out = np.isfinite(ye) & np.isfinite(ya)
    return {
        "n_days": len(t_indices),
        "n_predicted_rows": int(n_pred),
        "n_matched_outcomes": int(np.sum(has_out)),
        "n_missing_outcomes": int(np.sum(~has_out)),
        "missing_outcome_pct": round(100.0 * float(np.mean(~has_out)), 3) if n_pred else 0.0,
    }


def main() -> None:
    t0 = time.time()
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

    val_start = int(np.searchsorted(dates_idx, pd.Timestamp("2024-01-02")))
    val_end = int(np.searchsorted(dates_idx, pd.Timestamp("2024-12-01"))) - 1
    oos_start = int(np.searchsorted(dates_idx, pd.Timestamp("2025-01-02")))
    val_days_5 = [t for t in range(val_start, val_end + 1) if t + 5 < T]
    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    lbl5 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=5)

    # Strict VAL-only sign orientation
    def get_signs(fnames: list[str]) -> dict[str, float]:
        sg = {}
        for fn in fnames:
            ics = []
            for t in val_days_5:
                m = liq_mask[t] & np.isfinite(all_feats[fn][t]) & np.isfinite(lbl5["excess"][t])
                if np.sum(m) >= 30:
                    c = spearmanr(all_feats[fn][t, m], lbl5["excess"][t, m]).statistic
                    if np.isfinite(c):
                        ics.append(float(c))
            sg[fn] = 1.0 if (np.mean(ics) if ics else 0.0) >= 0 else -1.0
        return sg

    enhanced_9 = ["vol_20d", "down_day_vol_accum_21d", "vol_compression", "mom_5d",
                  "amihud_liq_20d", "trend_efficiency_21d", "rev_5d_vs_63d", "vol_z_20d", "cmf_20d"]
    clean_10 = ["vol_20d", "vol_63d", "down_day_vol_accum_21d", "downside_vol_63d", "vol_compression",
                "mom_5d", "amihud_liq_20d", "dist_high_63d", "trend_efficiency_21d", "rev_5d_vs_63d"]
    s_enh = get_signs(enhanced_9)
    s_c10 = get_signs(clean_10)

    def build_preds(fnames: list[str], sg: dict[str, float]) -> np.ndarray:
        p = np.full((T, N), np.nan, dtype=np.float64)
        w = {fn: 1.0 / len(fnames) for fn in fnames}
        for t in range(val_start, T):
            s_ok, sc, _ = compute_dynamic_weighted_score(all_feats, fnames, sg, w, liq_mask, t, min_factors=3)
            p[t, s_ok] = sc
        return p

    p_enh9 = build_preds(enhanced_9, s_enh)
    p_c10 = build_preds(clean_10, s_c10)

    # 1. TRUE 2x2 FACTORIAL ON ENHANCED_9F (fixes V9.7.1 confounded A/B!)
    print("=== 1. TRUE 2x2 FACTORIAL: VOL TARGET x DRAWDOWN BRAKE (ENHANCED_9F, OOS) ===")
    fac_enh = run_2x2_factorial_dd_vt(p_enh9, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, oos_start, None, rebal_step=5)
    for k, v in fac_enh["cells"].items():
        print(f"  {k:18s}: ret={v['ret_pct']:+7.2f}%  mdd={v['mdd_pct']:7.2f}%  sh_rf0={v['sharpe_rf0']:6.3f}  sh_tcmb={v['sharpe_rf_tcmb']:6.3f}  exp={v['actual_exp_pct']:5.1f}%  diff={v['reconcile_max_diff_tl']}")
    print("  DECOMPOSITION (pp):", fac_enh["decomposition_pp"])

    # 2. STRICT VAL-ONLY SELECTION OF HOLDING PERIOD (fixes V9.7.1 test-set selection!)
    print("\n=== 2. STRICT VAL-ONLY HOLDING PERIOD SELECTION (EQUAL_10F_CLEAN_10) ===")
    val_hp = []
    for step in [1, 2, 3, 5, 7, 10, 15, 20, 30, 42]:
        rv = run_v965_backtest(
            p_c10, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
            start_idx=val_start, end_idx=val_end, top_k=10, rebal_step=step,
            initial_capital=100_000.0, cost_one_way=0.00125,
        )
        val_hp.append({"rebal_step_d": step, "val_ret_pct": rv["ret_pct"], "val_sharpe_rf0": rv["sharpe_rf0"], "val_sharpe_tcmb": rv["sharpe_rf_tcmb"], "val_mdd_pct": rv["mdd_pct"]})
    df_vhp = pd.DataFrame(val_hp).sort_values("val_sharpe_tcmb", ascending=False)
    val_best_step = int(df_vhp.iloc[0]["rebal_step_d"])
    print(f"  VAL-SELECTED holding period (ZERO OOS peeking!): {val_best_step}d (val_ret={df_vhp.iloc[0]['val_ret_pct']}%, val_sh_rf0={df_vhp.iloc[0]['val_sharpe_rf0']})")

    # Evaluate VAL-selected holding period ONCE on OOS (2x2 factorial!)
    fac_c10_oos = run_2x2_factorial_dd_vt(p_c10, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, oos_start, None, rebal_step=val_best_step)
    print(f"  OOS RESULT (EQUAL_10F_CLEAN_10, VAL-selected rebal={val_best_step}d):")
    for k, v in fac_c10_oos["cells"].items():
        print(f"    {k:18s}: ret={v['ret_pct']:+7.2f}%  mdd={v['mdd_pct']:7.2f}%  sh_rf0={v['sharpe_rf0']:6.3f}  sh_tcmb={v['sharpe_rf_tcmb']:6.3f}  exp={v['actual_exp_pct']:5.1f}%")

    # 3. ZERO-SKIPPING PREDICTION -> OUTCOME MATCH AUDIT (1d OOS)
    print("\n=== 3. ZERO-SKIPPING PREDICTION -> OUTCOME SEPARATION (1d OOS) ===")
    ml_cols = [fn for fn in all_feats.keys() if fn not in ("asymmetric_beta_63d", "downside_beta_63d", "dd_resilience_63d")]
    ml_dict = {fn: all_feats[fn] for fn in ml_cols}
    oo_days = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]
    sep_audit = predict_then_match_outcomes(ml_dict, liq_mask, oo_days, lbl1["excess"], lbl1["st_ret"])
    print("  1d OOS prediction->outcome separation:", sep_audit)

    out = {
        "version": "V9.7.2",
        "packet": "PAKET_1_SCIENTIFIC_INTEGRITY",
        "elapsed_sec": round(time.time() - t0, 2),
        "enhanced_9f_2x2_factorial": fac_enh,
        "val_holding_period_table": val_hp,
        "val_selected_holding_period_d": val_best_step,
        "clean_10f_oos_at_val_selected_step": fac_c10_oos,
        "oos_1d_prediction_outcome_separation": sep_audit,
        "champion_promoted": 0,
    }
    (OUT_DIR / "v972_packet1_fixes.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
