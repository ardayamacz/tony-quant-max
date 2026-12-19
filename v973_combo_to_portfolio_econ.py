"""XTONY QUANT MAX V9.7.3 — PAKET 1: Convert 2,100 Combos into 50 Real Event-Driven Portfolios.

- Selects 50 diverse VAL-only candidates from v972_combinations_2000plus.csv (ZERO OOS peeking!).
- Runs ALL 50 through run_v965_backtest on BOTH VAL (2024) and OOS (2025-26, REUSED_HISTORICAL_BENCHMARK).
- Measures Spearman correlations: ICIR vs net return, Sharpe, MDD, turnover, down-day beat & abs pos.
- Freezes VAL-selected portfolio winner -> runs 100K/1M/5M TL x 10..150 bps RT capital/cost sensitivity.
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
from v972_packet2_alpha_lab import build_indicator_library

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _combo_score_matrix(
    ind_map: dict[str, tuple[float, np.ndarray]],
    combo_names: list[str],
    liq_mask: np.ndarray,
    start_idx: int,
    T: int,
    N: int,
) -> np.ndarray:
    preds = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(start_idx, T):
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
        preds[t, s_idx[ok]] = acc[ok] / cnt[ok]
    return preds


def main() -> None:
    t0 = time.time()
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
    val_days_5 = [t for t in range(val_start, val_end + 1) if t + 5 < T]
    lbl5 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=5)

    # Rebuild exact indicator library & VAL sign orientation
    lib = build_indicator_library(O, H, L, C, V)
    df_comb = pd.read_csv(OUT_DIR / "v972_combinations_2000plus.csv")

    # Select 50 diverse VAL-only candidates (ZERO OOS peeking!)
    sel_df = pd.concat([
        df_comb.head(20),                                           # Top 20 by VAL ICIR
        df_comb[df_comb["k"] <= 2].head(10),                        # Top 10 simple (k=1..2)
        df_comb[df_comb["k"] >= 4].head(10),                        # Top 10 multi-factor (k>=4)
        df_comb.iloc[:: max(1, len(df_comb) // 12)].head(10),       # 10 spread across spectrum
    ]).drop_duplicates("cfg_hash").head(50).reset_index(drop=True)

    needed_inds = set()
    for s in sel_df["combo"]:
        needed_inds.update(str(s).split("+"))

    ind_map: dict[str, tuple[float, np.ndarray]] = {}
    for name, _, _, mat in lib:
        if name not in needed_inds:
            continue
        ics = []
        for t in val_days_5:
            m = liq_mask[t] & np.isfinite(mat[t]) & np.isfinite(lbl5["excess"][t])
            if np.sum(m) >= 30:
                c = spearmanr(mat[t, m], lbl5["excess"][t, m]).statistic
                if np.isfinite(c):
                    ics.append(float(c))
        sgn = 1.0 if (np.mean(ics) if ics else 0.0) >= 0 else -1.0
        ind_map[name] = (sgn, mat)

    print(f"=== RUNNING {len(sel_df)} DIVERSE VAL-SELECTED COMBOS IN REAL EVENT-DRIVEN ENGINE (rebal=5d, 100K TL, 25 bps RT) ===")
    rows = []
    pred_cache: dict[str, np.ndarray] = {}
    for i, r in sel_df.iterrows():
        h = str(r["cfg_hash"])
        combo_names = str(r["combo"]).split("+")
        pmat = _combo_score_matrix(ind_map, combo_names, liq_mask, val_start, T, N)
        pred_cache[h] = pmat
        rv = run_v965_backtest(
            pmat, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
            start_idx=val_start, end_idx=val_end, top_k=10, rebal_step=5,
            initial_capital=100_000.0, cost_one_way=0.00125,
        )
        ro = run_v965_backtest(
            pmat, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
            start_idx=oos_start, end_idx=None, top_k=10, rebal_step=5,
            initial_capital=100_000.0, cost_one_way=0.00125,
        )
        rows.append({
            "cfg_hash": h, "k": int(r["k"]), "combo": str(r["combo"]),
            "val_icir": float(r["val_icir"]),
            "val_ret_pct": rv["ret_pct"], "val_sharpe_rf0": rv["sharpe_rf0"], "val_sharpe_tcmb": rv["sharpe_rf_tcmb"], "val_mdd_pct": rv["mdd_pct"],
            "oos_ret_pct": ro["ret_pct"], "oos_cagr_pct": ro["cagr_pct"], "oos_sharpe_rf0": ro["sharpe_rf0"], "oos_sharpe_tcmb": ro["sharpe_rf_tcmb"],
            "oos_sortino": ro["sortino_std"], "oos_mdd_pct": ro["mdd_pct"],
            "oos_down_beat_pct": ro["down_beat_pct"], "oos_down_pos_pct": ro["down_pos_pct"],
            "oos_turnover_ann_pct": ro["turnover_ann_pct"], "oos_costs_tl": ro["total_costs_tl"],
            "oos_n_trades": len(ro["trade_log"]), "reconcile_max_diff": ro["max_reconcile_diff_tl"],
        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "v973_50_combos_real_portfolios.csv", index=False)

    # Exact ICIR vs Real Economic Outcome Correlations!
    def sp(a: str, b: str) -> float:
        v = spearmanr(df_out[a].values, df_out[b].values).statistic
        return round(float(v), 4) if np.isfinite(v) else 0.0

    corrs = {
        "n_portfolios": len(df_out),
        "val_icir_vs_oos_ret_pct": sp("val_icir", "oos_ret_pct"),
        "val_icir_vs_oos_sharpe_rf0": sp("val_icir", "oos_sharpe_rf0"),
        "val_icir_vs_oos_mdd_pct": sp("val_icir", "oos_mdd_pct"),
        "val_icir_vs_oos_turnover": sp("val_icir", "oos_turnover_ann_pct"),
        "val_icir_vs_oos_down_beat": sp("val_icir", "oos_down_beat_pct"),
        "val_icir_vs_oos_down_pos": sp("val_icir", "oos_down_pos_pct"),
        "val_sharpe_vs_oos_ret_pct": sp("val_sharpe_rf0", "oos_ret_pct"),
        "val_sharpe_vs_oos_sharpe_rf0": sp("val_sharpe_rf0", "oos_sharpe_rf0"),
        "pct_positive_oos_return": round(100.0 * float(np.mean(df_out["oos_ret_pct"] > 0.0)), 1),
        "pct_beat_bist100_9_34": round(100.0 * float(np.mean(df_out["oos_ret_pct"] > 9.34)), 1),
    }
    (OUT_DIR / "v973_icir_vs_econ_corr.json").write_text(json.dumps(corrs, indent=2), encoding="utf-8")
    print("\n=== ICIR vs REAL ECONOMIC PERFORMANCE CORRELATIONS (50 REAL PORTFOLIOS) ===")
    print(json.dumps(corrs, indent=2))
    print("\nTOP 5 BY VAL SHARPE (STRICTLY VAL-SELECTED, ZERO OOS PEEKING!):")
    print(df_out.sort_values("val_sharpe_tcmb", ascending=False).head(5)[["cfg_hash", "k", "val_icir", "val_ret_pct", "oos_ret_pct", "oos_sharpe_rf0", "oos_mdd_pct", "oos_down_beat_pct", "oos_costs_tl"]].to_string(index=False))

    # Freeze VAL-selected #1 portfolio winner -> Capital x Cost Sensitivity + Equity Curve
    win_row = df_out.sort_values("val_sharpe_tcmb", ascending=False).iloc[0]
    w_hash = str(win_row["cfg_hash"])
    w_pmat = pred_cache[w_hash]
    eq_r_off = run_v965_backtest(w_pmat, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx=oos_start, top_k=10, rebal_step=5, initial_capital=100_000.0, cost_one_way=0.00125)
    eq_r_ddb = run_v965_backtest(w_pmat, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx=oos_start, top_k=10, rebal_step=5, initial_capital=100_000.0, cost_one_way=0.00125, dd_brake_soft=0.10, dd_brake_hard=0.18)
    pd.DataFrame({"date": dates_str[oos_start:], "winner_no_brake": eq_r_off["daily_eq"], "winner_ddb10_18": eq_r_ddb["daily_eq"]}).to_csv(OUT_DIR / "v973_equity_curves.csv", index=False)

    cc_rows = []
    for cap in [100_000.0, 1_000_000.0, 5_000_000.0]:
        for bps in [10, 25, 50, 75, 100, 150]:
            rc = run_v965_backtest(
                w_pmat, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
                start_idx=oos_start, top_k=10, rebal_step=5,
                initial_capital=cap, cost_one_way=(bps / 2.0) / 10000.0,
                impact_coef=0.05 if cap >= 1_000_000.0 else 0.0,
                dd_brake_soft=0.10, dd_brake_hard=0.18,
            )
            cc_rows.append({
                "capital_tl": int(cap), "round_trip_bps": bps,
                "net_return_pct": rc["ret_pct"], "sharpe_rf0": rc["sharpe_rf0"],
                "sharpe_rf_tcmb": rc["sharpe_rf_tcmb"], "mdd_pct": rc["mdd_pct"],
                "total_costs_tl": rc["total_costs_tl"], "n_trades": len(rc["trade_log"]),
            })
    pd.DataFrame(cc_rows).to_csv(OUT_DIR / "v973_winner_cap_cost.csv", index=False)
    print(f"\nVAL WINNER ({w_hash}, {win_row['combo']}): OOS no_brake={eq_r_off['ret_pct']}% (MDD {eq_r_off['mdd_pct']}%), OOS DDB10/18={eq_r_ddb['ret_pct']}% (MDD {eq_r_ddb['mdd_pct']}%)")
    print(f"DONE in {round(time.time() - t0, 2)}s")


if __name__ == "__main__":
    main()
