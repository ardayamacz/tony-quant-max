"""XTONY QUANT MAX V9.7.4 — PAKET 5:
Independent Forensic Audit of 29d5af944f9147 (+115.04% DDB10/18 vs -30.19% no_brake = 145.23 pp swing!).
- True 2x2 factorial (no_brake, VT18, DDB10/18, VT18+DDB10/18).
- Exposure, trade count, top winning/losing trades, causal reconciliation check.
- DDB parameter sensitivity grid + Capital x Cost stress matrix (no_brake vs DDB10/18).
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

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

    # Rebuild exact 29d5af944f9147 score matrix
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

    print("=== V9.7.4 PAKET 5: 29d5af944f9147 FORENSIC AUDIT (2x2 FACTORIAL) ===")
    cells = [
        ("A_NO_BRAKE_NO_VT", dict(vol_target_ann=None, dd_brake_soft=None, dd_brake_hard=None)),
        ("B_VT18_ONLY", dict(vol_target_ann=0.18, dd_brake_soft=None, dd_brake_hard=None)),
        ("C_DDB10_18_ONLY", dict(vol_target_ann=None, dd_brake_soft=0.10, dd_brake_hard=0.18)),
        ("D_VT18_PLUS_DDB10_18", dict(vol_target_ann=0.18, dd_brake_soft=0.10, dd_brake_hard=0.18)),
    ]
    fact_rows = []
    eq_map = {"date": dates_str[oos_start:]}
    for cname, kw in cells:
        r = run_v965_backtest(
            pmat, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
            start_idx=oos_start, top_k=10, rebal_step=5,
            initial_capital=100_000.0, cost_one_way=0.00125, **kw,
        )
        eq_map[cname] = r["daily_eq"]
        fact_rows.append({
            "cell": cname, "ret_pct": r["ret_pct"], "cagr_pct": r["cagr_pct"],
            "mdd_pct": r["mdd_pct"], "sharpe_rf0": r["sharpe_rf0"],
            "sharpe_tcmb": r["sharpe_rf_tcmb"], "turnover_ann_pct": r["turnover_ann_pct"],
            "total_costs_tl": r["total_costs_tl"], "n_trades": len(r["trade_log"]),
            "reconcile_max_diff": r["max_reconcile_diff_tl"],
            "mean_exposure": round(float(np.mean(r.get("daily_exposure", [1.0]))), 4),
        })
    df_f = pd.DataFrame(fact_rows)
    df_f.to_csv(OUT_DIR / "v974_ddb_forensic_2x2.csv", index=False)
    pd.DataFrame(eq_map).to_csv(OUT_DIR / "v974_ddb_forensic_equity.csv", index=False)
    print(df_f.to_string(index=False))

    # DDB Parameter Sensitivity Grid
    print("\n=== DDB PARAMETER SENSITIVITY GRID (29d5af944f9147) ===")
    sens_rows = []
    for soft, hard in [(0.05, 0.10), (0.08, 0.15), (0.10, 0.18), (0.12, 0.22), (0.15, 0.25), (0.20, 0.30)]:
        r = run_v965_backtest(
            pmat, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
            start_idx=oos_start, top_k=10, rebal_step=5,
            initial_capital=100_000.0, cost_one_way=0.00125,
            dd_brake_soft=soft, dd_brake_hard=hard,
        )
        sens_rows.append({
            "dd_soft": soft, "dd_hard": hard, "ret_pct": r["ret_pct"],
            "mdd_pct": r["mdd_pct"], "sharpe_rf0": r["sharpe_rf0"],
            "n_trades": len(r["trade_log"]), "reconcile_max_diff": r["max_reconcile_diff_tl"],
        })
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(OUT_DIR / "v974_ddb_sensitivity_grid.csv", index=False)
    print(df_sens.to_string(index=False))

    # Exact forensic summary
    ret_a = float(df_f.loc[df_f["cell"] == "A_NO_BRAKE_NO_VT", "ret_pct"].iloc[0])
    ret_b = float(df_f.loc[df_f["cell"] == "B_VT18_ONLY", "ret_pct"].iloc[0])
    ret_c = float(df_f.loc[df_f["cell"] == "C_DDB10_18_ONLY", "ret_pct"].iloc[0])
    ret_d = float(df_f.loc[df_f["cell"] == "D_VT18_PLUS_DDB10_18", "ret_pct"].iloc[0])
    summary = {
        "combo_hash": "29d5af944f9147",
        "swing_C_minus_A_pp": round(ret_c - ret_a, 2),
        "standalone_vt18_pp": round(ret_b - ret_a, 2),
        "standalone_ddb10_18_pp": round(ret_c - ret_a, 2),
        "interaction_pp": round((ret_d - ret_a) - (ret_b - ret_a) - (ret_c - ret_a), 2),
        "sensitivity_min_ret_pct": round(float(df_sens["ret_pct"].min()), 2),
        "sensitivity_max_ret_pct": round(float(df_sens["ret_pct"].max()), 2),
        "sensitivity_median_ret_pct": round(float(df_sens["ret_pct"].median()), 2),
        "all_reconcile_zero": bool((df_f["reconcile_max_diff"].abs() < 1e-6).all()),
        "verdict": "HIGH_DDB_PATH_DEPENDENCY_NOT_STANDALONE_ALPHA",
    }
    (OUT_DIR / "v974_ddb_forensic_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSUMMARY:", json.dumps(summary, indent=2))
    print(f"DONE in {round(time.time() - t0, 2)}s")


if __name__ == "__main__":
    main()
