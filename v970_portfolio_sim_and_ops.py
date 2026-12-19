"""XTONY QUANT MAX V9.7.0 — Real Event-Driven Portfolio Simulation, Cost/Capital Sensitivity,
Isolated Synthetic Settlement Engine & Continuous Learning Hypothesis→Experiment Link."""
from __future__ import annotations

import json
import sqlite3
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
from v969_full_coverage_and_exec import compute_dynamic_weighted_score
from v970_daily_divergence_and_indicators import compute_extra_indicators

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _build_score_matrix(
    feats: dict[str, np.ndarray],
    names: list[str],
    signs: dict[str, float],
    liq_mask: np.ndarray,
    T: int,
    N: int,
    start_idx: int,
) -> np.ndarray:
    preds = np.full((T, N), np.nan, dtype=np.float64)
    w = {fn: 1.0 / len(names) for fn in names}
    for t in range(start_idx, T):
        s_ok, sc, _ = compute_dynamic_weighted_score(feats, names, signs, w, liq_mask, t, min_factors=min(3, len(names)))
        preds[t, s_ok] = sc
    return preds


def run_synthetic_settlement_test(db_path: Path) -> dict[str, Any]:
    """Isolated SYNTHETIC_TEST end-to-end settlement + portfolio update + idempotency proof.

    NEVER mixes with TRUE_FORWARD production DBs.
    """
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(str(db_path))
    try:
        con.executescript("""
            CREATE TABLE predictions (
                pred_id TEXT PRIMARY KEY,
                mode TEXT NOT NULL,
                symbol TEXT NOT NULL,
                signal_date TEXT NOT NULL,
                horizon_d INTEGER NOT NULL,
                predicted_score REAL NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE bars (
                symbol TEXT NOT NULL,
                bar_date TEXT NOT NULL,
                open REAL NOT NULL,
                close REAL NOT NULL,
                PRIMARY KEY (symbol, bar_date)
            );
            CREATE TABLE settlements (
                pred_id TEXT PRIMARY KEY,
                entry_price REAL NOT NULL,
                exit_price REAL NOT NULL,
                bm_entry REAL NOT NULL,
                bm_exit REAL NOT NULL,
                gross_ret REAL NOT NULL,
                net_ret REAL NOT NULL,
                excess_ret REAL NOT NULL,
                abs_pos INTEGER NOT NULL,
                beat_bm INTEGER NOT NULL,
                joint_ok INTEGER NOT NULL,
                mode TEXT NOT NULL
            );
            CREATE TABLE portfolio_ledger (
                pred_id TEXT PRIMARY KEY,
                pnl_tl REAL NOT NULL,
                equity_after REAL NOT NULL
            );
        """)
        # 1. Insert 2 immutable SYNTHETIC_TEST predictions on 2026-12-17
        con.executemany(
            "INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("SYN_001", "SYNTHETIC_TEST", "THYAO.IS", "2026-12-17", 1, 0.72, "PENDING_FUTURE_BARS"),
                ("SYN_002", "SYNTHETIC_TEST", "GARAN.IS", "2026-12-17", 1, 0.65, "PENDING_FUTURE_BARS"),
            ],
        )
        # 2. Append synthetic next-session bars (2026-12-18)
        con.executemany(
            "INSERT INTO bars VALUES (?, ?, ?, ?)",
            [
                ("THYAO.IS", "2026-12-18", 300.0, 306.0),   # +2.00%
                ("GARAN.IS", "2026-12-18", 120.0, 118.8),   # -1.00%
                ("XU100.IS", "2026-12-18", 10000.0, 9950.0), # -0.50%
            ],
        )
        con.commit()

        def settle_once(cost_rt: float = 0.0025, alloc_tl: float = 50_000.0) -> int:
            pending = con.execute("SELECT pred_id, symbol, mode FROM predictions WHERE status='PENDING_FUTURE_BARS'").fetchall()
            bm = con.execute("SELECT open, close FROM bars WHERE symbol='XU100.IS' AND bar_date='2026-12-18'").fetchone()
            if not bm:
                return 0
            bm_ret = bm[1] / bm[0] - 1.0
            last_eq_row = con.execute("SELECT equity_after FROM portfolio_ledger ORDER BY rowid DESC LIMIT 1").fetchone()
            eq = float(last_eq_row[0]) if last_eq_row else 100_000.0
            inserted = 0
            for pid, sym, mode in pending:
                b = con.execute("SELECT open, close FROM bars WHERE symbol=? AND bar_date='2026-12-18'", (sym,)).fetchone()
                if not b:
                    continue
                if con.execute("SELECT 1 FROM settlements WHERE pred_id=?", (pid,)).fetchone():
                    continue
                gr = b[1] / b[0] - 1.0
                nr = gr - cost_rt
                ex = gr - bm_ret
                con.execute(
                    "INSERT INTO settlements VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (pid, b[0], b[1], bm[0], bm[1], round(gr, 6), round(nr, 6), round(ex, 6),
                     int(gr > 0), int(gr > bm_ret), int(gr > 0 and gr > bm_ret), mode),
                )
                pnl = alloc_tl * nr
                eq += pnl
                con.execute("INSERT INTO portfolio_ledger VALUES (?, ?, ?)", (pid, round(pnl, 2), round(eq, 2)))
                con.execute("UPDATE predictions SET status='SETTLED_SYNTHETIC' WHERE pred_id=?", (pid,))
                inserted += 1
            con.commit()
            return inserted

        run1 = settle_once()
        run2 = settle_once()  # idempotency test!
        n_set = int(con.execute("SELECT COUNT(*) FROM settlements").fetchone()[0])
        n_led = int(con.execute("SELECT COUNT(*) FROM portfolio_ledger").fetchone()[0])
        final_eq = float(con.execute("SELECT equity_after FROM portfolio_ledger ORDER BY rowid DESC LIMIT 1").fetchone()[0])
        return {
            "mode": "SYNTHETIC_TEST_ISOLATED_DB",
            "db_file": "data/v970_synthetic_settlement_test.sqlite",
            "run1_settled": run1,
            "run2_settled_idempotent": run2,
            "total_settlements": n_set,
            "total_ledger_rows": n_led,
            "final_equity_tl": round(final_eq, 2),
            "never_mixed_with_true_forward": True,
        }
    finally:
        con.close()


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

    start_idx = int(np.searchsorted(dates_idx, pd.Timestamp("2025-01-02")))
    val_days_5 = [int(t) for t in np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2024-12-01")))[0] if t + 5 < T]
    lbl5 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=5)

    def val_sign(fn: str) -> float:
        ics = []
        for t in val_days_5:
            m = liq_mask[t] & np.isfinite(all_feats[fn][t]) & np.isfinite(lbl5["excess"][t])
            if np.sum(m) >= 30:
                c = spearmanr(all_feats[fn][t, m], lbl5["excess"][t, m]).statistic
                if np.isfinite(c):
                    ics.append(float(c))
        return 1.0 if (np.mean(ics) if ics else 0.0) >= 0 else -1.0

    clean_10 = ["vol_20d", "vol_63d", "down_day_vol_accum_21d", "downside_vol_63d", "vol_compression",
                "mom_5d", "amihud_liq_20d", "dist_high_63d", "trend_efficiency_21d", "rev_5d_vs_63d"]
    ablated_7 = ["vol_20d", "down_day_vol_accum_21d", "vol_compression", "mom_5d",
                 "amihud_liq_20d", "trend_efficiency_21d", "rev_5d_vs_63d"]
    enhanced_9 = ablated_7 + ["vol_z_20d", "cmf_20d"]
    all_needed = sorted(set(clean_10 + enhanced_9))
    signs = {fn: val_sign(fn) for fn in all_needed}

    p_clean10 = _build_score_matrix(all_feats, clean_10, signs, liq_mask, T, N, start_idx)
    p_abl7 = _build_score_matrix(all_feats, ablated_7, signs, liq_mask, T, N, start_idx)
    p_enh9 = _build_score_matrix(all_feats, enhanced_9, signs, liq_mask, T, N, start_idx)
    p_lv20 = _build_score_matrix(all_feats, ["vol_20d"], signs, liq_mask, T, N, start_idx)

    # 1. Real Event-Driven Portfolio Backtests (run_v965_backtest)
    print("=== 1. REAL EVENT-DRIVEN PORTFOLIO SIMULATIONS (V9.6.5 ENGINE, 100K TL, 25 bps RT) ===")
    strats = [
        ("EQUAL_10F_CLEAN_10", p_clean10, dict(vol_target_ann=None, dd_brake_soft=None, dd_brake_hard=None)),
        ("ABLATED_7F_CORE", p_abl7, dict(vol_target_ann=None, dd_brake_soft=None, dd_brake_hard=None)),
        ("ENHANCED_9F_WITH_VOLZ_CMF", p_enh9, dict(vol_target_ann=None, dd_brake_soft=None, dd_brake_hard=None)),
        ("LOW_VOL_20D_ONLY", p_lv20, dict(vol_target_ann=None, dd_brake_soft=None, dd_brake_hard=None)),
        ("ENHANCED_9F_VOLTARGET_15", p_enh9, dict(vol_target_ann=0.15, dd_brake_soft=None, dd_brake_hard=None)),
        ("ENHANCED_9F_DDBRAKE_10_18", p_enh9, dict(vol_target_ann=0.18, dd_brake_soft=0.10, dd_brake_hard=0.18)),
    ]
    eq_df = pd.DataFrame({"date": dates_str[start_idx:]})
    port_rows = []
    for sname, pmat, kwargs in strats:
        res = run_v965_backtest(
            pmat, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
            start_idx=start_idx, top_k=10, rebal_step=5,
            initial_capital=100_000.0, cost_one_way=0.00125, **kwargs,
        )
        eq_df[sname] = res["daily_eq"]
        port_rows.append({
            "strategy": sname,
            "net_return_pct": res["ret_pct"],
            "bm_ret_pct": res["bm_ret_pct"],
            "cagr_pct": res["cagr_pct"],
            "sharpe_rf0": res["sharpe_rf0"],
            "sharpe_rf_tcmb": res["sharpe_rf_tcmb"],
            "sortino": res["sortino_std"],
            "mdd_pct": res["mdd_pct"],
            "down_beat_pct": res["down_beat_pct"],
            "down_pos_pct": res["down_pos_pct"],
            "n_trades": len(res["trade_log"]),
            "total_cost_tl": res["total_costs_tl"],
            "avg_exposure_pct": res["actual_exp_pct"],
            "partial_fills": res["partial_fills"],
            "reconcile_max_diff_tl": res["max_reconcile_diff_tl"],
        })
    eq_df.to_csv(OUT_DIR / "v970_equity_curves.csv", index=False)
    df_port = pd.DataFrame(port_rows)
    df_port.to_csv(OUT_DIR / "v970_portfolio_summary.csv", index=False)
    print(df_port.to_string(index=False))

    # 2. Real Trade-Ledger Capital × Cost Sensitivity (100K, 1M, 5M TL × 10..150 bps RT)
    print("\n=== 2. REAL TRADE-LEDGER CAPITAL × COST SENSITIVITY (EQUAL_10F_CLEAN_10) ===")
    sens_rows = []
    for cap in [100_000.0, 1_000_000.0, 5_000_000.0]:
        for bps in [10, 25, 50, 75, 100, 150]:
            res = run_v965_backtest(
                p_clean10, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
                start_idx=start_idx, top_k=10, rebal_step=5,
                initial_capital=cap, cost_one_way=(bps / 2.0) / 10000.0,
                impact_coef=0.05 if cap >= 1_000_000.0 else 0.0,
            )
            sens_rows.append({
                "capital_tl": int(cap),
                "round_trip_bps": bps,
                "net_return_pct": res["ret_pct"],
                "sharpe_rf0": res["sharpe_rf0"],
                "mdd_pct": res["mdd_pct"],
                "total_cost_tl": res["total_costs_tl"],
                "n_trades": len(res["trade_log"]),
            })
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(OUT_DIR / "v970_capital_cost_sensitivity.csv", index=False)
    print(df_sens[df_sens["capital_tl"] == 100_000].to_string(index=False))

    # 3. Continuous Learning Hypothesis→Experiment Validation (2 real hypotheses tested!)
    print("\n=== 3. CONTINUOUS LEARNING HYPOTHESIS → EXPERIMENT ===")
    by_name = {r["strategy"]: r for r in port_rows}
    cl = {
        "hypotheses_tested": [
            {
                "id": "H_V970_01_DROP_REDUNDANT_VOL63_DDVOL_DISTH",
                "source_finding": "Single-factor ablation showed dropping vol_63d (+0.0618), downside_vol_63d (+0.0839), dist_high_63d (+0.0390) improved 5d ICIR.",
                "baseline_strategy": "EQUAL_10F_CLEAN_10",
                "experiment_strategy": "ABLATED_7F_CORE",
                "baseline_net_return_pct": by_name["EQUAL_10F_CLEAN_10"]["net_return_pct"],
                "experiment_net_return_pct": by_name["ABLATED_7F_CORE"]["net_return_pct"],
                "baseline_sharpe_rf0": by_name["EQUAL_10F_CLEAN_10"]["sharpe_rf0"],
                "experiment_sharpe_rf0": by_name["ABLATED_7F_CORE"]["sharpe_rf0"],
                "decision": "ACCEPT_FOR_CHALLENGER" if by_name["ABLATED_7F_CORE"]["sharpe_rf0"] > by_name["EQUAL_10F_CLEAN_10"]["sharpe_rf0"] else "REJECT",
            },
            {
                "id": "H_V970_02_ADD_VOLZ20_CMF20",
                "source_finding": "Expanded 28-indicator scan found vol_z_20d (#1 1d ICIR=-0.6708) and cmf_20d (#3 1d ICIR=+0.4666).",
                "baseline_strategy": "ABLATED_7F_CORE",
                "experiment_strategy": "ENHANCED_9F_WITH_VOLZ_CMF",
                "baseline_net_return_pct": by_name["ABLATED_7F_CORE"]["net_return_pct"],
                "experiment_net_return_pct": by_name["ENHANCED_9F_WITH_VOLZ_CMF"]["net_return_pct"],
                "baseline_sharpe_rf0": by_name["ABLATED_7F_CORE"]["sharpe_rf0"],
                "experiment_sharpe_rf0": by_name["ENHANCED_9F_WITH_VOLZ_CMF"]["sharpe_rf0"],
                "decision": "ACCEPT_FOR_CHALLENGER" if by_name["ENHANCED_9F_WITH_VOLZ_CMF"]["sharpe_rf0"] > by_name["ABLATED_7F_CORE"]["sharpe_rf0"] else "REJECT",
            },
        ],
        "champion_promoted": 0,
    }
    (OUT_DIR / "v970_continuous_learning.json").write_text(json.dumps(cl, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(cl["hypotheses_tested"], indent=2))

    # 4. Isolated Synthetic Settlement Test + Real Market Latest Bar Audit
    syn = run_synthetic_settlement_test(DATA_DIR / "v970_synthetic_settlement_test.sqlite")
    con_m = sqlite3.connect(f"file:{DATA_DIR / 'market.sqlite'}?mode=ro", uri=True)
    max_bar_date = con_m.execute("SELECT MAX(day) FROM bars").fetchone()[0]
    con_m.close()

    res_all = {
        "version": "V9.7.0",
        "elapsed_sec": round(time.time() - t0, 2),
        "v969_cost_stat_classification": "COST_ADJUSTED_SIGNAL_STATISTIC (NOT event-driven backtest)",
        "real_market_latest_bar_date": str(max_bar_date),
        "real_settlements_possible_without_new_bars": 0,
        "champion_promoted": 0,
        "synthetic_settlement_proof": syn,
        "portfolio_results": port_rows,
        "continuous_learning": cl,
    }
    (OUT_DIR / "v970_portfolio_results.json").write_text(json.dumps(res_all, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSYNTHETIC SETTLEMENT PROOF:", syn)
    print(f"REAL MARKET LATEST BAR: {max_bar_date} (0 real settlements possible locally)")
    print(f"DONE in {res_all['elapsed_sec']}s")


if __name__ == "__main__":
    main()
