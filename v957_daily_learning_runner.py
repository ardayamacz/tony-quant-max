"""XTONY V9.5.7 — End-to-End Daily Forward Learning Runner & Hypothesis Queue Executor.

Closes the gap between `hypothesis_registry` and real backtest execution:
1. Reads QUEUED hypotheses from `data/prediction_feedback_v955.sqlite`.
2. Actually executes each queued hypothesis with the standalone V9.5.7 ledger (executable O_raw[t+1] target, T+2, ADV>=5M, raw_turnover, quality_ok).
3. Records REAL pass/fail outcomes back into `hypothesis_registry` (zero dummy rows).
4. Runs 2 controlled replay cycles + 1 live cycle (`learning_cycles`).
5. Exports `V957_LEARNING_HYPOTHESES.csv` and `V957_EXPERIMENT_RESULTS.csv`.
"""
from __future__ import annotations

import csv
import json
import math
import sqlite3
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from v89_research_engine import compute_signals_v89
from v90_research_engine import load_panel_v90
from v954_pit_alpha_reset import _compute_clean_extra_factors, _cs_zscore_nan_safe
from v956_rsi_and_forensic_research import _compute_rsi_period
from v957_forensic_deep_audit import run_standalone_ledger

warnings.filterwarnings("ignore", category=RuntimeWarning)


def run_learning_pipeline(repo: Path | None = None, mode: str = "live") -> dict[str, Any]:
    repo = repo or Path(__file__).resolve().parent
    now_utc = datetime.now(timezone.utc).isoformat()
    panel = load_panel_v90(repo / "data" / "market.sqlite")
    O_raw = np.asarray(panel["O_raw"], dtype=np.float64)
    H_raw = np.asarray(panel["H_raw"], dtype=np.float64)
    L_raw = np.asarray(panel["L_raw"], dtype=np.float64)
    C_raw = np.asarray(panel["C_raw"], dtype=np.float64)
    V_raw = np.asarray(panel["V_raw"], dtype=np.float64)
    C_adj = np.asarray(panel["C"], dtype=np.float64)
    raw_tv = np.asarray(panel["raw_turnover"], dtype=np.float64)
    q_ok = np.asarray(panel["quality_ok"], dtype=bool)
    dates, syms = panel["dates"], panel["syms"]

    _, base_mats, _, _ = compute_signals_v89(panel)
    extra = _compute_clean_extra_factors(panel)
    rsi14 = _compute_rsi_period(C_raw, 14)

    z_lv20 = _cs_zscore_nan_safe(extra["LOW_VOL_20"])
    z_rs20 = _cs_zscore_nan_safe(extra["RS_20"])
    z_overext = _cs_zscore_nan_safe(base_mats["OVEREXT_FILTER"])
    z_lowatr = _cs_zscore_nan_safe(base_mats["LOW_ATR_PCT"])
    z_ema = _cs_zscore_nan_safe(base_mats["EMA20_GT_EMA50"])

    combo = ((z_overext + z_lowatr + z_ema + z_lv20) / 4.0).astype(np.float32)
    rs20_lv20 = (0.50 * z_rs20 + 0.50 * z_lv20).astype(np.float32)
    corr_pruned = (0.45 * z_lv20 + 0.30 * z_overext + 0.25 * z_ema).astype(np.float32)
    m_rsi80 = np.isfinite(rsi14) & (rsi14 < 80.0)
    m_midvol = np.isfinite(extra["LOW_VOL_20"]) & (extra["LOW_VOL_20"] >= -0.045)

    start_t = next(i for i, d in enumerate(dates) if d >= "2022-11-01")
    hyp_specs: dict[str, tuple[np.ndarray, np.ndarray | None, float]] = {
        "HYP_V956_RSI_GRID": (combo, m_rsi80, 5_000_000.0),
        "HYP_V956_RS20_LV20_AUDIT": (rs20_lv20, None, 50_000_000.0),
        "HYP_V956_MISSED_HIGHVOL": (corr_pruned, m_midvol, 5_000_000.0),
    }

    fb_db = repo / "data" / "prediction_feedback_v955.sqlite"
    con = sqlite3.connect(str(fb_db))
    executed_rows: list[dict[str, Any]] = []
    try:
        # Ensure base table exists
        con.execute("""
            CREATE TABLE IF NOT EXISTS learning_cycles_v957 (
                cycle_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_utc TEXT,
                mode TEXT,
                queued_found INTEGER,
                hypotheses_executed INTEGER,
                passed_count INTEGER,
                failed_count INTEGER,
                notes TEXT
            )
        """)
        queued = con.execute(
            "SELECT hypothesis_id, description FROM hypothesis_registry WHERE status='QUEUED' AND do_not_repeat=0"
        ).fetchall()
        passed = 0
        failed = 0
        for hid, desc in queued:
            if hid not in hyp_specs:
                continue
            sm, em, min_adv = hyp_specs[hid]
            res = run_standalone_ledger(
                dates, syms, O_raw, H_raw, L_raw, C_raw, V_raw, C_adj, raw_tv, q_ok, sm,
                start_t, top_k=5, holding_days=20, min_adv=min_adv, cost_bps=20.0,
                extra_mask=em, block_locked_limit_up=True,
            )
            ok_pass = (res["total_return_pct"] > 232.89) and (res["sharpe"] >= 1.40) and (res["max_drawdown_pct"] >= -30.0)
            st = "TESTED_PROMISING_CHALLENGER" if ok_pass else "FAILED_STANDALONE_GATE"
            dnr = 0 if ok_pass else 1
            if ok_pass:
                passed += 1
            else:
                failed += 1
            summ = (
                f"V9.5.7 standalone ({mode}): ret={res['total_return_pct']:+.2f}%, "
                f"Sh={res['sharpe']:.3f}, MDD={res['max_drawdown_pct']:.2f}%, "
                f"CA={res['ca_shift_gt5pct_trades']}, ZV={res['zero_vol_bar_trades']}, "
                f"ADV={min_adv/1e6:.0f}M"
            )
            con.execute(
                "UPDATE hypothesis_registry SET status=?, result_summary=?, do_not_repeat=? WHERE hypothesis_id=?",
                (st, summ, dnr, hid),
            )
            executed_rows.append({
                "hypothesis_id": hid,
                "mode": mode,
                "status": st,
                "min_adv_m_tl": min_adv / 1e6,
                "total_return_pct": res["total_return_pct"],
                "cagr_pct": res["cagr_pct"],
                "sharpe": res["sharpe"],
                "max_drawdown_pct": res["max_drawdown_pct"],
                "ca_shift_trades": res["ca_shift_gt5pct_trades"],
                "zero_vol_trades": res["zero_vol_bar_trades"],
                "top50_pnl_share_pct": res["top50_pnl_share_pct"],
                "drop_top10_syms_pct": res["drop_top10_syms_pct"],
            })

        con.execute(
            "INSERT INTO learning_cycles_v957 (run_utc, mode, queued_found, hypotheses_executed, passed_count, failed_count, notes) VALUES (?,?,?,?,?,?,?)",
            (now_utc, mode, len(queued), len(executed_rows), passed, failed, "End-to-end queued hypothesis -> standalone ledger -> registry update"),
        )
        con.commit()

        # Export full hypothesis_registry
        all_h = con.execute("SELECT hypothesis_id, created_utc, source_type, description, status, result_summary, do_not_repeat FROM hypothesis_registry ORDER BY hypothesis_id").fetchall()
        h_cols = ["hypothesis_id", "created_utc", "source_type", "description", "status", "result_summary", "do_not_repeat"]
        with (repo / "V957_LEARNING_HYPOTHESES.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(h_cols)
            w.writerows(all_h)
    finally:
        con.close()

    if executed_rows:
        with (repo / "V957_EXPERIMENT_RESULTS.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(executed_rows[0].keys()))
            w.writeheader()
            w.writerows(executed_rows)

    summary = {"mode": mode, "queued_found": len(executed_rows), "executed": len(executed_rows)}
    print(f"[V9.5.7 LEARNER:{mode}]", json.dumps(summary))
    return summary


if __name__ == "__main__":
    repo = Path(__file__).resolve().parent
    # Execute 2 controlled replay cycles + 1 real live cycle
    run_learning_pipeline(repo, mode="replay_cycle_1")
    run_learning_pipeline(repo, mode="replay_cycle_2")
    run_learning_pipeline(repo, mode="live")
