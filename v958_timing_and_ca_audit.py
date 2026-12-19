"""XTONY V9.5.8 — Timing Robustness, Distribution Audit & Corporate Action Impact.

Uses the strictly causal `v958_execution_engine.run_causal_execution` (ZERO same-day
H/L/C/V[t] look-ahead on opening orders!).
"""
from __future__ import annotations

import csv
import json
import math
import sqlite3
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from v89_research_engine import compute_signals_v89
from v90_research_engine import load_panel_v90
from v954_pit_alpha_reset import _compute_clean_extra_factors, _cs_zscore_nan_safe
from v955_clean_research import _compute_vol_n
from v956_rsi_and_forensic_research import _compute_rsi_period
from v958_execution_engine import run_causal_execution

warnings.filterwarnings("ignore", category=RuntimeWarning)


def main() -> None:
    t0 = time.time()
    repo = Path(__file__).resolve().parent
    out_dir = repo / "output" / "xtony" / "v958_ledgers"
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = load_panel_v90(repo / "data" / "market.sqlite")
    O_raw = np.asarray(panel["O_raw"], dtype=np.float64)
    H_raw = np.asarray(panel["H_raw"], dtype=np.float64)
    L_raw = np.asarray(panel["L_raw"], dtype=np.float64)
    C_raw = np.asarray(panel["C_raw"], dtype=np.float64)
    V_raw = np.asarray(panel["V_raw"], dtype=np.float64)
    C_adj = np.asarray(panel["C"], dtype=np.float64)
    raw_tv = np.asarray(panel["raw_turnover"], dtype=np.float64)
    q_ok = np.asarray(panel["quality_ok"], dtype=bool)
    bm_C = np.asarray(panel["bm_C"], dtype=np.float64)
    dates, syms = panel["dates"], panel["syms"]
    n_days, n_syms = C_raw.shape

    _, base_mats, _, _ = compute_signals_v89(panel)
    extra = _compute_clean_extra_factors(panel)
    lv30 = _compute_vol_n(C_adj, 30)
    rsi14 = _compute_rsi_period(C_raw, 14)

    z_lv20 = _cs_zscore_nan_safe(extra["LOW_VOL_20"])
    z_rs20 = _cs_zscore_nan_safe(extra["RS_20"])
    z_overext = _cs_zscore_nan_safe(base_mats["OVEREXT_FILTER"])
    z_lowatr = _cs_zscore_nan_safe(base_mats["LOW_ATR_PCT"])
    z_ema = _cs_zscore_nan_safe(base_mats["EMA20_GT_EMA50"])
    z_macd = _cs_zscore_nan_safe(base_mats["MACD_POS"])

    combo = ((z_overext + z_lowatr + z_ema + z_lv20) / 4.0).astype(np.float32)
    eq_w6 = ((z_lv20 + z_overext + z_lowatr + z_ema + z_macd + z_rs20) / 6.0).astype(np.float32)
    corr_pruned = (0.45 * z_lv20 + 0.30 * z_overext + 0.25 * z_ema).astype(np.float32)
    rs20_lv20 = (0.50 * z_rs20 + 0.50 * z_lv20).astype(np.float32)
    m_rsi80 = np.isfinite(rsi14) & (rsi14 < 80.0)

    regime_s = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    for t in range(60, n_days):
        ma60 = float(np.nanmean(bm_C[t - 59 : t + 1]))
        if ma60 > 0 and math.isfinite(bm_C[t]):
            d = bm_C[t] / ma60 - 1.0
            if d <= -0.03:
                regime_s[t] = (0.50 * z_lv20[t] + 0.30 * z_lowatr[t] + 0.20 * z_overext[t]).astype(np.float32)
            elif d >= 0.03:
                regime_s[t] = (0.35 * z_lv20[t] + 0.25 * z_overext[t] + 0.20 * z_ema[t] + 0.20 * z_rs20[t]).astype(np.float32)
            else:
                regime_s[t] = combo[t]

    start_t = next(i for i, d in enumerate(dates) if d >= "2022-11-01")
    bm_ret = round(float(bm_C[-1] / bm_C[start_t] - 1.0) * 100.0, 2)

    finalists = [
        ("COMBO_TOP3_PLUS_LOWVOL", combo, None),
        ("COMBO_TOP3_PLUS_LOWVOL_RSI80", combo, m_rsi80),
        ("REGIME_ADAPTIVE_V956", regime_s, None),
        ("EQUAL_WEIGHT_6", eq_w6, None),
        ("CORR_PRUNED_3", corr_pruned, None),
        ("RS20_PLUS_LOWVOL20", rs20_lv20, None),
        ("LOW_VOL_20", extra["LOW_VOL_20"], None),
        ("LOW_VOL_30", lv30, None),
    ]

    timing_rows: list[dict[str, Any]] = []
    ca_rows: list[dict[str, Any]] = []

    print(f"=== V9.5.8 STRICTLY CAUSAL OPEN-AUCTION AUDIT (BIST100 PRICE={bm_ret:+.2f}%) ===")
    for nm, sm, em in finalists:
        # 1. Baseline ROLLING H20 + save full daily ledger
        base_res = run_causal_execution(
            dates, syms, O_raw, H_raw, L_raw, C_raw, V_raw, raw_tv, q_ok, sm,
            start_t, top_k=5, holding_days=20, min_adv=5_000_000.0, cost_bps=20.0, slippage_bps=5.0,
            participation_cap=0.05, rebalance_mode="ROLLING", extra_mask=em,
            ledger_csv=out_dir / f"{nm}_v958_ledger.csv",
        )
        # 2. Phase distribution (PHASE_SYNC offsets 0..5 at H=20)
        phase_rets = []
        for ph in range(6):
            rp = run_causal_execution(
                dates, syms, O_raw, H_raw, L_raw, C_raw, V_raw, raw_tv, q_ok, sm,
                start_t, top_k=5, holding_days=20, min_adv=5_000_000.0, cost_bps=20.0, slippage_bps=5.0,
                participation_cap=0.05, rebalance_mode="PHASE_SYNC", phase_offset=ph, extra_mask=em,
            )
            phase_rets.append(rp["total_return_pct"])

        # 3. Holding-day sweep (1,2,3,5,7,10,15,19,20,21,25,30)
        h_rets = {}
        for h in (1, 2, 3, 5, 7, 10, 15, 19, 20, 21, 25, 30):
            rh = run_causal_execution(
                dates, syms, O_raw, H_raw, L_raw, C_raw, V_raw, raw_tv, q_ok, sm,
                start_t, top_k=5, holding_days=h, min_adv=5_000_000.0, cost_bps=20.0, slippage_bps=5.0,
                participation_cap=0.05, rebalance_mode="ROLLING", extra_mask=em,
            )
            h_rets[f"H{h}"] = rh["total_return_pct"]

        # 4. Entry delay (1, 2, 3 sessions)
        d_rets = {}
        for dl in (1, 2, 3):
            rd = run_causal_execution(
                dates, syms, O_raw, H_raw, L_raw, C_raw, V_raw, raw_tv, q_ok, sm,
                start_t, top_k=5, holding_days=20, min_adv=5_000_000.0, cost_bps=20.0, slippage_bps=5.0,
                participation_cap=0.05, rebalance_mode="ROLLING", entry_delay_days=dl, extra_mask=em,
            )
            d_rets[f"delay{dl}"] = rd["total_return_pct"]

        # 5. Institutional liquidity/cost check (ADV 50M & 100M @ 50 bps)
        r50 = run_causal_execution(
            dates, syms, O_raw, H_raw, L_raw, C_raw, V_raw, raw_tv, q_ok, sm,
            start_t, top_k=5, holding_days=20, min_adv=50_000_000.0, cost_bps=50.0, slippage_bps=10.0,
            participation_cap=0.05, rebalance_mode="ROLLING", extra_mask=em,
        )
        r100 = run_causal_execution(
            dates, syms, O_raw, H_raw, L_raw, C_raw, V_raw, raw_tv, q_ok, sm,
            start_t, top_k=5, holding_days=20, min_adv=100_000_000.0, cost_bps=100.0, slippage_bps=10.0,
            participation_cap=0.05, rebalance_mode="ROLLING", extra_mask=em,
        )

        # Row summary
        p_min, p_med, p_max, p_std = float(np.min(phase_rets)), float(np.median(phase_rets)), float(np.max(phase_rets)), float(np.std(phase_rets))
        row = {
            "model": nm,
            "bist100_price_pct": bm_ret,
            "rolling_h20_ret_pct": base_res["total_return_pct"],
            "rolling_h20_sharpe": base_res["sharpe"],
            "rolling_h20_mdd_pct": base_res["max_drawdown_pct"],
            "phase_min_pct": round(p_min, 2),
            "phase_median_pct": round(p_med, 2),
            "phase_max_pct": round(p_max, 2),
            "phase_std_pct": round(p_std, 2),
            "adv50m_50bps_pct": r50["total_return_pct"],
            "adv100m_100bps_pct": r100["total_return_pct"],
            **d_rets,
            **h_rets,
        }
        timing_rows.append(row)
        ca_rows.append({
            "model": nm,
            "n_trades": base_res["n_trades"],
            "blocked_buys": base_res["blocked_buys"],
            "carried_sells": base_res["carried_sells"],
            "partial_fills": base_res["partial_fills"],
            "ca_applied_count": base_res["ca_applied_count"],
            "uncertain_ca_events": base_res["uncertain_ca_events"],
            "neg_cash_violations": base_res["neg_cash_violations"],
        })
        print(
            f"  {nm:28s} roll={base_res['total_return_pct']:+7.1f}% sh={base_res['sharpe']:5.3f} mdd={base_res['max_drawdown_pct']:6.1f}% | "
            f"phase=[{p_min:+6.1f}% .. {p_med:+6.1f}% .. {p_max:+6.1f}%] | ADV50M={r50['total_return_pct']:+6.1f}% | "
            f"blkB={base_res['blocked_buys']} carS={base_res['carried_sells']} uncCA={base_res['uncertain_ca_events']}"
        )

    for tgt in (repo / "V958_TIMING_ROBUSTNESS.csv", out_dir / "V958_TIMING_ROBUSTNESS.csv"):
        with tgt.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(timing_rows[0].keys()))
            w.writeheader()
            w.writerows(timing_rows)
    for tgt in (repo / "V958_CORPORATE_ACTION_AUDIT.csv", out_dir / "V958_CORPORATE_ACTION_AUDIT.csv"):
        with tgt.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ca_rows[0].keys()))
            w.writeheader()
            w.writerows(ca_rows)

    # Mark V9.5.6 & V9.5.7 unrobust headline returns as INVALIDATED (never deleted!)
    reg_db = repo / "data" / "experiment_registry.sqlite"
    con = sqlite3.connect(str(reg_db))
    now_utc = datetime.now(timezone.utc).isoformat()
    try:
        con.execute("""
            CREATE TABLE IF NOT EXISTS audit_invalidations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                version TEXT,
                created_utc TEXT,
                status TEXT,
                reason TEXT
            )
        """)
        for ver, rsn in (
            ("V9.5.6", "Extreme 1-day rebalance phase luck (+2156% EQUAL_WEIGHT_6 / +1586% REGIME_ADAPTIVE) + close[t] IC target bug."),
            ("V9.5.7", "v957_forensic_deep_audit.py checked same-day H/L/C/V[t] on opening orders; replaced by strictly causal V9.5.8 engine."),
        ):
            con.execute("INSERT INTO audit_invalidations (version, created_utc, status, reason) VALUES (?,?,?,?)", (ver, now_utc, "INVALIDATED", rsn))
        con.commit()
    finally:
        con.close()

    print(f"[V9.5.8 TIMING+CA] done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
