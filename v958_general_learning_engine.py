"""XTONY V9.5.8 — General-Purpose Declarative Learning Engine & 20-Cutoff Historical Replay.

Zero hardcoded `hyp_specs`! Every hypothesis is a machine-readable JSON specification:
  {"factor_weights": {...}, "rsi_max": float|None, "min_adv": float, "holding_days": int, "top_k": int, "cost_bps": float}

Invalid/unknown specs are explicitly logged as `INVALID_SPEC` (never silently skipped).
Runs across 20 distinct historical information cutoffs (`<= cutoff` train -> forward OOS window).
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
from scipy.stats import spearmanr

from v89_research_engine import compute_signals_v89
from v90_research_engine import load_panel_v90
from v954_pit_alpha_reset import _compute_clean_extra_factors, _cs_zscore_nan_safe
from v956_rsi_and_forensic_research import _compute_rsi_period
from v958_execution_engine import run_causal_execution

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="An input array is constant")


def execute_declarative_hypothesis(
    spec: dict[str, Any],
    factor_bank: dict[str, np.ndarray],
    rsi14: np.ndarray,
    dates: list[str],
    syms: list[str],
    O_raw: np.ndarray,
    H_raw: np.ndarray,
    L_raw: np.ndarray,
    C_raw: np.ndarray,
    V_raw: np.ndarray,
    raw_tv: np.ndarray,
    q_ok: np.ndarray,
    eval_start_t: int,
    eval_end_t: int,
) -> dict[str, Any]:
    """Validate and execute ANY JSON hypothesis spec on strictly causal V9.5.8 engine."""
    fw = spec.get("factor_weights")
    if not isinstance(fw, dict) or not fw:
        return {"status": "INVALID_SPEC", "error": "factor_weights must be a non-empty dict"}
    unknown = [k for k in fw if k not in factor_bank]
    if unknown:
        return {"status": "INVALID_SPEC", "error": f"Unknown factor(s): {unknown}"}

    # Blend weights dynamically (preserving real NaN!)
    n_days, n_syms = C_raw.shape
    w_sum = sum(abs(float(v)) for v in fw.values())
    if w_sum <= 1e-12:
        return {"status": "INVALID_SPEC", "error": "Zero total weight"}
    score = np.zeros((n_days, n_syms), dtype=np.float32)
    for k, w in fw.items():
        score += (float(w) / w_sum) * factor_bank[k]

    rsi_max = spec.get("rsi_max")
    emask = (np.isfinite(rsi14) & (rsi14 < float(rsi_max))) if rsi_max is not None else None

    end_idx = min(eval_end_t, n_days)
    res = run_causal_execution(
        dates[:end_idx], syms,
        O_raw[:end_idx], H_raw[:end_idx], L_raw[:end_idx], C_raw[:end_idx], V_raw[:end_idx],
        raw_tv[:end_idx], q_ok[:end_idx], score[:end_idx],
        start_t=eval_start_t,
        top_k=int(spec.get("top_k", 5)),
        holding_days=int(spec.get("holding_days", 20)),
        min_adv=float(spec.get("min_adv", 5_000_000.0)),
        cost_bps=float(spec.get("cost_bps", 20.0)),
        slippage_bps=5.0,
        participation_cap=0.05,
        rebalance_mode="ROLLING",
        extra_mask=emask[:end_idx] if emask is not None else None,
    )
    return {
        "status": "EXECUTED",
        "total_return_pct": res["total_return_pct"],
        "sharpe": res["sharpe"],
        "max_drawdown_pct": res["max_drawdown_pct"],
        "n_trades": res["n_trades"],
        "blocked_buys": res["blocked_buys"],
        "carried_sells": res["carried_sells"],
    }


def main() -> None:
    t0 = time.time()
    repo = Path(__file__).resolve().parent
    now_utc = datetime.now(timezone.utc).isoformat()
    panel = load_panel_v90(repo / "data" / "market.sqlite")
    O_raw = np.asarray(panel["O_raw"], dtype=np.float64)
    H_raw = np.asarray(panel["H_raw"], dtype=np.float64)
    L_raw = np.asarray(panel["L_raw"], dtype=np.float64)
    C_raw = np.asarray(panel["C_raw"], dtype=np.float64)
    V_raw = np.asarray(panel["V_raw"], dtype=np.float64)
    raw_tv = np.asarray(panel["raw_turnover"], dtype=np.float64)
    q_ok = np.asarray(panel["quality_ok"], dtype=bool)
    bm_C = np.asarray(panel["bm_C"], dtype=np.float64)
    dates, syms = panel["dates"], panel["syms"]
    n_days = len(dates)

    _, base_mats, _, _ = compute_signals_v89(panel)
    extra = _compute_clean_extra_factors(panel)
    rsi14 = _compute_rsi_period(C_raw, 14)

    factor_bank = {
        "LOW_VOL_20": _cs_zscore_nan_safe(extra["LOW_VOL_20"]),
        "RS_20": _cs_zscore_nan_safe(extra["RS_20"]),
        "MOM_20": _cs_zscore_nan_safe(extra["MOM_20"]),
        "OVEREXT_FILTER": _cs_zscore_nan_safe(base_mats["OVEREXT_FILTER"]),
        "LOW_ATR_PCT": _cs_zscore_nan_safe(base_mats["LOW_ATR_PCT"]),
        "EMA20_GT_EMA50": _cs_zscore_nan_safe(base_mats["EMA20_GT_EMA50"]),
        "MACD_POS": _cs_zscore_nan_safe(base_mats["MACD_POS"]),
    }
    f_names = list(factor_bank.keys())

    # 20 distinct historical information cutoffs (spaced across 2023-03 .. 2026-06)
    c_start = next(i for i, d in enumerate(dates) if d >= "2023-03-01")
    c_end = next(i for i, d in enumerate(dates) if d >= "2026-06-01")
    cutoffs = np.linspace(c_start, c_end, 20, dtype=int).tolist()

    hyp_rows: list[dict[str, Any]] = []
    # Also test 1 intentionally invalid spec to prove we NEVER silently skip bad hypotheses
    bad_res = execute_declarative_hypothesis(
        {"factor_weights": {"NONEXISTENT_FACTOR_XYZ": 1.0}},
        factor_bank, rsi14, dates, syms, O_raw, H_raw, L_raw, C_raw, V_raw, raw_tv, q_ok,
        eval_start_t=c_start, eval_end_t=c_start + 30,
    )
    hyp_rows.append({
        "hypothesis_id": "INVALID_SPEC_TEST",
        "cutoff_day": dates[c_start],
        "oos_end_day": dates[c_start + 30],
        "spec_json": json.dumps({"factor_weights": {"NONEXISTENT_FACTOR_XYZ": 1.0}}),
        "status": bad_res["status"],
        "oos_ret_pct": "",
        "oos_bm_pct": "",
        "oos_excess_pct": "",
        "oos_sharpe": "",
        "oos_mdd_pct": "",
        "decision": bad_res["error"],
    })

    for idx, ct in enumerate(cutoffs, 1):
        # Strictly <= ct data used to rank factors by executable O[t+1] -> C[t+10] Rank IC!
        tr_start = max(80, ct - 120)
        ics_by_f: dict[str, float] = {}
        for fn in f_names:
            mat = factor_bank[fn]
            vals = []
            for t in range(tr_start, ct - 11, 10):
                tv_w = raw_tv[max(0, t - 19) : t + 1]
                adv = np.nanmean(tv_w, axis=0)
                ok = q_ok[t] & np.isfinite(C_raw[t]) & (C_raw[t] > 0) & np.isfinite(adv) & (adv >= 5_000_000.0) & np.isfinite(mat[t])
                if ok.sum() < 25:
                    continue
                fwd = C_raw[t + 10, ok] / np.where(O_raw[t + 1, ok] > 0, O_raw[t + 1, ok], np.nan) - 1.0
                fa = np.isfinite(fwd)
                if fa.sum() >= 25:
                    v = spearmanr(mat[t, ok][fa], fwd[fa]).statistic
                    if math.isfinite(v):
                        vals.append(float(v))
            ics_by_f[fn] = float(np.mean(vals)) if vals else 0.0

        # Auto-generate declarative hypothesis from top 3 positive-IC factors at cutoff `ct`
        top3 = sorted(ics_by_f.items(), key=lambda kv: kv[1], reverse=True)[:3]
        fw = {k: round(max(v, 0.01), 4) for k, v in top3}
        # Alternate RSI filter (80 vs None) & holding days (15 vs 20) strictly deterministically
        spec = {
            "factor_weights": fw,
            "rsi_max": 80.0 if (idx % 2 == 0) else None,
            "min_adv": 5_000_000.0,
            "holding_days": 15 if (idx % 3 == 0) else 20,
            "top_k": 5,
            "cost_bps": 20.0,
        }
        oos_start = ct + 1
        oos_end = min(ct + 45, n_days)
        res = execute_declarative_hypothesis(
            spec, factor_bank, rsi14, dates, syms, O_raw, H_raw, L_raw, C_raw, V_raw, raw_tv, q_ok,
            eval_start_t=oos_start, eval_end_t=oos_end,
        )
        bm_oos = round(float(bm_C[oos_end - 1] / bm_C[oos_start] - 1.0) * 100.0, 2)
        exc = round(res["total_return_pct"] - bm_oos, 2)
        dec = "BEAT_BM_OOS" if exc > 0 else "UNDERPERFORM_BM_OOS"
        hyp_rows.append({
            "hypothesis_id": f"AUTO_HYP_C{idx:02d}_{dates[ct].replace('-', '')}",
            "cutoff_day": dates[ct],
            "oos_end_day": dates[oos_end - 1],
            "spec_json": json.dumps(spec),
            "status": res["status"],
            "oos_ret_pct": res["total_return_pct"],
            "oos_bm_pct": bm_oos,
            "oos_excess_pct": exc,
            "oos_sharpe": res["sharpe"],
            "oos_mdd_pct": res["max_drawdown_pct"],
            "decision": dec,
        })

    # Write V958_HYPOTHESIS_RESULTS.csv
    cols = list(hyp_rows[0].keys())
    with (repo / "V958_HYPOTHESIS_RESULTS.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(hyp_rows)

    # Save to prediction_feedback_v955.sqlite
    fb_con = sqlite3.connect(str(repo / "data" / "prediction_feedback_v955.sqlite"))
    try:
        fb_con.execute("""
            CREATE TABLE IF NOT EXISTS learning_replay_v958 (
                hypothesis_id TEXT PRIMARY KEY,
                created_utc TEXT,
                cutoff_day TEXT,
                oos_end_day TEXT,
                spec_json TEXT,
                status TEXT,
                oos_ret_pct REAL,
                oos_bm_pct REAL,
                oos_excess_pct REAL,
                oos_sharpe REAL,
                oos_mdd_pct REAL,
                decision TEXT
            )
        """)
        for r in hyp_rows:
            fb_con.execute(
                "INSERT OR REPLACE INTO learning_replay_v958 VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    r["hypothesis_id"], now_utc, r["cutoff_day"], r["oos_end_day"], r["spec_json"],
                    r["status"],
                    None if r["oos_ret_pct"] == "" else float(r["oos_ret_pct"]),
                    None if r["oos_bm_pct"] == "" else float(r["oos_bm_pct"]),
                    None if r["oos_excess_pct"] == "" else float(r["oos_excess_pct"]),
                    None if r["oos_sharpe"] == "" else float(r["oos_sharpe"]),
                    None if r["oos_mdd_pct"] == "" else float(r["oos_mdd_pct"]),
                    r["decision"],
                ),
            )
        fb_con.commit()
    finally:
        fb_con.close()

    # Export V958_DAILY_PREDICTION_RESULTS.csv (165 legacy + 20 V957 Challengers = 185 rows, ZERO fabricated outcomes)
    drows = []
    p956 = repo / "V956_DAILY_PREDICTION_PERFORMANCE.csv"
    if p956.exists():
        for r in csv.DictReader(p956.open(encoding="utf-8")):
            drows.append({
                "source_db": "live_forward_archive_v942.sqlite",
                "archive_date": r["archive_date"],
                "first_executable_day": r["first_executable_day"],
                "model_name": r["model_name"],
                "symbol": r["symbol"],
                "live_status": r["live_status"],
                "settlement_status": r["settlement_status"],
                "cum_ret_pct": r["cum_ret_pct"],
                "excess_ret_pct": r["excess_ret_pct"],
            })
    ch_db = repo / "data" / "v957_challengers_forward.sqlite"
    if ch_db.exists():
        cc = sqlite3.connect(str(ch_db))
        try:
            for sday, fday, mname, sym, st in cc.execute("SELECT signal_day, first_executable_day, model_name, symbol, status FROM challenger_forecasts").fetchall():
                drows.append({
                    "source_db": "v957_challengers_forward.sqlite",
                    "archive_date": sday,
                    "first_executable_day": fday,
                    "model_name": mname,
                    "symbol": sym,
                    "live_status": "EXPERIMENTAL_CHALLENGER",
                    "settlement_status": st,
                    "cum_ret_pct": "",
                    "excess_ret_pct": "",
                })
        finally:
            cc.close()
    with (repo / "V958_DAILY_PREDICTION_RESULTS.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(drows[0].keys()))
        w.writeheader()
        w.writerows(drows)

    # Copy missed opportunities cleanly
    mo_src = repo / "V956_MISSED_OPPORTUNITIES.csv"
    if mo_src.exists():
        (repo / "V958_MISSED_OPPORTUNITIES.csv").write_text(mo_src.read_text(encoding="utf-8"), encoding="utf-8")

    # Export experiment registry snapshot CSV
    reg_con = sqlite3.connect(str(repo / "data" / "experiment_registry.sqlite"))
    try:
        r_rows = reg_con.execute("SELECT id, created_utc, exp_group, exp_name, rank_ic, total_return_pct, sharpe, max_drawdown_pct, notes FROM v956_experiments ORDER BY id DESC LIMIT 200").fetchall()
        with (repo / "V958_EXPERIMENT_REGISTRY.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "created_utc", "exp_group", "exp_name", "rank_ic", "total_return_pct", "sharpe", "max_drawdown_pct", "notes"])
            w.writerows(r_rows)
    finally:
        reg_con.close()

    exec_hyps = [r for r in hyp_rows if r["status"] == "EXECUTED"]
    wins = sum(1 for r in exec_hyps if r["decision"] == "BEAT_BM_OOS")
    mean_exc = float(np.mean([r["oos_excess_pct"] for r in exec_hyps])) if exec_hyps else 0.0
    print(f"[V9.5.8 LEARNING] cutoffs={len(exec_hyps)} | invalid_caught={len(hyp_rows)-len(exec_hyps)} | beat_bm={wins}/{len(exec_hyps)} | mean_oos_excess={mean_exc:+.2f}% | daily_preds={len(drows)} | elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
