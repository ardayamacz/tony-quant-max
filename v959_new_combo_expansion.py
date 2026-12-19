"""XTONY V9.5.9 — Incremental New Combination, Period & Weight Research.

Continues strictly BEYOND the prior 2,436 unique combos on V9.5.9:
- NEVER repeats previously logged weight descriptors.
- STRICTLY SEPARATES `fast_factor_screen_evals` from `canonical_portfolio_backtests`.
- Explicitly labels 2025-01-02..2026-12-17 as `REUSED_HISTORICAL_BENCHMARK`
  (NEVER treated as a fresh untouched OOS test!).
- Tests NEW factor pairings (including STP/HSTP VWAP proxies, downside persistence,
  volatility family, and oscillators), NEW holding periods (10/15/20/30), and
  NEW down-market-focused scoring weight schemes.
"""
from __future__ import annotations

import csv
import json
import math
import random
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from v90_research_engine import load_panel_v90
from v954_pit_alpha_reset import _cs_zscore_nan_safe
from v958_execution_engine import load_corporate_actions_from_db, run_causal_execution
from v959_full_indicator_and_combo_research import (
    _FastTrainEvaluator,
    _eval_indicator_executable,
    _normalize_sparse,
    _weights_to_desc,
    build_78_indicators,
    select_train_only_top_factors,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="An input array is constant")


def main() -> None:
    t0 = time.time()
    repo = Path(__file__).resolve().parent
    db_path = repo / "data" / "market.sqlite"

    # Load prior tested keys to guarantee ZERO duplicate experiments
    prior_keys: set[str] = set()
    for csv_name, col in (("V959_OPTIMIZER_SUMMARY.csv", "weights"), ("V959_COMBINATION_RESULTS.csv", "category")):
        p = repo / csv_name
        if p.exists():
            with p.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    val = str(row.get(col) or "")
                    if val:
                        prior_keys.add(val.replace("TRAIN_OPT:", ""))

    panel = load_panel_v90(db_path)
    O_raw = np.asarray(panel["O_raw"], dtype=np.float64)
    H_raw = np.asarray(panel["H_raw"], dtype=np.float64)
    L_raw = np.asarray(panel["L_raw"], dtype=np.float64)
    C_raw = np.asarray(panel["C_raw"], dtype=np.float64)
    V_raw = np.asarray(panel["V_raw"], dtype=np.float64)
    raw_tv = np.asarray(panel["raw_turnover"], dtype=np.float64)
    q_ok = np.asarray(panel["quality_ok"], dtype=bool)
    bm_O = np.asarray(panel["bm_O"], dtype=np.float64)
    bm_C = np.asarray(panel["bm_C"], dtype=np.float64)
    dates, syms = panel["dates"], panel["syms"]

    verified_ca, unverified_flags, _ = load_corporate_actions_from_db(db_path, dates, syms)
    all_inds = build_78_indicators(panel)

    train_start_t = next(i for i, d in enumerate(dates) if d >= "2022-11-01")
    train_end_t = max(i for i, d in enumerate(dates) if d <= "2024-12-31")
    hist_bm_start_t = next(i for i, d in enumerate(dates) if d >= "2025-01-01")
    train_eval_ts = list(range(train_start_t - 1, train_end_t - 30, 5))

    # Build expanded 24-factor pool spanning ALL major families (vol, mom, trend, VWAP/STP, downside, osc)
    ind_perf_path = repo / "V959_INDICATOR_PERFORMANCE.csv"
    with ind_perf_path.open(encoding="utf-8") as f:
        ind_rows = list(csv.DictReader(f))
    for r in ind_rows:
        for k in ("n_obs",):
            r[k] = int(r[k])
        for k in ("rank_ic", "p5_pct", "down_abs_p5_pct", "down_exc_p5_pct"):
            r[k] = float(r[k])
    top24 = select_train_only_top_factors(ind_rows, top_k=24)
    # Force diversity across core non-correlated families
    for must in ("LOW_VOL_20", "OVEREXT_FILTER", "EMA20_GT_EMA50", "MACD_POS", "RS_20", "CMF_POS", "LOW_ATR_PCT", "XTONY_STP_HSTP_SPREAD"):
        if must in all_inds and must not in top24:
            top24.append(must)
    top24 = top24[:28]

    z_bank = {nm: _cs_zscore_nan_safe(all_inds[nm][1]) for nm in top24}

    # --- PHASE 1: FAST FACTOR SCREENING (SEPARATE COUNT!) ---
    # Test 1,200 NEW unique combinations across 3 horizons (10, 15, 20) strictly on TRAIN
    rng = random.Random(9592)
    screen_evals = 0
    new_keys_seen: set[str] = set()
    best_by_h: dict[int, list[tuple[float, np.ndarray, dict[str, float], str]]] = {}

    for h in (10, 15, 20):
        ev = _FastTrainEvaluator(
            z_bank, top24, O_raw, C_raw, raw_tv, q_ok, bm_O, bm_C,
            train_eval_ts, max_train_end_t=train_end_t, horizon=h, top_k=5,
        )
        scored_h: list[tuple[float, np.ndarray, dict[str, float], str]] = []
        attempts = 0
        while len(scored_h) < 400 and attempts < 900:
            attempts += 1
            k_pick = rng.choice([3, 4, 5, 6])
            idxs = rng.sample(range(len(top24)), k_pick)
            w = np.zeros(len(top24), dtype=np.float32)
            # Sample Dirichlet-like weights emphasizing sparse diversification
            for i in idxs:
                w[i] = rng.uniform(0.15, 1.0)
            w = _normalize_sparse(w)
            key = f"H{h}|" + _weights_to_desc(w, top24)
            if key in prior_keys or key in new_keys_seen:
                continue
            new_keys_seen.add(key)
            m = ev.score_weights(w)
            screen_evals += 1
            # Emphasize down-market positive divergence + continuation heavily
            d_score = 0.45 * (m["down_exc"] / 100.0) + 0.25 * (m["cont_rate"] / 100.0) + 0.20 * (m["down_abs"] / 100.0) + 0.10 * (max(-2.0, min(4.0, m["sharpe"])) / 4.0)
            scored_h.append((d_score, w, m, key))
        scored_h.sort(key=lambda x: -x[0])
        best_by_h[h] = scored_h[:4]  # take top 4 per horizon into canonical portfolio backtests

    # --- PHASE 2: CANONICAL PORTFOLIO BACKTESTS (STRICTLY SEPARATE COUNT!) ---
    # Also test holding periods (10, 15, 20, 30) on the fixed diversified prior
    backtest_rows: list[dict[str, Any]] = []
    canonical_bt_count = 0

    def _mat_from_w(w: np.ndarray) -> np.ndarray:
        mat = np.zeros((len(dates), len(syms)), dtype=np.float32)
        for idx, wt in enumerate(w):
            if abs(wt) > 1e-6:
                mat += float(wt) * np.nan_to_num(z_bank[top24[idx]], nan=0.0)
        return mat

    # A) Top 4 new combos per horizon (12 canonical portfolio backtests)
    for h, items in best_by_h.items():
        for rank_i, (d_sc, w, m_tr, key) in enumerate(items, 1):
            sm = _mat_from_w(w)
            res = run_causal_execution(
                dates, syms, O_raw, H_raw, L_raw, C_raw, V_raw, raw_tv, q_ok, sm,
                hist_bm_start_t, top_k=5, holding_days=h, min_adv=5_000_000.0,
                cost_bps=20.0, slippage_bps=5.0, participation_cap=0.05,
                rebalance_mode="ROLLING", initial_capital=100_000.0,
                corp_actions=verified_ca, unverified_ca_flags=unverified_flags, bm_O=bm_O, bm_C=bm_C,
            )
            canonical_bt_count += 1
            bm_r = res["bm_return_same_interval_pct"] or 0.0
            backtest_rows.append({
                "candidate_id": f"NEW_H{h}_R{rank_i}",
                "eval_type": "CANONICAL_PORTFOLIO_BACKTEST",
                "benchmark_label": "REUSED_HISTORICAL_BENCHMARK",
                "holding_days": h,
                "train_down_exc_pct": m_tr["down_exc"],
                "train_cont_rate_pct": m_tr["cont_rate"],
                "train_down_score": round(d_sc, 4),
                "hist_bm_ret_pct": res["total_return_pct"],
                "bm_same_interval_pct": bm_r,
                "excess_pct": round(res["total_return_pct"] - bm_r, 2),
                "sharpe": res["sharpe"],
                "max_drawdown_pct": res["max_drawdown_pct"],
                "n_trades": res["n_trades"],
                "unverified_ca_hits": res["unverified_ca_db_hits"],
                "return_reliability": res["return_reliability"],
                "weights": key.split("|", 1)[1],
            })

    # B) Holding-period sweep (10, 15, 20, 30) on diversified EQUAL_WEIGHT_6 baseline
    eq6 = np.mean([np.nan_to_num(z_bank[c], nan=0.0) for c in ("LOW_VOL_20", "OVEREXT_FILTER", "LOW_ATR_PCT", "EMA20_GT_EMA50", "MACD_POS", "RS_20")], axis=0).astype(np.float32)
    for h in (10, 15, 20, 30):
        res = run_causal_execution(
            dates, syms, O_raw, H_raw, L_raw, C_raw, V_raw, raw_tv, q_ok, eq6,
            hist_bm_start_t, top_k=5, holding_days=h, min_adv=5_000_000.0,
            cost_bps=20.0, slippage_bps=5.0, participation_cap=0.05,
            rebalance_mode="ROLLING", initial_capital=100_000.0,
            corp_actions=verified_ca, unverified_ca_flags=unverified_flags, bm_O=bm_O, bm_C=bm_C,
        )
        canonical_bt_count += 1
        bm_r = res["bm_return_same_interval_pct"] or 0.0
        backtest_rows.append({
            "candidate_id": f"EQW6_HOLDING_{h}D",
            "eval_type": "CANONICAL_PORTFOLIO_BACKTEST",
            "benchmark_label": "REUSED_HISTORICAL_BENCHMARK",
            "holding_days": h,
            "train_down_exc_pct": None,
            "train_cont_rate_pct": None,
            "train_down_score": None,
            "hist_bm_ret_pct": res["total_return_pct"],
            "bm_same_interval_pct": bm_r,
            "excess_pct": round(res["total_return_pct"] - bm_r, 2),
            "sharpe": res["sharpe"],
            "max_drawdown_pct": res["max_drawdown_pct"],
            "n_trades": res["n_trades"],
            "unverified_ca_hits": res["unverified_ca_db_hits"],
            "return_reliability": res["return_reliability"],
            "weights": "EQUAL_WEIGHT_6",
        })

    backtest_rows.sort(key=lambda r: (r["sharpe"], r["excess_pct"]), reverse=True)
    with (repo / "V959_NEW_COMBINATION_RESULTS.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(backtest_rows[0].keys()))
        w.writeheader()
        w.writerows(backtest_rows)

    summary = {
        "prior_unique_combos": 2436,
        "new_unique_screen_combos": len(new_keys_seen),
        "cumulative_unique_combos": 2436 + len(new_keys_seen),
        "fast_factor_screen_evals": screen_evals,
        "canonical_portfolio_backtests": canonical_bt_count,
        "benchmark_period_status": "REUSED_HISTORICAL_BENCHMARK (2025-01-02..2026-12-17 — NOT fresh OOS)",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with (repo / "V959_RESEARCH_PROGRESS_SUMMARY.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)

    print(json.dumps(summary, indent=2))
    print("=== TOP 6 NEW CANONICAL PORTFOLIO BACKTESTS (REUSED_HISTORICAL_BENCHMARK) ===")
    for r in backtest_rows[:6]:
        print(f"  {r['candidate_id']:18s} H={r['holding_days']:2d} ret={r['hist_bm_ret_pct']:+7.2f}% exc={r['excess_pct']:+7.2f}% Sh={r['sharpe']:.3f} MDD={r['max_drawdown_pct']:6.2f}% rel={r['return_reliability']}")


if __name__ == "__main__":
    main()
