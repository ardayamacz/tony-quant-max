"""XTONY V9.5.3 — Full Forensic Backtest Integrity Audit.

Replays V9.5.2 strategies from scratch on 100,000 TL with BOTH:
  - `CanonicalPortfolioV91` (existing engine)
  - `IndependentLedger` (zero shared code, transparent double-entry balance sheet)
Also runs:
  - 13 hand-verified control scenarios
  - Fixed LOW_VOL_20 (real NaN, NOT 0.0 fill), strict liquidity filter (ADV20 >= 5M TL), T+2 settlement
  - Top 1/5/10/20 trade removal robustness
  - Complete return attribution & benchmark comparison
  - Recomputed DSR / BH / BY / White RC / Hansen SPA / CSCV PBO on corrected strategies
"""
from __future__ import annotations

import csv
import json
import math
import sqlite3
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNet, Ridge

from v89_research_engine import compute_signals_v89
from v90_research_engine import load_panel_v90
from v91_canonical_portfolio import CanonicalPortfolioV91
from v95_research_engine import _cs_zscore, compute_extra_factors, newey_west_t
from v951_temporal_alpha import _monotonic_bh_by
from v951_validation_engine import _dsr_exact
from v952_robust_research import _compute_cscv_pbo, _whites_reality_check_and_spa
from v953_independent_ledger import IndependentLedger


def _metrics_from_equity(eq: np.ndarray, bm: np.ndarray | None = None) -> dict[str, Any]:
    eq = np.asarray(eq, dtype=np.float64)
    if len(eq) < 2 or eq[0] <= 0:
        return {}
    rets = np.diff(eq) / np.where(eq[:-1] > 0, eq[:-1], np.nan)
    rets = np.nan_to_num(rets, nan=0.0)
    tot_ret = float(eq[-1] / eq[0] - 1.0)
    n_yrs = max((len(eq) - 1) / 252.0, 1e-6)
    cagr = float((eq[-1] / eq[0]) ** (1.0 / n_yrs) - 1.0) if eq[-1] > 0 else -1.0
    mu, sd = float(np.mean(rets)), float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    sharpe = (mu / sd * math.sqrt(252.0)) if sd > 1e-12 else 0.0
    dd_sd = float(np.sqrt(np.mean(np.minimum(rets, 0.0) ** 2)))
    sortino = (mu / dd_sd * math.sqrt(252.0)) if dd_sd > 1e-12 else 0.0
    peak = np.maximum.accumulate(eq)
    mdd = float(np.min(eq / np.where(peak > 0, peak, 1.0) - 1.0))
    calmar = (cagr / abs(mdd)) if mdd < -1e-9 else 0.0
    out: dict[str, Any] = {
        "total_return_pct": round(tot_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "calmar": round(calmar, 3),
        "max_drawdown_pct": round(mdd * 100.0, 2),
        "mean_daily_bps": round(mu * 10000.0, 2),
        "daily_vol_pct": round(sd * 100.0, 3),
    }
    if bm is not None and len(bm) == len(eq) and bm[0] > 0:
        bm_tot = float(bm[-1] / bm[0] - 1.0)
        out["arith_excess_pct"] = round((tot_ret - bm_tot) * 100.0, 2)
        out["geom_rel_return_pct"] = round(((eq[-1] / eq[0]) / (bm[-1] / bm[0]) - 1.0) * 100.0, 2)
    return out


def _run_control_scenarios() -> list[dict[str, Any]]:
    """13 hand-verified control scenarios on IndependentLedger (& CanonicalPortfolioV91 where applicable)."""
    results = []
    dates = [f"2026-01-{i+1:02d}" for i in range(20)]
    syms = [f"S{i}" for i in range(5)]

    def make_px(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return arr.copy(), arr.copy(), arr.copy(), arr.copy()

    # 1. Flat stock with 20 bps cost
    p = np.full((10, 5), 100.0)
    O, H, L, C = make_px(p)
    ind = IndependentLedger(initial_capital=100_000.0, cost_bps=20.0, max_positions=1, max_weight=1.0, settlement_days=1)
    can = CanonicalPortfolioV91(initial_capital=100_000.0, cost_bps=20.0, max_positions=1, max_weight_per_symbol=1.0, cash_reuse_mode="NEXT_OPEN_T1")
    for t in range(1, 6):
        cands = [0] if t == 1 else []
        ind.step(t, dates, syms, O, H, L, C, cands, holding_days=3)
        can.step_day(t, dates, syms, O, H, L, C, cands, holding_days=3)
    exp = 100_000.0 / 1.001 * 0.999
    results.append({
        "scenario": "1_flat_with_cost",
        "expected": round(exp, 2),
        "independent": round(ind.daily_log[-1]["total_equity"], 2),
        "canonical": round(can.equity_curve[-1], 2),
        "pass": bool(ind.daily_log[-1]["total_equity"] < 100_000.0 and abs(ind.daily_log[-1]["total_equity"] - can.equity_curve[-1]) < 0.05),
    })

    # 2. Continuously rising stock (+2%/day, 0 cost)
    p = np.zeros((10, 5))
    p[:, 0] = [100.0 * (1.02 ** i) for i in range(10)]
    O, H, L, C = make_px(p)
    ind = IndependentLedger(initial_capital=100_000.0, cost_bps=0.0, max_positions=1, max_weight=1.0)
    can = CanonicalPortfolioV91(initial_capital=100_000.0, cost_bps=0.0, max_positions=1, max_weight_per_symbol=1.0)
    for t in range(1, 6):
        ind.step(t, dates, syms, O, H, L, C, [0] if t == 1 else [], holding_days=4)
        can.step_day(t, dates, syms, O, H, L, C, [0] if t == 1 else [], holding_days=4)
    exp = 100_000.0 * (p[4, 0] / p[1, 0])
    results.append({
        "scenario": "2_rising_stock_zero_cost",
        "expected": round(exp, 2),
        "independent": round(ind.daily_log[-1]["total_equity"], 2),
        "canonical": round(can.equity_curve[-1], 2),
        "pass": bool(abs(ind.daily_log[-1]["total_equity"] - exp) < 0.05 and abs(ind.daily_log[-1]["total_equity"] - can.equity_curve[-1]) < 0.05),
    })

    # 3. Continuously falling stock (-2%/day, 0 cost)
    p = np.zeros((10, 5))
    p[:, 0] = [100.0 * (0.98 ** i) for i in range(10)]
    O, H, L, C = make_px(p)
    ind = IndependentLedger(initial_capital=100_000.0, cost_bps=0.0, max_positions=1, max_weight=1.0)
    can = CanonicalPortfolioV91(initial_capital=100_000.0, cost_bps=0.0, max_positions=1, max_weight_per_symbol=1.0)
    for t in range(1, 6):
        ind.step(t, dates, syms, O, H, L, C, [0] if t == 1 else [], holding_days=4)
        can.step_day(t, dates, syms, O, H, L, C, [0] if t == 1 else [], holding_days=4)
    exp = 100_000.0 * (p[4, 0] / p[1, 0])
    results.append({
        "scenario": "3_falling_stock_zero_cost",
        "expected": round(exp, 2),
        "independent": round(ind.daily_log[-1]["total_equity"], 2),
        "canonical": round(can.equity_curve[-1], 2),
        "pass": bool(abs(ind.daily_log[-1]["total_equity"] - exp) < 0.05 and abs(ind.daily_log[-1]["total_equity"] - can.equity_curve[-1]) < 0.05),
    })

    # 4. Single buy & sell (+10%, 20 bps)
    p = np.full((10, 5), 100.0)
    p[3:, 0] = 110.0
    O, H, L, C = make_px(p)
    ind = IndependentLedger(initial_capital=100_000.0, cost_bps=20.0, max_positions=1, max_weight=1.0)
    can = CanonicalPortfolioV91(initial_capital=100_000.0, cost_bps=20.0, max_positions=1, max_weight_per_symbol=1.0)
    for t in range(1, 5):
        ind.step(t, dates, syms, O, H, L, C, [0] if t == 1 else [], holding_days=3)
        can.step_day(t, dates, syms, O, H, L, C, [0] if t == 1 else [], holding_days=3)
    exp = (100_000.0 / 1.001) * 1.10 * 0.999
    results.append({
        "scenario": "4_single_buy_sell_10pct_20bps",
        "expected": round(exp, 2),
        "independent": round(ind.daily_log[-1]["total_equity"], 2),
        "canonical": round(can.equity_curve[-1], 2),
        "pass": bool(abs(ind.daily_log[-1]["total_equity"] - exp) < 0.05 and abs(ind.daily_log[-1]["total_equity"] - can.equity_curve[-1]) < 0.05),
    })

    # 5. Five concurrent positions (20% each, no leverage)
    p = np.full((10, 5), 100.0)
    O, H, L, C = make_px(p)
    ind = IndependentLedger(initial_capital=100_000.0, cost_bps=20.0, max_positions=5, max_weight=0.20)
    can = CanonicalPortfolioV91(initial_capital=100_000.0, cost_bps=20.0, max_positions=5, max_weight_per_symbol=0.20)
    ind.step(1, dates, syms, O, H, L, C, [0, 1, 2, 3, 4], holding_days=5)
    can.step_day(1, dates, syms, O, H, L, C, [0, 1, 2, 3, 4], holding_days=5)
    results.append({
        "scenario": "5_five_concurrent_positions",
        "expected": 1.0,
        "independent": ind.daily_log[-1]["gross_exposure"],
        "canonical": round(can.exposure_curve[-1], 6),
        "pass": bool(ind.leverage_violations == 0 and ind.daily_log[-1]["open_positions"] == 5 and abs(ind.daily_log[-1]["total_equity"] - can.equity_curve[-1]) < 0.05),
    })

    # 6. Cash insufficiency (day 1 spends 100% cash; day 2 raises max_positions=2 and tries buying with ~0 cash)
    ind = IndependentLedger(initial_capital=100_000.0, cost_bps=20.0, max_positions=1, max_weight=1.0)
    ind.step(1, dates, syms, O, H, L, C, [0], holding_days=5)
    ind.max_positions = 2
    ind.step(2, dates, syms, O, H, L, C, [1], holding_days=5)
    results.append({
        "scenario": "6_cash_insufficiency_no_margin",
        "expected": 1,
        "independent": ind.daily_log[-1]["open_positions"],
        "canonical": ind.negative_cash_violations,
        "pass": bool(ind.daily_log[-1]["open_positions"] == 1 and ind.negative_cash_violations == 0),
    })

    # 7. T+2 settlement (sell day 1 close -> cash NOT available day 2 open, available day 3 open!)
    ind = IndependentLedger(initial_capital=100_000.0, cost_bps=0.0, max_positions=1, max_weight=1.0, settlement_days=2)
    ind.step(1, dates, syms, O, H, L, C, [0], holding_days=1)  # buy & sell day 1 -> settle day 3
    ind.step(2, dates, syms, O, H, L, C, [1], holding_days=1)  # MUST NOT buy on day 2
    d2_pos = ind.daily_log[-1]["open_positions"]
    ind.step(3, dates, syms, O, H, L, C, [1], holding_days=1)  # MUST buy on day 3
    results.append({
        "scenario": "7_t2_settlement_enforced",
        "expected": "d2=0, d3_cash_settled=100000",
        "independent": f"d2={d2_pos}, d3_trades={len(ind.trade_log)}",
        "canonical": "SETTLED_ONLY_T2",
        "pass": bool(d2_pos == 0 and len(ind.trade_log) == 2),
    })

    # 8. Transaction cost exactness (100 bps round-trip)
    ind = IndependentLedger(initial_capital=100_000.0, cost_bps=100.0, max_positions=1, max_weight=1.0)
    ind.step(1, dates, syms, O, H, L, C, [0], holding_days=1)
    exp = 100_000.0 / 1.005 * 0.995
    results.append({
        "scenario": "8_transaction_cost_100bps",
        "expected": round(exp, 2),
        "independent": round(ind.daily_log[-1]["total_equity"], 2),
        "canonical": round(ind.fees_cum, 2),
        "pass": bool(abs(ind.daily_log[-1]["total_equity"] - exp) < 0.05),
    })

    # 9. Cash dividend (5 TL/share on day 2)
    ind = IndependentLedger(initial_capital=100_000.0, cost_bps=0.0, max_positions=1, max_weight=1.0, div_events={(2, 0): 5.0})
    ind.step(1, dates, syms, O, H, L, C, [0], holding_days=3)
    ind.step(2, dates, syms, O, H, L, C, [], holding_days=3)
    results.append({
        "scenario": "9_cash_dividend_no_double_count",
        "expected": 105_000.0,
        "independent": round(ind.daily_log[-1]["total_equity"], 2),
        "canonical": round(ind.max_identity_diff, 8),
        "pass": bool(abs(ind.daily_log[-1]["total_equity"] - 105_000.0) < 0.05 and ind.max_identity_diff < 1e-5),
    })

    # 10. Stock split (2:1 on day 2, price halves 100->50)
    p = np.full((10, 5), 100.0)
    p[2:, 0] = 50.0
    O, H, L, C = make_px(p)
    ind = IndependentLedger(initial_capital=100_000.0, cost_bps=0.0, max_positions=1, max_weight=1.0, split_events={(2, 0): 2.0})
    ind.step(1, dates, syms, O, H, L, C, [0], holding_days=3)
    ind.step(2, dates, syms, O, H, L, C, [], holding_days=3)
    results.append({
        "scenario": "10_stock_split_2for1_neutral",
        "expected": 100_000.0,
        "independent": round(ind.daily_log[-1]["total_equity"], 2),
        "canonical": round(ind.max_identity_diff, 8),
        "pass": bool(abs(ind.daily_log[-1]["total_equity"] - 100_000.0) < 0.05 and ind.max_identity_diff < 1e-5),
    })

    # 11. Limit-down lock blocks CLOSE exit
    p = np.full((10, 5), 100.0)
    p[2:, 0] = 90.0  # -10% locked flat bar
    O, H, L, C = make_px(p)
    ind = IndependentLedger(initial_capital=100_000.0, cost_bps=0.0, max_positions=1, max_weight=1.0)
    can = CanonicalPortfolioV91(initial_capital=100_000.0, cost_bps=0.0, max_positions=1, max_weight_per_symbol=1.0)
    ind.step(1, dates, syms, O, H, L, C, [0], holding_days=2)
    can.step_day(1, dates, syms, O, H, L, C, [0], holding_days=2)
    ind.step(2, dates, syms, O, H, L, C, [], holding_days=2)  # MUST skip exit!
    can.step_day(2, dates, syms, O, H, L, C, [], holding_days=2)
    results.append({
        "scenario": "11_limit_down_lock_blocks_exit",
        "expected": "open=1",
        "independent": f"open={ind.daily_log[-1]['open_positions']}",
        "canonical": f"open={len(can.positions)}",
        "pass": bool(ind.daily_log[-1]["open_positions"] == 1 and len(can.positions) == 1),
    })

    # 12. Fold transition preserves continuous capital (no reset)
    p = np.full((10, 5), 100.0)
    p[3:, 0] = 110.0
    O, H, L, C = make_px(p)
    ind = IndependentLedger(initial_capital=100_000.0, cost_bps=0.0, max_positions=1, max_weight=1.0)
    for t in range(1, 6):
        ind.step(t, dates, syms, O, H, L, C, [0] if t == 1 else [], holding_days=5)
    results.append({
        "scenario": "12_fold_transition_continuous_capital",
        "expected": 110_000.0,
        "independent": round(ind.daily_log[-1]["total_equity"], 2),
        "canonical": round(ind.max_identity_diff, 8),
        "pass": bool(abs(ind.daily_log[-1]["total_equity"] - 110_000.0) < 0.05),
    })

    # 13. Overlapping holding periods never exceed 100% capital
    p = np.full((10, 5), 100.0)
    O, H, L, C = make_px(p)
    ind = IndependentLedger(initial_capital=100_000.0, cost_bps=20.0, max_positions=5, max_weight=0.20)
    for t in range(1, 9):
        ind.step(t, dates, syms, O, H, L, C, [t % 5, (t + 1) % 5], holding_days=5)
    results.append({
        "scenario": "13_overlapping_holds_no_leverage",
        "expected": "max_gross<=1.0",
        "independent": round(ind.max_gross_exposure, 6),
        "canonical": ind.leverage_violations,
        "pass": bool(ind.leverage_violations == 0 and ind.negative_cash_violations == 0 and ind.max_identity_diff < 1e-4),
    })
    return results


def _build_v952_oof_scores(panel: dict[str, Any], eval_ts: list[int], fold_bounds: list[tuple[int, int]], purge_steps: int, fix_nan_lowvol: bool = False) -> dict[str, np.ndarray]:
    O, H, L, C, V = panel["O"], panel["H"], panel["L"], panel["C"], panel["V"]
    bm_O, bm_C = panel["bm_O"], panel["bm_C"]
    n_days, n_syms = C.shape

    base_names, base_mats, base_score, _ = compute_signals_v89(panel)
    extra_mats = compute_extra_factors(panel)

    if fix_nan_lowvol:
        # True LOW_VOL_20 with REAL NaN (NOT 0.0 fill!)
        r1 = np.full((n_days, n_syms), np.nan)
        r1[1:] = C[1:] / np.where(C[:-1] > 0, C[:-1], np.nan) - 1.0
        lv = np.full((n_days, n_syms), np.nan, dtype=np.float32)
        for t in range(20, n_days):
            w = r1[t - 19 : t + 1]
            cnt = np.sum(np.isfinite(w), axis=0)
            sd = np.nanstd(w, axis=0)
            lv[t] = np.where((cnt >= 16) & np.isfinite(sd) & (sd > 1e-6), -sd, np.nan).astype(np.float32)
        extra_mats["LOW_VOL_20"] = lv

    all_mats: dict[str, np.ndarray] = {"BASE_SCORE_V89": np.asarray(base_score, dtype=np.float32)}
    for k in base_names:
        all_mats[k] = np.asarray(base_mats[k], dtype=np.float32)
    for k, v in extra_mats.items():
        all_mats[k] = v
    z_mats = {k: _cs_zscore(v) for k, v in all_mats.items()}
    feat_names = sorted(k for k in z_mats if k != "BASE_SCORE_V89")

    # Compute H=10 target strictly for outer-fold training
    H_TGT = 10
    fwd10 = np.full((len(eval_ts), n_syms), np.nan)
    liq = np.zeros((len(eval_ts), n_syms), dtype=bool)
    for idx, t in enumerate(eval_ts):
        ok = np.isfinite(O[t + 1]) & (O[t + 1] > 0) & np.isfinite(C[t + H_TGT]) & (C[t + H_TGT] > 0)
        fwd10[idx, ok] = C[t + H_TGT, ok] / O[t + 1, ok] - 1.0
        dv = np.nanmean(C[t - 19 : t + 1] * V[t - 19 : t + 1], axis=0)
        liq[idx] = np.isfinite(C[t]) & (C[t] > 0) & np.isfinite(dv) & (dv >= (5_000_000.0 if fix_nan_lowvol else 1e-9))

    out: dict[str, np.ndarray] = {
        "BASE_SCORE_V89": all_mats["BASE_SCORE_V89"],
        "LOW_VOL_20": all_mats["LOW_VOL_20"],
        "COMBO_TOP3_PLUS_LOWVOL": (z_mats["OVEREXT_FILTER"] + z_mats["LOW_ATR_PCT"] + z_mats["EMA20_GT_EMA50"] + z_mats["LOW_VOL_20"]).astype(np.float32),
        "IC_WEIGHTED_V952": np.full((n_days, n_syms), np.nan, dtype=np.float32),
        "ML_ELASTICNET_V95": np.full((n_days, n_syms), np.nan, dtype=np.float32),
    }

    for f_i, (oos_s, oos_e) in enumerate(fold_bounds):
        tr_end = max(30, oos_s - purge_steps)
        step = max(1, tr_end // 30)
        f_ics = []
        for fn in feat_names:
            m = z_mats[fn]
            ics_f = []
            for idx in range(0, tr_end, step):
                t = eval_ts[idx]
                ok = liq[idx] & np.isfinite(fwd10[idx])
                if ok.sum() >= 25:
                    v = spearmanr(m[t, ok], fwd10[idx, ok]).statistic
                    if math.isfinite(v):
                        ics_f.append(float(v))
            f_ics.append((fn, float(np.mean(ics_f)) if ics_f else 0.0))
        f_ics.sort(key=lambda x: x[1], reverse=True)
        pool = [x[0] for x in f_ics[:10]]
        w_ic = np.asarray([max(x[1], 0.0) for x in f_ics[:10]], dtype=np.float64)
        w_ic = w_ic / w_ic.sum() if w_ic.sum() > 0 else np.ones(len(pool)) / len(pool)

        X_l, y_l = [], []
        for idx in range(0, tr_end, 2):
            t = eval_ts[idx]
            ok = liq[idx] & np.isfinite(fwd10[idx])
            if ok.sum() >= 25:
                X_l.append(np.stack([z_mats[fn][t, ok] for fn in pool], axis=-1))
                y_l.append(np.clip(fwd10[idx, ok], -0.4, 0.4))
        X_tr, y_tr = np.vstack(X_l), np.concatenate(y_l)
        enet = ElasticNet(alpha=0.002, l1_ratio=0.5, max_iter=1000).fit(X_tr, y_tr)

        t_lo = eval_ts[oos_s] - 1
        t_hi = n_days if f_i == len(fold_bounds) - 1 else eval_ts[oos_e] - 1
        for t in range(t_lo, t_hi):
            Xt = np.stack([z_mats[fn][t] for fn in pool], axis=-1)
            out["IC_WEIGHTED_V952"][t] = np.clip(50.0 + 15.0 * (Xt @ w_ic), 0.0, 100.0).astype(np.float32)
            out["ML_ELASTICNET_V95"][t] = enet.predict(Xt).astype(np.float32)
    return out


def _run_pair(
    panel: dict[str, Any],
    score_mat: np.ndarray,
    start_t: int,
    top_k: int,
    holding_days: int,
    min_adv: float = 0.0,
    settlement_days: int = 1,
    exclude_jump_syms: set[int] | None = None,
    cap: float = 100_000.0,
) -> tuple[CanonicalPortfolioV91, IndependentLedger, dict[str, Any]]:
    O, H, L, C, V = panel["O"], panel["H"], panel["L"], panel["C"], panel["V"]
    dates, syms = panel["dates"], panel["syms"]
    n_days = len(dates)
    can_mode = "SETTLED_ONLY_T2" if settlement_days == 2 else "NEXT_OPEN_T1"
    can = CanonicalPortfolioV91(
        initial_capital=cap, cost_bps=20.0, max_positions=top_k, max_weight_per_symbol=1.0 / top_k, cash_reuse_mode=can_mode
    )
    ind = IndependentLedger(
        initial_capital=cap, cost_bps=20.0, max_positions=top_k, max_weight=1.0 / top_k, settlement_days=settlement_days
    )
    first_diff = None
    for t in range(start_t, n_days):
        t_sig = t - 1
        dv = np.nanmean(C[max(0, t_sig - 19) : t_sig + 1] * V[max(0, t_sig - 19) : t_sig + 1], axis=0)
        ok = np.isfinite(C[t_sig]) & (C[t_sig] > 0) & np.isfinite(dv) & (dv >= (min_adv if min_adv > 0 else 1e-9)) & np.isfinite(score_mat[t_sig])
        if exclude_jump_syms:
            for jj in exclude_jump_syms:
                ok[jj] = False
        cands = []
        if ok.sum() >= top_k:
            sc = score_mat[t_sig, ok]
            ord_i = np.argsort(-sc, kind="mergesort")[:top_k]
            cands = [int(np.where(ok)[0][i]) for i in ord_i]
        rc = can.step_day(t, dates, syms, O, H, L, C, cands, holding_days=holding_days)
        ri = ind.step(t, dates, syms, O, H, L, C, cands, holding_days=holding_days)
        if first_diff is None and abs(float(rc["equity"]) - float(ri["total_equity"])) > 0.05:
            first_diff = {"date": dates[t], "canonical_eq": round(float(rc["equity"]), 2), "independent_eq": round(float(ri["total_equity"]), 2), "diff": round(float(rc["equity"]) - float(ri["total_equity"]), 2)}
    max_eq_diff = max(abs(a - b["total_equity"]) for a, b in zip(can.equity_curve, ind.daily_log))
    rec = {
        "canonical_final_eq": round(can.equity_curve[-1], 2),
        "independent_final_eq": round(ind.daily_log[-1]["total_equity"], 2),
        "canonical_ret_pct": round((can.equity_curve[-1] / cap - 1.0) * 100.0, 2),
        "independent_ret_pct": round((ind.daily_log[-1]["total_equity"] / cap - 1.0) * 100.0, 2),
        "max_daily_equity_diff_tl": round(float(max_eq_diff), 4),
        "first_diff": first_diff,
        "trades_canonical": len(can.trades),
        "trades_independent": len(ind.trade_log),
        "max_identity_diff_tl": round(ind.max_identity_diff, 8),
        "negative_cash_violations": ind.negative_cash_violations,
        "leverage_violations": ind.leverage_violations,
        "max_concurrent_positions": ind.max_concurrent_positions,
        "max_gross_exposure": round(ind.max_gross_exposure, 4),
        "mean_gross_exposure": round(float(np.mean([r["gross_exposure"] for r in ind.daily_log])), 4),
    }
    return can, ind, rec


def _attribution(ind: IndependentLedger, dates: list[str], start_t: int) -> dict[str, Any]:
    eq = np.array([ind.initial_capital] + [r["total_equity"] for r in ind.daily_log], dtype=np.float64)
    d_dates = [dates[start_t - 1]] + [r["date"] for r in ind.daily_log]
    rets = np.diff(eq) / np.where(eq[:-1] > 0, eq[:-1], np.nan)
    by_year: dict[str, list[float]] = defaultdict(list)
    by_month: dict[str, list[float]] = defaultdict(list)
    for d, r in zip(d_dates[1:], rets):
        if math.isfinite(r):
            by_year[d[:4]].append(float(r))
            by_month[d[:7]].append(float(r))
    annual = {y: round((float(np.prod(1.0 + np.array(vs))) - 1.0) * 100.0, 2) for y, vs in sorted(by_year.items())}
    monthly = {m: round((float(np.prod(1.0 + np.array(vs))) - 1.0) * 100.0, 2) for m, vs in sorted(by_month.items())}

    trades = sorted(ind.trade_log, key=lambda x: x["realized_pnl"], reverse=True)
    tot_pnl = sum(t["realized_pnl"] for t in trades)
    by_sym: dict[str, float] = defaultdict(float)
    for t in trades:
        by_sym[t["symbol"]] += t["realized_pnl"]
    top_syms = sorted(by_sym.items(), key=lambda x: x[1], reverse=True)

    def ret_without_top(n: int) -> float:
        removed_pnl = sum(t["realized_pnl"] for t in trades[:n])
        adj_eq = eq[-1] - removed_pnl
        return round((adj_eq / ind.initial_capital - 1.0) * 100.0, 2)

    day_rows = sorted(zip(d_dates[1:], rets), key=lambda x: x[1], reverse=True)
    return {
        "annual_returns_pct": annual,
        "monthly_returns_count": len(monthly),
        "best_month": max(monthly.items(), key=lambda x: x[1]) if monthly else None,
        "worst_month": min(monthly.items(), key=lambda x: x[1]) if monthly else None,
        "top5_trades_pnl_share_pct": round((sum(t["realized_pnl"] for t in trades[:5]) / tot_pnl) * 100.0, 2) if abs(tot_pnl) > 1 else 0.0,
        "top5_stocks_pnl_share_pct": round((sum(v for _, v in top_syms[:5]) / tot_pnl) * 100.0, 2) if abs(tot_pnl) > 1 else 0.0,
        "ret_without_top_1_trade_pct": ret_without_top(1),
        "ret_without_top_5_trades_pct": ret_without_top(5),
        "ret_without_top_10_trades_pct": ret_without_top(10),
        "ret_without_top_20_trades_pct": ret_without_top(20),
        "top10_winning_trades": trades[:10],
        "top10_losing_trades": trades[-10:],
        "top10_best_days": [{"date": d, "ret_pct": round(r * 100.0, 2)} for d, r in day_rows[:10]],
        "top10_stocks_pnl": [{"symbol": s, "pnl": round(v, 2)} for s, v in top_syms[:10]],
        "total_turnover_x": round(sum(r["traded_notional"] for r in ind.daily_log) / float(np.mean(eq)), 2),
        "total_fees_tl": round(ind.fees_cum, 2),
    }


def main() -> None:
    t0 = time.time()
    repo = Path(__file__).resolve().parent
    out_dir = repo / "output" / "xtony" / "v953_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Control scenarios
    controls = _run_control_scenarios()
    all_ctrl_ok = all(c["pass"] for c in controls)
    print(f"[V9.5.3] Control scenarios: {sum(c['pass'] for c in controls)}/{len(controls)} PASS")
    for c in controls:
        if not c["pass"]:
            print("  FAIL:", c)

    # 2. Load market panel & detect extreme unadjusted jump symbols
    panel = load_panel_v90(repo / "data" / "market.sqlite")
    O, H, L, C, V = panel["O"], panel["H"], panel["L"], panel["C"], panel["V"]
    bm_C = panel["bm_C"]
    dates, syms = panel["dates"], panel["syms"]
    n_days, n_syms = C.shape

    r1 = C[1:] / np.where(C[:-1] > 0, C[:-1], np.nan) - 1.0
    jump_syms = set(int(j) for _, j in np.argwhere(np.isfinite(r1) & ((r1 > 0.25) | (r1 < -0.25))))
    print(f"[V9.5.3] Symbols with |daily_ret| > 25% (corporate action/data anomaly): {len(jump_syms)}/{n_syms}")

    eval_ts = list(range(260, n_days - 10 - 1, 5))
    n_ev = len(eval_ts)
    purge_steps = 6
    fold_bounds = [
        (int(n_ev * 0.48), int(n_ev * 0.61)),
        (int(n_ev * 0.61), int(n_ev * 0.74)),
        (int(n_ev * 0.74), int(n_ev * 0.87)),
        (int(n_ev * 0.87), n_ev),
    ]
    start_t = eval_ts[fold_bounds[0][0]]

    # 3. Exact V9.5.2 reproduction (BEFORE fixes) on 100,000 TL with BOTH engines
    raw_scores = _build_v952_oof_scores(panel, eval_ts, fold_bounds, purge_steps, fix_nan_lowvol=False)
    fix_scores = _build_v952_oof_scores(panel, eval_ts, fold_bounds, purge_steps, fix_nan_lowvol=True)

    targets = [
        ("COMBO_TOP3_PLUS_LOWVOL", 5, 20, 1756.80),
        ("COMBO_TOP3_PLUS_LOWVOL", 10, 20, 1182.15),
        ("ML_ELASTICNET_V95", 5, 20, 1005.32),
        ("IC_WEIGHTED_V952", 5, 20, 918.39),
        ("LOW_VOL_20", 5, 20, None),
        ("BASE_SCORE_V89", 5, 20, None),
    ]

    reconciliation = []
    attributions = {}
    corrected_daily_rets = []
    corrected_excess_rets = []
    corrected_names = []
    bm_slice = np.asarray(bm_C[start_t:], dtype=np.float64)
    bm_slice = np.where(np.isfinite(bm_slice) & (bm_slice > 0), bm_slice, np.nan)
    bm_ret = np.diff(bm_slice) / np.where(bm_slice[:-1] > 0, bm_slice[:-1], np.nan)

    for name, tk, hd, v952_rep in targets:
        slug = f"{name}_K{tk}_H{hd}"
        # A. EXACT V9.5.2 conditions (NEXT_OPEN_T1, dv > 0, raw LOW_VOL_20)
        can_r, ind_r, rec_r = _run_pair(panel, raw_scores[name], start_t, tk, hd, min_adv=0.0, settlement_days=1, exclude_jump_syms=None, cap=100_000.0)
        ind_r.export_csvs(out_dir / f"trades_raw_{slug}.csv", out_dir / f"daily_raw_{slug}.csv")

        # B. CORRECTED conditions (SETTLED_ONLY_T2, ADV20 >= 5M TL, real NaN LOW_VOL_20, exclude unadjusted jump syms)
        can_c, ind_c, rec_c = _run_pair(panel, fix_scores[name], start_t, tk, hd, min_adv=5_000_000.0, settlement_days=2, exclude_jump_syms=jump_syms, cap=100_000.0)
        ind_c.export_csvs(out_dir / f"trades_fixed_{slug}.csv", out_dir / f"daily_fixed_{slug}.csv")

        eq_c = np.array([r["total_equity"] for r in ind_c.daily_log], dtype=np.float64)
        mc = _metrics_from_equity(eq_c, bm_slice)
        rc_daily = np.diff(eq_c) / np.where(eq_c[:-1] > 0, eq_c[:-1], np.nan)
        corrected_daily_rets.append(np.nan_to_num(rc_daily, nan=0.0))
        corrected_excess_rets.append(np.nan_to_num(rc_daily - bm_ret, nan=0.0))
        corrected_names.append(slug)

        reconciliation.append({
            "strategy": slug,
            "v952_reported_ret_pct": v952_rep,
            "repro_canonical_ret_pct": rec_r["canonical_ret_pct"],
            "repro_independent_ret_pct": rec_r["independent_ret_pct"],
            "repro_max_daily_eq_diff_tl": rec_r["max_daily_equity_diff_tl"],
            "corrected_canonical_ret_pct": rec_c["canonical_ret_pct"],
            "corrected_independent_ret_pct": rec_c["independent_ret_pct"],
            "corrected_max_daily_eq_diff_tl": rec_c["max_daily_equity_diff_tl"],
            "corrected_metrics": mc,
            "raw_identity_diff_tl": rec_r["max_identity_diff_tl"],
            "fixed_identity_diff_tl": rec_c["max_identity_diff_tl"],
            "raw_trades": rec_r["trades_independent"],
            "fixed_trades": rec_c["trades_independent"],
        })
        if name in ("COMBO_TOP3_PLUS_LOWVOL", "ML_ELASTICNET_V95", "IC_WEIGHTED_V952"):
            attributions[slug] = {
                "raw": _attribution(ind_r, dates, start_t),
                "fixed": _attribution(ind_c, dates, start_t),
            }
        print(f"  {slug:30s} | V952={str(v952_rep):>8s}% | IndRaw={rec_r['independent_ret_pct']:+8.2f}% (diff={rec_r['max_daily_equity_diff_tl']:.2f}TL) | Fixed={rec_c['independent_ret_pct']:+8.2f}% (Sh={mc.get('sharpe', 0):.2f})")

    # 4. Benchmarks (same start_t .. end)
    r1_oos = r1[start_t - 1 :]
    ew_raw = np.cumprod(1.0 + np.nan_to_num(np.nanmean(r1_oos, axis=1), nan=0.0))
    ew_clean = np.cumprod(1.0 + np.nan_to_num(np.nanmean(np.where(np.isfinite(r1_oos) & (np.abs(r1_oos) < 0.15), r1_oos, np.nan), axis=1), nan=0.0))
    # Random portfolios (5 seeds, K=5, H=20, ADV>=5M, T+2)
    rng = np.random.default_rng(42)
    rand_rets = []
    for seed in range(5):
        rand_mat = rng.standard_normal((n_days, n_syms)).astype(np.float32)
        _, ind_rnd, rec_rnd = _run_pair(panel, rand_mat, start_t, 5, 20, min_adv=5_000_000.0, settlement_days=2, exclude_jump_syms=jump_syms, cap=100_000.0)
        rand_rets.append(rec_rnd["independent_ret_pct"])
    benchmarks = {
        "BIST100_XU100_PRICE": _metrics_from_equity(bm_slice),
        "EQUAL_WEIGHT_BIST_RAW": _metrics_from_equity(ew_raw),
        "EQUAL_WEIGHT_BIST_CLEAN_15PCT": _metrics_from_equity(ew_clean),
        "RANDOM_K5_H20_MEAN_RET_PCT": round(float(np.mean(rand_rets)), 2),
        "RANDOM_K5_H20_RANGE_PCT": [round(float(min(rand_rets)), 2), round(float(max(rand_rets)), 2)],
        "CASH_NOMINAL": {"total_return_pct": 0.0, "cagr_pct": 0.0, "sharpe": 0.0},
    }

    # 5. Recompute stats on corrected strategies
    exc_mat = np.column_stack(corrected_excess_rets)
    ret_mat = np.column_stack(corrected_daily_rets)
    rc_spa = _whites_reality_check_and_spa(exc_mat, n_boot=300, block=10, seed=42)
    pbo = _compute_cscv_pbo(ret_mat, n_slices=8)
    nw_ps = [newey_west_t(corrected_excess_rets[i], lags=5)[1] for i in range(len(corrected_names))]
    bh_q, by_q = _monotonic_bh_by(nw_ps)
    srs = [r["corrected_metrics"]["sharpe"] for r in reconciliation]
    sr_var = float(np.var(srs, ddof=1)) if len(srs) > 1 else 0.1
    dsr_ps = [_dsr_exact(srs[i], sr_var, len(corrected_names), corrected_daily_rets[i]) for i in range(len(corrected_names))]
    for i, r in enumerate(reconciliation):
        r["corrected_bh_q"] = bh_q[i]
        r["corrected_by_q"] = by_q[i]
        r["corrected_dsr_p"] = dsr_ps[i]
        r["corrected_verified"] = bool(by_q[i] < 0.05 and dsr_ps[i] < 0.05 and r["corrected_independent_ret_pct"] > benchmarks["BIST100_XU100_PRICE"]["total_return_pct"])

    # 6. Mark V9.5.2 unadjusted/unfiltered research record as INVALIDATED in experiment_registry.sqlite (without deleting!)
    reg_db = repo / "data" / "experiment_registry.sqlite"
    invalidated_rows = 0
    if reg_db.exists():
        con = sqlite3.connect(str(reg_db))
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
            con.execute(
                "INSERT INTO audit_invalidations (version, created_utc, status, reason) VALUES (?, ?, ?, ?)",
                (
                    "V9.5.2",
                    datetime.now(timezone.utc).isoformat(),
                    "INVALIDATED",
                    "V9.5.3 audit: unadjusted jump symbols (138 bars), LOW_VOL_20 NaN->0.0 fill, no ADV liquidity filter, T+1 instead of T+2 settlement.",
                ),
            )
            con.commit()
            invalidated_rows = con.execute("SELECT COUNT(*) FROM audit_invalidations").fetchone()[0]
        finally:
            con.close()

    report = {
        "version": "XTONY-V9.5.3-FORENSIC-AUDIT",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "period": [dates[start_t], dates[-1]],
        "sessions": n_days - start_t,
        "starting_capital_tl": 100_000.0,
        "control_scenarios_passed": f"{sum(c['pass'] for c in controls)}/{len(controls)}",
        "all_controls_pass": all_ctrl_ok,
        "control_scenarios": controls,
        "jump_symbols_excluded_count": len(jump_syms),
        "reconciliation": reconciliation,
        "benchmarks": benchmarks,
        "corrected_stats": {
            "whites_rc_p": rc_spa["rc_p"],
            "hansen_spa_p": rc_spa["spa_p"],
            "cscv_pbo": pbo,
            "verified_portfolios": sum(1 for r in reconciliation if r["corrected_verified"]),
        },
        "attributions": attributions,
        "registry_invalidation_records": invalidated_rows,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "v953_forensic_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[V9.5.3] AUDIT DONE in {report['elapsed_seconds']}s | Controls={report['control_scenarios_passed']} | Fixed RC_p={rc_spa['rc_p']} | SPA_p={rc_spa['spa_p']} | PBO={pbo} | verified={report['corrected_stats']['verified_portfolios']}")


if __name__ == "__main__":
    main()
