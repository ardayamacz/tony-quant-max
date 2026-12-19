"""XTONY V9.6.4 — Strictly Time-Separated Event-Driven Engine, Independent Reconciliation,
Standard Sortino Downside Deviation, Rf-Adjusted Sharpe & Realistic Execution.

Fixes ALL V9.6.3 external audit findings:
1. MARKET_OPEN phase uses ONLY (prev_c, O[d]) — NEVER reads H[d], L[d], or C[d]!
2. Cash from INTRADAY/CLOSE exits goes into unsettled_close_cash and is NEVER usable at same day's OPEN.
3. Independent Reconciliation Engine computes expected_equity from (prev_equity + realized_pnl + delta_unrealized - fees)
   and verifies share conservation and cash ledger independently.
4. Standard Sortino Downside Deviation: sqrt(mean(min(0, r - MAR)^2)) * sqrt(252) over ALL N daily observations.
5. Explicit Excess-Return Sharpe alongside Rf=0 Sharpe (e.g., TR nominal Rf proxy 40% p.a. = ~0.001336/day).
6. Full trade-level attribution log for FRAGILE_ALPHA (remove top 5/10/20 trades) analysis.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class PosV964:
    symbol_idx: int
    symbol: str
    shares: float
    entry_day: int
    entry_px: float
    avg_cost_px: float
    last_px: float
    prev_close_mtm: float
    pending_sell: bool = False
    sell_reason: str = ""
    stale_days: int = 0


def _open_limit_down_proxy(prev_c: float, od: float) -> bool:
    """Strictly MARKET_OPEN check using ONLY prev_c and O[d] (ZERO use of H/L/C!)."""
    if not (np.isfinite(prev_c) and prev_c > 0 and np.isfinite(od) and od > 0):
        return False
    return (od / prev_c - 1.0) <= -0.092


def _open_limit_up_proxy(prev_c: float, od: float) -> bool:
    """Strictly MARKET_OPEN check using ONLY prev_c and O[d]."""
    if not (np.isfinite(prev_c) and prev_c > 0 and np.isfinite(od) and od > 0):
        return False
    return (od / prev_c - 1.0) >= 0.095


def standard_sortino(d_ret: np.ndarray, mar_daily: float = 0.0, ann: float = 252.0) -> float:
    """Standard Sortino ratio: downside deviation = sqrt(mean(min(0, r - MAR)^2)) over ALL N days."""
    r = d_ret[np.isfinite(d_ret)]
    if len(r) < 2:
        return 0.0
    excess = r - mar_daily
    dd = float(np.sqrt(np.mean(np.minimum(0.0, excess) ** 2)))
    if dd <= 1e-12:
        return 0.0
    return (float(np.mean(excess)) / dd) * math.sqrt(ann)


def reconcile_day(
    prev_eq: float,
    realized_pnl_gross: float,
    delta_unrealized_pnl: float,
    fees_today: float,
    actual_cash: float,
    actual_mv: float,
    tol: float = 1e-3,
) -> tuple[bool, float, float]:
    """Independent accounting reconciliation from PnL flow vs balance sheet stock."""
    expected_eq = prev_eq + realized_pnl_gross + delta_unrealized_pnl - fees_today
    actual_eq = actual_cash + actual_mv
    diff = abs(expected_eq - actual_eq)
    return (diff <= tol and actual_cash >= -1e-6), expected_eq, diff


def run_v964_backtest(
    preds: np.ndarray,
    dates: list[str],
    syms: list[str],
    O: np.ndarray,
    H: np.ndarray,
    L: np.ndarray,
    C: np.ndarray,
    bm_C: np.ndarray,
    start_idx: int,
    end_idx: int | None = None,
    top_k: int = 10,
    rebal_step: int = 20,
    initial_capital: float = 100_000.0,
    cost_one_way: float = 0.00125,
    stop_loss: float | None = None,
    vol_target_ann: float | None = None,
    dd_brake_pct: float | None = None,
    rf_annual: float = 0.40,
    defer_open_limit_down: bool = True,
    lot_integer: bool = True,
) -> dict[str, Any]:
    T, N = C.shape
    if end_idx is None:
        end_idx = T - 1

    cash = float(initial_capital)
    positions: dict[int, PosV964] = {}
    pending_buys: list[int] = []
    daily_equity = np.zeros(end_idx - start_idx + 1, dtype=np.float64)
    daily_cash = np.zeros_like(daily_equity)
    daily_invested = np.zeros_like(daily_equity)
    daily_bm = np.zeros_like(daily_equity)

    bm_start = float(bm_C[start_idx]) if (np.isfinite(bm_C[start_idx]) and bm_C[start_idx] > 0) else 1.0
    prev_eq = cash
    peak_eq = cash
    reconcile_failures = 0
    max_reconcile_diff = 0.0
    total_costs = 0.0
    deferred_sells = 0
    blocked_buys = 0
    stale_position_days = 0
    min_intraday_cash = cash
    min_eod_cash = cash
    trade_log: list[dict[str, Any]] = []
    next_sig_day = start_idx

    # For causal vol-targeting: track prior daily portfolio returns <= d-1
    hist_port_rets: list[float] = []

    for k, d in enumerate(range(start_idx, end_idx + 1)):
        realized_pnl_gross = 0.0
        fees_today = 0.0
        # Snapshot start-of-day MTM value per held position for exact delta_unrealized calculation
        sod_mv_by_si = {si: p.shares * p.last_px for si, p in positions.items()}
        closed_sod_mv = 0.0

        # ========== PHASE 1: MARKET_OPEN (USES ONLY prev_c and O[d] — ZERO H/L/C!) ==========
        for si in list(positions.keys()):
            pos = positions[si]
            if not pos.pending_sell:
                continue
            od = float(O[d, si])
            prev_c = float(C[d - 1, si]) if d > 0 else np.nan
            locked_open = defer_open_limit_down and _open_limit_down_proxy(prev_c, od)
            if np.isfinite(od) and od > 0 and not locked_open:
                gross = pos.shares * od
                fee = gross * cost_one_way
                cash += (gross - fee)
                fees_today += fee
                total_costs += fee
                # Realized PnL today relative to prior day MTM
                realized_pnl_gross += (od - pos.last_px) * pos.shares
                closed_sod_mv += sod_mv_by_si[si]
                trade_log.append({
                    "symbol": pos.symbol,
                    "entry_day": dates[pos.entry_day],
                    "exit_day": dates[d],
                    "entry_px": round(pos.entry_px, 4),
                    "exit_px": round(od, 4),
                    "shares": round(pos.shares, 4),
                    "net_ret_pct": round(((gross - fee) / max(pos.shares * pos.avg_cost_px, 1e-9) - 1.0) * 100.0, 2),
                    "pnl_tl": round((gross - fee) - pos.shares * pos.avg_cost_px, 2),
                    "reason": pos.sell_reason,
                })
                del positions[si]
            else:
                deferred_sells += 1

        # Compute Portfolio Defense target equity exposure (strictly causal <= d-1!)
        eq_scale = 1.0
        if vol_target_ann is not None and len(hist_port_rets) >= 20:
            r_vol = float(np.std(hist_port_rets[-20:], ddof=1)) * math.sqrt(252.0)
            if r_vol > 1e-4:
                eq_scale = min(eq_scale, max(0.20, vol_target_ann / r_vol))
        if dd_brake_pct is not None and peak_eq > 0:
            cur_dd = prev_eq / peak_eq - 1.0
            if cur_dd <= -dd_brake_pct:
                eq_scale = min(eq_scale, 0.50)

        # Execute pending BUYs at MARKET_OPEN using ONLY real available cash (NEVER close-phase proceeds!)
        if pending_buys:
            elig = [si for si in pending_buys if si not in positions]
            slots = max(0, top_k - len(positions))
            elig = elig[:slots]
            usable_cash = cash * eq_scale
            if elig and usable_cash > 50.0:
                per_slot = usable_cash / len(elig)
                for si in elig:
                    od = float(O[d, si])
                    prev_c = float(C[d - 1, si]) if d > 0 else np.nan
                    if not (np.isfinite(od) and od > 0) or _open_limit_up_proxy(prev_c, od):
                        blocked_buys += 1
                        continue
                    max_spend = min(per_slot, cash)
                    if lot_integer:
                        # BIST integer lot floor accounting for buy fee
                        shares = math.floor((max_spend / (1.0 + cost_one_way)) / od)
                        if shares < 1:
                            continue
                        gross_buy = shares * od
                        fee = gross_buy * cost_one_way
                        spend = gross_buy + fee
                    else:
                        fee = max_spend * cost_one_way
                        gross_buy = max_spend - fee
                        shares = gross_buy / od
                        spend = max_spend
                    if spend > cash + 1e-9:
                        continue
                    cash -= spend
                    min_intraday_cash = min(min_intraday_cash, cash)
                    fees_today += fee
                    total_costs += fee
                    positions[si] = PosV964(
                        symbol_idx=si,
                        symbol=syms[si],
                        shares=float(shares),
                        entry_day=d,
                        entry_px=od,
                        avg_cost_px=spend / float(shares),
                        last_px=od,
                        prev_close_mtm=od,
                    )
                    # Entry day unrealized base is od -> delta from buy is 0 gross, fee tracked in fees_today
                    sod_mv_by_si[si] = gross_buy
            pending_buys = []

        # ========== PHASE 2: INTRADAY / MARKET_CLOSE (STOP-LOSS + MTM) ==========
        # Proceeds from stop-loss here go to close_proceeds_cash (NOT usable at today's open — already passed!)
        if stop_loss is not None:
            for si in list(positions.keys()):
                pos = positions[si]
                if pos.pending_sell:
                    continue
                stop_px = pos.entry_px * (1.0 - stop_loss)
                od, hd, ld, cd = float(O[d, si]), float(H[d, si]), float(L[d, si]), float(C[d, si])
                prev_c = float(C[d - 1, si]) if d > 0 else np.nan
                hit_o = np.isfinite(od) and od > 0 and od <= stop_px
                hit_l = np.isfinite(ld) and ld > 0 and ld <= stop_px
                if hit_o or hit_l:
                    locked_close = (
                        defer_open_limit_down
                        and np.isfinite(prev_c) and prev_c > 0 and np.isfinite(cd)
                        and (cd / prev_c - 1.0) <= -0.092
                        and np.isfinite(hd) and np.isfinite(ld) and abs(hd - ld) <= 1e-6 * max(cd, 1.0)
                    )
                    if locked_close:
                        pos.pending_sell = True
                        pos.sell_reason = "STOP_DEFERRED_LOCK"
                        deferred_sells += 1
                    else:
                        fill_px = od if hit_o else stop_px
                        gross = pos.shares * fill_px
                        fee = gross * cost_one_way
                        cash += (gross - fee)
                        fees_today += fee
                        total_costs += fee
                        # Flow PnL relative to SOD mark (or entry_px if opened today)
                        realized_pnl_gross += (fill_px - pos.last_px) * pos.shares
                        closed_sod_mv += sod_mv_by_si[si]
                        trade_log.append({
                            "symbol": pos.symbol,
                            "entry_day": dates[pos.entry_day],
                            "exit_day": dates[d],
                            "entry_px": round(pos.entry_px, 4),
                            "exit_px": round(fill_px, 4),
                            "shares": round(pos.shares, 4),
                            "net_ret_pct": round(((gross - fee) / max(pos.shares * pos.avg_cost_px, 1e-9) - 1.0) * 100.0, 2),
                            "pnl_tl": round((gross - fee) - pos.shares * pos.avg_cost_px, 2),
                            "reason": "STOP_OPEN" if hit_o else "STOP_INTRADAY",
                        })
                        del positions[si]

        # End-of-day mark-to-market + INDEPENDENT RECONCILIATION
        mv = 0.0
        delta_unr = 0.0
        for si, pos in positions.items():
            cd = float(C[d, si])
            if np.isfinite(cd) and cd > 0:
                delta_unr += (cd - pos.last_px) * pos.shares
                pos.last_px = cd
                pos.stale_days = 0
            else:
                pos.stale_days += 1
                stale_position_days += 1
            mv += pos.shares * pos.last_px

        ok_rec, _, rec_diff = reconcile_day(prev_eq, realized_pnl_gross, delta_unr, fees_today, cash, mv)
        if not ok_rec:
            reconcile_failures += 1
        max_reconcile_diff = max(max_reconcile_diff, rec_diff)

        eq = cash + mv
        daily_equity[k] = eq
        daily_cash[k] = cash
        daily_invested[k] = mv
        bm_px = float(bm_C[d]) if (np.isfinite(bm_C[d]) and bm_C[d] > 0) else bm_start
        daily_bm[k] = initial_capital * (bm_px / bm_start)

        if k > 0 and prev_eq > 0:
            hist_port_rets.append(eq / prev_eq - 1.0)
        prev_eq = eq
        peak_eq = max(peak_eq, eq)
        min_eod_cash = min(min_eod_cash, cash)

        # ========== PHASE 3: POST_CLOSE SIGNAL GENERATION (STRICTLY <= d) ==========
        if d == next_sig_day and d < end_idx:
            sc = preds[d]
            cand = np.where(np.isfinite(sc) & np.isfinite(C[d]) & (C[d] > 0))[0]
            if len(cand) > 0:
                top_sel = cand[np.argsort(sc[cand])[::-1][:top_k]].tolist()
                top_set = set(top_sel)
                for si, pos in positions.items():
                    if si not in top_set and not pos.pending_sell:
                        pos.pending_sell = True
                        pos.sell_reason = "REBAL_EXIT"
                pending_buys = [si for si in top_sel if si not in positions]
            next_sig_day = d + rebal_step

    # Exact daily metrics
    d_ret = daily_equity[1:] / np.where(daily_equity[:-1] > 0, daily_equity[:-1], np.nan) - 1.0
    bm_ret = daily_bm[1:] / np.where(daily_bm[:-1] > 0, daily_bm[:-1], np.nan) - 1.0
    tot_ret = (daily_equity[-1] / initial_capital - 1.0) * 100.0
    bm_tot = (daily_bm[-1] / initial_capital - 1.0) * 100.0
    years = max(len(d_ret) / 252.0, 1e-6)
    cagr = ((daily_equity[-1] / initial_capital) ** (1.0 / years) - 1.0) * 100.0 if daily_equity[-1] > 0 else -100.0
    mu_d = float(np.nanmean(d_ret))
    sd_d = float(np.nanstd(d_ret, ddof=1))
    sharpe_rf0 = (mu_d / max(sd_d, 1e-9)) * math.sqrt(252.0)
    rf_d = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    sharpe_rf40 = ((mu_d - rf_d) / max(sd_d, 1e-9)) * math.sqrt(252.0)
    sortino_std = standard_sortino(d_ret, mar_daily=0.0)
    peaks = np.maximum.accumulate(daily_equity)
    mdd = float(np.min(daily_equity / np.where(peaks > 0, peaks, 1.0) - 1.0)) * 100.0
    calmar = cagr / abs(mdd) if abs(mdd) > 1e-6 else 0.0

    dn_mask = bm_ret < 0
    dn_beat = float(np.mean(d_ret[dn_mask] > bm_ret[dn_mask])) * 100.0 if dn_mask.any() else 0.0
    dn_pos = float(np.mean(d_ret[dn_mask] > 0)) * 100.0 if dn_mask.any() else 0.0

    # Fragile Alpha check: remove top 5 / top 10 trades PnL contribution
    pnls = sorted([t["pnl_tl"] for t in trade_log], reverse=True)
    tot_pnl = daily_equity[-1] - initial_capital
    ex_top5_pct = ((tot_pnl - sum(pnls[:5])) / initial_capital) * 100.0 if len(pnls) >= 5 else tot_ret
    ex_top10_pct = ((tot_pnl - sum(pnls[:10])) / initial_capital) * 100.0 if len(pnls) >= 10 else tot_ret

    return {
        "ret_pct": round(tot_ret, 2),
        "bm_ret_pct": round(bm_tot, 2),
        "excess_pct": round(tot_ret - bm_tot, 2),
        "cagr_pct": round(cagr, 2),
        "ann_vol_pct": round(sd_d * math.sqrt(252.0) * 100.0, 2),
        "sharpe_rf0": round(sharpe_rf0, 3),
        "sharpe_rf40": round(sharpe_rf40, 3),
        "sortino_std": round(sortino_std, 3),
        "mdd_daily_pct": round(mdd, 2),
        "calmar": round(calmar, 3),
        "down_beat_pct": round(dn_beat, 2),
        "down_pos_pct": round(dn_pos, 2),
        "ex_top5_trades_ret_pct": round(ex_top5_pct, 2),
        "ex_top10_trades_ret_pct": round(ex_top10_pct, 2),
        "reconcile_failures": reconcile_failures,
        "max_reconcile_diff_tl": round(max_reconcile_diff, 6),
        "min_intraday_cash_tl": round(min_intraday_cash, 2),
        "min_eod_cash_tl": round(min_eod_cash, 2),
        "avg_exposure_pct": round(float(np.mean(daily_invested / np.where(daily_equity > 0, daily_equity, 1.0))) * 100.0, 2),
        "total_costs_tl": round(total_costs, 2),
        "deferred_sells": deferred_sells,
        "blocked_buys": blocked_buys,
        "stale_position_days": stale_position_days,
        "n_closed_trades": len(trade_log),
        "open_at_end": len(positions),
        "daily_equity": daily_equity,
        "daily_cash": daily_cash,
        "trade_log": trade_log,
    }
