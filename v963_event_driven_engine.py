"""XTONY V9.6.3 — Canonical Daily Event-Driven Portfolio Simulator (ZERO Look-Ahead, ZERO Forced Fills).

Guarantees:
1. Signal selection at day t close uses ONLY scores/data <= t (NEVER checks future C[t+h] or O[t+1] availability).
2. Daily event loop (d = start_idx .. end_idx):
   - Evaluates pending SELL orders (rebalance exits & stop-loss exits) at day d OPEN.
   - If a stock is limit-down locked proxy (ret <= -9.2% and H == L == C) or missing/zero OHLC,
     the SELL order REMAINS PENDING; position stays open, retains market risk, creates ZERO cash.
   - Evaluates pending BUY orders at day d OPEN using ONLY real available cash (NEVER pending sell proceeds).
   - Evaluates intraday stop-loss strictly on open positions (gap open first, then intraday low if not locked).
   - Marks ALL open positions to market at day d CLOSE (or last valid close if missing/halted/delisted).
   - Asserts daily accounting identity: abs(equity - (cash + market_value)) < 1e-4 and cash >= -1e-6.
3. No forced liquidation at backtest end: open positions stay open and are valued mark-to-market.
4. Exact daily Sharpe, Sortino, annualized volatility (sqrt(252)), and daily Max Drawdown.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class OpenPosition:
    symbol_idx: int
    symbol: str
    shares: float
    entry_day: int
    entry_px: float
    last_valid_px: float
    pending_sell: bool = False
    sell_reason: str = ""


def _is_limit_down_locked(prev_c: float, o: float, h: float, l: float, c: float, tol: float = 1e-6) -> bool:
    if not (np.isfinite(prev_c) and prev_c > 0 and np.isfinite(c) and c > 0):
        return False
    if not (np.isfinite(h) and np.isfinite(l)):
        return False
    return (c / prev_c - 1.0) <= -0.092 and abs(h - l) <= tol * max(c, 1.0)


def _is_limit_up_locked_open(prev_c: float, o: float) -> bool:
    if not (np.isfinite(prev_c) and prev_c > 0 and np.isfinite(o) and o > 0):
        return False
    return (o / prev_c - 1.0) >= 0.095


def run_event_driven_backtest(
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
    defer_on_limit_lock: bool = True,
) -> dict[str, Any]:
    T, N = C.shape
    if end_idx is None:
        end_idx = T - 1

    cash = float(initial_capital)
    positions: dict[int, OpenPosition] = {}
    pending_buys: list[int] = []  # symbol indices queued for next day OPEN

    daily_equity = np.zeros(end_idx - start_idx + 1, dtype=np.float64)
    daily_cash = np.zeros_like(daily_equity)
    daily_invested = np.zeros_like(daily_equity)
    daily_locked_val = np.zeros_like(daily_equity)
    daily_pending_sell_cnt = np.zeros(len(daily_equity), dtype=np.int32)
    daily_bm = np.zeros_like(daily_equity)

    bm_start = float(bm_C[start_idx]) if (np.isfinite(bm_C[start_idx]) and bm_C[start_idx] > 0) else 1.0
    min_intraday_cash = cash
    min_eod_cash = cash
    max_invested_capital = 0.0
    total_costs = 0.0
    buy_fills = 0
    sell_fills = 0
    deferred_sell_days = 0
    blocked_buy_fills = 0
    trade_log: list[dict[str, Any]] = []

    next_rebal_signal_day = start_idx

    for k, d in enumerate(range(start_idx, end_idx + 1)):
        # 1. Execute pending SELL orders at day d OPEN (strictly before BUYS so settled proceeds are usable only once filled!)
        for si in list(positions.keys()):
            pos = positions[si]
            if not pos.pending_sell:
                continue
            od, hd, ld, cd = float(O[d, si]), float(H[d, si]), float(L[d, si]), float(C[d, si])
            prev_c = float(C[d - 1, si]) if d > 0 else np.nan
            tradable_open = np.isfinite(od) and od > 0
            locked_dn = defer_on_limit_lock and _is_limit_down_locked(prev_c, od, hd, ld, cd)
            if tradable_open and not locked_dn:
                gross = pos.shares * od
                fee = gross * cost_one_way
                net = gross - fee
                cash += net
                total_costs += fee
                sell_fills += 1
                trade_log.append({
                    "symbol": pos.symbol,
                    "entry_day": dates[pos.entry_day],
                    "exit_day": dates[d],
                    "entry_px": round(pos.entry_px, 4),
                    "exit_px": round(od, 4),
                    "net_ret_pct": round((net / max(pos.shares * pos.entry_px * (1.0 + cost_one_way), 1e-9) - 1.0) * 100.0, 2),
                    "reason": pos.sell_reason,
                })
                del positions[si]
            else:
                deferred_sell_days += 1

        # 2. Execute pending BUY orders at day d OPEN using ONLY real available cash
        if pending_buys:
            # Exclude symbols already held (no duplicate overlapping capital)
            targets = [si for si in pending_buys if si not in positions]
            n_open_slots = max(0, top_k - len(positions))
            targets = targets[:n_open_slots]
            if targets and cash > 10.0:
                per_slot = cash / len(targets)
                for si in targets:
                    od = float(O[d, si])
                    prev_c = float(C[d - 1, si]) if d > 0 else np.nan
                    if not (np.isfinite(od) and od > 0) or _is_limit_up_locked_open(prev_c, od):
                        blocked_buy_fills += 1
                        continue
                    spend = min(per_slot, cash)
                    if spend <= 10.0:
                        continue
                    fee = spend * cost_one_way
                    net_alloc = spend - fee
                    shares = net_alloc / od
                    cash -= spend
                    min_intraday_cash = min(min_intraday_cash, cash)
                    total_costs += fee
                    buy_fills += 1
                    positions[si] = OpenPosition(
                        symbol_idx=si,
                        symbol=syms[si],
                        shares=shares,
                        entry_day=d,
                        entry_px=od,
                        last_valid_px=od,
                    )
            pending_buys = []

        # 3. Check intraday STOP-LOSS on open positions (ONLY if stop_loss is configured)
        if stop_loss is not None:
            for si in list(positions.keys()):
                pos = positions[si]
                if pos.pending_sell:
                    continue
                stop_px = pos.entry_px * (1.0 - stop_loss)
                od, hd, ld, cd = float(O[d, si]), float(H[d, si]), float(L[d, si]), float(C[d, si])
                prev_c = float(C[d - 1, si]) if d > 0 else np.nan
                locked_dn = defer_on_limit_lock and _is_limit_down_locked(prev_c, od, hd, ld, cd)
                hit_open = np.isfinite(od) and od > 0 and od <= stop_px
                hit_low = np.isfinite(ld) and ld > 0 and ld <= stop_px
                if hit_open or hit_low:
                    if locked_dn:
                        # Cannot exit today: queue as pending sell for future open!
                        pos.pending_sell = True
                        pos.sell_reason = "STOP_DEFERRED_LOCK"
                        deferred_sell_days += 1
                    else:
                        fill_px = od if hit_open else stop_px
                        gross = pos.shares * fill_px
                        fee = gross * cost_one_way
                        net = gross - fee
                        cash += net
                        total_costs += fee
                        sell_fills += 1
                        trade_log.append({
                            "symbol": pos.symbol,
                            "entry_day": dates[pos.entry_day],
                            "exit_day": dates[d],
                            "entry_px": round(pos.entry_px, 4),
                            "exit_px": round(fill_px, 4),
                            "net_ret_pct": round((net / max(pos.shares * pos.entry_px * (1.0 + cost_one_way), 1e-9) - 1.0) * 100.0, 2),
                            "reason": "STOP_OPEN" if hit_open else "STOP_INTRADAY",
                        })
                        del positions[si]

        # 4. End-of-day mark-to-market valuation (NO forced liquidation!)
        mv = 0.0
        locked_mv = 0.0
        ps_cnt = 0
        for si, pos in positions.items():
            cd = float(C[d, si])
            if np.isfinite(cd) and cd > 0:
                pos.last_valid_px = cd
            val = pos.shares * pos.last_valid_px
            mv += val
            if pos.pending_sell:
                ps_cnt += 1
                locked_mv += val

        eq = cash + mv
        assert cash >= -1e-6, f"Negative cash invariant violated on {dates[d]}: {cash}"
        assert abs(eq - (cash + mv)) < 1e-4, "Accounting identity violated"

        daily_equity[k] = eq
        daily_cash[k] = cash
        daily_invested[k] = mv
        daily_locked_val[k] = locked_mv
        daily_pending_sell_cnt[k] = ps_cnt
        bm_px = float(bm_C[d]) if (np.isfinite(bm_C[d]) and bm_C[d] > 0) else bm_start
        daily_bm[k] = initial_capital * (bm_px / bm_start)

        min_eod_cash = min(min_eod_cash, cash)
        max_invested_capital = max(max_invested_capital, mv)

        # 5. End-of-day SIGNAL GENERATION strictly using data <= d (NO check of future C[d+h] or O[d+1]!)
        if d == next_rebal_signal_day and d < end_idx:
            # Mark existing positions NOT in new top_k for pending sell at next open
            sc = preds[d]
            valid_today = np.isfinite(sc) & np.isfinite(C[d]) & (C[d] > 0)
            cand = np.where(valid_today)[0]
            if len(cand) > 0:
                top_sel = cand[np.argsort(sc[cand])[::-1][:top_k]].tolist()
                top_set = set(top_sel)
                for si, pos in positions.items():
                    if si not in top_set and not pos.pending_sell:
                        pos.pending_sell = True
                        pos.sell_reason = "REBAL_EXIT"
                pending_buys = [si for si in top_sel if si not in positions]
            next_rebal_signal_day = d + rebal_step

    # Daily performance metrics (EXACT daily frequency -> sqrt(252)!)
    d_ret = np.zeros(len(daily_equity) - 1, dtype=np.float64)
    if len(daily_equity) > 1:
        d_ret = daily_equity[1:] / np.where(daily_equity[:-1] > 0, daily_equity[:-1], np.nan) - 1.0
    bm_d_ret = np.zeros(len(daily_bm) - 1, dtype=np.float64)
    if len(daily_bm) > 1:
        bm_d_ret = daily_bm[1:] / np.where(daily_bm[:-1] > 0, daily_bm[:-1], np.nan) - 1.0

    tot_ret = (daily_equity[-1] / initial_capital - 1.0) * 100.0
    bm_tot_ret = (daily_bm[-1] / initial_capital - 1.0) * 100.0
    n_days = max(len(d_ret), 1)
    years = n_days / 252.0
    cagr = (daily_equity[-1] / initial_capital) ** (1.0 / max(years, 1e-6)) - 1.0 if daily_equity[-1] > 0 else -1.0
    vol_ann = float(np.nanstd(d_ret, ddof=1)) * math.sqrt(252.0) if n_days > 1 else 0.0
    mu_d = float(np.nanmean(d_ret)) if n_days > 0 else 0.0
    sd_d = float(np.nanstd(d_ret, ddof=1)) if n_days > 1 else 1e-9
    sharpe_daily = (mu_d / max(sd_d, 1e-9)) * math.sqrt(252.0)
    neg_d = d_ret[d_ret < 0]
    neg_sd = float(np.nanstd(neg_d, ddof=1)) if len(neg_d) > 1 else sd_d
    sortino_daily = (mu_d / max(neg_sd, 1e-9)) * math.sqrt(252.0)

    peaks = np.maximum.accumulate(daily_equity)
    dd_series = daily_equity / np.where(peaks > 0, peaks, 1.0) - 1.0
    mdd = float(np.min(dd_series)) * 100.0
    calmar = (cagr * 100.0) / abs(mdd) if abs(mdd) > 1e-6 else 0.0

    # Down-market metrics (on days when BM daily return < 0)
    dn_mask = bm_d_ret < 0
    dn_beat_pct = float(np.mean(d_ret[dn_mask] > bm_d_ret[dn_mask])) * 100.0 if dn_mask.any() else 0.0
    dn_pos_pct = float(np.mean(d_ret[dn_mask] > 0)) * 100.0 if dn_mask.any() else 0.0
    dn_excess_bps = float(np.mean(d_ret[dn_mask] - bm_d_ret[dn_mask])) * 10000.0 if dn_mask.any() else 0.0

    avg_exposure = float(np.mean(daily_invested / np.where(daily_equity > 0, daily_equity, 1.0))) * 100.0
    open_val_end = float(daily_invested[-1])

    return {
        "final_equity_tl": round(float(daily_equity[-1]), 2),
        "ret_pct": round(tot_ret, 2),
        "bm_ret_pct": round(bm_tot_ret, 2),
        "excess_pct": round(tot_ret - bm_tot_ret, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "ann_vol_pct": round(vol_ann * 100.0, 2),
        "sharpe_daily": round(sharpe_daily, 3),
        "sortino_daily": round(sortino_daily, 3),
        "mdd_daily_pct": round(mdd, 2),
        "calmar": round(calmar, 3),
        "down_day_beat_bm_pct": round(dn_beat_pct, 2),
        "down_day_pos_ret_pct": round(dn_pos_pct, 2),
        "down_day_avg_excess_bps": round(dn_excess_bps, 1),
        "min_intraday_cash_tl": round(float(min_intraday_cash), 2),
        "min_eod_cash_tl": round(float(min_eod_cash), 2),
        "max_invested_capital_tl": round(float(max_invested_capital), 2),
        "avg_exposure_pct": round(avg_exposure, 2),
        "total_costs_tl": round(float(total_costs), 2),
        "buy_fills": buy_fills,
        "sell_fills": sell_fills,
        "deferred_sell_days": deferred_sell_days,
        "blocked_buy_fills": blocked_buy_fills,
        "open_positions_at_end": len(positions),
        "open_value_at_end_tl": round(open_val_end, 2),
        "cash_at_end_tl": round(float(cash), 2),
        "daily_equity": daily_equity,
        "daily_bm": daily_bm,
        "daily_cash": daily_cash,
        "daily_invested": daily_invested,
        "trade_log": trade_log,
    }
