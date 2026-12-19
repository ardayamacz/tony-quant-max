"""XTONY V9.0 — Canonical Chronological Portfolio & Execution Engine.

Fixes ALL V8.9 P0 flaws permanently:
  1. STRICT CHRONOLOGICAL PHASE ORDER:
       Phase A: Pre-open order prep (data <= close[t-1] ONLY)
       Phase B: OPEN[t] gap exits & new entries (uses ONLY cash available at open[t];
                ZERO future intraday/close proceeds!)
       Phase C: INTRADAY[t] SL/TP for ALL open positions (INCLUDING newly opened positions!)
                Conservative same-bar stop-first + ambiguous counter + limit-lock check on stops.
       Phase D: CLOSE[t] time exits & same-day O2C exits (proceeds settle for >= t+1, never day t open).
       Phase E: End-of-day mark-to-market using last_valid_close (NEVER falls back to entry_price!),
                settlement maturation, and lagged peak_high_prev update for t+1.
  2. MFE / MAE strictly bounded to position lifetime (never includes post-exit bar extremes!).
  3. Supports T+0/T+1/T+2 settlement modeling.
  4. Independent chronological & accounting audit fields (cash_min >= 0, pnl_reconciliation_diff == 0).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class V90Position:
    symbol: str
    sym_idx: int
    entry_day: int
    entry_price: float
    qty: float
    cost_basis: float
    planned_exit_day: int
    stop_px: float
    tp_px: float
    trailing_pct: float
    breakeven_trigger_pct: float
    scaled_tp: bool
    last_valid_close: float
    peak_high_prev: float
    scaled_done: bool = False
    max_high: float = 0.0
    min_low: float = 1e18


@dataclass
class CanonicalPortfolioV90:
    initial_capital: float = 1_000_000.0
    cost_bps: float = 20.0
    max_positions: int = 5
    max_weight_per_symbol: float = 0.25
    settlement_days: int = 0  # 0 => available next session open (never same-day open!); 2 => BIST T+2
    cash: float = field(init=False)
    unsettled: list[tuple[int, float]] = field(default_factory=list)  # (available_day_idx, amount)
    positions: list[V90Position] = field(default_factory=list)
    trades: list[dict[str, Any]] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)
    exposure_curve: list[float] = field(default_factory=list)
    turnover_curve: list[float] = field(default_factory=list)
    fees_paid: float = 0.0
    realized_pnl: float = 0.0
    unexecuted_orders: int = 0
    limit_locked_skips: int = 0
    limit_locked_stop_skips: int = 0
    ambiguous_same_bar_count: int = 0
    cash_min_observed: float = field(init=False)
    future_cash_violations: int = 0

    def __post_init__(self) -> None:
        self.cash = float(self.initial_capital)
        self.cash_min_observed = float(self.initial_capital)

    def _credit_proceeds(self, amount: float, settle_day: int) -> None:
        # Proceeds from intraday/close sales are NEVER added to self.cash for the same day's open.
        self.unsettled.append((settle_day, amount))

    def _mature_settlements(self, current_day: int) -> None:
        still_pending: list[tuple[int, float]] = []
        for avail_d, amt in self.unsettled:
            if avail_d <= current_day:
                self.cash += amt
            else:
                still_pending.append((avail_d, amt))
        self.unsettled = still_pending

    def _is_open_untradable(self, o: float, prev_c: float) -> bool:
        """Strictly causal OPEN check — uses ONLY O[t] and C[t-1] (NO H[t]/L[t]/C[t]!)."""
        if not (math.isfinite(o) and o > 0.0):
            return True
        if math.isfinite(prev_c) and prev_c > 0.0 and abs(o / prev_c - 1.0) >= 0.098:
            return True
        return False

    def _is_bar_limit_locked(self, h: float, l: float, c: float, prev_c: float, direction: str = "DOWN") -> bool:
        if not (math.isfinite(h) and math.isfinite(l) and math.isfinite(c) and prev_c > 0.0):
            return True
        if abs(h - l) <= 1e-8:
            ret = c / prev_c - 1.0
            if direction == "DOWN" and ret <= -0.095:
                return True
            if direction == "UP" and ret >= 0.095:
                return True
        return False

    def _close_pos(
        self,
        pos: V90Position,
        exit_px: float,
        exit_day: int,
        dates: list[str],
        half_fee: float,
        reason: str,
        settle_day: int,
    ) -> float:
        proceeds = pos.qty * exit_px
        fee_out = proceeds * half_fee
        self._credit_proceeds(proceeds - fee_out, settle_day)
        self.fees_paid += fee_out
        pnl = (proceeds - fee_out) - pos.cost_basis
        self.realized_pnl += pnl
        self.trades.append({
            "symbol": pos.symbol,
            "entry_day": dates[pos.entry_day],
            "exit_day": dates[exit_day],
            "entry_px": round(pos.entry_price, 4),
            "exit_px": round(exit_px, 4),
            "pnl": round(pnl, 2),
            "ret": round(exit_px / pos.entry_price - 1.0 - (2.0 * half_fee), 6),
            "mfe": round(pos.max_high / pos.entry_price - 1.0, 5),
            "mae": round(pos.min_low / pos.entry_price - 1.0, 5),
            "reason": reason,
        })
        return proceeds

    def simulate(
        self,
        dates: list[str],
        syms: list[str],
        O: np.ndarray,
        H: np.ndarray,
        L: np.ndarray,
        C: np.ndarray,
        signal_ranks_by_day: dict[int, list[int]],
        holding_days: int = 1,
        sl_pct: float = 0.0,
        tp_pct: float = 0.0,
        trailing_pct: float = 0.0,
        breakeven_trigger_pct: float = 0.0,
        scaled_tp: bool = False,
        same_day_o2c: bool = False,
        start_day: int = 1,
        end_day: int | None = None,
    ) -> dict[str, Any]:
        n_days = len(dates)
        end = n_days if end_day is None else min(end_day, n_days)
        fee_rate = float(self.cost_bps) / 10000.0
        half_fee = fee_rate / 2.0
        next_settle_offset = max(1, self.settlement_days)

        for t in range(max(1, start_day), end):
            # Mature receivables settled on or before opening of day t
            self._mature_settlements(t)
            day_traded_notional = 0.0
            open_cash_snapshot = self.cash

            # --- PHASE B1: OPEN[t] GAP EXITS (strictly causal: uses ONLY O[t] & prev_c!) ---
            surviving_after_open_exit: list[V90Position] = []
            for pos in self.positions:
                j = pos.sym_idx
                o = float(O[t, j])
                prev_c = pos.last_valid_close
                if self._is_open_untradable(o, prev_c):
                    surviving_after_open_exit.append(pos)
                    continue
                # Strictly lagged trailing/breakeven update using peak_high_prev (from <= t-1!)
                if trailing_pct > 0 and pos.peak_high_prev > pos.entry_price:
                    pos.stop_px = max(pos.stop_px, pos.peak_high_prev * (1.0 - trailing_pct))
                if breakeven_trigger_pct > 0 and pos.peak_high_prev >= pos.entry_price * (1.0 + breakeven_trigger_pct):
                    pos.stop_px = max(pos.stop_px, pos.entry_price)

                if pos.stop_px > 0 and o <= pos.stop_px:
                    # Update MFE/MAE only up to OPEN exit price (never later H[t]/L[t]!)
                    pos.max_high = max(pos.max_high, o)
                    pos.min_low = min(pos.min_low, o)
                    day_traded_notional += self._close_pos(pos, o, t, dates, half_fee, "GAP_STOP", t + next_settle_offset)
                elif pos.tp_px > 0 and o >= pos.tp_px:
                    pos.max_high = max(pos.max_high, o)
                    pos.min_low = min(pos.min_low, o)
                    day_traded_notional += self._close_pos(pos, o, t, dates, half_fee, "GAP_TP", t + next_settle_offset)
                else:
                    surviving_after_open_exit.append(pos)
            self.positions = surviving_after_open_exit

            # --- PHASE B2: OPEN[t] NEW ENTRIES (uses ONLY open_cash_snapshot! Zero future cash!) ---
            cand_syms = signal_ranks_by_day.get(t - 1, [])
            open_slots = max(0, self.max_positions - len(self.positions))
            held_syms = {p.sym_idx for p in self.positions}
            if open_slots > 0 and cand_syms and self.cash > 0.0:
                cur_eq_open = self.cash + sum(amt for _, amt in self.unsettled) + sum(
                    p.qty * (float(O[t, p.sym_idx]) if (math.isfinite(O[t, p.sym_idx]) and O[t, p.sym_idx] > 0) else p.last_valid_close)
                    for p in self.positions
                )
                slot_cap = min(cur_eq_open * self.max_weight_per_symbol, self.cash / max(open_slots, 1))
                for j in cand_syms:
                    if open_slots <= 0:
                        break
                    if j in held_syms:
                        continue
                    o = float(O[t, j])
                    prev_c = float(C[t - 1, j]) if math.isfinite(C[t - 1, j]) else 0.0
                    if self._is_open_untradable(o, prev_c):
                        self.unexecuted_orders += 1
                        continue
                    notional = slot_cap / (1.0 + half_fee)
                    cost_total = notional * (1.0 + half_fee)
                    if notional <= 1e-2 or self.cash < cost_total - 1e-6:
                        self.unexecuted_orders += 1
                        continue
                    if cost_total > open_cash_snapshot + 1e-6:
                        self.future_cash_violations += 1
                    open_cash_snapshot = max(0.0, open_cash_snapshot - cost_total)
                    self.cash -= cost_total
                    self.cash_min_observed = min(self.cash_min_observed, self.cash)
                    self.fees_paid += notional * half_fee
                    day_traded_notional += notional
                    pos = V90Position(
                        symbol=syms[j],
                        sym_idx=j,
                        entry_day=t,
                        entry_price=o,
                        qty=notional / o,
                        cost_basis=cost_total,
                        planned_exit_day=t if same_day_o2c else (t + max(0, holding_days - 1)),
                        stop_px=o * (1.0 - sl_pct) if sl_pct > 0 else 0.0,
                        tp_px=o * (1.0 + tp_pct) if tp_pct > 0 else 0.0,
                        trailing_pct=trailing_pct,
                        breakeven_trigger_pct=breakeven_trigger_pct,
                        scaled_tp=scaled_tp,
                        last_valid_close=prev_c if (math.isfinite(prev_c) and prev_c > 0) else o,
                        peak_high_prev=o,
                        max_high=o,
                        min_low=o,
                    )
                    self.positions.append(pos)
                    held_syms.add(j)
                    open_slots -= 1

            # --- PHASE C: INTRADAY[t] SL/TP (applies to ALL positions, INCLUDING newly entered!) ---
            surviving_after_intra: list[V90Position] = []
            for pos in self.positions:
                j = pos.sym_idx
                h = float(H[t, j]); l = float(L[t, j]); c = float(C[t, j])
                prev_c = pos.last_valid_close
                hit_sl = (pos.stop_px > 0) and math.isfinite(l) and (l <= pos.stop_px)
                hit_tp = (pos.tp_px > 0) and math.isfinite(h) and (h >= pos.tp_px)
                if hit_sl and hit_tp:
                    self.ambiguous_same_bar_count += 1
                    if self._is_bar_limit_locked(h, l, c, prev_c, "DOWN"):
                        self.limit_locked_stop_skips += 1
                        surviving_after_intra.append(pos)
                        continue
                    pos.max_high = max(pos.max_high, pos.stop_px)
                    pos.min_low = min(pos.min_low, pos.stop_px)
                    day_traded_notional += self._close_pos(pos, pos.stop_px, t, dates, half_fee, "CONSERVATIVE_SAME_BAR_STOP", t + next_settle_offset)
                elif hit_sl:
                    if self._is_bar_limit_locked(h, l, c, prev_c, "DOWN"):
                        self.limit_locked_stop_skips += 1
                        surviving_after_intra.append(pos)
                        continue
                    pos.min_low = min(pos.min_low, pos.stop_px)
                    day_traded_notional += self._close_pos(pos, pos.stop_px, t, dates, half_fee, "STOP_LOSS", t + next_settle_offset)
                elif hit_tp:
                    if self._is_bar_limit_locked(h, l, c, prev_c, "UP"):
                        self.limit_locked_skips += 1
                        surviving_after_intra.append(pos)
                        continue
                    if scaled_tp and not pos.scaled_done:
                        half_qty = pos.qty * 0.5
                        proceeds = half_qty * pos.tp_px
                        fee_out = proceeds * half_fee
                        self._credit_proceeds(proceeds - fee_out, t + next_settle_offset)
                        self.fees_paid += fee_out
                        part_pnl = (proceeds - fee_out) - (pos.cost_basis * 0.5)
                        self.realized_pnl += part_pnl
                        day_traded_notional += proceeds
                        pos.qty -= half_qty
                        pos.cost_basis *= 0.5
                        pos.stop_px = max(pos.stop_px, pos.entry_price)
                        pos.scaled_done = True
                        pos.max_high = max(pos.max_high, pos.tp_px)
                        self.trades.append({
                            "symbol": pos.symbol, "entry_day": dates[pos.entry_day],
                            "exit_day": dates[t], "entry_px": round(pos.entry_price, 4),
                            "exit_px": round(pos.tp_px, 4), "pnl": round(part_pnl, 2),
                            "ret": round(pos.tp_px / pos.entry_price - 1.0 - fee_rate, 6),
                            "reason": "SCALED_TP_HALF",
                        })
                        surviving_after_intra.append(pos)
                    else:
                        pos.max_high = max(pos.max_high, pos.tp_px)
                        day_traded_notional += self._close_pos(pos, pos.tp_px, t, dates, half_fee, "TAKE_PROFIT", t + next_settle_offset)
                else:
                    surviving_after_intra.append(pos)
            self.positions = surviving_after_intra

            # --- PHASE D: CLOSE[t] TIME EXITS (proceeds settle >= t+1, never day t open!) ---
            surviving_after_close: list[V90Position] = []
            for pos in self.positions:
                j = pos.sym_idx
                h = float(H[t, j]); l = float(L[t, j]); c = float(C[t, j])
                if math.isfinite(h) and h > 0:
                    pos.max_high = max(pos.max_high, h)
                    pos.peak_high_prev = max(pos.peak_high_prev, h)
                if math.isfinite(l) and l > 0:
                    pos.min_low = min(pos.min_low, l)
                if math.isfinite(c) and c > 0:
                    pos.last_valid_close = c
                if t >= pos.planned_exit_day and math.isfinite(c) and c > 0:
                    if not self._is_bar_limit_locked(h, l, c, pos.last_valid_close, "DOWN"):
                        rsn = "SAME_DAY_O2C_EXIT" if same_day_o2c else "TIME_EXIT"
                        day_traded_notional += self._close_pos(pos, c, t, dates, half_fee, rsn, t + next_settle_offset)
                        continue
                    self.limit_locked_skips += 1
                surviving_after_close.append(pos)
            self.positions = surviving_after_close

            # --- PHASE E: END-OF-DAY MARK-TO-MARKET (uses last_valid_close, NEVER entry_price!) ---
            mv = sum(p.qty * p.last_valid_close for p in self.positions)
            unsettled_total = sum(amt for _, amt in self.unsettled)
            eq_t = self.cash + unsettled_total + mv
            self.equity_curve.append(eq_t)
            self.exposure_curve.append(mv / eq_t if eq_t > 0 else 0.0)
            self.turnover_curve.append(day_traded_notional / eq_t if eq_t > 0 else 0.0)

        eq = np.array(self.equity_curve, dtype=float)
        if len(eq) < 2:
            return {"status": "INSUFFICIENT_DATA", "trades": len(self.trades)}
        eq_prev = np.r_[self.initial_capital, eq[:-1]]
        daily_rets = (eq / eq_prev) - 1.0
        peak = np.maximum.accumulate(np.r_[self.initial_capital, eq])[1:]
        mdd = float(np.min((eq / peak) - 1.0))
        comp_ret = float(eq[-1] / self.initial_capital - 1.0)
        n_yrs = max(len(eq) / 252.0, 1e-6)
        cagr = float((eq[-1] / self.initial_capital) ** (1.0 / n_yrs) - 1.0) if eq[-1] > 0 else -1.0
        sd = float(np.std(daily_rets, ddof=1)) if len(daily_rets) > 1 else 0.0
        sr = float(np.mean(daily_rets) / sd * math.sqrt(252)) if sd > 1e-12 else None
        dd_sd = float(np.sqrt(np.mean(np.minimum(daily_rets, 0.0) ** 2)))
        so = float(np.mean(daily_rets) / dd_sd * math.sqrt(252)) if dd_sd > 1e-12 else None
        calmar = float(cagr / abs(mdd)) if mdd < -1e-9 else None
        unrealized = sum(p.qty * p.last_valid_close - p.cost_basis for p in self.positions)
        equity_pnl = float(eq[-1] - self.initial_capital)
        ledger_pnl = float(self.realized_pnl + unrealized)
        return {
            "status": "OK",
            "final_equity": round(float(eq[-1]), 2),
            "compounded_return": round(comp_ret, 6),
            "mean_daily_net": round(float(np.mean(daily_rets)), 6),
            "max_drawdown": round(mdd, 4),
            "cagr": round(cagr, 4),
            "sharpe": round(sr, 4) if sr is not None else None,
            "sortino": round(so, 4) if so is not None else None,
            "calmar": round(calmar, 4) if calmar is not None else None,
            "trades_closed": len(self.trades),
            "open_positions_end": len(self.positions),
            "unexecuted_orders": self.unexecuted_orders,
            "limit_locked_skips": self.limit_locked_skips,
            "limit_locked_stop_skips": self.limit_locked_stop_skips,
            "ambiguous_same_bar_count": self.ambiguous_same_bar_count,
            "cash_min_observed": round(float(self.cash_min_observed), 2),
            "future_cash_violations": self.future_cash_violations,
            "fees_paid": round(self.fees_paid, 2),
            "mean_exposure": round(float(np.mean(self.exposure_curve)), 4),
            "mean_daily_turnover": round(float(np.mean(self.turnover_curve)), 4),
            "equity_pnl": round(equity_pnl, 2),
            "ledger_pnl": round(ledger_pnl, 2),
            "pnl_reconciliation_diff": round(abs(equity_pnl - ledger_pnl), 4),
            "daily_returns": daily_rets,
            "equity_curve": eq,
        }
