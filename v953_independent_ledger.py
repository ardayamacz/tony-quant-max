"""XTONY V9.5.3 — Completely Independent, Transparent Portfolio Accounting Engine.

Zero shared code with `CanonicalPortfolioV91` or `v90_canonical_portfolio`.
Default starting capital: 100,000.00 TL.
Explicitly logs every trade and daily accounting row for forensic audit:
  - signal_date, signal_time (e.g. '18:10 TRT')
  - order_date, order_time (e.g. '09:55 TRT')
  - buy_price, buy_qty, sell_price, sell_qty
  - tx_cost (buy_fee + sell_fee)
  - cash_before, cash_after
  - open_market_value, realized_pnl, unrealized_pnl, total_equity
  - accounting_identity_diff = total_equity - (initial_capital + realized_pnl + unrealized_pnl)
  - gross_exposure_ratio = open_market_value / total_equity
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class IndPosition:
    symbol: str
    sym_idx: int
    signal_day_idx: int
    entry_day_idx: int
    entry_price: float
    qty: float
    buy_fee: float
    cost_basis: float  # qty * entry_price + buy_fee
    planned_exit_day_idx: int
    last_close: float
    prev_close: float


@dataclass
class IndependentLedger:
    initial_capital: float = 100_000.0
    cost_bps: float = 20.0
    max_positions: int = 5
    max_weight: float = 0.20
    settlement_days: int = 1  # 1 = T+1 (matches NEXT_OPEN_T1), 2 = T+2 (BIST settled)
    limit_pct_open: float = 0.098
    limit_pct_close: float = 0.095
    div_events: dict[tuple[int, int], float] = field(default_factory=dict)  # (t, sym_idx) -> cash div per share
    split_events: dict[tuple[int, int], float] = field(default_factory=dict)  # (t, sym_idx) -> split ratio (e.g. 2.0)

    cash: float = field(init=False)
    unsettled: list[tuple[int, float]] = field(default_factory=list)
    positions: list[IndPosition] = field(default_factory=list)
    trade_log: list[dict[str, Any]] = field(default_factory=list)
    daily_log: list[dict[str, Any]] = field(default_factory=list)
    realized_pnl_cum: float = 0.0
    fees_cum: float = 0.0
    dividends_cum: float = 0.0
    max_concurrent_positions: int = 0
    max_gross_exposure: float = 0.0
    min_cash_observed: float = field(init=False)
    max_identity_diff: float = 0.0
    negative_cash_violations: int = 0
    leverage_violations: int = 0

    def __post_init__(self) -> None:
        self.cash = float(self.initial_capital)
        self.min_cash_observed = float(self.initial_capital)

    def _open_untradable(self, o: float, prev_c: float) -> bool:
        if not (math.isfinite(o) and o > 0.0):
            return True
        if math.isfinite(prev_c) and prev_c > 0.0 and abs(o / prev_c - 1.0) >= self.limit_pct_open:
            return True
        return False

    def _close_limit_down_locked(self, h: float, l: float, c: float, prev_c: float) -> bool:
        if not (math.isfinite(h) and math.isfinite(l) and math.isfinite(c) and math.isfinite(prev_c) and prev_c > 0.0):
            return True
        return abs(h - l) <= 1e-8 and (c / prev_c - 1.0) <= -self.limit_pct_close

    def step(
        self,
        t: int,
        dates: list[str],
        syms: list[str],
        O: np.ndarray,
        H: np.ndarray,
        L: np.ndarray,
        C: np.ndarray,
        cand_syms: list[int],
        holding_days: int = 20,
    ) -> dict[str, Any]:
        half_fee = (self.cost_bps / 10000.0) * 0.5
        traded_notional = 0.0

        # 0. Mature settlements available on morning of day t
        still: list[tuple[int, float]] = []
        for avail_t, amt in self.unsettled:
            if avail_t <= t:
                self.cash += amt
            else:
                still.append((avail_t, amt))
        self.unsettled = still

        # 0b. Apply corporate actions (splits & cash dividends) on open of day t
        for pos in self.positions:
            key = (t, pos.sym_idx)
            if key in self.split_events:
                ratio = float(self.split_events[key])
                if ratio > 0:
                    pos.qty *= ratio
                    pos.entry_price /= ratio
                    pos.last_close /= ratio
                    pos.prev_close /= ratio
            if key in self.div_events:
                div_cash = float(self.div_events[key]) * pos.qty
                self.cash += div_cash
                self.dividends_cum += div_cash
                self.realized_pnl_cum += div_cash

        # 1. OPEN[t] new entries using ONLY settled cash available at open[t]
        open_slots = max(0, self.max_positions - len(self.positions))
        held = {p.sym_idx for p in self.positions}
        if open_slots > 0 and cand_syms and self.cash > 0.0:
            unsettled_sum = sum(a for _, a in self.unsettled)
            mv_open = sum(
                p.qty * (float(O[t, p.sym_idx]) if (math.isfinite(O[t, p.sym_idx]) and O[t, p.sym_idx] > 0) else p.last_close)
                for p in self.positions
            )
            eq_open = self.cash + unsettled_sum + mv_open
            slot_budget = min(eq_open * self.max_weight, self.cash / max(open_slots, 1))
            for j in cand_syms:
                if open_slots <= 0:
                    break
                if j in held:
                    continue
                o = float(O[t, j])
                prev_c = float(C[t - 1, j]) if (t > 0 and math.isfinite(C[t - 1, j])) else 0.0
                if self._open_untradable(o, prev_c):
                    continue
                notional = slot_budget / (1.0 + half_fee)
                buy_fee = notional * half_fee
                total_debit = notional + buy_fee
                if notional <= 1e-2 or self.cash < total_debit - 1e-6:
                    continue
                cash_before = self.cash
                self.cash -= total_debit
                self.min_cash_observed = min(self.min_cash_observed, self.cash)
                if self.cash < -1e-5:
                    self.negative_cash_violations += 1
                self.fees_cum += buy_fee
                traded_notional += notional
                init_prev = prev_c if prev_c > 0 else o
                self.positions.append(IndPosition(
                    symbol=syms[j],
                    sym_idx=int(j),
                    signal_day_idx=max(0, t - 1),
                    entry_day_idx=t,
                    entry_price=o,
                    qty=notional / o,
                    buy_fee=buy_fee,
                    cost_basis=total_debit,
                    planned_exit_day_idx=t + max(0, holding_days - 1),
                    last_close=init_prev,
                    prev_close=init_prev,
                ))
                held.add(j)
                open_slots -= 1

        # 2. CLOSE[t] mark-to-market and planned time exits
        survivors: list[IndPosition] = []
        for pos in self.positions:
            j = pos.sym_idx
            h = float(H[t, j]); l = float(L[t, j]); c = float(C[t, j])
            prev_c_for_lock = pos.last_close
            if math.isfinite(c) and c > 0:
                pos.prev_close = prev_c_for_lock
                pos.last_close = c
            if t >= pos.planned_exit_day_idx and math.isfinite(c) and c > 0:
                if not self._close_limit_down_locked(h, l, c, prev_c_for_lock):
                    gross_proceeds = pos.qty * c
                    sell_fee = gross_proceeds * half_fee
                    net_proceeds = gross_proceeds - sell_fee
                    cash_before = self.cash
                    self.unsettled.append((t + self.settlement_days, net_proceeds))
                    self.fees_cum += sell_fee
                    traded_notional += gross_proceeds
                    pnl = net_proceeds - pos.cost_basis
                    self.realized_pnl_cum += pnl
                    self.trade_log.append({
                        "symbol": pos.symbol,
                        "signal_date": dates[pos.signal_day_idx],
                        "signal_time": "18:10 TRT",
                        "order_date": dates[pos.entry_day_idx],
                        "order_time": "09:55 TRT",
                        "exit_date": dates[t],
                        "exit_time": "18:05 TRT",
                        "buy_price": round(pos.entry_price, 6),
                        "buy_qty": round(pos.qty, 6),
                        "sell_price": round(c, 6),
                        "sell_qty": round(pos.qty, 6),
                        "tx_cost": round(pos.buy_fee + sell_fee, 4),
                        "cash_before_sell": round(cash_before, 2),
                        "unsettled_added": round(net_proceeds, 2),
                        "realized_pnl": round(pnl, 2),
                        "ret_pct": round((c / pos.entry_price - 1.0 - 2.0 * half_fee) * 100.0, 4),
                        "reason": "TIME_EXIT",
                    })
                    continue
            survivors.append(pos)
        self.positions = survivors

        # 3. End-of-day balance sheet & accounting identity check
        mv_eod = sum(p.qty * p.last_close for p in self.positions)
        unsettled_eod = sum(a for _, a in self.unsettled)
        unrealized_eod = sum(p.qty * p.last_close - p.cost_basis for p in self.positions)
        eq_eod = self.cash + unsettled_eod + mv_eod
        identity_diff = abs(eq_eod - (self.initial_capital + self.realized_pnl_cum + unrealized_eod))
        self.max_identity_diff = max(self.max_identity_diff, identity_diff)
        gross_exp = (mv_eod / eq_eod) if eq_eod > 0 else 0.0
        self.max_concurrent_positions = max(self.max_concurrent_positions, len(self.positions))
        self.max_gross_exposure = max(self.max_gross_exposure, gross_exp)
        if gross_exp > 1.0001:
            self.leverage_violations += 1

        row = {
            "date": dates[t],
            "cash": round(self.cash, 2),
            "unsettled": round(unsettled_eod, 2),
            "open_market_value": round(mv_eod, 2),
            "realized_pnl_cum": round(self.realized_pnl_cum, 2),
            "unrealized_pnl": round(unrealized_eod, 2),
            "total_equity": round(eq_eod, 2),
            "open_positions": len(self.positions),
            "gross_exposure": round(gross_exp, 6),
            "traded_notional": round(traded_notional, 2),
            "identity_diff": round(identity_diff, 8),
        }
        self.daily_log.append(row)
        return row

    def export_csvs(self, trade_path: Path, daily_path: Path) -> None:
        trade_path.parent.mkdir(parents=True, exist_ok=True)
        if self.trade_log:
            with trade_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(self.trade_log[0].keys()))
                w.writeheader()
                w.writerows(self.trade_log)
        if self.daily_log:
            with daily_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(self.daily_log[0].keys()))
                w.writeheader()
                w.writerows(self.daily_log)
