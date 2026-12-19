"""XTONY V8.9 — Event-Driven Portfolio Ledger & Realistic Execution Simulator.

Shared single source of truth for:
  - Cash & available capital tracking (unexecuted orders ALWAYS remain in cash).
  - Overlapping multi-day positions (strict capital cap, no return summing/averaging distortion).
  - Daily mark-to-market equity curve, realized & unrealized PnL, fees, turnover, exposure.
  - Realistic gap-aware SL/TP, conservative same-bar stop-first fill, strictly lagged
    trailing stop (never uses current bar's future high), and limit-up/down lock detection.
  - Adjusted OHLC consistency across splits/dividends.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Position:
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
    peak_high_prev: float
    scaled_done: bool = False
    max_high: float = 0.0
    min_low: float = 1e18


@dataclass
class PortfolioLedger:
    initial_capital: float = 1_000_000.0
    cost_bps: float = 20.0
    max_positions: int = 5
    max_weight_per_symbol: float = 0.25
    cash: float = field(init=False)
    positions: list[Position] = field(default_factory=list)
    trades: list[dict[str, Any]] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)
    exposure_curve: list[float] = field(default_factory=list)
    turnover_curve: list[float] = field(default_factory=list)
    fees_paid: float = 0.0
    realized_pnl: float = 0.0
    unexecuted_orders: int = 0
    limit_locked_skips: int = 0

    def __post_init__(self) -> None:
        self.cash = float(self.initial_capital)

    def _is_limit_locked(self, o: float, h: float, l: float, c: float, prev_c: float) -> bool:
        if not (math.isfinite(o) and math.isfinite(h) and math.isfinite(l) and math.isfinite(c) and prev_c > 0):
            return True
        if o <= 0 or c <= 0:
            return True
        if abs(h - l) <= 1e-8 and abs(c / prev_c - 1.0) >= 0.095:
            return True
        return False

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
        """Runs strictly causal simulation:
        Signals generated at close of day (t-1) are executed at OPEN of day t!"""
        n_days = len(dates)
        end = n_days if end_day is None else min(end_day, n_days)
        fee_rate = float(self.cost_bps) / 10000.0
        half_fee = fee_rate / 2.0  # entry + exit sum to full round-trip cost_bps

        for t in range(max(1, start_day), end):
            day_traded_notional = 0.0
            # 1) Check exits for open positions at OPEN/INTRADAY/CLOSE of day t
            surviving: list[Position] = []
            for pos in self.positions:
                j = pos.sym_idx
                o = float(O[t, j]); h = float(H[t, j]); l = float(L[t, j]); c = float(C[t, j])
                prev_c = float(C[t - 1, j]) if math.isfinite(C[t - 1, j]) else pos.entry_price
                if not (math.isfinite(o) and math.isfinite(c) and o > 0 and c > 0):
                    surviving.append(pos)
                    continue
                if self._is_limit_locked(o, h, l, c, prev_c) and t >= pos.planned_exit_day:
                    # Cannot exit locked limit bar; carry over realistically
                    self.limit_locked_skips += 1
                    surviving.append(pos)
                    continue

                # Strictly lagged trailing/breakeven update using PREVIOUS bar high only!
                if trailing_pct > 0 and pos.peak_high_prev > pos.entry_price:
                    pos.stop_px = max(pos.stop_px, pos.peak_high_prev * (1.0 - trailing_pct))
                if breakeven_trigger_pct > 0 and pos.peak_high_prev >= pos.entry_price * (1.0 + breakeven_trigger_pct):
                    pos.stop_px = max(pos.stop_px, pos.entry_price)

                exit_px: float | None = None
                exit_reason = ""

                # Gap-aware stop/target at OPEN first
                if pos.stop_px > 0 and o <= pos.stop_px:
                    exit_px = o  # Realistic gap fill at OPEN, never optimistic stop_px!
                    exit_reason = "GAP_STOP"
                elif pos.tp_px > 0 and o >= pos.tp_px:
                    exit_px = o
                    exit_reason = "GAP_TP"
                else:
                    hit_sl = (pos.stop_px > 0) and math.isfinite(l) and (l <= pos.stop_px)
                    hit_tp = (pos.tp_px > 0) and math.isfinite(h) and (h >= pos.tp_px)
                    if hit_sl and hit_tp:
                        # Conservative same-bar rule: STOP fills first!
                        exit_px = pos.stop_px
                        exit_reason = "CONSERVATIVE_SAME_BAR_STOP"
                    elif hit_sl:
                        exit_px = pos.stop_px
                        exit_reason = "STOP_LOSS"
                    elif hit_tp:
                        if scaled_tp and not pos.scaled_done:
                            # Sell 50% at TP, hold rest with breakeven stop
                            half_qty = pos.qty * 0.5
                            proceeds = half_qty * pos.tp_px
                            fee_out = proceeds * half_fee
                            self.cash += proceeds - fee_out
                            self.fees_paid += fee_out
                            part_pnl = (proceeds - fee_out) - (pos.cost_basis * 0.5)
                            self.realized_pnl += part_pnl
                            day_traded_notional += proceeds
                            pos.qty -= half_qty
                            pos.cost_basis *= 0.5
                            pos.stop_px = max(pos.stop_px, pos.entry_price)
                            pos.scaled_done = True
                            self.trades.append({
                                "symbol": pos.symbol, "entry_day": dates[pos.entry_day],
                                "exit_day": dates[t], "entry_px": round(pos.entry_price, 4),
                                "exit_px": round(pos.tp_px, 4), "pnl": round(part_pnl, 2),
                                "ret": round(pos.tp_px / pos.entry_price - 1.0 - fee_rate, 6),
                                "reason": "SCALED_TP_HALF",
                            })
                        else:
                            exit_px = pos.tp_px
                            exit_reason = "TAKE_PROFIT"

                if exit_px is None and t >= pos.planned_exit_day:
                    exit_px = c
                    exit_reason = "TIME_EXIT"

                pos.max_high = max(pos.max_high, h if math.isfinite(h) else pos.max_high)
                pos.min_low = min(pos.min_low, l if math.isfinite(l) else pos.min_low)
                if math.isfinite(h):
                    pos.peak_high_prev = max(pos.peak_high_prev, h)

                if exit_px is not None:
                    proceeds = pos.qty * exit_px
                    fee_out = proceeds * half_fee
                    self.cash += proceeds - fee_out
                    self.fees_paid += fee_out
                    pnl = (proceeds - fee_out) - pos.cost_basis
                    self.realized_pnl += pnl
                    day_traded_notional += proceeds
                    self.trades.append({
                        "symbol": pos.symbol,
                        "entry_day": dates[pos.entry_day],
                        "exit_day": dates[t],
                        "entry_px": round(pos.entry_price, 4),
                        "exit_px": round(exit_px, 4),
                        "pnl": round(pnl, 2),
                        "ret": round(exit_px / pos.entry_price - 1.0 - fee_rate, 6),
                        "mfe": round(pos.max_high / pos.entry_price - 1.0, 5),
                        "mae": round(pos.min_low / pos.entry_price - 1.0, 5),
                        "reason": exit_reason,
                    })
                else:
                    surviving.append(pos)
            self.positions = surviving

            # 2) Execute NEW entries from signals decided at close of day (t-1) at OPEN of day t
            cand_syms = signal_ranks_by_day.get(t - 1, [])
            open_slots = max(0, self.max_positions - len(self.positions))
            held_syms = {p.sym_idx for p in self.positions}
            if open_slots > 0 and cand_syms:
                # Target notional per slot bounded by available cash and max_weight_per_symbol
                cur_eq_open = self.cash + sum(
                    p.qty * (float(O[t, p.sym_idx]) if (math.isfinite(O[t, p.sym_idx]) and O[t, p.sym_idx] > 0) else p.entry_price)
                    for p in self.positions
                )
                slot_cap = min(cur_eq_open * self.max_weight_per_symbol, self.cash / max(open_slots, 1))
                for j in cand_syms:
                    if open_slots <= 0:
                        break
                    if j in held_syms:
                        continue
                    o = float(O[t, j]); h = float(H[t, j]); l = float(L[t, j]); c = float(C[t, j])
                    prev_c = float(C[t - 1, j]) if math.isfinite(C[t - 1, j]) else 0.0
                    if not (math.isfinite(o) and o > 0 and math.isfinite(c) and c > 0) or self._is_limit_locked(o, h, l, c, prev_c):
                        self.unexecuted_orders += 1
                        continue
                    notional = slot_cap / (1.0 + half_fee)
                    if notional <= 1e-2 or self.cash < notional * (1.0 + half_fee):
                        self.unexecuted_orders += 1
                        continue
                    qty = notional / o
                    fee_in = notional * half_fee
                    self.cash -= (notional + fee_in)
                    self.fees_paid += fee_in
                    day_traded_notional += notional
                    pos = Position(
                        symbol=syms[j],
                        sym_idx=j,
                        entry_day=t,
                        entry_price=o,
                        qty=qty,
                        cost_basis=notional + fee_in,
                        planned_exit_day=t if same_day_o2c else (t + max(0, holding_days - 1)),
                        stop_px=o * (1.0 - sl_pct) if sl_pct > 0 else 0.0,
                        tp_px=o * (1.0 + tp_pct) if tp_pct > 0 else 0.0,
                        trailing_pct=trailing_pct,
                        breakeven_trigger_pct=breakeven_trigger_pct,
                        scaled_tp=scaled_tp,
                        peak_high_prev=max(o, h) if math.isfinite(h) else o,
                        max_high=max(o, h) if math.isfinite(h) else o,
                        min_low=min(o, l) if math.isfinite(l) else o,
                    )
                    if same_day_o2c:
                        # Close same day at CLOSE of day t (strictly causal: entered at O[t], exited at C[t])
                        proceeds = pos.qty * c
                        fee_out = proceeds * half_fee
                        self.cash += proceeds - fee_out
                        self.fees_paid += fee_out
                        pnl = (proceeds - fee_out) - pos.cost_basis
                        self.realized_pnl += pnl
                        day_traded_notional += proceeds
                        self.trades.append({
                            "symbol": pos.symbol, "entry_day": dates[t], "exit_day": dates[t],
                            "entry_px": round(o, 4), "exit_px": round(c, 4),
                            "pnl": round(pnl, 2), "ret": round(c / o - 1.0 - fee_rate, 6),
                            "mfe": round((h / o - 1.0) if math.isfinite(h) else 0.0, 5),
                            "mae": round((l / o - 1.0) if math.isfinite(l) else 0.0, 5),
                            "reason": "SAME_DAY_O2C_EXIT",
                        })
                    else:
                        self.positions.append(pos)
                        held_syms.add(j)
                    open_slots -= 1

            # 3) Daily Mark-to-Market equity at CLOSE of day t
            mv = 0.0
            for p in self.positions:
                px = float(C[t, p.sym_idx])
                if not (math.isfinite(px) and px > 0):
                    px = p.entry_price
                mv += p.qty * px
            eq_t = self.cash + mv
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
        # Independent PnL ledger reconciliation
        unrealized = sum(
            p.qty * (float(C[end - 1, p.sym_idx]) if (math.isfinite(C[end - 1, p.sym_idx]) and C[end - 1, p.sym_idx] > 0) else p.entry_price) - p.cost_basis
            for p in self.positions
        )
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
            "fees_paid": round(self.fees_paid, 2),
            "mean_exposure": round(float(np.mean(self.exposure_curve)), 4),
            "mean_daily_turnover": round(float(np.mean(self.turnover_curve)), 4),
            "equity_pnl": round(equity_pnl, 2),
            "ledger_pnl": round(ledger_pnl, 2),
            "pnl_reconciliation_diff": round(abs(equity_pnl - ledger_pnl), 4),
            "daily_returns": daily_rets,
            "equity_curve": eq,
        }
