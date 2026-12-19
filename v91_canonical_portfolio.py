"""XTONY V9.1 — Canonical Chronological Portfolio & Execution Engine.

Single source of truth for all portfolio backtests, nested validation, ML evaluation,
benchmarks, and Champion-Challenger daily tracking.

Fixes ALL remaining V9.0 P0 flaws:
  1. CLOSE LIMIT-LOCK BUG FIXED: saves `prev_valid_close = pos.last_valid_close` BEFORE
     updating `pos.last_valid_close = c`, and checks limit-lock against `prev_valid_close`.
  2. EXPLICIT BIST SETTLEMENT & CASH REUSE MODES:
       - "NEXT_OPEN_T1": proceeds from day t available from day t+1 open (strict default).
       - "SETTLED_ONLY_T2": proceeds from day t settled and reusable from day t+2 open.
       - "SAME_DAY_OPEN_NETTING": only OPEN[t] gap-exit proceeds can fund OPEN[t] entries
         (strictly NEVER intraday/close proceeds for day t open!).
  3. Complete trade audit fields (mfe, mae on SCALED_TP_HALF too), halt/missing-OHLC counters,
     and strict zero-future-cash & PnL reconciliation invariants.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class V91Position:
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
    prev_valid_close: float
    peak_high_prev: float
    scaled_done: bool = False
    max_high: float = 0.0
    min_low: float = 1e18


@dataclass
class CanonicalPortfolioV91:
    initial_capital: float = 1_000_000.0
    cost_bps: float = 20.0
    max_positions: int = 5
    max_weight_per_symbol: float = 0.25
    cash_reuse_mode: str = "NEXT_OPEN_T1"  # NEXT_OPEN_T1 | SETTLED_ONLY_T2 | SAME_DAY_OPEN_NETTING
    limit_pct_open: float = 0.098
    limit_pct_close: float = 0.095
    cash: float = field(init=False)
    unsettled: list[tuple[int, float]] = field(default_factory=list)
    positions: list[V91Position] = field(default_factory=list)
    trades: list[dict[str, Any]] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)
    exposure_curve: list[float] = field(default_factory=list)
    turnover_curve: list[float] = field(default_factory=list)
    fees_paid: float = 0.0
    realized_pnl: float = 0.0
    unexecuted_orders: int = 0
    open_halts_skipped: int = 0
    missing_ohlc_bars: int = 0
    limit_locked_skips: int = 0
    limit_locked_stop_skips: int = 0
    limit_locked_close_skips: int = 0
    ambiguous_same_bar_count: int = 0
    cash_min_observed: float = field(init=False)
    future_cash_violations: int = 0

    def __post_init__(self) -> None:
        if self.cash_reuse_mode not in ("NEXT_OPEN_T1", "SETTLED_ONLY_T2", "SAME_DAY_OPEN_NETTING"):
            raise ValueError(f"Unsupported cash_reuse_mode: {self.cash_reuse_mode}")
        self.cash = float(self.initial_capital)
        self.cash_min_observed = float(self.initial_capital)

    def _settlement_offset(self) -> int:
        if self.cash_reuse_mode == "SETTLED_ONLY_T2":
            return 2
        return 1

    def _credit_proceeds(self, amount: float, settle_day: int, immediate: bool = False) -> None:
        if immediate:
            self.cash += amount
        else:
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
        """Strictly causal OPEN check — uses ONLY O[t] and C[t-1]."""
        if not (math.isfinite(o) and o > 0.0):
            return True
        if math.isfinite(prev_c) and prev_c > 0.0 and abs(o / prev_c - 1.0) >= self.limit_pct_open:
            return True
        return False

    def _is_bar_limit_locked(self, h: float, l: float, c: float, prev_c: float, direction: str = "DOWN") -> bool:
        """Checks BIST price-limit lock using PREVIOUS session's valid close `prev_c` (NOT current close!)."""
        if not (math.isfinite(h) and math.isfinite(l) and math.isfinite(c) and math.isfinite(prev_c) and prev_c > 0.0):
            return True
        if abs(h - l) <= 1e-8:
            ret = c / prev_c - 1.0
            if direction == "DOWN" and ret <= -self.limit_pct_close:
                return True
            if direction == "UP" and ret >= self.limit_pct_close:
                return True
        return False

    def _close_pos(
        self,
        pos: V91Position,
        exit_px: float,
        exit_day: int,
        dates: list[str],
        half_fee: float,
        reason: str,
        settle_day: int,
        immediate: bool = False,
    ) -> float:
        proceeds = pos.qty * exit_px
        fee_out = proceeds * half_fee
        self._credit_proceeds(proceeds - fee_out, settle_day, immediate=immediate)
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

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize full engine state for bit-for-bit daily persistence."""
        return {
            "initial_capital": float(self.initial_capital),
            "cost_bps": float(self.cost_bps),
            "max_positions": int(self.max_positions),
            "max_weight_per_symbol": float(self.max_weight_per_symbol),
            "cash_reuse_mode": self.cash_reuse_mode,
            "limit_pct_open": float(self.limit_pct_open),
            "limit_pct_close": float(self.limit_pct_close),
            "cash": float(self.cash),
            "unsettled": [[int(d), float(a)] for d, a in self.unsettled],
            "positions": [asdict(pos) for pos in self.positions],
            "trades": list(self.trades),
            "equity_curve": [float(x) for x in self.equity_curve],
            "exposure_curve": [float(x) for x in self.exposure_curve],
            "turnover_curve": [float(x) for x in self.turnover_curve],
            "fees_paid": float(self.fees_paid),
            "realized_pnl": float(self.realized_pnl),
            "unexecuted_orders": int(self.unexecuted_orders),
            "open_halts_skipped": int(self.open_halts_skipped),
            "missing_ohlc_bars": int(self.missing_ohlc_bars),
            "limit_locked_skips": int(self.limit_locked_skips),
            "limit_locked_stop_skips": int(self.limit_locked_stop_skips),
            "limit_locked_close_skips": int(self.limit_locked_close_skips),
            "ambiguous_same_bar_count": int(self.ambiguous_same_bar_count),
            "cash_min_observed": float(self.cash_min_observed),
            "future_cash_violations": int(self.future_cash_violations),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "CanonicalPortfolioV91":
        """Restore exact engine state from serialized dictionary."""
        eng = cls(
            initial_capital=float(state["initial_capital"]),
            cost_bps=float(state["cost_bps"]),
            max_positions=int(state["max_positions"]),
            max_weight_per_symbol=float(state["max_weight_per_symbol"]),
            cash_reuse_mode=str(state["cash_reuse_mode"]),
            limit_pct_open=float(state.get("limit_pct_open", 0.098)),
            limit_pct_close=float(state.get("limit_pct_close", 0.095)),
        )
        eng.cash = float(state["cash"])
        eng.unsettled = [(int(d), float(a)) for d, a in state.get("unsettled", [])]
        eng.positions = [V91Position(**pos) for pos in state.get("positions", [])]
        eng.trades = list(state.get("trades", []))
        eng.equity_curve = [float(x) for x in state.get("equity_curve", [])]
        eng.exposure_curve = [float(x) for x in state.get("exposure_curve", [])]
        eng.turnover_curve = [float(x) for x in state.get("turnover_curve", [])]
        eng.fees_paid = float(state.get("fees_paid", 0.0))
        eng.realized_pnl = float(state.get("realized_pnl", 0.0))
        eng.unexecuted_orders = int(state.get("unexecuted_orders", 0))
        eng.open_halts_skipped = int(state.get("open_halts_skipped", 0))
        eng.missing_ohlc_bars = int(state.get("missing_ohlc_bars", 0))
        eng.limit_locked_skips = int(state.get("limit_locked_skips", 0))
        eng.limit_locked_stop_skips = int(state.get("limit_locked_stop_skips", 0))
        eng.limit_locked_close_skips = int(state.get("limit_locked_close_skips", 0))
        eng.ambiguous_same_bar_count = int(state.get("ambiguous_same_bar_count", 0))
        eng.cash_min_observed = float(state.get("cash_min_observed", eng.cash))
        eng.future_cash_violations = int(state.get("future_cash_violations", 0))
        return eng

    def step_day(
        self,
        t: int,
        dates: list[str],
        syms: list[str],
        O: np.ndarray,
        H: np.ndarray,
        L: np.ndarray,
        C: np.ndarray,
        cand_syms: list[int],
        holding_days: int = 1,
        sl_pct: float = 0.0,
        tp_pct: float = 0.0,
        trailing_pct: float = 0.0,
        breakeven_trigger_pct: float = 0.0,
        scaled_tp: bool = False,
        same_day_o2c: bool = False,
        per_day_sl_pct: np.ndarray | None = None,
        per_day_tp_pct: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Execute EXACTLY ONE trading session `t` using the canonical rules.
        Shared directly by both `simulate()` and daily live/shadow Champion-Challenger."""
        fee_rate = float(self.cost_bps) / 10000.0
        half_fee = fee_rate / 2.0
        settle_off = self._settlement_offset()
        allow_open_netting = self.cash_reuse_mode == "SAME_DAY_OPEN_NETTING"
        trades_before = len(self.trades)
        self._mature_settlements(t)
        day_traded_notional = 0.0

        # --- PHASE B1: OPEN[t] GAP EXITS ---
        surviving_after_open_exit: list[V91Position] = []
        for pos in self.positions:
            j = pos.sym_idx
            o = float(O[t, j])
            prev_c = pos.last_valid_close
            if self._is_open_untradable(o, prev_c):
                self.open_halts_skipped += 1
                surviving_after_open_exit.append(pos)
                continue
            if trailing_pct > 0 and pos.peak_high_prev > pos.entry_price:
                pos.stop_px = max(pos.stop_px, pos.peak_high_prev * (1.0 - trailing_pct))
            if breakeven_trigger_pct > 0 and pos.peak_high_prev >= pos.entry_price * (1.0 + breakeven_trigger_pct):
                pos.stop_px = max(pos.stop_px, pos.entry_price)
            if pos.stop_px > 0 and o <= pos.stop_px:
                pos.max_high = max(pos.max_high, o)
                pos.min_low = min(pos.min_low, o)
                day_traded_notional += self._close_pos(
                    pos, o, t, dates, half_fee, "GAP_STOP", t + settle_off, immediate=allow_open_netting
                )
            elif pos.tp_px > 0 and o >= pos.tp_px:
                pos.max_high = max(pos.max_high, o)
                pos.min_low = min(pos.min_low, o)
                day_traded_notional += self._close_pos(
                    pos, o, t, dates, half_fee, "GAP_TP", t + settle_off, immediate=allow_open_netting
                )
            else:
                surviving_after_open_exit.append(pos)
        self.positions = surviving_after_open_exit

        open_cash_snapshot = self.cash

        # --- PHASE B2: OPEN[t] NEW ENTRIES ---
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
                eff_sl = float(per_day_sl_pct[t - 1, j]) if (per_day_sl_pct is not None and math.isfinite(per_day_sl_pct[t - 1, j])) else sl_pct
                eff_tp = float(per_day_tp_pct[t - 1, j]) if (per_day_tp_pct is not None and math.isfinite(per_day_tp_pct[t - 1, j])) else tp_pct
                init_prev_c = prev_c if (math.isfinite(prev_c) and prev_c > 0) else o
                self.positions.append(V91Position(
                    symbol=syms[j],
                    sym_idx=int(j),
                    entry_day=t,
                    entry_price=o,
                    qty=notional / o,
                    cost_basis=cost_total,
                    planned_exit_day=t if same_day_o2c else (t + max(0, holding_days - 1)),
                    stop_px=o * (1.0 - eff_sl) if eff_sl > 0 else 0.0,
                    tp_px=o * (1.0 + eff_tp) if eff_tp > 0 else 0.0,
                    trailing_pct=trailing_pct,
                    breakeven_trigger_pct=breakeven_trigger_pct,
                    scaled_tp=scaled_tp,
                    last_valid_close=init_prev_c,
                    prev_valid_close=init_prev_c,
                    peak_high_prev=o,
                    max_high=o,
                    min_low=o,
                ))
                held_syms.add(j)
                open_slots -= 1

        # --- PHASE C: INTRADAY[t] SL/TP ---
        surviving_after_intra: list[V91Position] = []
        for pos in self.positions:
            j = pos.sym_idx
            h = float(H[t, j]); l = float(L[t, j]); c = float(C[t, j])
            prev_c = pos.last_valid_close
            if not (math.isfinite(h) and math.isfinite(l) and math.isfinite(c)):
                self.missing_ohlc_bars += 1
                surviving_after_intra.append(pos)
                continue
            hit_sl = (pos.stop_px > 0) and (l <= pos.stop_px)
            hit_tp = (pos.tp_px > 0) and (h >= pos.tp_px)
            if hit_sl and hit_tp:
                self.ambiguous_same_bar_count += 1
                if self._is_bar_limit_locked(h, l, c, prev_c, "DOWN"):
                    self.limit_locked_stop_skips += 1
                    surviving_after_intra.append(pos)
                    continue
                pos.max_high = max(pos.max_high, pos.stop_px)
                pos.min_low = min(pos.min_low, pos.stop_px)
                day_traded_notional += self._close_pos(pos, pos.stop_px, t, dates, half_fee, "CONSERVATIVE_SAME_BAR_STOP", t + settle_off)
            elif hit_sl:
                if self._is_bar_limit_locked(h, l, c, prev_c, "DOWN"):
                    self.limit_locked_stop_skips += 1
                    surviving_after_intra.append(pos)
                    continue
                pos.min_low = min(pos.min_low, pos.stop_px)
                day_traded_notional += self._close_pos(pos, pos.stop_px, t, dates, half_fee, "STOP_LOSS", t + settle_off)
            elif hit_tp:
                if self._is_bar_limit_locked(h, l, c, prev_c, "UP"):
                    self.limit_locked_skips += 1
                    surviving_after_intra.append(pos)
                    continue
                if scaled_tp and not pos.scaled_done:
                    half_qty = pos.qty * 0.5
                    proceeds = half_qty * pos.tp_px
                    fee_out = proceeds * half_fee
                    self._credit_proceeds(proceeds - fee_out, t + settle_off)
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
                        "symbol": pos.symbol,
                        "entry_day": dates[pos.entry_day],
                        "exit_day": dates[t],
                        "entry_px": round(pos.entry_price, 4),
                        "exit_px": round(pos.tp_px, 4),
                        "pnl": round(part_pnl, 2),
                        "ret": round(pos.tp_px / pos.entry_price - 1.0 - fee_rate, 6),
                        "mfe": round(pos.max_high / pos.entry_price - 1.0, 5),
                        "mae": round(pos.min_low / pos.entry_price - 1.0, 5),
                        "reason": "SCALED_TP_HALF",
                    })
                    surviving_after_intra.append(pos)
                else:
                    pos.max_high = max(pos.max_high, pos.tp_px)
                    day_traded_notional += self._close_pos(pos, pos.tp_px, t, dates, half_fee, "TAKE_PROFIT", t + settle_off)
            else:
                surviving_after_intra.append(pos)
        self.positions = surviving_after_intra

        # --- PHASE D: CLOSE[t] TIME EXITS ---
        surviving_after_close: list[V91Position] = []
        for pos in self.positions:
            j = pos.sym_idx
            h = float(H[t, j]); l = float(L[t, j]); c = float(C[t, j])
            prev_close_for_limit = pos.last_valid_close
            if math.isfinite(h) and h > 0:
                pos.max_high = max(pos.max_high, h)
                pos.peak_high_prev = max(pos.peak_high_prev, h)
            if math.isfinite(l) and l > 0:
                pos.min_low = min(pos.min_low, l)
            if math.isfinite(c) and c > 0:
                pos.prev_valid_close = prev_close_for_limit
                pos.last_valid_close = c
            if t >= pos.planned_exit_day and math.isfinite(c) and c > 0:
                if not self._is_bar_limit_locked(h, l, c, prev_close_for_limit, "DOWN"):
                    rsn = "SAME_DAY_O2C_EXIT" if same_day_o2c else "TIME_EXIT"
                    day_traded_notional += self._close_pos(pos, c, t, dates, half_fee, rsn, t + settle_off)
                    continue
                self.limit_locked_close_skips += 1
                self.limit_locked_skips += 1
            surviving_after_close.append(pos)
        self.positions = surviving_after_close

        # --- PHASE E: END-OF-DAY MARK-TO-MARKET ---
        mv = sum(p.qty * p.last_valid_close for p in self.positions)
        unsettled_total = sum(amt for _, amt in self.unsettled)
        eq_t = self.cash + unsettled_total + mv
        self.equity_curve.append(eq_t)
        self.exposure_curve.append(mv / eq_t if eq_t > 0 else 0.0)
        self.turnover_curve.append(day_traded_notional / eq_t if eq_t > 0 else 0.0)
        return {
            "day": dates[t],
            "equity": eq_t,
            "cash": self.cash,
            "unsettled": unsettled_total,
            "market_value": mv,
            "positions_count": len(self.positions),
            "new_trades": self.trades[trades_before:],
        }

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
        per_day_sl_pct: np.ndarray | None = None,
        per_day_tp_pct: np.ndarray | None = None,
    ) -> dict[str, Any]:
        n_days = len(dates)
        end = n_days if end_day is None else min(end_day, n_days)
        for t in range(max(1, start_day), end):
            self.step_day(
                t=t,
                dates=dates,
                syms=syms,
                O=O,
                H=H,
                L=L,
                C=C,
                cand_syms=signal_ranks_by_day.get(t - 1, []),
                holding_days=holding_days,
                sl_pct=sl_pct,
                tp_pct=tp_pct,
                trailing_pct=trailing_pct,
                breakeven_trigger_pct=breakeven_trigger_pct,
                scaled_tp=scaled_tp,
                same_day_o2c=same_day_o2c,
                per_day_sl_pct=per_day_sl_pct,
                per_day_tp_pct=per_day_tp_pct,
            )

        eq = np.array(self.equity_curve, dtype=float)
        if len(eq) < 2:
            return {"status": "INSUFFICIENT_DATA", "trades_closed": len(self.trades)}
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
            "cash_reuse_mode": self.cash_reuse_mode,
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
            "open_halts_skipped": self.open_halts_skipped,
            "missing_ohlc_bars": self.missing_ohlc_bars,
            "limit_locked_skips": self.limit_locked_skips,
            "limit_locked_stop_skips": self.limit_locked_stop_skips,
            "limit_locked_close_skips": self.limit_locked_close_skips,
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
