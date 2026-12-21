"""XTONY QUANT MAX V9.8.2 — P0-02 & P0-03: Integrated Event-Driven Execution Engine
with Real Equity Lots, PPF Units, T+1/T+2 Settlement Lag, Limit-Down/Up Locks,
Liquidity Participation Caps, Lot-Based Realized-Gain Tax (no negative clipping!),
Real Position-Based Replacement Hysteresis, and Independent Reference Ledger."""
from __future__ import annotations

from market_rules import PRODUCTION
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


def compute_uncipped_ppf_daily(
    rf_daily: np.ndarray,
    fee_ann: float = 0.0150,
) -> np.ndarray:
    """Synthetic PPF daily return BEFORE tax (net of annual management fee).

    Does NOT clip negative returns to 0.0! Tax/stopaj is applied only on REALIZED
    PPF sale gains inside the ledger.
    """
    return np.asarray(rf_daily, dtype=np.float64) - (fee_ann / 252.0)


@dataclass
class TrancheState:
    tranche_id: int
    free_cash: float
    ppf_units: float = 0.0
    ppf_cost_basis: float = 0.0
    pending_sale_cash: list[float] = field(default_factory=lambda: [0.0])  # index 0 matures next day
    lots: dict[int, int] = field(default_factory=dict)
    avg_cost: dict[int, float] = field(default_factory=dict)
    last_price: dict[int, float] = field(default_factory=dict)


@dataclass
class ExecutionConfig:
    initial_capital: float = 100_000.0
    top_k: int = 10
    rebal_step: int = 10
    n_tranches: int = 10
    cost_one_way: float = PRODUCTION.side
    slippage_one_way: float = 0.0
    max_part_rate: float = 0.10
    equity_settlement_lag: int = 1  # T+1/T+2 configurable
    ppf_stopaj_rate: float = 0.175
    risk_off_weight: float = 0.20
    limit_pct: float = 0.095  # conservative BIST limit-down/up detection
    min_replacement_adv_rank: float = 0.0  # P0-03 real position-based hysteresis in rank [0, 1]
    lot_integer: bool = True
    use_ppf_sleeve: bool = True


def _open_blocked(px, prev, limit, *, buy):
    """Conservative open-only proxy. Daily range and volume are unknown here."""
    if not (np.isfinite(px) and px > 0 and np.isfinite(prev) and prev > 0):
        return True
    change = px / prev - 1.0
    return change >= limit - 1e-12 if buy else change <= -limit + 1e-12


def run_integrated_execution(
    scores: np.ndarray,
    O: np.ndarray,
    H: np.ndarray,
    L: np.ndarray,
    C: np.ndarray,
    V_tl: np.ndarray | None,
    target_equity_w: np.ndarray,
    ppf_daily_ret: np.ndarray,
    start_idx: int,
    end_idx: int | None = None,
    cfg: ExecutionConfig | None = None,
) -> dict[str, Any]:
    """TRUE integrated event-driven execution engine (Equity + PPF + Tranches).

    - Risk-off executes REAL sell orders (subject to limit-down locks, missing prices,
      liquidity caps, T+lag pending settlement with 0% overnight yield).
    - Risk-on executes REAL buy orders (subject to available free cash, PPF redemption,
      limit-up locks, lot rounding).
    - Replacement hysteresis operates directly on REAL held lots per tranche.
    - PPF tax (stopaj) applies strictly to REALIZED gains when redeeming PPF units.
    - Zero double-counting: TL in equity earns stock price move, TL in PPF earns
      PPF NAV move, TL in pending settlement earns 0.0%.
    """
    if cfg is None:
        cfg = ExecutionConfig()
    T, N = C.shape
    if end_idx is None:
        end_idx = T - 1
    if not 0 <= start_idx <= end_idx < T or not 0 <= cfg.max_part_rate <= 1:
        raise ValueError("Invalid session range or participation rate")
    n_days = end_idx - start_idx + 1
    eff_cost_1w = cfg.cost_one_way + cfg.slippage_one_way

    if not (0 <= cfg.cost_one_way <= eff_cost_1w < 1):
        raise ValueError("Invalid commission or slippage")
    if min(cfg.n_tranches, cfg.rebal_step, cfg.top_k, cfg.initial_capital) <= 0 or cfg.equity_settlement_lag < 0:
        raise ValueError("Invalid execution parameters")

    # Cross-sectional ranks computed strictly per day t from provided causal scores
    rk_mat = pd.DataFrame(scores).rank(axis=1, pct=True).values

    n_tr = max(1, cfg.n_tranches)
    tr_cap = cfg.initial_capital / n_tr
    lag = max(0, cfg.equity_settlement_lag)
    tranches = [
        TrancheState(
            tranche_id=k,
            free_cash=tr_cap,
            pending_sale_cash=[0.0] * max(1, lag),
        )
        for k in range(n_tr)
    ]

    ppf_nav = 1.0
    daily_eq = np.empty(n_days, dtype=np.float64)
    daily_exp = np.empty(n_days, dtype=np.float64)
    total_costs = 0.0
    total_tax = 0.0
    total_traded_notional = 0.0
    blocked = Counter()
    stale_marks = Counter()

    def block(side, symbol, reason):
        blocked[(side, int(symbol), reason)] += 1
    partial_fills = 0
    deferred_riskoff_sells = 0
    swaps_blocked_hyst = 0
    swaps_executed = 0
    orders_log: list[dict[str, Any]] = []

    fund_log = []

    def sweep(tr, t):
        if cfg.use_ppf_sleeve and tr.free_cash > 1.0 and w_tgt < 0.99:
            units = tr.free_cash / ppf_nav
            tr.ppf_units += units
            tr.ppf_cost_basis += tr.free_cash
            fund_log.append(dict(t=t, tr=tr.tranche_id, units=units, tax=0.0))
            tr.free_cash = 0.0

    for step_i in range(n_days):
        t = start_idx + step_i
        # 1. Update PPF NAV at start of day (from prior close to today's morning)
        if step_i > 0 and cfg.use_ppf_sleeve:
            ppf_nav *= (1.0 + float(ppf_daily_ret[t]))

        # 2. Mature pending equity sale cash into free cash (earned 0% while pending)
        for tr in tranches:
            if lag > 0:
                matured = tr.pending_sale_cash.pop(0)
                tr.free_cash += matured
                tr.pending_sale_cash.append(0.0)

        w_tgt = float(np.clip(target_equity_w[t], 0.0, 1.0))

        # One budget across all tranches and both sides. Only previous
        # session TL volume can be known before today's first trade.
        remaining = None
        if V_tl is not None and t > 0:
            v = V_tl[t-1]
            remaining = np.where(np.isfinite(v) & (v > 0), v * cfg.max_part_rate, 0.0)

        def capacity_reason(symbol):
            if not np.isfinite(v[symbol]) or v[symbol] < 0:
                return "missing_volume"
            return "zero_volume" if v[symbol] == 0 else "participation"

        def cap_qty(symbol, qty, px):
            if remaining is None:
                return qty
            room = max(0.0, remaining[symbol]) / px
            return min(qty, int(room) if cfg.lot_integer else room)

        # Helper to compute tranche NAV at open/last_price
        def _tr_nav_eq(tr: TrancheState) -> tuple[float, float]:
            eq_val = 0.0
            for s_i, lot in tr.lots.items():
                if lot <= 0:
                    continue
                px = O[t, s_i]
                if not (np.isfinite(px) and px > 0):
                    px = tr.last_price.get(s_i, tr.avg_cost.get(s_i, 0.0))
                eq_val += lot * float(px)
            nav = eq_val + tr.free_cash + sum(tr.pending_sale_cash) + tr.ppf_units * ppf_nav
            return nav, eq_val

        # 3. Execute orders per tranche at day t OPEN using signal from t-1 (strictly causal!)
        sig_t = t - 1
        if sig_t >= 0:
            for tr in tranches:
                is_rebal_day = (step_i % cfg.rebal_step == (tr.tranche_id % cfg.rebal_step))
                nav_open, eq_open = _tr_nav_eq(tr)
                if nav_open <= 0:
                    continue

                # Determine desired holdings on rebalance day, or scale on risk-off
                cur_held = [s_i for s_i, lot in tr.lots.items() if lot > 0]
                target_syms = list(cur_held)
                if is_rebal_day and w_tgt > 0.05:
                    row_sc = scores[sig_t]
                    row_rk = rk_mat[sig_t]
                    valid_cands = np.where(np.isfinite(row_sc))[0]
                    if len(valid_cands) >= cfg.top_k or (cfg.top_k == N and len(valid_cands)):
                        # P0-03: Real position-based replacement hysteresis!
                        if cfg.min_replacement_adv_rank > 0.0 and len(cur_held) > 0:
                            # Keep incumbent if it still has a finite score OR missing data (never silently drop!)
                            kept = list(cur_held)
                            # Sort incumbents that DO have finite rank ascending (weakest first)
                            scorable_kept = [s_i for s_i in kept if np.isfinite(row_rk[s_i])]
                            scorable_kept.sort(key=lambda i: float(row_rk[i]))
                            # Missing-score incumbents stay protected unless risk-off
                            missing_kept = [s_i for s_i in kept if not np.isfinite(row_rk[s_i])]
                            cands = [int(i) for i in valid_cands if i not in kept]
                            cands.sort(key=lambda i: -float(row_rk[i]))
                            # Fill empty slots up to top_k first
                            slots_open = max(0, cfg.top_k - len(kept))
                            for c_i in cands[:slots_open]:
                                kept.append(c_i)
                            rem_cands = cands[slots_open:]
                            # Replace weakest scorable incumbent ONLY if challenger exceeds rank by min_adv
                            new_kept = set(kept)
                            for c_i, h_i in zip(rem_cands, scorable_kept):
                                if float(row_rk[c_i]) - float(row_rk[h_i]) >= cfg.min_replacement_adv_rank:
                                    new_kept.remove(h_i)
                                    new_kept.add(c_i)
                                    swaps_executed += 1
                                else:
                                    swaps_blocked_hyst += 1
                                    break
                            target_syms = list(new_kept)
                        else:
                            ord_idx = valid_cands[np.argsort(-row_sc[valid_cands])[: cfg.top_k]]
                            target_syms = [int(i) for i in ord_idx]
                            # Also preserve any incumbent missing feature if not selling on risk-off?
                            # Standard rebal rotates out to new Top-K unless locked.

                # Desired TL per target symbol
                target_eq_tl = nav_open * w_tgt
                per_sym_tl = (target_eq_tl / len(target_syms)) if len(target_syms) > 0 else 0.0
                target_map = {s_i: per_sym_tl for s_i in target_syms} if w_tgt > 0.0 else {}

                # Check if risk-off trim is needed even on non-rebalance day
                need_riskoff_trim = (eq_open > target_eq_tl + 0.05 * nav_open)
                if not is_rebal_day and not need_riskoff_trim:
                    # Only deploy idle cash if risk-on jumped up significantly
                    if not (target_eq_tl > eq_open + 0.08 * nav_open and len(cur_held) > 0):
                        sweep(tr, t)
                        continue
                    per_sym_tl = target_eq_tl / len(cur_held)
                    target_map = {s_i: per_sym_tl for s_i in cur_held}

                # 3A. SELL orders first (real lot checks, limit-down locks, liquidity cap)
                for s_i in list(cur_held):
                    lot_held = tr.lots.get(s_i, 0)
                    if lot_held <= 0:
                        continue
                    px_o = O[t, s_i]
                    c_prev = C[t - 1, s_i] if t >= 1 else np.nan
                    if not (np.isfinite(px_o) and px_o > 0):
                        block("SELL", s_i, 'missing_open')
                        if need_riskoff_trim:
                            deferred_riskoff_sells += 1
                        continue
                    tgt_tl = target_map.get(s_i, 0.0)
                    cur_tl = lot_held * float(px_o)
                    sell_tl = cur_tl - tgt_tl
                    if sell_tl <= 0 or (tgt_tl > 0 and sell_tl <= max(1.0, 0.01 * nav_open)):
                        continue
                    if _open_blocked(px_o, c_prev, cfg.limit_pct, buy=False):
                        block("SELL", s_i, "limit_proxy" if np.isfinite(C[sig_t, s_i]) and C[sig_t, s_i]>0 else "missing_previous")
                        if need_riskoff_trim:
                            deferred_riskoff_sells += 1
                        continue
                    requested = lot_held if tgt_tl == 0 else min(lot_held, sell_tl / px_o)
                    if cfg.lot_integer:
                        requested = int(requested)
                    if requested <= 0:
                        continue
                    sell_lots = cap_qty(s_i, requested, px_o)
                    if sell_lots < requested:
                        partial_fills += int(sell_lots > 0)
                        if need_riskoff_trim:
                            deferred_riskoff_sells += 1
                    if sell_lots <= 0:
                        block("SELL", s_i, capacity_reason(s_i))
                        continue
                    if remaining is not None:
                        remaining[s_i] -= sell_lots * px_o
                    gross_proc = sell_lots * float(px_o)
                    fee = gross_proc * eff_cost_1w
                    net_proc = max(0.0, gross_proc - fee)
                    tr.lots[s_i] = lot_held - sell_lots
                    if tr.lots[s_i] == 0:
                        tr.avg_cost.pop(s_i, None)
                        tr.last_price.pop(s_i, None)
                    total_costs += fee
                    total_traded_notional += gross_proc
                    if lag > 0:
                        tr.pending_sale_cash[-1] += net_proc
                    else:
                        tr.free_cash += net_proc
                    orders_log.append({"t": t, "tr": tr.tranche_id, "s": s_i, "side": "SELL", "lots": sell_lots, "px": float(px_o), "fee": fee})

                # 3B. Redeem PPF units ONLY if needed to fund BUY orders
                buy_needs = []
                total_buy_need = 0.0
                for s_i, tgt_tl in target_map.items():
                    px_o = O[t, s_i]
                    if not (np.isfinite(px_o) and px_o > 0):
                        block("BUY", s_i, "missing_open")
                        continue
                    cur_tl = tr.lots.get(s_i, 0) * float(px_o)
                    need_tl = tgt_tl - cur_tl
                    if need_tl > (0 if cur_tl == 0 else max(1.0, 0.01 * nav_open)):
                        if _open_blocked(px_o, C[sig_t, s_i], cfg.limit_pct, buy=True):
                            block("BUY", s_i, "limit_proxy" if np.isfinite(C[sig_t, s_i]) and C[sig_t, s_i]>0 else "missing_previous")
                            continue
                        requested = int(need_tl / px_o) if cfg.lot_integer else need_tl / px_o
                        if requested <= 0:
                            block("BUY", s_i, "below_lot")
                            continue
                        available = cap_qty(s_i, requested, px_o)
                        if 0 < available < requested:
                            partial_fills += 1
                        if available <= 0:
                            block("BUY", s_i, capacity_reason(s_i))
                            continue
                        buy_needs.append((s_i, float(px_o), available))
                        total_buy_need += available * px_o * (1.0 + eff_cost_1w)

                if total_buy_need > tr.free_cash and tr.ppf_units > 0 and cfg.use_ppf_sleeve:
                    shortfall = total_buy_need - tr.free_cash
                    unit_tax = max(0.0, ppf_nav - tr.ppf_cost_basis / tr.ppf_units) * cfg.ppf_stopaj_rate
                    units_to_sell = min(tr.ppf_units, shortfall / (ppf_nav - unit_tax))
                    gross_red = units_to_sell * ppf_nav
                    cost_basis_sold = tr.ppf_cost_basis * (units_to_sell / tr.ppf_units)
                    realized_gain = gross_red - cost_basis_sold
                    tax = max(0.0, realized_gain) * cfg.ppf_stopaj_rate
                    tr.ppf_units -= units_to_sell
                    tr.ppf_cost_basis = max(0.0, tr.ppf_cost_basis - cost_basis_sold)
                    tr.free_cash += max(0.0, gross_red - tax)
                    total_tax += tax
                    fund_log.append(dict(t=t, tr=tr.tranche_id, units=-units_to_sell, tax=tax))

                # 3C. Execute BUY orders bounded by actual free cash & limit-up locks
                for s_i, px_o, requested in buy_needs:
                    room = tr.free_cash / (px_o * (1.0 + eff_cost_1w))
                    buy_lots = min(requested, int(room + 1e-10) if cfg.lot_integer else room)
                    if buy_lots <= 0:
                        block("BUY", s_i, 'cash')
                        continue
                    gross_cost = buy_lots * px_o
                    fee = gross_cost * eff_cost_1w
                    if gross_cost + fee > tr.free_cash + 1e-9:
                        block("BUY", s_i, 'cash')
                        continue
                    if remaining is not None:
                        remaining[s_i] -= buy_lots * px_o
                    old_lots = tr.lots.get(s_i, 0)
                    old_basis = old_lots * tr.avg_cost.get(s_i, px_o)
                    tr.lots[s_i] = old_lots + buy_lots
                    tr.avg_cost[s_i] = (old_basis + gross_cost) / tr.lots[s_i]
                    tr.free_cash -= (gross_cost + fee)
                    total_costs += fee
                    total_traded_notional += gross_cost
                    orders_log.append({"t": t, "tr": tr.tranche_id, "s": s_i, "side": "BUY", "lots": buy_lots, "px": px_o, "fee": fee})

                sweep(tr, t)

        # 4. End-of-day mark-to-market strictly from CLOSE prices
        tot_nav = 0.0
        tot_eq_val = 0.0
        for tr in tranches:
            eq_v = 0.0
            for s_i, lot in tr.lots.items():
                if lot <= 0:
                    continue
                px_c = C[t, s_i]
                if np.isfinite(px_c) and px_c > 0:
                    tr.last_price[s_i] = float(px_c)
                else:
                    stale_marks[int(s_i)] += 1
                    px_c = tr.last_price.get(s_i, tr.avg_cost.get(s_i, 0.0))
                eq_v += lot * float(px_c)
            tot_eq_val += eq_v
            tot_nav += eq_v + tr.free_cash + sum(tr.pending_sale_cash) + tr.ppf_units * ppf_nav

        daily_eq[step_i] = tot_nav
        daily_exp[step_i] = (tot_eq_val / tot_nav) if tot_nav > 0 else 0.0

    # Metrics
    # Include the first open-to-close P&L and fees, including for a one-day test.
    path = np.r_[cfg.initial_capital, daily_eq]
    r = path[1:] / path[:-1] - 1.0
    tot_ret = (daily_eq[-1] / cfg.initial_capital - 1.0) * 100.0
    mdd = float(np.min(path / np.maximum.accumulate(path) - 1.0) * 100.0)
    sd = float(np.std(r, ddof=1)) if n_days > 1 else 0.0
    sh_rf0 = float((np.mean(r) / sd) * np.sqrt(252.0)) if sd > 1e-12 else 0.0
    ex = r.copy()
    ex[1:] -= ppf_daily_ret[start_idx+1:end_idx+1]
    ex_sd = float(np.std(ex, ddof=1)) if n_days > 1 else 0.0
    sh_ppf = float((np.mean(ex) / ex_sd) * np.sqrt(252.0)) if ex_sd > 1e-12 else 0.0
    years = n_days / 252.0
    avg_nav = float(np.mean(daily_eq))
    turnover_ann_pct = (total_traded_notional / max(1.0, avg_nav)) / years * 100.0

    return {
        "effective_side_bps": eff_cost_1w * 10000,
        "ret_pct": round(tot_ret, 2),
        "mdd_pct": round(mdd, 2),
        "sharpe_rf0": round(sh_rf0, 3),
        "sharpe_ppf": round(sh_ppf, 3),
        "avg_exposure_pct": round(float(np.mean(daily_exp) * 100.0), 1),
        "turnover_ann_pct": round(turnover_ann_pct, 1),
        "total_costs_tl": round(total_costs, 2),
        "total_tax_tl": round(total_tax, 2),
        "blocked_sells": sum(n for (side,_,_), n in blocked.items() if side == "SELL"),
        "blocked_buys": sum(n for (side,_,_), n in blocked.items() if side == "BUY"),
        "blocked_details": [dict(side=side, symbol_index=i, reason=reason, count=n)
                            for (side,i,reason),n in sorted(blocked.items())],
        "stale_marks": dict(stale_marks),
        "partial_fills": partial_fills,
        "deferred_riskoff_sells": deferred_riskoff_sells,
        "swaps_blocked_hyst": swaps_blocked_hyst,
        "swaps_executed": swaps_executed,
        "n_orders": len(orders_log),
        "final_nav_tl": round(float(daily_eq[-1]), 2),
        "daily_eq": daily_eq,
        "orders_log": orders_log,
        "fund_log": fund_log,
    }


def independent_verify_orders_replay(
    orders_log: list[dict[str, Any]],
    C: np.ndarray,
    ppf_daily_ret: np.ndarray,
    start_idx: int,
    end_idx: int,
    initial_capital: float = 100_000.0,
    equity_settlement_lag: int = 1,
    use_ppf_sleeve: bool = False,
    fund_log=None,
    ppf_stopaj_rate=0.175,
    daily_trace=None,
) -> float:
    """Reconstruct daily NAV independently from quantities and observed prices."""
    from collections import defaultdict
    if use_ppf_sleeve and fund_log is None:
        raise ValueError("PPF replay requires a fund log")
    holdings = defaultdict(float)
    marks = {}
    units = defaultdict(float)
    basis = defaultdict(float)
    cash = float(initial_capital)
    due = defaultdict(float)
    trades, funds = defaultdict(list), defaultdict(list)
    for o in orders_log:
        trades[o["t"]].append(o)
    for f in fund_log or []:
        funds[f["t"]].append(f)
    price = 1.0
    for t in range(start_idx, end_idx + 1):
        if t > start_idx and use_ppf_sleeve:
            price *= 1.0 + float(ppf_daily_ret[t])
        cash += due.pop(t, 0.0)
        for o in trades[t]:
            key = (o["tr"], o["s"])
            n = o["lots"]
            value = n * o["px"]
            if o["side"] == "SELL":
                holdings[key] -= n
                if holdings[key] < -1e-8:
                    raise ValueError("oversold equity")
                if equity_settlement_lag:
                    due[t+equity_settlement_lag] += value - o["fee"]
                else:
                    cash += value - o["fee"]
            else:
                if not holdings[key]:
                    marks[key] = o["px"]
                holdings[key] += n
                cash -= value + o["fee"]
        for f in funds[t]:
            k, delta = f["tr"], f["units"]
            tax = 0.0
            if delta < 0:
                if -delta > units[k] + 1e-9:
                    raise ValueError("oversold PPF")
                tax = max(0.0, -delta * (price - basis[k])) * ppf_stopaj_rate
            elif delta > 0:
                basis[k] = (basis[k] * units[k] + delta * price) / (units[k] + delta)
            if abs(tax - f["tax"]) > 1e-6:
                raise ValueError("PPF tax mismatch")
            units[k] += delta
            cash -= delta * price + tax
        if cash < -1e-6:
            raise ValueError("unfunded purchase")
        nav = cash + sum(due.values()) + price * sum(units.values())
        for key, qty in holdings.items():
            if qty > 0:
                close = C[t, key[1]]
                if np.isfinite(close) and close > 0:
                    marks[key] = close
                nav += qty * marks[key]
        if daily_trace is not None:
            daily_trace.append(float(nav))
    return float(nav)
