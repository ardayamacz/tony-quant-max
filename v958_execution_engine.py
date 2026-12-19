"""XTONY V9.5.8 — Strictly Causal Opening-Auction Execution Engine.

Fixes ALL V9.5.7 P0 look-ahead & accounting defects:
1. Opening orders at day `t` use ONLY `O_raw[t]` + `<= t-1` information (ZERO `H/L/C/V[t]`!).
2. Buy blocked if `O_raw[t] / C_raw[t-1] - 1 >= +9.0%` (conservative opening limit-up).
3. Sell blocked & carried to next session (NEVER deleted!) if `O_raw[t] / C_raw[t-1] - 1 <= -9.0%` (opening limit-down).
4. Order size capped by `participation_cap * adv20[t-1]` (partial fill support; unfilled exits carry forward).
5. Full corporate-action accounting (`split_ratio`, `bonus_ratio`, `rights_issue`, `cash_dividend`) with zero double counting.
6. Unverified market jumps (|r| > 25%) flagged as `UNCERTAIN_CA` — never guessed or fabricated.
7. T+2 settlement, commission + slippage, integer shares, zero negative cash.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class CorporateActionEvent:
    """Explicit corporate action applied BEFORE market open on day `t`."""
    symbol_idx: int
    day_idx: int
    action_type: str  # 'SPLIT', 'BONUS', 'DIVIDEND', 'RIGHTS'
    ratio: float = 1.0          # e.g. 2.0 for 2-for-1 split or 100% bonus
    cash_per_share: float = 0.0 # e.g. 2.50 TL dividend per share
    rights_price: float = 0.0   # e.g. 1.00 TL subscription price for RIGHTS
    rights_ratio: float = 0.0   # e.g. 1.0 new share per 1 held share
    event_id: str = ""          # unique key to prevent double counting


@dataclass
class Position:
    symbol_idx: int
    entry_t: int
    entry_px: float
    qty: int
    cost_basis: float
    pending_exit: bool = False
    carried_exit_days: int = 0
    uncertain_ca_hit: bool = False
    last_raw_close: float = 0.0



def load_corporate_actions_from_db(
    db_path: Path,
    dates: list[str],
    syms: list[str],
) -> tuple[list[CorporateActionEvent], set[tuple[int, int]], dict[str, int]]:
    """Load corporate actions from market.sqlite WITHOUT fabricating missing ratios.

    Returns:
      - verified_events: explicit SPLIT/BONUS/DIVIDEND/RIGHTS with numeric adj_factor
      - unverified_flags: set of (symbol_idx, day_idx) flagged UNVERIFIED_*
      - summary: counts by verification status
    """
    import sqlite3
    day_to_idx = {d: i for i, d in enumerate(dates)}
    sym_to_idx = {s: i for i, s in enumerate(syms)}
    verified: list[CorporateActionEvent] = []
    unverified_flags: set[tuple[int, int]] = set()
    summary = {"total_db_rows": 0, "verified_applied": 0, "unverified_flagged": 0, "out_of_panel": 0}
    if not Path(db_path).exists():
        return verified, unverified_flags, summary
    con = sqlite3.connect(str(db_path))
    try:
        tbls = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "corporate_actions" not in tbls:
            return verified, unverified_flags, summary
        rows = con.execute(
            "SELECT symbol, day, corp_action_type, adj_factor, verification_status "
            "FROM corporate_actions"
        ).fetchall()
    finally:
        con.close()
    for sym, day, ctype, adj_factor, vstat in rows:
        summary["total_db_rows"] += 1
        si = sym_to_idx.get(str(sym))
        di = day_to_idx.get(str(day))
        if si is None or di is None:
            summary["out_of_panel"] += 1
            continue
        vs = str(vstat or "").upper()
        ct = str(ctype or "").upper()
        if vs.startswith("VERIFIED") and adj_factor is not None:
            try:
                fac = float(adj_factor)
            except (TypeError, ValueError):
                fac = 0.0
            if fac > 0 and ct in ("SPLIT", "BONUS", "REVERSE_SPLIT"):
                verified.append(
                    CorporateActionEvent(
                        symbol_idx=si,
                        day_idx=di,
                        action_type="SPLIT" if ct != "BONUS" else "BONUS",
                        ratio=fac,
                        event_id=f"DB:{sym}:{day}:{ct}",
                    )
                )
                summary["verified_applied"] += 1
                continue
        unverified_flags.add((si, di))
        summary["unverified_flagged"] += 1
    return verified, unverified_flags, summary

def run_causal_execution(
    dates: list[str],
    syms: list[str],
    O_raw: np.ndarray,
    H_raw: np.ndarray,
    L_raw: np.ndarray,
    C_raw: np.ndarray,
    V_raw: np.ndarray,
    raw_tv: np.ndarray,
    q_ok: np.ndarray,
    score_mat: np.ndarray,
    start_t: int,
    top_k: int = 5,
    holding_days: int = 20,
    min_adv: float = 5_000_000.0,
    cost_bps: float = 20.0,
    slippage_bps: float = 5.0,
    participation_cap: float = 0.05,
    rebalance_mode: str = "ROLLING",  # 'ROLLING' or 'PHASE_SYNC'
    phase_offset: int = 0,
    entry_delay_days: int = 0,
    extra_mask: np.ndarray | None = None,
    initial_capital: float = 100_000.0,
    corp_actions: list[CorporateActionEvent] | None = None,
    unverified_ca_flags: set[tuple[int, int]] | None = None,
    bm_O: np.ndarray | None = None,
    bm_C: np.ndarray | None = None,
    ledger_csv: Path | None = None,
) -> dict[str, Any]:
    """Run strictly causal opening-auction backtest.
    At opening decision `t`, NEVER reads `H_raw[t]`, `L_raw[t]`, `C_raw[t]`, or `V_raw[t]`!
    """
    n_days, n_syms = O_raw.shape
    cash = float(initial_capital)
    unsettled: list[tuple[int, float]] = []
    positions: dict[int, Position] = {}
    trades: list[dict[str, Any]] = []
    open_orders_log: list[dict[str, Any]] = []
    daily_rows: list[dict[str, Any]] = []

    applied_ca_ids: set[str] = set()
    ca_by_day: dict[int, list[CorporateActionEvent]] = defaultdict(list)
    if corp_actions:
        for ev in corp_actions:
            ca_by_day[ev.day_idx].append(ev)

    ca_applied_count = 0
    uncertain_ca_events = 0
    unverified_ca_db_hits = 0
    blocked_buys = 0
    carried_sells = 0
    partial_fills = 0
    neg_cash_violations = 0
    buy_cost_rate = (cost_bps + slippage_bps) / 10_000.0
    sell_cost_rate = (cost_bps + slippage_bps) / 10_000.0

    # Precompute causal t-1 ADV20 using raw_turnover strictly <= t-1
    for t in range(start_t, n_days):
        # 1. Release T+2 settled proceeds
        rem_unsettled = []
        for st, amt in unsettled:
            if t >= st:
                cash += amt
            else:
                rem_unsettled.append((st, amt))
        unsettled = rem_unsettled

        # 2. Apply explicit corporate actions BEFORE open (never double-counted!)
        for ev in ca_by_day.get(t, []):
            uid = ev.event_id or f"{ev.symbol_idx}:{ev.day_idx}:{ev.action_type}"
            if uid in applied_ca_ids:
                continue
            pos = positions.get(ev.symbol_idx)
            if pos is None:
                continue
            applied_ca_ids.add(uid)
            ca_applied_count += 1
            if ev.action_type in ("SPLIT", "BONUS") and ev.ratio > 0:
                pos.qty = int(round(pos.qty * ev.ratio))
                pos.entry_px = pos.entry_px / ev.ratio
                pos.last_raw_close = pos.last_raw_close / ev.ratio if pos.last_raw_close > 0 else pos.entry_px
            elif ev.action_type == "DIVIDEND" and ev.cash_per_share > 0:
                div_cash = pos.qty * ev.cash_per_share
                cash += div_cash
            elif ev.action_type == "RIGHTS" and ev.rights_ratio > 0:
                new_qty = int(math.floor(pos.qty * ev.rights_ratio))
                req_cash = new_qty * ev.rights_price
                if new_qty > 0 and req_cash <= cash:
                    cash -= req_cash
                    pos.qty += new_qty
                    pos.cost_basis += req_cash
                    pos.entry_px = pos.cost_basis / pos.qty

        t_prev = t - 1
        t_sig = max(0, t - 1 - entry_delay_days)

        # Compute STRICTLY CAUSAL t-1 ADV20 and t-1 volume
        if t_prev >= 0:
            tv_win = raw_tv[max(0, t_prev - 19) : t_prev + 1]
            adv20_prev = np.nanmean(tv_win, axis=0)
            prev_c_row = C_raw[t_prev]
            prev_v_row = V_raw[t_prev]
        else:
            adv20_prev = np.zeros(n_syms)
            prev_c_row = np.full(n_syms, np.nan)
            prev_v_row = np.zeros(n_syms)

        # 2b. Flag positions holding through any DB-recorded UNVERIFIED corporate action
        if unverified_ca_flags:
            for si_h, pos_h in positions.items():
                if (si_h, t) in unverified_ca_flags and not pos_h.uncertain_ca_hit:
                    pos_h.uncertain_ca_hit = True
                    unverified_ca_db_hits += 1

        # 3. Mark positions due for exit at OPEN using strictly <= t-1 info + O_raw[t]
        for si in list(positions.keys()):
            pos = positions[si]
            if (t - pos.entry_t) >= holding_days:
                pos.pending_exit = True
            if not pos.pending_exit:
                continue

            o_px = float(O_raw[t, si])
            pc = float(prev_c_row[si]) if math.isfinite(prev_c_row[si]) else 0.0
            pv = float(prev_v_row[si]) if math.isfinite(prev_v_row[si]) else 0.0
            adv_s = float(adv20_prev[si]) if math.isfinite(adv20_prev[si]) else 0.0

            # Flag unverified extreme move (>=25% overnight gap with no explicit CA)
            if pc > 0 and math.isfinite(o_px) and o_px > 0 and abs(o_px / pc - 1.0) >= 0.25:
                pos.uncertain_ca_hit = True
                uncertain_ca_events += 1

            # Conservative SELL rules (strictly NO H/L/C/V[t]!)
            locked_ld = (pc > 0 and math.isfinite(o_px) and o_px > 0 and (o_px / pc - 1.0) <= -0.09)
            if not (math.isfinite(o_px) and o_px > 0) or pv <= 0 or locked_ld:
                pos.carried_exit_days += 1
                carried_sells += 1
                open_orders_log.append({
                    "day": dates[t], "symbol": syms[si], "side": "SELL",
                    "status": "CARRIED_LIMIT_DOWN_OR_NO_PREV_VOL", "open_px": o_px, "qty_filled": 0
                })
                continue

            # Partial fill cap based on t-1 ADV20
            max_sell_notional = participation_cap * adv_s if adv_s > 0 else pos.qty * o_px
            max_sell_qty = max(1, int(max_sell_notional / o_px)) if max_sell_notional > 0 else pos.qty
            fill_qty = min(pos.qty, max_sell_qty)
            if fill_qty < pos.qty:
                partial_fills += 1

            gross = fill_qty * o_px
            net = gross * (1.0 - sell_cost_rate)
            unsettled.append((t + 2, net))
            alloc_basis = pos.cost_basis * (fill_qty / pos.qty)
            pnl = net - alloc_basis
            ret = (net / alloc_basis - 1.0) if alloc_basis > 0 else 0.0
            trades.append({
                "symbol": syms[si],
                "entry_day": dates[pos.entry_t],
                "exit_day": dates[t],
                "qty": fill_qty,
                "entry_px": round(pos.entry_px, 4),
                "exit_px": round(o_px, 4),
                "cost_basis": round(alloc_basis, 2),
                "net_proceeds": round(net, 2),
                "pnl": round(pnl, 2),
                "ret": round(ret, 6),
                "carried_exit_days": pos.carried_exit_days,
                "partial": fill_qty < pos.qty,
                "uncertain_ca_hit": pos.uncertain_ca_hit,
            })
            open_orders_log.append({
                "day": dates[t], "symbol": syms[si], "side": "SELL",
                "status": "FILLED_PARTIAL" if fill_qty < pos.qty else "FILLED",
                "open_px": o_px, "qty_filled": fill_qty
            })
            if fill_qty >= pos.qty:
                del positions[si]
            else:
                pos.qty -= fill_qty
                pos.cost_basis -= alloc_basis

        # 4. BUY orders at OPEN using strictly <= t-1 info + O_raw[t]
        do_buy = (rebalance_mode == "ROLLING") or (((t - start_t - phase_offset) % max(holding_days, 1)) == 0)
        slots = top_k - len(positions)
        if do_buy and slots > 0 and cash > 100.0 and t_sig >= 60:
            hist_cnt = np.sum(np.isfinite(C_raw[: t_sig + 1]) & (C_raw[: t_sig + 1] > 0), axis=0)
            ok = (
                q_ok[t_sig]
                & np.isfinite(C_raw[t_sig]) & (C_raw[t_sig] > 0)
                & np.isfinite(adv20_prev) & (adv20_prev >= min_adv)
                & np.isfinite(prev_v_row) & (prev_v_row > 0)
                & (hist_cnt >= 60)
                & np.isfinite(score_mat[t_sig])
            )
            if extra_mask is not None:
                ok &= extra_mask[t_sig]
            for held_si in positions:
                ok[held_si] = False
            if ok.sum() > 0:
                idx_ok = np.where(ok)[0]
                ord_i = np.argsort(-score_mat[t_sig, idx_ok], kind="mergesort")
                cands = [int(idx_ok[i]) for i in ord_i[:slots]]
                # Equity estimate STRICTLY from t-1 close!
                mv_prev = sum(
                    p.qty * (float(prev_c_row[s]) if math.isfinite(prev_c_row[s]) and prev_c_row[s] > 0 else p.last_raw_close)
                    for s, p in positions.items()
                )
                eq_est = cash + sum(a for _, a in unsettled) + mv_prev
                target_alloc = eq_est / top_k

                for si in cands:
                    o_px = float(O_raw[t, si])
                    pc = float(prev_c_row[si]) if math.isfinite(prev_c_row[si]) else 0.0
                    adv_s = float(adv20_prev[si]) if math.isfinite(adv20_prev[si]) else 0.0
                    if not (math.isfinite(o_px) and o_px > 0):
                        blocked_buys += 1
                        continue
                    # Conservative opening limit-up check (strictly NO H/L/C/V[t]!)
                    locked_lu = (pc > 0 and (o_px / pc - 1.0) >= 0.09)
                    if locked_lu:
                        blocked_buys += 1
                        open_orders_log.append({
                            "day": dates[t], "symbol": syms[si], "side": "BUY",
                            "status": "BLOCKED_OPENING_LIMIT_UP", "open_px": o_px, "qty_filled": 0
                        })
                        continue

                    max_buy_notional = participation_cap * adv_s if adv_s > 0 else target_alloc
                    alloc = min(target_alloc, cash, max_buy_notional)
                    if alloc < target_alloc * 0.99 and alloc == max_buy_notional:
                        partial_fills += 1
                    qty = int(alloc / (o_px * (1.0 + buy_cost_rate)))
                    if qty <= 0:
                        continue
                    cost_basis = qty * o_px * (1.0 + buy_cost_rate)
                    if cost_basis > cash + 1e-6:
                        continue
                    cash -= cost_basis
                    if cash < -1e-6:
                        neg_cash_violations += 1
                    uncertain_gap = bool(pc > 0 and abs(o_px / pc - 1.0) >= 0.25)
                    if uncertain_gap:
                        uncertain_ca_events += 1
                    positions[si] = Position(
                        symbol_idx=si,
                        entry_t=t,
                        entry_px=o_px,
                        qty=qty,
                        cost_basis=cost_basis,
                        uncertain_ca_hit=uncertain_gap,
                        last_raw_close=pc if pc > 0 else o_px,
                    )
                    open_orders_log.append({
                        "day": dates[t], "symbol": syms[si], "side": "BUY",
                        "status": "FILLED", "open_px": o_px, "qty_filled": qty
                    })

        # 5. End-of-day mark-to-market ONLY for reporting (NEVER read by step t open orders!)
        mv = 0.0
        for si, pos in positions.items():
            c_px = float(C_raw[t, si])
            if math.isfinite(c_px) and c_px > 0:
                pos.last_raw_close = c_px
            mv += pos.qty * pos.last_raw_close
        unsettled_sum = sum(a for _, a in unsettled)
        eq = cash + unsettled_sum + mv
        daily_rows.append({
            "day": dates[t],
            "cash_settled": round(cash, 2),
            "cash_unsettled": round(unsettled_sum, 2),
            "positions_mv": round(mv, 2),
            "total_equity": round(eq, 2),
            "n_positions": len(positions),
        })

    if ledger_csv is not None and daily_rows:
        ledger_csv.parent.mkdir(parents=True, exist_ok=True)
        with ledger_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(daily_rows[0].keys()))
            w.writeheader()
            w.writerows(daily_rows)

    eq_daily = np.asarray([r["total_equity"] for r in daily_rows], dtype=np.float64)
    eq_full = np.concatenate(([float(initial_capital)], eq_daily)) if len(eq_daily) else np.array([float(initial_capital)], dtype=np.float64)
    rets = np.diff(eq_full) / np.where(eq_full[:-1] > 0, eq_full[:-1], 1.0)
    tot = float(eq_full[-1] / float(initial_capital) - 1.0) * 100.0 if len(eq_daily) >= 1 else 0.0
    n_yrs = max(len(eq_daily) / 252.0, 1e-6)
    cagr = float((eq_full[-1] / float(initial_capital)) ** (1.0 / n_yrs) - 1.0) * 100.0 if len(eq_daily) >= 1 and eq_full[-1] > 0 else -100.0
    sh = (float(np.mean(rets)) / max(float(np.std(rets, ddof=1)), 1e-12)) * math.sqrt(252.0) if len(rets) > 1 else 0.0
    pk = np.maximum.accumulate(eq_full)
    mdd = float(np.min(eq_full / np.where(pk > 0, pk, 1.0) - 1.0)) * 100.0
    eq_arr = eq_daily

    bm_ret_same_interval = None
    bm_interval_mode = "NOT_PROVIDED"
    if bm_C is not None and len(daily_rows) >= 1:
        end_idx = start_t + len(daily_rows) - 1
        end_c = float(bm_C[end_idx]) if end_idx < len(bm_C) else float("nan")
        if bm_O is not None and start_t < len(bm_O) and math.isfinite(float(bm_O[start_t])) and float(bm_O[start_t]) > 0 and math.isfinite(end_c):
            bm_ret_same_interval = round((end_c / float(bm_O[start_t]) - 1.0) * 100.0, 2)
            bm_interval_mode = f"OPEN[{dates[start_t]}]->CLOSE[{dates[end_idx]}]"
        elif start_t < len(bm_C) and math.isfinite(float(bm_C[start_t])) and float(bm_C[start_t]) > 0 and math.isfinite(end_c):
            bm_ret_same_interval = round((end_c / float(bm_C[start_t]) - 1.0) * 100.0, 2)
            bm_interval_mode = f"CLOSE[{dates[start_t]}]->CLOSE[{dates[end_idx]}]"

    unverified_trade_count = sum(1 for tr in trades if tr.get("uncertain_ca_hit"))
    return {
        "bm_return_same_interval_pct": bm_ret_same_interval,
        "bm_interval_mode": bm_interval_mode,
        "unverified_ca_db_hits": unverified_ca_db_hits,
        "unverified_trade_count": unverified_trade_count,
        "return_reliability": "PARTIAL_UNVERIFIED_CA" if (unverified_ca_db_hits > 0 or uncertain_ca_events > 0) else "CAUSAL_OHLC_CLEAN",
        "final_equity_tl": round(float(eq_arr[-1]), 2) if len(eq_arr) else float(initial_capital),
        "total_return_pct": round(tot, 2),
        "cagr_pct": round(cagr, 2),
        "sharpe": round(sh, 3),
        "max_drawdown_pct": round(mdd, 2),
        "n_trades": len(trades),
        "blocked_buys": blocked_buys,
        "carried_sells": carried_sells,
        "partial_fills": partial_fills,
        "ca_applied_count": ca_applied_count,
        "uncertain_ca_events": uncertain_ca_events,
        "neg_cash_violations": neg_cash_violations,
        "open_orders": open_orders_log,
        "trades": trades,
        "daily_rows": daily_rows,
        "eq_arr": eq_arr,
    }
