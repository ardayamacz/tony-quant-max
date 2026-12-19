"""XTONY V9.6.3 — Completely Independent Scalar Reference Simulator.

Shares ZERO classes, helpers, or functions with v963_event_driven_engine.py.
Used strictly to cross-verify cash conservation, pending sell deferral,
limit-down locks, stop-loss deferral, and daily mark-to-market equity.
"""
from __future__ import annotations

import math


def reference_simulate(
    scores_by_day: list[list[float]],
    opens: list[list[float]],
    highs: list[list[float]],
    lows: list[list[float]],
    closes: list[list[float]],
    start_day: int = 0,
    end_day: int | None = None,
    top_k: int = 2,
    rebal_every: int = 20,
    init_cash: float = 100_000.0,
    fee_rate: float = 0.00125,
    stop_pct: float | None = None,
) -> dict:
    n_days = len(closes)
    if end_day is None:
        end_day = n_days - 1
    n_syms = len(closes[0])

    cash = float(init_cash)
    # held[s] = [shares, entry_px, last_px, want_sell_bool]
    held: dict[int, list] = {}
    queued_buys: list[int] = []
    eq_curve: list[float] = []
    cash_curve: list[float] = []
    next_sig = start_day

    for d in range(start_day, end_day + 1):
        # Step 1: try pending sells at OPEN
        for s in list(held.keys()):
            shares, epx, lpx, want_sell = held[s]
            if not want_sell:
                continue
            od, hd, ld, cd = opens[d][s], highs[d][s], lows[d][s], closes[d][s]
            pc = closes[d - 1][s] if d > 0 else float("nan")
            locked = (
                math.isfinite(pc) and pc > 0 and math.isfinite(cd) and cd > 0
                and (cd / pc - 1.0) <= -0.092
                and math.isfinite(hd) and math.isfinite(ld) and abs(hd - ld) <= 1e-6 * max(cd, 1.0)
            )
            if math.isfinite(od) and od > 0 and not locked:
                gross = shares * od
                cash += gross - gross * fee_rate
                del held[s]

        # Step 2: try pending buys at OPEN using strictly available cash
        if queued_buys:
            elig = [s for s in queued_buys if s not in held]
            slots = max(0, top_k - len(held))
            elig = elig[:slots]
            if elig and cash > 10.0:
                budget = cash / len(elig)
                for s in elig:
                    od = opens[d][s]
                    pc = closes[d - 1][s] if d > 0 else float("nan")
                    lim_up = math.isfinite(pc) and pc > 0 and math.isfinite(od) and (od / pc - 1.0) >= 0.095
                    if not (math.isfinite(od) and od > 0) or lim_up:
                        continue
                    spend = min(budget, cash)
                    if spend <= 10.0:
                        continue
                    shares = (spend - spend * fee_rate) / od
                    cash -= spend
                    held[s] = [shares, od, od, False]
            queued_buys = []

        # Step 3: stop-loss check
        if stop_pct is not None:
            for s in list(held.keys()):
                shares, epx, lpx, want_sell = held[s]
                if want_sell:
                    continue
                stop_px = epx * (1.0 - stop_pct)
                od, hd, ld, cd = opens[d][s], highs[d][s], lows[d][s], closes[d][s]
                pc = closes[d - 1][s] if d > 0 else float("nan")
                locked = (
                    math.isfinite(pc) and pc > 0 and math.isfinite(cd) and cd > 0
                    and (cd / pc - 1.0) <= -0.092
                    and math.isfinite(hd) and math.isfinite(ld) and abs(hd - ld) <= 1e-6 * max(cd, 1.0)
                )
                hit_o = math.isfinite(od) and od > 0 and od <= stop_px
                hit_l = math.isfinite(ld) and ld > 0 and ld <= stop_px
                if hit_o or hit_l:
                    if locked:
                        held[s][3] = True
                    else:
                        fill = od if hit_o else stop_px
                        gross = shares * fill
                        cash += gross - gross * fee_rate
                        del held[s]

        # Step 4: mark-to-market close
        mv = 0.0
        for s in held:
            cd = closes[d][s]
            if math.isfinite(cd) and cd > 0:
                held[s][2] = cd
            mv += held[s][0] * held[s][2]
        eq_curve.append(cash + mv)
        cash_curve.append(cash)

        # Step 5: end-of-day signal strictly <= d
        if d == next_sig and d < end_day:
            sc_row = scores_by_day[d]
            cands = [s for s in range(n_syms) if math.isfinite(sc_row[s]) and math.isfinite(closes[d][s]) and closes[d][s] > 0]
            cands.sort(key=lambda s: sc_row[s], reverse=True)
            chosen = cands[:top_k]
            cset = set(chosen)
            for s in held:
                if s not in cset:
                    held[s][3] = True
            queued_buys = [s for s in chosen if s not in held]
            next_sig = d + rebal_every

    return {
        "equity_curve": eq_curve,
        "cash_curve": cash_curve,
        "final_cash": cash,
        "open_count": len(held),
    }
