"""Observe misses, conditional entries and shadow portfolios without touching historical orders."""

from collections import Counter
from datetime import date
from math import floor

from bist_daily import restriction
from boundary_study import NAMES, RULES, evaluate, origin, paired, plan
from closing_guard import events_before
from feedback_research import groups, obs, top
from feedback_store import CAPITAL, instant, ledger, measure, window
from market_rules import FEE, prior_session
from selection_watch import load, write


def cash_check(paper, cohorts, markets, day):
    """Reprice only the recorded orders. Do not turn missing days or unverifiable exits into cash."""
    days = [day]
    while len(days) < 5:
        days.insert(0, prior_session(date.fromisoformat(days[0])))
    history = {s["day"]: s for s in paper["sessions"]}
    risk = {(c["session"], r["symbol"]): r for c in cohorts for r in c["items"]}
    cash = CAPITAL
    costs = trades = 0
    check = dict(
        start=days[0],
        end=day,
        initial=CAPITAL,
        balance=None,
        net=None,
        daily=[],
        excluded=[],
        status="MISSING",
    )
    for d in days:
        if d not in history or d not in markets:
            return check
        orders = [t for t in paper["orders"] if t["day"] == d]
        if len(orders) != history[d]["orders"]:
            raise ValueError("inconsistent order count")
        start = cash
        for o in orders:
            sym = o["symbol"]
            b = markets[d]["bars"].get(sym)
            block = restriction(b)
            if block in ("GROSS_SETTLEMENT", "LOCKED"):
                check["excluded"].append(dict(day=d, symbol=sym, reason=block, original=o["pnl"]))
                continue
            if block:
                return dict(check, status=block)
            setup = risk.get((o["signal_day"], sym))
            if not setup or o["signal_day"] != history[d]["signal_day"]:
                return dict(check, status="SETUP")
            entry = b["o"]
            stop = entry * (1 - 2 * setup["atr_pct"])
            close = stop if b["l"] <= stop else b["c"]
            if abs(o["entry"] - entry) > 0.001 or abs(o["exit"] - close) > 0.001:
                return dict(check, status="PRICE_CONFLICT")
            buy = entry * (1 + FEE)
            qty = floor(
                min(
                    start * 0.10 / buy,
                    start * 0.005 / (buy - stop * (1 - FEE)),
                    setup["median_volume"] * 0.01,
                )
            )
            if qty > min(b["av"], b["cv"]):
                return dict(check, status="CAPACITY")
            if qty > 0:
                fee = qty * (entry + close) * FEE
                costs += fee
                cash += qty * (close - entry) - fee
                trades += 1
        check["daily"].append(dict(day=d, balance=cash, pnl=cash - start))
    return dict(
        check, status="PROXY", balance=cash, net=cash / CAPITAL - 1, fees=costs, orders=trades
    )


def delayed(row, markets, through):
    """Fixed 2-session exit on gross settlement, or first subsequent unlocked session, max 3."""
    y = obs(row)
    sym = row["symbol"]
    if y.get("status") not in ("GROSS_SETTLEMENT", "LOCKED"):
        return None
    d = row["day"]
    rec = dict(
        day=d,
        symbol=sym,
        reason=y["status"],
        first=y["entry_day"],
        status="PENDING",
        source=origin(row),
    )
    if y["status"] == "GROSS_SETTLEMENT":
        target = window(d, 2)[1]
        if target > through:
            return rec
        outcome = obs(row, 2)
        if outcome.get("end") != target:
            return dict(rec, status="MISSING")
    else:
        # Never skip an unfavorable open. Continue waiting only on objectively locked bars.
        prev = y["close"]
        for current in window(d, 1 + RULES["locked_wait"])[1:]:
            if current > through:
                return rec
            b = markets.get(current, {}).get("bars", {}).get(sym)
            if not b:
                return dict(rec, status="MISSING")
            if abs(b["prev"] - prev) > 0.005:
                return dict(rec, status="DISCONTINUITY")
            if restriction(b, entry=True, exit=False) == "LOCKED":
                prev = b["c"]
                continue
            outcome = measure(dict(row, features={"close_try": prev}), [current], markets)
            break
        else:
            return dict(rec, status="EXPIRED")
    rec.update(entry=outcome.get("entry_day"), end=outcome.get("end"), status=outcome["status"])
    if rec["status"] == "PROXY":
        qty = floor(CAPITAL * 0.1 / (outcome["open"] * (1 + FEE)))
        if qty <= 0 or qty > outcome["capacity"]:
            return dict(rec, status="CAPACITY")
        rec.update(net=outcome["net"], quantity=qty, excess=outcome["excess"])
    return rec


def live_coverage(root, days, grouped):
    events = (
        load(root / "intraday_events.json")["events"]
        if (root / "intraday_events.json").exists()
        else []
    )
    counts = Counter()
    report = []
    for d in days:
        rows = grouped[d]
        observed = (
            events_before(events, d, rows[0]["cutoff"])
            if rows[0]["source"] == "ARCHIVED_DECISION"
            else {}
        )
        for r in rows:
            first = r.get("intraday_first_seen") or observed.get(r["symbol"])
            retry = r.get("recovery", {}).get("status")
            missing = any(
                k in r["failed"]
                for k in (
                    "not_fresh",
                    "reference_mismatch",
                    "history_or_alignment",
                    "nonfinite",
                    "invalid_liquidity",
                )
            )
            if first:
                counts["intraday"] += 1
            if first and missing:
                counts["lost"] += 1
            if retry == "RECOVERED":
                counts["recovered"] += 1
            if r.get("rank") and obs(r).get("status") in (
                "EXIT_UNVERIFIED",
                "OPEN_UNVERIFIED",
                "LOCKED",
                "GROSS_SETTLEMENT",
            ):
                counts["restricted"] += 1
                report.append(
                    dict(day=d, symbol=r["symbol"], event=obs(r)["status"], target=r["target"])
                )
            if (first and missing) or retry:
                report.append(
                    dict(
                        day=d,
                        symbol=r["symbol"],
                        event="LOST" if first and missing else retry,
                        first=first,
                        failed=r["failed"],
                        retry=retry,
                        rank=r.get("rank"),
                    )
                )
    return dict(counts=dict(counts), events=report)


def report(root, summary, markets, *, weekly=None, history=None):
    d = summary["day"]
    cutoff = summary["seen"]
    markets = {k: v for k, v in markets.items() if k <= d and instant(v["seen"]) <= instant(cutoff)}
    if weekly is None:
        weekly = ledger(
            root / "feedback_v1", d, cutoff, limit=5, horizons=(1, 2), include_plan=True
        )
    grouped = groups(weekly)
    if list(grouped) != summary["days"] or grouped[d][0]["run"] != summary["run"]:
        raise ValueError("watch and decision mismatch")
    if history is None:
        history = ledger(
            root / "feedback_v1", d, cutoff, limit=180, horizons=(1,), include_plan=True
        )
    past = groups(
        r
        for r in history
        if r.get("boundary")
        and (r.get("rank") or r["symbol"] in r["boundary"]["band"])
        and origin(r) == "TRUE_FORWARD"
    )
    forward = []
    for day, rows in past.items():
        if rows[0]["target"] > d:
            continue
        p = rows[0]["boundary"]
        if p["policy"] == RULES:
            forward.append(evaluate(day, rows, p))
    days = list(grouped)
    coverage = live_coverage(root, days, grouped)
    band = []
    trials = []
    waiting = []
    latest = []
    for day, rows in grouped.items():
        p = rows[0].get("boundary")
        is_forward = origin(rows[0]) == "TRUE_FORWARD"
        if not is_forward:
            p = plan(rows)
        result = evaluate(day, rows, p)
        source = "TRUE_FORWARD" if is_forward else "HISTORICAL_REPLAY"
        trials.append(dict(result, source=source))
        for r in rows:
            if r["symbol"] in p["band"]:
                band.append(
                    dict(
                        day=day,
                        symbol=r["symbol"],
                        rate=r["features"]["down_hit_rate"],
                        **p["positions"][r["symbol"]],
                        trial=r["symbol"] in p["RELAXED"],
                        net=obs(r).get("net"),
                        status=obs(r).get("status", "MISSING" if r["target"] <= d else "PENDING"),
                        source=source,
                    )
                )
        for r in top(rows):
            event = delayed(r, markets, d)
            if event:
                waiting.append(event)
            if day == d and r["selected"]:
                close = markets.get(day, {}).get("bars", {}).get(r["symbol"])
                latest.append(
                    dict(
                        symbol=r["symbol"],
                        rank=r["rank"],
                        target=r["target"],
                        alert=restriction(close) or "CHECK_OPEN",
                        sector=r.get("sector"),
                    )
                )
    cash = cash_check(
        load(root / "paper_experimental.json"), load(root / "league.json")["cohorts"], markets, d
    )
    out = dict(
        day=d,
        run=summary["run"],
        seen=cutoff,
        version=RULES["version"],
        promoted=False,
        cash=cash,
        coverage=coverage,
        band=band,
        trials=trials,
        waiting=waiting,
        latest=latest,
        forward={
            k: dict(all=paired(forward, k), sector=paired(forward, k, True)) for k in NAMES[1:]
        },
    )
    write(root / "decision_watch.json", out, replace=True)
    return out


if __name__ == "__main__":
    from pathlib import Path

    from feedback_store import records

    root = Path(__file__).resolve().parent / "output" / "xtony"
    summary = load(root / "feedback.json")
    report(
        root,
        summary,
        {r["day"]: r for r in records(root / "feedback_v1", "market", summary["day"], 25)},
    )
