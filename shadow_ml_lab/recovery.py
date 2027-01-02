"""Descriptive stop cohorts. No policy change, new price requests or inferred minute trades."""

from collections import Counter
from statistics import median


def moment(clock):
    h, m = map(int, clock.split(":"))
    return h * 60 + m


def observation(case, row, bars):
    from .exits import bp_returns

    proof = case.get("path")
    if not proof or proof["recovered_minute"] is None or not case.get("first_stop"):
        return None
    when = proof["recovered_minute"]
    entry = row["entry"]
    book = {r[0]: r for r in bars if r[5] > 0}
    prior = [r[3] for r in bars if r[0] < when and r[5] > 0]
    if not prior or when not in book or when <= moment(case["first_stop"]) or book[when][2] < entry:
        raise ValueError("missing positive-volume recovery evidence")

    def net(m):
        return bp_returns(entry, book[m][4], 10) if m in book else None

    close = case["arms"]["10"]
    return {
        "day": case["day"],
        "symbol": case["symbol"],
        "position": case["rank"],
        "stop": case["first_stop"],
        "regain": when,
        "minutes": when - moment(case["first_stop"]),
        "pre_return_low": min(prior) / entry - 1,
        "second_stop_before": any(
            e["bp"] == -200 and moment(e["at"]) < when for e in row["events"]
        ),
        "second_stop_same_minute": any(
            e["bp"] == -200 and moment(e["at"]) == when for e in row["events"]
        ),
        "at_regain": net(when),
        "at_15": net(when + 15),
        "close_net": close["hold"],
        "staged_net": close["stage"],
        "state": case["execution"]["state"],
        "sha256": proof["sha256"],
    }


def stats(rows):
    def med(k):
        return median(r[k] for r in rows) if rows else None

    def positive(k):
        xs = [r[k] for r in rows if r[k] is not None]
        return {"positive": sum(x > 0 for x in xs), "observed": len(xs)}

    return {
        "n": len(rows),
        "days": len({r["day"] for r in rows}),
        "symbols": dict(Counter(r["symbol"] for r in rows)),
        "median_minutes": med("minutes"),
        "median_low": med("pre_return_low"),
        "second_before": sum(r["second_stop_before"] for r in rows),
        "same_minute": sum(r["second_stop_same_minute"] for r in rows),
        "at_regain": positive("at_regain"),
        "at_15": positive("at_15"),
        "median_close_net": med("close_net"),
        "staged": positive("staged_net"),
        "execution": dict(Counter(r["state"] for r in rows)),
    }


def groups(events):
    if len({(r["day"], r["symbol"]) for r in events}) != len(events):
        raise ValueError("duplicate stop observation")
    return {
        key: stats([r for r in events if (r["close_net"] > 0) == win])
        for key, win in (("positive", True), ("nonpositive", False))
    }


def coverage(cases):
    states = Counter()
    missing = Counter()
    warnings = Counter()
    for row in cases:
        control = row["execution"]
        states[control["state"]] += 1
        missing.update(control["unknown"])
        warnings.update(set(row.get("flags", []) + control["policy"] + control["capacity"]))
    return {
        "positions": len(cases),
        "states": dict(states),
        "missing": dict(missing),
        "flags": dict(warnings),
    }


def forward_summary(sessions):
    cases = [r for batch in sessions.values() for r in batch["cases"]]
    events = [r for batch in sessions.values() for r in batch["events"]]
    stops = [r for r in cases if r.get("first_stop")]
    known = [r for r in stops if r.get("path") and r["path"]["later_prints"]]
    clear = [r for r in stops if r["execution"]["state"] == "NO_FLAG"]

    def closing(rows):
        return {
            "n": len(rows),
            "close_at_or_above_entry": sum(r["arms"]["0"]["hold"] >= 0 for r in rows),
            "close_net_positive": sum(r["arms"]["10"]["hold"] > 0 for r in rows),
        }

    return {
        "coverage": coverage(cases),
        "all_stop_close": closing(stops),
        "clear_stop_close": closing(clear),
        "days": {
            d: {
                "state": b["state"],
                "target": b["target"],
                "expected": b["expected"],
                "coverage": coverage(b["cases"]),
            }
            for d, b in sessions.items()
        },
        "stops": len(stops),
        "observed_later": len(known),
        "unobserved_after_stop": len(stops) - len(known),
        "regained": len(events),
        "cohorts": groups(events),
    }
