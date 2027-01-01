"""Compare frozen orders on identical dates and sizes. No account balance or substitution."""

from collections import Counter, defaultdict
from datetime import date
from math import floor, isclose
from statistics import mean

from daily_measures import validate as validate_measures
from feedback_store import HORIZONS, instant, read, window
from market_rules import FEE, TZ, net_return, prior_session

from .inputs import check, outcomes

SLOT = 10_000
REFERENCES = {"BASE-3": 3, "BIRLESIK-1": 5}


def basket(names, k, quotes, blocked):
    """Return both the fee-adjusted price observation and the feasibility check."""
    if len(names) < k:
        return {"state": "PARTIAL", "net": None, "price": None, "codes": ["PARTIAL"]}
    errors = set()
    pnl = []
    moves = []
    hits = []
    benchmark = set()
    for s in names[:k]:
        y = quotes.get(s, {})
        state = y.get("status", "PENDING")
        if blocked is None:
            errors.add("VBTS_PENDING")
        elif s in blocked:
            errors.add("VBTS")
        if state != "PROXY":
            errors.add(state)
            continue
        check(
            y["open"] > 0
            and y["close"] > 0
            and isclose(y["net"], net_return(y["open"], y["close"]), abs_tol=1e-10),
            "price mismatch",
        )
        qty = floor(SLOT / (y["open"] * (1 + FEE)))
        if not 0 < qty <= y["capacity"]:
            errors.add("CAPACITY")
        moves.append(y["net"])
        hits.append(int(y["net"] > max(0, y["bm"])))
        benchmark.add(y["bm"])
        pnl.append(qty * (y["close"] * (1 - FEE) - y["open"] * (1 + FEE)))
    check(len(benchmark) <= 1, "different benchmark prices")
    proxy = mean(moves) if len(moves) == k else None
    if errors:
        return {
            "state": "PENDING" if "PENDING" in errors else "BLOCKED",
            "net": None,
            "price": proxy,
            "codes": sorted(errors),
        }
    return {
        "state": "MEASURED",
        "net": sum(pnl) / (k * SLOT),
        "price": proxy,
        "hit": mean(hits),
        "benchmark": benchmark.pop(),
        "codes": [],
    }


def aggregate(pairs, h):
    if not pairs:
        return {
            "n": 0,
            "net": None,
            "base": None,
            "delta": None,
            "excess": None,
            "hit": None,
            "drawdown": None,
            "changed": 0,
            "down": 0,
        }
    # Fixed-size independent baskets. Multi-session entries overlap, so no chained drawdown.
    equity = peak = 1.0
    draw = 0.0
    for p in pairs:
        equity += p["net"]
        peak = max(peak, equity)
        draw = min(draw, equity / peak - 1)
    return {
        "n": len(pairs),
        "net": mean(x["net"] for x in pairs),
        "base": mean(x["base"] for x in pairs),
        "delta": mean(x["net"] - x["base"] for x in pairs),
        "excess": mean(x["net"] - x["benchmark"] for x in pairs),
        "hit": mean(x["hit"] for x in pairs),
        "drawdown": draw if h == 1 else None,
        "down": sum(x["benchmark"] < 0 for x in pairs),
        "changed": sum(x["changed"] for x in pairs),
    }


def compare(root, book, through, at):
    active = {d: v for d, v in book.items() if any(v["picks"].values())}
    if not active:
        return {"decisions": 0, "summary": [], "monthly": [], "recent": []}
    universe = {
        d: {s for names in v["references"].values() for s in names}
        | {x["symbol"] for picks in v["picks"].values() for x in picks}
        for d, v in active.items()
    }
    labels = defaultdict(dict)
    for r in outcomes(root, through, at, HORIZONS):
        d, s = r["day"], r["symbol"]
        if s not in universe.get(d, ()):
            continue
        for h, y in r["outcomes"].items():
            check(
                instant(active[d]["recorded"]) < instant(y["available"]) < instant(at)
                and y["entry_day"] == active[d]["target"]
                and y["end"] == window(d, h)[-1],
                "late ML outcome",
            )
            labels[d, h][s] = y
    restrictions = {}

    def block(day):
        if day not in restrictions:
            prev = prior_session(date.fromisoformat(day))
            f = root / "technical_v1" / f"picks-{prev}.json.gz"
            restrictions[day] = None
            if f.exists():
                rec = read(f)
                when = instant(rec["recorded"])
                check(
                    when < instant(at)
                    and when.astimezone(TZ).date().isoformat() == prev
                    and rec["evidence"] == "FORWARD_SCREEN"
                    and rec["target"] == day,
                    "restriction timing",
                )
                validate_measures(rec["measures"], prev, day, when)
                restrictions[day] = set(rec["measures"]["blocked"])
        return restrictions[day]

    pairs = defaultdict(list)
    skipped = defaultdict(Counter)
    months = defaultdict(list)
    recent = []
    for d, rec in sorted(active.items()):
        for h in HORIZONS:
            days = window(d, h)
            blocks = [block(day) for day in days] if days[-1] <= through else []
            veto = None if None in blocks else set().union(*blocks)
            for ref, k in REFERENCES.items():
                first = rec["references"][ref]
                baseline = basket(first, k, labels[d, h], veto)
                for name, picks in sorted(rec["picks"].items()):
                    key = name, ref, h
                    ordered = [r["symbol"] for r in picks]
                    other = basket(ordered, k, labels[d, h], veto)
                    items = pairs[key]
                    if h == 1:
                        recent.append(
                            {
                                "day": d,
                                "target": days[0],
                                "model": name,
                                "reference": ref,
                                "basket": other,
                                "control": baseline,
                            }
                        )
                    if baseline["net"] is None or other["net"] is None:
                        skipped[key].update(set(baseline["codes"] + other["codes"]))
                        continue
                    item = {
                        "net": other["net"],
                        "base": baseline["net"],
                        "hit": other["hit"],
                        "benchmark": other["benchmark"],
                        "changed": set(first[:k]) != set(ordered[:k]),
                    }
                    items.append(item)
                    if h == 1:
                        months[name, ref, days[0][:7]].append(item)
    return {
        "decisions": len(active),
        "summary": [
            dict(model=m, reference=r, h=h, skipped=dict(skipped[m, r, h]), **aggregate(items, h))
            for (m, r, h), items in sorted(pairs.items())
        ],
        "monthly": [
            dict(model=m, reference=r, month=month, **aggregate(items, 1))
            for (m, r, month), items in sorted(months.items())
        ],
        "recent": recent[-60:],
    }


def attribution(rows):
    """Overlapping gate counts. No inference of causality from an observed missed winner."""
    causes = defaultdict(Counter)
    for r in rows:
        if r["selected"]:
            continue
        y = r["outcomes"][1]
        for code in r["failed"] or ["BELOW_TOP_3"]:
            causes[code]["observed"] += 1
            causes[code]["won"] += int(y["hit"])
            causes[code]["lost"] += int(y["net"] < 0)
    return {k: dict(v) for k, v in sorted(causes.items())}
