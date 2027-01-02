"""Next-open SHADOW paths. Market evidence never back-propagates into the rank."""
from collections import Counter
from decimal import Decimal
from math import fsum

from .signals import positive

HORIZONS = (5, 10)
SLIPS = (5, 10, 15)
CAPITAL = 100_000
EQUAL = (.20,) * 5
XTONY = (.36, .28, .20, .11, .05)
WEIGHTS = {"HOLD": EQUAL, "HOLD_XTONY": XTONY, "DISASTER_STOP_8PCT": XTONY,
           "DISASTER_STOP_6PCT": EQUAL, "ATR_STOP_2X_HOLD": EQUAL}
STATES = ("CAPACITY", "VBTS", "GROSS_SETTLEMENT", "EXIT_UNVERIFIED", "LOCKED",
          "OPEN_UNVERIFIED")


def stops(atr_frac):
    if not positive(atr_frac):
        raise ValueError("invalid ATR")
    return {"DISASTER_STOP_8PCT": .08, "DISASTER_STOP_6PCT": .06,
            "ATR_STOP_2X_HOLD": min(.12, max(.03, 2 * atr_frac))}


def net(raw, bps):
    return (1 + raw) * (10000 - bps) / (10000 + bps) - 1


def first_touch(path, distance):
    """Input is a sequence of (open,low,close) through H. No profit target."""
    entry = path[0][0]
    if not positive(entry):
        return None
    stop = entry * (1 - distance) if distance is not None else None
    for i, (o, lo, c) in enumerate(path):
        if not (positive(o) and positive(lo) and positive(c) and lo <= min(o, c)):
            return None
        if stop is not None and o <= stop:
            return i, o, "GAP_STOP"
        if stop is not None and lo <= stop:
            return i, stop, "STOP"
    return len(path) - 1, path[-1][2], "HORIZON_CLOSE"


def lots(budget, price):
    return int(Decimal(str(budget)) // Decimal(str(price))) if positive(price) else 0


def capacity(history, budget):
    """Pre-trade size diagnostic. Missing evidence is never a pass."""
    if len(history) != 20 or any(not b for b in history):
        return None
    n = 0
    for b in history:
        q = lots(budget, b.get("o"))
        if (q and not b.get("suspended") and not b.get("action")
                and positive(b.get("c")) and b.get("ao") == b["o"] and b.get("cc") == b["c"]
                and (b.get("av") or 0) >= q and (b.get("cv") or 0) >= q):
            n += 1
    return n


def situation(symbol, bar, blocked):
    flags = set()
    if blocked is None:
        flags.add("VBTS_UNVERIFIED")
    elif symbol in blocked:
        flags.add("VBTS")
    if bar:
        if bar.get("gross") is True:
            flags.add("GROSS_SETTLEMENT")
        elif bar.get("gross") is not False:
            flags.add("GROSS_UNVERIFIED")
        if bar.get("suspended") or bar.get("method") == "TF" or bar.get("l") == bar.get("h"):
            flags.add("LOCKED")
        elif bar.get("method") not in ("SI", "PY"):
            flags.add("METHOD_UNVERIFIED")
    return flags


def simulate(slot, rule, weight, days, bars, restrictions):
    """Verify only dates through the first exit, at the actual slot size."""
    symbol = slot["symbol"]
    budget = round(CAPITAL * weight)
    count = slot["matches"][str(budget)]
    flags = set()
    if count is None:
        flags.add("CAPACITY_UNVERIFIED")
    elif count < 18:
        flags.add("CAPACITY")
    distance = slot["stops"].get(rule)
    first = bars[0] or {}
    entry = first.get("o")
    qty = lots(budget, entry)
    if not positive(entry) or first.get("ao") != entry or not positive(first.get("av")):
        flags.add("OPEN_UNVERIFIED")
    if not qty or (first.get("av") or 0) < qty:
        flags.add("CAPACITY" if positive(entry) and first.get("av") is not None else "CAPACITY_UNVERIFIED")
    path = []
    prev = slot["close"]
    for b in bars:
        if (not b or b.get("action") or not all(positive(b.get(k)) for k in ("prev","o","h","l","c","v"))
                or abs(b["prev"] - prev) > .005 or not b["l"] <= min(b["o"], b["c"])
                or max(b["o"], b["c"]) > b["h"]):
            path.append((None, None, None))
        else:
            path.append((b["o"], b["l"], b["c"]))
        prev = (b or {}).get("c") or 0
    hit = first_touch(path, distance)
    last = hit[0] if hit else len(days)-1
    for i in range(last+1):
        flags.update(situation(symbol, bars[i], restrictions[i]))
    price = reason = proxy = None
    if not hit:
        flags.update(("PRICE_UNVERIFIED", "EXIT_UNVERIFIED"))
    else:
        _, price, reason = hit
        b = bars[last]
        if reason == "STOP":
            # A daily low proves a touch, not a tradable bid or stop execution.
            flags.add("EXIT_UNVERIFIED")
        else:
            a, v = ("ao", "av") if reason == "GAP_STOP" else ("cc", "cv")
            if b.get(a) != price or not positive(b.get(v)) or (a == "cc" and not positive(b.get("bid"))):
                flags.add("EXIT_UNVERIFIED")
            if b.get(v) is None:
                flags.add("CAPACITY_UNVERIFIED")
            elif b[v] < qty:
                flags.add("CAPACITY")
        raw = price / entry - 1
        proxy = {"raw": raw, **{str(b): net(raw, b) for b in SLIPS}}
    return dict(symbol=symbol, weight=weight, budget=budget, lots=qty, entry=entry,
                level=entry*(1-distance) if distance and positive(entry) else None,
                exit=price, exit_day=days[last] if hit else None, reason=reason,
                PROXY=proxy, codes=sorted(flags), checked=proxy if not flags else None)


def basket(rows):
    """No survivor renormalisation. Vacant signal slots are unallocated cash."""
    def aggregate(key):
        if not rows or any(r[key] is None for r in rows):
            return None
        return {k: fsum(r["weight"] * r[key][k] for r in rows) for k in rows[0][key]}
    counts = Counter(code for r in rows for code in r["codes"])
    return dict(rows=rows, PROXY=aggregate("PROXY"), checked=aggregate("checked"),
                cash=CAPITAL-sum(r["budget"] for r in rows),
                status={k: counts[k] for k in sorted(set(STATES) | counts.keys())})


def outcomes(book, horizon, markets, restrictions):
    if horizon not in HORIZONS or len(markets) != len(restrictions) or len(markets) != horizon:
        raise ValueError("invalid horizon")
    days = book["targets"][:horizon]
    result = {}
    for model, slots in book["picks"].items():
        result[model] = {}
        for rule, weights in WEIGHTS.items():
            rows = [simulate(r, rule, w, days, [m.get(r["symbol"]) for m in markets], restrictions)
                    for r, w in zip(slots, weights)]
            result[model][rule] = basket(rows)
    return result
