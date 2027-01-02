"""A slot either passes at its own size or stays cash. Never reallocate."""

from decimal import Decimal
from math import isfinite
from pathlib import Path

from feedback_store import instant, read
from market_rules import TZ
from technical_radar import dates
from weighted_sim import POLICY, WEIGHTS

ROOT = Path("output/xtony")
CAPITAL = POLICY["notional"]
BUDGETS = tuple(CAPITAL * w // 100 for w in WEIGHTS)
SIZES = (10000, *BUDGETS)
REFERENCE_DAY = "2026-12-31"
ASOF = "2027-01-01T00:00:00+03:00"


def close_time(day):
    return day + "T23:59:59+03:00"


def history(root, day, at, length=20):
    """A missing or late bulletin leaves a hole, never a shorter lookback."""
    if instant(at).astimezone(TZ).date().isoformat() != day:
        raise ValueError("use a cutoff on the signal date")
    panel = []
    for d in dates(day, length):
        record = None
        for src in ("feedback_v1", "technical_v1"):
            file = root / src / f"market-{d}.json.gz"
            if file.is_file():
                raw = read(file)
                if raw["day"] != d:
                    raise ValueError("misdated bulletin")
                if instant(raw["seen"]) <= instant(at):
                    record = raw["bars"]
                    break
        panel.append(record or {})
    return panel


def lots(money, price):
    if not price or not isfinite(price) or price <= 0 or money <= 0:
        return 0
    return int(Decimal(str(money)) // Decimal(str(price)))


def matches(b, money):
    if b.get("action") or b.get("suspended"):
        return False
    q = lots(money, b.get("o"))
    return (
        q > 0
        and b.get("ao") == b["o"]
        and b.get("cc") == b.get("c")
        and (b.get("c") or 0) > 0
        and (b.get("av") or 0) >= q
        and (b.get("cv") or 0) >= q
    )


def count(panel, symbol, money):
    if len(panel) != 20 or any(not p.get(symbol) for p in panel):
        return None
    return sum(matches(p[symbol], money) for p in panel)


def screen(panel, names, scale=1):
    if len(names) > 5 or len(set(names)) != len(names) or not 0 <= scale <= 1:
        raise ValueError("invalid portfolio")
    rows = []
    for rank, (s, amount) in enumerate(zip(names, BUDGETS), 1):
        amount = int(Decimal(amount) * Decimal(str(scale)))
        n = count(panel, s, amount) if amount else None
        rule = (
            "CASH" if not amount else "MISSING" if n is None else "PASS" if n >= 18 else "CAPACITY"
        )
        rows.append(
            {
                "symbol": s,
                "rank": rank,
                "budget": amount,
                "matches": n,
                "state": rule,
                "allocated": amount if rule == "PASS" else 0,
            }
        )
    return {"slots": rows, "cash": CAPITAL - sum(r["allocated"] for r in rows)}


def reference(root=ROOT):
    from adaptive_ml.inputs import frame

    day = REFERENCE_DAY
    at = close_time(day)
    snap, _ = frame(root, day, at)
    panel = history(root, day, at)
    matrix = {s: [count(panel, s, n) for n in SIZES] for s in snap["eligible"]}
    passed = {
        str(n): sum(v[i] is not None and v[i] >= 18 for v in matrix.values())
        for i, n in enumerate(SIZES)
    }
    actual = screen(panel, snap["references"]["BIRLESIK-1"])
    return {"day": day, "sizes": SIZES, "passed": passed, "matrix": matrix, "reference": actual}
