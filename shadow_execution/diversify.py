"""Two independent exposure checks. No hindsight substitutions."""

import json
from collections import Counter
from math import isfinite
from statistics import correlation, pstdev

from feedback_store import instant, read, window

from .capacity import CAPITAL, ROOT, close_time, history, screen

SECTOR_MAX = 0.50
CORRELATION_MAX = 0.70


def sectors(root, signal, at):
    d = window(signal, 1)[0]
    f = root / f"sectors/{d}.json"
    if not f.exists():
        return {}
    x = json.loads(f.read_bytes())
    if x["day"] != d or not instant(x["seen"]) <= instant(at) <= instant(close_time(signal)):
        raise ValueError("misdated sector membership")
    return x["members"]


def returns(panel, s):
    if len(panel) != 20:
        return None
    xs = []
    for m in panel:
        b = m.get(s)
        if not b or b.get("action") or b.get("suspended") or not b.get("prev") or not b.get("v"):
            return None
        if b["prev"] <= 0 or not b.get("c", 0) > 0:
            return None
        xs.append(b["c"] / b["prev"] - 1)
    if not all(map(isfinite, xs)) or pstdev(xs) < 1e-10:
        return None
    return xs


def check(slots, industry, panel, *, sector=True, corr=True):
    exposure = Counter()
    concentration = Counter()
    held = {}
    checked = []
    for row in slots:
        s = row["symbol"]
        amount = row["allocated"]
        group = industry.get(s)
        v = returns(panel, s)
        flags = []
        pairs = {}
        if amount:
            if sector and (not group or group in ("UNKNOWN", "UNMAPPED")):
                flags.append("UNKNOWN_SECTOR")
            elif sector and (
                exposure[group] + amount > SECTOR_MAX * CAPITAL or concentration[group] >= 2
            ):
                flags.append("SECTOR_CAP")
            if corr and v is None:
                flags.append("NO_WINDOW")
            elif corr:
                pairs = {k: correlation(v, w) for k, w in held.items()}
                if any(x >= CORRELATION_MAX for x in pairs.values()):
                    flags.append("CORRELATED")
            if not flags:
                exposure[group] += amount
                concentration[group] += 1
                held[s] = v
        checked.append(
            dict(
                row,
                industry=group,
                correlations=pairs,
                limits=flags,
                invested=amount if not flags else 0,
            )
        )
    return {"rows": checked, "exposure": dict(exposure), "cash": CAPITAL - sum(exposure.values())}


def analyse(root=ROOT):
    results = {}
    for d in ["2026-12-30", "2026-12-31"]:
        at = close_time(d)
        b = read(root / f"technical_v1/picks-{d}.json.gz")
        if b["day"] != d or instant(b["recorded"]) > instant(at):
            raise ValueError("late picks")
        p = history(root, d, at)
        ind = sectors(root, d, at)
        slots = screen(p, b["picks"])["slots"]
        free = [dict(r, allocated=r["budget"], state="UNCHECKED") for r in slots]
        results[d] = {
            "raw": check(free, ind, p, sector=False, corr=False),
            "sector": check(free, ind, p, corr=False),
            "correlation": check(free, ind, p, sector=False),
            "combined": check(free, ind, p),
            "after_capacity": check(slots, ind, p),
        }
    return results
