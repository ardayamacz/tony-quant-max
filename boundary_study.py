"""Predeclared comparison portfolios, separate from live ranking and account writers."""

import json
import sys
from collections import Counter
from datetime import date
from math import floor, isfinite
from pathlib import Path
from statistics import mean

from feedback_store import CAPITAL, TZ, digest, instant, window
from market_rules import FEE, next_session
from xtony import WEIGHTS, rank_components

RULES = dict(
    version="boundary-1",
    lower=0.40,
    upper=0.45,
    capital=CAPITAL,
    max_weight=0.10,
    fee=FEE,
    entry="NEXT_OPEN",
    exit="SAME_CLOSE",
    locked_wait=3,
)
NAMES = ("BASE", "NEXT", "RELAXED")


def plan(rows):
    """Decision inputs only. Neither outcomes nor successful fills influence ordering."""
    ranked = sorted((r for r in rows if r.get("rank")), key=lambda r: r["rank"])
    if [r["rank"] for r in ranked] != list(range(1, len(ranked) + 1)):
        raise ValueError("non-contiguous selection")
    near = [
        r
        for r in rows
        if r["failed"] == ["down_hit_rate"]
        and RULES["lower"] <= r["features"].get("down_hit_rate", -1) < RULES["upper"]
        and all(isfinite(r["features"].get(k, float("nan"))) for k in WEIGHTS)
    ]
    pool = ranked + near
    if len({r["symbol"] for r in pool}) != len(pool):
        raise ValueError("duplicate symbol")
    alt = ranked
    positions = {}
    if near:
        scores = rank_components([r["features"] for r in pool])
        totals = (sum(scores[k] for k in WEIGHTS) * 100).to_list()
        order = sorted(
            range(len(pool)),
            key=lambda i: (
                -round(float(totals[i]), 2),
                -pool[i]["features"]["daily_excess"],
                pool[i]["symbol"],
            ),
        )
        alt = [pool[i] for i in order]
        for rank, i in enumerate(order, 1):
            if i >= len(ranked):
                positions[pool[i]["symbol"]] = dict(
                    rank=rank,
                    score=round(float(totals[i]), 2),
                    weak=min(WEIGHTS, key=lambda k: float(scores.iloc[i][k]) / WEIGHTS[k]),
                )

    return dict(
        policy=dict(RULES),
        positions=positions,
        BASE=[r["symbol"] for r in ranked[:3]],
        NEXT=[r["symbol"] for r in ranked[3:6]],
        RELAXED=[r["symbol"] for r in alt[:3]],
        band=sorted(r["symbol"] for r in near),
    )


def pocket(symbols, index, day):
    """10% per slot, three slots, cash stays idle. No return if evidence is incomplete."""
    result = dict(symbols=symbols, net=None, active=0, blocks={}, status="PARTIAL")
    if len(symbols) != 3 or len(set(symbols)) != 3:
        return result
    pnl = 0.0
    target = next_session(date.fromisoformat(day))
    for sym in symbols:
        y = index[sym]["outcomes"].get(1, {})
        if not y:
            result["status"] = "PENDING"
            return result
        if y["entry_day"] != target or y["end"] != target:
            raise ValueError("mismatched session")
        if y["status"] in ("GROSS_SETTLEMENT", "LOCKED"):
            result["blocks"][sym] = y["status"]
            continue
        if y["status"] != "PROXY" or "net" not in y:
            result["blocks"][sym] = y["status"]
            result["status"] = y["status"]
            return result
        buy = y["open"] * (1 + FEE)
        qty = floor(CAPITAL * RULES["max_weight"] / buy)
        if qty > y["capacity"]:
            result["blocks"][sym] = "CAPACITY"
            result["status"] = "CAPACITY"
            return result
        if qty > 0:
            pnl += qty * (y["close"] * (1 - FEE) - buy)
            result["active"] += 1
    result.update(net=pnl / CAPITAL, status="PROXY" if result["active"] else "CASH")
    return result


def evaluate(day, rows, p):
    by = {r["symbol"]: r for r in rows}
    if p["policy"] != RULES:
        raise ValueError("other research policy")
    portfolios = {k: pocket(p[k], by, day) for k in NAMES}
    for k, b in portfolios.items():
        mix = [by[s].get("sector") for s in p[k]]
        b["sectors"] = sorted(mix) if all(mix) else None
    return dict(day=day, entry=window(day, 1)[0], portfolios=portfolios)


def paired(results, k, sector=False):
    pairs = []
    failures = Counter()
    for rec in results:
        a = rec["portfolios"]["BASE"]
        b = rec["portfolios"][k]
        if any(x["status"] != "PROXY" for x in [a, b]):
            failures[next(x["status"] for x in [a, b] if x["status"] != "PROXY")] += 1
            continue
        if sector and (not a["sectors"] or a["sectors"] != b["sectors"]):
            failures["SECTOR_MISSING_OR_DIFFERENT"] += 1
            continue
        pairs.append((a["net"], b["net"], set(a["symbols"]) != set(b["symbols"])))
    return dict(
        total=len(results),
        n=len(pairs),
        changed=sum(z for _, _, z in pairs),
        wins=sum(b > a for a, b, _ in pairs),
        failures=dict(failures),
        base=mean(a for a, _, _ in pairs) if pairs else None,
        trial=mean(b for _, b, _ in pairs) if pairs else None,
        delta=mean(b - a for a, b, _ in pairs) if pairs else None,
        worst=min((b for _, b, _ in pairs), default=None),
    )


def replay_study(data):
    # The week that raised the hypothesis is never part of the evaluation set.
    days = sorted(d for d in data if window(d, 1)[0] < "2026-12-21")
    if len(days) < 102:
        raise ValueError("insufficient prior sessions")
    periods = {"train": days[:-42], "validation": days[-41:-21], "test": days[-20:]}
    out = dict(kind="HISTORICAL_REPLAY", policy=RULES, promoted=False, periods={})
    for tag, segment in periods.items():
        results = [evaluate(d, data[d], plan(data[d])) for d in segment]
        out["periods"][tag] = dict(
            first=segment[0],
            last=segment[-1],
            days=len(segment),
            last_exit=window(segment[-1], 1)[0],
            **{k: paired(results, k) for k in NAMES[1:]},
        )
    return out


def origin(p):
    if (
        p.get("source") == "TRUE_FORWARD"
        and p.get("boundary")
        and instant(p["recorded"]).astimezone(TZ).date().isoformat() < p["target"]
        and p["boundary"]["policy"] == RULES
    ):
        return "TRUE_FORWARD"
    return "HISTORICAL_REPLAY"


if __name__ == "__main__":
    from audit_replay import panel, replay

    markets, syms = panel(Path(sys.argv[1]))
    result = replay_study(replay(markets, syms))
    result["market_digest"] = digest([m["digest"] for m in markets.values()])
    result["universe"] = "2026-12-15"
    print(json.dumps(result, indent=2, allow_nan=False))
