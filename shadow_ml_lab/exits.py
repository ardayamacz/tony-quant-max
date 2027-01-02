"""Paired end-of-day liquidation experiments. Never amend the 09:55 mark-to-market book."""

import json
from collections import Counter
from gzip import open as gzopen
from math import fsum, isfinite
from statistics import mean

from feedback_store import digest
from shadow_execution.bars import december, valid_path
from shadow_execution.capacity import BUDGETS, ROOT, close_time, lots
from shadow_execution.execution import blocked, classify
from weighted_book import market

from .protocol import REGISTRY


def bp_returns(entry, sale, bp):
    """Apply the same two-sided cost convention to both arms, including residual inventory."""
    if (
        not all(map(isfinite, (entry, sale, bp)))
        or not 0 < entry
        or not 0 < sale
        or not 0 <= bp < 10000
    ):
        raise ValueError("invalid liquidation")
    return sale * (10000 - bp) / (entry * (10000 + bp)) - 1


def path_observation(book, row, bars, official):
    """Only observed bars strictly after the first sell stop count as an observed rebound."""
    if bars is None:
        return None
    if not valid_path(book, row, bars, official):
        raise ValueError("minute digest or path mismatch")
    stops = [t for t in row["events"] if t["bp"] < 0]
    h, m = map(int, stops[0]["at"].split(":")) if stops else (0, 0)
    later = [t for t in bars if t[0] > 60 * h + m and t[5] > 0] if stops else []
    regain = next((t[0] for t in later if t[2] >= row["entry"]), None)
    # An omitted minute is not a negative observation. Expose absence of evidence.
    return {
        "stop": bool(stops),
        "recovered_minute": regain,
        "later_prints": len(later),
        "max_gap": row["proof"]["max_gap"],
        "sha256": row["proof"]["sha256"],
    }


def paired(book, row, official, bars=None):
    if row.get("error") or not row.get("proof"):
        return {"day": book["day"], "symbol": row["symbol"], "status": "MISSING", "arms": None}
    events, entry, close = row["events"], row["entry"], row["close"]
    if sum(e["thirds"] for e in events) + row["remaining"] != 3:
        raise ValueError("bad quantities")
    stage = (fsum(t["thirds"] * t["price"] for t in events) + row["remaining"] * close) / 3
    budget = BUDGETS[row["rank"] - 1]
    flags = set(row["flags"])
    q = lots(budget, entry)
    # The hold arm must be able to exit the full position, even if the other already sold.
    if (
        not q
        or not official.get("bid")
        or official.get("cc") != close
        or (official.get("cv") or 0) < q
    ):
        flags.add("FULL_CLOSE_UNVERIFIED")
    if row["ties"]:
        flags.add("ORDER_AMBIGUOUS")
    return {
        "day": book["day"],
        "symbol": row["symbol"],
        "rank": row["rank"],
        "budget": budget,
        "status": "FLAGGED" if flags else "PRICE_ONLY",
        "flags": sorted(flags),
        "first_stop": next((e["at"] for e in events if e["bp"] < 0), None),
        "path": path_observation(book, row, bars, official),
        "arms": {
            str(bp): {"stage": bp_returns(entry, stage, bp), "hold": bp_returns(entry, close, bp)}
            for bp in [0, *REGISTRY["slip_bp"]]
        },
    }


def summarize(rows):
    """Per-position, not portfolio P&L. Observations sharing a market date are clustered."""

    def stats(bp):
        pairs = [r["arms"][str(bp)] for r in rows]
        delta = [p["stage"] - p["hold"] for p in pairs]
        return {
            "stage": mean(p["stage"] for p in pairs),
            "hold": mean(p["hold"] for p in pairs),
            "stage_minus_hold": mean(delta),
            "better": sum(d > 1e-12 for d in delta),
            "worse": sum(d < -1e-12 for d in delta),
            "lost_winner": sum(p["hold"] > 0 > p["stage"] for p in pairs),
            "loss_cushioned": sum(p["hold"] < 0 and d > 1e-12 for p, d in zip(pairs, delta)),
            "worst_stage": min(p["stage"] for p in pairs),
            "worst_hold": min(p["hold"] for p in pairs),
        }

    return {
        "positions": len(rows),
        "sessions": len({r["day"] for r in rows}),
        "by_bp": {str(bp): stats(bp) for bp in [0, *REGISTRY["slip_bp"]]} if rows else {},
    }


def execution_check(row, official, veto):
    rule = classify(row["symbol"], official, row.get("flags", []), veto)
    if rule["state"] == "NO_FLAG" and row["status"] != "PRICE_ONLY":
        rule["state"] = "UNVERIFIED"
    return rule


def study(root=ROOT, path=None):
    from .recovery import coverage, groups, observation

    files = {}
    events = []
    if isinstance(path, dict):
        files = path
    elif path is not None:
        with gzopen(path, "rt") as f:
            files = json.load(f)
    rows, seals = [], {}
    for book in december(root):
        d = book["day"]
        seals[d] = digest(book)
        official = market(root, d)["bars"]
        signal = book["decision"]["signal"]
        veto = blocked(root, signal, d, close_time(signal))
        for r in book["rows"]:
            name = r["symbol"]
            case = paired(book, r, official[name], files.get(d, {}).get(name))
            case["execution"] = execution_check(case, official[name], veto)
            event = observation(case, r, files.get(d, {}).get(name))
            if event is not None:
                events.append(event)
            rows.append(case)
    known = {(r["day"], r["symbol"]) for r in rows}
    if any((d, s) not in known for d in files for s in files[d]):
        raise ValueError("unexpected minute record")
    price = [r for r in rows if r["arms"]]
    clean = [r for r in price if r["status"] == "PRICE_ONLY"]
    paths = [r["path"] for r in price if r["path"] is not None]
    post = [r for r in price if r["path"] and r["path"]["stop"] and r["path"]["later_prints"]]
    regained = [r for r in post if r["path"]["recovered_minute"] is not None]
    return {
        "evidence": "HISTORICAL_PRICE_ONLY",
        "coverage": coverage(rows),
        "cohorts": groups(events),
        "recovery_details": events,
        "days": seals,
        "all_price": summarize(price),
        "no_price_warning": summarize(clean),
        "policy_checked": summarize([r for r in clean if r["execution"]["state"] == "NO_FLAG"]),
        "execution": dict(Counter(r["execution"]["state"] for r in rows)),
        "states": dict(Counter(r["status"] for r in rows)),
        "paths": len(paths),
        "without_path": len(rows) - len(paths),
        "stops_with_later_trades": len(post),
        "observed_regain": len(regained),
        "regain_net_positive": {
            str(bp): sum(r["arms"][str(bp)]["hold"] > 0 for r in regained)
            for bp in REGISTRY["slip_bp"]
        },
        "stops": sum(r["first_stop"] is not None for r in price),
        "regain_no_flag": sum(r["execution"]["state"] == "NO_FLAG" for r in regained),
        "details": rows,
    }
