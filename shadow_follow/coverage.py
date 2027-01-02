"""Read-only SHADOW diagnostics. No downloads, new orders, labels or backfills."""

import re
from collections import Counter
from datetime import date
from math import isfinite

from daily_measures import validate
from feedback_store import digest, instant, read, window
from market_rules import TZ, completed_session, prior_session, trading_end
from shadow_execution.bars import valid_path
from shadow_execution.capacity import CAPITAL, lots
from shadow_execution.execution import classify
from shadow_execution.exits import replay
from weighted_book import filename, market, verify_day
from weighted_sim import OPEN, UP, dec

from .orders import replay_orders, screened_plans, screened_summary

MODES = ("standard", "atr", "delay", "trail")


def _verify(proof, entry, close, official, end):
    """Validate the price envelope before relying on the first-touch property."""
    seq = proof["extrema"]
    count, last = proof["count"], proof["last"]
    if (
        not end
        or not seq
        or seq[0][:2] != [OPEN, entry]
        or official["ao"] != entry
        or official["c"] != close
        or not re.fullmatch(r"[0-9a-f]{64}", proof["sha256"])
        or type(count) is not int
        or type(last) is not int
        or not len(seq) <= count <= last - OPEN + 1
        or not seq[-1][0] <= last <= end + 10
        or (count == len(seq) and last != seq[-1][0])
    ):
        raise ValueError("invalid extrema identity")
    high, low, prev = 0, float("inf"), OPEN - 1
    for t, op, h, l, c in seq:
        if (
            type(t) is not int
            or not prev < t <= last
            or not all(isfinite(v) for v in (op, h, l, c))
            or not 0 < l <= min(op, c) <= max(op, c) <= h
            or (h <= high and l >= low)
        ):
            raise ValueError("invalid extreme")
        high, low, prev = max(h, high), min(l, low), t
    if max(high, close) != official["h"] or min(low, close) != official["l"]:
        raise ValueError("extrema differ from bulletin")


def uncertainty(proof, entry, mode, trade):
    """First interval in which an omitted bar could trigger an open stop.

    An omitted minute can repeat earlier prices, never a new session high
    or low. It cannot set a higher peak, hit a fresh fixed take-profit or
    change an always-active fixed first touch. Delay and trailing stops
    require a check after activation and after each recorded peak.
    """
    seq = proof["extrema"]
    if mode not in ("delay", "trail") or proof["count"] == len(seq):
        return None
    paid = {}
    for t, k, n, _ in trade["events"]:
        paid.setdefault(t, []).append((k, n))
    left, used, top, bottom = 3, set(), dec(entry), dec(entry)
    for i, (stamp, _o, h, l, _c) in enumerate(seq):
        for k, n in paid.get(stamp, []):
            left -= n
            used.add(k)
        if not left:
            return None
        top, bottom = max(top, dec(h)), min(bottom, dec(l))
        lo = max(stamp + 1, OPEN + 15) if mode == "delay" else stamp + 1
        hi = seq[i + 1][0] - 1 if i + 1 < len(seq) else proof["last"]
        if lo > hi:
            continue
        base = (
            top
            if mode == "trail" and top >= dec(entry) * (10000 + UP[0]) / 10000
            else dec(entry)
        )
        for j in (1, 2):
            if -j not in used and bottom <= base * (100 - j) / 100:
                return [lo, hi]
    return None


def volume_gate(events, qty, bars, end):
    """Necessary minute volume only. Combine all simultaneous thirds before rounding."""
    if qty <= 0:
        raise ValueError("invalid lots")
    need = Counter()
    for stamp, _k, thirds, _price in events:
        need[stamp] += thirds
    if sum(need.values()) > 3 or any(n < 1 for n in need.values()):
        raise ValueError("bad exit size")
    book = {b[0]: b[5] for b in bars or ()}
    details = []
    for stamp, thirds in sorted(need.items()):
        vol = book.get(stamp)
        # Closing markers cannot prove capacity. Compare with the theoretical
        # third, not the volume of another minute or the day's cumulative volume.
        valid = stamp < end and type(vol) is int and vol >= 0
        minimum, remainder = divmod(qty * thirds, 3)
        if not valid:
            status = "UNKNOWN"
        elif vol < minimum:
            status = "SHORT"
        elif vol < minimum + bool(remainder):
            status = "ROUNDING"
        else:
            status = "COVERED"
        details.append(
            {
                "time": stamp,
                "thirds": thirds,
                "minimum": minimum,
                "maximum": minimum + bool(remainder),
                "volume": vol if valid else None,
                "state": status,
            }
        )
    states = {x["state"] for x in details}
    status = next(
        (v for v in ("SHORT", "UNKNOWN", "ROUNDING", "COVERED") if v in states),
        "NO_SALE",
    )
    return {"state": status, "minutes": details}


def examine(tape, row, official, atr=None, bars=None):
    """Exact for the archived simulation rule. Never treat a touch as a fill."""
    if row.get("error"):
        return {"state": "MISSING", "reason": row["error"], "arms": {}}
    proof, entry, close = row["proof"], row["entry"], row["close"]
    end = trading_end(date.fromisoformat(tape["day"]))
    _verify(proof, entry, close, official, end)
    if bars is not None and not valid_path(tape, row, bars, official):
        raise ValueError("minute mismatch")
    ext = proof["extrema"]
    full = (
        None
        if bars is None
        else [
            b[:5]
            for b in bars
            if not (b[0] >= end and b[5] == 0 and all(z == close for z in b[1:5]))
        ]
    )
    qty = lots(row["weight"] * CAPITAL // 100, entry)
    if not qty:
        return {"state": "MISSING", "reason": "NO_LOT", "arms": {}}
    arms = {}
    for mode in MODES:
        if mode == "atr" and not atr:
            arms[mode] = {"basis": "NO_PRIOR_ATR", "net": None}
            continue
        small = replay(ext, entry, close, mode, atr)
        gap = uncertainty(proof, entry, mode, small)
        if full is not None:
            result = replay(full, entry, close, mode, atr)
            if not gap and result != small:
                raise ValueError("counterexample to exact exit")
        elif gap:
            arms[mode] = {"basis": "AMBIGUOUS", "net": None, "gap": gap}
            continue
        else:
            result = small
        if mode == "standard" and abs(result["archive"] - row["net10"]) > 1e-10:
            raise ValueError("staged control drift")
        left = result["remaining"]
        closing = not left or bool(
            official.get("bid")
            and official.get("cc") == close
            and (official.get("cv") or 0) * 3 >= qty * left
        )
        arms[mode] = {
            "basis": "FULL" if full is not None else "EXTREMA_ONLY",
            "gap": gap,
            "net": result["net"],
            "remaining": left,
            "auction": bool((official.get("av") or 0) >= qty and closing),
            "volume": volume_gate(result["events"], qty, bars, end),
        }
    return {"state": "PRICE_ONLY", "full": full is not None, "lots": qty, "arms": arms}


def source_check(record, names):
    d, target = record["day"], record["target"]
    at = instant(record["recorded"])
    if (
        window(d, 1)[0] != target
        or at.astimezone(TZ).date().isoformat() != d
        or completed_session(at) != d
        or record["picks"] != names
    ):
        raise ValueError("wrong source basket or day")
    data = record["measures"]
    validate(data, d, target, at)
    src = data["sources"]
    if len({s["url"] for s in src}) != len(src):
        raise ValueError("duplicate measure source")
    by_source = []
    for s in src:
        if len(set(s["active"])) != len(s["active"]) or any(
            not re.fullmatch(r"[A-Z0-9]{1,12}\.IS", k) for k in s["active"]
        ):
            raise ValueError("invalid measure coverage")
        by_source.append(set(s["active"]))
    union = set.union(*by_source)
    common = set.intersection(*by_source)
    return {
        "day": d,
        "target": target,
        "recorded": record["recorded"],
        "technical": digest(record),
        "sources": [{k: s[k] for k in ("url", "sha256", "seen")} for s in src],
        "source_counts": [len(x) for x in by_source],
        "union": len(union),
        "common": len(common),
        "different": sorted(union - common),
        "disputed_picks": sorted((union - common) & set(names)),
        "restricted_picks": sorted(union & set(names)),
        "single_source": len(src) == 1,
    }


def decision_check(root, d, names, at, expected):
    raw = read(root / "technical_v1" / f"picks-{d}.json.gz")
    if digest(raw) != expected or instant(raw["recorded"]) > instant(at):
        raise ValueError("changed or late policy")
    return source_check(raw, names)


def closing_check(root, day, at, book):
    """Allow an operational check on day one, never create a prior prediction."""
    if (
        instant(at).astimezone(TZ).date().isoformat() != day
        or completed_session(instant(at)) != day
    ):
        raise ValueError("outside close")
    signal = prior_session(date.fromisoformat(day))
    prior = book.get(signal)
    base = {
        "day": day,
        "signal": signal,
        "prior_shadow": prior is not None,
        "diagnostic_only": True,
        "promoted": False,
        "rows": [],
    }
    if not filename(root, day).is_file():
        return {**base, "state": "MISSING_TAPE"}
    tape = verify_day(root, day)
    if tape["day"] != day or tape["series"] != "NEW":
        return {**base, "state": "OUTSIDE_FORWARD"}
    b = market(root, day)
    choice = tape["decision"]
    if (
        choice["signal"] != signal
        or choice["source"] != "BIRLESIK-1"
        or not instant(choice["recorded"]) < instant(tape["observed"]) < instant(at)
        or not instant(b["seen"]) <= instant(tape["observed"])
        or instant(tape["observed"]).astimezone(TZ).date().isoformat() != day
        or b["day"] != day
        or len(choice["symbols"]) != len(set(choice["symbols"]))
        or choice["symbols"] != [r["symbol"] for r in tape["rows"]]
    ):
        raise ValueError("unmatched closing source")
    src = decision_check(
        root, signal, choice["symbols"], choice["recorded"], choice["sha256"]
    )
    if src["recorded"] != choice["recorded"]:
        raise ValueError("detached decision timestamp")
    if prior is not None and not (
        prior["day"] == signal
        and prior["target"] == day
        and prior["technical"] == choice["sha256"]
        and instant(prior["issued"]) < instant(tape["observed"])
    ):
        raise ValueError("unmatched prior shadow")
    # On day one the only permissible comparison is input / price coverage.
    # No ATR or missed profit is attributed to a non-existent SHADOW signal.
    for row in tape["rows"]:
        s = row["symbol"]
        official = b["bars"].get(s, {})
        atr = prior["atr"].get(s) if prior else None
        info = examine(tape, row, official, atr, row.get("bars"))
        ctrl = classify(s, official, row.get("flags", []), set(src["restricted_picks"]))
        base["rows"].append(
            {
                "symbol": s,
                "rank": row["rank"],
                "budget": row["weight"] * CAPITAL // 100,
                "conditions": ctrl if info["state"] != "MISSING" else None,
                "order": replay_orders(tape, row, official, atr, info, row.get("bars")),
                **info,
            }
        )
    plan = (prior or {}).get("plans", {}).get("birlesik5")
    base["screened_plans"] = (
        screened_plans(base["rows"], plan) if plan is not None else None
    )
    base.update(
        state="OBSERVED",
        sources=src,
        tape_sha256=digest(tape),
        bulletin_digest=b["digest"],
        expected=len(choice["symbols"]),
    )
    return base


def compact_check(result):
    rows = result["rows"]
    states = Counter(
        r["conditions"]["state"] if r["conditions"] else "MISSING" for r in rows
    )
    known = {
        m: sum(r["arms"].get(m, {}).get("net") is not None for r in rows) for m in MODES
    }
    common = [
        r
        for r in rows
        if all(r["arms"].get(m, {}).get("net") is not None for m in MODES)
    ]
    price_means = {
        m: sum(r["arms"][m]["net"] for r in common) / len(common) if common else None
        for m in MODES
    }
    vols = Counter(r["arms"]["standard"]["volume"]["state"] for r in rows if r["arms"])
    return {
        **{k: v for k, v in result.items() if k not in ("rows", "sources")},
        "conditions": dict(states),
        "conditions_basis": "AUCTION_METHOD_POLICY_ONLY",
        "previous_sources": {
            k: v
            for k, v in result.get("sources", {}).items()
            if k
            in (
                "day",
                "target",
                "single_source",
                "disputed_picks",
                "restricted_picks",
                "technical",
            )
        },
        "full_minutes": sum(r.get("full", False) for r in rows),
        "standard_volume": dict(vols),
        "price_known": known,
        "common": len(common),
        "price_means": price_means,
        "volume_screened": screened_summary(rows)
        if result["state"] == "OBSERVED"
        else None,
        "unknown_price_rows": [r["symbol"] for r in rows if not r["arms"]],
        "ambiguous": [
            [r["symbol"], mode]
            for r in rows
            for mode, a in r["arms"].items()
            if a["basis"] == "AMBIGUOUS"
        ],
    }
