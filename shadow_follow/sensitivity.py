"""December-only diagnostics. Hold membership and budget fixed, never train or write."""

import json
import sys
from collections import Counter
from math import fsum, isclose
from pathlib import Path
from statistics import mean

import bist_daily
from feedback_store import read, window
from shadow_execution.bars import december
from shadow_execution.capacity import ROOT, count, history
from technical_radar import dates

from .coverage import MODES, examine, source_check
from .history import FILES, NOTICES, compare, inputs, ledger, ledger_stats, recheck


def panel_before(tape, archive):
    choice = tape["decision"]
    signal = choice["signal"]
    days = dates(signal, 20)
    if (
        days[-1] != signal
        or window(signal, 1)[0] != tape["day"]
        or len(set(days)) != 20
    ):
        raise ValueError("lookahead")
    earlier = history(ROOT, signal, choice["recorded"])
    panel = []
    for day, orig in zip(days, earlier, strict=True):
        item = archive[day]
        if item["day"] != day or item["url"] != bist_daily.source(day):
            raise ValueError("misdated market data")
        now = item["bars"]
        for s in choice["symbols"]:
            if not now.get(s) or (
                orig
                and (s not in orig or any(now[s][k] != v for k, v in orig[s].items()))
            ):
                raise ValueError("missing or revised capacity evidence")
        panel.append(now)
    return panel, sum(bool(p) for p in earlier)


def trade_rows(path):
    rows = ledger(path)[0]
    books = december()
    raw = inputs(path, "paths")
    extra = inputs(path, "recon")
    recheck(books, raw, extra)
    all_rows = []
    for x in books:
        day = x["day"]
        panel, coverage = panel_before(x, extra["bulletins"])
        for row in x["rows"]:
            s = row["symbol"]
            ref = rows[len(all_rows)]
            if (ref["day"], ref["symbol"]) != (day, s):
                raise ValueError("out of order")
            cost = 1000 * row["weight"]
            official = extra["bulletins"][day]["bars"][s]
            atr = (
                ref["atr_fraction"]
                if ref["same_decision"] and not ref["conflicts"]
                else None
            )
            proof = examine(x, row, official, atr, raw[day].get(s))
            arms = proof["arms"]
            for k, a in arms.items():
                if (
                    a["net"] is not None
                    and ref[k] is not None
                    and not isclose(a["net"], ref[k], abs_tol=1e-12)
                ):
                    raise ValueError("exit mismatch")
            a = arms["standard"]
            both = all(arms[k]["net"] is not None for k in MODES)
            n0 = count(panel, s, 10000)
            n1 = count(panel, s, cost)
            if n0 is None or n1 is None:
                raise ValueError("unknown capacity")
            # A restriction ending at signal close need not cover the trade.
            signal = ref["signal"]
            prior_only = [
                n
                for symbol, begin, end, n in NOTICES
                if symbol + ".IS" == s and begin <= signal <= end < day
            ]
            all_rows.append(
                dict(
                    day=day,
                    signal=signal,
                    symbol=s,
                    rank=row["rank"],
                    weight=row["weight"],
                    status=ref["status"],
                    notice=ref["notice"],
                    signal_only=prior_only,
                    lots=proof["lots"],
                    budget=cost,
                    archive_days=coverage,
                    flat=n0,
                    sized=n1,
                    pass_flat=n0 >= 18,
                    pass_sized=n1 >= 18,
                    volume=a["volume"]["state"],
                    full=proof["full"],
                    common=ref["common"],
                    usable=both,
                    arms=arms,
                    **{k: v["net"] for k, v in arms.items()},
                    conditional=ref["status"] in ("NO_FLAG", "UNVERIFIED")
                    and a["auction"]
                    and a["volume"]["state"] in ("COVERED", "NO_SALE"),
                    pnl=a["net"] * cost,
                )
            )
    return all_rows


def opportunity(rows, days):
    rejected = [r for r in rows if not r["pass_sized"]]
    newly = [r for r in rejected if r["pass_flat"]]
    restored = [r for r in rows if r["pass_sized"] and not r["pass_flat"]]

    def group(omitted):
        pnl = [r["pnl"] for r in omitted]
        return {
            "count": len(pnl),
            "winners": sum(x > 0 for x in pnl),
            "losers": sum(x < 0 for x in pnl),
            "skipped_positive": fsum(max(0, x) for x in pnl),
            "avoided_loss": fsum(max(0, -x) for x in pnl),
            "skipped_net": fsum(pnl),
        }

    return {
        "groups": {
            name: group(skip)
            for name, skip in (
                ("all_skips", rejected),
                ("extra_skips", newly),
                ("reinstated", restored),
            )
        },
        "basket": {
            key: ledger_stats(pool, days, "standard")
            for key, pool in (
                ("ungated", rows),
                ("flat", [r for r in rows if r["pass_flat"]]),
                ("sized", [r for r in rows if r["pass_sized"]]),
            )
        },
    }


def influence(rows, key):
    out = []
    for v in sorted({r[key] for r in rows}):
        remaining = [r for r in rows if r[key] != v]
        if not remaining:
            continue
        out.append(
            {
                "omit": v,
                "n": len(remaining),
                "atr": mean(r["atr"] - r["standard"] for r in remaining),
            }
        )
    return out


def calculate(path):
    rows = trade_rows(path)
    days = sorted({r["day"] for r in rows})
    t = {r["signal"] for r in rows if r["archive_days"] == 20}
    ref = [r for r in rows if r["common"]]
    extended = [r for r in rows if r["usable"]]
    verified = [r for r in rows if r["status"] == "NO_FLAG"]
    eligible = [r for r in rows if r["conditional"]]
    dated = [r for r in eligible if r["archive_days"] == 20]
    strict = [r for r in eligible if r["status"] == "NO_FLAG"]
    archives = {}
    for d in ("2026-12-30", "2026-12-31"):
        seed = read(ROOT / "technical_v1" / f"picks-{d}.json.gz")
        archives[d] = source_check(seed, seed["picks"])
    minus_last = opportunity([r for r in eligible if r["day"] != days[-1]], days[:-1])
    return {
        "conditional_without_last": minus_last,
        "purpose": "RETROSPECTIVE_PRICE_ONLY",
        "promoted": False,
        "inputs": FILES,
        "status": dict(Counter(r["status"] for r in rows)),
        "full": sum(r["full"] for r in rows),
        "volume": dict(Counter(r["volume"] for r in rows)),
        "sources": archives,
        "timely_signals": sorted(t),
        "sufficiency": {
            k: sum(
                r["full"] and a["basis"] == "FULL" and not a["gap"]
                for r in rows
                for a in (r["arms"][k],)
            )
            for k in MODES
        },
        "stops": {
            k: compare(v)
            for k, v in (
                ("common", ref),
                ("extended", extended),
                (
                    "extended_without_blocks",
                    [r for r in extended if r["status"] != "BLOCKED"],
                ),
                ("common_unflagged", [r for r in verified if r["common"]]),
            )
        },
        "influence": {key: influence(ref, key) for key in ("day", "symbol")},
        "liquidity": {
            k: opportunity(v, days)
            for k, v in (
                ("all", rows),
                ("minus11", [r for r in rows if r["status"] != "BLOCKED"]),
                ("open22", [r for r in rows if r["status"] == "UNVERIFIED"]),
                (
                    "without_veto",
                    [r for r in rows if r["status"] in ("NO_FLAG", "UNVERIFIED")],
                ),
                ("conditional", eligible),
                ("unflagged", strict),
            )
        },
        "at_time": opportunity(
            dated,
            [d for d in days if any(r["day"] == d and r["signal"] in t for r in rows)],
        ),
        "rows": rows,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            calculate(Path(sys.argv[1])),
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )
