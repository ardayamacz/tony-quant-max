"""Private, reproducible analysis of costs, quantities and sale capacity. No market requests."""

import json
import sys
from collections import Counter
from math import fsum
from pathlib import Path
from statistics import mean

from shadow_execution.bars import december
from shadow_execution.capacity import count
from weighted_sim import dec

from .coverage import examine
from .history import FILES, inputs, ledger, ledger_stats, limits, recheck
from .orders import ARMS, BUY, READY, affordable, replay_orders
from .sensitivity import panel_before, trade_rows

SCENARIOS = (100, 10, 5, 1)


def fee_count(panel, symbol, budget):
    """Apply the unchanged auction test using exact affordable lots for each session."""
    if count(panel, symbol, budget) is None:
        return None
    hits = 0
    for day in panel:
        b = day[symbol]
        if b.get("action") or b.get("suspended") or not (b.get("o") or 0) > 0:
            continue
        qty = affordable(budget, b["o"])
        if (
            b.get("ao") == b["o"]
            and b.get("cc") == b.get("c")
            and (b.get("c") or 0) > 0
            and 0 < qty <= min(b.get("av") or 0, b.get("cv") or 0)
        ):
            hits += 1
    return hits


def fits(arm, rate):
    """Additional participation limit only at the time of each intraday sale."""
    if arm["state"] != READY:
        return False
    return all(m["required"] <= m["volume"] * rate // 100 for m in arm["intraday"])


def cases(path):
    before = trade_rows(path)
    raw = inputs(path, "paths")
    extra = inputs(path, "recon")
    books = december()
    recheck(books, raw, extra)
    # Never read any past ATR window for the forward book.
    ref, _, windows = ledger(path)
    limits(ref, windows)
    out = []
    for x in books:
        day = x["day"]
        prior, coverage = panel_before(x, extra["bulletins"])
        for row in x["rows"]:
            i = len(out)
            old, b = before[i], ref[i]
            s = row["symbol"]
            if any((r["day"], r["symbol"]) != (day, s) for r in (old, b)):
                raise ValueError("detached case")
            atr = (
                b["atr_fraction"] if b["same_decision"] and not b["conflicts"] else None
            )
            bar = extra["bulletins"][day]["bars"][s]
            bars = raw[day].get(s)
            info = examine(x, row, bar, atr, bars)
            answer = replay_orders(x, row, bar, atr, info, bars)
            # Freeze the old selection. Separately check whether the fee would
            # have changed an 18/20 decision on the very same observed prices.
            flat = fee_count(prior, s, 10000)
            sized = fee_count(prior, s, old["budget"])
            if flat is None or sized is None or coverage != old["archive_days"]:
                raise ValueError("unpaired decision window")
            standard = answer["arms"]["standard"]
            before_cost = old["lots"] * dec(row["entry"]) * BUY
            if (before_cost > old["budget"]) != (answer["lots"] < old["lots"]):
                raise ValueError("lot cost discrepancy")
            if old["common"] and not all(
                answer["arms"][k]["model_pnl"] is not None for k in ARMS
            ):
                raise ValueError("missing common arm")
            out.append(
                {
                    **answer,
                    "day": day,
                    "signal": old["signal"],
                    "entry": row["entry"],
                    "status": old["status"],
                    "source_full": old["full"],
                    "common": old["common"],
                    "nominal_lots": old["lots"],
                    "over": max(0.0, float(before_cost - old["budget"])),
                    "nominal_pnl": old["pnl"],
                    "conditional": old["conditional"],
                    "pass_flat": old["pass_flat"],
                    "pass_sized": old["pass_sized"],
                    "weight": old["weight"],
                    "earlier": old["standard"],
                    "revised": standard["net"],
                    "model_only": standard["model_pnl"] / answer["budget"],
                    "flat_count": old["flat"],
                    "sized_count": old["sized"],
                    "archive_days": coverage,
                    "flat_after_cost": flat,
                    "sized_after_cost": sized,
                    "sector": b["sector"],
                    "sector_source": b["sector_source"],
                    "cuts": b["cuts"],
                    "same_decision": b["same_decision"],
                    "price_stop_delta": b["diff"],
                }
            )
    if len(out) != len(before):
        raise ValueError("missing observations")
    return out


def contrast(pool, days):
    by_gate = {}
    for gate, selected in [
        ("initial", pool),
        ("flat", [r for r in pool if r["pass_flat"]]),
        ("sized", [r for r in pool if r["pass_sized"]]),
    ]:
        if any(r["revised"] is None for r in selected):
            raise ValueError("unmeasured return")
        by_gate[gate] = {
            k: ledger_stats(selected, days, k) for k in ("earlier", "revised")
        }
    skipped = [r for r in pool if r["pass_flat"] and not r["pass_sized"]]
    # A less expensive small slot may also be restored.
    back = [r for r in pool if not r["pass_flat"] and r["pass_sized"]]

    def movement(xs):
        return {
            "n": len(xs),
            "before": fsum(r["nominal_pnl"] for r in xs) if xs else None,
            "positive": fsum(max(0, r["arms"]["standard"]["pnl"]) for r in xs)
            if xs
            else None,
            "negative": fsum(max(0, -r["arms"]["standard"]["pnl"]) for r in xs)
            if xs
            else None,
            "after": fsum(r["arms"]["standard"]["pnl"] for r in xs) if xs else None,
        }

    return {
        "baskets": by_gate,
        "skipped": movement(skipped),
        "restored": movement(back),
    }


def compare(pool):
    if not pool:
        return {"n": 0, "days": 0, "means": None, "atr_delta": None}
    means = {k: mean(r["arms"][k]["net"] for r in pool) for k in ARMS}
    return {
        "n": len(pool),
        "days": len({r["day"] for r in pool}),
        "means": means,
        "atr_delta": means["atr"] - means["standard"],
    }


def exposure(rows, pool, arm, decision):
    """Keep the fixed order of the original basket. Never refill a rejected slot."""
    days = sorted(
        {
            r["day"]
            for r in rows
            if arm in r["cuts"]
            and (
                not decision
                or (
                    r["same_decision"]
                    and (arm == "correlation" or r["sector_source"] == "DECISION")
                )
            )
        }
    )
    for r in rows:
        if r["day"] in days and (
            arm not in r["cuts"]
            or set(r["cuts"][arm]) & {"UNKNOWN_SECTOR", "NO_WINDOW"}
        ):
            raise ValueError("uncertain allocation")
    used = [r for r in pool if r["day"] in days]
    if not used:
        return {"days": days, "before": None, "after": None}
    kept = [r for r in used if not r["cuts"][arm]]
    return {
        "days": days,
        "before": ledger_stats(used, days, "revised"),
        "after": ledger_stats(kept, days, "revised"),
        "removed": [[r["day"], r["symbol"]] for r in used if r["cuts"][arm]],
    }


def protection(pool, mode):
    """Hold take-profits fixed and require valid volumes in both variants."""
    pairs = []
    for r in pool:
        left, right = r["arms"][mode], r["arms"]["tp_only"]
        if left["state"] != READY or right["state"] != READY:
            continue
        pairs.append((left["net"], right["net"]))
    return {
        "n": len(pairs),
        "missing": len(pool) - len(pairs),
        "prevented": sum(b < 0 and a - b > 1e-10 for a, b in pairs),
        "improved": sum(a - b > 1e-10 for a, b in pairs),
        "worse": sum(b - a > 1e-10 for a, b in pairs),
        "same": sum(abs(b - a) <= 1e-10 for a, b in pairs),
        "delta_mean": mean(a - b for a, b in pairs) if pairs else None,
    }


def assess(path):
    rows = cases(path)
    days = sorted({r["day"] for r in rows})
    allowed = [r for r in rows if r["status"] in ("UNVERIFIED", "NO_FLAG")]
    conditional = [r for r in allowed if fits(r["arms"]["standard"], 100)]
    clear = [r for r in conditional if r["status"] == "NO_FLAG"]
    prior = [r for r in conditional if r["conditional"]]
    common = [r for r in rows if r["common"]]
    shared = [r for r in common if all(fits(r["arms"][k], 100) for k in ARMS)]
    short = {}
    for rate in SCENARIOS:
        okay = [r for r in allowed if fits(r["arms"]["standard"], rate)]
        removed = [r for r in conditional if r not in okay]
        short[str(rate)] = {
            "n": len(okay),
            "unflagged": sum(r["status"] == "NO_FLAG" for r in okay),
            "excluded_from_100": [[r["day"], r["symbol"]] for r in removed],
            "paired4": sum(
                all(fits(r["arms"][k], rate) for k in ARMS)
                for r in clear
                if r["common"]
            ),
            "measurable_skips": sum(
                r["pass_flat"] and not r["pass_sized"]
                for r in okay
                if r["status"] == "NO_FLAG"
            ),
        }
    return {
        "mode": "SHADOW_ONLY",
        "promoted": False,
        "inputs": FILES,
        "days": days,
        "changed": sum(r["over"] > 0 for r in rows),
        "old_excess": fsum(r["over"] for r in rows),
        "highest_excess": max(r["over"] for r in rows),
        "selection_changed": [
            [r["day"], r["symbol"], gate]
            for r in rows
            for gate in ("flat", "sized")
            if r["pass_" + gate] != (r[gate + "_after_cost"] >= 18)
        ],
        "residual": fsum(r["unused"] for r in rows),
        "by_arm": {k: dict(Counter(r["arms"][k]["state"] for r in rows)) for k in ARMS},
        "dispersion": short,
        "price_only_all": {
            k: ledger_stats(rows, days, k) for k in ("earlier", "model_only")
        },
        "conditional": contrast(conditional, days),
        "same_rows": contrast(prior, days),
        "conditional_without_last": contrast(
            [r for r in conditional if r["day"] != days[-1]], days[:-1]
        ),
        "clear": contrast(clear, days),
        "matched_stops": {
            "volume_only": compare(shared),
            "conditional": compare([r for r in shared if r in conditional]),
            "clear": compare([r for r in shared if r in clear]),
        },
        "stop_effect": {
            key: {
                "standard": protection(sample, "standard"),
                "atr": protection([r for r in sample if r["common"]], "atr"),
            }
            for key, sample in (
                ("all", rows),
                ("conditional", conditional),
                ("clear", clear),
            )
        },
        "limits": {
            timing: {
                arm: {
                    key: exposure(rows, sample, arm, timing == "decision")
                    for key, sample in (("conditional", conditional), ("clear", clear))
                }
                for arm in ("sector", "correlation", "both")
            }
            for timing in ("decision", "preopen")
        },
        "cash": {
            key: {
                str(n): ledger_stats(
                    [r for r in sample if r["rank"] <= n], days, "revised"
                )
                for n in (5, 3, 1, 0)
            }
            for key, sample in (("clear", clear), ("conditional", conditional))
        },
        "rows": rows,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            assess(Path(sys.argv[1])),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
        )
    )
