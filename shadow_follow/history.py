"""Read-only historic decomposition. Never feed retrospective IDs or prices to forward fitting."""

import csv
import gzip
import itertools
import json
import sys
from collections import Counter
from datetime import date
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import mean

from feedback_store import instant, read
from market_rules import TZ, trading_end
from shadow_execution.bars import december, valid_path
from shadow_execution.capacity import CAPITAL, ROOT, close_time, dates, lots
from shadow_execution.diversify import check
from shadow_execution.execution import evidence
from shadow_execution.exits import evaluate, replay
from weighted_book import market
from weighted_sim import minute_proof

FILES = {
    "paths": "2e62155f9daed464eef56e1efb6884c92cc34d3bfc53ef5c0e20f56505edf5b5",
    "windows": "ea11b058af2122244c214a021350eb049ce7fc52dfd361a5ee7b11cd811d80e1",
    "recon": "b682546fc4ca40f5ab398bf5258a5b26f01e67411b2b4f969971c5401963b4da",
}
# KAP public notices, inclusive effective dates. Absence here never certifies clearance.
NOTICES = [
    ("BAHKM", "2026-12-03", "2026-12-31", 1705626),
    ("DMRGD", "2026-12-10", "2027-01-08", 1709517),
    ("DMRGD", "2026-12-22", "2027-01-21", 1714552),
    ("EFOR", "2026-12-17", "2027-01-15", 1712689),
    ("USHOL", "2026-12-18", "2027-01-15", 1713362),
    ("EGEGY", "2026-12-18", "2027-01-15", 1713362),
    ("OZYSR", "2026-12-23", "2027-01-22", 1715340),
    ("RTALB", "2026-12-24", "2027-01-22", 1716155),
    ("KLSYN", "2026-11-20", "2026-12-18", 1700399),
]


def inputs(path, name):
    b = (path / (name + ".json.gz")).read_bytes()
    if sha256(b).hexdigest() != FILES[name]:
        raise ValueError("different evidence " + name)
    return json.loads(gzip.decompress(b))


def recheck(books, raw, extra):
    recovered = []
    for x in books:
        d = x["day"]
        official = market(ROOT, d)
        arch = extra["bulletins"][d]
        if (arch["digest"], arch["url"], arch["day"]) != (
            official["digest"],
            official["url"],
            d,
        ):
            raise ValueError("THB identity")
        for r in x["rows"]:
            s = r["symbol"]
            a = arch["bars"][s]
            if any(a[k] != v for k, v in official["bars"][s].items()):
                raise ValueError("bulletin conflict")
            if a["method"] != "SI":
                raise ValueError("unexpected trading method")
            if raw.get(d, {}).get(s):
                continue
            bars = extra["minutes"][d][s]
            exact = valid_path(x, r, bars, a)
            proof = minute_proof(d, bars, a)
            diff = [k for k in proof if proof[k] != r["proof"][k]]
            if exact:
                raw.setdefault(d, {})[s] = bars
            first = next(
                (
                    [p, q]
                    for p, q in zip(r["proof"]["extrema"], proof["extrema"])
                    if p != q
                ),
                None,
            )
            recovered.append(
                {
                    "day": d,
                    "symbol": s,
                    "exact": exact,
                    "diff": diff,
                    "first": first,
                    "received": len(bars),
                    "observed": proof["count"],
                    "official_sha": arch["digest"],
                    "source_hash": proof["sha256"],
                    "expected": r["proof"]["sha256"],
                }
            )
    return recovered


def window_for(book, prices, history):
    d = book["decision"]["signal"]
    symbols = book["decision"]["symbols"]
    ds = dates(d, 21)
    data = {}
    times = {}
    if book["day"] == "2026-12-31":
        # The archived technical book and dated bulletins were observed before the trade.
        for day in ds[-20:]:
            for area in ("technical_v1", "feedback_v1"):
                f = ROOT / area / ("market-" + day + ".json.gz")
                if f.exists():
                    a = read(f)
                    if (
                        instant(a["seen"]) > instant(book["decision"]["recorded"])
                        or a["digest"] != history[day]["digest"]
                    ):
                        raise ValueError("late technical source")
                    break
            else:
                raise ValueError("missing technical")
        return [history[day]["bars"] for day in ds[-20:]], {}, True
    src = prices[d]
    if (
        d != src["day"]
        or list(src["prices"]) != symbols
        or instant(src["stamp"]) > instant(close_time(d))
        or instant(src["generated"]) > instant(src["stamp"])
        or instant(src["generated"]).astimezone(TZ).date().isoformat() != d
    ):
        raise ValueError("future or different source")
    timely = instant(src["generated"]) == instant(book["decision"]["recorded"])
    if not timely and d != "2026-12-15":
        raise ValueError("late source")
    for s, rows in src["prices"].items():
        if [q[0] for q in rows] != ds:
            raise ValueError("truncated or future window")
        for previous, values in itertools.pairwise(rows):
            day, _op, h, l, c, v = values
            off = history[day]["bars"][s]
            if (
                abs(previous[4] - off["prev"]) > 0.005
                or abs(c - off["c"]) > 0.005
                or off["action"]
                or off["suspended"]
                or v <= 0
            ):
                raise ValueError("broken return window")
            if (
                any(abs(a - off[k]) > 0.005 for a, k in [(h, "h"), (l, "l")])
                and day in ds[-14:]
            ):
                times.setdefault(s, []).append(day)
            data.setdefault(day, {})[s] = {
                "c": round(c, 4),
                "h": round(h, 4),
                "l": round(l, 4),
                "prev": round(previous[4], 4),
                "v": v,
            }
    return [data[day] for day in ds[-20:]], times, timely


def atr14(panel, s):
    bars = [p[s] for p in panel[-14:]]
    if len(bars) != 14 or any(
        b.get("action") or b.get("suspended") or not b["v"] or not b["prev"]
        for b in bars
    ):
        return None
    return (
        mean(max(b["h"], b["prev"]) - min(b["l"], b["prev"]) for b in bars)
        / bars[-1]["c"]
    )


def support(r, mode, bars, atr=None):
    # Scenarios may be used only where a path exists. Raw close markers do not imply fills.
    y = replay(bars, r["entry"], r["close"], mode, atr)
    return y


def compare(rows):
    if not rows:
        return {"n": 0, "days": 0, "modes": {}}
    groups = sorted({r["day"] for r in rows})
    vals = {}
    for key in ["standard", "atr", "delay", "trail"]:
        arr = [r[key] for r in rows]
        if any(z is None for z in arr):
            raise ValueError("incomplete comparison")
        changes = [a - r["standard"] for a, r in zip(arr, rows)]
        vals[key] = {
            "mean": mean(arr),
            "difference": mean(changes),
            "better": sum(k > 1e-10 for k in changes),
            "worse": sum(k < -1e-10 for k in changes),
            "worst": min(arr),
            "best": max(arr),
            "daily_mean": mean(
                mean(r[key] for r in rows if r["day"] == d) for d in groups
            ),
        }
    return {"n": len(rows), "days": len(groups), "modes": vals}


def ledger(path):
    raw = inputs(path, "paths")
    recovery = inputs(path, "recon")
    vols = inputs(path, "windows")
    books = december()
    additions = recheck(books, raw, recovery)
    base = evaluate(raw)
    states = evidence()["rows"]
    out = []
    panels = {}
    for book in books:
        d = book["day"]
        signal = book["decision"]["signal"]
        panel, conflicts, on_time = window_for(book, vols, recovery["bulletins"])
        panels[d] = panel
        for original in book["rows"]:
            i = len(out)
            q = base["rows"][i]
            ev = states[i]
            s = q["symbol"]
            if (
                q["day"] != d
                or s != original["symbol"]
                or ev["symbol"] != s
                or ev["day"] != d
            ):
                raise ValueError("different row")
            kap = [n for sym, a, b, n in NOTICES if sym + ".IS" == s and a <= d <= b]
            vbts = ev["state"] == "UNVERIFIED" and bool(kap)
            state = "VBTS_POLICY" if vbts else ev["state"]
            # No negative inference from a recent restrictions list.
            q.update(
                signal=signal,
                rank=original["rank"],
                old=ev["state"],
                status=state,
                method=recovery["bulletins"][d]["bars"][s]["method"],
                notice=kap,
                atr_old=q["atr"],
                atr_original=q["atr_fraction"],
                conflicts=conflicts.get(s, []),
                same_decision=on_time,
            )
            bars = raw.get(d, {}).get(s)
            if bars:
                bars = [
                    v[:5]
                    for v in bars
                    if not (
                        v[0] >= trading_end(date.fromisoformat(d))
                        and v[5] == 0
                        and all(t == q["close"] for t in v[1:5])
                    )
                ]
            else:
                bars = original["proof"]["extrema"]
            official = market(ROOT, d)["bars"][s]
            factor = atr14(panel, s)
            if q["atr_fraction"] is not None and not isclose(
                q["atr_fraction"], factor, abs_tol=1e-5
            ):
                raise ValueError("existing ATR mismatch")
            q["atr_fraction"] = q["atr_fraction"] or factor
            q["atr"] = support(q, "atr", bars, q["atr_fraction"])["net"]
            q["full_close_ok"] = bool(
                official.get("bid")
                and official["cc"] == q["close"]
                and official["cv"] >= lots(CAPITAL * q["weight"] / 100, q["entry"])
            )
            q["common"] = bool(q["full"] and on_time and not q["conflicts"])
            q["strict"] = q["common"] and state == "NO_FLAG"
            q["diff"] = q["standard"] - q["tp_only"]
            q["atr_vs_tp"] = q["atr"] - q["tp_only"]
            q["atr_vs_base"] = q["atr"] - q["standard"]
            q["hold_diff"] = q["standard"] - q["hold"]
            out.append(q)
    return out, additions, panels


def ledger_stats(rows, days, key="archive_net"):
    curve = 1.0
    peak = curve
    dd = 0.0
    tape = []
    for d in days:
        here = [r for r in rows if r["day"] == d]
        pnl = sum(r["weight"] * r[key] / 100 for r in here)
        curve *= 1 + pnl
        peak = max(peak, curve)
        dd = min(dd, curve / peak - 1)
        tape.append(
            {
                "day": d,
                "net": pnl,
                "amount": sum(r["weight"] * 1000 for r in here),
                "picks": [r["symbol"] for r in here],
            }
        )
    return {
        "count": len(rows),
        "days": len(days),
        "active": sum(bool(t["picks"]) for t in tape),
        "net": curve - 1,
        "dd": dd,
        "daily": tape,
        "avg_invested": mean([a["amount"] for a in tape]) if tape else None,
    }


GROUPS = {
    "old": lambda r: True,
    "minus11": lambda r: r["old"] != "BLOCKED",
    "uncertain35": lambda r: r["old"] == "UNVERIFIED",
    "vbts13": lambda r: r["status"] == "VBTS_POLICY",
    "pending22": lambda r: r["status"] == "UNVERIFIED",
    "possible26": lambda r: r["status"] in ("NO_FLAG", "UNVERIFIED"),
    "strict": lambda r: r["status"] == "NO_FLAG",
}


def cash(rows, key):
    days = sorted({r["day"] for r in rows})
    return {
        name: {
            n: ledger_stats(
                [r for r in rows if filter_(r) and r["rank"] <= n], days, key
            )
            for n in (5, 3, 1, 0)
        }
        for name, filter_ in GROUPS.items()
    }


def sector_map(d, decision):
    path = ROOT / "sectors" / (d + ".json")
    if path.exists():
        src = json.loads(path.read_bytes())
        if (
            src["day"] != d
            or instant(src["seen"]).astimezone(TZ).date().isoformat() >= d
        ):
            return {}, "MISSING"
        return src["members"], "DECISION" if instant(src["seen"]) <= instant(
            decision
        ) else "PREOPEN"
    if d == "2026-12-21":
        with open("reference/selection_sectors.csv") as f:
            return {
                r["symbol"]: r["broad"]
                for r in csv.DictReader(f)
                if r["day"] == "2026-12-18" and r["captured"] < d
            }, "PREOPEN"
    return {}, "MISSING"


ARMS = {"sector": (True, False), "correlation": (False, True), "both": (True, True)}


def limits(rows, panels):
    decisions = {x["day"]: x["decision"]["recorded"] for x in december()}
    for r in rows:
        r["cuts"] = {}
        r["pairs"] = {}
    for d, panel in panels.items():
        section = [r for r in rows if r["day"] == d]
        members, when = sector_map(d, decisions[d])
        slots = [
            {"symbol": r["symbol"], "allocated": r["weight"] * 1000} for r in section
        ]
        for arm, (sector, corr) in ARMS.items():
            if sector and any(r["symbol"] not in members for r in section):
                continue
            # Select at decision time. Post-close flags are used only for measurement masks.
            plan = check(slots, members, panel, sector=sector, corr=corr)
            for r, obs in zip(section, plan["rows"], strict=True):
                r["sector_source"] = when
                r["sector"] = members.get(r["symbol"])
                r["cuts"][arm] = obs["limits"]
                if arm == "correlation":
                    r["pairs"] = obs["correlations"]
    result = {}
    for arm in ARMS:
        result[arm] = {}
        for level in ("decision", "preopen"):
            use = [
                r
                for r in rows
                if arm in r["cuts"]
                and (
                    level == "preopen"
                    or (
                        r["same_decision"]
                        and (arm == "correlation" or r["sector_source"] == "DECISION")
                    )
                )
            ]
            days = sorted({r["day"] for r in use})
            groups = {}
            for name, rule in GROUPS.items():
                pool = [r for r in use if rule(r)]
                kept = [r for r in pool if not r["cuts"][arm]]
                before = ledger_stats(pool, days)
                after = ledger_stats(kept, days)
                groups[name] = {
                    "before": before,
                    "after": after,
                    "net_difference": after["net"] - before["net"] if pool else None,
                    "dd_difference": after["dd"] - before["dd"] if pool else None,
                    "removed": [
                        (r["day"], r["symbol"]) for r in pool if r["cuts"][arm]
                    ],
                }
            result[arm][level] = {"days": days, "groups": groups}
    return result


def liquidity(path):
    from shadow_execution.capacity import history
    from shadow_execution.diversify import sectors
    from shadow_execution.execution import blocked
    from shadow_execution.forward import allocation

    out = {}
    for d in ("2026-12-30", "2026-12-31"):
        at = close_time(d)
        snap = read(ROOT / "technical_v1" / f"picks-{d}.json.gz")
        panel = history(ROOT, d, at)
        ind = sectors(ROOT, d, at)
        veto = blocked(ROOT, d, snap["target"], at)
        base = allocation(snap["picks"], panel, ind, veto, diversify=False)
        both = allocation(snap["picks"], panel, ind, veto)
        out[d] = {"day": d, "target": snap["target"], "base": base, "limited": both}
    return out


def calculate(path):
    rows, add, panels = ledger(path)
    info = limits(rows, panels)
    comparisons = {
        "old7": compare([q for q in rows if q["atr_old"] is not None and q["full"]]),
        "raw47": compare([q for q in rows if q["full"]]),
        "common": compare([q for q in rows if q["common"]]),
        "minus11": compare([q for q in rows if q["common"] and q["old"] != "BLOCKED"]),
        "possible26": compare(
            [q for q in rows if q["common"] and GROUPS["possible26"](q)]
        ),
        "strict": compare([q for q in rows if q["strict"]]),
    }
    return {
        "kind": "RESEARCH_ONLY",
        "promoted": False,
        "methods": Counter(r["method"] for r in rows),
        "recovered": add,
        "prior": Counter(r["old"] for r in rows),
        "status": Counter(r["status"] for r in rows),
        "rows": rows,
        "plus": sum(r["diff"] > 1e-10 for r in rows),
        "minus": sum(r["diff"] < -1e-10 for r in rows),
        "paired": comparisons,
        "limits": info,
        "cash": cash(rows, "archive_net"),
        "liquidated": cash(rows, "standard"),
        "liquidity": liquidity(path),
    }


if __name__ == "__main__":
    print(json.dumps(calculate(Path(sys.argv[1])), allow_nan=False, ensure_ascii=False))
