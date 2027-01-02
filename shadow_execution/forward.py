"""No broker, production or historical forecast writes. Run against a pinned read-only close."""

import json
from datetime import UTC, datetime
from pathlib import Path

from adaptive_ml.engine import latest, verify
from adaptive_ml.inputs import frame, outcomes
from feedback_store import digest, freeze, instant, read, window
from market_rules import TZ, completed_session, is_calendar_verified
from shadow_follow.coverage import closing_check, decision_check
from shadow_follow.monitor import opportunity
from shadow_follow.monitor import score as score_frozen
from shadow_follow.orders import affordable, cash_parts, comparison, incomplete
from shadow_ml_lab.integration import planning, review, trace
from weighted_book import verify_day

from .capacity import CAPITAL, ROOT, SIZES, history, lots, screen
from .capacity import count as capacity
from .cash import calibrate, choose
from .diversify import check, sectors
from .ensemble import HEADS, orders, performance
from .execution import blocked, classify
from .exits import prior_atr, replay
from .models import run, scores
from .regimes import panel_features, plan, profile_scores
from .threshold import decision

HOME = Path(__file__).resolve().parent / "observations"
VERSION = "execution-shadow-v1"


def archive(home, at):
    items = {}
    parent = None
    for file in sorted(home.glob("*.json.gz")):
        item = read(file)
        d = item["day"]
        when = instant(item["issued"])
        if (
            file.name != d + ".json.gz"
            or item["version"] != VERSION
            or item["parent"] != parent
            or item["kind"] != "SHADOW"
            or item["target"] != window(d, 1)[0]
            or when >= instant(at)
            or when.astimezone(TZ).date().isoformat() != d
            or completed_session(when) != d
        ):
            raise ValueError("corrupt or out-of-order shadow archive")
        parent = digest(item)
        items[d] = item
    return items, parent


def allocation(names, panel, industry, veto, scale=1, diversify=True):
    pre = screen(panel, names, scale)
    for row in pre["slots"]:
        s = row["symbol"]
        rule = classify(s, panel[-1].get(s, {}), [], veto)
        row.update(policy=rule["policy"], unverified=rule["unknown"])
        if rule["state"] != "NO_FLAG":
            row.update(state=rule["state"], allocated=0)
    return check(pre["slots"], industry, panel, sector=diversify, corr=diversify)


def settle(plan, quotes):
    pnl = 0
    n = 0
    missing = []
    for r in plan["rows"]:
        budget = r["invested"]
        if incomplete(r):
            missing.append([r["symbol"], "MISSING_DECISION_INPUT"])
            continue
        if not budget:
            continue
        s = r["symbol"]
        y = quotes.get(s)
        if not y or y["status"] != "PROXY":
            missing.append([s, y["status"] if y else "PENDING"])
            continue
        q = affordable(budget, y["open"])
        if not 0 < q <= y["capacity"]:
            missing.append([s, "ORDER_CAPACITY"])
            continue
        pnl += q * (y["close"] * 0.999 - y["open"] * 1.001)
        n += 1
    return {
        "net": None if missing else pnl / CAPITAL,
        "basis": "CLOSE_PRICE_PROXY",
        "orders": n,
        "errors": missing,
        **cash_parts(plan),
    }


def settle_archive(root, book, d, at, *, lab_results=None, observed=None):
    """Reconstruct outcome vintages at this run only. Never modify a prior decision."""
    if not book:
        return [], [], {}
    ledgers = {}
    for r in outcomes(root, d, at):
        prior = book.get(r["day"])
        y = r["outcomes"].get(1)
        if not prior or not y:
            continue
        if (
            r["run"] != prior["run"]
            or y["end"] != prior["target"]
            or not instant(prior["issued"]) < instant(y["available"]) < instant(at)
        ):
            raise ValueError("decision/outcome mismatch")
        if prior.get("lab") and (
            r["symbol"] in ledgers.get(r["day"], {})
            or (y["id"], y["symbol"], y["n"]) != (r["id"], r["symbol"], 1)
            or y["entry_day"] != prior["target"]
        ):
            raise ValueError("unmatched lab outcome")
        ledgers.setdefault(r["day"], {})[r["symbol"]] = y
    if observed is not None:
        observed.update(ledgers)
    probs = []
    returns = []
    measurements = {}
    for day, x in book.items():
        quotes = ledgers.get(day, {})
        results = {k: settle(v, quotes) for k, v in x["plans"].items()}
        # All-cash observations alone cannot establish predictive performance.
        if quotes and all(
            name in results
            and results[name]["orders"] > 0
            and results[name]["net"] is not None
            for name in HEADS
        ):
            avail = max((y["available"] for y in quotes.values()), key=instant)
            returns.append(
                {
                    "day": day,
                    "available": avail,
                    "net": {k: results[k]["net"] for k in HEADS},
                }
            )
        for s, prob in x["up"].items():
            y = quotes.get(s)
            if (
                y
                and y["status"] == "PROXY"
                and 0 < lots(10000, y["open"] * 1.001) <= y["capacity"]
            ):
                probs.append(
                    {
                        "day": day,
                        "issued": x["issued"],
                        "available": y["available"],
                        "symbol": s,
                        "prob": prob,
                        "up": int(y["close"] > y["open"]),
                    }
                )
        if lab_results is not None and x.get("lab") and x["target"] <= d:
            lab_results[day] = results
        if x["target"] == d:
            measurements[day] = results
    return probs, returns, measurements


def build(root, day, at, book, parent):
    p, desk, state = decision(root, day, at)
    snap, can = frame(root, day, at)
    panel = history(root, day, at)
    sectors_now = sectors(root, day, at)
    veto = blocked(root, day, p["target"], at)
    if veto is None or not sectors_now or any(not t for t in panel):
        raise ValueError("missing closing inputs")
    lab_results = {}
    observed = {}
    previous, results, settled = settle_archive(
        root, book, day, at, lab_results=lab_results, observed=observed
    )
    tracking = score_frozen(book, observed, lab_results, at)
    lab = review(root, p, at, book, can, panel, sectors_now, snap)
    lab["paired"] = trace(book, lab_results)
    weights = performance(results, at)
    calibration = calibrate(previous, at)
    status, learners = run(root, day, at)
    z = plan(p, desk, state)
    plans = {}

    def add(k, names, mult=1, div=False):
        plans[k] = allocation(names, panel, sectors_now, veto, mult, div)

    # No strategy may replace an unfunded position by a lower-ranked name.
    add("fixed45", z["control"])
    add("dynamic_gate", z["adaptive"])
    add("regime3", z["profile"], z["scale"])
    ref = snap["references"]["BIRLESIK-1"]
    add("birlesik5", ref)
    add("limited5", ref, 1, True)
    for experiment, sector, corr in (
        ("sector5", True, False),
        ("correlation5", False, True),
    ):
        plans[experiment] = check(
            plans["birlesik5"]["rows"], sectors_now, panel, sector=sector, corr=corr
        )
    fs = {
        r["symbol"]: panel_features([a.get(r["symbol"]) for a in panel], r["features"])
        for r in can
    }
    rs = profile_scores({s: v for s, v in fs.items() if v}, state)
    ranked = sorted(rs, key=lambda s: (-rs[s], s))
    add("regime5", ranked[:5], z["scale"], True)
    pred = {}
    count = 0
    if learners:
        pred = scores(learners, can)
        ordered = orders(pred, weights["weights"])
        for key, names in ordered.items():
            add(key, names)
        if ordered:
            names = ordered["weighted"]
            count = choose(names, pred, calibration, state)
            add("calibrated", names[:count], z["scale"], True)
            for n in (5, 3, 1, 0):
                add("fixed_" + str(n), names[:n], 1, True)
            # Equal-sized comparison includes a version with the regime overlay.
            from scipy.stats import rankdata

            universe = sorted(pred)
            per_head = {s: 0.0 for s in universe}
            for key, w in weights["weights"].items():
                values = [
                    -(pred[s]["loss"] + 0.5 * pred[s]["stop"])
                    if key == "risk"
                    else pred[s][key]
                    for s in universe
                ]
                for s, u in zip(universe, rankdata(values) / len(universe)):
                    per_head[s] += float(w * u)
            joint = sorted(rs, key=lambda s: (-(0.75 * per_head[s] + 0.25 * rs[s]), s))[
                :5
            ]
            add("combined5", joint, z["scale"], True)
            add(
                "combined",
                joint[: choose(joint, pred, calibration, state)],
                z["scale"],
                True,
            )
    planning(lab, add)
    tracking["cash_allocation"] = {k: cash_parts(v) for k, v in plans.items()}
    atr = {
        s: prior_atr(root, day, s, panel[-14:])
        for s in {r["symbol"] for pl in plans.values() for r in pl["rows"]}
    }
    checks = closing_check(root, day, at, book)
    review_data = comparison(opportunity(root, book, day, at), checks)
    return {
        "atr": atr,
        "paths": path_review(root, day, book, at),
        "tracking": tracking,
        "execution_review": review_data,
        "decision_sources": decision_check(root, day, ref, at, snap["technical"]),
        "exit_check": checks,
        "version": VERSION,
        "kind": "SHADOW",
        "day": day,
        "target": p["target"],
        "run": p["run"],
        "at": at,
        "parent": parent,
        "source": snap["base"],
        "technical": snap["technical"],
        "profile": z,
        "capacity_pass": {
            str(v): sum(
                1 for s in snap["eligible"] if (capacity(panel, s, v) or 0) >= 18
            )
            for v in SIZES
        },
        "ml": status,
        "lab": lab,
        "weights": weights,
        "calibration": calibration,
        "selected_count": count,
        "up": {s: t["up"] for s, t in pred.items()},
        "predictions": pred,
        "plans": plans,
        "settled": settled,
    }


def close(root=ROOT):
    """The only writer. Never backfill and only append to this research package."""
    at = datetime.now(UTC).isoformat()
    today = instant(at).astimezone(TZ).date()
    info = json.loads((root / "feedback.json").read_bytes())
    d = info["day"]
    if (
        d != today.isoformat()
        or d != completed_session(instant(at))
        or not is_calendar_verified(today)
    ):
        return None
    path = HOME / (d + ".json.gz")
    if path.exists():
        return None
    if HOME.is_symlink() or HOME.resolve().parent != Path(__file__).resolve().parent:
        raise ValueError("bad destination")
    status = verify(root)
    pred, details, seal = latest(root, at)
    if (
        status["day"] != d
        or pred["day"] != d
        or details["issues"]
        or status["run"] != info["run"]
        or status["seal"] != seal
    ):
        raise ValueError("unpaired source")
    book, parent = archive(HOME, at)
    record = build(root, d, at, book, parent)
    record["issued"] = datetime.now(UTC).isoformat()
    if instant(record["issued"]).astimezone(TZ).date() != today:
        raise ValueError("midnight cutoff")
    # Normalize native numpy numbers and integer calibration-bin keys once.
    record = json.loads(json.dumps(record, allow_nan=False))
    freeze(path, record)
    if read(path) != record:
        raise ValueError("write verification")
    return record


def path_review(root, d, book, at):
    """Keep selected names and budgets. Incomplete paths do not become flat returns."""
    prior = next((r for r in book.values() if r["target"] == d), None)
    if prior is None:
        return {}
    f = root / "weighted_v1" / f"session-{d}.json.gz"
    if not f.is_file():
        return {"state": "NO_PATH_FILE"}
    data = verify_day(root, d)
    if not instant(prior["issued"]) < instant(data["observed"]) < instant(at):
        raise ValueError("out-of-time execution evidence")
    lookup = {r["symbol"]: r for r in data["rows"] if not r.get("error")}
    result = {}
    for k, v in prior["plans"].items():
        pnl = {m: 0.0 for m in ("standard", "atr", "hold", "tp_only")}
        missing = []
        for slot in v["rows"]:
            amount = slot["invested"]
            if amount <= 0:
                continue
            s = slot["symbol"]
            r = lookup.get(s)
            if r is None:
                missing.append(s)
                continue
            for m, previous in pnl.items():
                atr = prior["atr"].get(s)
                if m == "atr" and not atr:
                    pnl[m] = None
                elif previous is not None:
                    y = replay(r["proof"]["extrema"], r["entry"], r["close"], m, atr)
                    pnl[m] = previous + amount / CAPITAL * y["net"]
        result[k] = {
            "missing": missing,
            "price_only": pnl if not missing else None,
            "requires_full_path": ["trail", "delay"],
        }
    return result
