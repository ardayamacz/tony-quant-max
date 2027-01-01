"""Isolated weekly fits and append-only after-close forecasts. The only mutable file is status.json."""

import json
from collections import Counter
from datetime import date

from feedback_store import digest, freeze, instant, read, utc, window
from market_rules import TZ, completed_session, is_calendar_verified
from ops_xtony import evidence_archive
from selection_watch import write

from . import AREA, VERSION
from .inputs import COLUMNS, ROOT, check, frame, timely, training
from .models import EXPAND_AFTER, MIN_DAYS, PRIMARY, choose, weekly
from .report import attribution, compare


def week(day):
    return date.fromisoformat(day).strftime("%G-W%V")


def latest(root, at):
    seal = evidence_archive(root)
    info = json.loads((root / "feedback.json").read_bytes())
    idx = json.loads((root / "research_v1/index.json").read_bytes())
    day = info["day"]
    pred = read(root / "feedback_v1" / f"prediction-{day}.json.gz")
    check(
        all(idx[k] == info[k] for k in ("day", "seen", "run"))
        and idx["digest"] == digest(idx["parts"])
        and pred["day"] == day
        and pred["run"] == info["run"]
        and timely(pred)
        and instant(pred["recorded"]) <= instant(info["seen"]) < instant(at)
        and day <= completed_session(instant(at)),
        "unpaired closing snapshot",
    )
    return pred, info, seal


def clock_ok(day, stamp):
    t = instant(stamp)
    return t.astimezone(TZ).date().isoformat() == day == completed_session(t) and is_calendar_verified(
        date.fromisoformat(window(day, 1)[0])
    )


def archive(root):
    """Validate the separate hash chain and the exact source decisions it references."""
    home = root / AREA
    book = {}
    parent = None
    fits = {}
    for f in sorted(home.glob("week-*.json.gz")):
        model = read(f)
        key = model["week"]
        check(
            f.name == f"week-{key}.json.gz"
            and model["columns"] == list(COLUMNS)
            and model["version"] == VERSION
            and not model["promoted"]
            and model["days"] >= MIN_DAYS
            and model["week"] == week(model["day"])
            and clock_ok(model["day"], model["asof"])
            and instant(model["asof"]) <= instant(model["recorded"])
            and clock_ok(model["day"], model["recorded"]),
            "invalid model",
        )
        fits[key] = (digest(model), model["recorded"], model["bundle"]["models"])
    for f in sorted(home.glob("day-*.json.gz")):
        item = read(f)
        d = item["day"]
        p = read(root / "feedback_v1" / f"prediction-{d}.json.gz")
        b = read(root / "technical_v1" / f"picks-{d}.json.gz")
        ids = {r["symbol"]: r["id"] for r in p["rows"]}
        check(
            f.name == f"day-{d}.json.gz"
            and item["version"] == VERSION
            and item["parent"] == parent
            and not item["promoted"]
            and p["day"] == b["day"] == d
            and p["target"] == item["target"] == b["target"]
            and p["run"] == item["run"]
            and item["base"] == digest(p) == b["source"]
            and item["technical"] == digest(b)
            and clock_ok(d, item["recorded"])
            and instant(b["recorded"]) <= instant(item["recorded"])
            and timely(p)
            and len(ids) == item["universe"]
            and set(item["features"]) <= ids.keys()
            and set(item["eligible"]) <= item["features"].keys(),
            "broken ML decision",
        )
        if item["model"]:
            h, recorded, models = fits[week(d)]
            check(
                h == item["model"]
                and instant(recorded) <= instant(item["recorded"])
                and sorted(item["picks"]) == sorted(models),
                "wrong weekly fit",
            )
        else:
            check(not item["picks"], "unfitted model emitted picks")
        for choices in item["picks"].values():
            names = [r["symbol"] for r in choices]
            check(
                len(names) == len(set(names)) == min(5, len(item["eligible"]))
                and set(names) <= set(item["eligible"])
                and all(r["id"] == ids[r["symbol"]] for r in choices)
                and choices == sorted(choices, key=lambda r: (-r["score"], r["symbol"])),
                "invalid order",
            )
        parent = digest(item)
        book[d] = item
    return book, parent


def review(root=ROOT, at=None, *, publish=False, run=None):
    """Review is read-only unless publishing. Never create a past forecast during installation."""
    at = at or utc()
    pred, info, seal = latest(root, at)
    d = pred["day"]
    home = root / AREA
    check(home.resolve().parent == root.resolve() and not home.is_symlink(), "invalid ML directory")
    book, parent = archive(root)
    check(not book or max(book) <= d, "decision rollback")
    if publish:
        view = home / "status.json"
        if view.exists():
            check(json.loads(view.read_bytes())["head"] == parent, "missing or detached ML decision")
        if not clock_ok(d, at) or (run and str(run) != str(pred["run"])):
            return None
        check(not info["issues"], "unresolved source issues")
    rows, counts = training(root, d, at, book)
    days = sorted({r["day"] for r in rows})
    state = "COLLECTING" if len(days) < MIN_DAYS else "WAITING_FOR_FIT"
    key = week(d)
    path = home / f"week-{key}.json.gz"
    model = read(path) if path.exists() else None
    if publish and d not in book:
        snapshot, candidates = frame(root, d, at)
        if model is None and len(days) >= MIN_DAYS:

            def vintage(boundary):
                return training(root, d, boundary, book)[0]

            observed = sum(
                bool(v["picks"].get(PRIMARY[0])) and v["target"] <= d and v["day"] in days
                for v in book.values()
            )
            result = weekly(rows, at, vintage, extended=observed >= EXPAND_AFTER)
            if result:
                model = dict(result, version=VERSION, day=d, week=key, seal=seal, recorded=utc())
                check(
                    clock_ok(d, model["recorded"]) and instant(at) <= instant(model["recorded"]), "late fit"
                )
        picks = choose(model["bundle"], candidates) if model else {}
        stamp = utc()
        check(clock_ok(d, stamp) and instant(at) <= instant(stamp), "late forecast")
        item = dict(
            snapshot,
            version=VERSION,
            parent=parent,
            recorded=stamp,
            seal=seal,
            promoted=False,
            model=digest(model) if model else None,
            picks=picks,
        )
        if model and not path.exists():
            freeze(path, model)
        freeze(home / f"day-{d}.json.gz", item)
        book[d] = item
        parent = digest(item)
    item = book.get(d)
    summary = compare(root, book, d, at)
    if item and item["model"]:
        state = "SHADOW" if item["eligible"] else "NO_CANDIDATES"
    latest_fit = None
    if model:
        latest_fit = {
            k: model[k] for k in ("day", "week", "days", "examples", "asof", "audit", "training_digest")
        }
    return {
        "version": VERSION,
        "day": d,
        "target": pred["target"],
        "run": pred["run"],
        "status": state,
        "mode": "SHADOW",
        "promoted": False,
        "seal": seal,
        "head": parent,
        "needs": MIN_DAYS,
        "columns": list(COLUMNS),
        "primary": list(PRIMARY),
        "expand_after": EXPAND_AFTER,
        "history": {
            "days": len(days),
            "labels": len(rows),
            "selected": sum(r["selected"] for r in rows),
            "by_day": dict(Counter(r["day"] for r in rows)),
            "counts": counts,
            "last_label": max((r["outcomes"][1]["available"] for r in rows), default=None),
            "filters": attribution(rows),
        },
        "issues": info["issues"],
        "eligible": len(item["eligible"]) if item else None,
        "denied": item["denied"] if item else {},
        "fit": latest_fit,
        "picks": item["picks"] if item else {},
        "comparison": summary,
    }


def save(root, report):
    path = root / AREA / "status.json"
    if path.exists() and json.loads(path.read_bytes()) == report:
        return
    write(path, report, replace=True)


def verify(root=ROOT):
    home = root / AREA
    status = json.loads((home / "status.json").read_bytes())
    book, parent = archive(root)
    check(
        parent == status["head"]
        and status["version"] == VERSION
        and status["mode"] == "SHADOW"
        and not status["promoted"]
        and (not book or max(book) == status["day"]),
        "stale ML status",
    )
    if book:
        last = book[max(book)]
        check(last["picks"] == status["picks"] and last["run"] == status["run"], "view mismatch")
        source, rows = frame(root, last["day"], last["recorded"])
        check(all(v == last[k] for k, v in source.items()), "ML input replay mismatch")
        if last["model"]:
            m = read(home / f"week-{week(last['day'])}.json.gz")
            check(choose(m["bundle"], rows) == last["picks"], "ML replay mismatch")
    return status
