"""Cadence only. A weekly/monthly list links to the first published BASE-3 decision."""

from datetime import date, datetime, time, timedelta

from bist_daily import restriction
from feedback_store import digest, freeze, instant, read, utc
from market_rules import (
    TZ,
    completed_session,
    is_calendar_verified,
    next_session,
    prior_session,
)

START = "2026-12-28"
PERIODS = {"Haftalık": "week", "Aylık": "month"}


def schedule(day, kind):
    """First and last trading sessions of a calendar period, in Istanbul."""
    if kind == "week":
        start = day - timedelta(days=day.weekday())
        following = start + timedelta(days=7)
    elif kind == "month":
        start = day.replace(day=1)
        following = (start + timedelta(days=32)).replace(day=1)
    else:
        raise ValueError("invalid recommendation period")
    first = next_session(start - timedelta(days=1))
    renewal = next_session(following - timedelta(days=1))
    source = prior_session(date.fromisoformat(first))
    last = prior_session(date.fromisoformat(renewal))
    if first > last or not all(
        is_calendar_verified(date.fromisoformat(d))
        for d in (source, first, last, renewal)
    ):
        raise ValueError("unverified exchange calendar")
    return {"first": first, "last": last, "source": source, "renewal": renewal}


def starting(first):
    if first < START:
        return {}
    day = date.fromisoformat(first)
    return {
        k: span
        for k in PERIODS.values()
        if (span := schedule(day, k))["first"] == first
    }


def path_for(root, first):
    return root / "research_v1" / "periods" / f"{first}.json.gz"


def _alerts(root, day, saved, rows):
    """Use only the bulletin available at capture, including restrictions on the source day."""
    path = root / "feedback_v1" / f"market-{day}.json.gz"
    bars = {}
    if path.exists():
        source = read(path)
        if source["day"] != day:
            raise ValueError("wrong bulletin")
        if instant(source["seen"]) <= instant(saved):
            bars = source["bars"]
    return [
        {
            "symbol": r["symbol"],
            "alert": restriction(bars.get(r["symbol"])) or "CHECK_OPEN",
        }
        for r in rows
    ]


def validate(root, book, pred):
    """Bind the frozen order and recorded factor values, without rescoring a subset."""
    first = pred["target"]
    opening = datetime.combine(date.fromisoformat(first), time(10), TZ)
    spans = starting(first)
    if (
        not spans
        or book["periods"] != spans
        or pred["day"] != prior_session(opening.date())
        or pred["strategy"] != "BASE-3"
        or pred["evidence"] not in ("TRUE_FORWARD", "ARCHIVED_DECISION")
        or (pred["evidence"] == "ARCHIVED_DECISION" and first != START)
        or completed_session(instant(pred["cutoff"])) != pred["day"]
        or not instant(pred["cutoff"])
        <= instant(pred["recorded"])
        <= instant(book["saved"])
        < opening
        or book["prediction"] != digest(pred)
        or book["session"] != pred["day"]
        or book["generated_utc"] != pred["cutoff"]
        or book["source"] != pred["evidence"]
    ):
        raise ValueError("wrong period or late decision")
    ranked = sorted((r for r in pred["rows"] if r.get("rank")), key=lambda r: r["rank"])
    picks = [r for r in ranked if r["selected"]]
    rows = book["candidates"]
    if (
        not pred["rows"]
        or picks != ranked[:3]
        or len(rows) != len(picks)
        or sum(r["selected"] for r in pred["rows"]) != len(picks)
        or len({r["symbol"] for r in rows}) != len(rows)
        or book["latest"] != _alerts(root, pred["day"], book["saved"], rows)
    ):
        raise ValueError("BASE-3 selection mismatch")
    for i, (row, ref) in enumerate(zip(rows, picks), 1):
        if (
            ref["rank"] != i
            or row["symbol"] != ref["symbol"]
            or ref["failed"]
            or row["score"] != ref["score"]
            or row["score_points"] != ref["points"]
            or any(row.get(k) != v for k, v in ref["features"].items())
            or (row.get("diagnostics") or {}).get("as_of", pred["day"]) != pred["day"]
            or any(
                b["day"] > pred["day"]
                for key in ("chart", "ohlcv")
                for b in row.get(key, [])
            )
        ):
            raise ValueError("inconsistent recommendation snapshot")
    return book


def capture(root, pred, radar, *, saved=None):
    """Called by the closing job, never by Streamlit. One file for coincident starts."""
    spans = starting(pred["target"])
    if not spans:
        return
    path = path_for(root, pred["target"])
    if path.exists():
        return validate(root, read(path), pred)
    if (
        radar["status"] not in ("CANDIDATES", "NO_QUALIFYING_CANDIDATES")
        or radar["generated_utc"] != pred["cutoff"]
        or radar["session"] != pred["day"]
        or bool(radar["candidates"]) != (radar["status"] == "CANDIDATES")
    ):
        raise ValueError("cannot substitute a later scan")
    stamp = saved or utc()
    rows = radar["candidates"][:3]
    alerts = _alerts(root, pred["day"], stamp, rows)
    book = {
        "periods": spans,
        "saved": stamp,
        "prediction": digest(pred),
        "source": pred["evidence"],
        "session": pred["day"],
        "generated_utc": pred["cutoff"],
        "candidates": rows,
        "latest": alerts,
    }
    freeze(path, validate(root, book, pred))
    return book


def active(root, kind, now):
    """No fallback to a later report, a replay or the prior month's list."""
    if now.tzinfo is None:
        raise ValueError("timezone required")
    today = now.astimezone(TZ).date()
    span = schedule(today, kind)
    path = path_for(root, span["first"])
    if today.isoformat() < span["first"] or not path.is_file():
        return span, None
    book = read(path)
    pred = read(root / "feedback_v1" / f"prediction-{span['source']}.json.gz")
    if pred["target"] != span["first"] or instant(book["saved"]) > now:
        raise ValueError("period is not yet observable")
    return span, validate(root, book, pred)
