"""Same-session repairs before ranking. Never infer an adjusted bar from a raw bulletin."""

import csv
import json
import math
import time
from datetime import date, datetime
from urllib.request import urlopen

from feedback_store import instant
from market_rules import TZ, fresh_symbols, prior_session

MEMBERS = "https://www.borsaistanbul.com/datum/hisse_endeks_ds.csv"
BROAD = {"XUHIZ", "XUMAL", "XUTEK", "XUSIN"}


def membership(raw, day):
    """A next-session index file cannot be silently used at today's close."""
    if len(raw) > 5_000_000:
        raise ValueError("oversize index list")
    result = {}
    stamp = date.fromisoformat(day).strftime("%d/%m/%Y")
    for row in csv.reader(raw.decode("latin1").splitlines(), delimiter=";"):
        if (
            len(row) < 6
            or row[2] not in BROAD
            or row[5].strip() != stamp
            or not row[0].endswith(".E")
        ):
            continue
        ticker = row[0][:-2] + ".IS"
        if ticker in result and result[ticker] != row[2]:
            raise ValueError("ambiguous sector")
        result[ticker] = row[2]
    return result


def get_sectors(root, day):
    # Preserve future-effective publications separately and admit only an exact dated match.
    dated = root / "sectors" / (day + ".json")
    current = {}
    if dated.exists():
        saved = json.loads(dated.read_text())
        seen = instant(saved["seen"]).astimezone(TZ)
        if (
            saved["day"] == day
            and seen.date().isoformat() <= day
            and seen <= datetime.now(TZ)
            and saved["source"] == MEMBERS
        ):
            current = saved["members"]
    if datetime.now(TZ).date().isoformat() != day:
        return current
    try:
        with urlopen(MEMBERS, timeout=6) as res:
            raw = res.read(5_000_001)
        today = membership(raw, day)
        from market_rules import next_session
        from selection_watch import write

        later = next_session(date.fromisoformat(day))
        future = membership(raw, later)
        if future and not (root / "sectors" / (later + ".json")).exists():
            write(
                root / "sectors" / (later + ".json"),
                dict(day=later, seen=datetime.now(TZ).isoformat(), source=MEMBERS, members=future),
            )
        return today or current
    except (OSError, ValueError, csv.Error):
        return current


def events_before(events, day, cutoff):
    """Only use intraday evidence already known when the closing report was made."""
    result = {}
    for e in events:
        if e.get("session") != day:
            continue
        try:
            bar = instant(e["bar_end"])
            seen = instant(e["first_seen_utc"])
        except (KeyError, TypeError, ValueError):
            continue
        if (
            bar.astimezone(TZ).date().isoformat() == day
            and bar <= seen <= instant(cutoff)
            and seen.astimezone(TZ).date().isoformat() == day
        ):
            result.setdefault(e["symbol"], e["first_seen_utc"])
    return result


def retry_price(core, sym, day):
    """Use a different daily request from ingest; keep the exact original window."""
    import yfinance as yf

    raw = yf.Ticker(sym).history(period="2y", interval="1d", auto_adjust=False,
                                 actions=False, timeout=5, raise_errors=True)
    if not raw.index.is_unique or not raw.index.is_monotonic_increasing:
        raise ValueError("ambiguous daily retry")
    return core.normalize(raw).loc[core.CFG["start"]:day]


def confirmed(f, day, b):
    if not b or b["action"] or b["suspended"] or not b["v"] or len(f) < 62:
        return False
    if (
        not f.index.is_unique
        or not f.index.is_monotonic_increasing
        or list(f.index[-2:]) != [prior_session(date.fromisoformat(day)), day]
    ):
        return False
    now = f.iloc[-1]
    prev = f.iloc[-2]
    if not all(
        float(v) > 0 and math.isfinite(float(v))
        for v in (prev.close, prev.adj_close, now.close, now.adj_close, now.volume)
    ):
        return False
    if (
        abs(prev.close - b["prev"]) > 0.005
        or abs(now.adj_close / now.close / (prev.adj_close / prev.close) - 1) > 0.001
    ):
        return False
    return all(
        math.isclose(now[k], b[k[0]], abs_tol=0.0005, rel_tol=0.00001)
        for k in ("open", "high", "low", "close")
    )


def recover(db, core, day, market, logs, priority, fetch=retry_price):
    """One bounded pass. The retry never erases the original provider status."""
    if not market or market["day"] != day:
        return []
    fresh = fresh_symbols(logs, day)
    missing = set(core.CFG["symbols"]) - fresh
    original = {v["symbol"]: v for v in reversed(logs)}
    audit = []
    deadline = time.monotonic() + 40
    for sym in sorted(missing, key=lambda x: (x not in priority, x)):
        if len(audit) >= 10 or time.monotonic() >= deadline:
            break
        orig = original.get(sym)
        b = market["bars"].get(sym)
        if not orig or not b or b["action"] or b["suspended"] or b["v"] <= 0:
            continue
        if any(
            x in orig.get("detail", "").lower() for x in ("rate limit", "429", "too many requests")
        ):
            break
        attempt = dict(
            symbol=sym,
            prior=orig["status"],
            prior_detail=orig.get("detail", "")[-48:] if orig["status"] == "ok" else None,
            intraday=sym in priority,
            status="UNVERIFIED",
        )
        audit.append(attempt)
        try:
            f = fetch(core, sym, day)
            if not confirmed(f, day, b):
                attempt.update(last_bar=str(f.index[-1]) if len(f) else None,
                               reason="DAILY_BAR_MISSING" if day not in f.index
                               else "UNVERIFIED_SERIES_OR_OHLC")
                continue
        except Exception as exc:
            attempt.update(status="RETRY_FAILED", error=type(exc).__name__)
            if "RateLimit" in type(exc).__name__ or "429" in str(exc):
                break
            continue
        core.store(db, sym, f, "Yahoo Finance via yfinance (unofficial)")
        stamp = core.utc()
        detail = f"retry BIST OHLC matched {len(f)} bars; last {day}"
        db.execute("INSERT INTO fetch_log VALUES (?,?,?,?)", (stamp, sym, "ok", detail))
        db.commit()
        attempt.update(status="RECOVERED", seen=stamp)
    return audit


def before_scan(db, core, root, day, run_start):
    from feedback_xtony import prepare

    logs = [
        dict(symbol=s, status=t, detail=v)
        for s, t, v in db.execute(
            "SELECT symbol,status,detail FROM fetch_log WHERE created>=? ORDER BY rowid DESC",
            (run_start,),
        )
    ]
    if core.CFG["benchmark"] not in fresh_symbols(logs, day):
        return {}, [[day, "MISSING_INDEX"]], [], {}
    markets, issues = prepare(db, core, root, day)
    p = root / "intraday_events.json"
    events = json.loads(p.read_text())["events"] if p.exists() else []
    observed = events_before(events, day, core.utc())
    attempts = []
    if not (root / "feedback_v1" / f"prediction-{day}.json.gz").exists():
        attempts = recover(db, core, day, markets.get(day), logs, observed)
    return markets, issues, attempts, observed


def crosscheck(db, day, market, report):
    """Retain all pre-existing vetoes. Missing OHLC is never counted as a match."""
    if not market or market["day"] != day:
        return
    ref = report["audit"]["reference_check"]
    known = {r["symbol"]: r for r in ref["rows"]}
    good = fresh_symbols(report["fetch_log"], day)
    n = 0
    for sym, close in db.execute("SELECT symbol, close FROM bars WHERE day=?", (day,)):
        b = market["bars"].get(sym)
        if not b or not b["c"] or sym not in good or not close:
            continue
        error = abs(close / b["c"] - 1) * 100
        match = math.isclose(close, b["c"], abs_tol=0.0005, rel_tol=0.00001)
        if sym in known:
            prior = known[sym]
            if not prior["match"] or match:
                continue
            ref["rows"].remove(prior)
            ref["matched"] -= 1
            ref["missing"] += 1
        ref["rows"].append(
            dict(
                symbol=sym,
                day=day,
                provider_close=close,
                reference_close=b["c"],
                deviation_pct=error,
                match=match,
                reference=market["url"],
                test="THB_CLOSE",
            )
        )
        ref["matched" if match else "mismatched"] += 1
        n += 1
    if n:
        ref.update(
            status="COMPARISON_AVAILABLE",
            missing=max(0, ref["missing"] - n),
            thb_compared=n,
            thb_absolute_tolerance=0.0005,
            thb_relative_tolerance=0.00001,
        )
