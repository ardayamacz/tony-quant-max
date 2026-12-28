"""Independent calendar books. No training, broker, daily counters or writes to daily ledgers."""

import json
from datetime import date
from math import floor, isfinite, prod
from pathlib import Path

from feedback_store import CAPITAL, digest, freeze, instant, measure, read, utc
from market_rules import (
    FEE,
    TZ,
    completed_session,
    net_return,
    next_session,
    prior_session,
    trading_end,
)
from recommendation_periods import schedule, starting

AREA = "horizon_shadow_v1"
FIRST = "2027-01-04"
PROFILES = {
    "week": ("relative_5", "ema5_20", "volume_ratio", "pullback"),
    "month": ("relative_20", "ema20_50", "down_hit_rate", "low_volatility"),
}
SLIP = 5 / 10000  # one-way sensitivity from v958, never an observed fill


def folder(root, kind, first):
    return root / AREA / kind / first


def sessions(first, last):
    days = []
    while first <= last:
        days.append(first)
        first = next_session(date.fromisoformat(first))
    return days


def _market(root, day, known):
    path = root / "feedback_v1" / f"market-{day}.json.gz"
    if not path.exists():
        return None
    bar = read(path)
    seen = instant(bar["seen"]).astimezone(TZ)
    seen_day = seen.date().isoformat()
    if (
        bar["day"] != day
        or seen_day < day
        or (seen_day == day and seen.hour * 60 + seen.minute < trading_end(seen.date()))
    ):
        raise ValueError("misdated THB")
    if instant(bar["seen"]) > instant(known):
        return None
    return bar


def _sources(root, span, stamp):
    from xtony import WEIGHTS

    day = span["source"]
    p = read(root / "feedback_v1" / f"prediction-{day}.json.gz")
    desk = read(root / "research_v1" / "desk" / f"plan-{day}.json.gz")
    if not (
        p["day"] == desk["day"] == day
        and p["target"] == desk["target"] == span["first"]
        and p["strategy"] == "BASE-3"
        and p["weights"] == WEIGHTS
        and p["evidence"] == "TRUE_FORWARD"
        and desk["kind"] == "SHADOW"
        and p["cutoff"] == desk["source"]
        and desk["prediction"] == digest(p)
        and completed_session(instant(p["cutoff"])) == day
        and instant(p["cutoff"])
        <= instant(p["recorded"])
        <= instant(desk["recorded"])
        <= instant(stamp)
        and instant(stamp).astimezone(TZ).date().isoformat() < span["first"]
        and p["rows"]
        and len({r["symbol"] for r in p["rows"]}) == len(p["rows"])
    ):
        raise ValueError("late, replayed or unmatched research input")
    return p, desk


def universe(db, pred, desk, market):
    """Reuse the source-day market matrices and risk gates across both horizons."""
    from bist_daily import restriction
    from decision_dataset import reasons
    from feedback_research import EXCLUDED
    from regime_desk import EVENT, plans, price_path

    day = pred["day"]
    names = [r["symbol"] for r in pred["rows"]]
    states, _, m = price_path(db, day, names)
    if states[day]["state"] != desk["regime"]["state"] or m["c"].index[-1] != day:
        raise ValueError("regime or price cutoff mismatch")
    bars = (market or {}).get("bars", {})
    if desk["market"] != (market or {}).get("digest"):
        raise ValueError("THB snapshot mismatch")
    start = m["c"].index[-6]
    ix = dict(
        db.execute(
            "SELECT day,close FROM bars WHERE symbol='XU100.IS' AND day IN (?,?)",
            (start, day),
        )
    )
    if not all(ix.get(d, 0) > 0 for d in (start, day)):
        raise ValueError("missing five-session benchmark")
    relative = m["c"].iloc[-1] / m["c"].iloc[-6] - ix[day] / ix[start]
    valid = m["c"].tail(6).notna().all()
    candidates, rows = [], {}
    for r in pred["rows"]:
        s, f = r["symbol"], r["features"]
        row = rows[s] = {
            "symbol": s,
            "id": r["id"],
            "daily_gates": r["failed"],
            "daily_rank": r.get("rank"),
            "signal_close": f.get("close_try"),
            "daily_return": f.get("daily_return"),
            "volume_ratio": f.get("volume_ratio"),
            "entry": None,
            "factors": {},
            "reasons": [],
        }
        keys = (
            "relative_20",
            "down_hit_rate",
            "volume_ratio",
            "close_try",
            "median_turnover_try",
        )
        if set(r["failed"]) & EXCLUDED or any(
            f.get(k) is None or not isfinite(f[k]) for k in keys
        ):
            row["reasons"] = ["DATA_MISSING"]
            continue
        candidates.append(dict(f, symbol=s, score=r.get("score")))
    radar = {
        "session": day,
        "generated_utc": pred["cutoff"],
        "candidates": candidates,
        "requested": len(names),
    }
    plan = plans(radar, market or {}, states, m, desk["system"], desk["portfolio"])
    for item in plan["rows"]:
        s = item["symbol"]
        row = rows[s]
        codes = set(reasons({}, {}, item))
        alert = restriction(bars.get(s))
        if alert:
            codes.update(reasons({}, {"status": alert}) or [alert])
        if not desk["regime"]["state"] or desk["regime"]["state"] == EVENT:
            codes.add("REGIME")
        t = item["timing"]
        if t:
            if abs(t["c"] - row["signal_close"]) > 0.005:
                codes.add("STALE")
            row["entry"] = t["entry"]
            row["factors"] = {
                "relative_5": float(relative[s]) if valid[s] else None,
                "ema5_20": t["ema5"] / t["ema20"] - 1,
                "volume_ratio": row["volume_ratio"],
                "pullback": t["pullback"],
                "ema20_50": t["ema20"] / t["ema50"] - 1,
                "low_volatility": -t["vol"],
            }
        else:
            codes.add("DATA_MISSING")
        row["reasons"] = sorted(codes)
    for r in pred["rows"]:
        f = rows[r["symbol"]]["factors"]
        if f:
            f.update({k: r["features"][k] for k in ("relative_20", "down_hit_rate")})
    return list(rows.values())


def rank(rows, kind):
    """Selection and entry are separate. Keep all rejections, including blocked leaders."""
    from xtony import rank_components

    keys = PROFILES[kind]
    out, eligible = [], []
    for raw in rows:
        features = {k: raw["factors"].get(k) for k in keys}
        r = dict(
            raw,
            factors=features,
            selected=False,
            rank=None,
            score=None,
            points={},
            reasons=list(raw["reasons"]),
        )
        out.append(r)
        if (
            not all(v is not None and isfinite(v) for v in features.values())
            or r["entry"] is None
        ):
            r["reasons"] = sorted(set(r["reasons"]) | {"DATA_MISSING"})
            continue
        if r["entry"] < 50 and "ENTRY_TIMING" not in r["reasons"]:
            r["reasons"].append("ENTRY_TIMING")
        eligible.append(r)
    if not eligible:
        return out
    scores = rank_components(
        [r["factors"] for r in eligible], {k: 1 / len(keys) for k in keys}
    )
    for r, pts in zip(eligible, scores.to_dict("records")):
        r["points"] = {k: round(v * 100, 6) for k, v in pts.items()}
        r["score"] = round(sum(r["points"].values()), 6)
    count = 0
    for i, r in enumerate(
        sorted(eligible, key=lambda x: (-x["score"], x["symbol"])), 1
    ):
        r["rank"] = i
        if not r["reasons"]:
            if count < 3:
                r["selected"] = True
                count += 1
            else:
                r["reasons"] = ["RANK_BELOW_TOP3"]
    return out


def prepare(root, db, day, stamp):
    first = next_session(date.fromisoformat(day))
    if first < FIRST:
        return
    rows = None
    for kind, span in starting(first).items():
        path = folder(root, kind, first) / "decision.json.gz"
        if path.exists():
            checked_decision(root, kind, span)
            continue
        if rows is None:
            pred, desk = _sources(root, span, stamp)
            published = json.loads((root / "latest.json").read_text(encoding="utf-8"))
            if (
                published["session"] != day
                or published["generated_utc"] != pred["cutoff"]
                or published["requested"] != len(pred["rows"])
            ):
                raise ValueError("rescan cannot create horizon picks")
            rows = universe(db, pred, desk, _market(root, day, stamp))
        book = {
            "version": 1,
            "kind": kind,
            "mode": "SHADOW",
            "span": span,
            "recorded": stamp,
            "cutoff": pred["cutoff"],
            "prediction": digest(pred),
            "desk": digest(desk),
            "regime": desk["regime"]["state"],
            "factors": list(PROFILES[kind]),
            "fee": FEE,
            "slippage_scenario": SLIP,
            "rows": rank(rows, kind),
        }
        # Only selected charts are retained. Never look up newer prices on the web worker.
        book["charts"] = {}
        for row in book["rows"]:
            if row["selected"]:
                cols = "day,open,high,low,close,adj_close,volume"
                history = db.execute(
                    f"SELECT {cols} FROM bars WHERE symbol=? AND day<=? ORDER BY day DESC LIMIT 280",
                    (row["symbol"], day),
                ).fetchall()
                book["charts"][row["symbol"]] = [
                    dict(zip(cols.split(","), x)) for x in reversed(history)
                ]
        freeze(path, book)


def checked_decision(root, kind, span):
    book = read(folder(root, kind, span["first"]) / "decision.json.gz")
    p, desk = _sources(root, span, book["recorded"])
    if (
        span["first"] < FIRST
        or starting(span["first"]).get(kind) != span
        or set(book["charts"]) != {r["symbol"] for r in book["rows"] if r["selected"]}
        or any(
            not series
            or series[-1]["day"] != span["source"]
            or any(bar["day"] > span["source"] for bar in series)
            for series in book["charts"].values()
        )
        or book["span"] != span
        or book["mode"] != "SHADOW"
        or book["kind"] != kind
        or book["factors"] != list(PROFILES[kind])
        or book["version"] != 1
        or book["prediction"] != digest(p)
        or book["desk"] != digest(desk)
        or book["regime"] != desk["regime"]["state"]
        or book["cutoff"] != p["cutoff"]
        or book["fee"] != FEE
        or book["slippage_scenario"] != SLIP
        or [(r["symbol"], r["id"]) for r in book["rows"]]
        != [(r["symbol"], r["id"]) for r in p["rows"]]
        or sum(r["selected"] for r in book["rows"]) > 3
        or any(r["selected"] != (not r["reasons"]) for r in book["rows"])
    ):
        raise ValueError("invalid horizon book")
    return book


def quote(root, day, stamp):
    """Use the previous session's dated annual quote as seen by the existing closing job."""
    path = root / "research_v1" / "reference.json"
    if not path.exists():
        return None
    ref = json.loads(path.read_text(encoding="utf-8"))
    if (
        ref.get("day") != day
        or not ref.get("sha256")
        or not ref.get("observed")
        or instant(ref["observed"]) > instant(stamp)
        or ref.get("error")
    ):
        return None
    prev = prior_session(date.fromisoformat(day))
    for q in ref.get("sessions", []):
        if (
            q["day"] == day
            and q["quote_day"] == prev
            and q.get("annual") is not None
            and isfinite(q["annual"])
        ):
            return {
                "annual": q["annual"],
                "day": day,
                "quote_day": prev,
                "observed": ref["observed"],
                "sha256": ref["sha256"],
            }
    return None


def cash_rate(days, quotes):
    """Open to close, including intervening nights. Do not interpolate missing quotes."""
    rates = []
    for i, d in enumerate(days):
        q = quotes.get(d)
        if not q:
            return None
        today = date.fromisoformat(d)
        prev = date.fromisoformat(prior_session(today))
        if q["day"] != d or q["quote_day"] != prev.isoformat():
            raise ValueError("TLREF quote mismatch")
        minutes = (
            trading_end(today) - 600
            if not i
            else (today - prev).days * 1440 + trading_end(today) - trading_end(prev)
        )
        rates.append(1 + q["annual"] * minutes / (1440 * 365))
    return prod(rates) - 1


def outcome(row, days, markets, cash):
    """Price evidence and capacity-checked net returns have distinct fields."""
    y = measure(
        {
            "symbol": row["symbol"],
            "id": row["id"],
            "features": {"close_try": row["signal_close"]},
        },
        days,
        markets,
    )
    item = {
        "symbol": row["symbol"],
        "selected": row["selected"],
        "status": y["status"],
        "gross": y.get("gross"),
        "drawdown": y.get("drawdown"),
        "open": y.get("open"),
        "close": y.get("close"),
        "benchmark": y.get("bm"),
        "net": None,
        "cost": None,
        "slippage_actual": None,
        "net_5bps": None,
        "slippage_effect_5bps": None,
        "benchmark_gap": None,
        "tlref_gap": None,
        "qty": None,
        "capacity": y.get("capacity"),
    }
    if y["status"] == "PROXY":
        qty = floor(0.10 * CAPITAL / (y["open"] * (1 + FEE)))
        if not 0 < qty <= y["capacity"]:
            item["status"] = "CAPACITY"
        else:
            sensitivity = net_return(y["open"], y["close"], FEE + SLIP)
            item.update(
                net=y["net"],
                cost=y["cost"],
                benchmark_gap=y["excess"],
                qty=qty,
                net_5bps=sensitivity,
                slippage_effect_5bps=y["net"] - sensitivity,
                tlref_gap=y["net"] - cash if cash is not None else None,
            )
    return item


def mark_file(home, span, day):
    return home / (
        "learning.json.gz" if day == span["last"] else f"track-{day}.json.gz"
    )


def _chain(root, book, through):
    """Check the existing prefix, including missing sessions, without backfilling them."""
    span = book["span"]
    home = folder(root, book["kind"], span["first"])
    anchor = digest(book)
    prev, previous_time, latest = anchor, instant(book["recorded"]), None
    quotes, missing = {}, []
    for day in sessions(span["first"], min(through, span["last"])):
        path = mark_file(home, span, day)
        if not path.exists():
            missing.append(day)
            continue
        item = read(path)
        stamp = instant(item["recorded"])
        final = day == span["last"]
        q = item["quote"]
        if (
            item["day"] != day
            or item["kind"] != book["kind"]
            or item["mode"] != "SHADOW"
            or item["decision"] != anchor
            or item["previous"] != prev
            or item["missing_updates"] != missing
            or previous_time >= stamp
            or completed_session(stamp) != day
            or item["status"] != ("CLOSED" if final else "PENDING")
            or (
                q
                and (
                    q["day"] != day
                    or instant(q["observed"]) > stamp
                    or q["quote_day"] != prior_session(date.fromisoformat(day))
                )
            )
            or [(r["symbol"], r["selected"]) for r in item["rows"]]
            != [(r["symbol"], r["selected"]) for r in book["rows"]]
        ):
            raise ValueError("broken shadow sequence " + str(path))
        if final and any(
            any(r[k] != b[k] for k in ("score", "entry", "rank", "reasons", "id"))
            for r, b in zip(item["rows"], book["rows"])
        ):
            raise ValueError("learning labels do not match original decisions")
        prev, previous_time, latest = digest(item), stamp, item
        quotes[day] = q
    return prev, latest, quotes, missing


def track(root, kind, day, stamp):
    span = schedule(date.fromisoformat(day), kind)
    home = folder(root, kind, span["first"])
    if span["first"] < FIRST:
        return
    if not (home / "decision.json.gz").exists():
        print("::warning::", kind, span["first"], "KAYIT YOK")
        return
    book = checked_decision(root, kind, span)
    if completed_session(instant(stamp)) != day or instant(book["recorded"]) >= instant(
        stamp
    ):
        raise ValueError("unavailable closing observation")
    prev, last, quotes, missing = _chain(root, book, day)
    if last and instant(last["recorded"]) > instant(stamp):
        raise ValueError("nonmonotone shadow time")
    if last and last["day"] == day:
        return last
    if (home / "learning.json.gz").exists() or any(
        p.name > f"track-{day}.json.gz" for p in home.glob("track-*.json.gz")
    ):
        raise ValueError("no retrospective shadow insertion")
    days = sessions(span["first"], day)
    markets = {}
    for d in days:
        bar = _market(root, d, stamp)
        if bar:
            markets[d] = bar
    quotes[day] = quote(root, day, stamp)
    cash = cash_rate(days, quotes)
    final = day == span["last"]
    rows = []
    for r in book["rows"]:
        y = outcome(r, days, markets, cash)
        if final:
            y.update({k: r[k] for k in ("id", "score", "entry", "rank", "reasons")})
        rows.append(y)
    result = {
        "mode": "SHADOW",
        "kind": kind,
        "decision": digest(book),
        "previous": prev,
        "day": day,
        "recorded": stamp,
        "missing_updates": [d for d in missing if d != day],
        "markets": {d: digest(markets[d]) if d in markets else None for d in days},
        "quote": quotes[day],
        "tlref": cash,
        "status": "CLOSED" if final else "PENDING",
        "rows": rows,
    }
    if cash is None or len(markets) != len(days):
        print(
            "::warning::",
            kind,
            day,
            "TLREF" if cash is None else "",
            "THB" if len(markets) != len(days) else "",
            "KAYIT YOK",
        )
    freeze(mark_file(home, span, day), result)
    return result


def active(root, kind, now):
    """Read only one period. A prior daily mirror is never a horizon portfolio."""
    if now.tzinfo is None:
        raise ValueError("timezone required")
    today = now.astimezone(TZ).date()
    span = schedule(today, kind)
    home = folder(root, kind, span["first"])
    if (
        span["first"] < FIRST
        or today.isoformat() < span["first"]
        or not (home / "decision.json.gz").is_file()
    ):
        return span, None
    book = checked_decision(root, kind, span)
    if instant(book["recorded"]) > now:
        raise ValueError("unpublished decision")
    _, last, _, _ = _chain(root, book, completed_session(now))
    if last and instant(last["recorded"]) > now:
        raise ValueError("future observation")
    return span, dict(book, latest=last)


def verify(root):
    """Validate each decision and recompute outcomes from time-bounded sealed inputs."""
    n = 0
    area = root / AREA
    if area.is_symlink() or any(p.is_symlink() for p in area.rglob("*")):
        raise ValueError("linked horizon record")
    for path in sorted(area.glob("*/*/decision.json.gz")):
        first, kind = path.parent.name, path.parent.parent.name
        span = schedule(date.fromisoformat(first), kind)
        if first != span["first"]:
            raise ValueError("wrong folder")
        book = checked_decision(root, kind, span)
        inputs = [
            dict(r, reasons=[k for k in r["reasons"] if k != "RANK_BELOW_TOP3"])
            for r in book["rows"]
        ]
        if rank(inputs, kind) != book["rows"]:
            raise ValueError("frozen horizon rank or score mismatch")
        _, _, quotes, _ = _chain(root, book, span["last"])
        for day in quotes:
            item = read(mark_file(path.parent, span, day))
            days = sessions(first, day)
            markets = {}
            for d in days:
                bar = _market(root, d, item["recorded"])
                if bar:
                    markets[d] = bar
            cash = cash_rate(days, quotes)
            if item["tlref"] != cash or item["markets"] != {
                d: digest(markets[d]) if d in markets else None for d in days
            }:
                raise ValueError("horizon price history mismatch")
            for r, actual in zip(book["rows"], item["rows"]):
                result = outcome(r, days, markets, cash)
                if any(actual[k] != v for k, v in result.items()):
                    raise ValueError("shadow financial mismatch")
        n += 1 + len(quotes)
    if n != sum(1 for f in area.rglob("*") if f.is_file()):
        raise ValueError("unlinked shadow records")
    return n


def close(root, db, stamp=None):
    stamp = stamp or utc()
    day = completed_session(instant(stamp))
    for kind in PROFILES:
        track(root, kind, day, stamp)
    prepare(root, db, day, stamp)


if __name__ == "__main__":
    import sqlite3
    import sys
    from contextlib import closing

    root = Path("output/xtony")
    if sys.argv[1] == "close":
        with closing(
            sqlite3.connect(Path(sys.argv[2]).resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            close(root, db)
    print("SHADOW archive verified", verify(root))
