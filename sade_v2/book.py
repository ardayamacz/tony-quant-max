"""Read the pinned XTONY close and append only to a separate SADE-2 journal."""
from collections import Counter
from datetime import date
import json

import numpy as np
import pandas as pd

import adjusted_inputs
import bist_daily
from daily_measures import validate
from feedback_store import digest, freeze, instant, read, utc, window
from market_rules import TZ, completed_session, is_calendar_verified
from sade_shadow import controls, references
from technical_radar import load_panel

from .exits import (CAPITAL, HORIZONS, SLIPS, WEIGHTS, capacity, outcomes,
                    situation, stops)
from .metrics import forward_stats
from .signals import (COLUMNS, MIN_BARS, MODELS, REQUIRED, anomalies, indicators,
                      load_db, rank)

VERSION = "sade-v2-core-shadow-1"
POLICY = dict(commission=0, bps_each_way=list(SLIPS), days=list(HORIZONS),
              entry="open[t+1]", terminal="close[t+H]", cap=None,
              weights={k: list(w) for k, w in WEIGHTS.items()}, promoted=False,
              auto_promote=False, min_bars=MIN_BARS, capital=CAPITAL)


def evidence(root, day, at):
    p, b = references(root, day)
    values = adjusted_inputs.validate(b["adjusted"], p)
    info = json.loads((root/"feedback.json").read_bytes())
    ml = json.loads((root/"adaptive_ml_v1/status.json").read_bytes())
    panel = load_panel(root, day)
    if not (info["day"] == ml["day"] == day and info["run"] == ml["run"] == p["run"]
            and info["issues"] == ml["issues"] == [] and info["evidence"] == "TRUE_FORWARD"
            and ml["promoted"] is False and ml["mode"] == "SHADOW"
            and ml["target"] == b["target"] and b["evidence"] == "FORWARD_SCREEN"
            and instant(b["recorded"]) <= instant(at)
            and len(panel) == 21 and {d: digest(v) for d, v in panel.items()} == b["sources"]
            and all(instant(m["seen"]) <= instant(b["recorded"]) for m in panel.values())):
        raise ValueError("unmatched, incomplete or late close")
    return p, b, values, panel, ml


def screen(p, b, values, panel, raw):
    day = p["day"]
    calendar = list(adjusted_inputs.calendar(day))
    blocked = set(b["measures"]["blocked"])
    bars = panel[day]["bars"]
    rows, included, reasons, problems = {}, {}, Counter(), {}
    for row in p["rows"]:
        s = row["symbol"]
        scan, bar, proof = row.get("scan"), bars.get(s), values[s]
        flags = situation(s, bar, blocked)
        # Short-history feeds omit RSI and volume ratio by design. They cannot
        # enter a ranking, but an absent optional field is not a corrupt quote.
        errors = anomalies(scan, bar)
        if proof["state"] == "WARMUP":
            errors = [k for k in errors if k == "VOLUME" or k in (scan or {})]
        bad_dates = []
        if not bar or not scan:
            flags.add("DATA_MISSING")
        if bar and bar.get("action"):
            flags.add("CORPORATE_ACTION")
        if proof["state"] != "OK":
            flags.add(proof["state"])
        if s not in raw:
            flags.add("NO_OHLC_HISTORY")
        elif proof["state"] == "OK" and bar:
            f = raw[s].reindex(calendar)
            n = proof["bars"]
            c = f.adj_close.iloc[-n:]
            if not np.isfinite(c).all() or (c <= 0).any():
                flags.add("SERIES_GAP")
                errors.append("INVALID_ADJUSTED_CLOSE")
                bad_dates = [{"day": d, "fields": ["adj_close"]}
                             for d in c.index[~np.isfinite(c) | (c <= 0)]]
            elif (digest(list(zip(c.index, c.tolist()))) != proof["sha256"]
                  or abs(f.close.iloc[-1]-bar["c"]) > .005):
                flags.add("SOURCE_MISMATCH")
            else:
                x = indicators(f.iloc[-n:], calendar[-n:]).iloc[-1]
                recent = f.iloc[-MIN_BARS:]
                invalid = ~np.isfinite(recent) | (recent <= 0)
                if invalid.any().any():
                    errors.append("INVALID_OHLCV_100")
                    bad_dates = [{"day":d, "fields":list(invalid.columns[invalid.loc[d]])}
                                 for d in recent.index[invalid.any(axis=1)]]
                if x.bars < MIN_BARS:
                    flags.add("SERIES_GAP")
                elif (not np.isfinite(x[list(REQUIRED)].astype(float)).all() or
                      x.rsi14 <= .1 or x.mom20 <= -.75 or x.vol_r <= 0):
                    errors.append("INVALID_INDICATOR")
                elif not x.valid:
                    flags.add("LOCKED")
                elif not errors and not flags:
                    included[s] = {k: float(x[k]) for k in REQUIRED}
                    rows[s] = dict(bars=int(x.bars), adjusted=proof["sha256"],
                                   ohlcv=digest(f.iloc[-int(x.bars):][list(COLUMNS)].values.tolist()),
                                   **included[s])
        if errors:
            flags.add("DATA_ANOMALY")
            problems[s] = dict(reasons=errors, bad_dates=bad_dates, scan={k: (scan or {}).get(k) for k in
                               ("rsi14", "momentum_20", "volume_ratio")})
        if flags:
            reasons.update(flags)
            rows[s] = {"excluded": sorted(flags)}
    regime = "SIDEWAYS" if p["regime"] == "FLAT" else p["regime"]
    picks, audit = rank(pd.DataFrame.from_dict(included, orient="index"), regime)
    last20 = [panel[d]["bars"] for d in sorted(panel)[-20:]]
    for slots in (*picks.values(), audit["original_chop_slots"]):
        for i, slot in enumerate(slots):
            s = slot["symbol"]
            hist = [bars_at.get(s) for bars_at in last20]
            sizes = {10000} | {round(w[i]*CAPITAL) for w in WEIGHTS.values()}
            matches = {str(m): capacity(hist, m) for m in sorted(sizes)}
            slot.update(rank=i+1, close=bars[s]["c"], stops=stops(slot["atr_frac"]),
                        matches=matches, capacity={k: "CAPACITY_UNVERIFIED" if n is None else
                        "CAPACITY" if n < 18 else "PASS" for k, n in matches.items()})
    refs = {name: {s: sorted(situation(s, bars.get(s), blocked)) for s in names}
            for name, names in controls(p, b).items()}
    return dict(universe=len(rows), db_symbols=len(set(raw) & set(rows)), eligible=len(included),
                excluded=dict(reasons), DATA_ANOMALY=problems, rows=rows, picks=picks,
                controls=refs, regime=regime, audit=audit)


def decision(root, db, day, at, mode):
    if not is_calendar_verified(date.fromisoformat(day)):
        raise ValueError("unverified session")
    p, b, values, panel, ml = evidence(root, day, at)
    raw = load_db(db, adjusted_inputs.calendar(day)[0], day)
    result = screen(p, b, values, panel, raw)
    if not result["eligible"]:
        raise ValueError("empty verified input: " + str(result["excluded"]))
    return dict(version=VERSION, kind="SHADOW", promoted=False, mode=mode,
                day=day, targets=window(day, 10), issued=at, policy=POLICY,
                run=p["run"], prediction=digest(p), technical=digest(b), seal=ml["seal"],
                adaptive_days=ml["history"]["days"], **result)


def settle(root, book, h, at):
    days = book["targets"][:h]
    if h not in HORIZONS or days[-1] > completed_session(instant(at)):
        raise ValueError("outcome not mature")
    markets, checks, sources = [], [], {}
    for prev, d in zip([book["day"]] + days[:-1], days, strict=True):
        path = root/"feedback_v1"/f"market-{d}.json.gz"
        limits = root/"technical_v1"/f"picks-{prev}.json.gz"
        blocked, quotes = None, {}
        sources[d] = {}
        if path.is_file():
            m = read(path)
            if (m["day"] != d or m["url"] != bist_daily.source(d)
                    or not instant(book["issued"]) < instant(m["seen"]) <= instant(at)
                    or completed_session(instant(m["seen"])) < d):
                raise ValueError("invalid dated market")
            sources[d]["market"] = digest(m)
            quotes = m["bars"]
        if limits.is_file():
            v = read(limits)
            stamp = instant(v["recorded"])
            if (v["day"] != prev or v["target"] != d or stamp > instant(at)
                    or stamp.astimezone(TZ).date().isoformat() != prev
                    or completed_session(stamp) != prev or v["evidence"] != "FORWARD_SCREEN"
                    or (prev == book["day"] and digest(v) != book["technical"])):
                raise ValueError("invalid restriction vintage")
            validate(v["measures"], prev, d, stamp)
            sources[d]["measures"] = digest(v["measures"])
            blocked = set(v["measures"]["blocked"])
        markets.append(quotes)
        checks.append(blocked)
    return dict(day=book["day"], h=h, end=days[-1], pick_hash=digest(book),
                sources=sources, results=outcomes(book, h, markets, checks))


def archive(home):
    books, parent = {}, None
    for path in sorted(home.glob("*.json.gz")):
        book = read(path)
        day = book["day"]
        clock = instant(book["issued"])
        if not (book["version"] == VERSION and book["mode"] == "TRUE_FORWARD"
                and book["kind"] == "SHADOW" and book["promoted"] is False
                and book["parent"] == parent and path.name == day+".json.gz"
                and completed_session(clock) == clock.astimezone(TZ).date().isoformat() == day
                and book["targets"] == window(day, 10) and book["policy"] == POLICY
                and set(book["picks"]) == set(MODELS) and book["gate"]["promoted"] is False):
            raise ValueError("broken SADE-2 chain")
        if book["gate"]["live"] or book["gate"]["auto_promote"]:
            raise ValueError("changed SADE-2 scope")
        for outcome in book["matured"]:
            source = books[outcome["day"]]
            if (outcome["pick_hash"] != digest(source) or outcome["h"] not in HORIZONS
                    or outcome["end"] != source["targets"][outcome["h"]-1] or outcome["end"] > day):
                raise ValueError("unmatched outcome")
        books[day] = book
        parent = digest(book)
    return books, parent


def gate(results, ml_days):
    counts = {}
    for h in HORIZONS:
        for mode in ("PROXY", "checked"):
            counts[f"H{h}_{mode}"] = len({o["day"] for o in results if o["h"] == h
                and all(rules["HOLD"][mode] is not None for rules in o["results"].values())})
    mature = counts["H10_checked"]
    return dict(counts=counts, adaptive_days=ml_days, review_60=mature >= 60,
                research_102=mature >= 102, adaptive_102=ml_days >= 102,
                promoted=False, live=False, auto_promote=False)


def close(root, db, home, requested, main_sha, code_sha):
    stamp = utc()
    clock = instant(stamp)
    day = completed_session(clock)
    if (day < "2027-01-04" or day != requested or day != clock.astimezone(TZ).date().isoformat()
            or not is_calendar_verified(clock.date())):
        raise ValueError("no preview, holidays or backfill")
    books, parent = archive(home)
    if day in books:
        return books[day]
    if books and max(books) >= day:
        raise ValueError("out of order")
    book = decision(root, db, day, stamp, "TRUE_FORWARD")
    results = [r for prior in books.values() for r in prior["matured"]]
    known = {(r["day"], r["h"]) for r in results}
    due = [settle(root, prior, h, stamp) for d, prior in books.items() for h in HORIZONS
           if prior["targets"][h-1] <= day and (d, h) not in known]
    results.extend(due)
    # Log absolute stop levels from the actual next open, never the signal close.
    levels = {}
    for prior in books.values():
        if prior["targets"][0] == day:
            current = read(root/"feedback_v1"/f"market-{day}.json.gz")
            if current["day"] != day or instant(current["seen"]) > clock:
                raise ValueError("mismatched opening evidence")
            for slots in prior["picks"].values():
                for slot in slots:
                    s = slot["symbol"]
                    bar = current["bars"].get(s, {})
                    o = bar.get("o")
                    continuous = abs((bar.get("prev") or 0) - slot["close"]) <= .005
                    levels[s] = ({k: o*(1-dist) for k, dist in slot["stops"].items()}
                                 if continuous and o and o > 0 and not bar.get("action") else None)
    book.update(parent=parent, main_commit=main_sha, code_commit=code_sha, matured=due,
                opening_levels=levels, gate=gate(results, book["adaptive_days"]),
                metrics=forward_stats(results))
    freeze(home/(day+".json.gz"), book)
    if archive(home)[1] != digest(book):
        raise ValueError("append verification failed")
    return book
