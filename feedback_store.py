"""Dated decision snapshots, market evidence and separately versioned outcomes."""

import gzip
import json
import os
from datetime import date, datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from bist_daily import download, restriction
from market_rules import (
    TZ,
    completed_session,
    net_return,
    next_session,
    prior_session,
    trading_end,
)

HORIZONS = (1, 2, 3, 5, 10, 20)
VERSION = "feedback-1"
FEATURES = (
    "daily_return",
    "daily_excess",
    "relative_20",
    "down_hit_rate",
    "down_excess",
    "volume_ratio",
)
CAPITAL = 100_000


def utc():
    return datetime.now(timezone.utc).isoformat()


def instant(s):
    t = datetime.fromisoformat(s)
    if t.tzinfo is None:
        raise ValueError("timezone required")
    return t


def encoded(data):
    return json.dumps(
        data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def digest(x):
    return sha256(encoded(x)).hexdigest()


def read(path):
    blob = json.loads(gzip.decompress(path.read_bytes()))
    if digest(blob["data"]) != blob["sha256"]:
        raise ValueError("ledger integrity: " + path.name)
    return blob["data"]


def original_index(root, day, through, received, prior_return, prior_pair=None):
    """Recover the original benchmark only for an exact one-decimal reprint.

    Never round returns, infer prices from a return, or correct an equity.
    A different quote, date, direction or missing corroboration stays a conflict.
    """
    from bist_daily import source
    from math import isfinite

    path = root / "feedback_v1" / f"market-{day}.json.gz"
    if day >= through or not path.is_file():
        return None
    book = read(path)
    pair = book.get("benchmark")
    if (book.get("day") != day or book.get("url") != source(day)
            or not day <= instant(book["seen"]).astimezone(TZ).date().isoformat() <= through
            or not pair or len(pair) != 2 or not all(isfinite(x) and x > 0 for x in pair)
            or (prior_pair is not None and prior_pair != pair)
            or pair[1] / pair[0] - 1 != prior_return
            or received == pair or received != [round(x, 1) for x in pair]
            or min(received) <= 0
            or (received[1] - received[0]) * (pair[1] - pair[0]) <= 0):
        return None
    print("Benchmark precision", day, "retained", pair, "received", received,
          "ledger", digest(book))
    return pair


def freeze(path, data):
    """Atomic create, never replace. A concurrent identical writer is harmless."""
    path.parent.mkdir(exist_ok=True, parents=True)
    raw = encoded({"sha256": digest(data), "data": data})
    with NamedTemporaryFile(dir=path.parent, delete=False) as tf:
        tf.write(gzip.compress(raw, compresslevel=5, mtime=0))
    try:
        os.link(tf.name, path)
    except FileExistsError:
        if read(path) != data:
            raise ValueError("frozen conflict: " + path.name)
    finally:
        Path(tf.name).unlink()


def records(folder, key, through, limit=260):
    paths = [
        p
        for p in sorted(folder.glob(key + "-????-??-??.json.gz"))
        if p.name[len(key) + 1 : len(key) + 11] <= through
    ]
    return [read(p) for p in paths[-limit:]]


def window(day, n):
    result = []
    for _ in range(n):
        day = next_session(date.fromisoformat(day))
        result.append(day)
    return result


def decision(radar, raw, shadow, cohort, seen, *, archived=False, run_id=None):
    """One decision per universe member, including rejected and unscorable names."""
    day = radar["session"]
    cutoff = radar["generated_utc"]
    known = instant(seen)
    if (
        not trading_end(date.fromisoformat(day))
        or completed_session(instant(cutoff)) != day
        or instant(cutoff).astimezone(TZ).date().isoformat() < day
    ):
        raise ValueError("invalid close")
    if known < instant(cutoff) or len(raw) != radar["requested"] or not raw:
        raise ValueError("incomplete decision universe or clock")
    if shadow and (
        shadow["session"] != day
        or shadow["source_utc"] != cutoff
        or shadow["kind"] != "FORWARD_SHADOW"
        or instant(shadow["created"]) > known
    ):
        raise ValueError("unpaired selection")
    if cohort["session"] != day or instant(cohort["published"]) > known:
        raise ValueError("unpaired league")
    names = [r["symbol"] for r in radar["candidates"]]
    if len(names) != len(set(names)) or not set(names) <= raw.keys():
        raise ValueError("unknown or duplicate candidate")
    if cohort["strategies"]["BASE"] != names[:3] or (
        shadow and shadow["picks"]["BASE"] != names[:3]
    ):
        raise ValueError("BASE order mismatch")
    inputs = {r["symbol"]: r for r in shadow.get("inputs", [])}
    proba = {r["symbol"]: r for r in shadow.get("forecasts", [])}
    risks = {r["symbol"]: r for r in cohort["items"]}
    snapshot = digest([day, cutoff, radar["rules"], raw])
    target = window(day, 1)[0]
    timely = known.astimezone(TZ).isoformat()[:10] < target
    run = run_id or digest([day, cutoff, snapshot])[:24]
    rows = []
    for s, rec in sorted(raw.items()):
        r = dict(rec, symbol=s, id=digest([VERSION, run, s])[:24])
        rank = r.get("rank")
        if s in names and (names.index(s) + 1 != rank or r.get("failed")):
            raise ValueError("invalid rank or gates")
        if rank and rank <= 3 and s not in names:
            raise ValueError("unpublished BASE")
        r["selected"] = s in names[:3]
        r["status"] = (
            "BASE"
            if r["selected"]
            else "NEAR"
            if s in names
            else "BELOW_CAP"
            if rank
            else "UNKNOWN"
            if not r["failed"]
            else "REJECTED"
        )
        if s in names:
            r.update(
                components=inputs.get(s),
                forecast=proba.get(s),
                risk={k: risks.get(s, {}).get(k) for k in ("atr_pct", "median_volume", "factor")},
            )
        rows.append(r)
    return dict(
        schema=VERSION,
        model="XTONY " + radar["version"],
        strategy="BASE-3",
        features="radar-2",
        run=run,
        snapshot=snapshot,
        day=day,
        cutoff=cutoff,
        recorded=seen,
        target=target,
        evidence=("ARCHIVED_DECISION" if archived else "TRUE_FORWARD" if timely else "LATE"),
        source=radar.get("source"),
        regime=radar["regime"],
        market=radar["market_return"],
        settings=radar["rules"],
        weights=radar["selection_audit"]["weights"],
        trial_hash=shadow.get("model_hash"),
        trial=shadow.get("picks", {}),
        horizons=list(HORIZONS),
        entry="NEXT_OPEN_ONLY",
        expiry=target,
        rows=rows,
    )


def measure(row, days, markets):
    """No forward filling. Close drawdown includes the actual first open."""
    sym = row["symbol"]
    bars = [markets.get(day, {}).get("bars", {}).get(sym) for day in days]
    out = dict(id=row["id"], symbol=sym, end=days[-1], n=len(days), entry_day=days[0])
    if not all(bars):
        return dict(out, status="MISSING")
    first, last = bars[0], bars[-1]
    reasons = [restriction(b, entry=i == 0, exit=i == len(days) - 1) for i, b in enumerate(bars)]
    reason = next((x for x in reasons if x), None)
    if any(x in ("MISSING", "CORPORATE_OR_HALT") for x in reasons):
        return dict(out, status="INVALID_PATH")
    if (
        row.get("features", {}).get("close_try")
        and abs(first["prev"] - row["features"]["close_try"]) > 0.005
    ):
        return dict(out, status="DISCONTINUITY")
    if any(abs(x["c"] - y["prev"]) > 0.005 for x, y in zip(bars, bars[1:])):
        return dict(out, status="DISCONTINUITY")
    open_ = first["o"]
    peak = open_
    draw = 0.0
    for bar in bars:
        peak = max(peak, bar["c"])
        draw = min(draw, bar["c"] / peak - 1)
    a = markets[days[0]].get("benchmark")
    z = markets[days[-1]].get("benchmark")
    if not all(markets[d].get("benchmark") for d in days):
        return dict(out, status="MISSING_INDEX")
    bm = z[1] / a[0] - 1
    move = last["c"] / open_ - 1
    fee_net = net_return(open_, last["c"])
    out.update(
        status=reason or "PROXY",
        open=open_,
        close=last["c"],
        gross=move,
        bm=bm,
        mae=min(b["l"] for b in bars) / open_ - 1,
        mfe=max(b["h"] for b in bars) / open_ - 1,
        drawdown=draw,
        capacity=min(first["av"], last["cv"]),
        gross_settlement=first["gross"],
    )
    if not reason:
        out.update(net=fee_net, excess=fee_net - bm, hit=fee_net > max(0, bm), cost=move - fee_net)
    return out


def settlement(pred, n, markets, asof, seen):
    if pred["evidence"] not in ("ARCHIVED_DECISION", "TRUE_FORWARD"):
        raise ValueError("invalid signal origin")
    days = window(pred["day"], n)
    if n not in HORIZONS or days[-1] > min(asof, completed_session(instant(seen))):
        raise ValueError("immature horizon")
    if (
        any(
            d not in markets
            or markets[d]["day"] != d
            or instant(markets[d]["seen"]) > instant(seen)
            for d in days
        )
        or instant(pred["recorded"]) > instant(seen)
        or (pred["evidence"] == "TRUE_FORWARD" and instant(pred["recorded"]) >= instant(seen))
    ):
        raise ValueError("evidence not available")
    return dict(
        day=pred["day"],
        run=pred["run"],
        snapshot=pred["snapshot"],
        n=n,
        end=days[-1],
        seen=seen,
        source="BIST THB",
        bar_digests=[markets[d]["digest"] for d in days],
        rows=[measure(r, days, markets) for r in pred["rows"]],
    )


def revisions(folder, batch, until):
    last = batch
    for file in sorted(folder.glob("correction-" + batch["day"] + f"-{batch['n']:02d}-*.json.gz")):
        rev = read(file)
        if instant(rev["seen"]) > instant(until):
            continue
        if (
            rev["supersedes"] != digest(last)
            or instant(rev["seen"]) <= instant(last["seen"])
            or not rev["reason"]
            or any(rev[k] != last[k] for k in ("day", "n", "run", "snapshot", "end"))
            or {x["id"] for x in rev["rows"]} != {x["id"] for x in last["rows"]}
        ):
            raise ValueError("invalid correction chain")
        last = rev
    return last


def collect(folder, day, fetch=download):
    """Reuse existing evidence. Retry unsourced trading days, never substitute quotes."""
    markets = {}
    issues = []
    d = day
    # Older missing bulletins can still close a frozen batch after the rolling window.
    needed = set()
    for f in folder.glob("prediction-????-??-??.json.gz"):
        start = f.name[11:21]
        if start < day and any(
            not (folder / f"outcome-{start}-{n:02d}.json.gz").exists() for n in HORIZONS
        ):
            needed.update(dd for dd in window(start, 20) if dd <= day)
    for i in range(125):
        p = folder / f"market-{d}.json.gz"
        if p.exists():
            markets[d] = read(p)
        elif (
            fetch is not None
            and d >= "2026-12-21"
            and (i < 8 or d in needed or (folder / f"prediction-{d}.json.gz").exists())
        ):
            try:
                markets[d] = fetch(d)
            except Exception as e:
                issues.append([d, type(e).__name__])
                # Keep using prior frozen days even when today's endpoint is unavailable.
                if i == 0:
                    fetch = None
        d = prior_session(date.fromisoformat(d))
    return markets, issues


def settle(folder, markets, asof, seen):
    # Revisit unfinished batches on later days, including a temporarily missing bulletin.
    for p in records(folder, "prediction", asof, 125):
        if p["evidence"] == "LATE":
            continue
        for n in HORIZONS:
            days = window(p["day"], n)
            path = folder / f"outcome-{p['day']}-{n:02d}.json.gz"
            if days[-1] > asof or path.exists() or not all(d in markets for d in days):
                continue
            freeze(path, settlement(p, n, markets, asof, seen))


def ledger(folder, through, until, limit=120, horizons=HORIZONS, *, include_plan=False, decision_day=None):
    """Join each forecast with the version observable at the given wall-clock cutoff."""
    if decision_day and decision_day > through:
        raise ValueError("decision after data cutoff")
    for p in records(folder, "prediction", decision_day or through, limit):
        if decision_day and decision_day != p["day"]:
            continue
        if instant(p["recorded"]) > instant(until):
            continue
        table = {}
        for n in horizons:
            path = folder / f"outcome-{p['day']}-{n:02d}.json.gz"
            if not path.exists() or window(p["day"], n)[-1] > through:
                continue
            batch = read(path)
            if instant(batch["seen"]) > instant(until):
                continue
            b = revisions(folder, batch, until)
            keyed = {r["id"]: r for r in b["rows"]}
            if (
                b["day"] != p["day"]
                or b["run"] != p["run"]
                or instant(b["seen"]) < instant(p["recorded"])
                or (
                    p["evidence"] == "TRUE_FORWARD" and instant(b["seen"]) <= instant(p["recorded"])
                )
                or b["snapshot"] != p["snapshot"]
                or b["n"] != n
                or b["end"] != window(p["day"], n)[-1]
                or b["end"] > completed_session(instant(b["seen"]))
                or len(keyed) != len(p["rows"])
                or len(keyed) != len(b["rows"])
                or any(keyed[r["id"]]["symbol"] != r["symbol"] for r in p["rows"])
            ):
                raise ValueError("outcome linkage")
            table[n] = (keyed, b["seen"])
        for r in p["rows"]:
            yield dict(
                r,
                **({"boundary": p.get("boundary")} if include_plan else {}),
                day=p["day"],
                regime=p["regime"],
                market=p["market"],
                model=p["model"],
                source=p["evidence"],
                run=p["run"],
                recorded=p["recorded"],
                trial=p["trial"],
                cutoff=p["cutoff"],
                target=p["target"],
                outcomes={
                    n: dict(rows[r["id"]], available=stamp) for n, (rows, stamp) in table.items()
                },
            )
