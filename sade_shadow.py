"""Append-only SADE-1. Read the published inputs, never trade or promote."""
from collections import Counter
from pathlib import Path
import argparse
import math

import adjusted_inputs as adjusted
import bist_daily
import daily_score
from daily_measures import validate as verify_measures
from feedback_store import digest, freeze, instant, read, utc, window
from market_rules import TZ, completed_session
from sade_panel import path_return
from sade_series import filters, lots, matched_count, returns
from technical_radar import dates, load_panel

ROOT = Path(__file__).resolve().parent/"output"/"xtony"
HOME = "sade_shadow_v1"
MODELS = ("BASE-3", "BIRLESIK-1", "SADE-1")
HORIZONS = (1, 2, 3)
RULE = dict(model="SADE-1", mode="SHADOW", version=1, ma="SMA8_CROSS_21",
            rsi14=[20, 80], min_bars=100, macd="12/26/9 line > 0", cap5=.30,
            amount=10000, matched=18, sessions=20, pivot=0, aroon=0, cmf=0,
            order="gap21 desc, symbol asc", limit=5, commission=0, slips=[5,10,15],
            promotion=False, weekly_target=None)


def location(root, day, h=None):
    stem = "picks" if h is None else "result"+str(h)
    return root/HOME/f"{stem}-{day}.json.gz"


def references(root, day):
    p = read(root/"feedback_v1"/f"prediction-{day}.json.gz")
    b = read(root/"technical_v1"/f"picks-{day}.json.gz")
    target = window(day, 1)[0]
    clock = instant(b["recorded"])
    if not (p["day"] == b["day"] == day and p["target"] == b["target"] == target
            and p["strategy"] == MODELS[0] and b["model"] == MODELS[1]
            and p["evidence"] == "TRUE_FORWARD" and b["source"] == digest(p)
            and p["market"] == b["market"] and b["missing"] == []
            and completed_session(clock) == day == clock.astimezone(TZ).date().isoformat()
            and instant(p["cutoff"]) <= instant(p["recorded"]) <= clock
            and [x["symbol"] for x in p["rows"]] == [x["symbol"] for x in b["rows"]]):
        raise ValueError("unmatched daily decisions")
    daily_score.verify(b, daily_score.priority)
    verify_measures(b["measures"],day,target,clock)
    return p,b


def controls(pred, ranked):
    rows = sorted((x for x in pred["rows"] if x["selected"]), key=lambda x:x["rank"])
    if len(rows)>3 or [x["rank"] for x in rows] != list(range(1,1+len(rows))):
        raise ValueError("invalid BASE ranks")
    return {MODELS[0]:[x["symbol"] for x in rows], MODELS[1]:ranked["picks"]}


def decide(root, day, stamp):
    clock = instant(stamp)
    if day < adjusted.START or day != completed_session(clock) or day != clock.astimezone(TZ).date().isoformat():
        raise ValueError("no preview or backfill")
    pred,b = references(root, day)
    if instant(b["recorded"])>clock:
        raise ValueError("unpublished decision")
    values = adjusted.validate(b["adjusted"],pred)
    panel = load_panel(root, day)
    if {d:digest(m) for d,m in panel.items()} != b["sources"] or len(panel)!=21:
        raise ValueError("unpaired bulletin")
    ds = dates(day,20)
    rows = []
    for r in b["rows"]:
        s = r["symbol"]
        v = values[s]
        n = matched_count([panel[d]["bars"].get(s) for d in ds])
        # Inherit only common daily, integrity, turnover and restriction gates.
        # Do not inherit the BIRLESIK ranking, its trend, positive M5 or streak.
        failed = set(r["failed"]) - {"trend","momentum","hot_week","repeat"}
        failed.update(filters(v if v["state"]=="OK" else None, n, v.get("five")))
        gap = v["sma8"]/v["sma21"]-1 if v["state"]=="OK" else None
        rows.append(dict(symbol=s, matches=n, gap=gap, failed=sorted(failed)))
    eligible = sorted((x for x in rows if not x["failed"]),key=lambda x:(-x["gap"],x["symbol"]))
    picks = controls(pred,b)
    picks[MODELS[2]] = [x["symbol"] for x in eligible[:RULE["limit"]]]
    return dict(day=day, recorded=stamp, targets=window(day,3), rule=RULE, rows=rows,
                eligible=len(eligible), picks=picks, reference=digest(b), base=digest(pred),
                coverage=dict(Counter(code for x in rows for code in x["failed"])))


def checked(root, day):
    book = read(location(root,day))
    if book != decide(root, day, book["recorded"]):
        raise ValueError("SADE decision replay mismatch")
    return book


def evaluate_path(symbol, start, bars, restrictions):
    raw, status = path_return(start,bars)
    errors = set(status.split("|"))-{"VBTS_PENDING"}
    if any(r is None for r in restrictions):
        errors.add("VBTS_PENDING")
    if any(r is not None and symbol in r for r in restrictions):
        errors.add("VBTS")
    price = returns(float(raw)) if math.isfinite(raw) else None
    return dict(symbol=symbol, proxy=price, codes=sorted(errors),
                lots=lots((bars[0] or {}).get("o")), av=(bars[0] or {}).get("av"),
                cv=(bars[-1] or {}).get("cv"))


def settle(root, book, h, stamp):
    if h not in HORIZONS:
        raise ValueError("invalid horizon")
    clock = instant(stamp)
    days = book["targets"][:h]
    if days[-1] > completed_session(clock):
        return None
    day = book["day"]
    decision = read(root/"feedback_v1"/f"market-{day}.json.gz")
    if decision["day"]!=day:
        raise ValueError("signal quote date")
    markets, sources, restrictions, measures = [], {}, [], {}
    for i,d in enumerate(days):
        path = root/"feedback_v1"/f"market-{d}.json.gz"
        if not path.exists():
            return None
        m = read(path)
        if not (m["day"]==d and m["url"]==bist_daily.source(d) and
                instant(book["recorded"]) < instant(m["seen"]) <= clock
                and completed_session(instant(m["seen"])) >= d):
            raise ValueError("outcome timing")
        sources[d] = digest(m)
        markets.append(m["bars"])
        # Use only restriction lists observed before each target session.
        prev = day if not i else days[i-1]
        src = root/"technical_v1"/f"picks-{prev}.json.gz"
        if not src.exists():
            restrictions.append(None)
            continue
        v = read(src)
        at = instant(v["recorded"])
        if (v["day"] != prev or v["target"] != d or v["evidence"] != "FORWARD_SCREEN"
                or at.astimezone(TZ).date().isoformat() != prev or at > clock):
            raise ValueError("restriction timing")
        verify_measures(v["measures"],prev,d,at)
        measures[d] = digest(v["measures"])
        restrictions.append(set(v["measures"]["blocked"]))
    rows = {}
    for s in sorted({s for members in book["picks"].values() for s in members}):
        start = decision["bars"].get(s)
        if not start or not start.get("c"):
            rows[s] = dict(symbol=s,proxy=None,codes=["MISSING"])
        else:
            rows[s] = evaluate_path(s,start,[m.get(s) for m in markets],restrictions)
    return dict(day=day, horizon=h, end=days[-1], recorded=stamp, pick_hash=digest(book),
                markets=sources, restrictions=measures, rows=rows)


def compare(picks, result):
    table = []
    for name in MODELS:
        symbols = picks.get(name)
        rows = [result["rows"][s] for s in symbols] if result and symbols else []
        prices = [r["proxy"] for r in rows if r["proxy"]]
        codes = Counter(code for r in rows for code in r["codes"])
        # A missing outcome invalidates the basket mean. Never reweight survivors.
        proxy = {k:sum(x[k] for x in prices)/len(prices) for k in prices[0]} if prices and len(prices)==len(rows) else None
        status = ("NOT_STARTED" if symbols is None else "NO_SIGNAL" if not symbols else
                  "PENDING" if not result else "PARTIAL" if not proxy else
                  "RESTRICTED" if codes else "PROXY")
        table.append(dict(model=name, symbols=symbols, status=status, proxy=proxy,
                          checked=proxy if status=="PROXY" else None, count=len(prices),
                          eligible=sum(bool(r["proxy"]) and not r["codes"] for r in rows),
                          restrictions=dict(codes)))
    return table


def verify(root):
    known = set()
    for p in sorted((root/HOME).glob("picks-*.json.gz")):
        day = p.name[6:16]
        book = checked(root,day)
        known.add(location(root,day))
        for h in HORIZONS:
            path = location(root,day,h)
            if not path.exists():
                continue
            outcome = read(path)
            if outcome != settle(root, book, h, outcome["recorded"]):
                raise ValueError("SADE outcome replay mismatch")
            known.add(path)
    if known != set((root/HOME).glob("*")):
        raise ValueError("orphaned SADE files")
    return len(known)


def close(root, stamp=None):
    stamp = stamp or utc()
    clock = instant(stamp)
    day = completed_session(clock)
    if day != clock.astimezone(TZ).date().isoformat() or day < adjusted.START:
        print("SADE-1 awaiting same-day closed session")
        return
    if not location(root,day).exists() and (root/"technical_v1"/f"picks-{day}.json.gz").exists():
        book = decide(root,day,stamp)
        freeze(location(root,day),book)
        print("SADE-1 SHADOW", day, book["picks"], book["eligible"])
    for path in sorted((root/HOME).glob("picks-*.json.gz")):
        d=path.name[6:16]
        missing = [h for h in HORIZONS if not location(root,d,h).exists() and window(d,h)[-1]<=day]
        if not missing:
            continue
        book = checked(root,d)
        for h in missing:
            outcome = settle(root,book,h,stamp)
            if outcome:
                freeze(location(root,d,h),outcome)
    if not location(root,day).exists():
        print("::warning::SADE-1 pending verified BIRLESIK close",day)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("close","verify"))
    if parser.parse_args().task == "close":
        close(ROOT)
    print("SADE-1 verified", verify(ROOT))
