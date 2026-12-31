"""Single daily close ranking. Never rewrite BASE decisions or use later prices."""
import json
import math
import statistics as stats
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal
from pathlib import Path

import bist_daily
import daily_score as scoring
import adjusted_inputs as adjusted
from daily_score import priority
from feedback_store import digest, freeze, instant, measure, read, records, utc, window
from market_rules import FEE, TZ, completed_session, prior_session

VERSION = "SMA8-20-v1"
RULES = dict(market_offset=-.01, floor=-.05, cap=.08, five_cap=.30, turnover=10_000_000,
             rsi_warning=70, consecutive=5, limit=5, short=8, long=20, momentum=5)
ROOT = Path(__file__).resolve().parent / "output/xtony"


def dates(day, length=21):
    result = [day]
    for _ in range(length - 1):
        result.append(prior_session(date.fromisoformat(result[-1])))
    return result[::-1]


def ceiling(prev, symbol=""):
    """Default BIST equity margin, inward tick rounding. Prefer explicit upper limits."""
    upper = Decimal(str(prev)) * Decimal("1.50" if symbol == "ISKUR.IS" else "1.10")
    steps = ((2500, "2.50"), (1000, "1"), (500, ".50"), (250, ".25"),
             (100, ".10"), (50, ".05"), (20, ".02"), (0, ".01"))
    tick = next(Decimal(t) for boundary, t in steps if upper >= boundary)
    return float((upper // tick) * tick)


def quote(b):
    if not b or not all(isinstance(b.get(k), (int, float)) and math.isfinite(b[k])
                        for k in ("l", "h", "o", "c", "v", "prev")):
        return "missing"
    if b.get("action") or b.get("suspended"):
        return "action"
    if b["v"] <= 0:
        return "no_volume"
    if not (0 < b["l"] <= min(b["o"], b["c"]) <= max(b["o"], b["c"]) <= b["h"]
            and b["prev"] > 0 and abs(b["c"] / b["prev"] - 1) <= .25):
        return "invalid"
    return None


def sequence(bars):
    if len(bars) != 21 or any(quote(b) for b in bars):
        return False
    return all(abs(x["c"] - y["prev"]) <= .005 for x, y in zip(bars, bars[1:]))


def rsi14(c):
    """Legacy arithmetic for replay of the already sealed December 2026 files only."""
    d = [b - a for a, b in zip(c, c[1:])]
    g = sum(max(x, 0) for x in d[:14]) / 14
    loss = sum(max(-x, 0) for x in d[:14]) / 14
    for x in d[14:]:
        g, loss = (13*g + max(0, x))/14, (13*loss + max(0, -x))/14
    return 100*g/(g+loss) if g+loss else 50.


def evaluate(s, bars, market, *, previous=0, source_rsi=None, series=None, legacy=False):
    """All returns are fractions. Record every observable rejection, including overlaps."""
    if not math.isfinite(market) or abs(market) > .15:
        raise ValueError("invalid XU100")
    b = bars[-1]
    row = dict(symbol=s, failed=[], consecutive=previous)
    fail = row["failed"]
    issue = quote(b)
    if issue:
        fail.append(issue)
        return row
    price = b["c"]
    day = round(price / b["prev"] - 1, 12)
    cap = b.get("upper_limit") or ceiling(b["prev"], s)
    row.update(close=price, daily=day, high=b["h"], ceiling=cap,
               cap_source="official" if b.get("upper_limit") else "tick_estimate",
               gross=bool(b.get("gross")))
    if b["h"] >= cap - 1e-8:
        fail.append("ceiling")
    if day > RULES["cap"]:
        fail.append("above8")
    if day < RULES["floor"]:
        fail.append("below5")
    if day < round(market + RULES["market_offset"], 12):
        fail.append("market")
    if previous >= RULES["consecutive"]:
        fail.append("repeat")
    if len(bars) >= 6 and not any(quote(x) for x in bars[-6:]) and all(
            abs(x["c"]-y["prev"]) <= .005 for x, y in zip(bars[-6:], bars[-5:])):
        week = round(price / bars[-6]["c"] - 1, 12)
        row.update(week=week, week_base=bars[-6]["c"])
        if week >= RULES["five_cap"]:
            fail.append("hot_week")
        elif week <= 0:
            fail.append("momentum")
    if not sequence(bars):
        fail.append("history")
        return row
    c = [x["c"] for x in bars]
    prior = bars[:-1]
    median = stats.median(x["c"] * x["v"] for x in prior)
    ratio = b["v"] / stats.mean(x["v"] for x in prior)
    if series is not None:
        if series["state"] != "OK" or series["bars"] < 101:
            fail.append("adjusted_history")
            return row
        short, long = series["sma8"], series["sma20"]
        diff, cross = round(short-long,10), series["cross"]
        rsi, source = series["rsi14"], adjusted.VERSION
        row.update(series_bars=series["bars"], series_sha256=series["sha256"])
    else:
        short, long = stats.mean(c[-8:]), stats.mean(c[-20:])
        diff = round(short-long, 10)
        cross = diff > 0 and round(stats.mean(c[-9:-1])-stats.mean(c[:-1]), 10) <= 0
        original = source_rsi is not None and math.isfinite(source_rsi) and 0 <= source_rsi <= 100
        rsi = source_rsi if original else rsi14(c) if legacy else None
        source = "scan" if original else "THB21" if legacy else "PENDING"
    row.update(median=median, volume_ratio=ratio, sma8=short, sma20=long, cross=cross,
               rsi14=rsi, rsi_source=source, hot=rsi is not None and rsi >= RULES["rsi_warning"])
    if median < RULES["turnover"]:
        fail.append("volume")
    if diff <= 0:
        fail.append("trend")
    return row


def rank(rows):
    passed = sorted((x for x in rows if not x["failed"]),
                    key=priority)
    for i, x in enumerate(passed, 1):
        x["rank"] = i
    return [x["symbol"] for x in passed[:RULES["limit"]]]


def load_panel(root, day, fetch=None, *, save=False):
    """Only closed, dated THB equity bulletins. The extra history is immutable and separate."""
    days = dates(day)
    def load(d):
        feedback = root / "feedback_v1" / f"market-{d}.json.gz"
        extra = root / "technical_v1" / f"market-{d}.json.gz"
        file = feedback if feedback.exists() else extra
        if file.exists():
            book = read(file)
        elif fetch:
            for _ in range(2):
                try:
                    book = fetch(d)
                    break
                except Exception:
                    continue
            else:
                return d, None
        else:
            return d, None
        if (book["day"] != d or book["url"] != bist_daily.source(d)
                or len(book["bars"]) < 400 or len(book["digest"]) != 64
                or completed_session(instant(book["seen"])) < d):
            raise ValueError("THB integrity " + d)
        if save and not file.exists():
            freeze(extra, book)
        return d, book
    with ThreadPoolExecutor(max_workers=3) as pool:
        return {d: m for d, m in pool.map(load, days) if m is not None}


def streaks(root, day):
    counts = Counter()
    for i, d in enumerate(reversed(dates(day, 6)[:-1])):
        path = root / "technical_v1" / f"picks-{d}.json.gz"
        if not path.exists():
            break
        doc = read(path)
        if doc["evidence"] != "FORWARD_SCREEN" or doc["day"] != d or doc["model"] not in (VERSION,scoring.MODEL):
            raise ValueError("technical date or version mismatch")
        for s in doc["picks"]:
            if counts[s] == i:
                counts[s] += 1
    return counts


def screen(root, pred, panel, *, forward=False, stamp=None, measures=None, inputs=None):
    day, market = pred["day"], pred["market"]
    ds = dates(day)
    missing = [d for d in ds if d not in panel]
    seen = stamp or utc()
    clock = instant(seen)
    if (pred["target"] != window(day, 1)[0] or len({x["symbol"] for x in pred["rows"]}) != len(pred["rows"])
            or completed_session(clock) < day or instant(pred["recorded"]) > clock
            or any(k not in ds or v["day"] != k or instant(v["seen"]) > clock for k, v in panel.items())):
        raise ValueError("unpaired technical inputs")
    if forward and (day < scoring.START or pred["evidence"] != "TRUE_FORWARD" or
                    clock.astimezone(TZ).date().isoformat() != day or missing):
        raise ValueError("late or incomplete technical screen")
    if forward:
        from daily_measures import validate
        validate(measures, day, pred["target"], clock)
        blocked = set(measures["blocked"])
    legacy = day < adjusted.START
    if not legacy and inputs is None:
        raise ValueError("adjusted history required")
    values = {} if legacy else adjusted.validate(inputs, pred)
    prior = streaks(root, day)
    rows = []
    for base in pred["rows"]:
        s = base["symbol"]
        bars = [panel.get(d, {}).get("bars", {}).get(s) for d in ds]
        problem = sorted(set(base["failed"]) & {"not_fresh", "corporate_action_or_anomaly"})
        rsi = None if problem else (base.get("scan") or {}).get("rsi14")
        official = (base.get("features") or {}).get("close_try")
        if not bars[-1] or not official or abs(official-bars[-1]["c"]) > .005:
            rsi = None
        x = evaluate(s, bars, market, previous=prior[s], source_rsi=rsi,
                     series=values.get(s), legacy=legacy)
        x.update(id=base["id"], base_issue=problem, base_selected=base["selected"])
        if forward:
            scoring.gate(x,bars,blocked)
        rows.append(x)
    picks = scoring.order(rows,priority,RULES["limit"]) if forward else rank(rows)
    coverage = sum("sma8" in x for x in rows)
    if forward and (not rows or coverage < .80 * len(rows) or
                    sum("METHOD_MISSING" in x["failed"] for x in rows) > .20 * len(rows)):
        raise ValueError("insufficient verified technical series")
    output = dict(model=scoring.MODEL if forward else VERSION, rules=RULES,
                day=day, target=pred["target"], recorded=seen,
                evidence="FORWARD_SCREEN" if forward else "PREVIEW", source=digest(pred),
                sources={d: digest(b) for d,b in panel.items()}, missing=missing,
                market=market, threshold=market+RULES["market_offset"], universe=len(rows),
                fresh=sum("daily" in x for x in rows), complete=coverage, eligible=sum("rank" in x for x in rows),
                exclusions=dict(Counter(k for x in rows for k in x["failed"])), picks=picks, rows=rows)
    if not legacy:
        output["adjusted"] = inputs
    if forward:
        output.update(scoring=scoring.POLICY,measures=measures)
        scoring.verify(output,priority)
    return output


def prepare(root, day, *, forward=False, fetch=None, save=True, history=None):
    root = Path(root)
    prefix = "picks" if forward else "preview"
    path = root / "technical_v1" / f"{prefix}-{day}.json.gz"
    pred = read(root / "feedback_v1" / f"prediction-{day}.json.gz")
    if day != pred["day"]:
        raise ValueError("decision day mismatch")
    if path.exists():
        doc = read(path)
        if doc["day"] != day or doc["source"] != digest(pred) or doc["model"] not in (VERSION,scoring.MODEL):
            raise ValueError("technical linkage")
        if doc["model"] == scoring.MODEL:
            scoring.verify(doc,priority)
        return doc
    if not forward:
        if save:
            raise ValueError("no new historical preview")
        return screen(root,pred,load_panel(root,day,fetch,save=False))
    from daily_measures import collect
    now = instant(utc())
    if (day < scoring.START or completed_session(now)!=day
            or now.astimezone(TZ).date().isoformat()!=day or pred["evidence"]!="TRUE_FORWARD"):
        raise ValueError("no backfill")
    panel = load_panel(root,day,None if save else fetch,save=False)
    if len(panel)!=21:
        raise ValueError("KAYIT YOK: incomplete price history")
    measures = collect(day,pred["target"])
    inputs = None
    if day >= adjusted.START:
        if history is None:
            raise ValueError("adjusted history missing")
        inputs = adjusted.collect(pred,panel,history)
    doc = screen(root,pred,panel,forward=True,measures=measures,inputs=inputs)
    if history:
        for row in doc["rows"]:
            if not row["selected"]:
                continue
            try:
                frame=history(row["symbol"]).loc[:day].tail(280)
                if inputs:
                    frame = frame.tail(row["series_bars"])
                    if digest(list(zip(frame.index,frame.adj_close.tolist()))) != row["series_sha256"]:
                        raise ValueError("chart inputs changed")
                if str(frame.index[-1])!=day or abs(float(frame.close.iloc[-1])-row["close"])>.005:
                    continue
                series=[dict(day=str(d),**{k:float(v[k]) for k in
                         ("open","high","low","close","adj_close","volume")}) for d,v in frame.iterrows()]
                if (frame.index.is_unique and frame.index.is_monotonic_increasing
                        and all(math.isfinite(v) and v>=0 for b in series for k,v in b.items() if k!="day")):
                    row["ohlcv"]=series
            except (KeyError,ValueError,IndexError,TypeError,AttributeError):
                continue
    if save:
        freeze(path,doc)
        if read(path)!=doc:
            raise ValueError("combined write check")
    return doc


def settle(root, through, stamp=None):
    """Never score a preview. Only count matched, feasible one-session price proxies."""
    stamp = stamp or utc()
    folder = root / "technical_v1"
    for doc in records(folder, "picks", through):
        target, day = doc["target"], doc["day"]
        dest = folder / f"result-{day}.json.gz"
        source = root / "feedback_v1" / f"market-{target}.json.gz"
        if dest.exists() or target > min(through, completed_session(instant(stamp))) or not source.exists():
            continue
        if (doc["evidence"] != "FORWARD_SCREEN" or target != window(day, 1)[0]
                or instant(doc["recorded"]).astimezone(TZ).date().isoformat() != day):
            raise ValueError("technical timing")
        market = read(source)
        if (market["day"] != target or market["url"] != bist_daily.source(target)
                or not instant(doc["recorded"]) < instant(market["seen"]) <= instant(stamp)):
            raise ValueError("technical outcome timing")
        result = []
        for x in doc["rows"]:
            if "close" not in x:
                continue
            row = dict(x, features={"close_try":x["close"]})
            y = measure(row, [target], {target:market})
            count = int(10_000 / (y["open"] * (1+FEE))) if y.get("open") else 0
            if y["status"] == "PROXY" and not 0 < count <= y["capacity"]:
                for key in ("net", "excess", "hit", "cost"):
                    y.pop(key, None)
                y["status"] = "CAPACITY"
            y.update(pick=x["symbol"] in doc["picks"], rank=x.get("rank"), failed=x["failed"])
            result.append(y)
        freeze(dest, dict(day=day, target=target, screen=digest(doc), market=digest(market),
                          recorded=stamp, rows=result))


def daily(root, day, history=None):
    # Prior result errors cannot delay or suppress an independent close and vice versa.
    try:
        doc = prepare(root, day, forward=True,history=history)
        print("Technical screen", day, doc["complete"], doc["picks"])
    finally:
        settle(root, day)
    return doc


def verify_archive(root, *, only_day=None):
    from daily_measures import validate
    folder = root / "technical_v1"
    count = 0
    for f in sorted(folder.glob("*.json.gz")):
        if only_day and not f.name.endswith(f"-{only_day}.json.gz"):
            continue
        doc=read(f)
        if f.name != f"{f.name.split('-')[0]}-{doc['day']}.json.gz":
            raise ValueError("technical archive date mismatch")
        if f.name.startswith("picks-") and doc["model"]==scoring.MODEL:
            day=doc["day"]
            clock=instant(doc["recorded"])
            validate(doc["measures"],day,doc["target"],clock)
            pred=read(root/"feedback_v1"/f"prediction-{day}.json.gz")
            panel=load_panel(root,day)
            replay=screen(root,pred,panel,forward=True,stamp=doc["recorded"],measures=doc["measures"],
                          inputs=doc.get("adjusted"))
            plain=dict(doc,rows=[{k:v for k,v in x.items() if k!="ohlcv"} for x in doc["rows"]])
            if digest(replay)!=digest(plain):
                raise ValueError("score replay mismatch")
        if f.name.startswith("result-"):
            pick=read(folder/f"picks-{doc['day']}.json.gz")
            if (doc["screen"]!=digest(pick) or doc["target"]!=pick["target"] or
                    doc["market"]!=digest(read(root/"feedback_v1"/f"market-{doc['target']}.json.gz"))):
                raise ValueError("technical settlement linkage")
        count+=1
    return count


if __name__ == "__main__":
    latest = json.loads((ROOT / "latest.json").read_text())
    path = ROOT / "technical_v1" / f"preview-{latest['session']}.json.gz"
    if not path.exists():
        print("Historical preview generation disabled")
        raise SystemExit(0)
    result = prepare(ROOT, latest["session"])
    print("Retrospective technical preview", result["day"], result["fresh"], result["complete"],
          result["eligible"], result["picks"], result["missing"])
    if result["missing"] or result["complete"] < result["universe"]*.8:
        raise SystemExit("Technical price history incomplete")
