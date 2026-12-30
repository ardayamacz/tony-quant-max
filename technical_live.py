"""Intraday preview of the technical close, using only completed, aligned bars."""
from datetime import timedelta
import time
from statistics import median
import math

import pandas as pd

from market_rules import TZ, intraday_open, prior_session
from technical_radar import (RULES, VERSION, dates, evaluate, load_panel, quote, rank, read,
                             streaks)


def inputs(root, now):
    """No BASE shortlist. Eliminate only provably impossible trends and illiquid names."""
    prior = prior_session(now.date())
    day = now.date().isoformat()
    history = load_panel(root, prior)
    session_days = dates(prior,20)
    if not all(d in history for d in session_days):
        raise ValueError("prior 20 BIST sessions incomplete")
    previous = history[prior]
    index = previous.get('benchmark')
    if not index or not math.isfinite(index[1]) or index[1] <= 0:
        raise ValueError("unconfirmed prior benchmark")
    p = read(root/'feedback_v1'/f'prediction-{prior}.json.gz')
    if p["day"] != prior or p["target"] != day:
        raise ValueError("unmatched prior universe")
    history_by_name = {}
    for item in p["rows"]:
        s = item["symbol"]
        b = [history[d]["bars"].get(s) for d in session_days]
        if any(quote(x) for x in b):
            continue
        if any(abs(x["c"] - y["prev"]) > .005 for x, y in zip(b, b[1:])):
            continue
        if median(x["c"]*x["v"] for x in b) < RULES["turnover"]:
            continue
        c = [x["c"] for x in b]
        high = c[-1]*(1 + RULES["cap"])
        if high <= c[-5] or (sum(c[-7:])+high)/8 <= (sum(c[-19:])+high)/20:
            continue
        history_by_name[s] = b
    return dict(day=day, prior=prior, initial=len(p["rows"]), benchmark="XU100.IS",
                benchmark_close=index[1], history=history_by_name, counts=streaks(root,day))


def intraday_bar(f, stamp, prev, *, step=15):
    """Require full high coverage since 10:00 so later declines cannot hide a ceiling touch."""
    keys = ["Open", "High", "Low", "Close", "Volume"]
    if (f is None or not isinstance(f.index,pd.DatetimeIndex) or f.index.tz is None
            or not all(k in f for k in keys)):
        return None
    if step not in (5,15):
        raise ValueError("invalid bar duration")
    last = stamp + pd.Timedelta(minutes=15-step)
    stamps = pd.date_range(stamp.normalize()+pd.Timedelta(hours=10),last,freq=f"{step}min")
    g = f[keys].copy()
    g.index = g.index.tz_convert(TZ)
    g = g[g.index.isin(stamps)].sort_index()
    if not g.index.equals(stamps) or g.empty:
        return None
    g = g.apply(pd.to_numeric,errors="coerce")
    if (not all(math.isfinite(x) for x in g.to_numpy().ravel())
            or (g.Volume<0).any() or (g.Low<=0).any()
            or (g.Low>g[["Open","Close"]].min(axis=1)).any()
            or (g.High<g[["Open","Close"]].max(axis=1)).any()):
        return None
    return dict(prev=prev,o=round(float(g.Open.iloc[0]),4),c=round(float(g.Close.iloc[-1]),4),
                l=round(float(g.Low.min()),4),h=round(float(g.High.max()),4),v=float(g.Volume.sum()))


def recover_bar(symbol, frame, stamp, prev, download):
    """Retry a real 5-minute series, never synthesize missing candles or lose a known high."""
    data = download([symbol],period="5d",interval="5m",auto_adjust=False,group_by="ticker",
                    progress=False,threads=False,timeout=5,ignore_tz=False)
    if data is None or data.empty:
        return None
    if isinstance(data.columns,pd.MultiIndex):
        if symbol not in data.columns.get_level_values(0):
            return None
        data = data[symbol]
    b = intraday_bar(data,stamp,prev,step=5)
    if not b or quote(b):
        return None
    if (frame is not None and isinstance(frame.index,pd.DatetimeIndex)
            and frame.index.tz is not None and not frame.empty):
        t = frame.index.tz_convert(TZ)
        partial = frame[(t >= stamp.normalize()+pd.Timedelta(hours=10)) & (t<=stamp)]
        if "High" in partial and pd.to_numeric(partial.High,errors="coerce").max() > b["h"]+.0005:
            return None
        at = frame[t==stamp]
        if len(at)>1:
            return None
        if len(at)==1 and "Close" in at and abs(float(at.Close.iloc[0])-b["c"]) > .0005:
            return None
    return b


def live_scan(book, frames, now, *, download=None):
    from intraday_xtony import completed
    if (not intraday_open(now) or book["day"] != now.date().isoformat()
            or book["prior"] != prior_session(now.date())):
        return {}
    ix = completed(frames.get(book["benchmark"]),now)
    if ix.empty:
        return {}
    stamp = ix.index[-1]
    end = stamp + timedelta(minutes=15)
    market = float(ix.iloc[-1]/book["benchmark_close"] - 1)
    if now-end > timedelta(minutes=45) or abs(market) > .15:
        return {}
    rows, missing, retried, repaired = [], {}, [], []
    deadline = time.monotonic()+30
    for s, bars in book["history"].items():
        b = intraday_bar(frames.get(s),stamp,bars[-1]['c'])
        if b is None and download and len(retried)<8 and time.monotonic()<deadline:
            retried.append(s)
            try:
                b = recover_bar(s,frames.get(s),stamp,bars[-1]['c'],download)
            except Exception as exc:
                if "429" in str(exc) or "ratelimit" in type(exc).__name__.lower():
                    download = None
            if b is not None:
                repaired.append(s)
        error = quote(b) if b is not None else "missing_intervals"
        if error:
            missing[s] = error
            continue
        rows.append(evaluate(s,bars+[b],market,previous=book["counts"].get(s,0)))
    picks = rank(rows)
    confirm = len(rows) >= .9*len(book["history"]) and len(rows)>0
    return dict(model=VERSION,day=book["day"],session=book["day"],prior_session=book["prior"],
                evidence="INTRADAY",market=market,threshold=market+RULES["market_offset"],
                universe=book["initial"],prefiltered=len(book["history"]),fresh=len(rows),
                missing=missing,retried_5m=retried,repaired_5m=repaired,
                rejected={x["symbol"]:x["failed"] for x in rows if x["failed"]},
                eligible=sum('rank' in x for x in rows),bar_end=end.isoformat(),
                picks=picks if confirm else [],rows=[x for x in rows if x["symbol"] in picks] if confirm else [],
                status=("CANDIDATES" if picks else "NO_QUALIFYING_CANDIDATES") if confirm else "NO_FRESH_DATA")
