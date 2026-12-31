"""Fixed 2026-12-30 research sample, in memory. No forward decisions or fills."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import json

import numpy as np
import pandas as pd

import bist_daily
from daily_score import factors, points
from feedback_store import digest, read
from sade_series import (END, ROOT, MIN_BARS, NAMES, audit_quote, historical_prices,
                         filters, indicators, lots, matched_count, sessions)
from technical_radar import ceiling, quote, sequence

BOOK = ROOT/"output"/"xtony"


def bulletin(d):
    sealed = None
    for folder in ("feedback_v1", "technical_v1"):
        f = BOOK/folder/f"market-{d}.json.gz"
        if f.exists():
            sealed = read(f)
            if sealed["day"] != d or sealed["url"] != bist_daily.source(d):
                raise ValueError("wrong THB session")
            if "method" in next(iter(sealed["bars"].values())):
                return sealed
            break
    for _ in range(2):
        try:
            remote = bist_daily.download(d)
        except (OSError, ValueError, EOFError):
            continue
        if sealed and sealed["digest"] != remote["digest"]:
            # Resist later bulletin substitutions.
            return sealed
        return remote
    return sealed


def fetch():
    names = json.loads((ROOT/"universe_all.json").read_text())["symbols"]
    days = sessions((date.fromisoformat(END)-timedelta(days=400)).isoformat(), END)
    span = days[MIN_BARS-20:]
    last = read(BOOK/"feedback_v1"/f"market-{END}.json.gz")["bars"]
    def prices(s):
        return historical_prices(s, (last.get(s) or {}).get("c"))
    with ThreadPoolExecutor(max_workers=2) as thb, ThreadPoolExecutor(max_workers=2) as quotes:
        markets = dict(zip(span, thb.map(bulletin, span)))
        print("THB", sum(bool(m) for m in markets.values()), len(span), flush=True)
        stocks = [*NAMES, "XU100.IS", *sorted(set(names)-set(NAMES))]
        data = dict(zip(stocks, quotes.map(prices, stocks)))
    bench = data.pop("XU100.IS").reindex(days).adj_close.pct_change(fill_method=None)
    summary = dict(universe=len(names), end=END, dates=[span[20], END], membership="2026-12-15",
                   markets={d:b["digest"] if b else None for d,b in markets.items()},
                   benchmark_hash=digest(bench.dropna().to_dict()), quotes={}, checks=[])
    for s in NAMES:
        result = audit_quote(s, data[s], END, last.get(s))
        summary["checks"].append(result)
        print("ADJUSTED", json.dumps(result), flush=True)
    rows = []
    for s in sorted(names):
        f = data[s]
        if f.empty:
            continue
        summary["quotes"][s] = digest(f[["close","adj_close"]].to_dict("split"))
        rows.extend(samples(s, days, span, f, bench, markets))
    return pd.DataFrame(rows), summary


def path_return(decision, future):
    """Restrictions cannot erase observed prices, nor can a price certify a fill."""
    codes = []
    if any(b and b.get("gross") for b in future):
        codes.append("GROSS")
    if any(not b or type(b.get("gross")) is not bool for b in future):
        codes.append("GROSS_PENDING")
    if any(quote(b) for b in future):
        return np.nan, "|".join(codes+["MISSING","VBTS_PENDING"])
    first, last = future[0], future[-1]
    q = lots(first["o"])
    if any(b.get("method") not in ("SI","PY") or b["h"] == b["l"] for b in future):
        codes.append("METHOD_OR_LOCK")
    if first["ao"] != first["o"] or last["cc"] != last["c"] or not last["bid"]:
        codes.append("AUCTION")
    if not 0 < q <= min(first["av"], last["cv"]):
        codes.append("CAPACITY")
    if any(abs(a["c"]-b["prev"]) > .005 for a,b in zip([decision]+future, future)):
        return np.nan, "|".join(codes+["DISCONTINUITY","VBTS_PENDING"])
    return last["c"]/first["o"]-1, "|".join(codes+["VBTS_PENDING"])


def samples(s, days, span, f, bench, markets):
    data = f.reindex(days)
    ind = indicators(data.adj_close)
    bars = [(markets.get(d) or {}).get("bars", {}).get(s) for d in span]
    for j in range(20, len(span)-1):
        d, b = span[j], bars[j]
        i = len(days)-len(span)+j
        if (ind.bars.iloc[i] < MIN_BARS+1 or not np.isfinite(data.close.iloc[i])
                or not np.isfinite(bench.loc[d]) or quote(b)
                or abs(data.close.iloc[i]-b["c"]) > .005):
            continue
        daily = round(b["c"]/b["prev"]-1,12)
        if (daily < max(-.05, round(bench.loc[d]-.01,12)) or daily > .08
                or b["h"] > b["prev"]*1.08+1e-8 or b["h"] >= ceiling(b["prev"],s)-1e-8
                or b["gross"] or b.get("method") == "TF" or b["h"] == b["l"]):
            continue
        seq = bars[j-20:j+1]
        if not sequence(seq) or np.median([z["c"]*z["v"] for z in seq[:-1]]) < 10_000_000:
            continue
        fx = factors(seq)
        if not fx:
            continue
        x = ind.iloc[i]
        vol = b["v"] / np.mean([z["v"] for z in seq[:-1]])
        past = {k: round(data.adj_close.iloc[i]/data.adj_close.iloc[i-k]-1,12) for k in range(1,6)}
        count = matched_count(seq[-20:])
        row = dict(day=d, symbol=s, market=bench.loc[d], volume=vol, week=past[5],
                   gap=x.sma8/x.sma20-1, cross=x.cross_sma20, crossed=x.cross_sma21,
                   crossed_ema=x.cross_ema21, gap21=x.sma8/x.sma21-1, rsi=x.rsi14,
                   rsi7=x.rsi7, macd=x.macd, ma5=x.sma5/x.sma20-1, ma10=x.sma10/x.sma30-1,
                   cmf=fx["cmf10"], aroon=fx["aroon14"], pivot=b["c"]/fx["p"]-1,
                   cmf_pt=0., aroon_pt=0., pivot_pt=0., matches=count,
                   method_known=b.get("method") in ("SI","PY"),
                   sade=not filters(x, count, past[5]) and b.get("method") in ("SI","PY"))
        for k,v in points(0,fx).items():
            if k != "base":
                row[k+"_pt"] = v
        for k in range(1,6):
            row["vr"+str(k)] = vol*past[k]
        for h in (1,2,3):
            if j+h < len(span):
                row[f"y{h}"], row[f"block{h}"] = path_return(b,bars[j+1:j+h+1])
                row[f"end{h}"] = span[j+h]
        yield row
