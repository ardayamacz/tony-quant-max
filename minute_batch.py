"""Single post-close requests, grouped by symbol and bounded date range, no polling."""
from collections import defaultdict
from datetime import date, datetime, timedelta
import gzip
import json
from pathlib import Path

from feedback_store import digest, encoded, instant
from market_rules import TZ, completed_session, next_session, trading_end

ROOT=Path(__file__).resolve().parent/"output"/"xtony"
BEGIN="2026-12-16"
CUT="2026-12-31"
RESET="2027-01-04"


def legacy(root):
    """Only prior closes. From 30 December decisions onward use the technical five."""
    out={}
    for row in json.loads((root/"history.json").read_text())["baskets"]:
        d=date.fromisoformat(row["session"])
        stamp=instant(row["generated_utc"]).astimezone(TZ)
        day=next_session(d)
        if not BEGIN<=day<CUT:
            continue
        names=row["symbols"][:5]
        if (day in out or stamp.date()!=d or completed_session(stamp)!=row["session"]
                or not trading_end(d) or len(set(names))!=len(names)):
            raise ValueError("unverified archive "+day)
        out[day]=dict(signal=d.isoformat(),recorded=row["generated_utc"],symbols=names,source="ARCHIVE")
    return out


def groups(plan):
    """Yahoo serves at most eight calendar days of 1m data per symbol."""
    requests=defaultdict(set)
    for day,names in plan.items():
        for symbol in names:
            requests[symbol].add(date.fromisoformat(day))
    periods=defaultdict(list)
    for s,days in sorted(requests.items()):
        while days:
            first=min(days)
            batch={d for d in days if d-first<timedelta(days=8)}
            last=max(batch)
            days-=batch
            periods[(first,last)].append(s)
    # Merge compatible ranges into a single provider batch. For a symbol
    # split across ranges keep its windows disjoint.
    if plan and min(plan)==BEGIN and max(plan)=="2026-12-30":
        early,late=date.fromisoformat(BEGIN),date(2026,12,30)
        mid=early+timedelta(days=1)
        historical=defaultdict(list)
        split=early+timedelta(days=8)
        for s in sorted(requests):
            active=sorted(date.fromisoformat(d) for d,picks in plan.items() if s in picks)
            if min(active)>=split:
                historical[(split,late)].append(s)
            elif min(active)>=mid and max(active)==split:
                historical[(mid,split)].append(s)
            else:
                historical[(early,split-timedelta(days=1))].append(s)
                if max(active)>=split:
                    historical[(split,late)].append(s)
        if sum(map(len,historical.values()))==sum(map(len,periods.values())):
            return historical
    return periods


def batch(plan, *, through, download=None):
    """Only pull requested completed sessions. Never run on observation or UI refresh."""
    if any(d>through or not trading_end(date.fromisoformat(d)) for d in plan):
        raise ValueError("unclosed session")
    if download is None:
        from yfinance import download
    result={d:{s:[] for s in names} for d,names in plan.items()}
    for (start,stop),symbols in groups(plan).items():
        print("1m batch",start,stop,len(symbols),flush=True)
        try:
            frame=download(symbols, start=start.isoformat(),end=(stop+timedelta(days=1)).isoformat(),
                       interval="1m",auto_adjust=False,actions=False,prepost=True,progress=False,
                       threads=False,group_by="ticker",multi_level_index=True,ignore_tz=False,timeout=12)
        except Exception as error:
            print("No minute batch",type(error).__name__)
            continue
        for s in symbols:
            if frame.empty or s not in frame.columns.get_level_values(0) or frame.index.tz is None:
                continue
            f=frame[s][["Open","High","Low","Close","Volume"]].dropna(subset=["Open","High","Low","Close"])
            f=f.tz_convert(TZ)
            for t,o,h,l,c,v in f.itertuples(name=None):
                d=t.date().isoformat()
                if d not in result or s not in result[d] or not start<=t.date()<=stop:
                    continue
                if t.second or t.microsecond or t.nanosecond:
                    continue
                result[d][s].append([t.hour*60+t.minute,*[round(float(x),4) for x in (o,h,l,c)],
                                     int(v) if v==v else None])
    return result


if __name__=="__main__":
    import sys
    picks=legacy(ROOT)
    planned={d:v["symbols"] for d,v in picks.items()}
    data=batch(planned,through=completed_session(datetime.now(TZ)))
    for day,items in sorted(data.items()):
        print(day,[(s,len(b),b[0][0] if b else None,b[-1][0] if b else None) for s,b in items.items()])
    payload=dict(source="Yahoo Finance 1m", picks=picks, bars=data)
    with Path(sys.argv[1]).open("xb") as dest:
        dest.write(gzip.compress(encoded(dict(data=payload,sha256=digest(payload))),mtime=0))


def closing_bundle(plan,*,through,fetch):
    """A single request group on Dec 31, no live quotes and no overlapping symbols."""
    names=sorted({s for symbols in plan.values() for s in symbols})
    packet=fetch({d:names for d in plan},through=through)
    return {d:{s:packet[d].get(s,[]) for s in symbols} for d,symbols in plan.items()}
