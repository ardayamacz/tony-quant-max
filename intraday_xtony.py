"""XTONY delayed intraday radar, using only completed 15-minute bars.
Prior-close filter is fixed from last completed session. No live trade signal."""
import json,math
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import numpy as np
TZ=ZoneInfo("Europe/Istanbul")
from market_rules import prior_session,intraday_open,trading_end
ROOT=Path(__file__).resolve().parent

def baseline(db,core,report):
    q=report.get("quality",{});cfg=core.CFG
    out={"session":q.get("benchmark_last_bar"),"generated_utc":report["generated_utc"],"benchmark":cfg["benchmark"],"requested":len(cfg["symbols"]),"rows":[],"status":"NO_FRESH_DATA"}
    if not q.get("benchmark_fresh") or report["mode"]=="SYNTHETIC":return out
    b=core.load(db,cfg["benchmark"]).tail(61)
    if len(b)<61:return out
    br=b.adj_close.pct_change().iloc[1:];down=br<0
    if down.sum()<10:return out
    out["benchmark_close"]=float(b.close.iloc[-1])
    out["benchmark_20"]=float(b.adj_close.iloc[-1]/b.adj_close.iloc[-21]-1)
    out["benchmark_prior19_factor"]=float(b.adj_close.iloc[-1]/b.adj_close.iloc[-20])
    ok={r["symbol"] for r in report["fetch_log"] if r["status"]=="ok"}
    bad={r["symbol"] for r in report.get("audit",{}).get("reference_check",{}).get("rows",[]) if not r["match"]}
    for sym in cfg["symbols"]:
        if sym not in ok or sym in bad:continue
        f=core.load(db,sym).tail(61)
        if len(f)<61 or not f.index.equals(b.index):continue
        c=f.adj_close;r=c.pct_change().iloc[1:]
        if not np.isfinite(r).all() or (r.abs()>.25).any():continue
        hit=float((r[down]>0).mean());ex=float((r[down]-br[down]).mean())
        turnover=float((f.close*f.volume).tail(20).median())
        rel=float(c.iloc[-1]/c.iloc[-21]-1-out["benchmark_20"])
        close=float(f.close.iloc[-1])
        if not all(math.isfinite(v) for v in (hit,ex,turnover,rel,close)):continue
        if hit<.45 or ex<=0 or turnover<10000000 or rel<-.03 or close<=0:continue
        out["rows"].append({"symbol":sym,"prior_close":close,"prior19_factor":float(c.iloc[-1]/c.iloc[-20]),"relative_20":rel,"down_hit_rate":hit,"down_excess":ex,"median_turnover_try":turnover,"down_sessions":int(down.sum())})
    out["status"]="READY";return out

def completed(frame,now):
    if frame is None or frame.empty or "Close" not in frame:return pd.Series(dtype=float)
    if not isinstance(frame.index,pd.DatetimeIndex) or frame.index.tz is None:return pd.Series(dtype=float)
    f=frame.copy();f.index=f.index.tz_convert(TZ);f=f.sort_index()
    # 15-minute bar timestamps are starts; require full interval plus five-minute buffer.
    start=f.index
    mask=(start.date==now.date())&(start.hour>=10)&(start.minute%15==0)&(start.second==0)&(start.hour*60+start.minute+15<=trading_end(now.date()))&(start+pd.Timedelta(minutes=20)<=pd.Timestamp(now))
    s=pd.to_numeric(f.loc[mask,"Close"],errors="coerce")
    return s[np.isfinite(s)&(s>0)&~s.index.duplicated(keep=False)]

def scan_snapshot(base,frames,now):
    expected=prior_session(now.date())
    out={"name":"XTONY intraday","mode":"DELAYED_15_MIN","generated_utc":now.astimezone(ZoneInfo("UTC")).isoformat(),"session":now.date().isoformat(),"prior_session":base.get("session"),"status":"NO_FRESH_DATA","requested":base.get("requested",0),"prefiltered":len(base.get("rows",[])),"fresh_equities":0,"market_return":None,"regime":"UNKNOWN","bar_end":None,"candidates":[],"limitations":["Hourly snapshots, not a real-time feed; actual provider delay is unknown","Prior close and 15-minute unadjusted quotes may be affected by corporate actions","Prefilter includes stocks up to 3 percentage points behind on prior 20-day relative return; current approximate 20-day relative strength must turn positive. Other stocks may be missed","Research candidates only, no orders or approved strategy"]}
    if not intraday_open(now) or base.get("status")!="READY" or base.get("session")!=expected:return out
    benchmark=completed(frames.get(base["benchmark"]),now)
    if benchmark.empty:return out
    stamp=benchmark.index[-1];end=stamp+pd.Timedelta(minutes=15)
    if pd.Timestamp(now)-end>pd.Timedelta(minutes=45):return out
    m=float(benchmark.iloc[-1]/base["benchmark_close"]-1)
    if not math.isfinite(m) or abs(m)>.15:return out
    out.update(market_return=m,regime="DOWN" if m<0 else "UP" if m>0 else "FLAT",bar_end=end.isoformat(),status="NO_QUALIFYING_CANDIDATES")
    rows=[]
    for item in base["rows"]:
        s=completed(frames.get(item["symbol"]),now)
        if stamp not in s.index:continue
        out["fresh_equities"]+=1
        p=float(s.loc[stamp]/item["prior_close"]-1)
        if not math.isfinite(p) or not 0<p<=.15 or p<=m:continue
        rel=item["relative_20"]
        if "prior19_factor" in item and "benchmark_prior19_factor" in base:
            rel=item["prior19_factor"]*(1+p)-base["benchmark_prior19_factor"]*(1+m)
        if rel<=0:continue
        rows.append(dict(item,relative_20=float(rel),daily_return=p,daily_excess=p-m,price=float(s.loc[stamp])))
    out["eligible_count"]=len(rows)
    if rows:
        f=pd.DataFrame(rows)
        score=(f.daily_excess.rank(pct=True)*.35+f.relative_20.rank(pct=True)*.25+f.down_hit_rate.rank(pct=True)*.25+f.down_excess.rank(pct=True)*.15)*100
        for i,row in enumerate(rows):row["score"]=round(float(score.iloc[i]),2)
        rows.sort(key=lambda x:(-x["score"],-x["daily_excess"],x["symbol"]))
        out.update(status="CANDIDATES",candidates=rows[:15])
    if out["fresh_equities"]==0:out["status"]="NO_FRESH_DATA"
    return out

def prior_daily(frame, day):
    """Discard the current session before checking historical series or computing filters."""
    if frame is None or frame.empty:
        return None
    cols = ["Open", "High", "Low", "Close", "Volume", "Adj Close"]
    if not set(cols) <= set(frame):
        return None
    f = frame[cols].copy()
    idx = pd.to_datetime(f.index)
    if idx.tz is not None:
        idx = idx.tz_convert(TZ)
    f.index = idx.strftime("%Y-%m-%d")
    f = f.loc[f.index <= day].dropna(how="all")
    if f.empty or not f.index.is_unique or not f.index.is_monotonic_increasing or f.index[-1] != day:
        return None
    f = f.tail(62).apply(pd.to_numeric, errors="coerce")
    f.columns = ["open", "high", "low", "close", "volume", "adj_close"]
    if (len(f) != 62 or not np.isfinite(f.to_numpy()).all() or (f.volume < 0).any()
            or (f[["low", "adj_close"]].to_numpy() <= 0).any()
            or not (f.open.between(f.low, f.high) & f.close.between(f.low, f.high)).all()):
        return None
    return f


def recovery_baseline(now, symbols, benchmark, market, download, *, panel=None):
    """An intraday reference only. Never create a past decision, close, event or account."""
    import time
    from bist_daily import source
    from closing_guard import confirmed
    day = prior_session(now.date())
    if (not intraday_open(now) or market["day"] != day or market["url"] != source(day)
            or not symbols or benchmark in symbols or len(set(symbols)) != len(symbols)):
        raise ValueError("Invalid prior session or universe")
    start = (date.fromisoformat(day) - timedelta(days=130)).isoformat()
    tickers = [benchmark, *symbols]
    daily = {}
    received = set()
    deadline = time.monotonic() + 190
    for i in range(0, len(tickers), 25):
        if time.monotonic() > deadline:
            raise TimeoutError("Previous close verification timed out")
        batch = tickers[i:i+25]
        data = download(batch, start=start, end=now.date().isoformat(), interval="1d",
                        auto_adjust=False, group_by="ticker", threads=4, progress=False,
                        timeout=10, ignore_tz=True, actions=False)
        if data is None or data.empty:
            continue
        for sym in batch:
            if isinstance(data.columns, pd.MultiIndex):
                if sym not in data.columns.get_level_values(0):
                    continue
                f = prior_daily(data[sym], day)
            else:
                f = prior_daily(data, day) if len(batch)==1 else None
            if f is None:
                continue
            received.add(sym)
            if sym == benchmark:
                expected = [day]
                for _ in range(61):
                    expected.append(prior_session(date.fromisoformat(expected[-1])))
                if list(f.index) == expected[::-1]:
                    daily[sym] = f
            elif (benchmark in daily and f.index.equals(daily[benchmark].index)
                  and confirmed(f, day, market["bars"].get(sym))):
                daily[sym] = f
    # Retry missing downloads serially to avoid simultaneous provider cache writes.
    if benchmark in daily:
        retry = [s for s in symbols if s not in received and s in market["bars"]]
        for s in retry[:8]:
            if time.monotonic() > deadline:
                break
            try:
                data = download([s], start=start, end=now.date().isoformat(), interval="1d",
                                auto_adjust=False, group_by="ticker", threads=False, progress=False,
                                timeout=6, ignore_tz=True, actions=False)
                if data is None or data.empty:
                    continue
                f = prior_daily(data[s] if isinstance(data.columns, pd.MultiIndex) else data, day)
                if (f is not None and f.index.equals(daily[benchmark].index)
                        and confirmed(f, day, market["bars"][s])):
                    daily[s] = f
            except Exception as exc:
                print("Prior close retry failed", s, type(exc).__name__)
    n = len(daily) - int(benchmark in daily)
    if benchmark not in daily or n < .9 * len(symbols):
        raise ValueError(f"Unverified intraday reference {day}: {n}/{len(symbols)} matched")
    core = SimpleNamespace(CFG=dict(benchmark=benchmark, symbols=symbols), load=lambda db,s: db[s])
    report = dict(quality=dict(benchmark_last_bar=day, benchmark_fresh=True),
                  generated_utc=datetime.now(ZoneInfo("UTC")).isoformat(), mode="INTRADAY_ONLY",
                  fetch_log=[dict(symbol=s, status="ok") for s in daily])
    base = baseline(daily, core, report)
    if base["status"] != "READY" or not base["rows"]:
        raise ValueError("Cannot verify intraday prefilter")
    base.update(recovery="INTRADAY_ONLY", bulletin=market["digest"], matched=n)
    if panel is not None:
        panel.update(daily)
    return base


def intraday_reference(root, base, now, download):
    from bist_daily import download as bulletin
    from feedback_store import digest
    day = prior_session(now.date())
    if (not intraday_open(now) or not base.get("session") or base["session"] >= day
            or base.get("status") != "READY"):
        return base
    symbols = json.loads((root / "universe_all.json").read_text())["symbols"]
    benchmark = json.loads((root / "config.json").read_text())["benchmark"]
    if len(symbols) != base["requested"] or benchmark != base["benchmark"]:
        raise ValueError("Dated intraday universe mismatch")
    folder = root / "output" / "xtony"
    old = folder / "intraday.json"
    cached = None
    if old.exists():
        last = json.loads(old.read_text())
        ref = last.get("recovered_reference", {})
        if (last.get("session") == now.date().isoformat() and ref.get("session") == day
                and ref.get("recovery") == "INTRADAY_ONLY" and ref.get("benchmark") == benchmark
                and ref.get("matched",0) >= .9*len(symbols) and ref.get("status") == "READY"
                and last.get("reference_hash") == digest([symbols, ref])):
            cached = ref
    # An optional replay never replaces the cached reference used for today's scan.
    from replay_xtony import needs_panel, save
    try:
        needed = needs_panel(folder, day, cached)
    except (OSError, ValueError, KeyError) as exc:
        print("::warning::Replay archive unavailable", type(exc).__name__)
        needed = False
    if cached and not needed:
        return cached
    panel = {}
    try:
        market = bulletin(day)
        fresh = recovery_baseline(now, symbols, benchmark, market, download, panel=panel)
        if needed and (not cached or cached["bulletin"] == fresh["bulletin"]):
            try:
                save(folder, day, symbols, benchmark, panel, market)
            except Exception as exc:
                print("::warning::Historical replay unavailable", type(exc).__name__, str(exc)[:140])
        return cached or fresh
    except Exception as exc:
        if not cached:
            raise
        print("::warning::Replay download failed", type(exc).__name__)
        return cached


def fetch_intraday(base, now, download):
    """Retry gaps once, serially. Only the benchmark's completed interval counts."""
    import time
    index=base["benchmark"]
    tickers=[index]+[x["symbol"] for x in base["rows"]]
    frames,errors,retried={},[],[]
    limited=False

    def request(batch, retry=False):
        nonlocal limited
        try:
            data=download(batch,period="5d",interval="15m",auto_adjust=False,
                          group_by="ticker",threads=False if retry else 4,
                          progress=False,timeout=5 if retry else 12,ignore_tz=False)
            if data is None or data.empty:
                raise ValueError("Empty batch")
            result={}
            for symbol in batch:
                if isinstance(data.columns,pd.MultiIndex):
                    if symbol in data.columns.get_level_values(0):
                        result[symbol]=data[symbol].dropna(how="all")
                elif len(batch)==1:
                    result[symbol]=data.dropna(how="all")
            return result
        except Exception as exc:
            errors.append(str(exc)[:200])
            msg=(type(exc).__name__+str(exc)).lower().replace(" ","")
            limited="ratelimit" in msg or "429" in msg or "toomanyrequests" in msg
            return {}

    for i in range(0,len(tickers),25):
        frames.update(request(tickers[i:i+25]))
        if limited:
            break
    deadline=time.monotonic()+35

    def retry(symbol, stamp=None):
        if limited or len(retried)>=10 or time.monotonic()>=deadline:
            return
        retried.append(symbol)
        fresh=request([symbol],True).get(symbol)
        bars=completed(fresh,now)
        if bars.empty or (stamp is not None and stamp not in bars.index):
            return
        if pd.Timestamp(now)-bars.index[-1]>pd.Timedelta(minutes=60):
            return
        frames[symbol]=fresh

    benchmark=completed(frames.get(index),now)
    if benchmark.empty or pd.Timestamp(now)-benchmark.index[-1]>pd.Timedelta(minutes=60):
        retry(index)
        benchmark=completed(frames.get(index),now)
    if not benchmark.empty and pd.Timestamp(now)-benchmark.index[-1]<=pd.Timedelta(minutes=60):
        stamp=benchmark.index[-1]
        for symbol in tickers[1:]:
            if stamp not in completed(frames.get(symbol),now).index:
                retry(symbol,stamp)
    return frames,errors,retried


def main():
    import yfinance as yf
    p=ROOT/"output"/"xtony"/"intraday_baseline.json"
    base=json.loads(p.read_text()) if p.exists() else {}
    now=datetime.now(TZ);frames={};errors=[];retried=[]
    expected=prior_session(now.date())
    base=intraday_reference(ROOT,base,now,yf.download)
    if base.get("recovery")=="INTRADAY_ONLY":
        print("Prior close for intraday only", expected, base["matched"], "/", base["requested"])
    technical=None
    legacy=base.get("status")=="READY" and base.get("session")==expected
    if intraday_open(now):
        try:
            import technical_live
            technical=technical_live.inputs(p.parent,now)
        except Exception as e:
            print("::warning::Technical input unavailable",type(e).__name__,str(e)[:100])
        if technical or legacy:
            names=[x["symbol"] for x in base["rows"]] if legacy else []
            if technical:
                names.extend(technical["history"])
            request=dict(benchmark=technical["benchmark"] if technical else base["benchmark"],
                         rows=[dict(symbol=s) for s in dict.fromkeys(names)])
            frames,errors,retried=fetch_intraday(request,now,yf.download)
    asof=datetime.now(TZ)
    r=scan_snapshot(base,frames,asof)
    if technical:
        try:
            retry=None if any("429" in e or "rate limit" in e.lower() for e in errors) else yf.download
            t=technical_live.live_scan(technical,frames,asof,download=retry)
            r["technical"]=t
            print("Technical intraday", t.get("bar_end"), t.get("fresh"), "/", t.get("prefiltered"), t.get("picks"), t.get("repaired_5m"), t.get("missing"))
        except Exception as e:
            print("::warning::Technical intraday unavailable",type(e).__name__,str(e)[:100])
    r.update(errors=errors,retried=retried)
    if base.get("recovery")=="INTRADAY_ONLY":
        from feedback_store import digest
        symbols=json.loads((ROOT / "universe_all.json").read_text())["symbols"]
        r.update(recovered_reference=base, reference_hash=digest([symbols,base]))
    p.parent.mkdir(parents=True,exist_ok=True)
    events_path=p.parent/"intraday_events.json"
    events=json.loads(events_path.read_text()) if events_path.exists() else {"events":[]}
    # Record first observed entry for each session and candidate, not a historical backfill.
    seen={(e["session"],e["symbol"]) for e in events["events"]}
    for item in r["candidates"]:
        key=(r["session"],item["symbol"])
        item["new_today"]=key not in seen
        if key not in seen:
            event={"session":r["session"],"symbol":item["symbol"],"first_seen_utc":r["generated_utc"],"bar_end":r["bar_end"],"score":item["score"],"regime":r["regime"],"daily_return":item["daily_return"],"daily_excess":item["daily_excess"]}
            if "reference_hash" in r:
                event.update(reference_hash=r["reference_hash"], reference_session=base["session"])
            events["events"].append(event)
            seen.add(key)
    # Preserve the first confirmed event across reruns and calendar years.
    events_path.write_text(json.dumps(events,ensure_ascii=False,indent=2,allow_nan=False))
    (p.parent/"intraday.json").write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False))
    print(r["status"],r["fresh_equities"],len(r["candidates"]))
if __name__=="__main__":main()
