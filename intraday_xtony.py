"""XTONY delayed intraday radar, using only completed 15-minute bars.
Prior-close filter is fixed from last completed session. No live trade signal."""
import json,math
from datetime import datetime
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

def main():
    import yfinance as yf
    p=ROOT/"output"/"xtony"/"intraday_baseline.json"
    base=json.loads(p.read_text()) if p.exists() else {}
    now=datetime.now(TZ);frames={};errors=[]
    expected=prior_session(now.date())
    if intraday_open(now) and base.get("status")=="READY" and base.get("session")==expected:
        tickers=[base["benchmark"]]+[x["symbol"] for x in base["rows"]]
        for i in range(0,len(tickers),25):
            batch=tickers[i:i+25]
            try:
                data=yf.download(batch,period="5d",interval="15m",auto_adjust=False,group_by="ticker",threads=4,progress=False,timeout=12,ignore_tz=False)
                if data is None or data.empty:raise ValueError("Empty batch")
                for s in batch:
                    if isinstance(data.columns,pd.MultiIndex) and s in data.columns.get_level_values(0):frames[s]=data[s].dropna(how="all")
                    elif len(batch)==1 and not isinstance(data.columns,pd.MultiIndex):frames[s]=data.dropna(how="all")
            except Exception as e:errors.append(str(e)[:200])
    r=scan_snapshot(base,frames,datetime.now(TZ));r["errors"]=errors
    p.parent.mkdir(parents=True,exist_ok=True)
    events_path=p.parent/"intraday_events.json"
    events=json.loads(events_path.read_text()) if events_path.exists() else {"events":[]}
    # Record first observed entry for each session and candidate, not a historical backfill.
    seen={(e["session"],e["symbol"]) for e in events["events"]}
    for item in r["candidates"]:
        key=(r["session"],item["symbol"])
        item["new_today"]=key not in seen
        if key not in seen:
            events["events"].append({"session":r["session"],"symbol":item["symbol"],"first_seen_utc":r["generated_utc"],"bar_end":r["bar_end"],"score":item["score"],"regime":r["regime"],"daily_return":item["daily_return"],"daily_excess":item["daily_excess"]})
            seen.add(key)
    # Bound log size, retain up to 120 most recent distinct sessions.
    days=sorted({e["session"] for e in events["events"]})[-120:]
    events["events"]=[e for e in events["events"] if e["session"] in days]
    events_path.write_text(json.dumps(events,ensure_ascii=False,indent=2,allow_nan=False))
    (p.parent/"intraday.json").write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False))
    print(r["status"],r["fresh_equities"],len(r["candidates"]))
if __name__=="__main__":main()
