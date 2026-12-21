"""XTONY experimental laboratory. Fixed candidate cohorts, forward only.
No strategy approval, no broker connection. Candlestick confirmation is our own rule."""
import json,math
from datetime import datetime, date
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from indicators_xtony import calculate

VERSION="lab-v1"
START="2026-12-15"
from market_rules import net_return, next_session, PRODUCTION
RULES={
 "BASE":"Original XTONY score, top 3",
 "TREND":"Price above SMA50 and EMA20 above EMA50",
 "RSI":"RSI14 between 50 and 70",
 "MACD":"Positive MACD histogram",
 "FLOW":"CMF20 positive and RVOL at least 1",
 "BREAKOUT":"Close above previous 20-session high",
 "CONSENSUS":"At least 3 positive indicator families, no negative family",
 "CANDLE":"Bullish candle geometry, next session close above setup high; entry following open",
 "CANDLE_TREND":"CANDLE and price above SMA50",
 "LOW_BETA":"60-session beta below 0.8, positive 20-session relative return"
}
def num(x):
    try:
        x=float(x);return x if math.isfinite(x) else None
    except (TypeError,ValueError):return None
def candle(d):
    if len(d)<3:return []
    a,z=d.iloc[-2],d.iloc[-1];span=z.High-z.Low
    if span<=0:return []
    body=abs(z.Close-z.Open);lo=min(z.Close,z.Open)-z.Low;hi=z.High-max(z.Close,z.Open)
    out=[]
    if a.Close<a.Open and z.Close>z.Open and z.Open<=a.Close and z.Close>=a.Open:out.append("Boğa yutan")
    if body>.05*span and lo>=2*body and hi<=.3*span and d.Close.iloc[-2]<d.Close.iloc[-3]:out.append("Çekiç (önceki düşüş)")
    if a.Close<a.Open and z.Close>z.Open and z.Open<a.Close and z.Close>(a.Open+a.Close)/2 and z.Close<a.Open:out.append("Delici çizgi")
    q=d.iloc[-3]
    if q.Close<q.Open and abs(a.Close-a.Open)<.35*abs(q.Close-q.Open) and z.Close>z.Open and z.Close>(q.Open+q.Close)/2:out.append("Sabah yıldızı (geometri)")
    if all(d.Close.iloc[-3:]>d.Open.iloc[-3:]) and d.Close.iloc[-3:].is_monotonic_increasing:out.append("Üç yükselen mum")
    if z.Close>z.Open and body>=.8*span:out.append("Boğa marubozu (yaklaşık)")
    return out

def freeze(rad, *, indicator_flags=None):
    """Only real candidates actually published by this run, never archive replay."""
    # The radar already resolves equal scores by daily excess, then symbol.
    # Fix the original slots before checking indicator or order availability.
    published=[r["symbol"] for r in rad.get("candidates",[])]
    if len(published)!=len(set(published)):
        raise ValueError("duplicate radar symbol")
    items=[]
    for r in rad.get("candidates",[]):
        rows=r.get("ohlcv")
        if not rows:continue
        f=pd.DataFrame(rows).set_index("day")
        if not f.index.is_unique or not f.index.is_monotonic_increasing or str(f.index[-1])!=rad["session"]:
            continue
        if quote(f,rad["session"]) is None:
            continue
        d=calculate(f);z=d.iloc[-1]
        a=num(z.get("ATR 14"));close=num(z.Close)
        if not close or close<=0:continue
        diag=r.get("diagnostics",{});matrix=diag.get("matrix",{});beta=diag.get("risk",{}).get("60",{}).get("beta")
        def gt(x,y):
            x=num(x);y=num(y);return x is not None and y is not None and x>y
        trend=gt(z.Close,z.get("SMA 50")) and gt(z.get("EMA 20"),z.get("EMA 50"))
        rs=num(z.get("RSI 14"));rv=num(r.get("volume_ratio"))
        patterns=candle(d)
        flags={"BASE":True,"TREND":trend,"RSI":rs is not None and 50<rs<70,"MACD":gt(z.get("MACD Hist"),0),
          "FLOW":gt(z.get("CMF 20"),0) and rv is not None and rv>=1,
          "BREAKOUT":len(d)>=21 and gt(z.Close,d.High.iloc[-21:-1].max()),
          "CONSENSUS":matrix.get("positive",0)>=3 and matrix.get("negative",0)==0,
          "CANDLE":bool(patterns),"CANDLE_TREND":bool(patterns) and trend,
          "LOW_BETA":num(beta) is not None and beta<.8 and r.get("relative_20",0)>0}
        items.append({"symbol":r["symbol"],"score":r["score"],"flags":flags,"patterns":patterns,
          "setup_high":float(z.High),"setup_low":float(z.Low),"setup_close":close,
          "atr_pct":a/close if a and a>0 else None,"median_volume":num(f.volume.tail(20).median()),"factor":float(f.adj_close.iloc[-1]/f.close.iloc[-1])})
        if indicator_flags is not None:
            items[-1]["indicator_flags"]=indicator_flags(d)
    strategies={k:[r["symbol"] for r in items if r["flags"][k]][:3] for k in RULES}
    strategies["BASE"]=published[:3]
    return {"session":rad["session"],"published":rad["generated_utc"],"version":VERSION,"items":items,
      "strategies":strategies,"outcomes":{}}

def day_after(b,day):
    # Never advance a missed trade to the next available quote.
    return next_session(date.fromisoformat(day))

def quote(f,day,*,index=False):
    if f is None or day not in f.index or not f.index.is_unique:return None
    z=f.loc[day]
    fields={k:num(z[k]) for k in ("open","high","low","close","adj_close","volume")}
    if any(v is None for v in fields.values()):return None
    if min(fields[k] for k in ("open","high","low","close","adj_close"))<=0:return None
    if fields["volume"]<0 or (not index and fields["volume"]==0):return None
    if index and fields["high"]==fields["low"]:return None
    if not fields["low"]<=min(fields["open"],fields["close"])<=max(fields["open"],fields["close"])<=fields["high"]:return None
    return fields

def outcome(cohort,key,b,load,asof):
    day=cohort["session"]
    pub=datetime.fromisoformat(cohort["published"]).astimezone(ZoneInfo("Europe/Istanbul")).date().isoformat()
    first=day_after(b,max(day,pub))
    symbols=cohort["strategies"][key]
    if not symbols:return {"status":"NO_SELECTION"}
    if not first or first>asof:return {"status":"PENDING"}
    if quote(b,first,index=True) is None:
        return {"status":"INCOMPLETE","reason":"missing benchmark session","day":first}
    setup={x["symbol"]:x for x in cohort["items"]}
    if not set(symbols)<=setup.keys():
        return {"status":"INCOMPLETE","reason":"missing frozen setup","day":first}
    selected=list(symbols);conf=key.startswith("CANDLE")
    if conf:
        confirmed=[]
        for s in selected:
            q=quote(load(s),first)
            if q is None:return {"status":"INCOMPLETE","reason":"confirmation data missing"}
            if abs(q["adj_close"]/q["close"]/setup[s]["factor"]-1)>.001:return {"status":"INCOMPLETE","reason":"adjustment changed"}
            if q["adj_close"]>setup[s]["setup_high"] and q["low"]*setup[s]["factor"]>setup[s]["setup_low"]:confirmed.append(s)
        if not confirmed:return {"status":"NOT_CONFIRMED","confirmation_day":first}
        selected=confirmed
        entry=day_after(b,first)
    else:entry=first
    if not entry or entry>asof:return {"status":"PENDING","confirmation_day":first if conf else None}
    # Fixed next-open to same-close proxy, not limit/queue-aware actual execution.
    rows=[]
    for s in selected:
        q=quote(load(s),entry)
        if q is None:return {"status":"INCOMPLETE","reason":"entry/exit data missing"}
        if abs(q["adj_close"]/q["close"]/setup[s]["factor"]-1)>.001:return {"status":"INCOMPLETE","reason":"adjustment changed"}
        if q["high"]==q["low"]:return {"status":"INCOMPLETE","reason":"flat bar / possible locked market"}
        rows.append({"symbol":s,"net":net_return(q["open"],q["close"]),"open":q["open"],"close":q["close"]})
    bm=quote(b,entry,index=True)
    if bm is None:return {"status":"INCOMPLETE","reason":"benchmark data missing"}
    i=b.index.get_loc(entry)
    market=float(bm["adj_close"]/b.adj_close.iloc[i-1]-1) if i>0 and b.adj_close.iloc[i-1]>0 else None
    bench=bm["close"]/bm["open"]-1
    net=float(np.mean([r["net"] for r in rows]))
    return {"status":"OBSERVED","entry":entry,"net":net,"benchmark":bench,"excess":net-bench,"market_down":bench<0,"market_return":bench,"market_close_return":market,"members":rows,"confirmation_day":first if conf else None}

def scoreboard(cohorts):
    result=[]
    for key,label in RULES.items():
        obs=[];counts={};seen=set()
        for c in sorted(cohorts,key=lambda x:x["published"]):
            o=c.get("outcomes",{}).get(key,{})
            status=o.get("status","PENDING");counts[status]=counts.get(status,0)+1
            if status=="OBSERVED" and o["entry"] not in seen:obs.append(o);seen.add(o["entry"])
        # Derive from the equal-window benchmark even for legacy, immutable outcomes.
        down=[o for o in obs if o["benchmark"] < 0]
        mean=lambda a,k:float(np.mean([o[k] for o in a])) if a else None
        hit=lambda a:float(np.mean([o["net"]>0 for o in a])) if a else None
        result.append({"strategy":key,"description":label,"observed":len(obs),"down_days":len(down),"mean_net":mean(obs,"net"),"mean_excess":mean(obs,"excess"),"hit_rate":hit(obs),"down_hit_rate":hit(down),"down_mean_net":mean(down,"net"),"counts":counts})
    return result

def update(db,core,rad,path):
    from pathlib import Path
    path=Path(path)
    d=json.loads(path.read_text()) if path.exists() else {"version":VERSION,"start":START,"cohorts":[]}
    if rad.get("status") not in ("CANDIDATES","NO_QUALIFYING_CANDIDATES"):return d
    b=core.load(db,core.CFG["benchmark"]);cache={}
    def load(s):
        if s not in cache:cache[s]=core.load(db,s)
        return cache[s]
    for c in d["cohorts"]:
        for key in RULES:
            if c["outcomes"].get(key,{}).get("status") in ("OBSERVED","NO_SELECTION","NOT_CONFIRMED"):continue
            c["outcomes"][key]=outcome(c,key,b,load,rad["session"])
    if rad["session"]>=START and not any(c["session"]==rad["session"] for c in d["cohorts"]):
        d["cohorts"].append(freeze(rad))
    d["scoreboard"]=scoreboard(d["cohorts"])
    # Common realized sessions avoid comparing disjoint market regimes as if equivalent.
    base={};other={};pattern_results={};symbol_results={}
    for c in d["cohorts"]:
        items={x["symbol"]:x for x in c["items"]}
        for k,o in c["outcomes"].items():
            if o.get("status")!="OBSERVED":continue
            other.setdefault(k,{}).setdefault(o["entry"],o)
            if k=="BASE":base.setdefault(o["entry"],o)
            for r in o["members"]:
                symbol_results.setdefault((k,r["symbol"]),[]).append(r["net"])
                if k=="CANDLE":
                    for pat in items[r["symbol"]]["patterns"]:
                        pattern_results.setdefault(pat,[]).append(r["net"])
    for row in d["scoreboard"]:
        k=row["strategy"];o=other.get(k,{})
        days=sorted(set(base)&set(o))
        row["common_sessions_vs_base"]=len(days)
        row["common_mean_difference"]=float(np.mean([o[day]["net"]-base[day]["net"] for day in days])) if days else None
        downs=[day for day in days if base[day]["benchmark"] < 0]
        row["common_down_sessions"]=len(downs)
        row["common_down_mean_difference"]=float(np.mean([o[day]["net"]-base[day]["net"] for day in downs])) if downs else None
    def stats(key,rr):
        return {"key":key,"observations":len(rr),"mean_net":float(np.mean(rr)),"hit_rate":float(np.mean(np.array(rr)>0))}
    d["pattern_stats"]=[stats(p,rr) for p,rr in sorted(pattern_results.items())]
    d["symbol_stats"]=[dict(stats(s,rr),strategy=k) for (k,s),rr in sorted(symbol_results.items())]
    d["rules"]=RULES
    d["policy"]=f"10 fixed variants on published XTONY shortlist, top 3 each; daily forward observations, {PRODUCTION.round_trip_bps:g} bps cost; candle confirmation requires next completed close above pattern high, no low breach, then following open. No lookahead or retrospective performance. Different strategies may trade different days; comparisons descriptive, not proof. No automatic promotion. At least 60 observed sessions and 20 down sessions plus common-day validation required."
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False))
    return d
