"""Independent forward paper accounts. Fixed strategies, no real orders, no backfill of signals."""
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from indicators_xtony import calculate
from lab_xtony import RULES as ORIGINAL,freeze as freeze_original,quote,day_after,num
from indicator_experiments import CATALOG,PAIRS,REGIMES,regime,flags,description
from paper_xtony import initial,simulate,CAPITAL

VERSION="league-v1"
DEFINITIONS={**ORIGINAL,**{"IND:"+k:description(k) for k in CATALOG},**{k:" AND ".join(v) for k,v in PAIRS.items()},**REGIMES}
def freeze(rad):
    c=freeze_original(rad)
    by_symbol={r["symbol"]:r for r in rad["candidates"]}
    rr=regime(rad.get("market_return"))
    for item in c["items"]:
        f=pd.DataFrame(by_symbol[item["symbol"]]["ohlcv"]).set_index("day")
        votes=flags(calculate(f))
        item["indicator_flags"]=votes
        item["flags"].update({"IND:"+k:v for k,v in votes.items()})
        item["flags"].update({k:all(votes[x] is True for x in pair) for k,pair in PAIRS.items()})
        old=item["flags"]
        item["flags"].update({"REGIME_DOWN":rr=="DOWN" and old["LOW_BETA"] and old["CONSENSUS"],
         "REGIME_UP":rr=="UP" and old["TREND"] and old["MACD"],
         "REGIME_FLAT":rr=="FLAT" and (old["FLOW"] or old["BREAKOUT"])})
    c.update(version=VERSION,setup_regime=rr,market_return=rad.get("market_return"))
    c["strategies"]={k:[x["symbol"] for x in c["items"] if x["flags"].get(k) is True][:3] for k in DEFINITIONS}
    return c

def account(key):
    a=initial();a["version"]=VERSION;a["rules"]=dict(a["rules"],strategy=key)
    a["strategy"]=key;a["review"]={"windows":[],"paused_after":None}
    return a

def publication_day(c):
    return max(c["session"],datetime.fromisoformat(c["published"]).astimezone(ZoneInfo("Europe/Istanbul")).date().isoformat())

def plan(cohorts,key,b):
    out={}
    for c in sorted(cohorts,key=lambda c:c["published"]):
        first=day_after(b,publication_day(c))
        if not first:continue
        confirm=key.startswith("CANDLE")
        day=day_after(b,first) if confirm else first
        if day:out.setdefault(day,(c,first if confirm else None))
    return out

def select(c,key,confirm,load):
    if c is None:return [],None
    items={x["symbol"]:x for x in c["items"]}
    symbols=c["strategies"].get(key,[])
    if not confirm:return symbols,None
    passed=[]
    for s in symbols:
        q=quote(load(s),confirm);x=items[s]
        if q is None:return None,"missing confirmation bar "+s
        if abs(q["adj_close"]/q["close"]/x["factor"]-1)>.001:return None,"adjustment changed "+s
        if q["adj_close"]>x["setup_high"] and q["low"]*x["factor"]>x["setup_low"]:passed.append(s)
    return passed,None

def advance(a,key,cohorts,b,load,asof):
    if not cohorts:return
    plans=plan(cohorts,key,b)
    earliest=min(publication_day(c) for c in cohorts)
    last=a["sessions"][-1]["day"] if a["sessions"] else earliest
    a["blocked"]=None
    for rawday in b.index[(b.index>last)&(b.index<=asof)]:
        day=str(rawday)
        c,confirm=plans.get(day,(None,None))
        i=b.index.get_loc(day)
        if i<1:continue
        market=num(b.adj_close.iloc[i]/b.adj_close.iloc[i-1]-1)
        if market is None:
            a["blocked"]={"day":day,"reason":"invalid benchmark"};break
        paused=a["review"]["paused_after"] is not None and day>a["review"]["paused_after"]
        syms,error=([],None) if paused else select(c,key,confirm,load)
        if error:
            a["blocked"]={"day":day,"reason":error};break
        stub={"session":c["session"] if c else None,"items":c["items"] if c else [],"strategies":{"BASE":syms}}
        result,error=simulate(a,stub,b,load,day)
        if error:
            a["blocked"]={"day":day,"reason":error};break
        rec,orders=result
        rec.update(market_return=market,market_regime=regime(market),market_down=market<0,
          setup_regime=c.get("setup_regime") if c else None,signal_status="PAUSED" if paused else "NO_PUBLISHED_SETUP" if c is None else "SELECTED" if syms else "NO_CONFIRMED_SELECTION" if confirm else "NO_SELECTION",confirmation_day=confirm)
        for o in orders:o.update(market_regime=rec["market_regime"],market_down=rec["market_down"])
        a["sessions"].append(rec);a["orders"].extend(orders);a["cash"]=rec["equity"];a["equity"]=rec["equity"];a["peak"]=max(a["peak"],rec["equity"])
    a["status"]="BLOCKED_MISSING_DATA" if a["blocked"] else "PAUSED_WEAK_EVIDENCE" if a["review"]["paused_after"] else "ACTIVE_EXPERIMENTAL"

def averages(rows):
    if not rows:return {"days":0,"trading_days":0,"mean_net":None,"positive_rate":None}
    return {"days":len(rows),"trading_days":sum(r["orders"]>0 for r in rows),"mean_net":float(np.mean([r["net_return"] for r in rows])),"positive_rate":float(np.mean([r["net_return"]>0 for r in rows]))}

def paired(a,base):
    # Use only common processed dates; unavailable data isn't zero. Explicit cash days are zero.
    x={r["day"]:r for r in a["sessions"]};y={r["day"]:r for r in base["sessions"]}
    return [(d,x[d],y[d]) for d in sorted(x.keys()&y.keys()) if all(r["signal_status"] not in ("PAUSED","NO_PUBLISHED_SETUP") for r in (x[d],y[d]))]

def review(a,base):
    if a["strategy"]=="BASE" or a["review"]["paused_after"]:return
    p=paired(a,base);windows=a["review"]["windows"]
    previous=windows[-1]["end"] if windows else ""
    remaining=[v for v in p if v[0]>previous]
    # At most one non-overlapping 60-day checkpoint per new daily run.
    if len(remaining)<60:return
    w=remaining[:60];down=[v for v in w if v[2]["market_down"]]
    diff=float(np.mean([x["net_return"]-y["net_return"] for _,x,y in w]))
    dd=float(np.mean([x["net_return"]-y["net_return"] for _,x,y in down])) if down else None
    active=sum(x["orders"]>0 for _,x,_ in w)
    active_down=sum(x["orders"]>0 for _,x,_ in down)
    bad=len(down)>=20 and active>=20 and active_down>=10 and diff<0 and dd is not None and dd<0 and np.mean([x["net_return"] for _,x,_ in down])<=0
    windows.append({"start":w[0][0],"end":w[-1][0],"common":60,"down":len(down),"active":active,"active_down":active_down,"mean_difference":diff,"down_difference":dd,"weak":bool(bad)})
    if len(windows)>=2 and windows[-1]["weak"] and windows[-2]["weak"]:
        # Do not retroactively pause already computed sessions.
        a["review"]["paused_after"]=a["sessions"][-1]["day"];a["status"]="PAUSED_WEAK_EVIDENCE"

def summarize(a,base):
    rows=a["sessions"];p=paired(a,base);observed=[r for r in rows if r["signal_status"] not in ("PAUSED","NO_PUBLISHED_SETUP")];downs=[r for r in observed if r["market_down"]]
    peak=CAPITAL;dd=0.
    for r in rows:
        peak=max(peak,r["equity"]);dd=min(dd,r["equity"]/peak-1)
    d={"strategy":a["strategy"],"status":a["status"],"equity":a["equity"],"total_net":a["equity"]/CAPITAL-1,"max_drawdown":dd,
       "days":len(rows),"trades":len(a["orders"]),"active_days":sum(r["orders"]>0 for r in rows),"down":averages(downs),
       "unpublished_days":sum(r["signal_status"]=="NO_PUBLISHED_SETUP" for r in rows),
       "regimes":{k:averages([r for r in observed if r["market_regime"]==k]) for k in ("DOWN","FLAT","UP")},
       "common_days":len(p),"common_down_days":sum(y["market_down"] for _,_,y in p),
       "common_mean_difference":float(np.mean([x["net_return"]-y["net_return"] for _,x,y in p])) if p else None,
       "common_down_difference":float(np.mean([x["net_return"]-y["net_return"] for _,x,y in p if y["market_down"]])) if any(y["market_down"] for _,_,y in p) else None,
       "blocked":a["blocked"] if "blocked" in a else None,"review_windows":len(a["review"]["windows"])}
    from ops_xtony import account_metrics
    d["account_metrics"]=account_metrics(a)
    d["evidence"]="PRELIMINARY_ONLY" if d["common_days"]>=60 and d["common_down_days"]>=20 and d["active_days"]>=20 and d["down"]["trading_days"]>=10 else "INSUFFICIENT_FORWARD_DATA"
    return d

def stock_stats(accounts):
    rows=[]
    for key,a in accounts.items():
        grouped={}
        for o in a["orders"]:grouped.setdefault(o["symbol"],[]).append(o)
        for sym,orders in grouped.items():
            net=[o["pnl"]/o["debit"] for o in orders]
            downs=[o["pnl"]/o["debit"] for o in orders if o["market_down"]]
            rows.append({"symbol":sym,"strategy":key,"trades":len(net),"down_trades":len(downs),"mean_net":float(np.mean(net)),"hit_rate":float(np.mean(np.array(net)>0)),
             "down_mean":float(np.mean(downs)) if downs else None,"down_hit":float(np.mean(np.array(downs)>0)) if downs else None,"evidence":"DESCRIPTIVE_ONLY" if len(net)>=20 and len(downs)>=5 else "INSUFFICIENT"})
    return rows

def update(db,core,rad,path):
    path=Path(path)
    d=json.loads(path.read_text()) if path.exists() else {"version":VERSION,"cohorts":[],"accounts":{k:account(k) for k in DEFINITIONS}}
    if rad.get("status") not in ("CANDIDATES","NO_QUALIFYING_CANDIDATES"):return d
    if d["version"]!=VERSION or set(d["accounts"])!=set(DEFINITIONS):raise ValueError("League definition changed: create a new version rather than rewriting existing experiments.")
    b=core.load(db,core.CFG["benchmark"]).loc[:rad["session"]];cache={}
    def load(s):
        if s not in cache:cache[s]=core.load(db,s).loc[:rad["session"]]
        return cache[s]
    if not any(c["session"]==rad["session"] for c in d["cohorts"]):d["cohorts"].append(freeze(rad))
    for k,a in d["accounts"].items():advance(a,k,d["cohorts"],b,load,rad["session"])
    base=d["accounts"]["BASE"]
    for a in d["accounts"].values():review(a,base)
    d["scoreboard"]=[summarize(a,base) for a in d["accounts"].values()]
    from walk_forward_xtony import filter_surviving_portfolios
    eligible=[s for s in d["scoreboard"] if s["evidence"]=="PRELIMINARY_ONLY" and s["status"]=="ACTIVE_EXPERIMENTAL" and s["down"]["mean_net"] is not None and s["down"]["mean_net"]>0]
    d["stability_shortlist"]=filter_surviving_portfolios(
        [{"strategy":s["strategy"],"sessions":s["common_days"],"net_return":s["total_net"],"max_drawdown":s["max_drawdown"],"down_mean":s["down"]["mean_net"]} for s in eligible],min_sessions=60,top_n=10)
    d["regime_leaders"]={
        k:sorted([{"strategy":s["strategy"],"mean_net":s["regimes"][k]["mean_net"],"days":s["regimes"][k]["trading_days"]} for s in eligible if s["regimes"][k]["trading_days"]>=10 and s["regimes"][k]["mean_net"] is not None],key=lambda r:(-r["mean_net"],r["strategy"]))[:5]
        for k in ("DOWN","FLAT","UP")}
    d["stock_stats"]=stock_stats(d["accounts"]);d["definitions"]=DEFINITIONS
    d["as_of"]=rad["session"];d["generated_utc"]=rad["generated_utc"]
    d["policy"]="Independent 100,000 TRY accounts; up to 3 stocks selected from the actual XTONY shortlist. Same rules/cost/risk as paper-v1. Cash days explicit; missing required bars block that account. Candle strategies require next close confirmation then following open. Unavailable setups and paused days excluded from paired comparisons. Regime thresholds +/-0.25% describe known signal-session market. All negative realized sessions count as down days. Weak strategies paused prospectively after two nonoverlapping 60-common-session reviews with sufficient active/down data and negative paired results; this is an operational heuristic, not statistical proof. No winner or auto-promotion. Correlated hypotheses, multiple testing, revised OHLC and proxy fills limit interpretation."
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp");temp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False));temp.replace(path)
    compact={k:d[k] for k in ("version","as_of","generated_utc","scoreboard","stability_shortlist","regime_leaders","policy")}
    compact["accounts_count"]=len(d["accounts"])
    compact["cohort_count"]=len(d["cohorts"])
    compact["stock_stats_count"]=len(d["stock_stats"])
    compact["latest_selection"]=d["cohorts"][-1]["strategies"] if d["cohorts"] else {}
    summary_path=path.parent/"league_summary.json"
    tmp=summary_path.with_suffix(".tmp");tmp.write_text(json.dumps(compact,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(summary_path)
    return d
