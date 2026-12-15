"""XTONY scoring challenger. Absolute 0–100 quality, not probability.
Historical comparisons use current universe/revised data, next-session execution proxies.
Never replaces production or rewrites archived signals."""
import math,json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from xtony import WEIGHTS as OLD_WEIGHTS

VERSION="score-v1"
HORIZONS=(1,3,5,10)
WEIGHTS={
"BALANCED":{"resilience":.30,"relative":.20,"trend":.15,"risk":.15,"liquidity":.10,"volume":.10},
"DEFENSIVE":{"resilience":.40,"relative":.15,"trend":.10,"risk":.25,"liquidity":.05,"volume":.05},
"MOMENTUM":{"resilience":.20,"relative":.30,"trend":.25,"risk":.10,"liquidity":.05,"volume":.10},
"FLOW":{"resilience":.25,"relative":.15,"trend":.15,"risk":.10,"liquidity":.15,"volume":.20}}
PERIODS=(10,20,50,100)
RSI_PERIODS=(7,14,21)
ATR_PERIODS=(7,14,21)
EXITS=((0.,0.),(1.,2.),(1.5,3.),(2.,3.),(2.,4.))
COST=.001
def clip(x):return x.clip(0,1)
def rsi(c,n):
    delta=c.diff();g=delta.clip(lower=0).ewm(alpha=1/n,adjust=False,min_periods=n).mean()
    l=(-delta.clip(upper=0)).ewm(alpha=1/n,adjust=False,min_periods=n).mean()
    return (100-100/(1+g/l)).mask((l==0)&(g==0),50)
def panel(f,b,symbol):
    x=f.reindex(b.index);c=x.adj_close;bc=b.adj_close
    r=c.pct_change(fill_method=None);br=bc.pct_change(fill_method=None);down=(br<0).astype(float)
    dn=down.shift(1).rolling(60).sum();valid=r.notna().shift(1).rolling(60).sum()==60
    hit=((r>0).astype(float)*down).shift(1).rolling(60).sum()/dn.replace(0,np.nan)
    ex=((r-br)*down).shift(1).rolling(60).sum()/dn.replace(0,np.nan)
    turn=(x.close*x.volume).shift(1).rolling(20).median()
    rv=x.volume/x.volume.shift(1).rolling(20).mean()
    rel20=c.pct_change(20,fill_method=None)-bc.pct_change(20,fill_method=None)
    daily=r-br;factor=c/x.close;ao=x.open*factor;ah=x.high*factor;al=x.low*factor
    sd=r.rolling(20).std();var=br.rolling(60).var();beta=r.rolling(60).cov(br)/var.replace(0,np.nan)
    tr=pd.concat([ah-al,(ah-c.shift()).abs(),(al-c.shift()).abs()],axis=1).max(axis=1,skipna=False)
    atr=tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean()/c
    # Shrink noisy hit rates toward a neutral prior, and penalize high beta/volatility.
    adjusted_hit=(hit*dn+10)/(dn+20)
    p=pd.DataFrame({"daily_excess":daily,"relative_20":rel20,"down_hit_rate":hit,"down_excess":ex,"volume_ratio":rv,
       "resilience":100*(.65*clip((adjusted_hit-.25)/.50)+.35*clip(ex/.025)),
       "relative":100*(.35*clip(daily/.04)+.65*clip(rel20/.20)),
       "trend":100*(.5*clip((c/c.rolling(20).mean()-1+.04)/.12)+.5*clip((c/c.rolling(50).mean()-1+.04)/.20)),
       "risk":100*(.5*clip((.07-sd)/.055)+.5*clip((1.6-beta)/1.6)),
       "liquidity":100*clip(np.log10(turn.clip(lower=1)/1e7)/2),
       "volume":100*clip((rv-.5)/1.5),
       "beta":beta,"atr":atr,"market":br,"daily":r,"close":x.close,"turnover":turn,"factor":factor})
    # Ranking candidates all satisfy the same incumbent gates; no top-15 truncation before scoring.
    good=valid&(dn>=10)&(r>0)&(daily>0)&(rel20>0)&(hit>=.45)&(ex>0)&(turn>=1e7)&(x.volume>0)&(r.abs().rolling(61).max()<=.25)
    for n in PERIODS:p[f"ma{n}"]=c/c.rolling(n).mean()-1
    for n in RSI_PERIODS:p[f"rsi{n}"]=rsi(c,n)
    for n in ATR_PERIODS:p[f"atr{n}"]=tr.ewm(alpha=1/n,adjust=False,min_periods=n).mean()/c
    # Known signal date features; labels are separate. Use raw price paths only if adjustment unchanged.
    for n in HORIZONS:
        valid_path=pd.Series(True,index=x.index)
        for k in range(1,n+1):
            valid_path &= (x.volume.shift(-k)>0)&(x.high.shift(-k)>x.low.shift(-k))&(x.low.shift(-k)>0)&(x.low.shift(-k)<=x.open.shift(-k))&(x.open.shift(-k)<=x.high.shift(-k))&(x.low.shift(-k)<=x.close.shift(-k))&(x.close.shift(-k)<=x.high.shift(-k))&((factor.shift(-k)/factor-1).abs()<=.001)
        p[f"net{n}"]=(x.close.shift(-n)*(1-COST)/(x.open.shift(-1)*(1+COST))-1).where(valid_path)
    p["execution_down"]=br.shift(-1)<0
    p["execution_market"]=br.shift(-1)
    # Fixed 1-day ATR stops/targets. Both hit -> stop first; daily bars cannot verify fills.
    op=x.open.shift(-1);hi=x.high.shift(-1);lo=x.low.shift(-1);end=x.close.shift(-1)
    for n in ATR_PERIODS:
        for stop,take in EXITS[1:]:
            low=op*(1-stop*p[f"atr{n}"]);high=op*(1+take*p[f"atr{n}"])
            px=end.where(hi<high,high).where(lo>low,low)
            p[exit_name(n,stop,take)]=(px*(1-COST)/(op*(1+COST))-1).where(p.net1.notna()&(low>0)&(p[f"atr{n}"]>0))
    p=p.replace([np.inf,-np.inf],np.nan).loc[good].copy()
    p["symbol"]=symbol;p["day"]=p.index
    return p
def exit_name(n,s,t):return f"atr{n}_stop{s:g}_take{t:g}"
def add_scores(p):
    p=p.copy()
    p["BASE"]=sum(p.groupby("day")[k].rank(pct=True,method="average")*w*100 for k,w in OLD_WEIGHTS.items())
    for key,w in WEIGHTS.items():
        # Require every component; unavailable risk/history cannot silently inflate rank.
        p[key]=sum(p[k]*v for k,v in w.items())
    # Fixed individual parameter experiments; no use of future outcome in score.
    for n in PERIODS:
        p[f"MA{n}"]=p.BALANCED.where(p[f"ma{n}"]>0)
    for n in RSI_PERIODS:p[f"RSI{n}"]=p.BALANCED.where(p[f"rsi{n}"].between(50,70,inclusive="neither"))
    p["REGIME"]=p.BALANCED
    p.loc[p.market<-.0025,"REGIME"]=p.DEFENSIVE
    p.loc[p.market>.0025,"REGIME"]=p.MOMENTUM
    return p
def specs():
    variants=["BASE",*WEIGHTS,"REGIME",*[f"MA{n}" for n in PERIODS],*[f"RSI{n}" for n in RSI_PERIODS]]
    return [(v,n,f"net{n}") for v in variants for n in HORIZONS]+[("BALANCED",1,exit_name(n,s,t)) for n in ATR_PERIODS for s,t in EXITS[1:]]
SPECS=specs()
def key(spec):return "/".join(map(str,spec))
def outcomes(p,calendar):
    # Pick from full signal-date pool BEFORE examining outcome. A missing selected bar invalidates cohort.
    result={key(s):{} for s in SPECS}
    groups={str(day):g for day,g in p.groupby("day")}
    for day,g in groups.items():
        market=float(g.market.iloc[0]);exec_market=float(g.execution_market.iloc[0])
        if not math.isfinite(exec_market):continue
        for spec in SPECS:
            v,n,label=spec
            if v!="BASE" and g[v].notna().sum()==0 and g.BALANCED.notna().sum()==0:continue
            # Missing feature is not a negative outcome. If a rule's universe has no defined value, no test.
            if v.startswith("MA") and not g["ma"+v[2:]].notna().any():continue
            if v.startswith("RSI") and not g["rsi"+v[3:]].notna().any():continue
            picks=g[g[v].notna()].sort_values([v,"daily_excess","symbol"],ascending=[False,False,True]).head(3)
            if picks[label].isna().any():continue
            result[key(spec)][day]={"net":float(picks[label].sum()*.10),"active":bool(len(picks)),"down":exec_market<0,"setup_regime":"DOWN" if market<-.0025 else "UP" if market>.0025 else "FLAT"}
    return result
def metric(pairs):
    if not pairs:return {"common":0,"down":0,"active":0,"mean":None,"down_mean":None,"down_hit":None,"diff":None,"down_diff":None}
    a=np.array([x["net"] for x,y in pairs]);b=np.array([y["net"] for x,y in pairs]);d=np.array([x["down"] for x,y in pairs])
    return {"common":len(a),"down":int(d.sum()),"active":sum(x["active"] for x,y in pairs),"mean":float(a.mean()),"down_mean":float(a[d].mean()) if d.any() else None,"down_hit":float((a[d]>0).mean()) if d.any() else None,"diff":float((a-b).mean()),"down_diff":float((a[d]-b[d]).mean()) if d.any() else None}
def compare(results,spec,days):
    v,n,label=spec;a=results[key(spec)];b=results[key(("BASE",n,f"net{n}"))]
    return [(a[d],b[d]) for d in days if d in a and d in b]
def research(p,calendar):
    days=list(calendar);results=outcomes(p,days)
    full=[dict(metric(compare(results,s,days[:-s[1]])),rule=key(s),horizon=s[1]) for s in SPECS]
    folds=[];pooled=[]
    # Separate comparison per holding horizon; nested selection among rule/exit variants on prior days.
    for h in HORIZONS:
        for i in range(125,len(days)-h-19,20):
            train=days[:i-h];test=days[i:i+20]
            choices=[]
            for s in SPECS:
                if s[1]!=h:continue
                m=metric(compare(results,s,train))
                if m["common"]>=40 and m["down"]>=12 and m["active"]>=15 and m["down_diff"] is not None:
                    choices.append((m["down_diff"],m["down_hit"],m["diff"],key(s),s))
            if not choices:continue
            chosen=max(choices,key=lambda x:x[:4])[-1]
            pairs=compare(results,chosen,test);m=metric(pairs)
            folds.append(dict(m,rule=key(chosen),horizon=h,train_end=train[-1],test_start=test[0],test_end=test[-1]))
            pooled.extend((h,x,y) for x,y in pairs)
    return {"variants":len(SPECS),"historical":full,"outer_folds":folds,"outer_summary":{str(h):metric([(x,y) for n,x,y in pooled if n==h]) for h in HORIZONS},"note":"Exploratory current-universe revised history; selection before labels; train/test separated by holding horizon; same-date same-horizon baseline, next first-session direction defines down regime. 3/5/10 cohorts overlap; 30% hypothetical gross exposure, not continuous portfolio. No promotion."}
def live_snapshot(p,day,valid_symbols):
    x=p[(p.day==day)&p.symbol.isin(valid_symbols)].copy()
    out={}
    for k in ("BASE",*WEIGHTS,"REGIME"):
        y=x[x[k].notna()].sort_values([k,"daily_excess","symbol"],ascending=[False,False,True]).head(15)
        out[k]=[{"symbol":r["symbol"],"score":round(float(r[k]),2),"components":{c:round(float(r[c]),2) if pd.notna(r[c]) else None for c in WEIGHTS["BALANCED"]},"close":float(r["close"]),"factor":float(r["factor"])} for _,r in y.iterrows()]
    return out
def forward(root,db,core,b,day):
    from lab_xtony import quote
    snapshots=[json.loads(p.read_text()) for p in sorted(root.glob("score-*.json"))]
    records=[];seen=set()
    for snap in snapshots:
        op=root/("result-"+snap["session"]+".json")
        if op.exists():o=json.loads(op.read_text())
        else:
            pub=datetime.fromisoformat(snap["published"]).astimezone(ZoneInfo("Europe/Istanbul")).date().isoformat()
            future=b.index[(b.index>max(pub,snap["session"]))&(b.index<=day)]
            if not len(future):continue
            execution=str(future[0]);i=b.index.get_loc(execution)
            if i<1 or quote(b,execution) is None:continue
            returns={};market=float(b.adj_close.iloc[i]/b.adj_close.iloc[i-1]-1)
            if not math.isfinite(market):continue
            for name,rows in snap["rankings"].items():
                values=[]
                for r in rows[:3]:
                    f=core.load(db,r["symbol"]);q=quote(f,execution)
                    prior=quote(f,snap["session"])
                    if q is None or prior is None or q["high"]==q["low"] or abs((q["adj_close"]/q["close"])/r.get("factor",prior["adj_close"]/prior["close"])-1)>.001:
                        values=None;break
                    values.append(q["close"]*(1-COST)/(q["open"]*(1+COST))-1)
                returns[name]=None if values is None else {"net":float(sum(values)*.10),"active":bool(values),"down":market<0}
            o={"day":execution,"returns":returns,"market":market,"macro_context":snap.get("macro_context",{})}
            save(op,o)
        if o["day"] not in seen:records.append(o);seen.add(o["day"])
    scores={}
    for name in ("BASE",*WEIGHTS,"REGIME","MACRO"):
        pairs=[(r["returns"][name],r["returns"]["BASE"]) for r in records if r["returns"].get(name) is not None and r["returns"].get("BASE") is not None]
        scores[name]=metric(pairs)
    return {"frozen":len(snapshots),"observed":len(records),"scores":scores,"note":"Actual frozen selections, 1-day next-open close proxy, 30% maximum exposure. Not historical simulation. No automatic promotion."}

def save(path,value):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(",",":")),encoding="utf-8");tmp.replace(path)
def run(db,core,rad,report,root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if rad.get("status") not in ("CANDIDATES","NO_QUALIFYING_CANDIDATES"):return None
    day=rad["session"];b=core.load(db,core.CFG["benchmark"]).loc[:day].tail(320)
    ok={r["symbol"] for r in report["fetch_log"] if r["status"]=="ok"};bad={r["symbol"] for r in report.get("audit",{}).get("reference_check",{}).get("rows",[]) if not r["match"]}
    parts=[];errors=[]
    for s in core.CFG["symbols"]:
        if s not in ok or s in bad:continue
        try:
            f=core.load(db,s).loc[:day]
            if len(f)>=62:
                x=panel(f,b,s)
                if not x.empty:parts.append(x)
        except Exception as e:errors.append({"symbol":s,"error":str(e)[:100]})
    if not parts:return None
    p=add_scores(pd.concat(parts,ignore_index=True))
    live=live_snapshot(p,day,ok-bad)
    macro=read_macro(core,day)
    live["MACRO"]=live[macro["variant"]]
    snapshot=root/("score-"+day+".json")
    if not snapshot.exists():
        save(snapshot,{"session":day,"published":datetime.now(ZoneInfo("UTC")).isoformat(),"version":VERSION,"rankings":live,"macro_context":macro})
    # Historical research once per session, never overwrites earlier frozen forward selections.
    hist=research(p,b.index)
    today=p[(p.day==day)&p.symbol.isin(ok-bad)]
    quality_by_symbol={r["symbol"]:round(float(r["BALANCED"]),2) for _,r in today.iterrows() if pd.notna(r["BALANCED"])}
    fw=forward(root,db,core,core.load(db,core.CFG["benchmark"]).loc[:day],day)
    result={"version":VERSION,"session":day,"generated_utc":datetime.now(ZoneInfo("UTC")).isoformat(),"weights":WEIGHTS,"current":live,"quality_by_symbol":quality_by_symbol,"history":hist,"forward":fw,"coverage":{"symbols_with_historical_candidates":len(parts),"eligible_today":int((p.day==day).sum()),"errors":errors},"production_changed":False,"macro_context":read_macro(core,day)}
    save(root.parent/"score_research.json",result)
    return result
def read_macro(core,day):
    path=Path(core.ROOT)/"output"/"market"/"report.json"
    try:
        m=json.loads(path.read_text()).get("macro",{})
        observations=[x for x in m.get("observations",[]) if x.get("day","9999")<=day]
        # Fixed prospective VIX-only risk overlay; no retrospectively revised macro training.
        v=next((x for x in observations if x.get("series")=="VIXCLS" and isinstance(x.get("value"),(int,float)) and 0<=x.get("age_days",999)<=4),None)
        variant="DEFENSIVE" if v and v["value"]>=25 else "MOMENTUM" if v and v["value"]<=15 else "BALANCED"
        return {"source_report_generated":m.get("generated_utc"),"observations":observations,"variant":variant,"vix":v,"note":"Fixed forward-only VIX overlay: >=25 defensive, <=15 momentum, else balanced; missing/stale fallback balanced. Not used in retrospective tests or production. Provider revisions possible."}
    except (OSError,ValueError):return {"observations":[],"variant":"BALANCED","note":"Macro data unavailable; balanced fallback"}
