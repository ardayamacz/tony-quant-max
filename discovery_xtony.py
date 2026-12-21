"""XTONY discovery v1: exhaustive 1-3 indicator AND rules + fixed larger sample.
Full fresh universe calculation, separate forward experiment; no production changes."""
from market_rules import PRODUCTION, net_return
import hashlib,itertools,json,math,random
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from indicator_experiments import CATALOG,flags
from indicators_xtony import calculate
from lab_xtony import quote

VERSION="discovery-v1"
NAMES=tuple(CATALOG)
SAMPLE=4096
COST=PRODUCTION.side
WEIGHT=.10
MIN_COVERAGE=.90

def manifest(names=NAMES,sample=SAMPLE):
    n=len(names)
    rules=[c for k in (1,2,3) for c in itertools.combinations(range(n),k)]
    rng=random.Random(20261215)
    larger=set()
    target=min(sample,sum(math.comb(n,k) for k in range(4,min(8,n)+1)))
    while len(larger)<target:
        k=rng.randint(4,min(8,n))
        larger.add(tuple(sorted(rng.sample(range(n),k))))
    return rules+sorted(larger,key=lambda x:(len(x),x))

RULES=manifest()
def fingerprint():
    return hashlib.sha256(json.dumps([VERSION,NAMES,RULES],separators=(",",":")).encode()).hexdigest()

def select_top(rows,rules=RULES,names=NAMES):
    # One bit per ranked stock, one mask per indicator. Intersections test all rules.
    n=len(rows);masks=[0]*len(names)
    for i,row in enumerate(rows):
        v=int(row["positive"],16)
        while v:
            bit=v&-v;j=bit.bit_length()-1
            if j<len(masks):masks[j]|=1<<i
            v^=bit
    out=np.full((len(rules),3),n,dtype=np.int32)
    for i,rule in enumerate(rules):
        hits=(1<<n)-1
        for j in rule:
            hits&=masks[j]
            if not hits:break
        for slot in range(3):
            if not hits:break
            bit=hits&-hits;out[i,slot]=bit.bit_length()-1;hits^=bit
    return out

def freeze(db,core,rad,report):
    day=rad["session"];b=core.load(db,core.CFG["benchmark"]).loc[:day]
    q=report.get("quality",{})
    ok={r["symbol"] for r in report.get("fetch_log",[]) if r["status"]=="ok"}
    bad={r["symbol"] for r in report.get("audit",{}).get("reference_check",{}).get("rows",[]) if not r["match"]}
    requested=len(core.CFG["symbols"])
    fresh=q.get("fresh_fetch_equities",len(ok&set(core.CFG["symbols"])))
    if not q.get("benchmark_fresh") or not requested or fresh/requested<MIN_COVERAGE or len(b)<21 or b.index[-1]!=day:return None
    market=float(b.adj_close.iloc[-1]/b.adj_close.iloc[-2]-1)
    bm20=float(b.adj_close.iloc[-1]/b.adj_close.iloc[-21]-1)
    rows=[];calculated=0;unavailable={k:0 for k in NAMES};errors=[]
    for s in core.CFG["symbols"]:
        if s not in ok or s in bad:continue
        f=core.load(db,s).loc[:day].tail(280)
        if len(f)<21 or not f.index[-21:].equals(b.index[-21:]):continue
        try:
            d=calculate(f);votes=flags(d);calculated+=1
            for k,v in votes.items():
                if v is None:unavailable[k]+=1
            c=f.adj_close;daily=float(c.iloc[-1]/c.iloc[-2]-1);rel20=float(c.iloc[-1]/c.iloc[-21]-1-bm20)
            turnover=float((f.close*f.volume).iloc[-21:-1].median())
            if not all(math.isfinite(x) for x in (daily,rel20,turnover)):continue
            if daily<=0 or daily<=market or turnover<1e7 or f.volume.iloc[-1]<=0 or (c.pct_change().tail(60).abs()>.25).any():continue
            pos=sum(1<<i for i,k in enumerate(NAMES) if votes[k] is True)
            known=sum(1<<i for i,k in enumerate(NAMES) if votes[k] is not None)
            factor=float(f.adj_close.iloc[-1]/f.close.iloc[-1])
            if not math.isfinite(factor) or factor<=0:continue
            rows.append({"symbol":s,"positive":hex(pos),"known":hex(known),"daily_excess":daily-market,"relative20":rel20,"factor":factor})
        except Exception as e:errors.append({"symbol":s,"error":str(e)[:120]})
    if calculated/requested<.80:return None
    rows.sort(key=lambda r:(-r["daily_excess"],-r["relative20"],r["symbol"]))
    # Freeze after calculations; actual publication date controls entry, not historical bar date.
    published=datetime.now(ZoneInfo("UTC")).isoformat()
    return {"version":VERSION,"manifest":fingerprint(),"session":day,"published":published,"requested":requested,"fresh":fresh,"calculated":calculated,"pool":len(rows),"rows":rows,"unavailable":unavailable,"errors":errors}

def settle(snap,core,db,b,asof):
    published=datetime.fromisoformat(snap["published"]).astimezone(ZoneInfo("Europe/Istanbul")).date().isoformat()
    later=b.index[(b.index>max(published,snap["session"]))&(b.index<=asof)]
    if not len(later):return None
    day=str(later[0]);i=b.index.get_loc(day)
    bm=quote(b,day,index=True)
    if i<1 or bm is None:return None
    market=float(b.adj_close.iloc[i]/b.adj_close.iloc[i-1]-1)
    returns=[]
    for row in snap["rows"]:
        q=quote(core.load(db,row["symbol"]),day)
        if q is None or q["high"]==q["low"] or abs(q["adj_close"]/q["close"]/row["factor"]-1)>.001:
            returns.append(None);continue
        ret=net_return(q["open"],q["close"],COST)
        returns.append(float(ret) if math.isfinite(ret) else None)
    # The first outcome is frozen, including explicitly unavailable symbols.
    return {"day":day,"market_return":market,"returns":returns,"benchmark_open_close":bm["close"]/bm["open"]-1}

def session_returns(snap,result,rules=RULES):
    picks=select_top(snap["rows"],rules)
    n=len(snap["rows"])
    rr=np.array([np.nan if x is None else x for x in result["returns"]]+[0.],dtype=float)
    values=rr[picks];active=(picks<n).any(axis=1)
    net=values.sum(axis=1)*WEIGHT
    # Baseline uses same ranking, exposure and costs, but no indicator requirement.
    base=float(rr[:min(3,n)].sum()*WEIGHT)
    return net,active,base

def stats(sessions,rules=RULES):
    n=len(rules);obs=np.zeros(n,dtype=np.int32);active=obs.copy();down=obs.copy();down_active=obs.copy();down_hit=obs.copy();common=obs.copy();common_down=obs.copy()
    total=np.ones(n);sum_net=np.zeros(n);sum_down=np.zeros(n);paired=np.zeros(n);paired_down=np.zeros(n)
    for snap,o in sessions:
        v,a,base=session_returns(snap,o,rules);valid=np.isfinite(v);isdown=o["market_return"]<0
        obs+=valid;active+=valid&a;sum_net+=np.where(valid,v,0);total*=1+np.where(valid,v,0)
        if math.isfinite(base):
            common+=valid;paired+=np.where(valid,v-base,0)
        if isdown:
            down+=valid;down_active+=valid&a;down_hit+=valid&(v>0);sum_down+=np.where(valid,v,0)
            if math.isfinite(base):
                common_down+=valid;paired_down+=np.where(valid,v-base,0)
    return dict(obs=obs,active=active,down=down,down_active=down_active,down_hit=down_hit,common=common,common_down=common_down,total=total,sum_net=sum_net,sum_down=sum_down,paired=paired,paired_down=paired_down)

def row(i,s,rules=RULES):
    def avg(k,n):return float(s[k][i]/s[n][i]) if s[n][i] else None
    return {"id":int(i),"indicators":[NAMES[j] for j in rules[i]],"observed":int(s["obs"][i]),"active":int(s["active"][i]),"down":int(s["down"][i]),"down_active":int(s["down_active"][i]),"common":int(s["common"][i]),"common_down":int(s["common_down"][i]),"mean_net":avg("sum_net","obs"),"down_mean":avg("sum_down","down"),"down_positive_rate":avg("down_hit","down"),"paired_down_difference":avg("paired_down","common_down"),"paired_difference":avg("paired","common"),"observed_only_compounded":float(s["total"][i]-1)}

def eligible(s):
    return (s["common"]>=60)&(s["common_down"]>=20)&(s["active"]>=20)&(s["down_active"]>=10)&(s["sum_down"]>0)&(s["paired_down"]>0)

def ranked(s,mask,limit=30):
    ids=np.flatnonzero(mask)
    score=np.divide(s["paired_down"],s["common_down"],out=np.full(len(s["obs"]),-np.inf),where=s["common_down"]>0)
    return sorted(ids.tolist(),key=lambda i:(-score[i],-s["down_hit"][i]/max(1,s["down"][i]),i))[:limit]

def adaptive_rules(ids,round_no,limit=256):
    # New hypotheses formed only from previously observed leaders, then tested prospectively.
    parents=[RULES[i] for i in ids]
    known=set(RULES);new=set()
    for a,b in itertools.combinations(parents,2):
        c=tuple(sorted(set(a)|set(b)))
        if 4<=len(c)<=8 and c not in known:new.add(c)
    rng=random.Random(20261215+round_no)
    for _ in range(4096):
        if len(new)>=limit or not parents:break
        a=rng.choice(parents);pool=sorted(set(range(len(NAMES)))-set(a))
        if len(a)>=8:continue
        c=tuple(sorted(set(a)|set(rng.sample(pool,min(len(pool),rng.randint(max(1,4-len(a)),min(3,8-len(a))))))))
        if 4<=len(c)<=8 and c not in known:new.add(c)
    return sorted(new,key=lambda r:(len(r),r))[:limit]

def validation_rounds(root,sessions,top,day):
    path=root/"validation_rounds.json"
    rounds=json.loads(path.read_text()) if path.exists() else []
    if rounds and rounds[-1]["manifest"]!=fingerprint():raise ValueError("Validation manifest changed")
    def register():
        no=len(rounds)+1
        parents=top[:20]
        combos=[list(RULES[i]) for i in parents]+[list(x) for x in adaptive_rules(parents,no)]
        return {"round":no,"manifest":fingerprint(),"registered_utc":datetime.now(ZoneInfo("UTC")).isoformat(),"registered_session":day,"parent_ids":parents,"rules":combos,"status":"FORWARD_VALIDATION"}
    if not rounds and top:rounds.append(register())
    if rounds and rounds[-1]["status"]=="COMPLETE" and top and rounds[-1]["completed_session"]<day:rounds.append(register())
    if not rounds:return None
    v=rounds[-1]
    if v["status"]!="COMPLETE":
        cutoff=max(v["registered_session"],datetime.fromisoformat(v["registered_utc"]).astimezone(ZoneInfo("Europe/Istanbul")).date().isoformat())
        future=[(a,o) for a,o in sessions if a["session"]>cutoff and o["day"]>cutoff]
        rs=[tuple(x) for x in v["rules"]];vs=stats(future,rs)
        v["observed_sessions"]=len(future);v["down_sessions"]=sum(o["market_return"]<0 for _,o in future)
        mask=eligible(vs)
        order=ranked(vs,mask,30)
        v["results"]=[row(i,vs,rs) for i in order]
        v["eligible_count"]=int(mask.sum())
        v["sample_results"]=[row(i,vs,rs) for i in range(min(len(v["parent_ids"]),len(rs)))]
        if v["observed_sessions"]>=60 and v["down_sessions"]>=20:
            v["status"]="COMPLETE";v["completed_session"]=day
    save(path,rounds)
    return {k:v[k] for k in ("round","registered_session","registered_utc","status","observed_sessions","down_sessions","eligible_count","results","sample_results") if k in v}|{"rules_count":len(v["rules"]),"adaptive_count":len(v["rules"])-len(v["parent_ids"]),"rounds":len(rounds),"note":"Finalists and new combinations are frozen before future testing. Rounds do not reuse previous validation sessions for their own evaluation. Selection remains exploratory; no automatic promotion."}

def save(path,value):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(value,ensure_ascii=False,separators=(",",":"),allow_nan=False),encoding="utf-8");tmp.replace(path)

def update(db,core,rad,report,root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if rad.get("status") not in ("CANDIDATES","NO_QUALIFYING_CANDIDATES"):return None
    day=rad["session"];path=root/("signal-"+day+".json")
    if not path.exists():
        snap=freeze(db,core,rad,report)
        if snap is None:return None
        save(path,snap)
    snapshots=[json.loads(p.read_text()) for p in sorted(root.glob("signal-*.json"))]
    b=core.load(db,core.CFG["benchmark"]).loc[:day];sessions=[];used=set()
    for snap in snapshots:
        if snap["manifest"]!=fingerprint():raise ValueError("Discovery manifest changed; new version required")
        op=root/("outcome-"+snap["session"]+".json")
        o=json.loads(op.read_text()) if op.exists() else settle(snap,core,db,b,day)
        if o is None:continue
        if not op.exists():save(op,o)
        if o["day"] not in used:sessions.append((snap,o));used.add(o["day"])
    s=stats(sessions);ready=eligible(s)
    # A daily exploratory ranking is not the future validation ranking.
    top=ranked(s,ready)
    validation=validation_rounds(root,sessions,top,day)
    latest=snapshots[-1]
    out={"version":VERSION,"manifest":fingerprint(),"as_of":day,"rules_count":len(RULES),"counts":{str(k):sum(len(c)==k for c in RULES) for k in range(1,9)},
        "frozen_sessions":len(snapshots),"settled_sessions":len(sessions),"down_sessions":sum(o["market_return"]<0 for _,o in sessions),
        "latest_coverage":{k:latest[k] for k in ("requested","fresh","calculated","pool","unavailable","errors")},
        "eligible_count":int(ready.sum()),"exploratory_leaders":[row(i,s) for i in top],"validation":validation,
        "method":"All 1/2/3 distinct indicator AND combinations, plus fixed seeded sample of 4096 combinations of size 4-8, plus prospective adaptive rounds. Requires at least 90% fresh and 80% indicator-calculated coverage. Each indicator is a fixed hypothesis, not all parameters/operators. Calculated across fresh aligned symbols; selection pool requires positive daily relative/absolute return, liquidity and no extreme adjusted move. Top 3 by daily excess then 20-session relative return, 10% per stock, remaining cash, next completed session open-close proxy, 10 bps each side, no stops. Baseline same pool without indicator filter. Missing selected bars invalidate rule-day; no selection is cash. Compounding only observed days is not comparable when missingness differs. No winner before 60 common/20 common negative sessions and activity thresholds; finalists frozen for future validation. Multiple testing, correlated signals and revised data remain limitations. No real orders or production changes."}
    save(root.parent/"discovery_summary.json",out)
    return out
