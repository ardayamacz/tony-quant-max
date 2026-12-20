"""Experimental continuation model on historical XTONY-eligible observations.
No historical membership, revised prices, no independent untouched holdout.
Never changes production ranking or sends orders."""
import numpy as np
import pandas as pd
import math

FEATURES=["daily_excess","relative_20","down_hit","down_excess","rvol","momentum_5","vol20"]
WEIGHTS={"daily_excess":.25,"relative_20":.25,"down_hit":.25,"down_excess":.15,"rvol":.10}
from market_rules import tradable_paths,net_return
from score_xtony import aligned_benchmark, eligible

def feature_panel(f,b,sym):
    # Keep benchmark calendar; gaps make affected rolling windows unavailable.
    b=aligned_benchmark(b)
    x=f.reindex(b.index);c=x.adj_close;bc=b.adj_close
    r=c.pct_change(fill_method=None);br=bc.pct_change(fill_method=None)
    down=(br<0).astype(float)
    dn=down.shift(1).rolling(60).sum()
    hit=((r>0).astype(float)*down).shift(1).rolling(60).sum()/dn.replace(0,np.nan)
    ex=((r-br)*down).shift(1).rolling(60).sum()/dn.replace(0,np.nan)
    p=pd.DataFrame({"daily_excess":r-br,"relative_20":c.pct_change(20,fill_method=None)-bc.pct_change(20,fill_method=None),"down_hit":hit,"down_excess":ex,"rvol":x.volume/x.volume.shift(1).rolling(20).mean(),"momentum_5":c.pct_change(5,fill_method=None),"vol20":r.rolling(20).std(),"daily":r,"market":br})
    turnover=(x.close*x.volume).shift(1).rolling(20).median()
    good=eligible(x,b,r,dn,p.daily_excess,p.relative_20,hit,ex,turnover,p.rvol)
    bo=b.open*b.adj_close/b.close
    paths=tradable_paths(x,(1,5))
    valid_index=(np.isfinite(bo)&(bo>0)&np.isfinite(bc)&(bc>0)&(b.close>0))
    for n in (1,5):
        good_future=paths[n] & valid_index.rolling(n).sum().eq(n).shift(-n,fill_value=False)
        net=net_return(x.open.shift(-1),x.close.shift(-n))
        p[f"net{n}"]=net.where(good_future)
        p[f"target{n}"]=p[f"net{n}"]-(bc.shift(-n)/bo.shift(-1)-1)
    p=p.replace([np.inf,-np.inf],np.nan)
    p=p.loc[good].dropna(subset=FEATURES)
    p["day"]=p.index;p["symbol"]=sym
    return p

def train_predict(train,test,target,alpha=100.):
    x=train[FEATURES].to_numpy();y=train[target].to_numpy();z=test[FEATURES].to_numpy()
    mu=x.mean(0);sd=x.std(0);sd=np.where(sd>1e-10,sd,1)
    x=np.clip((x-mu)/sd,-8,8);z=np.clip((z-mu)/sd,-8,8)
    avg=y.mean();coef=np.linalg.solve(x.T@x+alpha*np.eye(x.shape[1]),x.T@(y-avg))
    return avg+z@coef

ALPHAS=(10.,100.,500.)
def select_alpha(train,train_days,horizon,target):
    # Inner validation uses last 20 completed training dates; purge labels across boundary.
    if len(train_days)<65:return 100.
    inner=train[train.day.isin(train_days[:-20-horizon])]
    validation=train[train.day.isin(train_days[-20:])]
    if len(inner)<100 or validation.day.nunique()<5:return 100.
    losses=[]
    for alpha in ALPHAS:
        pred=train_predict(inner,validation,target,alpha)
        losses.append((float(np.abs(pred-validation[target].to_numpy()).mean()),alpha))
    return min(losses,key=lambda a:(a[0],a[1]))[1]

def evaluate(panel,calendar,horizon,current,optimize=False):
    target=f"target{horizon}";net=f"net{horizon}"
    days=[d for d in calendar if d<=current]
    rows=[];folds=[]
    if len(days)!=len(set(days)) or days!=sorted(days):
        raise ValueError("ambiguous evaluation calendar")
    if panel.empty or current not in days:
        return {"status":"INSUFFICIENT_DATA","folds":[]}
    p=panel[panel.day.isin(days)].copy()
    if p.duplicated(["day","symbol"]).any():
        raise ValueError("duplicate observation")
    p["base_score"]=sum(p.groupby("day")[k].rank(pct=True)*w for k,w in WEIGHTS.items())
    p["base_score"]=(100*p["base_score"]).map(lambda x:round(float(x),2))
    labeled=p[p.day.isin(days[:-horizon])].dropna(subset=[target,net])
    # Entire sessions, embargo future label exit; fixed hyperparameter; no test optimization.
    for i in range(125,len(days)-horizon-19,20):
        train=labeled[labeled.day.isin(days[:i-horizon])]
        test=p[p.day.isin(days[i:i+20])].copy()
        if len(train)<100 or test.day.nunique()<5:continue
        alpha=select_alpha(train,days[:i-horizon],horizon,target) if optimize else 100.
        test["pred"]=train_predict(train,test,target,alpha)
        daily=[]
        for day,g in test.groupby("day"):
            a=g.sort_values(["pred","symbol"],ascending=[False,True]).head(5)
            b=g.sort_values(["base_score","daily_excess","symbol"],ascending=[False,False,True]).head(5)
            # Never let tomorrow's missing result promote the sixth-ranked name.
            if a[[net,target]].isna().any().any() or b[[net,target]].isna().any().any():continue
            daily.append({"day":day,"model":float(a[net].mean()),"baseline":float(b[net].mean()),"model_excess":float(a[target].mean()),"baseline_excess":float(b[target].mean()),"market_down":bool(g.market.iloc[0]<0)})
        if not daily:continue
        test=test.dropna(subset=[target,net])
        rows.extend(daily)
        folds.append({"alpha":alpha,"train_end":days[i-horizon-1],"test_start":days[i],"test_end":days[i+19],"train_rows":len(train),"test_rows":len(test),"days":len(daily),"model_mae":float(np.abs(test.pred-test[target]).mean()),"zero_mae":float(np.abs(test[target]).mean()),"mean_model":float(np.mean([r["model"] for r in daily])),"mean_baseline":float(np.mean([r["baseline"] for r in daily]))})
    if not rows:return {"status":"INSUFFICIENT_DATA","folds":folds}
    model_mean=float(np.mean([x["model"] for x in rows]));base_mean=float(np.mean([x["baseline"] for x in rows]))
    mae=float(np.average([x["model_mae"] for x in folds],weights=[x["test_rows"] for x in folds]));zero=float(np.average([x["zero_mae"] for x in folds],weights=[x["test_rows"] for x in folds]))
    # Descriptive guard only, not a statistically validated acceptance gate.
    passed=len(folds)>=3 and len(rows)>=60 and model_mean>base_mean and mae<zero and sum(x["mean_model"]>x["mean_baseline"] for x in folds)>len(folds)/2
    out={"status":"EXPLORATORY_GUARD_PASSED" if passed else "NOT_BETTER_OR_INSUFFICIENT","folds":folds,"test_days":len(rows),"mean_model_net":model_mean,"mean_baseline_net":base_mean,"mean_model_excess":float(np.mean([x["model_excess"] for x in rows])),"mae":mae,"zero_mae":zero,"estimates":{}}
    # Fit after evaluation only, never include labels whose end is after current session.
    train=labeled[labeled.day.isin(days[:-horizon])]
    pred_rows=p[(p.day==current)]
    if passed and len(train)>=100 and len(pred_rows):
        alpha=select_alpha(train,days[:-horizon],horizon,target) if optimize else 100.
        preds=train_predict(train,pred_rows,target,alpha)
        out["estimates"]={s:float(v) for s,v in zip(pred_rows.symbol,preds) if math.isfinite(v)}
    return out

def run(db,core,rad):
    out={"status":"NO_FRESH_DATA","horizons":{},"method":"Fixed ridge, causal features, purged expanding chronological folds; compares top five by model to top five by original XTONY score among available historical candidates. Current universe/revised data bias; both top-five baskets selected before checking labels, incomplete pairs excluded; overlapping 5-day cohorts; not validated forecasts. No production ranking change. A separate nested optimization chooses alpha from 10/100/500 on purged inner training validation; outer folds remain untouched."}
    if rad.get("status") not in ("CANDIDATES","NO_QUALIFYING_CANDIDATES"):return out
    b=aligned_benchmark(core.load(db,core.CFG["benchmark"]).loc[:rad["session"]].tail(300))
    if len(b)<160:return out
    parts=[]
    for s in core.CFG["symbols"]:
        f=core.load(db,s).loc[:rad["session"]]
        if len(f)>=62:
            p=feature_panel(f,b,s)
            if not p.empty:parts.append(p)
    if not parts:return out
    panel=pd.concat(parts,ignore_index=True);out["status"]="EXPLORATORY";out["rows"]=len(panel)
    for n in (1,5):
        r=evaluate(panel,b.index,n,rad["session"])
        eligible={x["symbol"] for x in rad["candidates"]}
        r["estimates"]={s:v for s,v in r.get("estimates",{}).items() if s in eligible}
        out["horizons"][str(n)]=r
        opt=evaluate(panel,b.index,n,rad["session"],optimize=True)
        opt.pop("estimates",None)
        out.setdefault("optimization",{})[str(n)]=opt
    return out
