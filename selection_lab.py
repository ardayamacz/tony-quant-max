"""Fixed, research-only next-session trials. No order or production-score API."""
from market_rules import PRODUCTION
from datetime import date
from hashlib import sha256
import json
import math

import numpy as np
import pandas as pd

from market_rules import next_session

VERSION = "selection-v1"
COMP = ["resilience", "relative", "trend", "risk", "liquidity", "volume"]
KNOWN = ["day","symbol","BASE","daily_excess","market",*COMP]
FEATURES = [*COMP, "BASE", "index", "risk_in_red", "trend_in_green"]
TRIALS = ["BASE", "CONTEXT", "ADAPT", "TAIL", "SELECTIVE"]
WINDOW = 180
MIN_DAYS = 90


def digest(data):
    return sha256(json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True,
                             separators=(",",":")).encode()).hexdigest()


def candidates(panel):
    """Same display cap and tie policy as the closing radar. No outcome column is read."""
    if not panel.index.is_unique:
        raise ValueError("nonunique alignment index")
    pool = panel[KNOWN].copy()
    if pool.duplicated(["day","symbol"]).any():
        raise ValueError("duplicate symbol/session")
    if not np.isfinite(pool[KNOWN[2:]].to_numpy(dtype=float)).all():
        raise ValueError("invalid feature")
    if (pool.groupby("day").market.nunique()>1).any():
        raise ValueError("inconsistent market close")
    pool[COMP] = pool[COMP].apply(lambda col:col.map(lambda val:round(float(val),2)))
    return pool.sort_values(["day","BASE","daily_excess","symbol"],ascending=[True,False,False,True]
                            ).groupby("day",sort=False).head(15)


def matrix(x):
    vals = x[COMP+["BASE"]].to_numpy(dtype=float)/100
    idx = np.clip(x.market.to_numpy(dtype=float)/.03,-1.,1.)
    return np.column_stack([vals,idx,vals[:,3]*(idx<0),vals[:,2]*(idx>0)])


def sigmoid(a):
    return 1/(1+np.exp(-np.clip(a,-30,30)))


def fit_binary(x,y):
    # Standardized logistic regression with fixed L2, intercept is unpenalized.
    if min(int(y.sum()),int(len(y)-y.sum())) < 10:
        raise ValueError("insufficient classes")
    params = np.zeros(x.shape[1])
    params[0] = math.log(y.mean()/(1-y.mean()))
    penalty = np.diag([0.]+[20.]*(x.shape[1]-1))
    for _ in range(40):
        p = sigmoid(x@params)
        step = np.linalg.solve((x.T*(p*(1-p)))@x+penalty, x.T@(p-y)+penalty@params)
        params -= step
        if np.max(abs(step))<1e-8:
            return params.tolist()
    raise ValueError("logistic fit did not converge")


class InsufficientHistory(ValueError):
    """Skip a whole trial period, never select dates on the basis of labels."""


def fit_month(panel, year_month):
    cutoff = date.fromisoformat(year_month+"-01").isoformat()
    # Purge the final setup if its NEXT open/close belongs to the deployment month.
    eligible = sorted(d for d in panel.day.unique() if d<cutoff and next_session(date.fromisoformat(d))<cutoff)
    dates = eligible[-WINDOW:]
    if len(dates)<MIN_DAYS or (date.fromisoformat(cutoff)-date.fromisoformat(dates[-1])).days>14:
        raise InsufficientHistory("insufficient history")
    past = panel[panel.day.isin(dates)]
    pool = candidates(past)
    labels = past.loc[pool.index, ["net1","benchmark"]]
    ok = np.isfinite(labels).all(axis=1)
    pool, labels = pool.loc[ok],labels.loc[ok]
    if pool.day.nunique()<MIN_DAYS or (date.fromisoformat(cutoff)-date.fromisoformat(pool.day.max())).days>14:
        raise InsufficientHistory("insufficient measured days")
    raw = matrix(pool)
    mu, sd = raw.mean(0), raw.std(0).clip(.01)
    x = np.column_stack([np.ones(len(pool)), (raw-mu)/sd])
    y = (labels.net1>np.maximum(0,labels.benchmark)).to_numpy(dtype=float)
    loss = (labels.net1<=-.03).to_numpy(dtype=float)
    artifact = dict(version=VERSION, month=year_month, features=FEATURES.copy(), first=dates[0],
                    last_setup=dates[-1], last_label=next_session(date.fromisoformat(dates[-1])),
                    train_days=int(pool.day.nunique()), train_rows=len(pool), excluded=int((~ok).sum()),
                    mean=mu.tolist(), std=sd.tolist(), joint=fit_binary(x,y), crash=fit_binary(x,loss),
                    prior=float(y.mean()), crash_prior=float(loss.mean()))
    return dict(artifact, model_hash=digest(artifact))


def predict(features, model):
    if list(features.columns)!=KNOWN:
        raise ValueError("only named signal columns accepted")
    if (model.get("features")!=FEATURES or model["version"]!=VERSION or
            model.get("model_hash")!=digest({k:v for k,v in model.items() if k!="model_hash"})):
        raise ValueError("artifact mismatch")
    if features.empty or not features.day.str.startswith(model["month"]+"-").all() or model["last_label"]>=features.day.min():
        raise ValueError("training or month boundary")
    pool = candidates(features)
    x = np.column_stack([np.ones(len(pool)),(matrix(pool)-model["mean"])/model["std"]])
    pool["prob"] = sigmoid(x@model["joint"])
    pool["tail"] = sigmoid(x@model["crash"])
    pool["prior"], pool["tail_prior"] = model["prior"],model["crash_prior"]
    pool["state"] = np.select([pool.market<=-.0025,pool.market>=.0025],["DOWN","UP"],default="FLAT")
    # Use only the session that has already closed. Never use the execution benchmark.
    from score_xtony import WEIGHTS
    pool["CONTEXT"] = 0.
    for state,rule in (("DOWN","DEFENSIVE"),("UP","MOMENTUM"),("FLAT","BALANCED")):
        m=pool.state.eq(state)
        pool.loc[m,"CONTEXT"]=sum(pool.loc[m,k]*v for k,v in WEIGHTS[rule].items())
    pool["ADAPT"] = pool.prob
    pool["TAIL"] = pool.prob-.5*pool["tail"]
    pool["SELECTIVE"] = pool.TAIL.where((pool.prob>=.50)&(pool["tail"]<=pool.tail_prior))
    return pool


def pick(predictions, key):
    if key not in TRIALS:
        raise ValueError(key)
    return predictions[predictions[key].notna()].sort_values(
        ["day",key,"daily_excess","symbol"],ascending=[True,False,False,True]).groupby("day").head(3)


def rolling(panel, start="2025-01-01", *, skipped=None):
    models, batches = {}, []
    months = panel.day.str[:7]
    for m in sorted(months[panel.day>=start].unique()):
        part = panel.loc[(months==m) & (panel.day>=start),KNOWN]
        try:
            model = fit_month(panel,m)
        except InsufficientHistory as exc:
            if skipped is None:
                raise
            skipped[m] = dict(reason=str(exc),days=int(part.day.nunique()),rows=len(part))
            continue
        batches.append(predict(part,model))
        models[m] = model
    if not batches:
        raise ValueError("no evaluation dates")
    return pd.concat(batches), models


def avg(x):
    return float(x.mean()) if len(x) and np.isfinite(x).any() else None


def diagnostic(pred,actual):
    valid = np.isfinite(actual).all(axis=1)
    p,y=pred.loc[valid],actual.loc[valid]
    joint = (y.net1>np.maximum(y.benchmark,0)).astype(float)
    crash = (y.net1<=-.03).astype(float)
    def quality(target,prob,baseline):
        denom = avg((target-baseline)**2)
        loss = avg((target-prob)**2)
        return dict(brier=loss, baseline=denom, bss=1-loss/denom if denom else None,
                    observed=avg(target), predicted=avg(prob))
    bins=[]
    for a,b in [(0,.35),(.35,.40),(.40,.45),(.45,.50),(.50,.55),(.55,1.01)]:
        m=p.prob.ge(a)&p.prob.lt(b)
        bins.append(dict(low=a,high=min(1,b), count=int(m.sum()), forecast=avg(p.prob[m]),
                         observed=avg(joint[m]), mean_net=avg(y.net1[m]), crash=avg(crash[m])))
    return dict(scored=len(pred),missing=int((~valid).sum()),joint=quality(joint,p.prob,p.prior),
                crash=quality(crash,p["tail"],p.tail_prior),bins=bins)


def outcomes(pred,actual,key,days,bps):
    # Selection, ranking, and slot count cannot depend on availability of a fill.
    basket=pick(pred,key).copy()
    r=actual.loc[basket.index, "net1"]
    fee=bps/20000
    basket["ret"]=r if bps == PRODUCTION.round_trip_bps else (1+r)*(1+PRODUCTION.side)/(1-PRODUCTION.side)*(1-fee)/(1+fee)-1
    basket["bm"]=actual.loc[basket.index,"benchmark"]
    basket["joint"]=basket.ret.gt(basket.bm.clip(lower=0)).astype(float)
    basket["severe"] = basket.ret.le(-.03).astype(float)
    g=basket.groupby("day").agg(n=("symbol","size"),fills=("ret","count"), net=("ret","mean"),
        hits=("joint","mean"), losses=("severe","mean"), valid_bm=("bm","count")).reindex(days)
    g["abstain"]=g.n.isna()
    g["missing"]=(~g.abstain)&((g.n!=g.fills)|(g.n!=g.valid_bm))
    g.loc[g.missing, ["net","hits","losses"]]=np.nan
    g.loc[g.abstain, "net"]=0.0
    # Cash is 0% in the policy return only. It never counts as a successful pick.
    return g


def comparison(g,base,market):
    from radar_research import intervals
    same = g.net.notna() & base.net.notna() & market.notna()
    active = same & ~g.abstain
    down = active & market.lt(0)
    diff=(g.net-base.net).where(same)
    both = ((g.net>market.clip(lower=0))&~g.abstain)
    good = both.astype(float)-base.net.gt(market.clip(lower=0)).astype(float)
    tail=g.net[active].quantile(.05) if active.any() else None
    live=g.net[active]
    # Missing endpoints can reverse an apparent gain. Bound each unknown success by [0, 1].
    a=both.astype(float).where((g.net.notna() & market.notna()) | g.abstain)
    b=base.net.gt(market.clip(lower=0)).astype(float).where(base.net.notna() & market.notna())
    bounds=[avg(a.fillna(0)-b.fillna(1)),avg(a.fillna(1)-b.fillna(0))] if g is not base else [0.,0.]
    loss_diff=(g.losses-base.losses).where(active)
    return dict(days=len(g),traded=int((~g.abstain).sum()),cash=int(g.abstain.sum()),missing=int(g.missing.sum()),
                paired=int(same.sum()), active_paired=int(active.sum()), down=int(down.sum()),
                down_positive=avg(g.net[down].gt(0)),down_base=avg(base.net[down].gt(0)),
                worst_best_joint_diff=bounds, loss_rate=avg(g.losses[active]),base_loss=avg(base.losses[active]),
                loss_ci=intervals(loss_diff),picked_joint=avg(g.hits[active]), basket_joint=avg(both[active]),
                base_joint=avg(base.net[active].gt(market[active].clip(lower=0))),
                 risk_tail=avg(live[live<=tail]) if len(live) else None,
                net_on_trades=avg(live), active_net_diff=avg(diff[active]),
                net_calendar=avg(g.net[same]),net_diff=avg(diff),net_ci=intervals(diff),
                success_calendar=avg(both[same]),joint_diff=avg(good[same]),joint_ci=intervals(good.where(same)))


def failures(pred, actual):
    # Retrospective outcome partition. Only compare a winner and a miss on the SAME day.
    valid = np.isfinite(actual).all(axis=1)
    hit = actual.net1.gt(actual.benchmark.clip(lower=0)) & valid
    worst = actual.net1.le(-.03) & valid
    diag = {}
    for key in TRIALS:
        chosen = pred.index.isin(pick(pred,key).index)
        missed = hit & ~chosen
        lost = valid & chosen & ~hit
        def by_day(mask):
            return pred.loc[mask].groupby("day")[COMP].mean()
        delta=(by_day(missed)-by_day(lost)).dropna()
        diag[key] = dict(selected=int(chosen.sum()),measured=int((chosen & valid).sum()),
            hits=int((hit & chosen).sum()),large_loss=int((worst & chosen).sum()),
            missed=int(missed.sum()),comparable_days=len(delta),
            missed_minus_failed={k:avg(delta[k]) for k in COMP})
    return diag


def family_check(data,market):
    # Four fixed policy contrasts, same primary calendar-day target. Cash = no hit.
    # Null-centered, two-sided moving-block tests. Holm controls familywise error.
    base = data["BASE"].net
    bound = market.clip(lower=0)
    stats = {}
    for key in TRIALS[1:]:
        g=data[key]
        ok=base.notna() & bound.notna() & g.net.notna()
        x=(g.net.gt(bound).astype(float)-base.gt(bound).astype(float)).where(ok).to_numpy()
        if ok.sum()<30:
            continue
        n=len(x)
        rng=np.random.default_rng(982)
        blocks=rng.integers(n-4,size=(4000,(n+4)//5))
        idx=(blocks[...,None]+np.arange(5)).reshape(4000,-1)[:,:n]
        centered=np.nanmean((x-np.nanmean(x))[idx], axis=1)
        cnt=int(np.sum(np.abs(centered)>=abs(np.nanmean(x))-1e-12))
        stats[key]=dict(bootstrap_p=(1+cnt)/4001,paired=int(ok.sum()))
    prev=0.
    for i,key in enumerate(sorted(stats,key=lambda k:stats[k]["bootstrap_p"])):
        prev=max(prev,min(1.,(len(TRIALS)-1-i)*stats[key]["bootstrap_p"]))
        stats[key]["holm_p"]=prev
    return stats


def report(panel, through):
    panel = panel[panel.day.map(lambda d:next_session(date.fromisoformat(d))<=through)].copy()
    skipped={}
    pred,models = rolling(panel,skipped=skipped)
    actual=panel.loc[pred.index,["net1","benchmark"]]
    days=sorted(d for d in pred.day.unique() if next_session(date.fromisoformat(d))<=through)
    market=actual.groupby(pred.day).benchmark.first().reindex(days)
    state=pred.groupby("day").state.first().reindex(days)
    valid_dates=pred.day.isin(days)
    out=dict(version=VERSION,status="REUSED_HISTORICAL_BENCHMARK",through=through,
             champion_promoted=0,skipped=skipped,models=models,periods={})
    out["errors"]=failures(pred,actual)
    for bps in (20,50,100):
        data={k:outcomes(pred,actual,k,days,bps) for k in TRIALS}
        splits={"all":market.index}
        if bps==20:
            out["joint_tests"]=family_check(data,market)
            for year in ("2025","2026"):
                splits[year]=[d for d in days if d.startswith(year) and next_session(date.fromisoformat(d)).startswith(year)]
            for label in ["DOWN","UP","FLAT"]:
                splits[label]=state.index[state.eq(label)]
        for name,idx in splits.items():
            base=data["BASE"].loc[idx]
            subset=valid_dates & pred.day.isin(idx)
            out["periods"][f"{name}_{bps}"]=dict(
                diagnostic=diagnostic(pred.loc[subset],actual.loc[subset]) if bps==20 else None,
                rules={k:comparison(base if k=="BASE" else v.loc[idx],base,market.loc[idx]) for k,v in data.items()})
    return out


def study(db,through):
    from radar_research import build_panel
    main={}
    for flag in (True,False):
        symbols, grouped, b, holes, used, panel = build_panel(db,through,flag)
        result=report(panel,through)
        result.update(holes=holes,reference_dates=used,symbols=len(symbols),rows=len(panel),
                      missing_net=int(panel.net1.isna().sum()))
        if flag:
            main=result
        else:
            main["without_references"] = {k:result[k] for k in ("rows","missing_net","joint_tests","skipped")}
            main["without_references"].update(result["periods"]["all_20"])
        del grouped,b,panel
    return main


if __name__=="__main__":
    import argparse
    from pathlib import Path
    cli=argparse.ArgumentParser()
    cli.add_argument("--db",type=Path,required=True)
    cli.add_argument("--through",required=True)
    args=cli.parse_args()
    print(json.dumps(study(args.db,args.through),allow_nan=False,ensure_ascii=False,separators=(",",":")))
