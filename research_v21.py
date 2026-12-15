"""V2.1 exploratory multi-family quant research. No trade approval."""
import math,json
import numpy as np
import pandas as pd
from scipy.stats import norm

LAST_WALK_FORWARD=None
FAMILIES=("breakout20_ma100_v1","trend50_ma200_v1","pullback5_ma100_v1")
def family_signal(f,family):
    c=f.adj_close
    if family==FAMILIES[0]: return ((c>c.rolling(100).mean())&(c>c.shift(1).rolling(20).max())).astype(int)
    if family==FAMILIES[1]: return ((c.rolling(50).mean()>c.rolling(200).mean())&(c>c.rolling(200).mean())).astype(int)
    if family==FAMILIES[2]: return ((c>c.rolling(100).mean())&(c.pct_change(5)<-.03)).astype(int)
    raise ValueError(family)

def family_backtest(f,b,cost,family):
    # Signal at previous close, exposure next open to following open.
    # Intersect dates BEFORE constructing returns to avoid mismatched holding intervals.
    # Missing sessions invalidate a candidate for the common-window comparison.
    idx=f.index.intersection(b.index).sort_values()
    f=f.loc[idx];b=b.loc[idx]
    s=family_signal(f,family).shift(1).fillna(0)
    change=s.diff().abs().fillna(s.abs())
    a=f.open*f.adj_close/f.close; bb=b.open*b.adj_close/b.close
    return pd.DataFrame({"strategy":s*(a.shift(-1)/a-1)-change*cost/10000,
                         "benchmark":bb.shift(-1)/bb-1,"position":s,"change":change}).dropna()

def max_stat(series,reps=1000,seed=42,block=10):
    """Joint centered circular block bootstrap on fixed, aligned candidate return series.
    Not a full rerun of historical strategy selection or parameter search."""
    a=np.asarray(series,dtype=float)
    if a.ndim!=2 or a.shape[0]<60 or a.shape[1]==0:return None
    n,k=a.shape; sd=a.std(axis=0,ddof=1)
    if not np.isfinite(a).all() or (sd<1e-12).any():return None
    obs=a.mean(axis=0)*np.sqrt(n)/sd
    centered=a-a.mean(axis=0); rng=np.random.default_rng(seed)
    maxima=[]
    for start in range(0,reps,50):
        size=min(50,reps-start)
        starts=rng.integers(0,n,size=(size,math.ceil(n/block)))
        idx=((starts[:,:,None]+np.arange(block))%n).reshape(size,-1)[:,:n]
        weights=np.stack([np.bincount(i,minlength=n) for i in idx])
        stats=(weights@centered)/(np.sqrt(n)*sd)
        maxima.extend(stats.max(axis=1))
    maxima=np.asarray(maxima)
    return ((1+(maxima[:,None]>=obs).sum(axis=0))/(1+reps)).tolist()

def research(db,core):
    global LAST_WALK_FORWARD
    LAST_WALK_FORWARD=None
    cfg=core.CFG; cutoff=cfg["holdout_start"];b=core.load(db,cfg["benchmark"],cutoff)
    if len(b)<260:return []
    # One fixed benchmark-derived chronological validation window; no candidate-dependent dates.
    dates=b.index[200:-1]; dates=dates[int(len(dates)*.7):]
    if len(dates)<60:return []
    result=[]; common=[]; common_rows=[]
    known=db.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
    N=max(1,known+len(cfg["symbols"])*len(FAMILIES))
    threshold=max(3.,float(norm.ppf(1-.05/N)))
    for sym in cfg["symbols"]:
        f=core.load(db,sym,cutoff)
        if len(f)<250:continue
        for family in FAMILIES:
            x=family_backtest(f,b,cfg["cost_bps"],family)
            if not dates.isin(x.index).all():continue
            # Require complete benchmark session coverage from first validation day through next open.
            if not b.index[b.index>=dates[0]].isin(f.index).all():continue
            v=x.loc[dates]; ex=v.strategy-v.benchmark
            if not np.isfinite(ex).all():continue
            t=core.hac_t(ex);p=core.bootstrap_p(ex,cfg["bootstrap_reps"],cfg["seed"])
            stress=family_backtest(f,b,2*cfg["cost_bps"],family).reindex(dates)
            # Chronological fixed-rule blocks, not parameter-fitting walk-forward.
            folds=[{"from":str(z.index[0]),"to":str(z.index[-1]),"excess_daily_mean":float((z.strategy-z.benchmark).mean())} for ix in np.array_split(np.arange(len(v)),4) if len(ix) for z in [v.iloc[ix]]]
            month=(1+v.strategy).groupby(v.index.str[:7]).prod()-1
            without=v.loc[~v.index.str.startswith(str(month.idxmax()))]
            drop_best=bool(len(without) and (without.strategy-without.benchmark).mean()>0)
            changes=int(v.change.sum()); exits=int(((v.position.shift(1)==1)&(v.position==0)).sum())
            dh=core.digest(f.to_csv()+b.to_csv()); ident=core.digest(f"v2.1|{family}|{sym}|{dh}|{cfg['cost_bps']}|{cutoff}")
            row={"id":ident,"family":family,"symbol":sym,"data_hash":dh,"source":f.source.iloc[-1],"research_cutoff":cutoff,"validation_from":str(dates[0]),"validation_to":str(dates[-1]),"changes":changes,"closed_trades_proxy":exits,"effective_n":core.effective_n(ex),"hac_t":t,"individual_block_p":p,"family_trial_upper_count":N,"screening_threshold":threshold,"metrics":core.metrics(v.strategy),"benchmark":core.metrics(v.benchmark),"double_cost_positive_excess":bool((stress.strategy-stress.benchmark).mean()>0),"exclude_best_month_positive_excess":drop_best,"fixed_rule_chronological_blocks":folds,"gates":[len(f)>=1260 and changes>=100,bool(t is not None and t>3 and ex.mean()>0),bool(t is not None and t>threshold),"INCOMPLETE: joint fixed-candidate test only; full selection/stress not implemented","LOCKED: holdout not evaluated"],"status":"EXPLORATORY_ONLY / NOT APPROVED"}
            result.append(row)
            if np.std(ex)>1e-12:common.append(ex.to_numpy());common_rows.append(row)
    if common:
        from quality_v22 import walk_forward_selector
        matrix=pd.DataFrame(np.column_stack(common),index=dates,columns=[r["symbol"]+"|"+r["family"] for r in common_rows])
        LAST_WALK_FORWARD=walk_forward_selector(matrix,train_min=126,test_days=63)
        ps=max_stat(np.column_stack(common),cfg["bootstrap_reps"],cfg["seed"])
        if ps is not None:
            for row,p in zip(common_rows,ps):row["joint_fixed_family_p"]=p;row["joint_family_size"]=len(common_rows)
    for row in result:
        db.execute("INSERT OR IGNORE INTO trials VALUES (?,?,?)",(row["id"],core.utc(),json.dumps(row,ensure_ascii=False,allow_nan=False)))
    db.commit()
    return result
