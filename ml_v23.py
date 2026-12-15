"""Exploratory fixed ridge model. No trading signal, no post-cutoff data."""
import numpy as np
import pandas as pd

def panel(db,core):
    cutoff=core.CFG["holdout_start"]
    b=core.load(db,core.CFG["benchmark"],cutoff)
    if len(b)<300:return pd.DataFrame()
    bo=b.open*b.adj_close/b.close
    br=bo.shift(-2)/bo.shift(-1)-1
    items=[]
    for s in core.CFG["symbols"]:
        f=core.load(db,s,cutoff)
        if len(f)<300:continue
        idx=b.index.intersection(f.index).sort_values()
        # No missing sessions inside the evaluation series.
        if len(idx)<300 or not idx.equals(b.loc[idx[0]:idx[-1]].index):continue
        f=f.loc[idx];c=f.adj_close;ao=f.open*c/f.close
        x=pd.DataFrame({"mom5":c.pct_change(5),"mom20":c.pct_change(20),"trend100":c/c.rolling(100).mean()-1,"vol20":c.pct_change().rolling(20).std(),"volume":f.volume/f.volume.shift(1).rolling(20).mean()-1,"target":ao.shift(-2)/ao.shift(-1)-1-br.reindex(idx)})
        x=x.replace([np.inf,-np.inf],np.nan).dropna()
        x["symbol"]=s;x["day"]=x.index
        items.append(x)
    return pd.concat(items,ignore_index=True) if items else pd.DataFrame()

def evaluate(p,train_min=504,test_days=126):
    if p.empty:return {"status":"INSUFFICIENT_DATA","folds":[]}
    features=["mom5","mom20","trend100","vol20","volume"]
    days=sorted(p.day.unique());folds=[]
    for i in range(train_min,len(days)-test_days+1,test_days):
        # Label uses next two opens, purge two sessions before each test.
        train=p[p.day.isin(days[:i-2])];test=p[p.day.isin(days[i:i+test_days])]
        if train.empty or test.empty:continue
        X=train[features].to_numpy(); y=train.target.to_numpy()
        mu=X.mean(axis=0);sd=X.std(axis=0);sd=np.where(sd>1e-10,sd,1.)
        X=np.clip((X-mu)/sd,-8,8); T=np.clip((test[features].to_numpy()-mu)/sd,-8,8)
        intercept=y.mean();coef=np.linalg.solve(X.T@X+100*np.eye(len(features)),X.T@(y-intercept))
        pred=intercept+T@coef; actual=test.target.to_numpy()
        folds.append({"train_end":days[i-3],"test_start":days[i],"test_end":days[i+test_days-1],"rows":len(test),"mae":float(np.abs(pred-actual).mean()),"zero_baseline_mae":float(np.abs(actual).mean()),"direction_accuracy":float(((pred>0)==(actual>0)).mean()),"positive_class_fraction":float((actual>0).mean())})
    if not folds:return {"status":"INSUFFICIENT_DATA","folds":[]}
    return {"status":"EXPLORATORY_NOT_APPROVED","model":"Fixed ridge regression, alpha=100","folds":folds,"rows":sum(f["rows"] for f in folds),"weighted_mae":float(np.average([f["mae"] for f in folds],weights=[f["rows"] for f in folds])),"weighted_zero_baseline_mae":float(np.average([f["zero_baseline_mae"] for f in folds],weights=[f["rows"] for f in folds])),"limitations":["Current membership bias","Revised adjusted OHLCV; not point-in-time","Correlated cross-section; no independent significance claim","No position, portfolio return or strategy approval; no holdout read"]}

def run(db,core):
    return evaluate(panel(db,core))
