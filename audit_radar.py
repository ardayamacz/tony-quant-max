"""Offline, fixed-policy comparison. No refitting, model selection or archive writes."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from market_rules import net_return, tradable_paths
from radar_research import build_panel, selection, POLICIES, intervals
from radar_review import points, outcome
from v965_core_engines import build_tr_rf_daily
from xtony import WEIGHTS

H = (1,3,5,10,20)


def archived(root):
    read = lambda name: json.loads((root / (name+".json")).read_text())
    actual = read("archive")["actual"]
    result, ic = [], []
    for b in read("history")["baskets"]:
        snap = actual[b["session"]]
        if snap.get("later_selection",{}).get("generated_utc")==b["generated_utc"]:
            snap = snap["later_selection"]
        if snap["generated_utc"]!=b["generated_utc"] or [x["symbol"] for x in snap["candidates"]]!=b["symbols"]:
            raise ValueError("Published universe changed")
        parts = points(snap)
        measured = {n:outcome(b,n) for n in H}
        rows = []
        for x in snap["candidates"]:
            sym = x["symbol"]
            scores = parts.get(sym,{})
            rows.append(dict(symbol=sym,score=x["score"], features={k:x[k] for k in WEIGHTS},
                largest_contribution=[k for k,v in scores.items() if v==max(scores.values())],
                net={n:m[1].get(sym) for n,m in measured.items()}))
        if measured[1][1] and len(rows)>1:
            ic.append(pd.Series([r["score"] for r in rows]).corr(
                pd.Series([r["net"][1] for r in rows]),method="spearman"))
        result.append(dict(signal=b["session"],published=b["generated_utc"],members=rows,
            horizon={k:[v[0]["status"],v[0].get("net_proxy"),v[0].get("benchmark")] for k,v in measured.items()}))
    return dict(baskets=result, daily_ic=ic, n_days=len(ic), mean_ic=float(np.mean(ic)) if ic else None)


def audit(db):
    symbols, grouped, b, holes, _, panel = build_panel(db, "2026-12-17")
    # Start with archived selection logic. Attach outcomes only after the choices are fixed.
    days = b.index[b.index>="2025-01-02"]
    setup = days[:-1]
    pool = panel.loc[panel.day.isin(setup)].copy()
    chosen = pool.loc[selection(pool,POLICIES["ALL"])]
    index = pd.MultiIndex.from_product([setup,symbols],names=["day","symbol"])
    data = []
    for sym in symbols:
        f=grouped[sym].reindex(b.index)
        valid=tradable_paths(f,H)
        turn=(f.close*f.volume).shift(1).rolling(20).median()
        c=f.adj_close
        mom=c.pct_change(20,fill_method=None)
        vol=c.pct_change(fill_method=None).rolling(20).std()
        liquid=(turn>=1e7)&(f.volume>0)&np.isfinite(mom)&np.isfinite(vol)
        x=pd.DataFrame(dict(mom=mom,lv=-vol,liquid=liquid,turnover=turn,
                            relvol=f.volume/f.volume.shift(1).rolling(20).mean()),index=b.index)
        for n in H:
            unblocked=(f.open.shift(-1)/f.close<1.095)&(f.close.shift(-n)/f.close.shift(1-n)>.905)
            x[str(n)]=net_return(f.open.shift(-1),f.close.shift(-n)).where(valid[n]&unblocked)
            locked_entry=(f.open.shift(-1)/f.close>=1.095)&(f.close>0)&(f.open.shift(-1)>0)
            x.loc[locked_entry,str(n)] = 0.0
        x["symbol"]=sym
        data.append(x.loc[setup])
    u=pd.concat(data).rename_axis("day").reset_index().set_index(["day","symbol"]).reindex(index)
    picks=chosen.set_index(["day","symbol"])[["BASE","daily_excess","down_hit_rate","relative_20"]].join(u)
    # Identical daily slot counts, costs, timing and fill requirements.
    sizes=picks.groupby(level=0).size()
    groups={"RADAR":picks}
    liquid=u[u.liquid].copy()
    for label in ["mom","lv"]+[f"random{i}" for i in range(10)]:
        if label.startswith("random"):
            liquid[label]=np.random.default_rng(int(label[6:])).random(len(liquid))
        rank=liquid[label].groupby(level=0).rank(ascending=False,method="first")
        groups[label]=liquid[rank<=rank.index.get_level_values(0).map(sizes)]
    def basket(frame,n):
        g=frame[str(n)].groupby(level=0)
        return g.mean().where(g.count().eq(sizes.reindex(g.size().index))).reindex(setup)
    def bm(n):
        return (b.close.shift(-n)/b.open.shift(-1)-1).reindex(setup)
    returns=pd.DataFrame({name:basket(f,1) for name,f in groups.items()})
    returns["BIST"]=bm(1)
    # An opening price at the conservative cap leaves the slot in cash.
    # A missing/blocked exit remains unresolved. Pairwise estimates avoid
    # selecting dates by simultaneous outcomes of ten random portfolios.
    paired = {}
    for k in list(groups)[1:]:
        joint = returns[["RADAR",k,"BIST"]].dropna()
        spread = (joint.RADAR-joint[k]).reindex(setup)
        paired[k] = dict(n=len(joint), radar=joint.RADAR.mean(),control=joint[k].mean(),
                         delta=spread.mean(),ci95=intervals(spread))
    common=returns.dropna()
    def summary(x):
        y=x-common.BIST
        curve=np.r_[1.,(1+x).cumprod().values]
        return dict(n=len(x),mean_net=x.mean(),excess=y.mean(),excess_ci95=intervals(y),
            down_positive=x[common.BIST<0].gt(0).mean(),dd=float(min(curve/np.maximum.accumulate(curve)-1)),
            sharpe_intraday_cash0=float(x.mean()/x.std()*np.sqrt(252)) if x.std()>0 else None)
    # Each one-day trade has zero overnight exposure. Multi-day cash earns the archived
    # rate proxy only between the entry date and exit date.
    rf=build_tr_rf_daily(list(b.index))[0]
    cash=pd.Series((1+rf).cumprod(),index=b.index)
    horizons={}
    for n in H:
        names=setup[:len(days)-n]
        values=basket(picks,n).loc[names]
        idx=bm(n).loc[names]
        matched=values.notna() & idx.notna()
        r=values[matched]
        rf_n=(cash.shift(-n)/cash.shift(-1)-1).loc[r.index]
        horizons[n]=dict(complete=int(matched.sum()),missing_or_no_selection=int((~matched).sum()),
            pending=len(setup)-len(names),mean_net=r.mean(),benchmark=idx[matched].mean(),
            cash_proxy=rf_n.mean(),excess=(r-idx[matched]).mean())
    ic=picks.groupby(level=0).apply(lambda f:f.BASE.corr(f["1"],method="spearman")
        if len(f)>=3 and f["1"].notna().all() and f.BASE.nunique()>1 and f["1"].nunique()>1 else np.nan)
    missed=liquid[~liquid.index.isin(picks.index)]
    def traits(f):
        return dict(n=len(f),median_volume=f.relvol.median(),median_mom=f.mom.median(),
                    median_turnover=f.turnover.median(),median_volatility=-f.lv.median())
    windows={}
    for n in (5,10,20):
        cut=returns.tail(n)
        r=cut[["RADAR","BIST"]].dropna()
        windows[n]=dict(first=cut.index[0],last=cut.index[-1],n=len(r),
                        mean=r.RADAR.mean(),excess=(r.RADAR-r.BIST).mean())
    stats={k:summary(common[k]) for k in ("RADAR","mom","lv","BIST")}
    random=[summary(common[f"random{i}"]) for i in range(10)]
    stats["random_median"]={k:float(np.median([r[k] for r in random])) for k in
                            ("mean_net","excess","down_positive","dd","sharpe_intraday_cash0")}
    return dict(mode="REUSED_HISTORICAL_BENCHMARK", champion_promoted=0,calendar_holes=holes,
        setups=len(setup),selections=len(sizes),matched=len(common),down=int((common.BIST<0).sum()),
        windows=windows, comparisons=stats,pairwise=paired,horizons=horizons,
        ic=dict(days=int(ic.count()),mean=ic.mean(),ci95=intervals(ic.reindex(setup))),
        down_radar_positive=returns.loc[returns.BIST.lt(0),"RADAR"].dropna().gt(0).mean(),
        losers=traits(picks[picks["1"]<0]), winners=traits(picks[picks["1"]>0]),
        missed=traits(missed[missed["1"]>bm(1).reindex(missed.index.get_level_values(0)).clip(lower=0).values]),
        actual=archived(Path(__file__).parent/"output"/"xtony"))


if __name__=="__main__":
    import sys
    print(json.dumps(audit(Path(sys.argv[1])),ensure_ascii=False,allow_nan=False,indent=1))
