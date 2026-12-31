"""Predefined, one-factor diagnostics. Never imports an optimizer or writes a decision."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis, rankdata

from feedback_store import digest
from sade_series import returns, SLIPS

FACTORS = ("SMA", "RSI", "CMF", "Aroon", "Pivot", "M5")
HORIZONS = (1, 2, 3)
TRAIN, TEST = 60, 30


def combined(a, omit=None, smooth=None, step=None):
    """Rebuild the priority including removed gates. Rejected names tie below all passes."""
    n = len(a["rsi"])
    ok = np.ones(n, dtype=bool)
    keys = [a["symbol"]]
    if omit != "M5":
        ok &= (a["week"] > 0) & (a["week"] < .30)
        keys.append(-a["week"])
    keys.append(-a["volume"])
    if omit != "SMA":
        ok &= a["gap"] > 0
        keys.append(~a["cross"])
    if omit != "RSI":
        keys.append(a["rsi"] >= 70)
    idx = np.lexsort(tuple(keys))
    idx = idx[ok[idx]]
    base = np.round(100*(1-np.arange(len(idx))/max(len(idx)-1,1)),6)
    score = np.array([round(float(v)*.7, 2) for v in base], dtype=float)
    for k, weight, scale in (("CMF",12,.15), ("Aroon",10,50), ("Pivot",8,.02)):
        if k == omit:
            continue
        name = k.lower()
        if k == step:
            # A hard full-credit cutoff, tested independently of the published ramp.
            score += weight * (a[name+"_pt"][idx] >= weight)
        elif k == smooth:
            score += weight * (.5 + .5*np.tanh(a[name][idx]/scale))
        else:
            score += a[name+"_pt"][idx]
    out = np.full(n,-1.)
    out[idx] = score if smooth else score.round(2)
    order = idx[np.argsort(-out[idx], kind="stable")]
    return out, order[:5]


def arms(a):
    """One test at a time. Aroon=0 and Pivot=0 already occur in the LOO group."""
    r, w = a["rsi"], a["week"]
    def emit(name, x, gate=None):
        x = np.asarray(x,dtype=float)
        return name, x, None if gate is None else np.flatnonzero(gate)
    yield ("B1", *combined(a))
    for name,x in zip(FACTORS, (1.*(a["gap"]>0)+a["cross"], r<70, a["cmf_pt"],
                                a["aroon_pt"],a["pivot_pt"],w)):
        yield emit(name,x)
        yield ("no_"+name, *combined(a,omit=name))
    for k in ("CMF", "Aroon", "Pivot"):
        yield ("soft_"+k, *combined(a,smooth=k))
        yield ("step_"+k, *combined(a,step=k))
    yield emit("SMA_gap",a["gap"])
    yield emit("RSI14_level",r)
    yield emit("Pivot_distance",a["pivot"])
    for name,key in (("SMA_cross","crossed"),("EMA_cross","crossed_ema")):
        yield emit(name,a[key],a[key])
    yield emit("MA5_20",a["ma5"])
    yield emit("MA10_30",a["ma10"])
    for n,v in ((7,a["rsi7"]),(14,r)):
        inside = (v>=20)&(v<=80)
        for direction, val in (("trend",v),("reversal",100-v)):
            yield emit(f"RSI{n}_{direction}", np.where(inside,val,-1.))
    yield emit("MACD_positive",a["macd"]>0,a["macd"]>0)
    yield emit("M5_cap",w<.30,w<.30)
    for i in range(1,6):
        yield emit("volume_x_"+str(i),a["vr"+str(i)])
    # Never fill missing ranks. Same ordering as the forward experiment.
    ids = np.flatnonzero(a["sade"])
    ids = ids[np.lexsort((a["symbol"][ids],-a["gap21"][ids]))][:5]
    yield ("SADE",np.where(a["sade"],a["gap21"],-1.),ids)


def tail_weights(values):
    """Equal mass across all ties at the upper quintile boundary."""
    total = len(values)/5
    cut = np.sort(values)[-int(np.ceil(total))]
    weights = (values>cut).astype(float)
    same = values == cut
    weights[same] = (total-weights.sum())/same.sum()
    return weights/total


def metrics(x, y):
    valid = np.isfinite(x)&np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x)<5 or np.ptp(x)==0 or np.ptp(y)==0:
        return None, None
    ic = np.corrcoef(rankdata(x),rankdata(y))[0,1]
    return float(ic),float((tail_weights(x)-tail_weights(-x))@y)


def folds(calendar, h, available):
    """Expanding history, embargo through the last training exit. No tuning."""
    for i in range(TRAIN+h,len(calendar)-h,TEST):
        train = [d for d in calendar[:i-h] if d in available]
        test = [d for d in calendar[i:min(i+TEST,len(calendar)-h)] if d in available]
        if len(train)>=TRAIN and test:
            yield train, test


def mean(xs):
    a = [float(x) for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(a)) if a else None


def price_stats(raw):
    """A diagnostic equal-weight price curve. Missing exposure never earns a return."""
    if not raw:
        return dict(n=0)
    r = np.array(raw)
    mid = returns(r)["net10"]
    equity = np.cumprod(np.r_[1.,1+mid])
    return dict(n=len(raw), **returns(float(r.mean())), win=mean(mid[mid>0]),
                loss=mean(mid[mid<0]), maxdd=float((equity/np.maximum.accumulate(equity)-1).min()))


def sharpe(x):
    if len(x) >= 30 and np.std(x,ddof=1)>1e-12:
        return float(np.mean(x)/np.std(x,ddof=1))
    return None


def dsr(x, peers, trials):
    """Bailey & Lopez de Prado (2014), https://davidhbailey.com/dhbpapers/deflated-sharpe.pdf.
    Period Sharpe and Pearson kurtosis. Count correlated trials conservatively.
    """
    sr = sharpe(x)
    if sr is None or len(peers)<2 or trials<2 or np.std(peers,ddof=1)<=1e-12:
        return None
    g = np.euler_gamma
    bound = np.std(peers,ddof=1)*((1-g)*norm.ppf(1-1/trials)+g*norm.ppf(1-1/(trials*np.e)))
    var = 1-skew(x,bias=False)*sr+(kurtosis(x,fisher=False,bias=False)-1)*sr*sr/4
    if not var > 0:
        return None
    return float(norm.cdf((sr-bound)*np.sqrt(len(x)-1)/np.sqrt(var)))


def exposure(name, x, chosen, y):
    # Fix membership before examining missing outcomes. Do not replace a missing loser.
    if chosen is None:
        if np.ptp(x)==0:
            return None
        w = tail_weights(x)
        if name.startswith("RSI") and "_" in name:
            w[x < 0] = 0
        if w.sum() <= 0:
            return None
        ix = w>0
        return float(w[ix]@y[ix]/w.sum()) if np.isfinite(y[ix]).all() else None
    if not len(chosen) or not np.isfinite(y[chosen]).all():
        return None
    return float(y[chosen].mean())


def study(frame, calendar):
    if frame.empty:
        raise ValueError("no eligible panel")
    logs = {h:{} for h in HORIZONS}
    coverage = Counter()
    checks = {h:{} for h in HORIZONS}
    for d, block in frame.sort_values(["day","symbol"]).groupby("day"):
        if len(block)<5:
            continue
        a = {k:v.to_numpy() for k,v in block.items()}
        regime = "up" if a["market"][0]>=.0025 else "down" if a["market"][0]<=-.0025 else "flat"
        for name,score,chosen in arms(a):
            for h in HORIZONS:
                if f"y{h}" not in a or block[f"end{h}"].isna().all():
                    continue
                y = a[f"y{h}"]
                ic, spread = metrics(score,y)
                gross = exposure(name,score,chosen,y)
                if name in ("SADE","B1"):
                    counts = checks[h].setdefault(name, Counter())
                    for i in chosen:
                        counts["selected"] += 1
                        counts["PROXY"] += int(np.isfinite(y[i]))
                        for reason in str(a[f"block{h}"][i]).split("|"):
                            counts[reason] += 1
                            if name == "SADE":
                                coverage[f"{h}_{reason}"] += 1
                logs[h].setdefault(name,{})[d] = (ic,spread,gross,regime,int(np.isfinite(y).sum()))
    if not logs[3]:
        raise ValueError("insufficient three-session coverage")
    trials = sum(map(len,logs.values()))
    report = dict(arms=len(logs[1]), trials=trials, slips=list(SLIPS), commission=0,
                  restrictions={str(h):row for h,row in checks.items()},
                  promotion=False, weekly_target=None, training_min=TRAIN, test_step=TEST,
                  label="HISTORICAL_PROXY", live_days=0, execution=dict(coverage), results={})
    for h, data in logs.items():
        wf = list(folds(calendar,h,data["B1"]))
        oos = set(d for _,test in wf for d in test)
        scheduled = set(calendar[TRAIN+h:len(calendar)-h:h])
        series = {}
        for name,items in data.items():
            seq = [r[2] for d,r in items.items() if d in scheduled and d in oos and r[2] is not None]
            series[name] = returns(np.array(seq))["net10"]
        peers = [sr for seq in series.values() if (sr:=sharpe(seq)) is not None]
        table = {}
        for name,items in data.items():
            valid = [v for v in items.values() if v[0] is not None]
            paired = [d for d,r in items.items() if r[0] is not None and data["B1"][d][0] is not None]
            w = {d:r for d,r in items.items() if d in oos and d in scheduled and r[2] is not None}
            overlap = sorted(d for d in w if data["B1"][d][2] is not None)
            table[name] = dict(ic=mean(r[0] for r in valid), spread=mean(r[1] for r in valid),
                days=len(valid), n=sum(r[4] for r in valid),
                paired_days=len(paired),
                common=dict(n=len(overlap),
                    net10=mean(returns(w[d][2])["net10"] for d in overlap),
                    b1_net10=mean(returns(data["B1"][d][2])["net10"] for d in overlap)),
                delta_ic=mean(items[d][0]-data["B1"][d][0] for d in paired),
                delta_spread=mean(items[d][1]-data["B1"][d][1] for d in paired),
                oos_ic=mean(v[0] for d,v in items.items() if d in oos),
                oos_spread=mean(v[1] for d,v in items.items() if d in oos),
                wf=[dict(train=len(train), start=test[0], end=test[-1],
                    ic=mean(items[d][0] for d in test),
                    net=mean(returns(w[d][2])["net10"] for d in test if d in w)) for train,test in wf],
                dsr=dsr(series[name],peers,trials), peers=len(peers),
                prices=price_stats([r[2] for r in w.values()]),
                regimes={k:price_stats([r[2] for r in w.values() if r[3]==k]) for k in ("up","flat","down")})
        report["results"][str(h)] = table
    return report


def main():
    from sade_panel import fetch
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch",action="store_true",required=True)
    parser.add_argument("--out",type=Path,required=True)
    arg = parser.parse_args()
    frame, source = fetch()
    out = study(frame,sorted(source["markets"])[20:])
    out.update(source=source, sample_rows=len(frame), securities=int(frame.symbol.nunique()),
               sample_hash=digest(frame.sort_values(["day","symbol"]).to_json(orient="split",index=False,double_precision=15)),
               source_hash=digest(source))
    with arg.out.open("x",encoding="utf8") as f:
        json.dump(dict(sha256=digest(out), data=out),f,allow_nan=False,sort_keys=True)
    print("SUMMARY",digest(out),len(frame),out["securities"],out["trials"],out["execution"])
    for h,table in out["results"].items():
        for name,r in table.items():
            print("STUDY",h,name,json.dumps({k:r[k] for k in
                  ("ic","spread","days","n","delta_ic","delta_spread","oos_ic","dsr","prices")}))
            if name in ("B1","SADE"):
                print("DETAIL",h,name,json.dumps([r["wf"],r["regimes"]]))


if __name__ == "__main__":
    main()
