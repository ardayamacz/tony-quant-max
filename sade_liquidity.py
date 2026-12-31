"""One paired 18/20 ablation. Select before reading any return or restriction."""
from collections import Counter
from math import isclose
from pathlib import Path

import numpy as np

from feedback_store import digest, read, window
from sade_pair_inputs import ORIGINAL
from sade_series import returns
from sade_study import HORIZONS, dsr, price_stats, sharpe

ROOT = Path(__file__).resolve().parent
PAIR = ROOT/"docs/research/sade-pair-2026-12-30.json.gz"


def select(rows):
    """Inputs are ordered by SMA gap then ticker. No post-return replacement."""
    if any(type(x["matches"]) is not int or not 0 <= x["matches"] <= 20 for x in rows):
        raise ValueError("invalid liquidity evidence")
    control = rows[:5]
    strict = [x for x in rows if x["matches"] >= 18][:5]
    removed = [x for x in control if x["matches"] < 18]
    original = {x["symbol"] for x in control}
    added = [x for x in strict if x["symbol"] not in original]
    return dict(control=control, strict=strict, removed=removed, added=added)


def forward_exclusions(book):
    # Retain all other filters, including missing data, and replay before seeing prices.
    rows = [r for r in book["rows"] if set(r["failed"]) <= {"LIQUIDITY_18_20"}]
    picks = select(sorted(rows,key=lambda r:(-r["gap"], r["symbol"])))
    if [r["symbol"] for r in picks["strict"]] != book["picks"]["SADE-1"]:
        raise ValueError("unexpected SADE-1 picks")
    return picks


def basket(rows):
    if not rows or any(x["raw"] is None for x in rows):
        return None
    return float(np.mean([x["raw"] for x in rows]))


def counts(rows):
    flags = Counter(k for x in rows for k in set(x["flags"]))
    prices = [x for x in rows if x["raw"] is not None]
    net = [returns(x["raw"])["net10"] for x in prices]
    screened = [x for x in prices if set(x["flags"]) <= {"VBTS_PENDING"}]
    return dict(n=len(rows),prices=len(prices),capacity=flags["CAPACITY"],gross=flags["GROSS"],
                gross_missing=flags["GROSS_PENDING"],pending=flags["VBTS_PENDING"],auction=flags["AUCTION"],other=flags["METHOD_OR_LOCK"],
                missing=len(rows)-len(prices),positive=sum(v>0 for v in net),negative=sum(v<0 for v in net),
                no_known_block=len(screened),positive_no_known_block=sum(
                    returns(x["raw"])["net10"]>0 for x in screened))


def uncertainty(delta, width=5):
    """Descriptive paired circular block interval, fixed seed and width. No optimization."""
    n = len(delta)
    if n < width*4:
        return None
    starts=np.random.default_rng(20261230).integers(n, size=(4000,(n+width-1)//width,1))
    ix=((starts+np.arange(width))%n).reshape(4000,-1)[:,:n]
    return np.quantile(np.asarray(delta)[ix].mean(axis=1),[.025,.975]).tolist()


def compare_days(panel, trials):
    all_rows={k:[] for k in ("control","strict","removed","added")}
    test_rows={k:[] for k in all_rows}
    full={k:[] for k in ("strict","control")}
    same={k:[] for k in full}
    delta=[]
    examples=[]
    folds={}
    omitted=0
    changed=0
    index=set()
    schedule=set(panel["schedule"])
    prev_end=None
    for obj in panel["days"]:
        if obj["day"] in index or not obj["day"]<obj["end"]:
            raise ValueError("invalid decision date")
        index.add(obj["day"])
        if len({x["symbol"] for x in obj["rows"]})!=len(obj["rows"]):
            raise ValueError("duplicated stock")
        picks=select(obj["rows"])
        for k,seq in picks.items():
            all_rows[k].extend(seq)
        if not obj["fold"]:
            continue
        if obj["day"] not in schedule or (prev_end and prev_end>obj["day"]):
            raise ValueError("overlapping test")
        prev_end=obj["end"]
        for k,seq in picks.items():
            test_rows[k].extend(seq)
        if picks["control"] and not picks["strict"]:
            omitted+=1
        for row in picks["removed"]:
            if row["raw"] is not None:
                examples.append(dict(day=obj["day"],end=obj["end"],symbol=row["symbol"],
                    matches=row["matches"],net10=returns(row["raw"])["net10"],flags=row["flags"]))
        values={k:basket(picks[k]) for k in full}
        for k,v in values.items():
            if v is not None:
                full[k].append(v)
        if None in values.values():
            continue
        for k in same:
            same[k].append(values[k])
        diff=returns(values["strict"])["net10"]-returns(values["control"])["net10"]
        delta.append(diff)
        changed+=int(bool(picks["removed"]))
        folds.setdefault(str(obj["fold"]),[]).append(diff)
    prices={k:price_stats(raw) for k,raw in full.items()}
    peers=list(panel["sharpe"].values())
    control_sr=sharpe(returns(np.array(full["control"]))["net10"])
    if control_sr is not None:
        peers.append(control_sr)
    for k,seq in full.items():
        prices[k]["dsr"]=dsr(returns(np.array(seq))["net10"],peers,trials)
    proof=[r for r in examples if set(r["flags"]) <= {"VBTS_PENDING"}]
    proof.sort(key=lambda x:x["net10"])
    return dict(all={k:counts(v) for k,v in all_rows.items()},
                test={k:counts(v) for k,v in test_rows.items()},prices=prices,
                paired={k:price_stats(v) for k,v in same.items()},changed=changed,no_signal=omitted,
                paired_delta=float(np.mean(delta)) if delta else None,interval=uncertainty(delta),
                fold_delta={k:float(np.mean(v)) for k,v in folds.items()},
                best=proof[-1] if proof and proof[-1]["net10"]>0 else None,
                worst=proof[0] if proof and proof[0]["net10"]<0 else None)


def results(data):
    original=read(ORIGINAL)
    if (data["original"]!=digest(original) or data["evidence"]!="HISTORICAL_PROXY"
            or data["end"]!=original["source"]["end"] or data["live_days"]!=0
            or data["base_trials"]!=original["trials"]):
        raise ValueError("wrong study")
    trials = original["trials"]+len(HORIZONS)
    report = dict(trials=trials,hash=digest(data),rows=data["sample_rows"],
                  same_panel=data["sample_hash"]==original["sample_hash"],results={})
    if data["same_panel"] != report["same_panel"]:
        raise ValueError("mismatched panel identifier")
    for h in map(str,HORIZONS):
        panel=data["records"][h]
        if any(d["end"] > data["end"] or d["end"] != window(d["day"], int(h))[-1]
               or bool(d["fold"]) != (d["day"] in panel["schedule"]) for d in panel["days"]):
            raise ValueError("bad session assignment")
        stat=compare_days(panel,trials)
        base=original["results"][h]["SADE"]["prices"]
        match=stat["prices"]["strict"]
        expected=original["restrictions"][h]["SADE"]
        counts_strict=stat["all"]["strict"]
        keys = {"selected":"n", "PROXY":"prices", "CAPACITY":"capacity", "GROSS":"gross",
                "VBTS_PENDING":"pending","METHOD_OR_LOCK":"other","AUCTION":"auction"}
        stat["reproduced"] = (
            all(isclose(match[k],v,rel_tol=1e-12,abs_tol=1e-12) for k,v in base.items())
            and all(expected.get(k,0)==counts_strict[v] for k,v in keys.items())
        )
        if report["same_panel"] and not stat["reproduced"]:
            raise ValueError("failed 18/20 replay")
        report["results"][h]=stat
    return report


if __name__=="__main__":
    import json
    print(json.dumps(results(read(PAIR)),allow_nan=False,sort_keys=True))
