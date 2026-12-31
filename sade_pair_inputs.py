"""Read-only sample for one prespecified ablation of the SADE-1 liquidity rule."""
import argparse
from pathlib import Path
import json

import numpy as np

from feedback_store import digest, read
from sade_series import ROOT, returns
from sade_study import TRAIN, HORIZONS, arms, exposure, folds, sharpe

ORIGINAL = ROOT/"docs/research/sade-2026-12-30.json.gz"


def sample(frame, source):
    """Retain only SADE-1 candidates, before the 18/20 test, and trial Sharpes."""
    original = read(ORIGINAL)
    if digest(original["source"]) != original["source_hash"] or source["end"] != original["source"]["end"]:
        raise ValueError("invalid comparison basis")
    calendar = sorted(source["markets"])[20:]
    if not all(source["markets"].values()) or source["markets"] != original["source"]["markets"]:
        raise ValueError("missing or revised session bulletin")
    frame = frame.sort_values(["day","symbol"])
    if frame.duplicated(["day","symbol"]).any():
        raise ValueError("duplicate date and ticker")
    fingerprint = digest(frame.to_json(orient="split",index=False,double_precision=15))
    groups = {d:x for d,x in frame.groupby("day") if len(x)>=5}
    records = {}
    for h in HORIZONS:
        eligible = {d for d,v in groups.items() if v[f"end{h}"].notna().any()}
        partitions = list(folds(calendar,h,eligible))
        test = {d:k for k,(_,ds) in enumerate(partitions,1) for d in ds}
        test_days = set(calendar[TRAIN+h:len(calendar)-h:h]).intersection(test)
        peers, selection = {}, []
        for day,b in groups.items():
            if day not in eligible:
                continue
            a = {k:v.to_numpy() for k,v in b.items()}
            # Same method, same market and momentum gates, same priority and max five.
            # Drop precisely the historical two-auction requirement in the control.
            common = (a["crossed"] & (a["rsi"]>=20) & (a["rsi"]<=80)
                      & (a["macd"]>0) & (a["week"]<.30) & a["method_known"])
            if not np.array_equal(common & (a["matches"]>=18),a["sade"]):
                raise ValueError("filter drift")
            ids = np.flatnonzero(common)
            ids = ids[np.lexsort((a["symbol"][ids],-a["gap21"][ids]))]
            if day in test_days:
                for name,score,chosen in arms(a):
                    raw = exposure(name,score,chosen,a[f"y{h}"])
                    if raw is not None:
                        peers.setdefault(name,[]).append(returns(raw)["net10"])
            if not len(ids):
                continue
            rows = []
            for i in ids:
                y = a[f"y{h}"][i]
                rows.append(dict(symbol=a["symbol"][i],matches=int(a["matches"][i]),
                                 raw=float(y) if np.isfinite(y) else None,
                                 flags=str(a[f"block{h}"][i]).split("|")))
            selection.append(dict(day=day,end=a[f"end{h}"][ids[0]],market=float(a["market"][0]),
                                  fold=test.get(day) if day in test_days else None,rows=rows))
        records[str(h)] = dict(days=selection, schedule=sorted(test_days),
                               sharpe={k:v for k,x in peers.items() if (v:=sharpe(x)) is not None})
    return dict(end=source["end"], source_hash=digest(source), sample_hash=fingerprint,
                same_panel=fingerprint==original["sample_hash"], original=digest(original),
                sample_rows=len(frame), securities=int(frame.symbol.nunique()),
                evidence="HISTORICAL_PROXY",live_days=0,base_trials=original["trials"],records=records)


if __name__=="__main__":
    from sade_panel import fetch
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",required=True,type=Path)
    dest=parser.parse_args().out
    data=sample(*fetch())
    print("PANEL",data["sample_hash"],data["sample_rows"],data["same_panel"])
    with dest.open("x",encoding="utf-8") as f:
        json.dump(dict(data=data,sha256=digest(data)),f,sort_keys=True,allow_nan=False)
