"""Point contributions for the existing daily close. No other portfolio or publication."""
import math

MODEL = "BIRLESIK-1"
START = "2026-12-30"
POLICY = dict(base=70, cmf=12, aroon=10, pivot=8, cmf_window=10, cmf_limit=.15,
              aroon_window=14, aroon_limit=50, precision=2)


def priority(x):
    return (x["hot"], not x["cross"], -x["volume_ratio"], -x["week"], x["symbol"])


def factors(bars):
    """Current and past bars only. Aroon ties use the most recent high/low."""
    import numpy as np
    if len(bars) < 15:
        return None
    a = np.asarray([[b.get(k) for k in ("h","l","c","v")] for b in bars[-15:]], dtype=float)
    if not np.isfinite(a).all():
        return None
    h,l,c,v = a.T
    if (l <= 0).any() or (v <= 0).any() or (c < l).any() or (c > h).any() or h[-2] == l[-2]:
        return None
    # A zero-range bar has no directional pressure, with volume still in the denominator.
    flow = np.divide(2*c-h-l,h-l,out=np.zeros_like(h),where=h>l)
    cmf = float(np.dot(flow[-10:],v[-10:])/v[-10:].sum())
    ar = float((np.argmin(l[::-1])-np.argmax(h[::-1]))*100/14)
    p = float((h[-2]+l[-2]+c[-2])/3)
    r1, r2 = float(2*p-l[-2]), float(p+h[-2]-l[-2])
    last = float(c[-1])
    room = 0. if last<p or last>=r2 else 1. if last<=r1 else (r2-last)/(r2-r1)
    return dict(cmf10=round(cmf,10),aroon14=round(ar,10),p=p,r1=r1,r2=r2,room=room)


def gate(row, bars, blocked):
    """Collect all vetoes. Unknown trading restrictions must never imply permission."""
    b = bars[-1] or {}
    reasons = row["failed"]
    if "daily" in row and b["h"] > b["prev"] * 1.08 + 1e-8 and "above8" not in reasons:
        reasons.append("INTRADAY_ABOVE8")
    if b.get("gross"):
        reasons.append("GROSS_SETTLEMENT")
    if b.get("method") == "TF" or (b.get("h") and b["h"] == b.get("l")):
        reasons.append("SINGLE_PRICE")
    if b.get("method") not in ("SI","PY","TF") or type(b.get("gross")) is not bool:
        reasons.append("METHOD_MISSING")
    if blocked is None:
        reasons.append("VBTS_PENDING")
    elif row["symbol"] in blocked:
        reasons.append("VBTS")
    values = factors(bars) if "sma8" in row else None
    if values is None and "sma8" in row:
        reasons.append("FACTOR_MISSING")
    row.update(method=b.get("method"),factors=values,base_score=None,yeni_faktor_score=None,birlesik_score=None,
               points=None,selected=False,decision_codes=[k.upper() for k in reasons])


def points(base, x):
    def scale(v,limit):
        return max(0.,min(1.,(v+limit)/(2*limit)))
    return dict(base=round(base*.70,2),
                cmf=round(12*scale(x["cmf10"],.15),2),
                aroon=round(10*scale(x["aroon14"],50),2),
                pivot=round(8*x["room"],2))


def order(rows, base_key, limit=5):
    """Encode the previous lexicographic priority as a percentile, then rank once."""
    eligible = sorted((r for r in rows if not r["failed"]),key=base_key)
    n = len(eligible)
    for i,r in enumerate(eligible):
        base = round(100*(1-i/max(n-1,1)),6)
        part = points(base,r["factors"])
        added = round(part["cmf"]+part["aroon"]+part["pivot"],2)
        r.update(base_rank=i+1,base_score=base,points=part,
                 yeni_faktor_score=round(added/0.30,6),birlesik_score=round(part["base"]+added,2))
    eligible.sort(key=lambda r:(-r["birlesik_score"],r["base_rank"],r["symbol"]))
    for rank,r in enumerate(eligible,1):
        r.update(rank=rank,selected=rank<=limit,decision_codes=["SELECTED" if rank<=limit else "RANK_LIMIT"])
    return [x["symbol"] for x in eligible[:limit]]


def verify(doc, base_key):
    """Cheap read-side verification of the score math, veto codes and ordering."""
    if doc["day"]<START or doc["model"]!=MODEL or doc["scoring"]!=POLICY or doc["evidence"]!="FORWARD_SCREEN":
        raise ValueError("score version")
    rows = doc["rows"]
    if len(rows)!=doc["universe"] or len({x["symbol"] for x in rows})!=len(rows):
        raise ValueError("score universe")
    clone = [dict(x) for x in rows]
    expected = order(clone,base_key)
    if expected!=doc["picks"] or len([r for r in rows if not r["failed"]])!=doc["eligible"]:
        raise ValueError("combined ranking")
    for row,test in zip(rows,clone):
        if row["failed"]:
            if (row["selected"] or row.get("rank") or row["decision_codes"]!=[s.upper() for s in row["failed"]]
                    or any(row[k] is not None for k in ("base_score","yeni_faktor_score","birlesik_score","points"))):
                raise ValueError("excluded security scored")
        elif (row!=test or row["gross"] or row["method"] not in ("SI","PY")
              or row["symbol"] in doc["measures"]["blocked"] or not math.isfinite(row["birlesik_score"])
              or not 0<=row["birlesik_score"]<=100):
            raise ValueError("score mismatch")


def checked_prices(snapshot, doc, now):
    """A delayed price may annotate a sealed pick. It cannot create or reorder one."""
    from datetime import datetime
    from feedback_store import digest
    from market_rules import intraday_open, prior_session, TZ
    end = datetime.fromisoformat(snapshot["bar_end"])
    quotes = snapshot["quotes"]
    if (snapshot["status"] != "PRICE_UPDATE" or snapshot["model"] != MODEL
            or not intraday_open(now) or doc["model"] != MODEL
            or snapshot["session"] != doc["target"] or doc["target"] != now.date().isoformat()
            or snapshot["prior_session"] != doc["day"] or doc["day"] != prior_session(now.date())
            or snapshot["source"] != digest(doc) or snapshot.get("candidates")
            or any(k in snapshot for k in ("picks","rows","technical"))
            or end.astimezone(TZ).date() != now.date() or not 0 <= (now-end).total_seconds() <= 2700
            or not quotes or not set(quotes).issubset(doc["picks"])
            or not all(math.isfinite(v) and v > 0 for v in quotes.values())):
        raise ValueError("unmatched intraday quote")
    return quotes
