"""Only joint, closed measurements may move weights. Never reuse the offline trace live."""

from math import isfinite
from statistics import mean

from scipy.stats import rankdata

from feedback_store import instant, read, window
from market_rules import TZ
from research_race import MODELS

from .capacity import ROOT, close_time

HEADS = ("up", "net", "risk", "rank")


def performance(records, at, names=HEADS):
    known = {}
    for rec in records:
        if instant(rec["available"]) >= instant(at):
            continue
        d = rec["day"]
        released = instant(rec["available"]).astimezone(TZ).date().isoformat()
        decision = instant(at).astimezone(TZ).date().isoformat()
        if released < window(d, 1)[0] or d in known:
            raise ValueError("early or duplicate returns")
        if released >= decision:
            continue  # even fully closed one-day labels are embargoed for this session
        nets = [rec["net"].get(k) for k in names]
        if all(v is not None and isfinite(v) for v in nets):
            known[d] = nets
    days = sorted(known)[-60:]
    equal = 1 / len(names)
    weights = dict.fromkeys(names, equal)
    if len(days) >= 20:
        # A 20-observation half-life. Daily ranks avoid domination by a single outlier.
        decay = [0.5 ** ((len(days) - i - 1) / 20) for i in range(len(days))]
        ranks = [rankdata(known[d]) for d in days]
        points = [sum(a * b for a, b in zip(col, decay)) for col in zip(*ranks)]
        weights = {k: float(0.5 * equal + 0.5 * x / sum(points)) for k, x in zip(names, points)}
    return {"paired": len(known), "used": len(days), "active": len(days) >= 20, "weights": weights}


def orders(pred, weights):
    if not pred:
        return {}
    names = sorted(pred)
    raw = {k: [pred[s][k] for s in names] for k in ("up", "net", "rank")}
    raw["risk"] = [-(pred[s]["loss"] + 0.5 * pred[s]["stop"]) for s in names]
    if (
        set(weights) != set(raw)
        or abs(sum(weights.values()) - 1) > 1e-8
        or min(weights.values()) < 0
    ):
        raise ValueError("unexpected model weights")
    pct = {k: rankdata(v) / len(names) for k, v in raw.items()}
    pct["equal"] = sum(pct.values()) / len(HEADS)
    pct["weighted"] = sum(weights[k] * pct[k] for k in HEADS)
    return {k: [s for _, s in sorted(zip(-arr, names))][:5] for k, arr in pct.items()}


def historical(root=ROOT):
    trace = read(root / "research_v1/offline/race-trace.json.gz")
    trail = []
    results = []
    for stage in ["validation", "oos"]:
        for row in trace[stage]:
            d = row["day"]
            if trail and d <= trail[-1]["day"]:
                raise ValueError("nonchronological replay")
            # Earliest assumed release is the NEXT closing. Day of release never enters the fit.
            calculated = performance(trail, close_time(d), MODELS)
            returns = {k: row["books"][k].get("net") for k in MODELS}
            if stage == "oos" and all(v is not None for v in returns.values()):
                weighted = sum(returns[k] * w for k, w in calculated["weights"].items())
                results.append(
                    dict(day=d, equal=mean(returns.values()), weighted=weighted, **calculated)
                )
            trail.append({"day": d, "available": close_time(window(d, 1)[0]), "net": returns})
    return {
        "source": "OFFLINE_RACE_ONLY",
        "matched": len(results),
        "active": sum(r["active"] for r in results),
        "delta": mean(r["weighted"] - r["equal"] for r in results) if results else None,
        "rows": results,
    }
