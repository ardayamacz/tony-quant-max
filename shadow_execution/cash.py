"""Frozen counts and calibrated decisions are separate experiments."""

from statistics import mean

from feedback_store import instant, window
from market_rules import TZ
from weighted_sim import compound

from .bars import december
from .capacity import ROOT


def realised(records, at):
    """Prevent accidental use of the current session's future labels."""
    out = []
    keys = set()
    for r in records:
        if instant(r["available"]) >= instant(at):
            continue
        d = r["day"]
        if (
            instant(r["issued"]).astimezone(TZ).date().isoformat() != d
            or instant(r["available"]).astimezone(TZ).date().isoformat() < window(d, 1)[0]
            or not instant(r["issued"]) < instant(r["available"])
        ):
            raise ValueError("not an ex ante forecast")
        key = d, r["symbol"]
        if key in keys:
            raise ValueError("duplicate prediction")
        keys.add(key)
        out.append(r)
    return sorted(out, key=lambda r: (r["day"], r["symbol"]))


def bucket(p):
    if not 0 <= p <= 1:
        raise ValueError("bad probability")
    return min(9, int(10 * p))


def calibrate(history, at):
    observed = realised(history, at)
    ds = sorted({r["day"] for r in observed})[-60:]
    data = [r for r in observed if r["day"] in ds]
    if len(ds) < 20 or not data:
        return {"days": len(ds), "state": "COLLECTING", "bins": {}}
    prior = mean(r["up"] for r in data)
    brier = mean((r["prob"] - r["up"]) ** 2 for r in data)
    null = mean((prior - r["up"]) ** 2 for r in data)
    bins = {}
    for k in range(10):
        local = [r for r in data if bucket(r["prob"]) == k]
        if len(local) >= 20 and len({r["day"] for r in local}) >= 10:
            bins[k] = (sum(r["up"] for r in local) + 10 * prior) / (len(local) + 10)
    return {
        "days": len(ds),
        "state": "READY" if brier < null else "UNSKILLED",
        "brier": brier,
        "null_brier": null,
        "bins": bins,
    }


def choose(ordered, pred, cal, state):
    if state == "SELL" or cal["state"] != "READY":
        return 0
    for n, threshold in [(5, 0.65), (3, 0.58), (1, 0.52)]:
        if len(ordered) < n:
            continue
        passed = True
        for s in ordered[:n]:
            v = pred[s]
            prob = cal["bins"].get(bucket(v["up"]))
            if (
                prob is None
                or prob < threshold
                or v["net"] <= 0
                or v["loss"] >= 0.15
                or v["stop"] >= 0.5
            ):
                passed = False
                break
        if passed:
            return n
    return 0


def fixed(root=ROOT):
    result = {}
    data = december(root)
    for k in [5, 3, 1, 0]:
        returns = [sum(r["weight"] * r["net10"] / 100 for r in x["rows"][:k]) for x in data]
        alerts = [sum(bool(r["flags"]) for r in x["rows"][:k]) for x in data]
        equity = peak = 1.0
        draw = 0.0
        for v in returns:
            equity *= 1 + v
            peak = max(peak, equity)
            draw = min(draw, equity / peak - 1)
        result[str(k)] = {
            "days": len(returns),
            "net": compound(returns),
            "worst": min(returns),
            "drawdown": draw,
            "warning_rows": sum(alerts),
            "flagged_days": sum(x > 0 for x in alerts),
            "average_invested": mean(sum(r["weight"] for r in x["rows"][:k]) / 100 for x in data),
        }
    return result
