"""Forward-only feedback diagnostics. Never promotes, edits a signal or sends an order."""

import math
import random
from collections import Counter, defaultdict
from statistics import mean

import numpy as np
from scipy.stats import rankdata

from feedback_store import CAPITAL, FEATURES, HORIZONS, digest, instant
from selection_lab import fit_binary, sigmoid

MIN_TRAIN, VALID, TEST = 60, 20, 20
KNOWN_SKIP = {"GROSS_SETTLEMENT", "LOCKED"}
EXCLUDED = {
    "not_fresh",
    "corporate_action_or_anomaly",
    "reference_mismatch",
    "invalid_liquidity",
    "history_or_alignment",
    "too_few_down_sessions",
    "nonfinite",
}


def groups(rows):
    by_day = defaultdict(list)
    for r in rows:
        by_day[r["day"]].append(r)
    return dict(sorted(by_day.items()))


def obs(row, n=1):
    return row["outcomes"].get(n, {})


def avg(x):
    arr = list(x)
    return mean(arr) if arr else None


def top(rows):
    return sorted((r for r in rows if r.get("rank")), key=lambda r: r["rank"])


def stats(rows, n=1):
    done = [obs(r, n) for r in rows if obs(r, n).get("status") == "PROXY"]
    return dict(
        total=len(rows),
        valid=len(done),
        net=avg(x["net"] for x in done),
        excess=avg(x["excess"] for x in done),
        positive=avg(x["net"] > 0 for x in done),
        success=avg(x["hit"] for x in done),
        mae=avg(x["mae"] for x in done),
        mfe=avg(x["mfe"] for x in done),
        draw=avg(x["drawdown"] for x in done),
    )


def rank_metrics(rows, n=1):
    ordered = top(rows)
    available = [r for r in ordered if "net" in obs(r, n)]
    m = len(available)
    out = {"ranked": len(ordered), "measured": m, "ic": None}
    if m < 2:
        return out
    scores = rankdata([r["score"] for r in available])
    returns = rankdata([obs(r, n)["net"] for r in available])
    if np.ptp(scores) and np.ptp(returns):
        out["ic"] = float(np.corrcoef(scores, returns)[0, 1])
    # Fixed K: never let a missing target promote the next stock.
    relevance = [int(obs(r, n).get("hit", False)) for r in ordered]

    def dcg(a):
        return sum(v / math.log2(i + 2) for i, v in enumerate(a))

    for k in (3, 5, 10, 20):
        if len(ordered) >= k and all("net" in obs(r, n) for r in ordered[:k]):
            out[f"precision{k}"] = mean(relevance[:k])
            ideal = dcg(sorted(relevance, reverse=True)[:k])
            if m == len(ordered) and ideal:
                out[f"ndcg{k}"] = dcg(relevance[:k]) / ideal
    return out


def filter_cost(rows, n=1):
    counts = Counter()
    sole = defaultdict(list)
    for r in rows:
        for name in r["failed"]:
            counts[name] += 1
        if len(r["failed"]) == 1:
            sole[r["failed"][0]].append(r)
    result = []
    for name, count in sorted(counts.items()):
        subset = sole[name]
        if name in EXCLUDED:
            result.append(dict(gate=name, count=count, sole=len(subset), valid=0))
            continue
        outcomes = [obs(r, n) for r in subset if "net" in obs(r, n)]
        gains = sum(max(0, x["net"]) for x in outcomes)
        losses = -sum(min(0, x["net"]) for x in outcomes)
        result.append(
            dict(
                gate=name,
                count=count,
                sole=len(subset),
                valid=len(outcomes),
                wins=sum(x["net"] > 0 for x in outcomes),
                losses=sum(x["net"] < 0 for x in outcomes),
                avoided=losses,
                missed=gains,
                contribution=(losses - gains) / len(outcomes) if outcomes else None,
                rejection_error=avg(x["hit"] for x in outcomes),
                mae=avg(x["mae"] for x in outcomes),
            )
        )
    return result


def baskets(universe):
    ranked = top(universe)
    day = universe[0]["day"]

    def pick(pool, field):
        return sorted(pool, key=lambda r: (-field(r), r["symbol"]))[:3]

    liquid = [
        r
        for r in universe
        if r.get("discovery") or r.get("features", {}).get("median_turnover_try", 0) >= 1e7
    ]
    liquid.sort(key=lambda r: r["symbol"])
    # The dated discovery pool was itself filtered; it is a separate universe.
    by_symbol = {r["symbol"]: r for r in ranked}
    ret = {
        "BASE": ranked[:3],
        "NEXT": ranked[3:6],
        "TOP5": ranked[:5],
        "TOP10": ranked[:10],
        "TOP20": ranked[:20],
        "RANKED": ranked,
        "RS": pick(ranked, lambda r: r["features"]["relative_20"]),
        "PULLBACK": pick(
            ranked, lambda r: r["features"]["relative_20"] - r["features"]["daily_return"]
        ),
        "LIQUID": liquid,
        "RANDOM": random.Random(day).sample(liquid, min(3, len(liquid))),
        "PRE": pick(
            [r for r in liquid if "daily_excess" in r["features"]],
            lambda r: r["features"]["daily_excess"],
        ),
        "POST": pick(ranked, lambda r: r["features"]["daily_excess"]),
    }
    # A pre-filter baseline requires individual pre-filter factors for the whole liquid pool.
    if any("daily_excess" not in r["features"] for r in liquid):
        del ret["PRE"]
    # Avoid comparing a partial top-K as a full basket.
    for key, k in (("NEXT", 3), ("TOP5", 5), ("TOP10", 10), ("TOP20", 20)):
        if len(ret[key]) < k:
            del ret[key]
    for key, syms in universe[0]["trial"].items():
        if key != "BASE" and all(s in by_symbol for s in syms):
            ret[key] = [by_symbol[s] for s in syms]
    return ret


def simulate(rows, n=1, capital=CAPITAL):
    """Equal cash per slot; preserve unavailable exits, distinguish abstention and cash."""
    if not rows:
        return dict(status="ABSTAIN", net=0.0, active=0)
    allocation = capital / len(rows)
    pnl = 0.0
    active = 0
    for r in rows:
        y = obs(r, n)
        if y.get("status") in KNOWN_SKIP and (n == 1 or y["status"] == "GROSS_SETTLEMENT"):
            continue
        if "net" not in y:
            return dict(status=y.get("status", "PENDING"), net=None, active=None)
        qty = math.floor(allocation / (y["open"] * 1.001))
        if qty > y["capacity"]:
            return dict(status="CAPACITY", net=None, active=None)
        if qty:
            active += 1
            pnl += qty * (y["close"] * 0.999 - y["open"] * 1.001)
    return dict(status="PROXY" if active else "CASH", net=pnl / capital, active=active)


def diagnostics(rows):
    signals = groups(rows)
    rank = []
    compare = []
    segments = []
    for d, universe in signals.items():
        ranked = top(universe)
        for n in HORIZONS:
            if not any(obs(r, n) for r in universe):
                continue
            rank.append(dict(day=d, h=n, **rank_metrics(universe, n)))
            for k, choice in baskets(universe).items():
                compare.append(
                    dict(
                        day=d,
                        h=n,
                        key=k,
                        symbols=[r["symbol"] for r in choice] if len(choice) < 25 else [],
                        size=len(choice),
                        **simulate(choice, n),
                    )
                )
            for lo, hi in [(1, 3), (4, 6), (7, 10), (11, 20), (21, 30), (31, 50), (51, 9999)]:
                pool = [r for r in ranked if lo <= r["rank"] <= hi]
                if pool:
                    segments.append(dict(day=d, h=n, band=f"{lo}–{hi}", **stats(pool, n)))
    selected = [r for r in rows if r["selected"]]
    others = [r for r in rows if r["status"] in ("NEAR", "BELOW_CAP")]
    buckets = {
        str(h): dict(base=stats(selected, h), others=stats(others, h), filters=filter_cost(rows, h))
        for h in HORIZONS
    }
    return dict(rank=rank, baskets=compare, segments=segments, groups=buckets)


def vector(row):
    f = row["features"]
    x = [float(f[k]) for k in FEATURES]
    x[-1] = math.log1p(x[-1])
    m = row["market"]
    x.extend((m, min(m, 0) * f["down_hit_rate"], max(m, 0) * f["relative_20"]))
    if not np.isfinite(x).all():
        raise ValueError("invalid training feature")
    return x


def usable(row):
    return (
        row["source"] in ("TRUE_FORWARD", "ARCHIVED_DECISION")
        and not set(row["failed"]) & EXCLUDED
        and "liquidity" not in row["failed"]
        and set(FEATURES) <= row["features"].keys()
    )


def dataset(rows, cutoff):
    seen = set()
    for r in rows:
        y = obs(r)
        if not usable(r) or y.get("status") != "PROXY":
            continue
        if not (
            instant(r["recorded"]) <= instant(y["available"]) < instant(cutoff)
            and y["end"] == r["target"]
            and y["end"] > r["day"]
            and y["n"] == 1
        ):
            continue
        if r["id"] in seen:
            raise ValueError("duplicate training label")
        seen.add(r["id"])
        yield r


def fit(data):
    x = np.array([vector(r) for r in data])
    mu = x.mean(0)
    scale = x.std(0).clip(0.0001)
    z = np.column_stack((np.ones(len(x)), (x - mu) / scale))
    y = np.array([obs(r)["hit"] for r in data], dtype=float)
    return dict(mu=mu.tolist(), scale=scale.tolist(), coef=fit_binary(z, y), prior=float(y.mean()))


def predict(model, r):
    z = (np.array(vector(r)) - model["mu"]) / model["scale"]
    return float(sigmoid(np.dot(np.r_[1.0, z], model["coef"])))


def validate(model, days, sets):
    """Evaluate fixed parameters without retuning, reporting eligible-label coverage."""
    brier = []
    prior = []
    paired = []
    loss = []
    overlap = []
    for d in days:
        ranked = top(sets[d])
        if not ranked:
            continue
        scores = {r["id"]: predict(model, r) for r in ranked}
        for r in ranked:
            y = obs(r)
            if "net" in y:
                brier.append((scores[r["id"]] - y["hit"]) ** 2)
                prior.append((model["prior"] - y["hit"]) ** 2)
        trial = sorted(ranked, key=lambda r: -scores[r["id"]])[:3]
        base = ranked[:3]
        a, b = simulate(base), simulate(trial)
        if a["net"] is not None and b["net"] is not None:
            paired.append(b["net"] - a["net"])
            loss.append(int(b["net"] <= -0.03) - int(a["net"] <= -0.03))
            overlap.append({r["id"] for r in base} != {r["id"] for r in trial})
    return dict(
        n=len(paired),
        delta=avg(paired),
        loss_delta=avg(loss),
        changed=sum(overlap),
        brier=avg(brier),
        null=avg(prior),
        examples=len(brier),
    )


def challenger(rows, cutoff, *, offline=True):
    """A fixed L2 logit. Past revisions arriving after validation start cannot train this fit."""
    from market_rules import FEE, TZ
    from feedback_store import window

    rows = [
        r
        for r in rows
        if r["source"] == "TRUE_FORWARD"
        and instant(r["cutoff"]) <= instant(r["recorded"])
        and instant(r["recorded"]).astimezone(TZ).date().isoformat() < r["target"]
        and r["target"] == window(r["day"], 1)[0]
    ]
    data = [
        r
        for r in dataset(rows, cutoff)
        if instant(r["recorded"]) < instant(obs(r)["available"])
        and 0 < math.floor(10000 / (obs(r)["open"] * (1 + FEE))) <= obs(r)["capacity"]
    ]
    sets = groups([r for r in rows if usable(r) and instant(r["recorded"]) < instant(cutoff)])
    days = sorted({r["day"] for r in data})
    result = dict(
        status="COLLECTING",
        days=len(days),
        labels=len(data),
        requires=MIN_TRAIN + VALID + TEST + 2,
        version="feedback-logit-v1",
        promoted=False,
    )
    if not offline or len(days) < result["requires"]:
        return result
    test = days[-TEST:]
    valid = days[-TEST - VALID - 1 : -TEST - 1]
    boundary = min(instant(r["cutoff"]) for r in sets[valid[0]])
    train = [
        r
        for r in data
        if r["day"] < valid[0] and r["target"] < valid[0] and instant(obs(r)["available"]) < boundary
    ]
    before_test = min(instant(r["cutoff"]) for r in sets[test[0]])
    matured = {
        r["day"] for r in data if r["day"] in valid and instant(obs(r)["available"]) < before_test
    }
    if len(groups(train)) < MIN_TRAIN or len(matured) != VALID:
        return result
    try:
        model = fit(train)
    except ValueError:
        return dict(result, status="INSUFFICIENT_CLASSES")
    # Strictly only the labels available when the OOS interval began.
    complete = {r["id"] for r in data}

    def view(dates, when):
        return {
            d: [
                r
                if r["id"] in complete and instant(obs(r)["available"]) < when
                else dict(r, outcomes={})
                for r in sets[d]
            ]
            for d in dates
        }

    a = validate(model, valid, view(valid, before_test))
    b = validate(model, test, view(test, instant(cutoff)))
    z = (np.array([vector(r) for r in data if r["day"] in test]) - model["mu"]) / model["scale"]
    drift = float(abs(z.mean(0)).max())
    accepted = (
        all(
            m["n"] >= 15
            and m["changed"] >= 5
            and m["delta"] > 0
            and m["loss_delta"] <= 0
            and m["brier"] is not None
            and m["brier"] < m["null"]
            for m in [a, b]
        )
        and drift < 1.0
    )
    return dict(
        result,
        status="SHADOW" if accepted else "RESEARCH_ONLY",
        model=model,
        train_end=max(r["target"] for r in train),
        train_rows=len(train),
        manifest=digest(sorted((r["id"], obs(r)["available"], obs(r)["hit"]) for r in train)),
        validation=[valid[0], valid[-1], a],
        oos=[test[0], test[-1], b],
        drift=drift,
    )
