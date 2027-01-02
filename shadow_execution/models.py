"""Point-in-time research learners. Never exported to the Adaptive ML store."""

from collections import Counter
from itertools import groupby
from statistics import mean

import numpy as np
from scipy.stats import rankdata

from adaptive_ml.engine import archive
from adaptive_ml.inputs import CORE, training
from adaptive_ml.models import MIN_DAYS
from feedback_store import digest, instant, window
from market_rules import TZ
from research_race import qualifies, splits

from .capacity import ASOF, REFERENCE_DAY, ROOT


def targets(r):
    y = r["outcomes"][1]
    # Stop barrier and last take-profit touched on one daily bar: order unknown.
    touch = y["mae"] <= -0.01 + 1e-12
    ambiguous = touch and y["mfe"] >= 0.065 - 1e-12
    return {
        "up": int(y["close"] > y["open"]),
        "net": y["net"],
        "loss": int(y["net"] <= -0.03),
        "stop": None if ambiguous else int(touch),
        "utility": y["net"] - max(0, y["bm"]) + 0.5 * min(0, y["mae"]),
    }


def design(rows):
    # The nine original synchronous inputs also exist on the two pre-install dates.
    x = np.array([r["x"][: len(CORE)] for r in rows], dtype=float)
    if x.shape != (len(rows), len(CORE)) or not np.isfinite(x).all():
        raise ValueError("unavailable features")
    return x


def audit(rows, at):
    seen = set()
    for r in rows:
        k = r["day"], r["symbol"]
        y = r["outcomes"][1]
        if (
            k in seen
            or instant(r["cutoff"]).astimezone(TZ).date().isoformat() != k[0]
            or y["entry_day"] != window(k[0], 1)[0]
            or y["end"] != y["entry_day"]
            or y["status"] != "PROXY"
            or instant(y["available"]).astimezone(TZ).date().isoformat() < y["end"]
            or not instant(r["cutoff"]) < instant(y["available"]) < instant(at)
        ):
            raise ValueError("duplicate or noncausal training example")
        seen.add(k)
    return rows


def _fit(rows):
    import lightgbm as lgb

    rows = sorted(rows, key=lambda r: (r["day"], r["symbol"]))
    x = design(rows)
    ys = [targets(r) for r in rows]
    params = {
        "num_leaves": 7,
        "max_depth": 4,
        "min_data_in_leaf": 20,
        "lambda_l2": 10.0,
        "learning_rate": 0.05,
        "verbosity": -1,
        "num_threads": 1,
        "seed": 20261226,
        "deterministic": True,
        "force_col_wise": True,
    }
    estimators = {}
    for key in ("up", "net", "loss", "stop"):
        keep = [i for i, t in enumerate(ys) if t[key] is not None]
        values = [ys[i][key] for i in keep]
        if key != "net" and (min(values.count(0), values.count(1)) < 10):
            return None
        data = lgb.Dataset(x[keep], label=values, feature_name=list(CORE))
        params1 = dict(params, objective="regression" if key == "net" else "binary")
        estimators[key] = lgb.train(params1, data, num_boost_round=32)
    labels = []
    groups = []
    for _, g in groupby(rows, key=lambda r: r["day"]):
        u = [targets(r)["utility"] for r in g]
        groups.append(len(u))
        labels.extend(np.floor(8 * (rankdata(u) - 1) / len(u)).astype(int))
    rank = lgb.Dataset(x, label=labels, group=groups, feature_name=list(CORE))
    estimators["rank"] = lgb.train(
        dict(params, objective="lambdarank", eval_at=[5], lambdarank_truncation_level=8),
        rank,
        num_boost_round=32,
    )
    return estimators


def scores(bundle, rows):
    if not rows:
        return {}
    if len({r["day"] for r in rows}) != 1 or len({r["symbol"] for r in rows}) != len(rows):
        raise ValueError("score a single cross section")
    x = design(rows)
    pred = {k: model.predict(x, num_threads=1) for k, model in bundle.items()}
    return {r["symbol"]: {k: float(v[i]) for k, v in pred.items()} for i, r in enumerate(rows)}


def diagnostic(bundle, rows):
    errors = {k: [] for k in ("up", "net", "loss", "stop", "rank")}
    for day, g in groupby(sorted(rows, key=lambda r: r["day"]), key=lambda r: r["day"]):
        daily = list(g)
        p = scores(bundle, daily)
        for r in daily:
            truth = targets(r)
            for k in ("up", "loss", "stop", "net"):
                if truth[k] is not None:
                    e = abs(p[r["symbol"]][k] - truth[k])
                    errors[k].append(e if k == "net" else e * e)
        y = rankdata([targets(r)["utility"] for r in daily])
        z = rankdata([p[r["symbol"]]["rank"] for r in daily])
        if np.ptp(z) and np.ptp(y):
            errors["rank"].append(float(np.corrcoef(y, z)[0, 1]))
    return {k: {"n": len(v), "mean": mean(v) if v else None} for k, v in errors.items()}


def research(rows, at, vintage):
    audit(rows, at)
    ds = sorted({r["day"] for r in rows})
    counts = Counter()
    for r in rows:
        y = targets(r)
        counts.update(key for key in ("up", "loss", "stop") if y[key] == 1)
        counts["unknown_stop"] += y["stop"] is None
    status = {
        "mode": "SHADOW",
        "state": "COLLECTING",
        "days": len(ds),
        "labels": len(rows),
        "needs": MIN_DAYS,
        "counts": dict(counts),
        "qualifies": qualifies({"evidence": "SHADOW"}),
        "promoted": False,
    }
    if len(ds) < MIN_DAYS:
        return status, None
    cutoffs = {r["day"]: r["cutoff"] for r in rows}
    split = splits(ds)
    chunks = []
    for key, next_key in [("train", "validation"), ("validation", "oos"), ("oos", None)]:
        days = set(split[key])
        cutoff = cutoffs[split[next_key][0]] if next_key else at
        subset = [r for r in (vintage(cutoff) if next_key else rows) if r["day"] in days]
        audit(subset, cutoff)
        if {r["day"] for r in subset} != days:
            return dict(status, state="WAIT_MATURE_LABELS"), None
        chunks.append(subset)
    train, valid, test = chunks
    fixed = _fit(train)
    if fixed is None:
        return dict(status, state="WAIT_CLASSES"), None
    # Refit for prospective forecasts only after scoring untouched OOS dates.
    status.update(
        state="SHADOW_FIT",
        split=split,
        training_digest=digest(train),
        validation=diagnostic(fixed, valid),
        oos=diagnostic(fixed, test),
    )
    return status, _fit(rows)


def run(root=ROOT, day=REFERENCE_DAY, at=ASOF):
    book, _ = archive(root)

    def vintage(cutoff):
        return training(root, day, cutoff, book)[0]

    return research(vintage(at), at, vintage)
