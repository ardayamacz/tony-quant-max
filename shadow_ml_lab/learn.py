"""Frozen single-factor contrasts and downside forecasts. No tuning on the test dates."""

from collections import defaultdict
from datetime import date
from statistics import mean

import numpy as np
from scipy.stats import binomtest, rankdata

from adaptive_ml.inputs import CORE
from feedback_store import digest, instant
from market_rules import completed_session, net_return
from research_race import splits
from selection_lab import fit_binary, sigmoid
from shadow_execution.models import audit

from .protocol import FEATURES, REGISTRY

BINARY = {"hit", "severe", "dip_recovery", "stop_recovery"}
RESPONSES = tuple(REGISTRY["response_columns"])


def outcomes(row):
    """Labels, never features. A daily dip does not establish an actual intraday stop."""
    y = row["outcomes"][1]
    net, o, c = y["net"], y["open"], y["close"]
    prev = row["features"].get("close_try")
    if (
        not np.isfinite([net, o, c, y["bm"], y["mae"], y["mfe"]]).all()
        or min(o, c) <= 0
        or not 0 < int(REGISTRY["nominal_per_price_label"] / (o * 1.001)) <= y["capacity"]
        or y.get("gross_settlement")
        or y["mae"] > min(0, c / o - 1) + 1e-10
        or y["mfe"] < max(0, c / o - 1) - 1e-10
        or abs(net_return(o, c) - net) > 1e-10
        or (y["id"], y["symbol"], y["n"]) != (row["id"], row["symbol"], 1)
        or y["hit"] != (net > max(0, y["bm"]))
        or completed_session(instant(y["available"])) < y["end"]
    ):
        raise ValueError("unreconciled target")
    return {
        "hit": int(y["hit"]),
        "net": net,
        "downside": max(0, -net),
        "severe": int(net <= REGISTRY["severe"]),
        "adverse": max(0, -y["mae"]),
        "favorable": max(0, y["mfe"]),
        "gap": o / prev - 1 if prev and prev > 0 else None,
        "dip_recovery": int(c >= o) if y["mae"] <= REGISTRY["dip"] + 1e-12 else None,
        "stop_recovery": None,
        "hold_edge": None,
    }


def examples(raw, at, frozen, exits):
    audit(raw, at)
    out = []
    for r in sorted(raw, key=lambda x: (x["day"], x["symbol"])):
        d, s = r["day"], r["symbol"]
        y = outcomes(r)
        x = r["x"][: len(CORE)]
        if len(x) != len(CORE) or not np.isfinite(x).all():
            raise ValueError("bad core input")
        extra = {}
        seen = r["outcomes"][1]["available"]
        record = frozen.get(d)
        if record and instant(record["issued"]) < instant(at) and s in record["inputs"]:
            v = record["inputs"][s]
            if (
                v["id"] != r["id"]
                or not np.allclose(v["core"], x, rtol=0, atol=1e-12)
                or instant(record["issued"]) >= instant(r["outcomes"][1]["available"])
            ):
                raise ValueError("mismatched feature snapshot")
            extra = v["extra"]
            path = exits.get((d, s))
            if path and instant(path["seen"]) < instant(at):
                if (
                    not instant(record["issued"]) < instant(path["seen"])
                    or path["id"] != r["id"]
                    or (path["entry"], path["close"])
                    != (r["outcomes"][1]["open"], r["outcomes"][1]["close"])
                    or completed_session(instant(path["seen"])) < r["outcomes"][1]["end"]
                ):
                    raise ValueError("mismatched path label")
                seen = max(seen, path["seen"], key=instant)
                y.update(stop_recovery=path["stop_recovery"], hold_edge=path["hold_edge"])
        out.append(
            {
                "day": d,
                "symbol": s,
                "id": r["id"],
                "cutoff": r["cutoff"],
                "seen": seen,
                "outcome_day": r["outcomes"][1]["end"],
                "benchmark": r["outcomes"][1]["bm"],
                "core": x,
                "extra": extra,
                "y": y,
            }
        )
    return out


def daily_labels(data):
    """Keep the stock denominator and the number of market dates separate."""
    by_date = {}
    for r in data:
        stats = by_date.setdefault(
            r["day"],
            {
                "outcome": r["outcome_day"],
                "benchmark": r["benchmark"],
                "eligible": 0,
                "positive": 0,
                "hit": 0,
                "positive_below_or_equal_index": 0,
                "loss_2": 0,
                "loss_3": 0,
            },
        )
        if stats["outcome"] != r["outcome_day"] or stats["benchmark"] != r["benchmark"]:
            raise ValueError("conflicting daily market evidence")
        y = r["y"]
        stats["eligible"] += 1
        stats["positive"] += int(y["net"] > 0)
        stats["hit"] += y["hit"]
        stats["positive_below_or_equal_index"] += int(y["net"] > 0 and not y["hit"])
        stats["loss_2"] += int(y["net"] <= REGISTRY["second_stop"])
        stats["loss_3"] += y["severe"]
    return by_date


def label_counts(examples):
    return {
        k: {
            "observed": len(vals),
            "positive": sum(v > 0 for v in vals),
            "average": mean(vals) if vals else None,
        }
        for k in RESPONSES
        for vals in [[r["y"][k] for r in examples if r["y"][k] is not None]]
    }


def design(data, feature=None):
    x = np.asarray(
        [r["core"] + ([r["extra"][feature]] if feature else []) for r in data], dtype=float
    )
    if x.shape != (len(data), len(CORE) + int(feature is not None)) or not np.isfinite(x).all():
        raise ValueError("invalid design")
    return x


def estimate(data, name, feature=None, minimum=60):
    selected = [r for r in data if r["y"][name] is not None]
    if len({r["day"] for r in selected}) < minimum:
        return None
    x = design(selected, feature)
    y = np.array([r["y"][name] for r in selected], dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("invalid response")
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd[sd < 1e-10] = 1
    z = (x - mu) / sd
    if name in BINARY:
        if min(int(y.sum()), len(y) - int(y.sum())) < REGISTRY["min_class"]:
            return None
        coef = fit_binary(np.column_stack((np.ones(len(y)), z)), y)
    else:
        w = np.linalg.solve(z.T @ z + np.eye(z.shape[1]) * REGISTRY["ridge"], z.T @ (y - y.mean()))
        coef = [float(y.mean()), *w.tolist()]
    return {
        "response": name,
        "feature": feature,
        "mu": mu.tolist(),
        "sd": sd.tolist(),
        "coef": coef,
        "constant": float(y.mean()),
    }


def predict(model, data, explain=False):
    name = model["response"]
    z = (design(data, model["feature"]) - model["mu"]) / model["sd"]
    parts = z * np.array(model["coef"][1:])
    values = model["coef"][0] + parts.sum(axis=1)
    if name in BINARY:
        values = sigmoid(values)
    if name in ("downside", "adverse", "favorable"):
        values = np.maximum(values, 0.0)
    if not np.isfinite(values).all():
        raise ValueError("invalid score")
    if not explain:
        return values
    names = [*CORE] + ([model["feature"]] if model["feature"] else [])
    return values, [
        dict(sorted(zip(names, v.tolist()), key=lambda t: -abs(t[1]))[:3]) for v in parts
    ]


def diagnostic(model, data):
    if not model:
        return {"state": "INSUFFICIENT_TRAINING"}
    name = model["response"]
    sample = [r for r in data if r["y"][name] is not None]
    n = len({r["day"] for r in sample})
    if n < REGISTRY["validation"]:
        return {"state": "INSUFFICIENT_DATES", "days": n}
    pred = predict(model, sample)
    truth = np.array([r["y"][name] for r in sample])

    def metric(x):
        z = truth - x
        return float(np.mean(z * z if name in BINARY else abs(z)))

    daily = defaultdict(list)
    for r, a, b in zip(sample, pred, truth, strict=True):
        daily[r["day"]].append((a, b))
    ic = []
    for pairs in daily.values():
        x, y = map(rankdata, zip(*pairs))
        if np.ptp(x) and np.ptp(y):
            ic.append(float(np.corrcoef(x, y)[0, 1]))
    return {
        "state": "DIAGNOSTIC",
        "n": len(sample),
        "days": n,
        "metric": "Brier" if name in BINARY else "MAE",
        "error": metric(pred),
        "constant": metric(model["constant"]),
        "rank_ic": mean(ic) if ic else None,
        "ic_days": len(ic),
    }


def error_comparison(base, trial, data):
    """Within-day paired MAE, then one sign per ISO week to avoid treating stocks as days."""
    daily = defaultdict(list)
    for row, a, b in zip(data, predict(base, data), predict(trial, data), strict=True):
        actual = row["y"]["net"]
        daily[row["day"]].append(float(abs(b - actual) - abs(a - actual)))
    weeks = defaultdict(list)
    for d, values in daily.items():
        weeks[date.fromisoformat(d).isocalendar()[:2]].append(mean(values))
    effects = [mean(v) for v in weeks.values() if abs(mean(v)) > 1e-12]
    wins = sum(x < 0 for x in effects)
    return {
        "days": len(daily),
        "daily_error_delta": mean(mean(v) for v in daily.values()),
        "weeks": len(effects),
        "wins": wins,
        "p": float(binomtest(wins, len(effects)).pvalue) if effects else 1.0,
    }


def correct(results):
    """Holm over the full family. Missing experiments do not reduce the multiplicity cost."""
    ordered = sorted((v["test"]["p"], k) for k, v in results.items() if v["state"] == "DIAGNOSTIC")
    running = 0.0
    for i, (p, k) in enumerate(ordered):
        running = max(running, min(1.0, p * (REGISTRY["family_size"] - i)))
        results[k]["test"]["holm"] = running
    return results


def contrasts(chunks):
    """One additional feature per experiment. Identical rows for each control/treatment pair."""
    results = {}
    for key in FEATURES:
        actual = {
            part: [r for r in data if r["extra"].get(key) is not None]
            for part, data in chunks.items()
        }
        days = {part: len({r["day"] for r in data}) for part, data in actual.items()}
        if any(days[k] < REGISTRY[k] for k in days):
            results[key] = {"state": "INSUFFICIENT_DATES", "days": days}
            continue
        base, trial = (estimate(actual["train"], "net", f) for f in (None, key))
        result = {"state": "DIAGNOSTIC", "days": days}
        for part in ("validation", "test"):
            a, b = [diagnostic(m, actual[part]) for m in (base, trial)]
            result[part] = dict(
                core=a,
                with_feature=b,
                error_delta=b["error"] - a["error"],
                **error_comparison(base, trial, actual[part]),
            )
        results[key] = result
    return correct(results)


def assess(data, vintage):
    """Only use labels and revisions already available at each boundary; refit after diagnostics."""
    if len({(r["day"], r["symbol"]) for r in data}) != len(data):
        raise ValueError("duplicate stock date")
    day_to_cutoff = {}
    for r in data:
        if day_to_cutoff.setdefault(r["day"], r["cutoff"]) != r["cutoff"]:
            raise ValueError("mixed cutoffs")
    dates = sorted(day_to_cutoff)
    status = {
        "state": "COLLECTING",
        "days": len(dates),
        "labels": len(data),
        "needs": REGISTRY["minimum_days"],
        "counts": label_counts(data),
        "by_decision": daily_labels(data),
        "feature_tests": {
            k: {
                "state": "COLLECTING",
                "days": len({r["day"] for r in data if r["extra"].get(k) is not None}),
            }
            for k in FEATURES
        },
        "promoted": False,
    }
    if len(dates) < REGISTRY["minimum_days"]:
        return status, {}
    split = splits(dates)
    parts = {"train": split["train"], "validation": split["validation"], "test": split["oos"]}
    chunks = {}
    for key, next_key in (("train", "validation"), ("validation", "test"), ("test", None)):
        ds = set(parts[key])
        source = vintage(day_to_cutoff[parts[next_key][0]]) if next_key else data
        rows = [r for r in source if r["day"] in ds]
        if len({(r["day"], r["symbol"]) for r in rows}) != len(rows) or (
            next_key
            and any(instant(r["seen"]) >= instant(day_to_cutoff[parts[next_key][0]]) for r in rows)
        ):
            raise ValueError("noncausal fold")
        if {r["day"] for r in rows} != ds:
            return dict(status, state="WAIT_MATURE_LABELS"), {}
        chunks[key] = rows
    fixed = {k: estimate(chunks["train"], k) for k in RESPONSES}
    status.update(
        split=parts,
        hashes={k: digest(v) for k, v in chunks.items()},
        feature_tests=contrasts(chunks),
    )
    for part in ("validation", "test"):
        status[part] = {k: diagnostic(m, chunks[part]) for k, m in fixed.items()}
    fitted = {}
    for k in RESPONSES:
        if all(status[p][k]["state"] == "DIAGNOSTIC" for p in ("validation", "test")):
            model = estimate(data, k, minimum=REGISTRY["minimum_days"])
            if model:
                fitted[k] = model
    if not {"hit", "net", "downside", "severe"} <= fitted.keys():
        return dict(status, state="WAIT_CLASSES"), {}
    return dict(
        status, state="SHADOW_FIT", model_hash=digest(fitted), train_hash=digest(data)
    ), fitted


def forecast(models, inputs):
    if not models or not inputs:
        return {}, {}
    symbols = sorted(inputs)
    xs = [inputs[s] for s in symbols]
    scores = {s: {"drivers": {}} for s in symbols}
    for k, m in models.items():
        vals, drivers = predict(m, xs, explain=True)
        for s, v, drv in zip(symbols, vals, drivers, strict=True):
            scores[s][k] = float(v)
            scores[s]["drivers"][k] = drv
    for v in scores.values():
        v["utility"] = v["net"] - v["downside"]
    orders = {
        name: sorted(symbols, key=lambda s: (-scores[s][k], s))[:5]
        for name, k in (
            ("hit_only", "hit"),
            ("expected_net", "net"),
            ("net_less_downside", "utility"),
        )
    }
    orders["cash_if_nonpositive"] = [
        s for s in orders["net_less_downside"] if scores[s]["utility"] > 0
    ]
    return scores, orders
