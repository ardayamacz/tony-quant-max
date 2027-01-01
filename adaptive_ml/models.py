"""Small fixed contenders. Native, versioned text models only. No pickle, search or promotion."""

from collections import Counter
from itertools import groupby
from statistics import mean

import numpy as np
from scipy.stats import rankdata

from decision_dataset import SEED
from feedback_research import fit as fit_logit
from feedback_research import predict as predict_logit
from feedback_research import vector
from feedback_store import digest, instant
from research_race import splits

from .inputs import COLUMNS, CORE, check

MIN_DAYS = 102
EXPAND_AFTER = 50
PRIMARY = ("Logit L2", "LightGBM Ranker")
EXTRA = ("Random Forest", "XGBoost", "Regime L2", "Ensemble")


def design(rows):
    a = np.asarray([r["x"] for r in rows], dtype=float)
    check(
        a.shape == (len(rows), len(COLUMNS))
        and np.isfinite(a[:, : len(CORE)]).all()
        and not np.isinf(a).any(),
        "invalid model matrix",
    )
    return a


def label(r):
    return r["outcomes"][1]


def classes(rows):
    return min(Counter(label(r)["hit"] for r in rows).get(v, 0) for v in (True, False))


def relevance(rows):
    """Each trading day is one query. Only net winners beating XU100 get positive relevance."""
    groups, grades = [], []
    for _, group in groupby(rows, key=lambda r: r["day"]):
        y = [label(r) for r in group]
        groups.append(len(y))
        winners = [v["excess"] for v in y if v["hit"]]
        levels = iter(np.ceil(4 * rankdata(winners) / max(1, len(winners))).astype(int))
        grades.extend(int(next(levels)) if v["hit"] else 0 for v in y)
    check(len(groups) == len({r["day"] for r in rows}), "noncontiguous trading day")
    return grades, groups


def fit(rows, extended=False):
    import lightgbm as lgb

    rows = sorted(rows, key=lambda r: (r["day"], r["symbol"]))
    check(classes(rows) >= 10, "insufficient classes")
    x = design(rows)
    grade, groups = relevance(rows)
    params = {
        "learning_rate": 0.045,
        "num_leaves": 7,
        "max_depth": 4,
        "min_data_in_leaf": 40,
        "lambda_l2": 10.0,
        "seed": SEED,
        "num_threads": 1,
        "verbosity": -1,
        "deterministic": True,
        "force_col_wise": True,
    }
    ranker = lgb.train(
        dict(params, objective="lambdarank", metric="ndcg", eval_at=[5], lambdarank_truncation_level=8),
        lgb.Dataset(x, label=grade, group=groups, feature_name=list(COLUMNS)),
        num_boost_round=48,
    )
    bundle = {
        "logit": fit_logit(rows),
        "ranker": ranker.model_to_string(),
        "versions": {"lightgbm": lgb.__version__},
        "models": list(PRIMARY),
    }
    if extended:
        import xgboost as xgb

        y = np.asarray([label(r)["hit"] for r in rows], dtype=int)
        # LightGBM's native bagged, non-boosted random forest.
        forest = lgb.train(
            dict(
                params,
                objective="binary",
                boosting_type="rf",
                bagging_fraction=0.75,
                feature_fraction=0.65,
                bagging_freq=1,
            ),
            lgb.Dataset(x, label=y, feature_name=list(COLUMNS)),
            num_boost_round=48,
        )
        booster = xgb.train(
            {
                "objective": "binary:logistic",
                "max_depth": 3,
                "eta": 0.05,
                "min_child_weight": 12,
                "reg_lambda": 10,
                "nthread": 1,
                "seed": SEED,
                "tree_method": "hist",
            },
            xgb.DMatrix(x, label=y, nthread=1),
            num_boost_round=40,
        )
        regimes = {}
        for sign in (False, True):
            subset = [r for r in rows if (r["market"] < 0) == sign]
            if len({r["day"] for r in subset}) >= 15 and classes(subset) >= 10:
                regimes[str(sign)] = fit_logit(subset)
        bundle.update(
            forest=forest.model_to_string(),
            xgboost=booster.save_raw(raw_format="json").decode(),
            regimes=regimes,
            models=list(PRIMARY) + [EXTRA[0], EXTRA[1]],
        )
        if len(regimes) == 2:
            bundle["models"].append(EXTRA[2])
        bundle["models"].append(EXTRA[3])
        bundle["versions"]["xgboost"] = xgb.__version__
    return bundle


def load_models(bundle):
    import lightgbm as lgb

    check(bundle["versions"]["lightgbm"] == lgb.__version__, "LightGBM version changed")
    engines = {"ranker": lgb.Booster(model_str=bundle["ranker"])}
    if "forest" in bundle:
        import xgboost as xgb

        check(bundle["versions"]["xgboost"] == xgb.__version__, "XGBoost version changed")
        engines["forest"] = lgb.Booster(model_str=bundle["forest"])
        booster = xgb.Booster(params={"nthread": 1})
        booster.load_model(bytearray(bundle["xgboost"].encode()))
        engines["xgb"] = booster
    return engines


def scores(bundle, engines, rows):
    check(
        len({r["day"] for r in rows}) == 1 and len({r["symbol"] for r in rows}) == len(rows),
        "mixed or duplicate candidates",
    )
    x = design(rows)
    result = {
        PRIMARY[0]: np.array([predict_logit(bundle["logit"], r) for r in rows]),
        PRIMARY[1]: engines["ranker"].predict(x, num_threads=1),
    }
    if "forest" in engines:
        result[EXTRA[0]] = engines["forest"].predict(x, num_threads=1)
        result[EXTRA[1]] = engines["xgb"].inplace_predict(x)
        if EXTRA[2] in bundle["models"]:
            result[EXTRA[2]] = np.array(
                [predict_logit(bundle["regimes"][str(r["market"] < 0)], r) for r in rows]
            )
        result[EXTRA[3]] = np.mean([rankdata(v) / len(v) for v in result.values()], axis=0)
    check(list(result) == bundle["models"] and np.isfinite(list(result.values())).all(), "invalid forecast")
    return result


def choose(bundle, rows):
    """Accept only the ex-ante candidate pool. A realized label cannot change the order."""
    if not rows:
        return {m: [] for m in bundle["models"]}
    engines = load_models(bundle)
    picks = {}
    for m, score in scores(bundle, engines, rows).items():
        order = sorted(range(len(rows)), key=lambda i: (-float(score[i]), rows[i]["symbol"]))[:5]
        result = []
        if m == PRIMARY[1]:
            importance = engines["ranker"].predict(design(rows)[order], pred_contrib=True, num_threads=1)
        for j, i in enumerate(order):
            r = rows[i]
            rec = {"symbol": r["symbol"], "id": r["id"], "score": float(score[i])}
            if m == PRIMARY[1]:
                weights = dict(zip(COLUMNS, importance[j, :-1], strict=True))
            elif m == PRIMARY[0]:
                model = bundle["logit"]
                z = (np.asarray(vector(r)) - model["mu"]) / model["scale"]
                weights = dict(zip(CORE, z * np.array(model["coef"][1:]), strict=True))
            else:
                weights = {}
            rec["drivers"] = {
                k: round(float(w), 6) for k, w in sorted(weights.items(), key=lambda z: -abs(z[1]))[:3]
            }
            result.append(rec)
        picks[m] = result
    return picks


def diagnostic(bundle, rows):
    """Label-conditional discrimination only. No hindsight-tradable top five or portfolio P&L."""
    engines = load_models(bundle)
    ic = {m: [] for m in bundle["models"]}
    brier = []
    null = []
    for _, g in groupby(sorted(rows, key=lambda r: r["day"]), key=lambda r: r["day"]):
        group = list(g)
        truth = np.array([label(r)["hit"] for r in group], dtype=float)
        ret = rankdata([label(r)["net"] for r in group])
        for name, v in scores(bundle, engines, group).items():
            if np.ptp(ret) and np.ptp(v):
                ic[name].append(float(np.corrcoef(rankdata(v), ret)[0, 1]))
            if name == PRIMARY[0]:
                brier.extend(((v - truth) ** 2).tolist())
                null.extend(((bundle["logit"]["prior"] - truth) ** 2).tolist())
    return {
        "rows": len(rows),
        "days": len({r["day"] for r in rows}),
        "rank_ic": {k: {"days": len(v), "mean": mean(v) if v else None} for k, v in ic.items()},
        "logit_brier": mean(brier),
        "constant_brier": mean(null),
    }


def weekly(rows, at, history, extended=False):
    """Expanding chronological walk-forward. Re-read the vintage at each boundary."""
    dates = sorted({r["day"] for r in rows})
    if len(dates) < MIN_DAYS:
        return None
    split = splits(dates)
    boundaries = {r["day"]: r["cutoff"] for r in rows}
    segments = []
    for name, following, minimum in (
        ("train", "validation", 60),
        ("validation", "oos", 20),
        ("oos", None, 20),
    ):
        cutoff = boundaries[split[following][0]] if following else at
        data = history(cutoff) if following else rows
        days = set(split[name])
        chunk = [r for r in data if r["day"] in days]
        check(all(instant(label(r)["available"]) < instant(cutoff) for r in chunk), "future label")
        if len({r["day"] for r in chunk}) < minimum:
            return None
        segments.append(chunk)
    train, valid, oos = segments
    if classes(train) < 10:
        return None
    frozen = fit(train, extended)
    audit = {
        "split": split,
        "inputs": [digest(s) for s in segments],
        "validation": diagnostic(frozen, valid),
        "oos": diagnostic(frozen, oos),
    }
    # Prospective refit is separate from diagnostics, without hyperparameter or winner selection.
    return {
        "asof": at,
        "days": len(dates),
        "examples": len(rows),
        "training_digest": digest(rows),
        "columns": list(COLUMNS),
        "seed": SEED,
        "audit": audit,
        "bundle": fit(rows, extended),
        "promoted": False,
    }
