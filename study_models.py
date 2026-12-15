"""Time-blocked model diagnostics. Predictions remain internal research outputs."""

import numpy as np
import pandas as pd
from scipy.special import expit
from study_scores import avg

FEATURES = [
    "daily_excess",
    "relative_20",
    "down_hit_rate",
    "down_excess",
    "volume_ratio",
    "mom5",
    "mom60",
    "down_beta",
    "beta",
    "corr60",
    "cmf",
    "atr",
    "atr_units",
    "distance_high",
    "persistence",
    "liquidity",
]


def logistic(x, y, z):
    """Fixed penalty Newton solver. Intercept unpenalized."""
    x = np.c_[np.ones(len(x)), x]
    coef = np.zeros(x.shape[1])
    penalty = np.diag([0.0] + [10.0] * (x.shape[1] - 1))
    for _ in range(25):
        prob = expit(x @ coef)
        h = x.T @ ((prob * (1 - prob))[:, None] * x) + penalty
        step = np.linalg.solve(h, x.T @ (prob - y) + penalty @ coef)
        coef -= step
        if np.max(np.abs(step)) < 1.0e-7:
            break
    return expit(np.c_[np.ones(len(z)), z] @ coef)


def test_models(p, b):
    p = p.copy()
    p["bm"] = p.day.map(b.close.shift(-1) / b.open.shift(-1) - 1)
    p["down"] = p.execution_market < 0
    p["positive"] = (p.net1 > 0).astype(float)
    p["beat"] = (p.net1 > p.bm).astype(float)
    p["down_positive"] = p.positive
    p["abs_move"] = p.net1.abs()
    p = p.dropna(subset=FEATURES)
    out = {}
    for target in ("positive", "beat", "down_positive", "net1", "abs_move"):
        rows = []
        folds = []
        coefs = []
        binary = target in ("positive", "beat", "down_positive")
        for i in range(620, len(b) - 63, 63):
            train = p[p.day < b.index[i - 2]].dropna(
                subset=["net1", "bm", "execution_market"]
            )
            test = p[p.day.isin(b.index[i : i + 63])].copy()
            if target == "down_positive":
                train = train[train.down]
            if len(train) < 150 or train[target].nunique() < 2 or test.empty:
                continue
            mu = train[FEATURES].mean()
            sd = train[FEATURES].std().replace(0, 1)
            x = ((train[FEATURES] - mu) / sd).clip(-6, 6).to_numpy()
            z = ((test[FEATURES] - mu) / sd).clip(-6, 6).to_numpy()
            y = train[target].to_numpy()
            if binary:
                test["pred"] = logistic(x, y, z)
            else:
                coef = np.linalg.solve(
                    x.T @ x + 100 * np.eye(x.shape[1]), x.T @ (y - y.mean())
                )
                test["pred"] = y.mean() + z @ coef
                coefs.append(coef)
            # Conditional evaluation only. Future down direction is never a feature.
            if target == "down_positive":
                test = test[test.down]
            test = test.dropna(subset=["net1", "bm", "execution_market"])
            if test.empty:
                continue
            test["null"] = y.mean()
            test["actual"] = test[target]
            err = (test.pred - test.actual).abs()
            base = (test.null - test.actual).abs()
            if binary:
                err = err**2
                base = base**2
            folds.append(float(err.mean() - base.mean()))
            rows.append(test[["day", "pred", "actual", "null"]])
        if not rows:
            continue
        r = pd.concat(rows, ignore_index=True)
        pred, act, ref = r.pred, r.actual, r.null
        record = dict(
            days=r.day.nunique(),
            samples=len(r),
            folds=len(folds),
            better_folds=sum(v < 0 for v in folds),
            model="L2 logistic" if binary else "Ridge",
            metric="Brier" if binary else "MAE",
            error=float(((pred - act).abs() ** (2 if binary else 1)).mean()),
            null_error=float(((ref - act).abs() ** (2 if binary else 1)).mean()),
        )
        if binary:
            record["bins"] = [
                dict(n=len(g), predicted=avg(g.pred), actual=avg(g.actual))
                for _, g in r.groupby(
                    pd.cut(pred, np.linspace(0, 1, 11), include_lowest=True),
                    observed=True,
                )
            ]
        else:
            record["mean_abs_coef"] = dict(
                zip(FEATURES, np.mean(np.abs(coefs), axis=0).tolist())
            )
        out[target] = record
    return out


def pattern_results(events, b):
    """Daily equal-weight cohorts. Bearish patterns are risk flags, no short sales."""
    events = events.loc[events.index >= b.index[int(len(b) * 0.75)]].copy()
    events = events.loc[events.index < b.index[-1]]

    def measure(g):
        # Incomplete baskets are missing, never backfilled with a different stock.
        cohort = g.groupby(level=0).net1.agg(["mean", "count", "size"])
        valid = cohort[cohort["size"] == cohort["count"]]
        return dict(
            signals=len(g),
            complete_days=len(valid),
            missing=len(cohort) - len(valid),
            mean=avg(valid["mean"]),
            hit=avg(valid["mean"] > 0),
        )

    out = {}
    for k in events:
        if not k.startswith(("bull", "bear")) or k.endswith(
            ("_cancelled", "_confirmed")
        ):
            continue
        condition = events["CMF 20"] & events["SMA 50"]
        if k.startswith("bear"):
            condition = ~events["CMF 20"] & ~events["SMA 50"]
        out[k] = {
            "raw": measure(events[events[k]]),
            "cancelled": int(events[k + "_cancelled"].sum()),
            "confirmed": measure(events[events[k + "_confirmed"]]),
            "confirmed_flow_trend": measure(
                events[events[k + "_confirmed"] & condition]
            ),
        }
    return out
