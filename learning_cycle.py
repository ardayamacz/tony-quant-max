"""Append weekly supervised evidence, refit at most monthly, never update production."""

from collections import Counter
import os
import numpy as np
from decision_dataset import AREA, ROOT, samples, FEATURES, SEED
from feedback_store import digest, read
from selection_watch import write, load
from research_race import splits, ric, mean


def ridge(records, dates, root, version):
    # Expanding monthly refit with an independent knowledge boundary at each split.
    periods = splits(dates)

    def cutoff(part):
        return read(root / "feedback_v1" / f"prediction-{periods[part][0]}.json.gz")[
            "cutoff"
        ]

    def collect(part, stamp):
        return [r for r in samples(root, stamp) if r["day"] in periods[part]]

    train = collect("train", cutoff("validation"))
    valid = collect("validation", cutoff("oos"))
    test = [r for r in records if r["day"] in periods["oos"]]
    if len(set(r["day"] for r in train)) < 60 or not valid or not test:
        return dict(reason="PIT_HISTORY_SHORT", state="RESEARCH")

    def design(rows):
        return np.array([[r["x"][k] for k in FEATURES] for r in rows])

    x = design(train)
    mu = x.mean(0)
    sd = np.maximum(x.std(0), 1e-8)
    z = (x - mu) / sd
    y = np.array([r["y"]["net"] for r in train])
    coef = np.linalg.solve(z.T @ z + 20 * np.eye(z.shape[1]), z.T @ (y - y.mean()))

    def assess(rows):
        pred = (design(rows) - mu) / sd @ coef + y.mean()
        ret = np.array([r["y"]["net"] for r in rows])
        day = np.array([r["day"] for r in rows])
        return dict(
            n=len(rows),
            mse=float(np.mean((ret - pred) ** 2)),
            rank_ic=mean(
                [ric(pred[day == d], ret[day == d]) for d in sorted(set(day))]
            ),
        )

    return dict(
        state="OOS_EVALUATED",
        version=version,
        seed=SEED,
        train_days=periods["train"],
        validation=assess(valid),
        oos=assess(test),
        inputs=digest(train),
        mean=mu.tolist(),
        sd=sd.tolist(),
        coef=coef.tolist(),
        intercept=float(y.mean()),
        features=list(FEATURES),
        alpha=20,
        promoted=False,
    )


def weekly(root=ROOT):
    home = root / AREA
    idx = load(home / "index.json")
    s = load(root / "feedback.json")
    if (
        not idx
        or any(idx.get(k) != s.get(k) for k in ("day", "seen", "run"))
        or s["issues"]
    ):
        raise ValueError("unpaired weekly snapshot")
    day = idx["day"]
    label = day[:7]
    rows = list(samples(root, s["seen"]))
    days = sorted({r["day"] for r in rows})
    vintage = home / "weeks" / (day + "-" + idx["digest"][:12] + ".json")
    if vintage.exists():
        return load(vintage)
    fit = home / "models" / (label + ".json")
    if len(days) >= 102 and not fit.exists():
        result = ridge(rows, days, root, label)
        if result["state"] == "OOS_EVALUATED":
            write(
                fit, dict(result, run=idx["run"], commit=os.environ.get("GITHUB_SHA"))
            )
    rec = dict(
        day=day,
        run=idx["run"],
        observations=len(rows),
        distinct_days=len(days),
        needs=102,
        state="RESEARCH" if not fit.exists() else "OOS_EVALUATED",
        model=label if fit.exists() else None,
        errors=dict(Counter(r["y"]["error"] for r in rows)),
        hypotheses=s["hypotheses"],
        snapshot=idx["digest"],
        review=dict(month=label, forward=s["forward"], promoted=False),
    )
    write(vintage, rec)
    return rec
