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
    signal = dict(drift_report(rows), day=day, snapshot=idx["digest"])
    write(home / "drift" / (day + "-" + idx["digest"][:12] + ".json"), signal)
    write(home / "drift.json", signal, replace=True)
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


def drift_report(rows):
    """Use only recorded forward outcomes, never mix replays into a drift alert."""
    forward = [r for r in rows if r["source"] == "TRUE_FORWARD"]
    ds = sorted(set(r["day"] for r in forward))
    result = dict(
        days=len(ds),
        minimum=40,
        state="RESEARCH",
        psi=None,
        calibration=None,
        window=20,
    )
    if len(ds) < 40:
        return result
    ref = [r for r in forward if r["day"] in ds[-40:-20]]
    recent = [r for r in forward if r["day"] in ds[-20:]]
    psi = {}
    for k in FEATURES:
        a, b = ([r["x"][k] for r in group] for group in (ref, recent))
        bins = np.r_[-np.inf, np.unique(np.quantile(a, [0.2, 0.4, 0.6, 0.8])), np.inf]
        if np.ptp(a) == 0:
            bins = np.array([-np.inf, a[0], np.nextafter(float(a[0]), np.inf), np.inf])

        def probs(x):
            freq = np.histogram(x, bins)[0] + 0.5
            return freq / freq.sum()

        p, q = probs(a), probs(b)
        psi[k] = float(np.sum((q - p) * np.log(q / p)))
    ic = []
    ret = []
    precision = []
    for d in ds[-20:]:
        group = [
            r for r in recent if r["day"] == d and r.get("rank") and r["y"]["feasible"]
        ]
        x = ric([-r["rank"] for r in group], [r["y"]["net"] for r in group])
        if x is not None:
            ic.append(x)
        selected = [r["y"] for r in group if r["selected"]]
        if len(selected) == 3:
            ret.append(mean([v["net"] for v in selected]))
            precision.append(mean([v["hit"] for v in selected]))

    def ratio(x):
        return (
            float(np.mean(x) / np.std(x, ddof=1))
            if len(x) > 1 and np.std(x, ddof=1) > 1e-12
            else None
        )

    watch = bool(
        max(psi.values()) > 0.25
        and len(ic) >= 10
        and mean(ic) < 0
        and len(ret) >= 10
        and mean(ret) < 0
    )
    return dict(
        result,
        state="QUARANTINED" if watch else "SHADOW",
        psi=psi,
        rank_ic=mean(ic),
        icir=ratio(ic),
        daily_sharpe=ratio(ret),
        expectancy=mean(ret),
        complete_baskets=len(ret),
        precision3=mean(precision),
        errors=dict(Counter(r["y"]["error"] for r in recent)),
    )
