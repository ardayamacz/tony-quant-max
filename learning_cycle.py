"""Append weekly supervised evidence, refit at most monthly, never update production."""

from collections import Counter
import os
import numpy as np
from decision_dataset import AREA, ROOT, samples, FEATURES, SEED
from feedback_store import digest, read, instant, ledger, freeze, utc
from selection_watch import write, load
from research_race import splits, ric, mean, forward_report


def eligible(r):
    return r["source"] == "TRUE_FORWARD" and r["y"]["feasible"] and r["y"]["status"] == "PROXY"


def ridge(records, dates, root, version):
    # Expanding monthly refit with an independent knowledge boundary at each split.
    periods = splits(dates)

    def cutoff(part):
        return read(root / "feedback_v1" / f"prediction-{periods[part][0]}.json.gz")[
            "cutoff"
        ]

    def collect(part, stamp):
        return [r for r in samples(root, stamp) if eligible(r) and r["day"] in periods[part]]

    train = collect("train", cutoff("validation"))
    valid = collect("validation", cutoff("oos"))
    test = [r for r in records if eligible(r) and r["day"] in periods["oos"]]
    if any(
        len({r["day"] for r in group}) < required
        for group, required in ((train, 60), (valid, 20), (test, 20))
    ):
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


def weekly_errors(root, rows, day, seen):
    """Five most recent completed labels. Attribution is descriptive and may overlap."""
    from collections import defaultdict
    from decision_dataset import reasons
    from market_rules import prior_session
    from datetime import date
    from feedback_store import ledger, window

    days = []
    d = day
    for _ in range(5):
        d = prior_session(date.fromisoformat(d))
        days.append(d)
    rules = defaultdict(list)
    labels = []
    counts = Counter()
    for r in rows:
        if r["day"] not in days:
            continue
        y = r["y"]
        counts[y["error"]] += 1
        if y["error"] in ("FN_CANDIDATE", "FP", "CAPACITY"):
            labels.append(
                dict(
                    id=r["id"],
                    day=r["day"],
                    symbol=r["symbol"],
                    source=r["source"],
                    error=y["error"],
                    codes=y["reasons"],
                )
            )
        if not r["selected"] and y["feasible"]:
            for code in y["reasons"]:
                rules[code].append(y["net"])
    excluded = Counter()
    pending = 0
    observed = set()
    for r in ledger(root / "feedback_v1", day, seen, limit=6, horizons=(1,)):
        if r["day"] not in days:
            continue
        observed.add(r["day"])
        y = r["outcomes"].get(1)
        if not y or instant(y["available"]) >= instant(seen):
            pending += 1
        elif y["status"] != "PROXY":
            excluded[y["status"]] += 1
        elif "DATA_MISSING" in reasons(r, {}):
            excluded["DATA_MISSING"] += 1
    desk = root / AREA / "desk"
    reviews = {}
    outstanding = []
    plans = [desk / f"plan-{day}.json.gz", desk.parent / "offline" / "desk-replay.json"]
    for path in plans:
        if not path.is_file():
            continue
        plan = read(path) if path.suffix == ".gz" else load(path)
        if plan["day"] != day or instant(plan.get("recorded", plan["source"])) > instant(seen):
            continue
        for row in plan["rows"]:
            codes = reasons({}, {}, row)
            if "PRIOR_HIGH_DISTANCE" in codes:
                outstanding.append(
                    dict(
                        symbol=row["symbol"],
                        kind=plan["kind"],
                        target=plan["target"],
                        status="PENDING",
                        codes=codes,
                    )
                )
    for kind, files in (
        ("SHADOW", desk.glob("fill-*.json.gz")),
        ("REPLAY", desk.glob("review-replay-*.json.gz")),
    ):
        cases = []
        for file in files:
            if file.name.split(".")[0][-10:] not in (
                days if kind == "REPLAY" else [window(d, 1)[0] for d in days]
            ):
                continue
            record = read(file)
            review = record.get("review", record)
            if review["kind"] != kind or review["day"] not in days:
                continue
            if instant(record["recorded"]) <= instant(seen):
                cases.extend(review["rows"])
        if cases:
            priced = [r for r in cases if r["net"] is not None]
            reviews[kind] = dict(
                total=len(cases),
                measured=len(priced),
                blocked=dict(Counter(r["status"] for r in cases if r["net"] is None)),
                overlapping=sum(not r["sole"] for r in cases),
                profitable_breakouts=sum(bool(r["breakout"]) and r["net"] > 0 for r in priced),
                avoided_losses=sum(r["net"] < 0 for r in priced),
                sole_breakouts=sum(
                    r["sole"] and bool(r["breakout"]) and r["net"] > 0 for r in priced
                ),
                sole_losses=sum(r["sole"] and r["net"] < 0 for r in priced),
            )
    summary = {
        k: dict(
            n=len(v),
            positive=sum(n > 0 for n in v),
            negative=sum(n < 0 for n in v),
            flat=v.count(0),
            mean_net=mean(v),
        )
        for k, v in sorted(rules.items())
    }
    return dict(
        days=days,
        missing_decisions=sorted(set(days) - observed),
        errors=dict(counts),
        labels=labels,
        filters=summary,
        excluded=dict(excluded),
        pending=pending,
        distance=reviews,
        distance_pending=outstanding,
    )


def weekly(root=ROOT):
    home = root / AREA
    idx = load(home / "index.json")
    s = load(root / "feedback.json")
    if (
        not idx
        or any(idx.get(k) != s.get(k) for k in ("day", "seen", "run"))
    ):
        raise ValueError("unpaired weekly snapshot")
    day = idx["day"]
    label = day[:7]
    rows = list(samples(root, s["seen"]))
    days = sorted({r["day"] for r in rows if eligible(r)})
    signal = dict(drift_report(rows), day=day, snapshot=idx["digest"])
    write(home / "drift" / (day + "-" + idx["digest"][:12] + ".json"), signal)
    drift = home / "drift.json"
    if not drift.exists() or load(drift) != signal:
        write(drift, signal, replace=True)
    errors = weekly_errors(root, rows, day, s["seen"])
    common = forward_report(home / "desk", day)
    stamp = digest([idx["digest"], errors, common, s["issues"]])[:16]
    suffix = instant(s["seen"]).strftime("%Y%m%d%H%M%S%f")
    vintage = home / "weeks" / f"{day}-review-{suffix}-{stamp}.json"
    if vintage.exists():
        return load(vintage)
    fit = home / "models" / (label + ".json")
    if len(days) >= 102 and not s["issues"] and not fit.exists():
        result = ridge(rows, days, root, label)
        if result["state"] == "OOS_EVALUATED":
            write(
                fit, dict(result, run=idx["run"], commit=os.environ.get("GITHUB_SHA"))
            )
    logit = home / "models" / ("logit-" + label + ".json.gz")
    if fit.exists() and not logit.exists() and not s["issues"] and len(days) >= 102:
        from feedback_research import challenger

        history = list(ledger(root / "feedback_v1", day, s["seen"], limit=180, horizons=(1,)))
        model = challenger(history, s["seen"], offline=True)
        freeze(logit, dict(model=model, recorded=utc(), asof=s["seen"], snapshot=idx["digest"]))
    rec = dict(
        day=day,
        diagnostics=errors,
        asof=s["seen"],
        generated_at=utc(),
        archived_days=len({r["day"] for r in rows if r["source"] == "ARCHIVED_DECISION"}),
        issues=s["issues"],
        run=idx["run"],
        observations=len(rows),
        distinct_days=len(days),
        needs=102,
        state="RESEARCH" if not fit.exists() else "OOS_EVALUATED",
        model=label if fit.exists() else None,
        errors=errors["errors"],
        hypotheses=s["hypotheses"],
        snapshot=idx["digest"],
        review=dict(month=label, forward=common, promoted=False),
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
