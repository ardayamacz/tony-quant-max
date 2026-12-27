"""Offline ranking experiment. No imports from the terminal. No model deployment path."""

from collections import Counter, defaultdict
from math import floor
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
from scipy.stats import rankdata
from boundary_study import pocket
from decision_dataset import BASE, SEED, ROOT, AREA, STATUS
from feedback_store import digest, window
from feedback_research import top
from market_rules import FEE
from selection_watch import write
from xtony import WEIGHTS

NAMES = list(WEIGHTS)
PRIOR = np.array(list(WEIGHTS.values()))
MODELS = ("RIDGE", "LOGIT", "TREES", "HIST", "LTR")
ALL = (
    "BASE",
    "EQUAL",
    "RS",
    "EXCESS",
    "PULLBACK",
    "REGIME",
    "ADAPT",
    *MODELS,
    "ENSEMBLE",
    "CASH",
)
CAPITAL = 100000
POLICY = dict(
    capital=CAPITAL,
    cap=0.10,
    fee=FEE,
    top=3,
    seed=SEED,
    entry="NEXT_OPEN",
    exit="CLOSE",
    stop=False,
    embargo=1,
    missing="NO_SUBSTITUTION",
    minimum_training=60,
    cash=0.0,
)
OUT = ROOT / AREA / "offline"


def mean(x):
    x = [i for i in x if i is not None]
    return float(np.mean(x)) if x else None


def splits(days):
    ds = sorted(set(days))
    if len(ds) < 102:
        raise ValueError("60 + 1 + 20 + 1 + 20 days required")
    a, b, c = ds[:-42], ds[-41:-21], ds[-20:]
    if window(a[-1], 1)[0] >= b[0] or window(b[-1], 1)[0] >= c[0]:
        raise ValueError("purge failed")
    return dict(train=a, validation=b, oos=c)


def periods(data):
    return splits([d for d in data if window(d, 1)[0] < "2026-12-21"])


def corr(a, b):
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def ric(a, b):
    return corr(rankdata(a), rankdata(b)) if len(a) >= 3 else None


def arr(rows):
    return np.array([[r["features"][k] for k in NAMES] for r in rows], float).reshape(
        -1, len(NAMES)
    )


def learn(rows):
    return [
        r
        for r in rows
        if "liquidity" not in r["failed"]
        and r["outcomes"].get(1, {}).get("status") == "PROXY"
    ]


def block(data, days):
    x = []
    y = []
    h = []
    g = []
    for d in days:
        group = learn(data[d])
        x.extend(arr(group))
        y.extend(r["outcomes"][1]["net"] for r in group)
        h.extend(r["outcomes"][1]["hit"] for r in group)
        g.extend([d] * len(group))
    return np.asarray(x), np.asarray(y), np.asarray(h, dtype=int), np.asarray(g)


def models():
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    return dict(
        RIDGE=make_pipeline(StandardScaler(), Ridge(alpha=20)),
        LOGIT=make_pipeline(
            StandardScaler(), LogisticRegression(C=0.2, random_state=SEED, max_iter=250)
        ),
        TREES=ExtraTreesRegressor(
            n_estimators=48,
            min_samples_leaf=60,
            max_depth=7,
            n_jobs=1,
            random_state=SEED,
        ),
        HIST=HistGradientBoostingRegressor(
            max_iter=45,
            max_leaf_nodes=9,
            min_samples_leaf=60,
            l2_regularization=1,
            random_state=SEED,
            early_stopping=False,
        ),
        LTR=make_pipeline(StandardScaler(), Ridge(alpha=20)),
    )


def fit(data, train):
    x, y, h, g = block(data, train)
    if len(set(g)) < 60 or len(set(h)) < 2:
        raise ValueError("insufficient grouped evidence")
    # Within-day centring is equivalent to a least-squares pair-difference loss,
    # with weights 1 / group size per pair. No cross-date pairs.
    centered = x.copy()
    relative = y.copy()
    for d in train:
        ix = g == d
        if not ix.any():
            continue
        centered[ix] -= x[ix].mean(0)
        relative[ix] -= y[ix].mean()
    alg = models()
    elapsed = {}
    for k, model in alg.items():
        start = perf_counter()
        if k == "LTR":
            model.fit(centered, relative)
        else:
            model.fit(x, h if k == "LOGIT" else y)
        elapsed[k] = perf_counter() - start
    return alg, elapsed


def adaptive(data, days):
    ic = []
    for d in days:
        rows = learn(data[d])
        if len(rows) < 3:
            continue
        x = arr(rows)
        y = [r["outcomes"][1]["net"] for r in rows]
        ic.append([ric(col, y) for col in x.T])
    if len(ic) < 60:
        return PRIOR.copy()
    signal = np.array([max(0, mean(v) or 0) for v in zip(*ic)])
    if not signal.sum():
        return PRIOR.copy()
    delta = signal / signal.sum() - PRIOR
    return PRIOR + delta * min(0.2, 0.03 / max(abs(delta).max(), 1e-8))


def scores(rows, alg, weights, *, params=None):
    x = arr(rows)
    if not len(x):
        return {k: np.array([]) for k in ALL if k != "CASH"}
    z = rankdata(x, axis=0) / len(x)
    s = {
        "BASE": -np.arange(len(rows), dtype=float),
        "EQUAL": z.mean(1),
        "RS": x[:, 1],
        "EXCESS": x[:, 0],
        "PULLBACK": x[:, 1] - np.array([r["features"]["daily_return"] for r in rows]),
        "REGIME": z[:, 2] + z[:, 3] if rows[0]["market"] < 0 else z[:, 1] + z[:, 0],
        "ADAPT": z @ weights,
    }
    if params is not None:
        s.update(infer(x, params))
    else:
        for k, m in alg.items():
            s[k] = m.predict_proba(x)[:, 1] if k == "LOGIT" else m.predict(x)
    s["ENSEMBLE"] = np.mean([rankdata(s[k]) for k in MODELS], axis=0)
    return s


def export_shadow(markets, data, home=OUT):
    """Offline only. Reproduce the existing race and seal numeric inference parameters."""
    from feedback_store import freeze
    from selection_watch import load

    r = load(home / "race.json")
    p = periods(data)
    snap = [[k, q["digest"], q["benchmark"]] for k, q in markets.items() if k < "2026-12-21"]
    if p != r["periods"] or digest(snap) != r["snapshot"] or POLICY != r["policy"]:
        raise ValueError("changed training sample")
    alg, _ = fit(data, p["train"])
    weights = np.asarray(r["adapt"])
    trace = {n: evaluate(data, p[n], alg, weights, markets)[1] for n in ("validation", "oos")}
    if digest(trace) != r["trace"]:
        raise ValueError("offline model mismatch")
    params = {}
    for key in ("RIDGE", "LOGIT", "LTR"):
        scaler, model = alg[key].steps[0][1], alg[key].steps[1][1]
        params[key] = [
            scaler.mean_.tolist(),
            scaler.scale_.tolist(),
            model.coef_.ravel().tolist(),
            float(np.ravel(model.intercept_)[0]),
        ]
    trees = []
    for e in alg["TREES"].estimators_:
        t = e.tree_
        trees.append(
            [
                a.tolist()
                for a in (
                    t.feature,
                    t.threshold,
                    t.children_left,
                    t.children_right,
                    t.value.ravel(),
                )
            ]
        )
    params["TREES"] = [0.0, trees]
    hist = alg["HIST"]
    trees = []
    for nodes in hist._predictors:
        t = nodes[0].nodes
        trees.append(
            [
                a.tolist()
                for a in (
                    t["feature_idx"],
                    t["num_threshold"],
                    np.where(t["is_leaf"], -1, t["left"].astype(int)),
                    t["right"],
                    t["value"],
                )
            ]
        )
    params["HIST"] = [float(hist._baseline_prediction[0, 0]), trees]
    pack = dict(
        manifest=digest(r),
        weights=WEIGHTS,
        features=NAMES,
        params=params,
        adaptive=r["adapt"],
        cutoff=r["cutoff"],
        trace=r["trace"],
    )
    for day in p["validation"] + p["oos"]:
        rows = top(data[day])
        original = scores(rows, alg, weights)
        portable = scores(rows, None, weights, params=params)
        for model, values in original.items():
            np.testing.assert_allclose(portable[model], values, rtol=1e-11, atol=1e-13)
            np.testing.assert_array_equal(
                np.argsort(-portable[model], kind="stable"), np.argsort(-values, kind="stable")
            )
    freeze(home / "shadow.json.gz", pack)
    return digest(pack)


def infer(x, params):
    """Finite radar factors only. No model deserialization or sklearn on the runner."""
    from scipy.special import expit

    if not np.isfinite(x).all():
        raise ValueError("missing race factor")
    out = {}
    for key in ("RIDGE", "LTR", "LOGIT"):
        mu, scale, beta, bias = params[key]
        y = (x - mu) / scale @ beta + bias
        out[key] = expit(y) if key == "LOGIT" else y
    for key in ("TREES", "HIST"):
        bias, trees = params[key]
        values = np.full(len(x), bias)
        inputs = x.astype("float32").astype(float) if key == "TREES" else x
        for feat, threshold, left, right, value in trees:
            for i, row in enumerate(inputs):
                j = 0
                while left[j] != -1:
                    j = left[j] if row[feat[j]] <= threshold[j] else right[j]
                values[i] += value[j]
        out[key] = values / len(trees) if key == "TREES" else values
    return out


def intent(pred, home=OUT):
    from feedback_store import read
    from selection_watch import load

    pack = read(home / "shadow.json.gz")
    if (
        digest(pack) != "e9480610708d372765ce7b06f3b356ff3fb9f0ffc00ae53572572f5f9bc0d2b4"
        or pack["manifest"] != digest(load(home / "race.json"))
        or pack["features"] != NAMES
        or pack["weights"] != WEIGHTS
        or pred["weights"] != WEIGHTS
        or pred["strategy"] != "BASE-3"
        or pred["evidence"] != "TRUE_FORWARD"
        or pred["day"] <= pack["cutoff"]
        or window(pred["day"], 1)[0] != pred["target"]
    ):
        raise ValueError("incompatible forward inputs")
    rows = [dict(r, market=pred["market"]) for r in top(pred["rows"])]
    if rows and (pred["market"] is None or not np.isfinite(pred["market"])):
        raise ValueError("missing regime input")
    values = scores(rows, None, np.asarray(pack["adaptive"]), params=pack["params"])
    picks = {
        key: [rows[i]["symbol"] for i in np.argsort(-v, kind="stable")[:3]]
        for key, v in values.items()
    }
    picks["CASH"] = []
    if picks["BASE"] != [r["symbol"] for r in rows if r["selected"]]:
        raise ValueError("BASE ranking mismatch")
    return dict(
        run=pred["run"],
        snapshot=pred["snapshot"],
        model=digest(pack),
        universe=digest([r["id"] for r in pred["rows"]]),
        policy=dict(POLICY, slippage_bps=0),
        picks=picks,
    )


def stats_returns(vals):
    if len(vals) == 0:
        return dict(n=0)
    x = np.asarray(vals, dtype=float)
    wealth = np.r_[1, np.cumprod(1 + x)]
    neg = np.minimum(0, x)
    downside = np.sqrt(np.mean(neg**2))
    return dict(
        n=len(x),
        avg=float(x.mean()),
        best=float(x.max()),
        worst=float(x.min()),
        hit=float((x > 0).mean()),
        dd=float((wealth / np.maximum.accumulate(wealth) - 1).min()),
        daily_sharpe=float(x.mean() / x.std(ddof=1))
        if len(x) > 1 and x.std() > 1e-14
        else None,
        daily_sortino=float(x.mean() / downside) if downside > 0 else None,
    )


def score_basket(d, rows, order):
    if order is None:
        return dict(
            net=0.0,
            active=0,
            status="CASH",
            symbols=[],
            cost=0.0,
            turnover=0.0,
            gross=0.0,
        )
    ranked = [rows[i] for i in np.argsort(-order, kind="stable")]
    out = pocket([r["symbol"] for r in ranked[:3]], {r["symbol"]: r for r in rows}, d)
    q = [
        (v, r["outcomes"][1])
        for v, r in zip(order, rows)
        if "net" in r["outcomes"].get(1, {})
    ]
    out["ic"] = ric([a for a, _ in q], [b["net"] for _, b in q])
    if out["net"] is None:
        return out
    activity = 0
    wins = 0
    liqs = []
    for r in ranked[:3]:
        y = r["outcomes"][1]
        if y["status"] != "PROXY":
            continue
        qty = floor(CAPITAL * 0.10 / (y["open"] * (1 + FEE)))
        activity += qty * (y["open"] + y["close"])
        wins += int(y["hit"])
        liqs.append(r["features"]["median_turnover_try"])
    out.update(
        precision3=wins / 3,
        cost=activity * FEE,
        turnover=activity / CAPITAL,
        gross=out["net"] + activity * FEE / CAPITAL,
        median_adv=mean(liqs),
    )
    return out


def intervals(delta, multiple):
    if len(delta) < 3:
        return dict(ci=None, p_adjusted=None)
    rng = np.random.default_rng(SEED)
    n = len(delta)
    x = np.asarray(delta)
    ix = (rng.integers(n, size=(2000, (n + 2) // 3, 1)) + np.arange(3)) % n
    boot = x[ix.reshape(2000, -1)[:, :n]].mean(1)
    return dict(
        ci=np.quantile(boot, [0.025, 0.975]).tolist(),
        p_adjusted=min(
            1.0, float((1 + sum(boot - x.mean() >= x.mean())) / 2001 * multiple)
        ),
    )


def paired(days, key):
    valid = []
    reasons = Counter()
    for row in days:
        a = row["books"]["BASE"]
        b = row["books"][key]
        if a["net"] is None or b["net"] is None:
            reasons[(a if a["net"] is None else b)["status"]] += 1
            continue
        valid.append((a, b, row["benchmark"], row["regime"]))
    out = stats_returns([b["net"] for a, b, m, r in valid])
    delta = [b["net"] - a["net"] for a, b, m, r in valid]
    by = defaultdict(list)
    for (_, _, _, r), v in zip(valid, delta):
        by[r].append(v)
    out.update(
        days=len(days),
        omitted=dict(reasons),
        delta=mean(delta),
        changed=sum(set(a["symbols"]) != set(b["symbols"]) for a, b, _, _ in valid),
        benchmark_diff=mean([b["net"] - m for a, b, m, r in valid]),
        regime={k: dict(n=len(v), delta=mean(v)) for k, v in by.items()},
        **intervals(delta, len(days[0]["books"]) - 1),
        **{
            k: mean([b.get(k) for a, b, _, _ in valid])
            for k in ["gross", "ic", "precision3", "turnover", "cost", "median_adv"]
        },
    )
    return out


def evaluate(data, days, alg, weights, markets):
    runs = []
    for d in days:
        rows = top(data[d])
        values = scores(rows, alg, weights)
        books = {k: score_basket(d, rows, values.get(k)) for k in ALL}
        b = markets[window(d, 1)[0]]["benchmark"]
        runs.append(
            dict(
                day=d,
                benchmark=b[1] / b[0] - 1,
                regime="DOWN" if data[d][0]["market"] < 0 else "UP",
                books=books,
            )
        )
    return {k: paired(runs, k) for k in ALL}, runs


def features(data, train, validation, trees):
    x, y, h, g = block(data, train)
    v, z, _, days = block(data, validation)
    rng = np.random.default_rng(SEED)
    mse = lambda a: float(np.mean((trees.predict(a) - z) ** 2))
    base = mse(v)
    out = {}
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def loss(a, b):
        model = make_pipeline(StandardScaler(), Ridge(alpha=20)).fit(a, y)
        return float(np.mean((model.predict(b) - z) ** 2))

    ridge = loss(x, v)
    for j, key in enumerate(NAMES):
        values = []
        linear = []
        for d in train:
            ix = g == d
            values.append(ric(x[ix, j], y[ix]))
            linear.append(corr(x[ix, j], y[ix]))
        values = [a for a in values if a is not None]
        a = v.copy()
        for d in validation:
            ix = days == d
            a[ix, j] = rng.permutation(a[ix, j])
        out[key] = dict(
            ic=mean(linear),
            rank_ic=mean(values),
            rank_icir=float(np.mean(values) / np.std(values, ddof=1))
            if len(values) > 1 and np.std(values) > 0
            else None,
            importance=float(trees.feature_importances_[j]),
            permutation_mse=mse(a) - base,
            ablation_mse=loss(np.delete(x, j, 1), np.delete(v, j, 1)) - ridge,
            drift_z=float(
                (v[:, j].mean() - x[:, j].mean()) / max(x[:, j].std(), 1e-12)
            ),
        )
    return dict(
        factors=out,
        correlations=np.corrcoef(x.T).tolist(),
        names=NAMES,
        validation_mse=dict(tree=base, ridge=ridge),
        interaction_mse_delta=loss(
            np.c_[x, x[:, 1] * x[:, 2]], np.c_[v, v[:, 1] * v[:, 2]]
        )
        - ridge,
    )


def match(plan, pred, batch, bar):
    """Settle the frozen ranking on one common, independently linked outcome."""
    from feedback_store import instant, settlement
    from market_rules import TZ

    race = plan["race"]
    day = pred["day"]
    target = window(day, 1)[0]
    if (
        plan["kind"] != "SHADOW"
        or plan["prediction"] != digest(pred)
        or plan["source"] != pred["cutoff"]
        or plan["day"] != day
        or plan["target"] != target
        or bar["day"] != target
        or not instant(pred["cutoff"]) <= instant(pred["recorded"]) <= instant(plan["recorded"])
        or instant(plan["recorded"]).astimezone(TZ).date().isoformat() >= target
        or instant(plan["recorded"]) >= instant(batch["seen"])
        or race != intent(pred)
        or batch != settlement(pred, 1, {target: bar}, target, batch["seen"])
    ):
        raise ValueError("mismatched forward evidence")
    index = {}
    for row in batch["rows"]:
        if (
            row["status"] == "PROXY"
            and floor(CAPITAL * POLICY["cap"] / (row["open"] * (1 + FEE))) == 0
        ):
            row = dict(row, status="CAPACITY")
        index[row["symbol"]] = dict(outcomes={1: row})
    books = {k: pocket(names, index, day) for k, names in race["picks"].items() if k != "CASH"}
    books["CASH"] = score_basket(day, [], None)
    return dict(
        evidence="TRUE_FORWARD",
        day=day,
        target=target,
        run=pred["run"],
        cohort=digest([race["model"], race["policy"]]),
        outcome=digest(batch),
        available=batch["seen"],
        regime=plan["regime"]["state"],
        benchmark=bar["benchmark"][1] / bar["benchmark"][0] - 1,
        books=books,
    )


def forward_report(home, through):
    """Count a calendar session once and only on common, priced evidence."""
    from feedback_store import read

    pairs, pending, incomplete = [], [], {}
    for path in sorted(home.glob("plan-*.json.gz")):
        p = read(path)
        if p["day"] > through:
            continue
        if (
            path.name != f"plan-{p['day']}.json.gz"
            or p["kind"] != "SHADOW"
            or p["target"] != window(p["day"], 1)[0]
        ):
            raise ValueError("duplicate or misdated plan")
        f = home / f"fill-{p['target']}.json.gz"
        if p["target"] > through or not f.exists():
            pending.append(p["day"])
            continue
        fill = read(f)
        a = fill["race"]
        if (
            fill["plan"] != digest(p)
            or a["evidence"] != "TRUE_FORWARD"
            or a["day"] != p["day"]
            or a["target"] != fill["day"]
            or fill["day"] != p["target"]
            or a["run"] != p["race"]["run"]
            or set(a["books"]) != set(ALL)
            or any(a["books"][k]["symbols"] != p["race"]["picks"][k] for k in ALL)
        ):
            raise ValueError("unpaired books")
        missing = {k: v["status"] for k, v in a["books"].items() if v["net"] is None}
        if missing:
            incomplete[p["day"]] = missing
        else:
            pairs.append(a)
    if len({r["cohort"] for r in pairs}) > 1:
        raise ValueError("incompatible forward cohorts")
    n = len(pairs)
    down = sum(p["benchmark"] < 0 for p in pairs)
    regimes = sorted({p["regime"] for p in pairs if p["regime"] and p["regime"] != "UNKNOWN"})
    models = {}
    for k in ALL:
        delta = [p["books"][k]["net"] - p["books"]["BASE"]["net"] for p in pairs]
        changed = sum(
            set(p["books"][k]["symbols"]) != set(p["books"]["BASE"]["symbols"]) for p in pairs
        )
        models[k] = dict(
            evidence="TRUE_FORWARD",
            paired=n,
            changed=changed,
            down=down,
            regimes=regimes,
            mean_delta=mean(delta),
            **intervals(delta, len(ALL) - 1),
        )
    return dict(
        paired=n,
        down=down,
        pending=pending,
        incomplete=incomplete,
        models=models,
        days=[a["day"] for a in pairs],
        champion="BASE-3",
        promoted=False,
    )


def qualifies(evidence):
    from math import isfinite

    def numeric(x):
        return type(x) in (float, int) and isfinite(x)

    ci = evidence.get("ci")
    p = evidence.get("p_adjusted")
    regimes = evidence.get("regimes")
    from regime_desk import TREND, CHOP, VOL, EVENT

    return (
        evidence.get("evidence") == "TRUE_FORWARD"
        and all(
            type(evidence.get(k)) is int and v <= evidence[k] <= evidence["paired"]
            for k, v in (("paired", 60), ("down", 20), ("changed", 20))
        )
        and isinstance(regimes, (list, tuple))
        and len({v for v in regimes if isinstance(v, str) and v in (TREND, CHOP, VOL, EVENT)}) >= 2
        and isinstance(ci, (list, tuple))
        and len(ci) == 2
        and all(map(numeric, ci))
        and 0 < ci[0] <= ci[1]
        and numeric(p)
        and 0 <= p <= 0.05
        and all(
            evidence.get(k) is True for k in ("oos", "risk_ok", "independent", "multiple_tests")
        )
    )


def transition(old, new, evidence=None):
    graph = {
        "RESEARCH": {"VALIDATION"},
        "VALIDATION": {"OOS_EVALUATED"},
        "OOS_EVALUATED": {"SHADOW"},
        "SHADOW": {"CHALLENGER"},
        "CHALLENGER": {"CHAMPION"},
        "QUARANTINED": {"RESEARCH", "RETIRED"},
    }
    if (
        new in ("QUARANTINED", "RETIRED")
        and old in STATUS
        and old != "CHAMPION"
        and old != "RETIRED"
    ):
        return new
    if new not in graph.get(old, ()):
        raise ValueError("invalid transition")
    if new == "CHAMPION":
        if not qualifies(evidence or {}) or evidence.get("approved") is not True:
            raise ValueError("insufficient promotion evidence")
        raise ValueError("locked champion")
    return new


def run(markets, data, commit):
    import sklearn

    p = periods(data)
    snapshot = digest(
        [
            [d, m["digest"], m["benchmark"]]
            for d, m in markets.items()
            if d < "2026-12-21"
        ]
    )
    train = p["train"]
    alg, times = fit(data, train)
    weights = adaptive(data, train)
    fi = features(data, train, p["validation"], alg["TREES"])
    out = {}
    all_runs = {}
    for name in ("validation", "oos"):
        out[name], all_runs[name] = evaluate(data, p[name], alg, weights, markets)
    registry = {}
    for k in ALL:
        metrics = {n: out[n][k] for n in out}
        ok = all(
            m["n"] >= 15
            and m["changed"] >= 5
            and m["delta"] > 0
            and m["ci"]
            and m["ci"][0] > 0
            and m["p_adjusted"] <= 0.05
            for m in metrics.values()
        )
        registry[k] = dict(
            state="CHAMPION" if k == "BASE" else "OOS_EVALUATED",
            reason="existing BASE-3"
            if k == "BASE"
            else "no independent forward evidence"
            if ok
            else "joint validation, OOS and multiplicity gate not met",
            metrics=metrics,
            trial_parameters=str(alg[k]) if k in alg else k,
            fit_s=times.get(k),
            true_forward=0,
            shared_manifest=snapshot,
        )
    return dict(
        kind="HISTORICAL_REPLAY",
        commit=commit,
        base=BASE,
        cutoff="2026-12-18",
        snapshot=snapshot,
        seed=SEED,
        policy=POLICY,
        periods=p,
        features=fi,
        adapt=weights.tolist(),
        models=registry,
        production="BASE",
        n_train=len(block(data, train)[1]),
        promoted=False,
        states=list(STATUS),
        sklearn=sklearn.__version__,
        trace=digest(all_runs),
        universe="2026-12-15",
        bias=["SURVIVORSHIP", "RAW_PRICE", "REUSED_PERIOD"],
    ), all_runs


if __name__ == "__main__":
    from audit_replay import panel, replay
    from feedback_store import freeze

    m, syms = panel(Path(sys.argv[1]))
    result, trace = run(m, replay(m, syms), sys.argv[2])
    dest = Path(sys.argv[3])
    write(dest / "race.json", result)
    freeze(dest / "race-trace.json.gz", trace)
