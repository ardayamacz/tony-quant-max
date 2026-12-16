"""XTONY broad-universe walk-forward. No prospective performance implied."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from study_scores import bootstrap, avg
from wide_search import splits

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
    "rsi7",
    "ma20",
    "market",
]
CLASSIFIERS = ["LOGIT", "RF", "EXTRA", "HGB", "ENSEMBLE"]
ALL = [
    "BASE",
    "BALANCED",
    "DEFENSIVE",
    "REGIME",
    "LAG_MACRO",
    "RIDGE",
    "LASSO",
    *CLASSIFIERS,
]


def lagged_macro(macro, dates):
    """Revised history, for sensitivity analysis only. Never backfill a future observation."""
    axis = pd.DatetimeIndex(dates)
    output = pd.DataFrame(index=dates)
    for k, lag, ttl in [
        ("USDTRY", 1, 5),
        ("EURTRY", 1, 5),
        ("VIX", 1, 5),
        ("REPO_TR", 1, 600),
        ("DGS10", 3, 8),
        ("DCOILBRENTEU", 10, 18),
        ("DTWEXBGS", 10, 18),
    ]:
        if k not in macro:
            output[k] = np.nan
            continue
        z = macro[k].dropna().sort_index()
        z.index = pd.to_datetime(z.index)
        if z.index.has_duplicates:
            raise ValueError("Ambiguous observation")
        output[k] = z.reindex(
            axis - pd.Timedelta(days=lag),
            method="ffill",
            tolerance=pd.Timedelta(days=ttl - lag),
        ).to_numpy()
    output["FX5"] = output.USDTRY.pct_change(5, fill_method=None)
    output["RATE20"] = output.REPO_TR.diff(20)
    output["US20"] = output.DGS10.diff(20)
    output["OIL20"] = output.DCOILBRENTEU.pct_change(20, fill_method=None)
    output["USD20"] = output.DTWEXBGS.pct_change(20, fill_method=None)
    output["context"] = np.select(
        [
            output[["FX5", "VIX", "RATE20"]].isna().any(axis=1),
            (output.VIX >= 25) | (output.FX5 >= 0.02) | (output.RATE20 > 0),
            (output.VIX <= 18) & (output.FX5 <= 0.005) & (output.RATE20 <= 0),
        ],
        ["UNKNOWN", "STRESS", "CALM"],
        default="NORMAL",
    )
    return output


def inputs(frame, medians, scale):
    return np.clip(scale.transform(frame[FEATURES].fillna(medians)), -6, 6)


def linear(train):
    # Conditioning on a decline is restricted to resolved historical labels.
    med = train[FEATURES].median().fillna(0.0)
    scale = StandardScaler().fit(train[FEATURES].fillna(med))
    x = inputs(train, med, scale)
    clf = LogisticRegression(C=0.1, max_iter=500, random_state=71).fit(
        x, train.net1 > 0
    )
    return med, scale, x, clf


def model_scores(train, test):
    med, scale, x, clf = linear(train)
    z = inputs(test, med, scale)
    y = train.net1.to_numpy()
    output = {"LOGIT": clf.predict_proba(z)[:, 1]}
    for k, m in (
        (
            "RF",
            RandomForestClassifier(
                n_estimators=96,
                max_depth=6,
                min_samples_leaf=35,
                random_state=71,
                n_jobs=1,
            ),
        ),
        (
            "EXTRA",
            ExtraTreesClassifier(
                n_estimators=96,
                max_depth=8,
                min_samples_leaf=30,
                random_state=71,
                n_jobs=1,
            ),
        ),
        (
            "HGB",
            HistGradientBoostingClassifier(
                learning_rate=0.055,
                max_iter=65,
                max_leaf_nodes=9,
                min_samples_leaf=35,
                l2_regularization=8,
                early_stopping=False,
                random_state=71,
            ),
        ),
    ):
        output[k] = m.fit(x, y > 0).predict_proba(z)[:, 1]
    output["ENSEMBLE"] = np.mean(list(output.values()), axis=0)
    output["RIDGE"] = Ridge(alpha=200).fit(x, y).predict(z)
    output["LASSO"] = Lasso(alpha=0.00015, max_iter=4000).fit(x, y).predict(z)
    output["null_prob"] = float((y > 0).mean())
    output["null_ret"] = float(y.mean())
    return pd.DataFrame(output, index=test.index)


def fit_export(p, b):
    train = p[(p.execution_market < 0) & p.net1.notna() & (p.day < b.index[-2])]
    med, scale, x, clf = linear(train)
    return dict(
        version="71A",
        as_of=b.index[-1],
        train_through=train.day.max(),
        rows=len(train),
        features=FEATURES,
        median=med.tolist(),
        mean=scale.mean_.tolist(),
        scale=scale.scale_.tolist(),
        beta=clf.coef_[0].tolist(),
        intercept=float(clf.intercept_[0]),
        target="positive_net_conditional_down",
        ranking_only=True,
    )


def daily(p, b, span, method):
    ix = b.index[span]
    z = p.loc[p.day.isin(ix)].sort_values(
        ["day", method, "daily_excess", "symbol"], ascending=[True, False, False, True]
    )
    if z[method].isna().any():
        raise ValueError("Unknown selection score " + method)
    picks = z.groupby("day", sort=False).head(3)
    g = picks.groupby("day", sort=False)
    a = pd.DataFrame(index=ix)
    a["slots"] = g.size().reindex(ix, fill_value=0)
    a["names"] = g.symbol.agg(" ".join).reindex(ix, fill_value="")
    a["market"] = b.adj_close.pct_change(fill_method=None).shift(-1)
    a["fill_date"] = b.index.to_series().shift(-1)
    a["calendar_ok"] = b.available.reindex(ix) & a.market.notna()
    for col in ["net1", "stress1"]:
        series = (
            g[col].sum().where(g[col].count() == g.size()).reindex(ix, fill_value=0.0)
        )
        a[col] = (0.1 * series).where(a.calendar_ok)
    return a


def describe(net, ref, search):
    down = (net.market < 0).to_numpy()
    a = net.net1.to_numpy()
    b = ref.net1.to_numpy()
    ok = np.isfinite(a) & np.isfinite(b)
    d = ok & down
    active = d & (net.slots.to_numpy() > 0)
    return dict(
        days=int(ok.sum()),
        down=int(d.sum()),
        active_down=int(active.sum()),
        mean=avg(a[ok]),
        mean_down=avg(a[d]),
        down_hit=avg(a[active] > 0),
        diff=avg((a - b)[d]),
        double=avg(net.stress1.to_numpy()[d]),
        absolute=bootstrap(a, np.zeros_like(a), d, search),
        vs_base=bootstrap(a, b, d, search),
    )


def validate(home, raw, out):
    out.mkdir(parents=True, exist_ok=True)
    b = pd.read_parquet(home / "index.parquet")
    x = pd.read_parquet(home / "eligible.parquet")
    p = x.loc[x.day.isin(b.index[b.available])].copy()
    m = pd.read_csv(raw / "macro.csv", index_col="day")
    lag = lagged_macro(m, b.index)
    lag.to_csv(out / "lag_macro.csv")
    overlap = m[["VIX", "VIXCLS"]].dropna()
    earlier, validation, test = splits(b)
    p["context"] = p.day.map(lag.context)
    p["LAG_MACRO"] = np.select(
        [p.context == "STRESS", p.context == "CALM"],
        [p.DEFENSIVE, p.MOMENTUM],
        default=p.BALANCED,
    )
    reports = []
    preds = []
    for span in (validation, test):
        for start in range(span.start, span.stop, 126):
            end = min(start + 126, span.stop)
            history = p[
                (p.day < b.index[start - 2]) & (p.execution_market < 0) & p.net1.notna()
            ]
            target = p[p.day.isin(b.index[start:end])]
            if target.empty:
                continue
            preds.append(model_scores(history, target))
            reports.append(
                dict(
                    train_end=history.day.max(),
                    train_n=len(history),
                    first=b.index[start],
                    last=b.index[end - 1],
                    predict_n=len(target),
                )
            )
    q = p.join(pd.concat(preds))
    stats = dict(
        folds=reports,
        models={},
        macro_comparison={
            "paired_vix": len(overlap),
            "different_more_0_01": int(
                ((overlap.VIX - overlap.VIXCLS).abs() > 0.0100001).sum()
            ),
        },
        features=FEATURES,
    )
    daily_logs = []
    for name, span in [("validation", validation), ("test", test)]:
        panels = {method: daily(q, b, span, method) for method in ALL}
        g = q.loc[q.day.isin(b.index[span]) & (q.execution_market < 0) & q.net1.notna()]
        result = {}
        for method, data in panels.items():
            rec = describe(data, panels["BASE"], len(ALL))
            rec["contexts"] = {}
            for regime in ["STRESS", "CALM", "NORMAL", "UNKNOWN"]:
                mask = (
                    lag.context.reindex(data.index).eq(regime)
                    & (data.market < 0)
                    & data.net1.notna()
                    & panels["BASE"].net1.notna()
                )
                rec["contexts"][regime] = [int(mask.sum()), avg(data.net1[mask])]
            if method in CLASSIFIERS:
                actual = g.net1.gt(0).astype(float)
                bins = pd.cut(
                    g[method],
                    [0, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 1],
                    include_lowest=True,
                )
                rec.update(
                    brier=avg((g[method] - actual) ** 2),
                    null_brier=avg((g.null_prob - actual) ** 2),
                    calibration=[
                        (str(k), len(f), avg(f[method]), avg(f.net1 > 0))
                        for k, f in g.groupby(bins, observed=True)
                    ],
                )
            if method in ("RIDGE", "LASSO"):
                rec.update(
                    mae=avg(abs(g[method] - g.net1)),
                    null_mae=avg(abs(g.null_ret - g.net1)),
                )
            result[method] = rec
            daily_logs.append(data.assign(method=method, split=name))
        stats["models"][name] = result
        if name == "validation":
            stats["frozen_choice"] = max(ALL, key=lambda k: result[k]["mean_down"])
            stats["frozen_ml"] = max(ALL[5:], key=lambda k: result[k]["mean_down"])
    pd.concat(daily_logs).to_csv(out / "model_days.csv")
    (out / "models.json").write_text(json.dumps(stats, allow_nan=False, indent=2))
    (out / "rank71.json").write_text(
        json.dumps(fit_export(p, b), allow_nan=False, indent=2)
    )
    print(stats["frozen_choice"], stats["frozen_ml"], stats["macro_comparison"])
    for k, z in stats["models"]["test"].items():
        print(k, z["down"], z["mean_down"], z["double"], z.get("brier"), z["absolute"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/wide"))
    parser.add_argument("--home", type=Path, default=Path("data/derived"))
    parser.add_argument("--out", type=Path, default=Path("data/study"))
    args = parser.parse_args()
    validate(args.home, args.data, args.out)
