"""Predeclared V7 score comparisons. Selection precedes all label access."""

import itertools
import numpy as np
import pandas as pd
from score_xtony import WEIGHTS
from study_data import HORIZONS

FIXED = ["BASE", *WEIGHTS, "REGIME", "DOWNSIDE", "CAPPED", "BREADTH"]
COMPONENTS = list(WEIGHTS["BALANCED"])


def weight_bank():
    # Grid, followed by a reproducible random simplex sample.
    grid = [
        np.array(x) / 10
        for x in itertools.product(range(1, 5), repeat=6)
        if sum(x) == 10
    ]
    grid = [
        x
        for x in grid
        if not any(np.allclose(x, list(w.values())) for w in WEIGHTS.values())
    ]
    rng = np.random.default_rng(1707)
    return np.vstack([grid, rng.dirichlet([3.0, 2.0, 1.5, 1.5, 1.0, 1.0], size=128)])


def select(p, days):
    p = p.sort_values(
        ["day", "daily_excess", "symbol"], ascending=[True, False, True]
    ).reset_index(drop=True)
    weights = weight_bank()
    names = FIXED + [f"W{i}" for i in range(len(weights))]
    cols = [k for k in p if k.startswith(("P_", "I_"))]
    # NaN on the parameter grid means insufficient warmup, not a false vote.
    cond = p[cols].to_numpy(dtype=float)
    x = np.column_stack(
        [
            p[FIXED].to_numpy(),
            p[COMPONENTS].to_numpy() @ weights.T,
            np.where(cond > 0, p.BALANCED.to_numpy()[:, None], np.nan),
        ]
    )
    names += cols
    ids = np.full((len(days), len(names), 3), len(p), dtype=np.int32)
    unavailable = np.zeros(ids.shape[:2], bool)
    for day, g in p.groupby("day", sort=False).indices.items():
        t = days.get_loc(day)
        a = x[g]
        idx = np.argsort(-a, axis=0, kind="stable")[:3]
        ids[t, :, : len(idx)] = np.where(
            np.isfinite(np.take_along_axis(a, idx, axis=0)), g[idx], len(p)
        ).T
        unavailable[t, : -len(cols)] = (~np.isfinite(a[:, : -len(cols)])).all(axis=0)
        unavailable[t, -len(cols) :] = (~np.isfinite(cond[g])).all(axis=0)
    return p, names, ids, unavailable, weights


def baskets(p, ids, missing, col):
    label = np.r_[p[col].to_numpy(dtype=float), 0.0]
    v = label[ids].sum(axis=-1) * 0.1
    v[missing] = np.nan
    return v


def avg(x):
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else None


def summary(net, base, market, down, active):
    ok = np.isfinite(net) & np.isfinite(base) & np.isfinite(market)
    d = ok & down
    trade = d & active
    return dict(
        planned=len(net),
        common=int(ok.sum()),
        missing=int((~ok).sum()),
        active=int((ok & active).sum()),
        cash=int((ok & ~active).sum()),
        down=int(d.sum()),
        down_active=int(trade.sum()),
        mean=avg(net[ok]),
        down_mean=avg(net[d]),
        down_hit=avg(net[d] > 0),
        down_trade_hit=avg(net[trade] > 0),
        vs_base=avg((net - base)[ok]),
        down_vs_base=avg((net - base)[d]),
        vs_index=avg((net - market)[ok]),
    )


def rank(values, down, active, minimum):
    valid = np.isfinite(values) & np.isfinite(values[:, 0, None])
    d = down[:, None] & valid
    paired = values - values[:, 0, None]
    score = (
        np.where(d, paired, 0).sum(0) + np.minimum(0, np.where(d, values, 0).sum(0))
    ) / (50 + d.sum(0))
    score += 0.35 * np.where(valid, paired, 0).sum(0) / (50 + valid.sum(0))
    enough = (
        (valid.sum(0) >= 0.60 * len(values))
        & ((d & active).sum(0) >= minimum)
        & ((valid & active).sum(0) >= minimum * 2)
    )
    return np.where(enough, score, -np.inf)


def bootstrap(net, base, down, n_search):
    """Paired 10-day circular blocks. Conservative family bound, no automatic pass."""
    valid = down & np.isfinite(net) & np.isfinite(base)
    if valid.sum() < 30:
        return None
    x = np.where(valid, net - base, 0)
    n = len(x)
    mean = x.sum() / valid.sum()
    rng = np.random.default_rng(20261215)
    starts = rng.integers(0, n, (1999, (n + 9) // 10))
    ids = ((starts[..., None] + np.arange(10)) % n).reshape(len(starts), -1)[:, :n]
    count = valid[ids].sum(axis=1)
    sample = x[ids].sum(axis=1) / np.maximum(count, 1)
    prob = float((1 + np.sum(sample - mean >= mean)) / (len(sample) + 1))
    return dict(
        low=float(np.quantile(sample, 0.025)),
        high=float(np.quantile(sample, 0.975)),
        p_one_sided=prob,
        bonferroni=min(1.0, n_search * prob),
        trials=n_search,
    )


def walk(v, a, d, dates, h):
    # Signals near the boundary are purged. One additional session embargo.
    choices = []
    for start in range(504, len(v) - 62, 63):
        train = slice(0, start - h - 1)
        ranking = rank(v[train], d[train], a[train], 40)
        if not np.isfinite(ranking).any():
            continue
        k = int(np.argmax(ranking))
        ix = np.arange(start, start + 63)
        choices.append((ix, k))
    if not choices:
        return {}
    idx = np.concatenate([t[0] for t in choices])
    col = np.repeat([t[1] for t in choices], 63)
    return {
        "folds": len(choices),
        "from": dates[idx[0]],
        "to": dates[idx[-1]],
        "paired": summary(
            v[idx, col], v[idx, 0], np.zeros(len(idx)), d[idx], a[idx, col]
        )
        | {"vs_index": None},
        "winners": [k for _, k in choices],
    }


def run(b, data, export=None):
    p, names, ids, missing, weights = select(data, b.index)
    n = len(b)
    br = b.adj_close.pct_change(fill_method=None).shift(-1)
    down = br.to_numpy() < 0
    g = p.groupby("day").size()
    full = []
    out = {
        "score_models": len(FIXED) + len(weights),
        "grid_weights": len(weights) - 128,
        "random_weights": 128,
        "parameters": sum(k.startswith("P_") for k in names),
        "votes": sum(k.startswith("I_") for k in names),
        "entry_dates": len(g),
        "singletons": int((g == 1).sum()),
        "symbols": int(p.symbol.nunique()),
        "rows": len(p),
        "horizons": {},
        "search_per_horizon": len(names),
        "chronology": "55/20/25 after 200 warmup, purge=h, embargo=1",
        "correlations": p[COMPONENTS].corr().round(3).to_dict(),
    }
    active = ids[:, :, 0] < len(p)
    exits = [k for k in p if k.startswith("exit_")]
    out["exits"] = len(exits)
    n_search = len(names) * len(HORIZONS) + len(exits)
    out["tests"] = n_search
    for h in HORIZONS:
        v = baskets(p, ids, missing, "net" + str(h))
        a = active
        nm = list(names)
        if h == 5:
            k = names.index("BALANCED")
            v = np.column_stack(
                [v] + [baskets(p, ids[:, k], missing[:, k], col) for col in exits]
            )
            a = np.column_stack([a] + [a[:, k]] * len(exits))
            nm += exits
        market = (
            b.adj_close.shift(-h) / (b.open * b.adj_close / b.close).shift(-1) - 1
        ).to_numpy()
        # A missing exchange index session cannot become a zero-return cash date.
        unavailable = ~np.isfinite(br.to_numpy())
        if "available" in b:
            unavailable |= ~b["available"].to_numpy(dtype=bool)
        if b.adj_close.isna().any():
            unavailable |= (
                ~b.adj_close.notna().rolling(h).sum().shift(-h).eq(h).to_numpy()
            )
        v[unavailable] = np.nan
        market[unavailable] = np.nan
        i = 200 + int((n - 200) * 0.55)
        j = 200 + int((n - 200) * 0.75)
        train = np.arange(200, i - h - 1)
        val = np.arange(i, j - h - 1)
        test = np.arange(j, n - h)
        rt = rank(v[train], down[train], a[train], 50)
        rv = rank(v[val], down[val], a[val], 20)
        finalists = {}
        for kind, prefix in (
            ("weights", "W"),
            ("filters", "P_"),
            ("indicators", "I_"),
            ("exits", "exit_"),
        ):
            eligible = [
                k
                for k in np.argsort(-rt, kind="stable")
                if nm[k].startswith(prefix) and np.isfinite(rt[k])
            ][:15]
            eligible = [k for k in eligible if np.isfinite(rv[k])]
            if eligible:
                finalists[kind] = int(max(eligible, key=lambda k: rv[k]))
        # Only fixed controls and the preselected finalists are reported as outer evaluations.
        reported = list(range(len(FIXED))) + list(finalists.values())

        def result(ix, k):
            return summary(v[ix, k], v[ix, 0], market[ix], down[ix], a[ix, k])

        for k, name in enumerate(nm):
            full.append(
                {
                    "horizon": h,
                    "rule": name,
                    "train_score": float(rt[k]) if np.isfinite(rt[k]) else None,
                    "validation_score": float(rv[k]) if np.isfinite(rv[k]) else None,
                    **{"train_" + key: val for key, val in result(train, k).items()},
                    **{"validation_" + key: val for key, val in result(val, k).items()},
                }
            )
        oos = {}
        stress = baskets(p, ids, missing, "stress" + str(h))
        stress[unavailable] = np.nan
        for k in reported:
            name = nm[k]
            item = dict(
                train=result(train, k),
                validation=result(val, k),
                test=result(test, k),
                nonoverlap=result(test[::h], k),
            )
            if k < len(names):
                # Hold cash on the same dates; compare with exactly the same number of BASE positions.
                counts = (ids[test, k] < len(p)).sum(axis=1)
                matched = np.where(np.arange(3) < counts[:, None], ids[test, 0], len(p))
                control = baskets(p, matched, missing[test, k], "net" + str(h))
                dx = (
                    down[test]
                    & a[test, k]
                    & np.isfinite(control)
                    & np.isfinite(v[test, k])
                )
                item["equal_slots_down"] = dict(
                    n=int(dx.sum()),
                    diff=avg((v[test, k] - control)[dx]),
                    net=avg(v[test, k][dx]),
                    baseline=avg(control[dx]),
                )

                item["double_cost"] = summary(
                    stress[test, k],
                    stress[test, 0],
                    market[test],
                    down[test],
                    a[test, k],
                )
            if name.startswith("W"):
                item["weights"] = dict(zip(COMPONENTS, weights[int(name[1:])].tolist()))
            if h == 1:
                item["uncertainty"] = bootstrap(
                    v[test, k], v[test, 0], down[test], n_search
                )
                reg = (
                    p.groupby("day")
                    .regime.first()
                    .reindex(b.index)
                    .fillna("NO_POOL")
                    .to_numpy()
                )
                item["regimes"] = {
                    r: result(test[reg[test] == r], k) for r in ("ON", "OFF", "MIXED")
                }
            oos[name] = item
        wf = walk(
            v[200 : n - h], a[200 : n - h], down[200 : n - h], b.index[200 : n - h], h
        )
        if wf:
            wf["winners"] = [nm[k] for k in wf["winners"]]
        out["horizons"][str(h)] = dict(
            splits=[
                [b.index[ix[0]], b.index[ix[-1]], len(ix)] for ix in (train, val, test)
            ],
            finalists={k: nm[v] for k, v in finalists.items()},
            walk=wf,
            outer=oos,
        )
    if export:
        pd.DataFrame(full).to_csv(export, index=False)
    return out
