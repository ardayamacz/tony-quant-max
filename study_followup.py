"""Diagnostics for fixed validation finalists and per-symbol train-only indicator choice."""

import numpy as np
from study_combos import NAMES, compile_masks, picks
from study_scores import bootstrap, avg
from study_data import HORIZONS


def matched_paths(pool, b, combo):
    start = combo["splits"][-1][0]
    frozen = [
        (x["operator"], tuple(NAMES.index(k) for k in x["indicators"]))
        for x in combo["results"]
    ]
    masks = compile_masks(frozen)
    idx = b.index.get_loc(start)
    market = b.adj_close.pct_change(fill_method=None).shift(-1).to_numpy()
    selected = np.full((len(b), len(frozen), len(HORIZONS)), np.nan)
    control = np.full_like(selected, np.nan)
    active = np.zeros((len(b), len(frozen)), dtype=bool)
    current = pool.loc[pool.day >= start].sort_values(
        ["day", "excess", "rel20", "symbol"], ascending=[True, False, False, True]
    )
    for day, g in current.groupby("day"):
        i = b.index.get_loc(day)
        n = len(g)
        chosen = picks(g[list(NAMES)].to_numpy(dtype=bool), masks)
        case = chosen < n
        active[i] = case[:, 0]
        ids = np.where(case, np.arange(3), n)
        # Use only as many stocks in the control as selected by this rule.
        nets = np.vstack(
            [g[["net" + str(h) for h in HORIZONS]].to_numpy(), np.zeros(len(HORIZONS))]
        )
        selected[i] = 0.1 * nets[chosen].sum(axis=1)
        control[i] = 0.1 * nets[ids].sum(axis=1)
    rows = []
    for j, (kind, rule) in enumerate(frozen):
        reports = {}
        for k, h in enumerate(HORIZONS):
            x, y = selected[:, j, k], control[:, j, k]
            valid = active[:, j] & np.isfinite(x) & np.isfinite(y)
            down = valid & (market < 0)
            nonoverlap = down & ((np.arange(len(b)) - idx) % h == 0)
            r = dict(
                paired=int(valid.sum()),
                active_down=int(down.sum()),
                mean=avg(x[valid]),
                down_mean=avg(x[down]),
                hit=avg(x[down] > 0),
                down_diff=avg((x - y)[down]),
                nonoverlap_down=int(nonoverlap.sum()),
                nonoverlap_diff=avg((x - y)[nonoverlap]),
            )
            if h == 1:
                r["uncertainty"] = bootstrap(
                    x[idx:-1], y[idx:-1], down[idx:-1], combo["rules"]
                )
            reports[str(h)] = r
        rows.append(
            {
                "operator": kind,
                "indicators": [NAMES[i] for i in rule],
                "horizons": reports,
            }
        )
    return rows


def stock_diagnostics(pool, b, combo):
    ranges = combo["splits"]
    down = b.adj_close.pct_change(fill_method=None).shift(-1) < 0
    records = []
    checks = 0
    for symbol, g in pool.groupby("symbol"):
        v = g[list(NAMES)].to_numpy(dtype=bool)
        x = g.net1.to_numpy()
        usable = down.reindex(g.day).to_numpy() & np.isfinite(x)
        sets = [usable & g.day.between(lo, hi).to_numpy() for lo, hi, _ in ranges]
        train, validation, test = sets
        count = (train[:, None] & v).sum(axis=0)
        total = train.sum()
        if total < 40:
            continue
        ok = (count >= 20) & (total - count >= 10)
        checks += int(ok.sum())
        if not ok.any():
            continue
        lift = (v[train].T @ (x[train] - x[train].mean())) / (count + 30)
        order = np.argsort(-np.where(ok, lift, -np.inf), kind="stable")
        # Choose once on train; no unfavorable test outcomes or sparse days discarded.
        k = order[0]
        row = {"symbol": symbol, "indicator": NAMES[k]}
        for split, valid in zip(("train", "validation", "test"), sets):
            m = valid & v[:, k]
            row[split] = dict(
                n=int(m.sum()),
                total=int(valid.sum()),
                mean=avg(x[m]),
                baseline=avg(x[valid]),
                hit=avg(x[m] > 0),
            )
        records.append(row)
    return {
        "tested_indicator_symbol_pairs": checks,
        "frozen": records,
        "note": "On liquid positive-excess candidates only. Next open to close, conditional on market decline. Single-stock return, no portfolio weighting. Selected on training with shrinkage. Neither forward evidence nor independent trials.",
    }
