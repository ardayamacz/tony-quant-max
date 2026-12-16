"""Broader exploratory search. Select on training only and compare on equal exposure."""

import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
from pathlib import Path
import random
import re
import numpy as np
import pandas as pd
from study_combos import NAMES, family, picks, compile_masks
from study_data import HORIZONS
from study_scores import bootstrap, avg


def splits(b, h=1):
    i, j = (200 + int((len(b) - 200) * f) for f in (0.55, 0.75))
    return [range(200, i - h - 1), range(i, j - h - 1), range(j, len(b) - h)]


def expanded(names, active, seed=710):
    old = family()
    known = set(old)

    # Limit correlated variants of a single indicator family in new combinations.
    def group(k):
        s = names[k].removeprefix("G_").removeprefix("C_")
        return re.split(r"[0-9 _]", s, 1)[0].upper()

    groups = {k: group(k) for k in active}
    high = len(NAMES)
    add = [("AND", (k,)) for k in active if k >= high]
    for pair in itertools.combinations(active, 2):
        if pair[1] >= high and groups[pair[0]] != groups[pair[1]]:
            add.append(("AND", pair))
    rng = random.Random(seed)
    extra = set()
    for op, size, goal in [
        ("AND", 3, 120000),
        ("2/3", 3, 80000),
        ("WEIGHT", 5, 24000),
        ("AND", 4, 25000),
    ]:
        end = len(extra) + goal
        while len(extra) < end:
            row = tuple(sorted(rng.sample(active, size)))
            if row[-1] >= high and len({groups[k] for k in row}) == size:
                extra.add((op, row))
    all_rules = old + add + sorted(extra)
    if len(set(all_rules)) != len(all_rules):
        raise ValueError("Duplicate rule")
    return all_rules, len(known)


def prepare(b, pool, names):
    p = pool.sort_values(
        ["day", "excess", "rel20", "symbol"],
        ascending=[True, False, False, True],
        ignore_index=True,
    )
    votes = p[names].to_numpy(dtype=bool)
    net = p[["net" + str(h) for h in HORIZONS]].to_numpy()
    market = b.adj_close.pct_change(fill_method=None).shift(-1)
    days = {}
    for d, ix in p.groupby("day", sort=False).indices.items():
        t = b.index.get_loc(d)
        if not np.isfinite(market.iloc[t]) or not b.available.iloc[t]:
            continue
        days[t] = (
            votes[ix],
            np.vstack([net[ix], np.zeros(len(HORIZONS))]),
            market.iloc[t] < 0,
            p.symbol.values[ix],
        )
    return days


def paired(votes, pay, compiled):
    ids = picks(votes, compiled)
    k = (ids < len(votes)).sum(axis=1)
    control = np.r_[0.0, pay[: min(len(votes), 3)].cumsum()] * 0.1
    net = pay[ids].sum(axis=1) * 0.1
    return net, control[k], k, ids


def evaluate(days, span, rules):
    compiled = compile_masks(rules)
    value = np.zeros((9, len(rules)))
    for i in span:
        if i not in days:
            continue
        votes, y, down, _ = days[i]
        net, base, k, _ = paired(votes, y[:, 0], compiled)
        ok = np.isfinite(net) & np.isfinite(base) & (k > 0)
        pnl = np.where(ok, net, 0.0)
        diff = np.where(ok, net - base, 0.0)
        value[0] += ok
        value[1] += pnl
        value[2] += diff
        value[3] += (k > 0) & ~ok
        if down:
            value[4] += ok
            value[5] += pnl
            value[6] += diff
            value[7] += pnl > 0
            value[8] += pnl * pnl
    return value.T


def ranking(arr, min_days):
    n, total, diff, miss, d, net, gap, hits, sq = arr.T
    # Minimum activity, then absolute downside performance and aligned control.
    safe = np.maximum(1, d)
    sd = np.sqrt(np.maximum(0, sq / safe - (net / safe) ** 2))
    score = (net + 0.5 * gap) / (d + 60) + 0.20 * total / (n + 100) - sd / np.sqrt(safe)
    keep = (d >= min_days) & (n >= min_days * 2) & (miss <= 0.1 * n)
    return np.argsort(-np.where(keep, score, -np.inf), kind="stable")[: keep.sum()]


def write(path, names, rules, stats, indices):
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "id",
                "operator",
                "indicators",
                "active_n",
                "sum_net",
                "sum_advantage",
                "missing_pair",
                "active_down_n",
                "down_sum",
                "down_advantage_sum",
                "down_wins",
                "down_square_sum",
            ]
        )
        for idx, row in zip(indices, stats, strict=True):
            op, parts = rules[idx]
            w.writerow([idx, op, " | ".join(names[x] for x in parts), *row])


def report_final(b, days, span, chosen, names, trials, out):
    compiled = compile_masks(chosen)
    fmt = (len(span), len(chosen), len(HORIZONS))
    net = np.full(fmt, np.nan)
    ref = np.full(fmt, np.nan)
    down = np.zeros(len(span), bool)
    slot = np.zeros((len(span), len(chosen)), int)
    logs = []
    for r, t in enumerate(span):
        if t not in days:
            continue
        votes, y, decline, syms = days[t]
        down[r] = decline
        _, _, k, ids = paired(votes, y[:, 0], compiled)
        slot[r] = k
        net[r] = 0.10 * y[ids].sum(axis=1)
        ref[r] = (
            0.10
            * np.vstack(
                [np.zeros(len(HORIZONS)), y[: min(len(votes), 3)].cumsum(axis=0)]
            )[k]
        )
        for j in range(len(chosen)):
            logs.append(
                [
                    j + 1,
                    b.index[t],
                    b.index[t + 1],
                    decline,
                    " ".join(syms[ids[j, : k[j]]]),
                    " ".join(syms[: k[j]]),
                    net[r, j, 0],
                    ref[r, j, 0],
                ]
            )
    pd.DataFrame(
        logs,
        columns=[
            "finalist",
            "signal",
            "session",
            "decline",
            "selected",
            "matched",
            "net",
            "control",
        ],
    ).to_csv(out / "combo_days.csv", index=False)
    rows = []
    for j, (op, rule) in enumerate(chosen):
        item = dict(operator=op, signals=[names[z] for z in rule], horizons={})
        for m, h in enumerate(HORIZONS):
            x, y = net[:, j, m], ref[:, j, m]
            active = slot[:, j] > 0
            ok = np.isfinite(x) & np.isfinite(y) & active
            d = ok & down
            sparse = d & (np.arange(len(span)) % h == 0)
            item["horizons"][h] = dict(
                n=int(ok.sum()),
                mean=avg(x[ok]),
                down=int(d.sum()),
                mean_down=avg(x[d]),
                hit=avg(x[d] > 0),
                diff=avg((x - y)[d]),
                spaced=int(sparse.sum()),
                spaced_diff=avg((x - y)[sparse]),
                unmeasured=int((active & ~ok).sum()),
            )
            if h == 1:
                item["uncertainty"] = bootstrap(x, y, d, trials)
                item["absolute"] = bootstrap(x, np.zeros_like(x), d, trials)
        rows.append(item)
    return rows


def run(home, out):
    out.mkdir(parents=True, exist_ok=True)
    b = pd.read_parquet(home / "index.parquet")
    pool = pd.read_parquet(home / "pool.parquet")
    names = (
        list(NAMES)
        + [k for k in pool if k.startswith(("G_", "C_"))]
        + ["flow", "off", "on", "lowbeta", "calm"]
    )
    train, val, test = splits(b)
    mask = pool.day.between(b.index[train.start], b.index[train.stop - 1])
    seen = set()
    active = []
    for k, name in enumerate(names):
        vote = pool[name].values[mask]
        digest = np.packbits(vote).tobytes()
        if digest not in seen and 100 <= vote.sum() <= len(vote) - 100:
            active.append(k)
        seen.add(digest)
    rules, nold = expanded(names, active)
    print("inputs", len(active), len(rules), flush=True)
    days = prepare(b, pool, names)
    del pool
    # Batch the search to bound resident memory and keep the vote table cache-friendly.
    chunks = []
    for off in range(0, len(rules), 50000):
        chunks.append(evaluate(days, train, rules[off : off + 50000]))
        print("scored", off + len(chunks[-1]), flush=True)
    raw = np.vstack(chunks)
    order = ranking(raw, 70)
    groups = {}
    for k in order:
        op, parts = rules[k]
        tag = ("legacy" if k < nold else "new") + "_" + op + "_" + str(len(parts))
        batch = groups.setdefault(tag, [])
        if len(batch) < 25:
            batch.append(int(k))
    shortlist = list(itertools.chain.from_iterable(groups.values()))
    known = set(rules)
    parents = [rules[k][1] for k in order if rules[k][0] == "AND"][:64]
    children = sorted(
        {
            ("AND", tuple(sorted(set(a) | set(c))))
            for a, c in itertools.combinations(parents, 2)
        }
        - known
    )
    if children:
        trial = evaluate(days, train, children)
        shortlist.extend(len(rules) + int(k) for k in ranking(trial, 70)[:25])
        raw = np.vstack([raw, trial])
        rules += children
    write(out / "combo_train.csv", names, rules, raw, range(len(rules)))
    valid = evaluate(days, val, [rules[k] for k in shortlist])
    write(out / "combo_validation.csv", names, rules, valid, shortlist)
    final = []
    # Avoid reporting several equivalent validation selections as independent evidence.
    unique = set()
    for i in ranking(valid, 30):
        key = valid[i].round(11).tobytes()
        if key in unique:
            continue
        unique.add(key)
        final.append(shortlist[i])
        if len(final) == 15:
            break
    if not final:
        raise RuntimeError("No validation finalists")
    selected = [rules[k] for k in final]
    write(out / "combo_test.csv", names, rules, evaluate(days, test, selected), final)
    summary = dict(
        count=len(rules),
        legacy=nold,
        children=len(children),
        validation=len(shortlist),
        test_ids=final,
        operators=dict(Counter(z[0] for z in rules)),
        unique_features=len(active),
        features=len(names),
        periods=[
            [b.index[z.start], b.index[z.stop - 1], sum(t in days for t in z)]
            for z in (train, val, test)
        ],
        digest=hashlib.sha256(json.dumps(rules).encode()).hexdigest(),
        finalists=report_final(b, days, test, selected, names, len(rules), out),
    )
    (out / "combinations.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2)
    )
    print("complete", summary["count"], len(shortlist), len(final), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--home", type=Path, default=Path("data/derived"))
    parser.add_argument("--out", type=Path, default=Path("data/study"))
    a = parser.parse_args()
    run(a.home, a.out)
