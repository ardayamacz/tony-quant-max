"""Wide, deterministic, bounded search separate from discovery-v1 forward registration."""

import itertools
import random
import hashlib
import json
import numpy as np
from discovery_xtony import RULES, NAMES, adaptive_rules
from indicator_experiments import CATALOG


def family():
    rng = random.Random(702)
    extra = set()
    # Collapse six exact logical aliases for the new sample. Keep legacy IDs intact.
    names = [
        i
        for i, n in enumerate(NAMES)
        if n
        not in {
            "-DI 14",
            "MACD Signal",
            "MACD Hist",
            "Momentum 10",
            "Bollinger Mid",
            "Keltner Mid",
        }
    ]
    known = set(RULES)
    while len(extra) < 8192:
        row = tuple(sorted(rng.sample(names, rng.randint(4, 8))))
        if row not in known and len({CATALOG[NAMES[i]] for i in row}) >= 3:
            extra.add(row)
    return (
        [("AND", r) for r in RULES + sorted(extra)]
        + [("OR", r) for r in RULES if len(r) == 2]
        + [("2/3", r) for r in RULES if len(r) == 3]
        + [
            ("WEIGHT", r)
            for r in itertools.islice((r for r in RULES if len(r) >= 4), 4096)
        ]
    )


def compile_masks(rules):
    ops = {}
    for i, (op, row) in enumerate(rules):
        ops.setdefault((op, len(row)), []).append((i, row))
    return [
        (
            kind,
            np.array([a for a, _ in group]),
            np.array([b for _, b in group], dtype=np.int32).T.copy(),
        )
        for (kind, _), group in ops.items()
    ]


def matches(variables, compiled):
    """A uint64 is a mask of up to 64 stocks ordered by excess. No labels here."""
    hit = np.empty(sum(len(i) for _, i, _ in compiled), dtype=np.uint64)
    for op, idx, args in compiled:
        a = variables[args[0]]
        if op == "AND":
            for j in args[1:]:
                a &= variables[j]
        elif op == "OR":
            a |= variables[args[1]]
        elif op == "2/3":
            b, c = variables[args[1]], variables[args[2]]
            a = (a & b) | (a & c) | (b & c)
        elif op == "WEIGHT":
            # First signal counts twice, remaining votes count once. Threshold 3.
            one = two = three = np.uint64(0)
            for j in args[1:]:
                v = variables[j]
                three = three | (two & v)
                two = two | (one & v)
                one = one | v
            a = (a & one) | three
        else:
            raise ValueError(op)
        hit[idx] = a
    return hit


def picks(votes, compiled):
    n = len(votes)
    out = np.full((sum(len(i) for _, i, _ in compiled), 3), n, dtype=np.int32)
    for offset in range(0, n, 64):
        piece = votes[offset : offset + 64]
        mask = np.packbits(
            np.pad(piece, ((0, 64 - len(piece)), (0, 0))).T, axis=1, bitorder="little"
        )
        m = matches(np.ascontiguousarray(mask).view("<u8").ravel(), compiled)
        for j in range(3):
            use = (out[:, j] == n) & (m != 0)
            # Lowest bit is an exact power of two, including bit 63.
            where = np.frexp((m & -m).astype(float))[1] - 1 + offset
            out[:, j] = np.where(use, where, out[:, j])
            m = np.where(use, m & (m - np.uint64(1)), m)
    return out


def prepare(pool, b):
    br = b.adj_close.pct_change(fill_method=None).shift(-1)
    out = []
    for day, g in pool.sort_values(
        ["day", "excess", "rel20", "symbol"], ascending=[True, False, False, True]
    ).groupby("day"):
        if not np.isfinite(br[day]):
            continue
        vv = g[list(NAMES)].to_numpy(dtype=bool)
        r = np.r_[g.net1.to_numpy(), 0.0]
        base = r[: min(len(g), 3)].sum() * 0.1
        out.append((day, vv, r, base, br[day] < 0))
    return out


def evaluate(days, rules):
    compiled = compile_masks(rules)
    obs, active, down, down_a, hit, total, sdown, diff, ddiff = np.zeros(
        (9, len(rules))
    )
    for dt, votes, r, base, is_down in days:
        if not np.isfinite(base):
            continue
        top = picks(votes, compiled)
        raw = r[top].sum(axis=1) * 0.1
        valid = np.isfinite(raw)
        trade = valid & (top[:, 0] < len(votes))
        net = np.where(valid, raw, 0)
        gap = np.where(valid, raw - base, 0)
        obs += valid
        active += trade
        total += net
        diff += gap
        if is_down:
            down += valid
            down_a += trade
            hit += net > 0
            sdown += net
            ddiff += gap
    return np.array([obs, active, down, down_a, hit, total, sdown, diff, ddiff]).T


def order(stats, required):
    n, a, d, ad, h, total, net, diff, gap = stats.T
    enough = (
        (n >= required)
        & (a >= required * 0.25)
        & (ad >= required * 0.08)
        & (d >= required * 0.25)
    )
    # Compare on paired dates. Shrink sparse gains and penalize negative means.
    score = (gap + np.minimum(net, 0)) / (d + 50) + 0.35 * diff / (n + 50)
    return sorted(np.flatnonzero(enough).tolist(), key=lambda i: (-score[i], i))


def describe(row):
    n, a, d, ad, h, total, net, diff, gap = row
    return dict(
        common=int(n),
        active=int(a),
        down=int(d),
        down_active=int(ad),
        down_hit=h / d if d else None,
        mean=total / n if n else None,
        down_mean=net / d if d else None,
        vs_pool=diff / n if n else None,
        down_vs_pool=gap / d if d else None,
    )


def run(pool, b):
    days = prepare(pool, b)
    if len(days) < 300:
        raise ValueError("At least 300 eligible sessions required")
    i, j = int(0.55 * len(days)), int(0.75 * len(days))
    train, val, test = days[: i - 2], days[i : j - 2], days[j:]
    rules = family()
    assert len(rules) == len(set(rules))
    raw = evaluate(train, rules)
    ranking = order(raw, len(train) * 0.55)
    finalist = []
    for op in ("AND", "OR", "2/3", "WEIGHT"):
        finalist.extend([k for k in ranking if rules[k][0] == op][:30])
    # Extra unions are generated only from the original training AND leaders.
    parents = [i for i in ranking if i < len(RULES)][:20]
    known = set(rules)
    offspring = [
        ("AND", r) for r in adaptive_rules(parents, 1, 256) if ("AND", r) not in known
    ]
    if offspring:
        new = evaluate(train, offspring)
        finalist.extend([len(rules) + k for k in order(new, len(train) * 0.55)[:30]])
        raw = np.vstack([raw, new])
        rules += offspring
    chosen = [rules[k] for k in finalist]
    validation = evaluate(val, chosen)
    ranked = order(validation, len(val) * 0.5)
    selected = ranked[:10]
    test_results = evaluate(test, [chosen[k] for k in selected])
    results = []
    for k, t in zip(selected, test_results):
        op, combo = chosen[k]
        results.append(
            dict(
                operator=op,
                indicators=[NAMES[i] for i in combo],
                train=describe(raw[finalist[k]]),
                validation=describe(validation[k]),
                test=describe(t),
            )
        )
    return dict(
        rules=len(rules),
        offspring=len(offspring),
        manifest=hashlib.sha256(json.dumps(rules).encode()).hexdigest(),
        counts={
            op: sum(x == op for x, _ in rules) for op in ("AND", "OR", "2/3", "WEIGHT")
        },
        splits=[[z[0][0], z[-1][0], len(z)] for z in (train, val, test)],
        screened=len(ranking),
        validation_count=len(chosen),
        results=results,
        limitations="Exploratory only. Pool baseline, 10% per slot, 10 bps per side. Original indicator IDs include logical aliases. Overlapping windows and multiple search, no approval.",
    )
