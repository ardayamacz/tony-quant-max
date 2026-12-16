"""Research panel based on the persisted ledger. Read-only. Current constituents only."""

import sqlite3
import pandas as pd
import numpy as np
import tony
from indicators_xtony import calculate
from market_rules import net_return
from research_features import (
    grid,
    extra_factors,
    challengers,
    patterns,
    indicator_votes,
    regime_frame,
)
from score_xtony import panel, add_scores

HORIZONS = (1, 2, 3, 5, 10, 15, 20, 40)


def exits(f, d, regime):
    """All decisions formed at close use the next open. Stops are long-only."""
    o, h, l, c = f.open, f.high, f.low, f.close
    factor = f.adj_close / c
    entry = o.shift(-1)
    out = {}
    valid = (
        (factor > 0)
        & (f.volume > 0)
        & (h > l)
        & (l > 0)
        & o.between(l, h)
        & c.between(l, h)
    )
    # Cumulative window validation. Any unobservable path stays unmeasured.
    good = factor > 0
    atr = d["ATR 14"] / d.Close
    stop = entry * (1 - 2 * atr)
    target = entry * (1 + 3 * atr)
    rules = {
        "atr": (stop, target),
        "trail": (stop, None),
        "partial": (stop, entry * (1 + 2 * atr)),
        "levels": (d.Low.rolling(20).min() / factor, d.High.rolling(20).max() / factor),
        "regime": (entry * (1 - atr * np.where(regime == "OFF", 1.25, 2.5)), target),
    }
    for sl in (0.015, 0.03, 0.05):
        for rr in (1, 2, 3):
            rules[f"fix{sl:g}_{rr}"] = (entry * (1 - sl), entry * (1 + sl * rr))
    for n in (7, 14, 21):
        for sl, rr in ((1, 2), (1.5, 3), (2, 4)):
            a = d["ATR 14"] / d.Close if n == 14 else _atr(d, n) / d.Close
            rules[f"atr{n}_{sl:g}_{rr}"] = (entry * (1 - sl * a), entry * (1 + rr * a))
    triggers = {
        "trend": d.Close < d["EMA 20"],
        "momentum": d["RSI 14"] < 45,
        "flow": (d["CMF 20"] < 0) & (d["RVOL 20"] > 1),
    }
    state = {k: pd.Series(np.nan, index=f.index) for k in [*rules, *triggers]}
    active = {k: pd.Series(True, index=f.index) for k in state}
    half = pd.Series(np.nan, index=f.index)
    for i in range(1, max(HORIZONS) + 1):
        op, hi, lo, end = [s.shift(-i) for s in (o, h, l, c)]
        good &= valid.shift(-i, fill_value=False) & (
            (factor.shift(-i) / factor - 1).abs() <= 0.001
        )
        if i in HORIZONS:
            out[f"net{i}"] = net_return(entry, end).where(good)
            out[f"stress{i}"] = net_return(entry, end, 0.002).where(good)
        if i > 5:
            continue
        for k, (floor, cap) in list(rules.items()):
            # Evaluate opening gaps before the range. If sequence is unknown prefer the stop.
            valid_levels = (floor > 0) & ((floor < entry) if i == 1 else True)
            if cap is not None:
                valid_levels &= cap > entry
            active[k] &= good & valid_levels
            a = active[k]
            gap_win = (op >= cap) if cap is not None else False
            stop_hit = a & (lo <= floor) & ~np.asarray(gap_win)
            take_hit = a & ~stop_hit & ((hi >= cap) if cap is not None else False)
            price = np.minimum(op, floor)
            if k == "partial":
                first = take_hit & half.isna()
                half = half.mask(first, cap)
                price = (half.fillna(price) + price) / 2
                take_hit = a & False
                # A gap through the first target guarantees 1/2 before a later stop.
                stop_hit = a & (lo <= floor)
            state[k] = state[k].mask(stop_hit, price)
            if cap is not None:
                state[k] = state[k].mask(take_hit, cap)
            a &= ~stop_hit & ~take_hit
            if i == 5:
                state[k] = state[k].mask(
                    a, (half.fillna(end) + end) / 2 if k == "partial" else end
                )
            if k == "trail":
                rules[k] = (np.maximum(floor, hi * (1 - 2 * atr)), None)
        for k, trigger in triggers.items():
            a = active[k]
            a &= good
            hit = a & trigger.shift(1 - i, fill_value=False) & (i > 1)
            state[k] = state[k].mask(hit, op)
            a &= ~hit
            if i == 5:
                state[k] = state[k].mask(a, end)
    for name, price in state.items():
        out["exit_" + name] = net_return(entry, price)
    return pd.DataFrame(out, index=f.index)


def _atr(d, n):
    c = d.Close.shift()
    return (
        pd.concat([d.High - d.Low, (d.High - c).abs(), (d.Low - c).abs()], axis=1)
        .max(axis=1)
        .ewm(alpha=1 / n, adjust=False, min_periods=n)
        .mean()
    )


def build(path, tail=None):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    b = tony.load(db, tony.CFG["benchmark"])
    if tail:
        b = b.tail(tail)
    if not b.index.is_unique or len(b) < 300:
        raise ValueError("Benchmark history insufficient")
    from wide_reconcile import market_gaps

    gaps = market_gaps(db, b.index)
    if gaps:
        b = b.reindex(b.index.union(pd.Index(gaps, name=b.index.name)).sort_values())
        b["available"] = b.adj_close.rolling(62).count().eq(62)
    inputs = {s: tony.load(db, s).reindex(b.index) for s in sorted(tony.CFG["symbols"])}
    db.close()
    closes = pd.DataFrame({k: f.adj_close for k, f in inputs.items()})
    rg = regime_frame(b, closes)
    br = b.adj_close.pct_change(fill_method=None)
    daily = []
    pool = []
    events = []
    for sym, x in inputs.items():
        r = x.adj_close.pct_change(fill_method=None)
        d = calculate(x)
        # Reset path-dependent indicators at missing dates, including pre-listing gaps.
        available = x.adj_close.notna()
        if not available.all():
            pieces = [
                calculate(g)
                for _, g in x[available].groupby((~available).cumsum()[available])
            ]
            if not pieces:
                continue
            d = pd.concat(pieces).reindex(b.index)
        p = panel(x, b, sym)
        valid = (x.close * x.volume).shift().rolling(20).median() >= 1e7
        valid &= (x.volume > 0) & (r.abs().rolling(60).max() <= 0.25)
        if "available" in b:
            valid &= b.available
        mask = valid & (r > 0) & (r > br)
        y = exits(x, d, rg)
        flags = indicator_votes(d)
        pats = patterns(d)
        pa = pd.concat([pats, flags[["SMA 50", "CMF 20"]], y[["net1"]]], axis=1)
        pa = pa.loc[valid & pats.any(axis=1)].copy()
        pa["symbol"] = sym
        events.append(pa)
        z = flags.loc[mask].copy()
        z["excess"] = r - br
        z["rel20"] = x.adj_close.pct_change(
            20, fill_method=None
        ) - b.adj_close.pct_change(20, fill_method=None)
        z["symbol"] = sym
        for horizon in HORIZONS:
            z[f"net{horizon}"] = y[f"net{horizon}"]
        z["day"] = z.index
        pool.append(z)
        if "available" in b:
            p = p[b.available.loc[p.index]]
        if p.empty:
            continue
        p = p.drop(columns=[k for k in p if k.startswith("net") or "_stop" in k])
        factors = extra_factors(x, b, d)
        p = pd.concat(
            [
                p,
                factors.loc[p.index],
                y.loc[p.index],
                grid(d).loc[p.index].add_prefix("P_"),
                flags.loc[p.index].add_prefix("I_"),
            ],
            axis=1,
        )
        p["regime"] = rg
        daily.append(p)
    data = add_scores(pd.concat(daily, ignore_index=True))
    data = pd.concat([data, challengers(data)], axis=1)
    return b, data, pd.concat(pool, ignore_index=True), pd.concat(events)
