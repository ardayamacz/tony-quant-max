"""Closed, non-overlapping H-session baskets. No fitting, searching or adoption."""
from datetime import date
from math import fsum, sqrt
from statistics import mean, stdev

from market_rules import trading_end

from .exits import HORIZONS, SLIPS, WEIGHTS, net
from .signals import MODELS


def statistics(values, h):
    x = [v for v in values if v is not None]
    missing = len(values) - len(x)
    out = dict(n=len(x), missing=missing, mean=mean(x) if x else None,
               win=sum(v > 0 for v in x) / len(x) if x else None,
               cagr=None, sharpe=None, max_dd=None)
    if not x or missing:
        return out
    scale = 252 / h
    equity = peak = 1.
    dd = 0.
    for r in x:
        equity *= 1 + r
        peak = max(peak, equity)
        dd = min(dd, equity / peak - 1)
    sigma = stdev(x) if len(x) > 1 else 0
    out.update(cagr=equity ** (scale / len(x)) - 1 if len(x) >= scale else None,
               sharpe=mean(x) / sigma * sqrt(scale) if sigma else None, max_dd=dd,
               total=equity - 1)
    return out


def forward_stats(records):
    """All mature labels count once per signal. Compound only non-overlapping cohorts."""
    tables = {}
    for h in HORIZONS:
        rows = sorted((o for o in records if o["h"] == h), key=lambda o: o["day"])
        selected = []
        for o in rows:
            if not selected or o["day"] >= selected[-1]["end"]:
                selected.append(o)
        if not selected:
            continue
        for model in MODELS:
            for rule in WEIGHTS:
                for mode in ("PROXY", "checked"):
                    for slip in SLIPS:
                        key = f"{h}/{model}/{rule}/{mode}/{slip}"
                        values = [(o["results"][model][rule][mode] or {}).get(str(slip))
                                  for o in selected]
                        tables[key] = statistics(values, h)
    return tables


def evaluate(rows, h, slip):
    """Cash stays cash. Universe consists of eligible stocks at t, with H close exits."""
    net_values, bench = [], []
    for r in rows:
        net_values.append(None if r["raw"] is None else fsum(
            w * net(v, slip) for w, v in r["raw"]))
        bench.append(None if r["universe"] is None else net(r["universe"], slip))
    x = statistics(net_values, h)
    u = statistics(bench, h)
    x["universe"] = u
    x["excess_cagr"] = (x["cagr"] - u["cagr"] if x["cagr"] is not None
                        and u["cagr"] is not None else None)
    x["excess_total"] = (x["total"] - u["total"] if "total" in x and "total" in u else None)
    paired = [(v, u) for v, u in zip(net_values, bench) if v is not None and u is not None]
    if x["missing"] or u["missing"]:
        # Explicit sensitivity only. Never relabel a subset as full-period CAGR.
        cohort = statistics([v for v, _ in paired], h)
        matched = statistics([u for _, u in paired], h)
        cohort["annualized_observed"] = cohort.pop("cagr")
        bench_rate = matched["cagr"]
        cohort["excess_annualized_observed"] = (
            cohort["annualized_observed"] - bench_rate if bench_rate is not None else None)
        cohort["omitted"] = len(rows) - len(paired)
        cohort.pop("missing")
        x["observed_only"] = cohort
    return x


def market_session(day):
    # BIST cancelled 8 February and suspended the next four working days.
    # https://www.kap.org.tr/tr/Bildirim/1111497
    return (not "2023-02-08" <= day <= "2023-02-14"
            and bool(trading_end(date.fromisoformat(day))))


def study(raw, benchmark, start="2018-01-01", end="2026-12-31"):
    """A fixed-design replay on the repo snapshot. No historical execution attestations."""
    import numpy as np
    import pandas as pd

    from .exits import first_touch, stops
    from .signals import indicators, rank

    index = raw[benchmark].loc[start:end].adj_close
    if not index.index.is_unique or not index.index.is_monotonic_increasing or not (index > 0).all():
        raise ValueError("invalid benchmark calendar")
    # Reject synthetic index prints on non-sessions before testing continuity.
    closed = [d for d in index.index if not market_session(d)]
    index = index.drop(closed)
    symbols = sorted(set(raw) - {benchmark})
    frames = {s: indicators(raw[s], index.index) for s in symbols}
    features = pd.concat(frames, names=["symbol", "day"]).swaplevel().sort_index()
    prices = {s: f[["o", "l", "c"]].to_numpy() for s, f in frames.items()}
    days = list(index.index)
    changes = index.pct_change(fill_method=None).to_numpy()
    output = dict(kind="HISTORICAL_PROXY", promoted=False, days=len(days),
                  symbols=len(symbols), start=days[0], end=days[-1], series={},
                  costs_bps_each_way=SLIPS, commission=0, oos_start="2024-01-01",
                  limitations=["fixed membership", "no historic VBTS, auction or fill proof",
                               "benchmark reports coverage of priced constituents",
                               "periods spanning a year boundary omitted from annual slices"])
    coverage = pd.concat({s: f["valid"] for s, f in frames.items()}, axis=1).sum(axis=1)
    output["calendar_excluded"] = closed
    output["thin_sessions"] = {d: int(n) for d, n in coverage.iloc[99:].items() if n < 5}
    output["source_gaps"] = {}
    for d in days:
        counts = {"missing": 0, "invalid": 0, "zero_volume": 0}
        for s in symbols:
            f = raw[s]
            if d < f.index[0]:
                continue
            if d not in f.index:
                counts["missing"] += 1
            elif not np.isfinite(f.at[d, "volume"]) or f.at[d, "volume"] <= 0:
                counts["zero_volume"] += 1
            elif not np.isfinite(frames[s].at[d, "c"]):
                counts["invalid"] += 1
        if sum(counts.values()) >= 5:
            output["source_gaps"][d] = counts
    output["unpriced"] = {}
    for h in HORIZONS:
        samples = {(m, r): [] for m in MODELS for r in WEIGHTS}
        coverage = []
        for i in range(99, len(days)-h, h):
            day = days[i]
            x = features.loc[day]
            x = x.loc[x.valid]
            picks, _ = rank(x, "DOWN" if changes[i] < 0 else "UP" if changes[i] > 0 else "SIDEWAYS")
            paths = {s: prices[s][i+1:i+1+h] for s in x.index}
            u = [p[-1, 2]/p[0, 0]-1 for p in paths.values() if np.isfinite(p).all()]
            coverage.append([day, len(u), len(x)])
            for model, slots in picks.items():
                for rule, weights in WEIGHTS.items():
                    raw_values = [] if slots else None
                    for slot, w in zip(slots, weights):
                        path = paths[slot["symbol"]]
                        hit = first_touch(path, stops(slot["atr_frac"]).get(rule))
                        if hit is None:
                            raw_values = None
                            break
                        raw_values.append((w, float(hit[1]/path[0, 0]-1)))
                    samples[model, rule].append(dict(day=day, entry=days[i+1], end=days[i+h],
                                                     universe=float(mean(u)) if u else None,
                                                     raw=raw_values))
        output["coverage_H"+str(h)] = coverage
        for (model, rule), rows in samples.items():
            output["unpriced"][f"{h}/{model}/{rule}"] = [
                r["day"] for r in rows if r["raw"] is None]
            periods = {"all": rows, "oos": [r for r in rows if r["entry"] >= "2024-01-01"]}
            for y in range(2018, 2027):
                periods[str(y)] = [r for r in rows if r["entry"][:4] == r["end"][:4] == str(y)]
            for b in SLIPS:
                output["series"][f"{h}/{model}/{rule}/{b}"] = {
                    k: evaluate(v, h, b) for k, v in periods.items()}
    return output
