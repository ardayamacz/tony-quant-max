"""Offline replay of existing policies. Run in the full research copy, never in the live job.

PYTHONPATH=. python tests/audit_selection_stability.py
"""
from contextlib import closing
from pathlib import Path
import json
import sqlite3

import numpy as np
import pandas as pd

import selection_lab as lab
import score_xtony as score
from radar_research import build_panel
from xtony import WEIGHTS

DB = Path("data/market.sqlite")
END = "2026-12-17"


def earlier():
    """Use actual observed sessions for early years without a verified holiday calendar."""
    symbols = json.loads(Path("universe_all.json").read_text())["symbols"]
    with closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        prices = pd.read_sql_query(
            "SELECT symbol,day,open,high,low,close,adj_close,volume FROM bars "
            "WHERE day BETWEEN '2020-01-01' AND '2024-12-31' "
            "AND source NOT LIKE '%SYNTHETIC%' ORDER BY day", db)
    frames = {s: f.set_index("day").drop(columns="symbol") for s, f in prices.groupby("symbol")}
    if len(set(symbols) & frames.keys()) < 400:
        raise ValueError("Full research copy required")
    b = frames["XU100.IS"].reindex(sorted(prices.day.unique()))
    refs = pd.read_csv("radar_index_references.csv", index_col="day")[["open", "close"]]
    # Additional secondary references and URLs in docs/secim-plani.md. Never write them to bars.
    refs.loc["2020-12-25"] = [1432.68, 1426.03]
    refs.loc["2021-04-02"] = [1434.91, 1430.19]
    missing = b.index[b.close.isna() & b.open.isna()].intersection(refs.index)
    b.loc[missing, ["open", "close"]] = refs.loc[missing]
    b["adj_close"] = b.close
    if b[["open", "close"]].isna().any().any():
        raise ValueError("Unresolved historical index reference")
    dates = dict(zip(b.index[:-1], b.index[1:]))
    parts = [score.panel(frames[s], b, s) for s in symbols if s in frames]
    p = score.add_scores(pd.concat([v for v in parts if not v.empty], ignore_index=True))
    p["benchmark"] = p.execution_market
    p["execution"] = p.day.map(dates)
    return p[p.execution.notna()]


def predict_as_of_month(p, start):
    batches = []
    for month in sorted(set(p.loc[p.day >= start, "day"].str[:7])):
        boundary = month + "-01"
        history = p[(p.day < boundary) & (p.execution < boundary)]
        model = lab.fit_month(history, month)
        day_rows = p.loc[p.day.str.startswith(month + "-"), lab.KNOWN]
        batches.append(lab.predict(day_rows, model))
    return pd.concat(batches)


def weights(p):
    """Score all eligible names before the display cap, change just one weight at a time."""
    keys = list(WEIGHTS)
    old = np.array(list(WEIGHTS.values()))
    variants = {"current": old, "equal": np.full(len(keys), 1 / len(keys))}
    for i, key in enumerate(keys):
        for multiplier in (0, .5):
            w = old.copy()
            w[i] *= multiplier
            variants[f"{key} x {multiplier}"] = w / w.sum()
    ranked = p.groupby("day")[keys].rank(pct=True, method="average")
    actual = p[["net1", "benchmark"]]
    days = sorted(p.day.unique())
    market = p.groupby("day").benchmark.first()
    settled = p.groupby("day").execution.first()
    out = {}
    for name, w in variants.items():
        new = sum(ranked[k] * v for k, v in zip(keys, w))
        features = p[["symbol", "daily_excess", "day"]].copy()
        features["BASE"] = (100 * new).map(lambda x: round(float(x), 2))
        if name == "current" and not features.BASE.equals(p.BASE):
            raise AssertionError("Score drift")
        g = lab.outcomes(features, actual, "BASE", days, 20)
        if name == "current":
            base = g
            continue
        ok = g.net.notna() & base.net.notna() & market.notna()
        hit = lambda s: s.net.gt(market.clip(lower=0)).astype(float)
        delta = pd.DataFrame(dict(joint=hit(g)-hit(base), net=g.net-base.net, loss=g.losses-base.losses))
        out[name] = {}
        for year in sorted({d[:4] for d in days}):
            keep = ok & settled.str.startswith(year) & settled.index.str.startswith(year)
            out[name][year] = dict(n=int(keep.sum()), **delta.loc[keep].mean().to_dict())
    return out


def loss_bounds(pred, actual):
    """Bound missing binary losses for both rules jointly, preserving common stocks."""
    def exposure(key):
        chosen = lab.pick(pred, key)
        return 1. / chosen.groupby("day").symbol.transform("size")
    # For a given stock on a given day, both methods must see the same loss event.
    diff = exposure("TAIL").sub(exposure("BASE"), fill_value=0)
    net = actual.loc[diff.index, "net1"]
    known = diff[net <= -.03].sum()
    unknown = diff[net.isna()]
    days = pred.day.nunique()
    return [float((known + unknown.clip(upper=0).sum()) / days),
            float((known + unknown.clip(lower=0).sum()) / days)]


def tie_impact(pred):
    """Replay the legacy secondary sort after the same published 15-name cap."""
    expected = lab.pick(pred, "BASE").groupby("day").symbol.agg(list)
    old = pred.sort_values(["day", "BASE", "symbol"], ascending=[True, False, True])
    legacy = old.groupby("day").head(3).groupby("day").symbol.agg(list)
    return dict(days=len(expected), order=sum(expected[d] != legacy[d] for d in expected.index),
                members=sum(set(expected[d]) != set(legacy[d]) for d in expected.index))


def down_attribution(pred, actual, market, base, tail):
    """Next-session index direction is observed only after selections have been locked."""
    from radar_research import intervals

    down = market.lt(0) & base.net.notna() & tail.net.notna()
    base_hit = base.net.gt(0)
    tail_hit = tail.net.gt(0)
    diff = tail_hit.astype(float) - base_hit.astype(float)
    out = dict(days=int(down.sum()), rescued=int((down & tail_hit & ~base_hit).sum()),
               forfeited=int((down & base_hit & ~tail_hit).sum()), hit_ci=intervals(diff.where(down)))
    for key, result in (("BASE", base), ("TAIL", tail)):
        chosen = lab.pick(pred, key)
        picked = chosen[chosen.day.isin(down.index[down])]
        r = actual.loc[picked.index, "net1"]
        if r.isna().any():
            raise AssertionError("Incomplete pair in attribution")
        loss, winner = r.le(-.03), r.ge(.03)
        # First average inside the basket, then weight each session equally.
        def daily_average(x):
            return float(x.groupby(picked.day).mean().mean())
        item = dict(loss_share=daily_average(loss), winner_share=daily_average(winner),
                    negative=daily_average(r.where(loss, 0.)),
                    middle=daily_average(r.where(~(loss | winner), 0.)),
                    positive=daily_average(r.where(winner, 0.)),
                    mean=float(result.net[down].mean()))
        if not np.isclose(item["negative"] + item["middle"] + item["positive"],
                          item["mean"], rtol=0., atol=1e-12):
            raise AssertionError("Loss and winner contributions do not sum to the basket")
        out[key] = item
    # Isolate the risk term from the change to the base success ranking.
    adapt = lab.outcomes(pred, actual, "ADAPT", market.index, 20)
    trio = down & adapt.net.notna()
    out["triple_comparison"] = dict(days=int(trio.sum()), **{
        key: dict(positive=float(v.net[trio].gt(0).mean()), loss=float(v.losses[trio].mean()),
                  mean=float(v.net[trio].mean()))
        for key, v in (("BASE", base), ("ADAPT", adapt), ("TAIL", tail))})
    return out


def audit(p, start):
    pred = predict_as_of_month(p, start)
    actual = p.loc[pred.index, ["net1", "benchmark"]]
    days = sorted(pred.day.unique())
    market = actual.groupby(pred.day).benchmark.first().reindex(days)
    whole = actual.notna().all(axis=1).groupby(pred.day).all().reindex(days)
    base = lab.outcomes(pred, actual, "BASE", days, 20)
    tail = lab.outcomes(pred, actual, "TAIL", days, 20)
    report = dict(setups=len(days), full_gate=int(whole.sum()),
                  own_gate=int((base.net.notna() & market.notna()).sum()),
                  loss_bounds=loss_bounds(pred, actual), ties=tie_impact(pred),
                  down=down_attribution(pred, actual, market, base, tail),
                  old=lab.comparison(tail[whole], base[whole], market[whole]),
                  paired=lab.comparison(tail, base, market), by_year={}, penalties={})
    settled = p.groupby("day").execution.first().reindex(days)
    for year in sorted({d[:4] for d in days}):
        same_year = settled.str.startswith(year) & settled.index.str.startswith(year)
        report["by_year"][year] = lab.comparison(tail[same_year], base[same_year], market[same_year])
    for coef in (0., .25, .50, .75, 1.):
        ranked = pred.assign(TAIL=pred.prob - coef * pred["tail"])
        trial = lab.outcomes(ranked, actual, "TAIL", days, 20)
        report["penalties"][str(coef)] = lab.comparison(trial, base, market)
    report["weights"] = weights(p[p.day >= start])
    return report


if __name__ == "__main__":
    early = audit(earlier(), "2021-01-01")
    _, _, b, _, _, p = build_panel(DB, END, True)
    p = p.copy()
    p["execution"] = p.day.map(dict(zip(b.index[:-1], b.index[1:])))
    latest = audit(p, "2025-01-01")
    print(json.dumps(dict(status="REUSED_HISTORICAL_BENCHMARK", champion_promoted=0,
                          early=early, latest=latest), allow_nan=False, indent=2))
