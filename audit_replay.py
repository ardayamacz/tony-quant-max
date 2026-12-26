"""Reproducible offline THB sensitivity study, separate from every production data writer."""

import json
import sqlite3
import sys
from datetime import date
from pathlib import Path

import numpy as np

from bist_daily import parse
from feedback_research import avg, fit, predict, rank_metrics, simulate, top, validate
from feedback_store import digest, measure
from market_rules import prior_session
from xtony import WEIGHTS, rank_components

END = "2026-12-25"


def panel(path, count=170):
    days = [END]
    while len(days) < count:
        days.append(prior_session(date.fromisoformat(days[-1])))
    days.reverse()
    symbols = json.loads(Path("universe_all.json").read_text())["symbols"]
    db = sqlite3.connect("file:data/market.sqlite?mode=ro", uri=True)
    bm = {
        d: [o, c] for d, o, c in db.execute("SELECT day,open,close FROM bars WHERE symbol='XU100.IS'")
    }
    db.close()
    markets = {}
    for day in days:
        f = path / (day.replace("-", "") + "1.zip")
        market = parse(f.read_bytes(), day)
        market["benchmark"] = bm[day]
        market["bars"] = {s: market["bars"][s] for s in symbols if s in market["bars"]}
        markets[day] = market
    return markets, symbols


def replay(markets, symbols):
    dates = list(markets)
    cube = np.full((len(dates), len(symbols), 4), np.nan)
    for i, day in enumerate(dates):
        for j, s in enumerate(symbols):
            b = markets[day]["bars"].get(s)
            if b and b["c"] > 0:
                cube[i, j] = [b["c"], b["v"], float(bool(b["action"] or b["suspended"])), b["prev"]]
    c, v, actions, prev = cube.transpose(2, 0, 1)
    bm = np.array([markets[d]["benchmark"][1] for d in dates])
    br = np.diff(bm) / bm[:-1]
    r = c[1:] / c[:-1] - 1
    data = {}
    for i in range(61, len(dates)):
        day = dates[i]
        prior = r[i - 61 : i - 1]
        prior_b = br[i - 61 : i - 1]
        down = prior_b < 0
        hit = (prior[down] > 0).mean(0)
        ex = (prior[down] - prior_b[down, None]).mean(0)
        tr = np.median((v[i - 20 : i] * c[i - 20 : i]), axis=0)
        baseline = v[i - 20 : i].mean(0)
        vol = v[i] / np.where(baseline > 0, baseline, np.nan)
        rel = c[i] / c[i - 20] - bm[i] / bm[i - 20]
        daily = r[i - 1]
        valid = (
            np.isfinite(c[i - 61 : i + 1]).all(0)
            & np.isfinite(vol)
            & (np.max(actions[i - 60 : i + 1], axis=0) == 0)
            & (np.max(abs(c[i - 61 : i] - prev[i - 60 : i + 1]), axis=0) < 0.005)
            & (np.max(abs(r[i - 61 : i]), axis=0) <= 0.25)
            & (down.sum() >= 10)
        )
        group = []
        for j in np.flatnonzero(valid):
            gates = {
                "not_positive_today": daily[j] <= 0,
                "daily_excess": daily[j] <= br[i - 1],
                "relative_20": rel[j] <= 0,
                "liquidity": tr[j] < 1e7 or v[i, j] <= 0,
                "down_hit_rate": hit[j] < 0.45,
                "down_excess": ex[j] <= 0,
            }
            features = dict(
                daily_return=float(daily[j]),
                daily_excess=float(daily[j] - br[i - 1]),
                relative_20=float(rel[j]),
                down_hit_rate=float(hit[j]),
                down_excess=float(ex[j]),
                volume_ratio=float(vol[j]),
                median_turnover_try=float(tr[j]),
            )
            row = dict(
                day=day,
                symbol=symbols[j],
                id=day + symbols[j],
                source="HISTORICAL_REPLAY",
                features=features,
                failed=[k for k, vv in gates.items() if vv],
                market=float(br[i - 1]),
                outcomes={},
                trial={},
            )
            group.append(row)
        passing = [x for x in group if not x["failed"]]
        if passing:
            pts = rank_components([x["features"] for x in passing])
            for r0, score in zip(passing, sum(pts[k] for k in WEIGHTS) * 100):
                r0["score"] = round(float(score), 2)
            passing.sort(key=lambda x: (-x["score"], -x["features"]["daily_excess"], x["symbol"]))
            for rank, x in enumerate(passing, 1):
                x.update(rank=rank, selected=rank <= 3)
        # Lock the complete order before attaching any outcomes.
        for x in group:
            for n in (1, 2, 3, 5) if day >= "2026-12-21" else (1, 2):
                if i + n < len(dates):
                    x["outcomes"][n] = measure(x, dates[i + 1 : i + n + 1], markets)
        data[day] = group
    return data


def study(data, markets):
    # Two untouched separating sessions. No retraining after seeing either evaluation.
    days = sorted(data)[:-1]
    train = days[:-42]
    valid = days[-41:-21]
    test = days[-20:]
    if len(train) < 60:
        raise ValueError("insufficient daily partitions")
    learning = [
        r
        for d in train
        for r in data[d]
        if "liquidity" not in r["failed"]
        and "net" in r["outcomes"][1]
        and r["outcomes"][1]["end"] < valid[0]
    ]
    model = fit(learning)
    result = dict(
        kind="HISTORICAL_REPLAY",
        promoted=False,
        warmup=61,
        through=END,
        universe="2026-12-15 snapshot, raw prices, corporate-action paths excluded",
        digest=digest([m["digest"] for m in markets.values()]),
        model=model,
        train=[train[0], train[-1], len(train), len(learning)],
    )
    for tag, seg in [("validation", valid), ("oos", test)]:
        metrics = validate(model, seg, data)
        candidate = []
        for d in seg:
            rank = top(data[d])[:15]
            if not rank:
                continue
            trial = sorted(rank, key=lambda x: -predict(model, x))[:3]
            a = simulate(rank[:3])
            b = simulate(trial)
            if a["net"] is None or b["net"] is None:
                continue
            candidate.append(
                dict(
                    day=d,
                    base=a["net"],
                    trial=b["net"],
                    ic=rank_metrics(rank).get("ic"),
                    down=rank[0]["market"] < 0,
                )
            )
        metrics.update(
            start=seg[0],
            end=seg[-1],
            base=avg(x["base"] for x in candidate),
            trial=avg(x["trial"] for x in candidate),
            ic=avg(x["ic"] for x in candidate if x["ic"] is not None),
            paired=candidate,
        )
        result[tag] = metrics
    return result


if __name__ == "__main__":
    markets, symbols = panel(Path(sys.argv[1]))
    dataset = replay(markets, symbols)
    print(json.dumps(study(dataset, markets), ensure_ascii=False, allow_nan=False, indent=2))
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(
            json.dumps({d: g for d, g in dataset.items() if d >= "2026-12-21"}, allow_nan=False)
        )
