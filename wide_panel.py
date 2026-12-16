"""V7.1 offline wide panel. All fills are labels, never selection inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import pandas as pd
from indicators_xtony import calculate, divide, rsi, wild
from research_features import (
    extra_factors,
    challengers,
    grid,
    indicator_votes,
    patterns,
    regime_frame,
)
from score_xtony import add_scores, panel
from study_data import exits, HORIZONS
from wide_sources import COLS
from wide_reconcile import reconcile


def read_panel(home):
    info = json.loads((home / "snapshot.json").read_text())
    if info["cols"] != COLS:
        raise ValueError("Unexpected fields")
    for name in ["benchmark.csv", "macro.csv"] + [f"prices{k}.npz" for k in range(5)]:
        if (
            hashlib.sha256((home / name).read_bytes()).hexdigest()
            != info["hashes"][name]
        ):
            raise ValueError("Corrupt panel " + name)
    b = pd.read_csv(
        home / "benchmark.csv", index_col="day", float_precision="round_trip"
    )
    if (
        not b.index.is_unique
        or not b.index.is_monotonic_increasing
        or b.index[-1] != info["as_of"]
        or not (b[["close", "open", "adj_close"]] > 0).all().all()
    ):
        raise ValueError("Invalid benchmark")
    frames = {}
    for k in range(5):
        with np.load(home / f"prices{k}.npz", allow_pickle=False) as data:
            for sym, arr in zip(data["tickers"].tolist(), data["bars"], strict=True):
                if sym in frames:
                    raise ValueError("Duplicate symbol")
                f = pd.DataFrame(arr.T, index=b.index, columns=COLS)
                valid = (
                    np.isfinite(f).all(axis=1)
                    & (f.adj_close > 0)
                    & (f.volume >= 0)
                    & (f.low > 0)
                    & f.close.between(f.low, f.high)
                    & f.open.between(f.low, f.high)
                )
                if (~(f.isna().all(axis=1) | valid)).any():
                    raise ValueError("OHLCV " + sym)
                frames[sym] = f
    if set(frames) != set(info["symbols"]) or set(frames) != set(
        json.loads(Path("universe_all.json").read_text())["symbols"]
    ):
        raise ValueError("Universe mismatch")
    return b, frames, info


def new_parameters(d):
    """Continuous margins. Strictly positive is a vote. Missing history stays absent."""
    c, h, l, v = d.Close, d.High, d.Low, d.Volume
    out = {}
    for n in (3, 4, 6, 8, 11, 13, 17, 24, 35, 42):
        z = rsi(c, n)
        for lo, hi in ((30, 50), (40, 60), (50, 65), (50, 75), (60, 85)):
            out[f"RSI{n}_{lo}_{hi}"] = np.minimum(z - lo, hi - z)
        band = divide(c - l.rolling(n).min(), h.rolling(n).max() - l.rolling(n).min())
        for q in (0.35, 0.6, 0.85):
            out[f"channel{n}_{q}"] = band - q
        for q in (1.25, 1.75, 2.5, 3):
            out[f"medianVol{n}_{q}"] = v - q * v.shift().rolling(n).median()
        tr = pd.concat(
            [h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1
        ).max(axis=1)
        dist = divide(c - c.rolling(n).mean(), wild(tr, n))
        for mult in (1, 1.5, 2, 2.5):
            out[f"nonextended{n}_{mult}"] = np.minimum(dist, mult - dist)
    for n in (5, 10, 15, 20, 30, 45, 60, 90, 120):
        for k in (1, 2, 3, 4):
            out[f"break_hold{n}_{k}"] = c - h.shift(k).rolling(n).max()
            out[f"pullback{n}_{k}"] = np.minimum(
                c - c.rolling(n).mean(), c.shift(k) - c
            )
    return pd.DataFrame(out, index=c.index).replace([np.inf, -np.inf], np.nan)


def segment_features(frame):
    d = calculate(frame)
    gates = indicator_votes(d)
    margins = pd.concat([grid(d), new_parameters(d)], axis=1)
    if not margins.columns.is_unique:
        raise ValueError("Duplicate threshold")
    pat = patterns(d)
    return (
        d,
        gates,
        margins,
        pat[[name for name in pat if not name.endswith("_cancelled")]],
    )


def stock(args):
    sym, x, b, reg = args
    c = x.adj_close
    r = c.pct_change(fill_method=None)
    br = b.adj_close.pct_change(fill_method=None)
    liq = (x.close * x.volume).shift().rolling(20).median()
    valid = (liq >= 1e7) & (x.volume > 0) & (r.abs().rolling(61).max() <= 0.25)
    liquid = valid & (r > 0) & (r > br)
    if not liquid.any():
        return None
    parts = []
    avail = c.notna()
    for _, f in x[avail].groupby((~avail).cumsum()[avail]):
        if len(f) < 62 or not liquid.loc[f.index].any():
            continue
        parts.append(segment_features(f))
    d, flags, margins, pat = [
        pd.concat(parts_i).reindex(b.index) for parts_i in zip(*parts)
    ]
    p = panel(x, b, sym)
    y = exits(x, d, reg)
    factors = extra_factors(x, b, d)
    pool = pd.concat(
        [
            flags.loc[liquid].astype(bool),
            (margins.loc[liquid] > 0).add_prefix("G_"),
            pat.loc[liquid].astype(bool).add_prefix("C_"),
        ],
        axis=1,
    )
    pool["excess"] = r - br
    pool["rel20"] = c.pct_change(20, fill_method=None) - b.adj_close.pct_change(
        20, fill_method=None
    )
    pool["symbol"] = sym
    pool["day"] = pool.index
    pool["lowbeta"] = factors.down_beta < 0.8
    pool["flow"] = factors.cmf > 0.1
    pool["calm"] = factors.atr_units.between(-1, 2)
    pool["off"] = reg == "OFF"
    pool["on"] = reg == "ON"
    for h in HORIZONS:
        pool[f"net{h}"] = y[f"net{h}"]
    if p.empty:
        return None, pool
    p = p.drop(columns=[k for k in p if k.startswith("net") or "_stop" in k])
    p = pd.concat(
        [
            p,
            factors.loc[p.index],
            y.loc[p.index],
            margins.loc[p.index].add_prefix("P_"),
            flags.loc[p.index]
            .astype(float)
            .where(d.loc[p.index, flags.columns].notna())
            .add_prefix("I_"),
        ],
        axis=1,
    )
    p["regime"] = reg
    return p, pool


def build(home, out, workers=3, db="data/market.sqlite", last_db=None):
    t = time.monotonic()
    b, frames, info = read_panel(home)
    out.mkdir(parents=True, exist_ok=True)
    b, frames, gaps, report = reconcile(b, frames, db, last_db)
    report.to_csv(out / "reconcile.csv", index=False)
    print(
        "Inserted gaps",
        gaps,
        "Reconciled",
        report.sum(numeric_only=True).to_dict(),
        flush=True,
    )
    closes = pd.DataFrame({s: f.adj_close for s, f in frames.items()})
    reg = regime_frame(b, closes)
    b["regime"] = reg
    b.to_parquet(out / "index.parquet")
    scores = []
    ids = []
    summary = []

    def job():
        for s, f in sorted(frames.items()):
            yield s, f, b, reg

    with ProcessPoolExecutor(max_workers=workers) as executor:
        for i, (s, res) in enumerate(
            zip(sorted(frames), executor.map(stock, job(), chunksize=3))
        ):
            bars = closes[s].notna()
            rec = dict(
                symbol=s,
                first=closes[s].first_valid_index(),
                last=closes[s].last_valid_index(),
                bars=int(bars.sum()),
                missing_inside=int((~bars & bars.cummax() & bars[::-1].cummax()).sum()),
                liquid_pool=0,
                eligible=0,
                source=info["symbols"][s]["source"],
                error=info["symbols"][s].get("error"),
            )
            if res is not None:
                p, q = res
                rec["liquid_pool"] = len(q)
                ids.append(q)
                if p is not None:
                    scores.append(p)
                    rec["eligible"] = len(p)
            summary.append(rec)
            if i % 50 == 0:
                print(i, s, round(time.monotonic() - t, 1), flush=True)
    pd.DataFrame(summary).to_csv(out / "coverage.csv", index=False)
    p = add_scores(pd.concat(scores, ignore_index=True))
    p = pd.concat([p, challengers(p)], axis=1)
    q = pd.concat(ids, ignore_index=True)
    print("panels", p.shape, q.shape, round(time.monotonic() - t, 1), flush=True)
    p.to_parquet(out / "eligible.parquet", index=False)
    q.to_parquet(out / "pool.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/wide"))
    parser.add_argument("--out", type=Path, default=Path("data/derived"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--db", default="data/market.sqlite")
    parser.add_argument("--last-db")
    args = parser.parse_args()
    build(args.data, args.out, args.workers, args.db, args.last_db)
