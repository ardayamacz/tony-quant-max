"""Retrospective test of fixed closing radar policies. No fitting or promotion.

Example: python radar_research.py --db data/market.sqlite --through 2026-12-17
Uses an explicitly supplied research copy, never appends to the forward archive.
"""
import argparse
import json
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import score_xtony
from market_rules import next_session
from xtony import RULES

# Score column, slots, optional filter. Always compare on the same setup pool.
POLICIES = {
    "ALL": ("BASE", RULES["max_candidates"], None),
    "BASE1": ("BASE", 1, None),
    "BASE3": ("BASE", 3, None),
    "BALANCED": ("BALANCED", 3, None),
    "FLOW": ("FLOW", 3, None),
    "DEFENSIVE": ("DEFENSIVE", 3, None),
    "MOMENTUM": ("MOMENTUM", 3, None),
    "VOLUME": ("BASE", 3, "volume"),
    "RSI14": ("BASE", 3, "rsi"),
    "TREND": ("BASE", 3, "trend"),
    "CMF20": ("BASE", 3, "flow"),
    "MACD": ("BASE", 3, "macd"),
    "LOW_BETA": ("BASE", 3, "low_beta"),
}


def indicators(x):
    c = x.adj_close
    ema = lambda n: c.ewm(span=n, adjust=False, min_periods=n).mean()
    macd = ema(12) - ema(26)
    span = x.high - x.low
    mf = ((2 * x.close - x.high - x.low) / span.where(span > 0)).where(span != 0, 0) * x.volume
    return pd.DataFrame({
        "trend_ok": (c > c.rolling(50).mean()) & (ema(20) > ema(50)),
        "cmf20": mf.rolling(20).sum() / x.volume.rolling(20).sum(),
        "macd_hist": macd - macd.ewm(span=9, adjust=False, min_periods=9).mean(),
    })


def selection(frame, spec):
    """Select identifiers before attaching outcomes. Never fill a missing return."""
    metric, k, condition = spec
    keep = frame[metric].notna()
    if condition == "volume":
        keep &= frame.volume_ratio.ge(1)
    elif condition == "rsi":
        keep &= frame.rsi14.between(50, 70, inclusive="neither")
    elif condition == "trend":
        keep &= frame.trend_ok
    elif condition == "flow":
        keep &= frame.cmf20.gt(0) & frame.volume_ratio.ge(1)
    elif condition == "macd":
        keep &= frame.macd_hist.gt(0)
    elif condition == "low_beta":
        keep &= frame.beta.lt(.8)
    return frame.loc[keep].sort_values(["day", metric, "daily_excess", "symbol"],
        ascending=[True, False, False, True]).groupby("day", sort=False).head(k).index


def basket(panel, spec):
    x = panel.loc[selection(panel, spec)].copy()
    x["joint"] = ((x.net1 > 0) & (x.net1 > x.benchmark)).astype(float)
    x["positive"] = (x.net1 > 0).astype(float)
    z = x.groupby("day").agg(size=("symbol", "size"), matched=("net1", "count"),
                             net=("net1", "mean"), joint=("joint", "mean"),
                             positive=("positive", "mean"), benchmark=("benchmark", "first"))
    z.loc[z.matched != z["size"], ["net", "joint", "positive"]] = np.nan
    return z


def intervals(series, seed=982):
    # Moving blocks of consecutive setup dates. Never sample stocks as independent days.
    x = np.asarray(series, dtype=float)
    if np.isfinite(x).sum() < 30:
        return None
    rng = np.random.default_rng(seed)
    n, k = len(x), 5
    starts = rng.integers(n - k + 1, size=(4000, (n+k-1)//k))
    blocks = (starts[..., None] + np.arange(k)).reshape(len(starts), -1)[:, :n]
    means = np.nanmean(x[blocks], axis=1)
    return np.nanquantile(means, [.025, .975]).tolist()


def compare(results, days):
    base = results["BASE3"].reindex(days)
    out = {}
    for key, data in results.items():
        x = data.reindex(days)
        valid = x.net.notna() & x.benchmark.notna()
        down = valid & x.benchmark.lt(0)
        delta = (x.net - base.net).where(valid)
        delta_joint = (x.joint - base.joint).where(valid)
        net = x.net[valid]
        common_down = down & base.net.notna()
        paired_down = ((x.net>0).astype(float) - (base.net>0).astype(float)).where(common_down)
        joint = (x.net.gt(0) & x.net.gt(x.benchmark)).astype(float)
        bj = (base.net.gt(0) & base.net.gt(base.benchmark)).astype(float)
        spread = (joint-bj).where(delta.notna())
        out[key] = dict(active=int(x["size"].count()), evaluated=len(net),
            missing=int((x["size"].notna() & ~valid).sum()), paired=int(delta.count()),
            picks=int(x["size"][valid].sum()), mean_net=net.mean(),
            excess=(net-x.benchmark[valid]).mean(), positive=x.positive[valid].mean(),
            joint=x.joint[valid].mean(), positive_basket=(net > 0).mean(),
            joint_basket=((net > 0) & (net > x.benchmark[valid])).mean(),
            down=int(down.sum()), down_positive=(x.net[down] > 0).mean(),
            down_beat=(x.net[down] > x.benchmark[down]).mean(),
            common_down=int(common_down.sum()), down_diff=paired_down.mean(),
            down_ci95=intervals(paired_down), paired_basket_joint=spread.mean(),
            basket_ci95=intervals(spread), diff_vs_base3=delta.mean(), ci95=intervals(delta),
            joint_diff=delta_joint.mean(), joint_ci95=intervals(delta_joint))
    return out


def rank_check(panel, days):
    """Exact matched dates, no substitutes. Relative rank is fixed before labels are read."""
    picked = panel.loc[selection(panel, POLICIES["BASE3"])].copy()
    picked["slot"] = picked.groupby("day").cumcount() + 1
    picked = picked[picked.day.isin(days)]
    raw = picked.pivot(index="day",columns="slot",values="net1").reindex(index=days,columns=[1,2,3])
    count = picked.groupby("day").size().reindex(days,fill_value=0)
    bm = picked.groupby("day").benchmark.first().reindex(days)
    valid = (count == 3) & np.isfinite(raw).all(axis=1) & np.isfinite(bm)
    measured = raw.loc[valid]
    win = measured.gt(bm.loc[valid].clip(lower=0), axis=0)
    down = bm.loc[valid].lt(0)
    delta = (win[1].astype(float)-win[[2,3]].mean(axis=1)).reindex(days)
    def avg(series):
        return float(series.mean()) if len(series) else None
    return dict(setups=len(days), fewer_than_three=int((count<3).sum()),
                missing=int(((count==3) & ~valid).sum()), measured=len(measured), down=int(down.sum()),
                first_vs_next=avg(delta.dropna()), ci95=intervals(delta),
                slots=[dict(rank=k, joint=avg(win[k]), mean_net=avg(measured[k]),
                            positive_down=avg(measured.loc[down,k] > 0)) for k in (1,2,3)])


def build_panel(path, through, with_references=False):
    symbols = json.loads(Path("universe_all.json").read_text())["symbols"]
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        prices = pd.read_sql_query(
            "SELECT symbol,day,open,high,low,close,adj_close,volume FROM bars "
            "WHERE day >= '2023-01-01' AND day <= ? AND source NOT LIKE '%SYNTHETIC%' ORDER BY day",
            db, params=(through,))
    grouped = {s: f.set_index("day").drop(columns="symbol") for s, f in prices.groupby("symbol")}
    b = grouped["XU100.IS"]
    if not b.index.is_unique or b.index[-1] != through or len(set(symbols) & set(grouped)) < len(symbols)*.95:
        raise ValueError("A complete, dated research database is required")
    # Make calendar holes explicit. Use 2023 only for indicator warmup.
    calendar = [b.index[b.index >= "2025-01-01"][0]]
    while calendar[-1] < through:
        calendar.append(next_session(date.fromisoformat(calendar[-1])))
    holes = sorted((set(calendar) | set(prices.day))-set(b.index))
    b = b.reindex(b.index.union(holes).sort_values())
    used = []
    if with_references:
        # Independent sensitivity check. Only observed opens and closes are supplied.
        # Use raw price-index closes consistently. No database updates or invented OHLC.
        refs = pd.read_csv(Path(__file__).with_name("radar_index_references.csv"), index_col="day")
        for day in holes:
            if day in refs.index:
                b.loc[day, ["open", "close"]] = refs.loc[day, ["open", "close"]].astype(float).values
                used.append(day)
        b["adj_close"] = b.close
    market = (b.close/b.open-1).shift(-1)
    frames = []
    for s in symbols:
        if s not in grouped:
            continue
        f = grouped[s].reindex(b.index)
        p = score_xtony.panel(f, b, s)
        if not p.empty:
            frames.append(p.join(indicators(f)))
    panel = score_xtony.add_scores(pd.concat(frames, ignore_index=True))
    panel["benchmark"] = panel.day.map(market)
    panel = panel[(panel.day >= "2024-01-01") & (panel.day < through)]
    return symbols, grouped, b, holes, used, panel


def run(path, through, with_references=False):
    symbols, grouped, b, holes, used, panel = build_panel(path, through, with_references)
    # Exclude the last signal across year boundaries to avoid reusing its outcome in validation.
    results = {k: basket(panel, v) for k, v in POLICIES.items()}
    report = dict(through=through, calendar_holes=holes, references_used=used, universe=len(symbols), champion_promoted=0,
        status="REUSED_HISTORICAL_BENCHMARK", cost_bps=20, periods={},
        date_counts={"first": "2025-01-01", "sessions": int((b.index >= "2025-01-01").sum()),
                     "unavailable_benchmark": int(b.loc["2025-01-01":].close.isna().sum()),
                     "excluded_windows":int(b.adj_close.rolling(62).count().loc["2025-01-01":].lt(62).sum())})
    for name, start, end in [("2024","2024-01-01","2024-12-31"),
                              ("2025","2025-01-01","2025-12-31"),
                              ("2026","2026-01-01",through),
                              ("2025-26","2025-01-01",through)]:
        days = sorted({d for d in panel.day if start <= d and next_session(date.fromisoformat(d)) <= end})
        report["periods"][name] = dict(setups=len(days), first=days[0], last=days[-1], rules=compare(results, days),
                                        ranks=rank_check(panel, days))
    # Verify a replay only against the frozen universe, never reclassify it as a live choice.
    from types import SimpleNamespace
    import xtony
    history_path=Path("output/xtony/archive.json")
    audits={}
    if history_path.exists() and not with_references:
        actual=json.loads(history_path.read_text())["actual"]
        for day in sorted([d for d in actual if d<=through])[-4:]:
            proxy=SimpleNamespace(CFG={"symbols":symbols,"benchmark":"XU100.IS"},
                load=lambda db,s: grouped[s].loc[:day] if s in grouped else pd.DataFrame())
            rep={"mode":"REPLAY","generated_utc":None,
                 "quality":{"benchmark_fresh":True,"benchmark_last_bar":day},
                 "fetch_log":[{"symbol":s,"status":"ok"} for s in symbols if s in grouped]}
            a=xtony.radar(None,proxy,rep)
            key=lambda rows:[(v["symbol"],v.get("score")) for v in rows]
            if a.get("selection_audit") and a["candidates"] and key(a["candidates"])==key(actual[day]["candidates"]):
                audits[day]=dict(a["selection_audit"], symbols=[i["symbol"] for i in a["candidates"]],
                                 origin="RETROSPECTIVE_REPLAY")
    report["replay"]=audits
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--through", type=date.fromisoformat, required=True)
    parser.add_argument("--with-references", action="store_true")
    parser.add_argument("--both", action="store_true", help="Rebuild the terminal's paired JSON on stdout")
    args = parser.parse_args()
    data = run(args.db, args.through.isoformat(), args.with_references and not args.both)
    if args.both:
        data["sensitivity"] = run(args.db, args.through.isoformat(), True)
    print(json.dumps(data, ensure_ascii=False, separators=(",",":"), allow_nan=False))
