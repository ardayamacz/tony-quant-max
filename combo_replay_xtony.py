"""Historical combination replay; training and subsequent evaluation separated.
Current-universe/revised history, no claim of historical published signals."""

import math, json
from pathlib import Path
import pandas as pd
from indicators_xtony import calculate
from research_features import indicator_votes
from discovery_xtony import RULES, stats, row, ranked, fingerprint
from lab_xtony import quote
from walk_forward_xtony import evaluate_combo_pair


def run(db, core, rad, report, path):
    day = rad["session"]
    path = Path(path)
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("as_of") == day and old.get("version") == "combo-replay-v1.2":
            return old
    b = core.load(db, core.CFG["benchmark"]).loc[:day]
    days = list(b.index[-81:-1])
    if len(days) < 60:
        return None
    ok = {r["symbol"] for r in report["fetch_log"] if r["status"] == "ok"}
    bad = {
        r["symbol"]
        for r in report.get("audit", {}).get("reference_check", {}).get("rows", [])
        if not r["match"]
    }
    byday = {d: [] for d in days}
    bm = b.adj_close
    bm1 = bm.pct_change(fill_method=None)
    bm20 = bm.pct_change(20, fill_method=None)
    errors = []
    calculated = 0
    for sym in core.CFG["symbols"]:
        if sym not in ok or sym in bad:
            continue
        try:
            f = core.load(db, sym).loc[:day].reindex(b.index)
            # Preserve missing calendar dates; only valid consecutive recent windows qualify.
            c = f.adj_close
            r = c.pct_change(fill_method=None)
            rel = c.pct_change(20, fill_method=None) - bm20
            turn = (f.close * f.volume).shift(1).rolling(20).median()
            good = (
                (r > 0)
                & (r > bm1)
                & (turn >= 1e7)
                & (f.volume > 0)
                & (r.notna().rolling(20).sum() == 20)
                & (r.abs().rolling(60, min_periods=20).max() <= 0.25)
            )
            dates = [d for d in days if bool(good.loc[d])]
            if not dates:
                continue
            available = f.adj_close.notna()
            parts = [
                calculate(t)
                for _, t in f[available].groupby((~available).cumsum()[available])
            ]
            votes_frame = indicator_votes(pd.concat(parts).reindex(f.index))
            calculated += 1
            for dt in dates:
                pos = sum(1 << i for i, v in enumerate(votes_frame.loc[dt]) if v)
                factor = float(f.loc[dt, "adj_close"] / f.loc[dt, "close"])
                if not math.isfinite(factor) or factor <= 0:
                    continue
                nxt = b.index[b.index.get_loc(dt) + 1]
                q = quote(f, nxt)
                ret = None
                if (
                    q is not None
                    and q["high"] != q["low"]
                    and abs(q["adj_close"] / q["close"] / factor - 1) <= 0.001
                ):
                    v = q["close"] * 0.999 / (q["open"] * 1.001) - 1
                    if math.isfinite(v):
                        ret = float(v)
                byday[dt].append(
                    {
                        "symbol": sym,
                        "positive": hex(pos),
                        "daily_excess": float(r.loc[dt] - bm1.loc[dt]),
                        "relative20": float(rel.loc[dt]),
                        "ret": ret,
                    }
                )
        except Exception as e:
            errors.append({"symbol": sym, "error": str(e)[:100]})
    sessions = []
    for dt in days:
        nxt = b.index[b.index.get_loc(dt) + 1]
        rows = sorted(
            byday[dt], key=lambda z: (-z["daily_excess"], -z["relative20"], z["symbol"])
        )
        if not rows:
            continue
        sessions.append(
            (
                {"session": dt, "rows": rows},
                {
                    "day": str(nxt),
                    "market_return": float(bm1.loc[nxt]),
                    "returns": [r["ret"] for r in rows],
                },
            )
        )
    train = [x for x in sessions if x[0]["session"] in days[:39]]
    test = [x for x in sessions if x[0]["session"] in days[40:]]
    if not train or not test:
        return None
    s = stats(train)
    mask = (
        (s["common"] >= 25)
        & (s["common_down"] >= 8)
        & (s["active"] >= 10)
        & (s["down_active"] >= 5)
        & (s["paired_down"] > 0)
        & (s["sum_down"] > 0)
    )
    ids = ranked(s, mask, 30)
    rules = [RULES[i] for i in ids]
    t = stats(test, rules)
    results = []
    for j, i in enumerate(ids):
        train_row = row(i, s)
        test_row = dict(row(j, t, rules), id=int(i))
        results.append({"train": train_row, "test": test_row,
                        "walk_forward": evaluate_combo_pair(train_row, test_row)})
    survivors = [r for r in results if r["walk_forward"]["status"] == "PASS"]
    survivors.sort(key=lambda r: (-r["test"]["paired_down_difference"], -r["test"]["mean_net"]))

    out = {
        "version": "combo-replay-v1.2",
        "as_of": day,
        "manifest": fingerprint(),
        "rules_count": len(RULES),
        "train_days": len(train),
        "test_days": len(test),
        "train_start": days[0],
        "train_end": days[38],
        "test_start": days[40],
        "test_end": days[-1],
        "calculated_symbols_with_pool_entries": calculated,
        "errors": errors,
        "finalists": results,
        "walk_forward_survivors": survivors[:10],
        "status": "EXPLORATORY",
        "note": "Historical replay of fixed 83,253 indicator hypotheses with 39 training signal dates, one purged signal date, and up to 40 later test dates; finalists selected on training only and evaluated with OOS decay and downside evidence gates. OOS-ranked survivors are exploratory, not independently validated. Repeated rolling windows and prior exposure mean not an untouched final holdout. Present universe, revised OHLC, and incomplete bars limit inference. Missing selected outcome invalidates rule-date, no-selection is cash. Next open-close proxy, 10 bps per side, 30% maximum exposure. Not the forward leaderboard.",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(out, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    )
    tmp.replace(path)
    return out
