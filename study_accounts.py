"""Historical continuous risk-limited accounts using the production paper fill function."""

from collections import Counter
import sqlite3
import numpy as np
from ops_xtony import account_metrics, check_account
from paper_xtony import initial, simulate
from study_scores import FIXED
import tony


def simulate_period(b, data, load, start):
    """Starts at 100,000 once per account. Never posts back to a forward ledger."""
    p = data.sort_values(
        ["day", "daily_excess", "symbol"], ascending=[True, False, True]
    )
    groups = {day: g for day, g in p.groupby("day")}
    vol = {s: load(s).volume.rolling(20).median() for s in p.symbol.unique()}
    output = {}
    for strategy in FIXED:
        a = initial()
        blocked = []
        actions = Counter()
        for i in range(start, len(b) - 1):
            dt = b.index[i]
            day = b.index[i + 1]
            if "available" in b and (
                not b.available.iloc[i] or not np.isfinite(b.adj_close.iloc[i + 1])
            ):
                blocked.append(
                    {"day": day, "reason": "benchmark gap or insufficient history"}
                )
                break
            items = []
            if dt in groups:
                group = groups[dt]
                selected = (
                    group.dropna(subset=[strategy])
                    .sort_values(strategy, ascending=False, kind="stable")
                    .head(3)
                )
                if selected.empty:
                    blocked.append({"day": day, "reason": "features missing"})
                    break
                for _, r in selected.iterrows():
                    items.append(
                        {
                            "symbol": r.symbol,
                            "factor": r.factor,
                            "atr_pct": r.atr14,
                            "median_volume": float(vol[r.symbol].get(dt, np.nan)),
                        }
                    )
            cohort = {
                "session": dt,
                "items": items,
                "strategies": {"BASE": [o["symbol"] for o in items]},
            }
            result, reason = simulate(a, cohort, b, load, day)
            if reason:
                blocked.append({"day": day, "reason": reason})
                break
            rec, orders = result
            rec["market_down"] = bool(b.adj_close.iloc[i + 1] < b.adj_close.iloc[i])
            a["sessions"].append(rec)
            a["orders"].extend(orders)
            a["cash"] = a["equity"] = rec["equity"]
            a["peak"] = max(a["peak"], a["equity"])
            actions.update(o["exit_reason"] for o in orders)
        check_account(a)
        m = account_metrics(a)
        days = a["sessions"]
        downs = [r for r in days if r["market_down"]]
        m.update(
            net=a["equity"] / a["initial_cash"] - 1,
            end_cash=a["cash"],
            blocked=blocked,
            actions=dict(actions),
            paused=sum(r["risk_pause"] for r in days),
            skipped=sum(len(r["skips"]) for r in days),
            first=days[0]["day"] if days else None,
            last=days[-1]["day"] if days else None,
            down=len(downs),
            down_active=sum(r["orders"] > 0 for r in downs),
            down_hit=float(np.mean([r["net_return"] > 0 for r in downs]))
            if downs
            else None,
            down_mean=float(np.mean([r["net_return"] for r in downs]))
            if downs
            else None,
        )
        output[strategy] = m
    return output


def run(path, b, p):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    bars = {s: tony.load(db, s).reindex(b.index) for s in p.symbol.unique()}
    db.close()
    start = 200 + int((len(b) - 200) * 0.75)
    return simulate_period(b, p, bars.__getitem__, start)
