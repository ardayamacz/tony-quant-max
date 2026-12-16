"""Attribution and hypothetical liquidity stress for historical sessions. No replacement buys."""

import json
import numpy as np
import pandas as pd
from market_rules import net_return
from study_scores import avg
from wide_panel import read_panel
from wide_reconcile import reconcile
from pathlib import Path


def stress(raw, home, out, db, last_db):
    b, frames, _ = read_panel(raw)
    b, frames, _, _ = reconcile(b, frames, db, last_db)
    p = pd.read_parquet(
        home / "eligible.parquet",
        columns=["day", "symbol", "daily", "net1", "turnover", "volume_ratio"],
    ).set_index(["day", "symbol"])
    rows = pd.read_csv(
        out / "model_days.csv",
        keep_default_na=False,
        na_values={"net1": [""], "stress1": [""], "market": [""]},
    )
    log = []
    for rec in rows.itertuples():
        if not rec.calendar_ok:
            continue
        for symbol in rec.names.split():
            series = frames[symbol]
            s = p.loc[(rec.day, symbol)]
            ix = series.index.get_loc(rec.fill_date)
            bar = series.iloc[ix]
            prev = series.iloc[ix - 1]
            opening = bar.open / prev.close - 1
            value = net_return(bar.open, bar.close)
            if np.isfinite(s.net1) and not np.isclose(s.net1, value, atol=1e-12):
                raise ValueError("Unexpected return")
            log.append(
                dict(
                    method=rec.method,
                    split=rec.split,
                    day=rec.day,
                    execution=rec.fill_date,
                    symbol=symbol,
                    down=rec.market < 0,
                    valid=np.isfinite(rec.net1),
                    net=s.net1,
                    prior=s.daily,
                    gap=opening,
                    liquidity=s.turnover,
                    turnover=bar.volume * bar.close,
                    eq_high_close=bool(bar.high == bar.close),
                    vol=s.volume_ratio,
                    skip_limit=bool(opening >= 0.09 or s.daily >= 0.09),
                    skip_thin=bool(s.turnover < 5e7),
                    adverse=net_return(bar.open, bar.close, 0.003),
                )
            )
    trades = pd.DataFrame(log)
    trades.to_csv(out / "fill_diagnostics.csv", index=False)
    active = trades[trades.valid & trades.down & trades.split.eq("test")].copy()
    result = {}
    for method, t in active.groupby("method"):
        days = rows.loc[
            (rows.split == "test")
            & (rows.method == method)
            & (rows.market < 0)
            & (rows.net1.notna())
        ].set_index("day")
        ref = (
            rows.loc[(rows.split == "test") & (rows.method == "BASE")]
            .set_index("day")
            .reindex(days.index)
        )
        x = t.groupby("day").net.sum().reindex(days.index, fill_value=0.0) * 0.10
        if not np.allclose(x, days.net1, rtol=0, atol=1e-10):
            raise ValueError("Reconstruction failed")
        contrib = t.groupby("symbol").net.sum().sort_values(ascending=False)

        def scenario(z):
            return float(0.1 * z.sum() / len(x))

        no_limit = t.net.where(~t.skip_limit, 0.0)
        usable = ~(t.skip_limit | t.skip_thin)
        strict = t.adverse.where(usable, 0.0)
        largest = contrib.head(5)
        result[method] = dict(
            days=len(x),
            paired=int(ref.net1.notna().sum()),
            net=avg(x),
            matched_base=avg(ref.net1),
            matched_gain=avg(x - ref.net1),
            orders=len(t),
            symbols=len(contrib),
            near_limit=int(t.skip_limit.sum()),
            thin=int(t.skip_thin.sum()),
            remaining=int(usable.sum()),
            no_limit=scenario(no_limit),
            no_thin=scenario(t.net.where(~t.skip_thin, 0.0)),
            higher_cost=scenario(t.adverse),
            strict=scenario(strict),
            exclude_5=scenario(t.net.where(~t.symbol.isin(largest.index), 0.0)),
            top5=largest.to_dict(),
            median=avg([x.median()]),
            period={
                str(k): {"n": len(g), "mean": avg(g)}
                for k, g in x.groupby(days.fill_date.str[:4])
            },
        )
    # Consistent common-session comparison across all methods, with the order chosen on the previous close.
    z = (
        rows[rows.split.eq("test") & rows.market.lt(0)]
        .pivot(index="day", columns="method", values="net1")
        .dropna()
    )
    for k in z:
        part = active[(active.method == k) & active.day.isin(z.index)]
        cut = ~(part.skip_limit | part.skip_thin)
        x = (
            part.adverse.where(cut, 0.0)
            .groupby(part.day)
            .sum()
            .reindex(z.index, fill_value=0.0)
            * 0.1
        )
        kept = part[cut].symbol.count()
        top = part.groupby("symbol").net.sum().nlargest(5).index
        result[k]["intersection"] = {
            "days": len(z),
            "strict": avg(x),
            "strict_slots": int(kept),
            "slots": len(part),
            "triple_cost": float(0.10 * part.adverse.sum() / len(z)),
            "omit_top5": float(
                0.10 * part.net.where(~part.symbol.isin(top), 0).sum() / len(z)
            ),
            "mean": avg(z[k]),
            "hit": avg(z[k] > 0),
        }
    (out / "stress.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    for k in ("BASE", "LASSO", "LOGIT", "ENSEMBLE"):
        print(k, result[k])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/wide"))
    parser.add_argument("--home", type=Path, default=Path("data/derived"))
    parser.add_argument("--out", type=Path, default=Path("data/study"))
    parser.add_argument("--db", default="data/market.sqlite")
    parser.add_argument("--last-db")
    a = parser.parse_args()
    stress(a.data, a.home, a.out, a.db, a.last_db)
