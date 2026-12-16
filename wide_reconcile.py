"""Attach only a verified final bar from a dated, already acquired radar QA snapshot."""

import sqlite3
import numpy as np
import pandas as pd
import tony
from wide_sources import COLS


def market_gaps(db, benchmark):
    # A volume-bearing market day absent in XU100 is unknown, never a closed session.
    observed = db.execute(
        "SELECT day FROM bars WHERE volume>0 AND symbol!=? GROUP BY day HAVING COUNT(*)>=20",
        (tony.CFG["benchmark"],),
    ).fetchall()
    return sorted(
        {d for (d,) in observed if benchmark[0] < d < benchmark[-1]} - set(benchmark)
    )


def reconcile(b, frames, db, last_db=None):
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as c:
        gaps = market_gaps(c, b.index)
    report = []
    if last_db is not None:
        src = sqlite3.connect(f"file:{last_db}?mode=ro", uri=True)
        day = b.index[-1]
        index = tony.load(src, tony.CFG["benchmark"])
        if day not in index.index or not np.isclose(
            index.at[day, "close"], b.at[day, "close"], atol=0.001, rtol=0
        ):
            raise ValueError("Wrong snapshot")
        for sym, f in frames.items():
            other = tony.load(src, sym)
            common = f.dropna().index.intersection(other.index)
            a = f.loc[common, COLS]
            z = other.loc[common, COLS]
            matches = np.isclose(a.close, z.close, atol=1e-6, rtol=1e-7)
            row = dict(
                symbol=sym,
                common=len(common),
                close_mismatches=int((~matches).sum()),
                volume_mismatches=int((a.volume != z.volume).sum()),
                used=False,
            )
            if (
                pd.isna(f.at[day, "close"])
                and day in other.index
                and len(common) >= 5
                and common[-1] == b.index[-2]
                and matches.all()
                and np.allclose(
                    a.adj_close.tail(5), z.adj_close.tail(5), rtol=0.0001, atol=1e-7
                )
            ):
                bar = other.loc[day]
                if (
                    bar.source.startswith("Yahoo Finance")
                    and bar.volume > 0
                    and bar.adj_close > 0
                    and np.isfinite(bar[COLS].astype(float)).all()
                    and 0 < bar.low <= bar.open <= bar.high
                    and bar.low <= bar.close <= bar.high
                ):
                    f.loc[day, COLS] = bar[COLS].astype(float)
                    row["used"] = True
            report.append(row)
        src.close()
    if sum(x.close.notna().iloc[-1] for x in frames.values()) < 0.90 * len(frames):
        raise ValueError(
            "Incomplete final session. Supply a matching QA database or use a fresh snapshot."
        )
    idx = b.index.union(pd.Index(gaps, name=b.index.name)).sort_values()
    b = b.reindex(idx)
    b["available"] = b.adj_close.rolling(62).count().eq(62)
    return b, {s: f.reindex(idx) for s, f in frames.items()}, gaps, pd.DataFrame(report)
