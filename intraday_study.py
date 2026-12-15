"""Bounded delayed 15-minute replay on dated BIST 100 members. No real orders."""

from datetime import datetime
import json
import sqlite3
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pandas as pd
import tony
from market_rules import TZ, net_return, prior_session, trading_end
from intraday_xtony import baseline, scan_snapshot


def fill(frame, day):
    if (
        frame is None
        or not isinstance(frame.index, pd.DatetimeIndex)
        or not frame.index.tz
        or not frame.index.is_unique
    ):
        return None
    idx = pd.date_range(day + " 11:00", day + " 16:45", freq="15min", tz=TZ)
    window = frame.reindex(idx)
    if not {"Open", "High", "Low", "Close", "Volume"}.issubset(window):
        return None
    x = window[["Open", "High", "Low", "Close", "Volume"]]
    if not np.isfinite(x).all().all() or not (x > 0).all().all():
        return None
    if not (
        (x.High > x.Low)
        & x.Open.between(x.Low, x.High)
        & x.Close.between(x.Low, x.High)
    ).all():
        return None
    return float(net_return(x.Open.iloc[0], x.Close.iloc[-1]))


def run(dbpath, download):
    db = sqlite3.connect(f"file:{dbpath}?mode=ro", uri=True)
    cfg = tony.CFG
    bm = cfg["benchmark"]
    frames = {k: tony.load(db, k).tail(110) for k in [bm, *cfg["symbols"]]}
    db.close()
    b = frames[bm]
    setup = {}
    for day in b.index[-15:]:
        stamp = datetime.fromisoformat(day)
        if trading_end(stamp.date()) != 1080:
            continue
        prev = prior_session(stamp.date())
        if prev not in b.index:
            continue
        cfg_day = SimpleNamespace(CFG=cfg, load=lambda db, s: frames[s].loc[:prev])
        report = dict(
            quality=dict(benchmark_last_bar=prev, benchmark_fresh=True),
            mode="HISTORICAL",
            generated_utc=None,
            fetch_log=[dict(symbol=s, status="ok") for s in cfg["symbols"]],
        )
        setup[day] = baseline(None, cfg_day, report)
    symbols = sorted({bm} | {r["symbol"] for x in setup.values() for r in x["rows"]})
    intra = {}
    errors = []
    for i in range(0, len(symbols), 20):
        batch = symbols[i : i + 20]
        try:
            data = download(
                batch,
                period="1mo",
                interval="15m",
                group_by="ticker",
                progress=False,
                threads=3,
                auto_adjust=False,
                timeout=10,
                ignore_tz=False,
            )
            for s in batch:
                if s in data.columns.get_level_values(0):
                    intra[s] = data[s].dropna(how="all")
        except Exception as exc:
            errors.append(type(exc).__name__)
    records = []
    for day, base in setup.items():
        now = datetime.fromisoformat(day + "T10:50:00").replace(tzinfo=TZ)
        snap = scan_snapshot(base, intra, now)
        row = {
            "session": day,
            "pool": len(base["rows"]),
            "fresh": snap["fresh_equities"],
        }
        if snap["status"] == "NO_FRESH_DATA" or snap["fresh_equities"] < 0.9 * len(
            base["rows"]
        ):
            records.append(dict(row, status="MISSING"))
            continue
        chosen = snap["candidates"][:3]
        values = []
        for x in chosen:
            s = x["symbol"]
            f = frames[s]
            price = fill(intra.get(s), day)
            if (
                day not in f.index
                or abs(
                    (f.adj_close / f.close).loc[day]
                    / (f.adj_close / f.close).loc[base["session"]]
                    - 1
                )
                > 0.001
            ):
                price = None
            values.append(price)
        row.update(symbols=[x["symbol"] for x in chosen], bar=snap["bar_end"])
        if any(v is None for v in values):
            row.update(status="UNOBSERVABLE")
        else:
            row.update(
                status="TRADED" if chosen else "CASH",
                net=sum(values) * 0.1,
                market_down=bool(
                    b.adj_close.loc[day] < b.adj_close.loc[base["session"]]
                ),
            )
        records.append(row)
    return dict(
        version="intraday-study-1",
        as_of=b.index[-1],
        symbols_requested=len(symbols),
        symbols_with_data=sum(not f.empty for f in intra.values()),
        days=records,
        errors=errors,
        note="15 recent sessions, 10:50 snapshot, 11:00 open to 17:00 close. Unverified timing, current membership, no actual execution.",
    )


if __name__ == "__main__":
    import yfinance as yf

    data = run("data/market.sqlite", yf.download)
    path = Path("output/xtony/studies") / ("intraday-" + data["as_of"] + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(json.dumps(data, allow_nan=False, indent=2))
    print(
        "Intraday coverage",
        data["symbols_with_data"],
        data["symbols_requested"],
        [x["status"] for x in data["days"]],
    )
