"""Read-only integration probe of public providers for the last ledger date."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import yfinance as yf

import tony
from sources_xtony import live_checks, index_series, lookup
from sector_xtony import SECTORS, compare


def main():
    folder = Path("output/xtony")
    health = json.loads((folder / "health.json").read_text())
    latest = json.loads((folder / "latest.json").read_text())
    day = health["as_of"]
    assert day == latest["session"]
    with closing(sqlite3.connect("file:data/market.sqlite?mode=ro", uri=True)) as db:
        b = tony.load(db, tony.CFG["benchmark"]).loc[:day].adj_close
    sample = {c["symbol"]: c["close_try"] for c in latest["candidates"]}
    sample[tony.CFG["benchmark"]] = float(b.loc[day])
    refs, report = live_checks(day, tony.CFG["benchmark"], list(sample), sample)
    print("Reference probe", day, report)
    print("Close within tolerance", {s: abs(sample[s]/p - 1) <= .002 for s,(p,_) in refs.items()})
    for sym, data, error in lookup(SECTORS, lambda s: index_series(s, day)):
        if data is not None:
            f = data[0]
            print("Sector", sym, len(f), f.index[-1:].tolist(), bool(compare(f,b,day)))
        else:
            print("Sector", sym, error)
    for sym in health["unavailable"][:15]:
        try:
            raw = yf.Ticker(sym).history(period="3mo", auto_adjust=False, actions=False, timeout=6)
            f = tony.normalize(raw).loc[:day]
            print("Retry", sym, day in f.index, "last", f.index[-1:].tolist(),
                  "raw last", str(raw.index[-1])[:10] if len(raw) else None)
        except Exception as exc:
            print("Retry", sym, type(exc).__name__)


if __name__ == "__main__":
    main()
