"""Yerel, salt okunur sağlayıcı sözleşmesi deneyi. Ağ veya anahtar kullanmaz."""

import json, sqlite3, time, warnings
import pandas as pd
from openbb_yfinance.models.equity_historical import (
    YFinanceEquityHistoricalFetcher as E,
)
from openbb_yfinance.models.index_historical import YFinanceIndexHistoricalFetcher as I


def probe():
    r = {}
    for symbol, cls in (("THYAO.IS", E), ("XU100.IS", I), ("XUSIN.IS", I)):
        try:
            with warnings.catch_warnings(record=True) as messages:
                warnings.simplefilter("always")
                q = cls.transform_query(dict(symbol=symbol))
        except ValueError as e:
            r[symbol] = dict(accepted=False, reason=str(e).splitlines()[0][:120])
            continue
        r[symbol] = dict(
            accepted=bool(q.symbol),
            resolved=q.symbol,
            warnings=[str(m.message) for m in messages],
        )
        if cls == E:
            with sqlite3.connect("file:data/market.sqlite?mode=ro", uri=True) as db:
                raw = pd.read_sql(
                    "select day as date,open,high,low,close,volume from bars where symbol=? order by day",
                    db,
                    params=[symbol],
                )
            assert len(raw) > 0
            times = []
            for _ in range(3):
                t = time.perf_counter()
                rows = E.transform_data(q, raw.copy())
                times.append(1000 * (time.perf_counter() - t))
                assert len(raw) == len(rows)
                for a, b in zip(raw.itertuples(index=False), rows):
                    assert str(b.date)[:10] == str(a.date)[:10]
                    assert all(getattr(b, k) == getattr(a, k) for k in raw.columns[1:])
            r[symbol].update(
                n=len(rows), ms=times, median=sorted(times)[1], p95=max(times)
            )
    return r


if __name__ == "__main__":
    print(json.dumps(probe(), ensure_ascii=False))
