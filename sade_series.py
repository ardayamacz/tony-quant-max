"""Causal indicators and auction evidence shared by SADE-1 and its offline audit."""
from datetime import date, timedelta
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from feedback_store import digest, read
from market_rules import prior_session, trading_end

MIN_BARS = 100
SLIPS = (5, 10, 15)  # basis points each way, zero commission
BUDGET = 10_000
NAMES = ("ULUFA.IS", "GRSEL.IS", "ALCAR.IS", "BASGZ.IS")
END = "2026-12-30"
ROOT = Path(__file__).resolve().parent


def sessions(start, end):
    return [d.date().isoformat() for d in pd.date_range(start, end) if trading_end(d.date())]


def _smooth(x, n, alpha):
    """Arithmetic seed of n consecutive observations. Reset on every missing value."""
    a = x.to_numpy(dtype=float, na_value=np.nan)
    out = np.full_like(a, np.nan)
    valid = np.isfinite(a)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for i, end in edges.reshape(-1, 2):
        if end-i < n:
            continue
        k = i+n-1
        out[k] = a[i:k+1].mean()
        for j in range(k+1, end):
            out[j] = out[j-1] + alpha * (a[j]-out[j-1])
    return pd.Series(out, index=x.index)


def rsi(c, n):
    delta = c.diff()
    g = _smooth(delta.clip(lower=0), n, 1/n)
    l = _smooth((-delta).clip(lower=0), n, 1/n)
    return (100*g/(g+l).replace(0, np.nan)).mask(g+l == 0, 50.)


def indicators(adjusted):
    """Use one session-indexed adjusted close for every calculation. No filling."""
    if not adjusted.index.is_unique or not adjusted.index.is_monotonic_increasing:
        raise ValueError("duplicate or unordered close")
    c = adjusted.astype(float).where(lambda x: (x > 0) & np.isfinite(x))
    bars = c.notna().groupby(c.isna().cumsum()).cumsum().astype(int)
    values = {f"sma{n}": c.rolling(n).mean() for n in (5, 8, 10, 20, 21, 30, 50, 100, 200)}
    for n in (5, 8, 9, 12, 20, 21, 26, 50, 100, 200):
        values[f"ema{n}"] = _smooth(c, n, 2/(n+1))
    for n in (7, 14):
        values[f"rsi{n}"] = rsi(c, n)
    values["macd"] = values["ema12"] - values["ema26"]
    values["signal"] = _smooth(values["macd"], 9, .2)
    values["hist"] = values["macd"] - values["signal"]
    f = pd.DataFrame(values, index=c.index).where(bars >= MIN_BARS, axis=0)
    f["bars"] = bars
    for name, slow in (("sma", 20), ("sma", 21), ("ema", 21)):
        delta = (f[name+"8"] - f[name+str(slow)]).round(10)
        f["cross_"+name+str(slow)] = (delta > 0) & (delta.shift() <= 0)
    return f


def lots(price):
    from decimal import Decimal
    return int(Decimal(BUDGET) // Decimal(str(price))) if price and price > 0 and math.isfinite(price) else 0


def matched(bar):
    """Buy the whole-lot quantity for a 10k TL order and sell the same lot count."""
    if not bar or bar.get("action") or bar.get("suspended"):
        return False
    q = lots(bar.get("o"))
    return bool(q > 0 and bar.get("ao") == bar["o"] and bar.get("cc") == bar.get("c")
                and (bar.get("c") or 0) > 0 and (bar.get("av") or 0) >= q
                and (bar.get("cv") or 0) >= q)


def matched_count(bars):
    if len(bars) != 20 or any(b is None for b in bars):
        return None
    return sum(matched(b) for b in bars)


def returns(raw):
    return {"raw": raw, **{f"net{b}": (1+raw)*(10000-b)/(10000+b)-1 for b in SLIPS}}


def audit_quote(symbol, frame, day, official):
    """No substitute for a short, conflicting or unobserved close."""
    if (frame.empty or not frame.index.is_unique or not frame.index.is_monotonic_increasing
            or frame.index[0] > day):
        return dict(symbol=symbol, state="MISSING")
    f = frame.reindex(sessions(frame.index[0], day))
    last = indicators(f.adj_close).iloc[-1]
    n = int(last.bars)
    if (n < MIN_BARS or not official or not np.isfinite(f.close.iloc[-1])
            or not official.get("c", 0) > 0 or abs(f.close.iloc[-1]-official["c"]) > .005):
        return dict(symbol=symbol, state="PENDING", bars=n)
    keys = ("sma8","sma20","sma21","ema8","ema21","rsi7","rsi14","macd","signal","hist")
    return dict(symbol=symbol, day=day, bars=n, state="OK", start=f.index[-n],
                cross_sma21=bool(last.cross_sma21), cross_ema21=bool(last.cross_ema21),
                sha256=digest(list(zip(f.index[-n:], f.adj_close.iloc[-n:].tolist()))),
                **{k:round(float(last[k]), 8) for k in keys})


def historical_prices(symbol, expected=None):
    """One intact feed per symbol. Only the fixed research cutoff may be used here."""
    import sqlite3
    import yfinance as yf
    day = date.fromisoformat(END)
    start = (day-timedelta(days=400)).isoformat()
    db = ROOT/"data"/"market.sqlite"
    if db.exists():
        conn = sqlite3.connect(db.as_uri()+"?mode=ro", uri=True)
        try:
            data = pd.read_sql_query(
                "SELECT day, close, adj_close FROM bars WHERE symbol=? AND day BETWEEN ? AND ? "
                "AND source LIKE 'Yahoo Finance%' ORDER BY day", conn,
                params=(symbol, start, END), index_col="day")
        finally:
            conn.close()
        if (len(data) >= MIN_BARS and data.index[-1] == END and
                (expected is None or abs(data.close.iloc[-1]-expected) <= .005)):
            return data
    ticker = yf.Ticker(symbol)
    best = pd.DataFrame(columns=["close", "adj_close"])
    stop = (day+timedelta(days=1)).isoformat()
    requests = [dict(start=start, end=(day+timedelta(days=2)).isoformat()),
                dict(start=start, end=stop), dict(period="2y")]
    if symbol in NAMES:
        # Match the original full-market request, then try independent daily windows.
        original = json.loads((ROOT/"config.json").read_text())["start"]
        requests += [dict(start=original, end=stop), dict(period="5y"), dict(period="1y"),
                     dict(start=prior_session(day), end=stop), dict(period="5d")]
    for bounds in requests:
        try:
            raw = ticker.history(**bounds, auto_adjust=False, actions=False, timeout=9)
            f = raw[["Close", "Adj Close"]].copy()
            f.columns = ["close", "adj_close"]
            f.index = f.index.strftime("%Y-%m-%d")
            f = f.loc[start:END].dropna()
            if f.empty or not f.index.is_unique or not f.index.is_monotonic_increasing:
                continue
            if len(f)<MIN_BARS:
                # Only a real daily adjusted quote on an identical overlapping series.
                # No inferred adjusted prices, intraday bars or bulletin substitutions.
                if (best.empty or best.index[-1]!=prior_session(day) or f.index[-1]!=END
                        or best.index[-1] not in f.index or not np.allclose(
                            best.loc[best.index[-1]],f.loc[best.index[-1]],atol=.0005,rtol=1e-6)):
                    continue
                f = pd.concat([best,f.loc[[END]]])
            if best.empty or f.index[-1] > best.index[-1]:
                best = f
            if (f.index[-1] == END and (expected is None or abs(f.iloc[-1].close-expected) <= .005)
                    and (symbol not in NAMES or audit_quote(symbol,f,END,{"c":expected or f.iloc[-1].close})["state"]=="OK")):
                return f
        except Exception as exc:
            print("source unavailable", symbol, type(exc).__name__)
    return best


def check_four():
    market = read(ROOT/"output"/"xtony"/"feedback_v1"/f"market-{END}.json.gz")
    if market["day"] != END:
        raise ValueError("market date")
    for s in NAMES:
        bar = market["bars"].get(s)
        frame = historical_prices(s, bar["c"] if bar else None)
        print("SADE_QUOTE", json.dumps(audit_quote(s, frame, END, bar)),
              "last", frame.index[-1] if not frame.empty else "NONE", flush=True)


if __name__ == "__main__":
    check_four()


def filters(x, count, week):
    """Pre-registered rules, independent of retrospective P&L."""
    failed = []
    if x is None or x["bars"] < MIN_BARS+1:
        # The previous average must also have 100 bars to confirm a fresh cross.
        failed.append("SERIES_PENDING")
    else:
        if not x["cross_sma21"]:
            failed.append("NO_CROSS")
        if not 20 <= x["rsi14"] <= 80:
            failed.append("RSI_BAND")
        if not x["macd"] > 0:
            failed.append("MACD")
    if count is None or count < 18:
        failed.append("LIQUIDITY_PENDING" if count is None else "LIQUIDITY_18_20")
    if week is None or week >= .30:
        failed.append("FIVE_DAY_LIMIT")
    return failed
