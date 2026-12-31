"""Causal indicators and auction evidence shared by SADE-1 and its offline audit."""
from datetime import date, timedelta
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from feedback_store import digest, read
from market_rules import trading_end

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
    return int(BUDGET / price) if price and price > 0 and math.isfinite(price) else 0


def matched(bar):
    """Buy the whole-lot quantity for a 10k TL order and sell the same lot count."""
    if not bar or bar.get("action") or bar.get("suspended"):
        return False
    q = lots(bar.get("o"))
    return bool(q > 0 and bar.get("ao") == bar["o"] and bar.get("cc") == bar.get("c")
                and (bar.get("c") or 0) > 0 and (bar.get("av") or 0) >= q
                and (bar.get("cv") or 0) >= q and (bar.get("bid") or 0) > 0
                and bar.get("h", 0) > bar.get("l", 0))


def matched_count(bars):
    if len(bars) != 20 or any(b is None for b in bars):
        return None
    return sum(matched(b) for b in bars)


def returns(raw):
    return {"raw": raw, **{f"net{b}": (1+raw)*(10000-b)/(10000+b)-1 for b in SLIPS}}


def audit_quote(symbol, frame, day, official):
    """No substitute for a short, conflicting or unobserved close."""
    if frame.empty or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        return dict(symbol=symbol, state="MISSING")
    f = frame.reindex(sessions(frame.index[0], day))
    last = indicators(f.adj_close).iloc[-1]
    n = int(last.bars)
    if n < MIN_BARS or not official or abs(f.close.iloc[-1]-official["c"]) > .005:
        return dict(symbol=symbol, state="PENDING", bars=n)
    keys = ("sma8","sma20","sma21","ema8","ema21","rsi7","rsi14","macd","signal","hist")
    return dict(symbol=symbol, day=day, bars=n, state="OK", start=f.index[-n],
                sha256=digest(list(zip(f.index[-n:], f.adj_close.iloc[-n:].tolist()))),
                **{k:round(float(last[k]), 8) for k in keys})


def check_four():
    import yfinance as yf
    from tony import normalize
    day = date.fromisoformat(END)
    market = read(ROOT/"output"/"xtony"/"feedback_v1"/f"market-{END}.json.gz")
    if market["day"] != END:
        raise ValueError("market date")
    for s in NAMES:
        frame = normalize(yf.Ticker(s).history(start=(day-timedelta(days=400)).isoformat(),
                          end=(day+timedelta(days=1)).isoformat(), auto_adjust=False,
                          actions=False, timeout=15))
        print("SADE_QUOTE", json.dumps(audit_quote(s, frame, END, market["bars"].get(s))))


if __name__ == "__main__":
    check_four()
