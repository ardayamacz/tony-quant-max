"""Versioned close inputs. No order, weight or write to an account."""
from datetime import date, timedelta
from functools import lru_cache
import math

from feedback_store import digest
from sade_series import MIN_BARS, indicators, sessions

START = "2026-12-31"
VERSION = "ADJ_RMA_100_V1"
FIELDS = ("sma8", "sma20", "sma21", "ema8", "ema21", "rsi7", "rsi14",
          "macd", "signal", "hist")


@lru_cache(maxsize=64)
def calendar(day):
    return tuple(sessions((date.fromisoformat(day)-timedelta(days=400)).isoformat(), day))


def aligned(frame, day):
    """Only dates up to the close. Explicit session gaps reset the warm-up."""
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("ambiguous adjusted history")
    return frame.reindex(calendar(day))


def features(frame, day, bar):
    if frame.empty or not bar or not bar.get("c"):
        return {"state": "MISSING", "bars": 0}
    f = aligned(frame, day)
    if not math.isfinite(f.close.iloc[-1]) or abs(f.close.iloc[-1]-bar["c"]) > .005:
        return {"state": "CLOSE_PENDING", "bars": 0}
    x = indicators(f.adj_close).iloc[-1]
    n = int(x.bars)
    if n < MIN_BARS:
        return {"state": "WARMUP", "bars": n}
    if "source" in f and not f.source.iloc[-n:].str.startswith("Yahoo Finance", na=False).all():
        return {"state": "SOURCE_PENDING", "bars": n}
    adj = f.adj_close.iloc[-n:]
    return dict(state="OK", bars=n, start=adj.index[0], day=day,
                sha256=digest(list(zip(adj.index, adj.tolist()))),
                cross=bool(x.cross_sma20), cross_sma21=bool(x.cross_sma21),
                cross_ema21=bool(x.cross_ema21),
                five=round(float(adj.iloc[-1]/adj.iloc[-6]-1),12),
                **{k:float(x[k]) for k in FIELDS})


def collect(pred, panel, history):
    day = pred["day"]
    bars = panel[day]["bars"]
    values = {}
    for row in pred["rows"]:
        s = row["symbol"]
        try:
            values[s] = features(history(s), day, bars.get(s))
        except (KeyError, ValueError, TypeError, OverflowError, IndexError):
            values[s] = dict(state="SOURCE_PENDING", bars=0)
    return dict(version=VERSION, day=day, values=values, sha256=digest(values))


def validate(inputs, pred):
    values = inputs["values"]
    day = pred["day"]
    if (inputs["version"] != VERSION or inputs["day"] != day or inputs["sha256"] != digest(values)
            or set(values) != {r["symbol"] for r in pred["rows"]}):
        raise ValueError("adjusted input mismatch")
    for v in values.values():
        if v["state"] == "OK" and not (
            MIN_BARS <= v["bars"] <= len(calendar(day)) and v["day"] == day
            and calendar(day)[-v["bars"]] == v["start"] and len(v["sha256"]) == 64
            and all(math.isfinite(v[k]) for k in (*FIELDS, "five"))
            and all(v[k] > 0 for k in FIELDS[:5])
            and 0 <= v["rsi14"] <= 100 and 0 <= v["rsi7"] <= 100
            and math.isclose(v["hist"], v["macd"]-v["signal"], abs_tol=1e-10)
        ):
            raise ValueError("invalid adjusted series")
    return values


def chart_values(frame):
    """Apply the same indicator warm-up on charts without changing historical experiments."""
    from indicators_xtony import calculate
    data = calculate(frame)
    c = aligned(frame, str(frame.index[-1])).adj_close
    x = indicators(c)
    for col in x:
        for family in ("ema", "sma", "rsi"):
            if col.startswith(family):
                data[family.upper()+" "+col[3:]] = x[col]
    for key, col in (("MACD", "macd"),("MACD Signal","signal"),("MACD Hist","hist")):
        data[key] = x[col]
    osc = x.rsi14
    low, high = osc.rolling(14).min(), osc.rolling(14).max()
    data["Stoch RSI"] = 100*(osc-low)/(high-low).where(high>low)
    return data


def custom_value(frame, family, n):
    from sade_series import _smooth, rsi
    import numpy as np
    c = aligned(frame.rename(columns={"Close":"adj_close"}),str(frame.index[-1])).adj_close
    c = c.where((c>0)&np.isfinite(c))
    val = {"SMA":lambda:c.rolling(n).mean(), "EMA":lambda:_smooth(c,n,2/(n+1)),
           "RSI":lambda:rsi(c,n)}[family]()
    return val.where(c.rolling(MIN_BARS).count()==MIN_BARS)
