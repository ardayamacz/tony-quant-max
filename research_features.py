"""Causal experimental features for V7. Nothing here changes the production weights."""

import numpy as np
import pandas as pd
from indicator_experiments import CATALOG
from indicators_xtony import ema, rsi, wild, divide, supertrend


def indicator_votes(d):
    """Vectorized equivalent of the 78 positive votes. Unknowns cannot give a vote."""
    c = d.Close
    votes = {}
    for k in CATALOG:
        v = d[k]
        if k.startswith(
            ("SMA ", "EMA ", "WMA ", "HMA ", "DEMA ", "TEMA ", "Fib ", "Ichimoku ")
        ) or k in (
            "Supertrend 10/3",
            "Parabolic SAR",
            "Bollinger Mid",
            "Keltner Mid",
            "Rolling VWAP 20",
            "Pivot",
            "R1",
            "R2",
            "S1",
            "S2",
        ):
            a = c > v
        elif k.endswith(" Upper"):
            a = c > v.shift()
        elif k.endswith(" Lower"):
            a = (c > v.shift()) & (c > c.shift())
        elif k == "ADX 14":
            a = v > 25
        elif k in ("+DI 14", "-DI 14"):
            a = d["+DI 14"] > d["-DI 14"]
        elif k == "Aroon Up 25":
            a = v > 70
        elif k == "Aroon Down 25":
            a = v < 30
        elif k.startswith("RSI ") or k == "Ultimate Osc":
            a = (v > 50) & (v < 70)
        elif k in ("MACD", "MACD Signal"):
            a = d["MACD"] > d["MACD Signal"]
        elif k in (
            "MACD Hist",
            "CCI 20",
            "ROC 10",
            "ROC 20",
            "Momentum 10",
            "TSI",
            "TRIX 15",
            "CMF 20",
            "Chaikin Osc",
        ):
            a = v > 0
        elif k == "Stoch K":
            a = (v > d["Stoch D"]) & (v > 20) & (v < 80)
        elif k in ("Stoch D", "Stoch RSI", "MFI 14"):
            a = (v > 50) & (v < 80)
        elif k == "Williams %R":
            a = (v > -50) & (v < -20)
        elif k == "Bollinger %B":
            a = (v > 0.5) & (v < 1.1)
        elif k in ("ATR 14", "ATR %", "Bollinger Width %", "Historical Vol 20"):
            a = v < v.shift().rolling(20).median()
        elif k == "Volume":
            a = v > d["Volume SMA 20"]
        elif k == "RVOL 20":
            a = v > 1
        elif k in ("Volume SMA 20", "OBV", "AD Line", "PVT"):
            a = v > v.shift(5)
        else:
            raise KeyError(k)
        votes[k] = a
    return pd.DataFrame(votes, index=d.index).fillna(False)


def patterns(d):
    """Independent geometry. Confirm one session later. An adverse breach vetoes confirmation."""
    o, h, l, c = d.Open, d.High, d.Low, d.Close
    p, q = c.shift(), o.shift()
    span = h - l
    body = (c - o).abs()
    rising = c > o
    falling = c < o
    a = {
        "bull_engulf": (p < q) & rising & (o <= p) & (c >= q),
        "bear_engulf": (p > q) & falling & (o >= p) & (c <= q),
        "bull_hammer": (p < c.shift(2))
        & (body > 0.05 * span)
        & (np.minimum(c, o) - l >= 2 * body)
        & (h - np.maximum(c, o) <= 0.25 * span),
        "bear_star": (p > c.shift(2))
        & (body > 0.05 * span)
        & (h - np.maximum(c, o) >= 2 * body)
        & (np.minimum(c, o) - l <= 0.25 * span),
        "bull_cont": rising
        & rising.shift(1, fill_value=False)
        & rising.shift(2, fill_value=False)
        & (c > p)
        & (p > c.shift(2)),
        "bear_cont": falling
        & falling.shift(1, fill_value=False)
        & falling.shift(2, fill_value=False)
        & (c < p)
        & (p < c.shift(2)),
        "bull_inside": (p > q) & (h < h.shift()) & (l > l.shift()) & (c > c.shift(5)),
        "bear_inside": (p < q) & (h < h.shift()) & (l > l.shift()) & (c < c.shift(5)),
    }
    events = {}
    for name, signal in a.items():
        bull = name.startswith("bull")
        confirmed = (c > h.shift()) if bull else (c < l.shift())
        invalid = (l <= l.shift()) if bull else (h >= h.shift())
        prior = signal.shift(1, fill_value=False)
        events[name] = signal
        events[name + "_confirmed"] = prior & confirmed & ~invalid
        events[name + "_cancelled"] = prior & invalid
    return pd.DataFrame(events, index=d.index)


def grid(d):
    """Predeclared parameter variants, including close-based rolling VWAP proxies."""
    c, h, l, v = d.Close, d.High, d.Low, d.Volume
    prev = c.shift()
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    tp = (h + l + c) / 3
    money = tp * v
    mf = divide(2 * c - h - l, h - l).fillna(0) * v
    variants = {}
    for n in (5, 7, 10, 14, 20, 30, 50, 75, 100, 150, 200):
        variants[f"SMA{n}"] = c / c.rolling(n).mean() - 1
    for n in (5, 8, 9, 12, 13, 20, 21, 26, 34, 50, 100, 200):
        variants[f"EMA{n}"] = c / ema(c, n) - 1
    up, dn = h.diff(), -l.diff()
    for n in (5, 7, 9, 10, 14, 21, 28):
        r = rsi(c, n)
        for lo, hi in ((45, 65), (50, 70), (55, 80)):
            variants[f"RSI{n}_{lo}_{hi}"] = np.minimum(r - lo, hi - r)
        atr = wild(tr, n)
        variants[f"ATR{n}"] = atr.shift().rolling(20).median() - atr
        plus = wild(up.where((up > dn) & (up > 0), 0), n)
        minus = wild(dn.where((dn > up) & (dn > 0), 0), n)
        adx = wild(100 * divide((plus - minus).abs(), plus + minus), n)
        for threshold in (15, 20, 25, 30):
            variants[f"ADX{n}_{threshold}"] = np.minimum(adx - threshold, plus - minus)
        if n in (7, 10, 14, 21):
            for mult in (1.5, 2, 3, 4):
                variants[f"ST{n}_{mult}"] = c - supertrend(h, l, c, atr * mult / 3)
    for fast, slow in ((5, 13), (8, 17), (8, 21), (12, 26), (13, 34), (20, 50)):
        mac = ema(c, fast) - ema(c, slow)
        for n in (5, 9, 12):
            variants[f"MACD{fast}_{slow}_{n}"] = mac - ema(mac, n)
    for n in (10, 14, 20, 30, 50):
        sd = c.rolling(n).std(ddof=0)
        for sig in (1, 1.5, 2, 2.5):
            variants[f"BB{n}_{sig}"] = c - (c.rolling(n).mean() + sig * sd).shift()
        low = l.rolling(n).min()
        k = 100 * divide(c - low, h.rolling(n).max() - low)
        for smooth in (1, 3, 5):
            z = k.rolling(smooth).mean()
            variants[f"STOCH{n}_{smooth}"] = np.minimum(z - z.rolling(3).mean(), 80 - z)
        pos = money.where(tp.diff() > 0, 0).rolling(n).sum()
        neg = money.where(tp.diff() < 0, 0).rolling(n).sum()
        mfi = 100 * divide(pos, pos + neg)
        variants[f"MFI{n}"] = np.minimum(mfi - 50, 80 - mfi)
        variants[f"CMF{n}"] = divide(mf.rolling(n).sum(), v.rolling(n).sum())
        variants[f"VWAP{n}"] = c - divide(money.rolling(n).sum(), v.rolling(n).sum())
        variants[f"OBV{n}"] = d.OBV.diff(n)
        for x in (1, 1.5, 2):
            variants[f"RVOL{n}_{x}"] = v - x * v.shift().rolling(n).mean()
    for n in (2, 3, 5, 7, 10, 14, 20, 30, 50, 60, 100):
        variants[f"ROC{n}"] = c.pct_change(n, fill_method=None)
        variants[f"MOM_ACCEL{n}"] = c.diff(n).diff(n)
    return pd.DataFrame(variants, index=c.index).replace([np.inf, -np.inf], np.nan)


def regime_frame(benchmark, closes):
    """Signal-close data only. No backfilled macro series or inferred membership."""
    r = benchmark.adj_close.pct_change(fill_method=None)
    moves = closes.reindex(r.index).pct_change(fill_method=None)
    breadth = (moves > 0).sum(axis=1) / moves.count(axis=1).replace(0, np.nan)
    vol = r.rolling(20).std()
    high = vol > vol.shift().rolling(120, min_periods=60).quantile(0.75)
    below = benchmark.adj_close < benchmark.adj_close.rolling(50).mean()
    off = (high.astype(int) + below.astype(int) + (breadth < 0.4).astype(int)) >= 2
    on = (~high) & (~below) & (breadth > 0.6)
    reg = pd.Series(np.select([off, on], ["OFF", "ON"], default="MIXED"), index=r.index)
    return reg.where(
        breadth.notna() & vol.shift().rolling(120, min_periods=60).mean().notna(),
        "UNKNOWN",
    )


def extra_factors(x, b, d):
    c = x.adj_close
    r = c.pct_change(fill_method=None)
    br = b.adj_close.pct_change(fill_method=None)
    down = br < 0
    dbeta = r.where(down).rolling(60, min_periods=10).cov(br.where(down)) / br.where(
        down
    ).rolling(60, min_periods=10).var().replace(0, np.nan)
    return pd.DataFrame(
        dict(
            down_beta=dbeta,
            corr60=r.rolling(60).corr(br),
            mom5=c.pct_change(5, fill_method=None),
            mom60=c.pct_change(60, fill_method=None),
            cmf=d["CMF 20"],
            distance_high=c / d.High.shift().rolling(20).max() - 1,
            atr_units=divide(c - d["SMA 20"], d["ATR 14"]),
            persistence=(r > 0).rolling(20).mean(),
        ),
        index=c.index,
    ).replace([np.inf, -np.inf], np.nan)


def challengers(frame):
    """Group signals by family and cap extended moves. Missing beta remains missing."""
    p = frame
    risk = (100 * (1.5 - p.down_beta) / 2).clip(0, 100)
    penalty = 8 * (p.atr_units - 2).clip(0, 4) + 100 * (p.mom5 - 0.10).clip(0, 0.2)
    flow = (50 + 150 * p.cmf).clip(0, 100)
    base = (
        0.30 * p.resilience
        + 0.15 * p.relative
        + 0.10 * p.trend
        + 0.10 * p.risk
        + 0.10 * p.liquidity
        + 0.10 * flow
        + 0.15 * risk
        - penalty
    ).clip(0, 100)
    out = pd.DataFrame(
        {
            "CAPPED": (p.BALANCED - penalty).clip(0, 100),
            "DOWNSIDE": base,
            "BREADTH": base.where(
                p.regime != "ON", (p.MOMENTUM - penalty).clip(0, 100)
            ),
        }
    )
    return out
