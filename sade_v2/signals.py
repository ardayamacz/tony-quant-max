"""Causal, single-series indicators and four fixed cross-sectional rankings."""
from contextlib import closing
from math import ceil, isfinite
import sqlite3

import numpy as np
import pandas as pd

from sade_series import _smooth, rsi

MIN_BARS = 100
CORE = ("adx14", "low_downside_20")
V2 = CORE + ("choppiness_14_inv",)
CHOP = ("adx14", "dd_resilience_20", "rsi14_inv", "bb_squeeze")
MODELS = {"SADE-2-CORE-V2": V2, "SADE-2-NOGAP": V2, "SADE-2-CORE": CORE,
          "SADE-2-CHOP": CHOP}
COLUMNS = ("open", "high", "low", "close", "adj_close", "volume")
REQUIRED = tuple(dict.fromkeys(V2 + CHOP + ("overnight_mom_20", "rsi14", "mom20",
                                            "vol_r", "turnover", "atr_frac")))


def load_db(db, start, end):
    """A separate all-market DB can be supplied. Never create, repair or update SQLite."""
    with closing(sqlite3.connect(db.resolve(strict=True).as_uri() + "?mode=ro&immutable=1",
                                 uri=True)) as con:
        data = pd.read_sql_query(
            "SELECT symbol,day,open,high,low,close,adj_close,volume FROM bars "
            "WHERE day BETWEEN ? AND ? AND source LIKE 'Yahoo Finance%' ORDER BY symbol,day",
            con, params=(start, end))
    if data.empty or data.duplicated(["symbol", "day"]).any():
        raise ValueError("empty or ambiguous adjusted source")
    return {s: f.set_index("day")[list(COLUMNS)] for s, f in data.groupby("symbol")}


def rma(x):
    return _smooth(x, 14, 1 / 14)


def indicators(raw, sessions):
    """Reindex BEFORE calculation. A gap restarts every Wilder seed, without padding."""
    if not raw.index.is_unique or not raw.index.is_monotonic_increasing:
        raise ValueError("ambiguous dates")
    f = raw.reindex(sessions)[list(COLUMNS)].astype(float)
    valid = (np.isfinite(f).all(axis=1) & (f > 0).all(axis=1)
             & (f.low <= f[["open", "close"]].min(axis=1))
             & (f.high >= f[["open", "close"]].max(axis=1)))
    f = f.where(valid, axis=0)
    k = f.adj_close / f.close
    o, h, l, c = f.open * k, f.high * k, f.low * k, f.adj_close
    prev = c.shift()
    tr = np.maximum(h, prev) - np.minimum(l, prev)
    up, down = h.diff(), -l.diff()
    plus = rma(up.where((up > down) & (up > 0), 0.).where(tr.notna()))
    minus = rma(down.where((down > up) & (down > 0), 0.).where(tr.notna()))
    # ATR cancels in DX. Zero directional movement is neutral.
    dx = (100 * (plus - minus).abs() / (plus + minus)).mask(plus + minus == 0, 0.)
    span = h.rolling(14).max() - l.rolling(14).min()
    width = 4 * c.rolling(20).std(ddof=0) / c.rolling(20).mean()
    downside = ((c / prev - 1).clip(upper=0) ** 2).rolling(20).mean().pow(.5)
    rs = rsi(c, 14)
    result = pd.DataFrame({
        "bars": valid.groupby((~valid).cumsum()).cumsum().astype(int),
        "adx14": rma(dx), "atr_frac": rma(tr) / c, "low_downside_20": -downside,
        "choppiness_14_inv": -100 * np.log(tr.rolling(14).sum() / span.where(span > 0)) / np.log(14),
        "dd_resilience_20": c / c.rolling(20).max() - 1, "bb_squeeze": -width,
        "overnight_mom_20": np.expm1(np.log(o / prev).rolling(20).sum()),
        "rsi14": rs, "rsi14_inv": 100 - rs, "mom20": c / c.shift(20) - 1,
        "turnover": (f.volume * f.close).rolling(20).median(),
        "vol_r": f.volume / f.volume.shift().rolling(20).mean(),
        "o": o, "h": h, "l": l, "c": c,
    })
    good = (np.isfinite(result[list(REQUIRED)]).all(axis=1)
            & (result.bars >= MIN_BARS) & (rs > .1) & (result.mom20 > -.75)
            & (result.vol_r > 0) & (result.atr_frac > 0) & (h > l))
    result["valid"] = good
    result.loc[result.bars < MIN_BARS, list(REQUIRED)] = np.nan
    return result


def anomalies(scan, bar):
    """Also audit the entire frozen scan, including symbols outside the long panel."""
    reasons = []
    if bar and not positive(bar.get("v")):
        reasons.append("VOLUME")
    if scan:
        for key, limit in (("rsi14", .1), ("momentum_20", -.75), ("volume_ratio", 0.)):
            value = scan.get(key)
            if not finite(value) or value <= limit:
                reasons.append(key)
    return reasons


def finite(x):
    return isinstance(x, (float, int, np.number)) and not isinstance(x, bool) and isfinite(x)


def positive(x):
    return finite(x) and x > 0


def rank(candidates, regime):
    """Equal-weight percentiles. Ties use mean rank, then ascending ticker."""
    if candidates.empty:
        return {m: [] for m in MODELS}, {"gap_excluded": [], "liquid60": [], "raw_chop": [],
                                              "original_chop_slots": [], "rsi_leg_active": regime == "DOWN"}
    x = candidates.sort_index()
    if not x.index.is_unique or not np.isfinite(x[list(REQUIRED)]).all().all():
        raise ValueError("non-finite ranking or duplicate symbol")
    ranks = x[list(dict.fromkeys(V2 + CHOP))].rank(method="average", pct=True)
    hot = x.overnight_mom_20.sort_values(ascending=False, kind="stable").index[:ceil(.2*len(x))]
    liquid = x.turnover.sort_values(ascending=False, kind="stable").index[:ceil(.6*len(x))]

    def score(keys, exclude=()):
        series = ranks[list(keys)].mean(axis=1).drop(list(exclude))
        return series.sort_values(ascending=False, kind="stable").head(5).to_dict()

    # Preserve the literal four-factor Round 1-4 list for audit. Outside DOWN
    # neutralize only the inverse-RSI leg in the operational SHADOW comparison.
    active_chop = CHOP if regime == "DOWN" else tuple(k for k in CHOP if k != "rsi14_inv")
    def details(scores, active):
        return [{"symbol": s, "score": float(v), "liquid60": s in liquid,
                 "atr_frac": float(x.at[s, "atr_frac"]),
                 "factors": {k: float(x.at[s, k]) for k in active},
                 "overnight_mom_20": float(x.at[s, "overnight_mom_20"])}
                for s, v in scores.items()]

    picks = {}
    for name, factors in MODELS.items():
        active = active_chop if factors == CHOP else factors
        scores = score(active, hot if name == "SADE-2-NOGAP" else ())
        picks[name] = details(scores, active)
    original = score(CHOP)
    return picks, {"gap_excluded": list(hot), "liquid60": list(liquid),
                   "raw_chop": list(original), "original_chop_slots": details(original, CHOP),
                   "rsi_leg_active": regime == "DOWN"}
