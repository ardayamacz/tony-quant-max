"""XTONY Index Intelligence Engine: BIST100 technical suite, market breadth, and 9-state regime classifier.
Strictly causal (no lookahead). Returns INSUFFICIENT_DATA when bar counts are below minimum thresholds.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

from indicators_xtony import calculate, divide, ema, rsi, supertrend, wild


def _num(v: Any) -> float | None:
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _ensure_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    rename_map = {}
    for col in out.columns:
        lc = str(col).lower()
        if lc == "open" and "Open" not in out.columns:
            rename_map[col] = "Open"
        elif lc == "high" and "High" not in out.columns:
            rename_map[col] = "High"
        elif lc == "low" and "Low" not in out.columns:
            rename_map[col] = "Low"
        elif lc == "close" and "Close" not in out.columns:
            rename_map[col] = "Close"
        elif lc == "volume" and "Volume" not in out.columns:
            rename_map[col] = "Volume"
        elif lc == "adj_close" and "adj_close" not in out.columns:
            rename_map[col] = "adj_close"
    if rename_map:
        out = out.rename(columns=rename_map)
    if "Close" not in out.columns and "adj_close" in out.columns:
        out["Close"] = out["adj_close"]
    if "adj_close" not in out.columns and "Close" in out.columns:
        out["adj_close"] = out["Close"]
    for req in ("Open", "High", "Low", "Close", "Volume"):
        if req not in out.columns:
            out[req] = np.nan
    return out


def compute_auto_sr_levels(df: pd.DataFrame, lookback: int = 120, min_bars: int = 30) -> dict[str, Any]:
    """Confirmed pivot-cluster support/resistance, classic pivots, Fibonacci levels, and ATR bands."""
    ohlcv = _ensure_ohlcv(df)
    valid_ohlc = ohlcv[["Open", "High", "Low", "Close"]].dropna()
    if len(valid_ohlc) < min_bars:
        return {"status": "INSUFFICIENT_DATA", "support": [], "resistance": [], "pivots": {}, "fibonacci": {}, "atr_levels": {}}

    z = ohlcv.tail(lookback).copy()
    h = z["High"].to_numpy(dtype=float)
    l = z["Low"].to_numpy(dtype=float)
    c = float(z["Close"].iloc[-1])

    tr = pd.concat(
        [z["High"] - z["Low"], (z["High"] - z["Close"].shift()).abs(), (z["Low"] - z["Close"].shift()).abs()],
        axis=1,
    ).max(axis=1)
    atr_series = wild(tr, 14)
    atr = _num(atr_series.iloc[-1])
    if atr is None or atr <= 0:
        return {"status": "INSUFFICIENT_DATA", "reason": "invalid_atr", "support": [], "resistance": [], "pivots": {}, "fibonacci": {}, "atr_levels": {}}

    # Confirmed 5-bar pivots (2 bars left, 2 bars right -> strictly causal up to i <= len-3)
    candidates: list[float] = []
    for i in range(2, len(z) - 2):
        if math.isfinite(h[i]) and h[i] == np.nanmax(h[i - 2 : i + 3]):
            candidates.append(float(h[i]))
        if math.isfinite(l[i]) and l[i] == np.nanmin(l[i - 2 : i + 3]):
            candidates.append(float(l[i]))

    clusters: list[list[float]] = []
    for price in sorted(candidates):
        if clusters and abs(price - float(np.mean(clusters[-1]))) <= 0.55 * atr:
            clusters[-1].append(price)
        else:
            clusters.append([price])

    rows = [
        {
            "price": round(float(np.mean(g)), 4),
            "touches": len(g),
            "distance_pct": round((float(np.mean(g)) / c - 1.0) * 100.0, 2),
        }
        for g in clusters
    ]
    support = sorted([r for r in rows if r["price"] < c], key=lambda r: -r["price"])[:4]
    resistance = sorted([r for r in rows if r["price"] > c], key=lambda r: r["price"])[:4]

    # Classic Floor Pivots from prior completed bar
    prev = ohlcv.iloc[-2] if len(ohlcv) >= 2 else ohlcv.iloc[-1]
    ph, pl, pc = float(prev["High"]), float(prev["Low"]), float(prev["Close"])
    p = (ph + pl + pc) / 3.0
    pivots = {
        "P": round(p, 4),
        "R1": round(2 * p - pl, 4),
        "R2": round(p + (ph - pl), 4),
        "S1": round(2 * p - ph, 4),
        "S2": round(p - (ph - pl), 4),
    }

    # Fibonacci retracements over 60-bar swing
    win = ohlcv.tail(min(60, len(ohlcv)))
    swing_hi = float(win["High"].max())
    swing_lo = float(win["Low"].min())
    span = max(swing_hi - swing_lo, 1e-9)
    fibonacci = {
        "swing_high": round(swing_hi, 4),
        "swing_low": round(swing_lo, 4),
        "fib_236": round(swing_hi - 0.236 * span, 4),
        "fib_382": round(swing_hi - 0.382 * span, 4),
        "fib_500": round(swing_hi - 0.500 * span, 4),
        "fib_618": round(swing_hi - 0.618 * span, 4),
        "fib_786": round(swing_hi - 0.786 * span, 4),
    }

    atr_levels = {
        "atr_14": round(atr, 4),
        "atr_pct": round((atr / c) * 100.0, 2) if c > 0 else None,
        "atr_support_1x": round(c - atr, 4),
        "atr_support_2x": round(c - 2.0 * atr, 4),
        "atr_resistance_1x": round(c + atr, 4),
        "atr_resistance_2x": round(c + 2.0 * atr, 4),
    }

    return {
        "status": "OK",
        "close": round(c, 4),
        "support": support,
        "resistance": resistance,
        "pivots": pivots,
        "fibonacci": fibonacci,
        "atr_levels": atr_levels,
    }


def compute_index_technicals(df: pd.DataFrame) -> dict[str, Any]:
    """Full indicator suite for benchmark index (SMA/EMA, RSI/MACD/ADX/StochRSI, BB, Ichimoku, Supertrend, OBV, traps)."""
    ohlcv = _ensure_ohlcv(df)
    valid_ohlc = ohlcv[["Open", "High", "Low", "Close"]].dropna()
    if len(valid_ohlc) < 60:
        return {"status": "INSUFFICIENT_DATA", "bars": len(valid_ohlc)}

    calc_in = ohlcv.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
    calc = calculate(calc_in)
    last = calc.iloc[-1]
    prev = calc.iloc[-2]
    c = float(last["Close"])

    # Moving averages
    ma_data: dict[str, Any] = {}
    for n in (5, 10, 20, 50, 100, 200):
        if len(ohlcv) >= n:
            sma_v = _num(ohlcv["Close"].rolling(n).mean().iloc[-1])
            ema_v = _num(ema(ohlcv["Close"], n).iloc[-1])
            ma_data[f"SMA_{n}"] = {
                "value": round(sma_v, 4) if sma_v is not None else None,
                "dist_pct": round((c / sma_v - 1.0) * 100.0, 2) if sma_v and sma_v > 0 else None,
            }
            ma_data[f"EMA_{n}"] = {
                "value": round(ema_v, 4) if ema_v is not None else None,
                "dist_pct": round((c / ema_v - 1.0) * 100.0, 2) if ema_v and ema_v > 0 else None,
            }

    # Golden / Death cross
    sma50 = ma_data.get("SMA_50", {}).get("value")
    sma200 = ma_data.get("SMA_200", {}).get("value")
    ma_cross = "GOLDEN_CROSS" if (sma50 and sma200 and sma50 > sma200) else ("DEATH_CROSS" if (sma50 and sma200) else "INSUFFICIENT_DATA")

    # Oscillators & Trend
    rsi14 = _num(last.get("RSI 14"))
    macd = _num(last.get("MACD"))
    macd_sig = _num(last.get("MACD Signal"))
    macd_hist = _num(last.get("MACD Hist"))
    adx14 = _num(last.get("ADX 14"))
    plus_di = _num(last.get("+DI 14"))
    minus_di = _num(last.get("-DI 14"))
    stoch_rsi = _num(last.get("Stoch RSI"))
    bb_upper = _num(last.get("Bollinger Upper"))
    bb_mid = _num(last.get("Bollinger Mid"))
    bb_lower = _num(last.get("Bollinger Lower"))
    bb_width = _num(last.get("Bollinger Width %"))
    bb_width_pctile = None
    if "Bollinger Width %" in calc.columns and calc["Bollinger Width %"].notna().sum() >= 60:
        bb_width_pctile = round(float((calc["Bollinger Width %"].dropna().tail(120) <= bb_width).mean() * 100.0), 1) if bb_width is not None else None

    tenkan = _num(last.get("Ichimoku Tenkan"))
    kijun = _num(last.get("Ichimoku Kijun"))
    span_a = _num(last.get("Ichimoku Span A"))
    span_b = _num(last.get("Ichimoku Span B"))
    cloud_top = max(span_a, span_b) if span_a is not None and span_b is not None else None
    cloud_bot = min(span_a, span_b) if span_a is not None and span_b is not None else None
    ichi_state = "ABOVE_CLOUD" if (cloud_top and c > cloud_top) else ("BELOW_CLOUD" if (cloud_bot and c < cloud_bot) else ("IN_CLOUD" if cloud_top else "UNKNOWN"))

    st_val = _num(last.get("Supertrend 10/3"))
    st_bull = bool(st_val is not None and c > st_val)

    rvol20 = _num(last.get("RVOL 20"))
    cmf20 = _num(last.get("CMF 20"))
    obv_slope_5 = None
    if "OBV" in calc.columns and len(calc) >= 6:
        obv_now = _num(calc["OBV"].iloc[-1])
        obv_prev = _num(calc["OBV"].iloc[-6])
        if obv_now is not None and obv_prev is not None and abs(obv_prev) > 0:
            obv_slope_5 = round((obv_now - obv_prev) / abs(obv_prev) * 100.0, 2)

    # Breakout / False-breakout / Reversal heuristics
    signals: list[str] = []
    if len(ohlcv) >= 22:
        hi20_prev = float(ohlcv["High"].iloc[-21:-1].max())
        lo20_prev = float(ohlcv["Low"].iloc[-21:-1].min())
        if c > hi20_prev:
            signals.append("20G_YUKARI_KIRILIM")
        elif float(ohlcv["High"].iloc[-1]) > hi20_prev and c < hi20_prev:
            signals.append("BOGA_TUZAGI_SUPHESI")
        if c < lo20_prev:
            signals.append("20G_ASAGI_KIRILIM")
        elif float(ohlcv["Low"].iloc[-1]) < lo20_prev and c > lo20_prev:
            signals.append("AYI_TUZAGI_DONUSU")

    if rsi14 is not None:
        if rsi14 >= 70:
            signals.append("RSI_ASIRI_ALIM")
        elif rsi14 <= 30:
            signals.append("RSI_ASIRI_SATIM")

    return {
        "status": "OK",
        "as_of": str(ohlcv.index[-1]),
        "close": round(c, 4),
        "moving_averages": ma_data,
        "ma_cross": ma_cross,
        "momentum": {
            "rsi_14": round(rsi14, 2) if rsi14 is not None else None,
            "macd": round(macd, 4) if macd is not None else None,
            "macd_signal": round(macd_sig, 4) if macd_sig is not None else None,
            "macd_hist": round(macd_hist, 4) if macd_hist is not None else None,
            "adx_14": round(adx14, 2) if adx14 is not None else None,
            "plus_di": round(plus_di, 2) if plus_di is not None else None,
            "minus_di": round(minus_di, 2) if minus_di is not None else None,
            "stoch_rsi": round(stoch_rsi, 2) if stoch_rsi is not None else None,
        },
        "volatility": {
            "bb_upper": round(bb_upper, 4) if bb_upper is not None else None,
            "bb_mid": round(bb_mid, 4) if bb_mid is not None else None,
            "bb_lower": round(bb_lower, 4) if bb_lower is not None else None,
            "bb_width_pct": round(bb_width, 2) if bb_width is not None else None,
            "bb_width_pctile": bb_width_pctile,
            "atr_14": _num(last.get("ATR 14")),
            "atr_pct": round(_num(last.get("ATR %")) * 100.0, 2) if _num(last.get("ATR %")) is not None else None,
            "hist_vol_20": round(_num(last.get("Historical Vol 20")) * 100.0, 2) if _num(last.get("Historical Vol 20")) is not None else None,
        },
        "trend_systems": {
            "ichimoku_state": ichi_state,
            "tenkan": round(tenkan, 4) if tenkan is not None else None,
            "kijun": round(kijun, 4) if kijun is not None else None,
            "supertrend": round(st_val, 4) if st_val is not None else None,
            "supertrend_bull": st_bull,
        },
        "volume_flow": {
            "rvol_20": round(rvol20, 2) if rvol20 is not None else None,
            "cmf_20": round(cmf20, 4) if cmf20 is not None else None,
            "obv_slope_5d_pct": obv_slope_5,
        },
        "heuristics": signals,
    }


def compute_market_breadth(
    closes_df: pd.DataFrame,
    benchmark_df: pd.DataFrame | None = None,
    volumes_df: pd.DataFrame | None = None,
    sector_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compute universe breadth metrics: A/D ratio, %>SMA20/50/200, 20/52/252 highs/lows, volume breadth, divergence."""
    if closes_df is None or closes_df.empty or closes_df.shape[1] < 5 or len(closes_df) < 25:
        return {"status": "INSUFFICIENT_DATA", "universe_size": 0 if closes_df is None else int(closes_df.shape[1])}

    rets = closes_df.pct_change(fill_method=None)
    last_ret = rets.iloc[-1].dropna()
    adv = int((last_ret > 0).sum())
    dec = int((last_ret < 0).sum())
    unch = int((last_ret == 0).sum())
    total = adv + dec + unch
    ad_ratio = round(adv / max(dec, 1), 2) if total > 0 else None

    # Cumulative A/D line over available window
    daily_adv = (rets > 0).sum(axis=1)
    daily_dec = (rets < 0).sum(axis=1)
    ad_line = (daily_adv - daily_dec).cumsum()

    last_close = closes_df.iloc[-1]
    pct_above: dict[str, float | None] = {}
    for n in (20, 50, 200):
        if len(closes_df) >= n:
            sma_n = closes_df.rolling(n).mean().iloc[-1]
            valid = last_close.notna() & sma_n.notna()
            pct_above[f"pct_above_sma{n}"] = round(float((last_close[valid] > sma_n[valid]).mean() * 100.0), 1) if valid.sum() > 0 else None
        else:
            pct_above[f"pct_above_sma{n}"] = None

    highs_lows: dict[str, dict[str, int | None]] = {}
    for w in (20, 52, 252):
        if len(closes_df) >= w:
            hi_w = closes_df.iloc[-w:-1].max()
            lo_w = closes_df.iloc[-w:-1].min()
            valid = last_close.notna() & hi_w.notna() & lo_w.notna()
            highs_lows[f"w_{w}"] = {
                "new_highs": int((last_close[valid] > hi_w[valid]).sum()),
                "new_lows": int((last_close[valid] < lo_w[valid]).sum()),
            }
        else:
            highs_lows[f"w_{w}"] = {"new_highs": None, "new_lows": None}

    vol_breadth = None
    if volumes_df is not None and not volumes_df.empty:
        common_cols = closes_df.columns.intersection(volumes_df.columns)
        if len(common_cols) >= 5:
            lr = rets[common_cols].iloc[-1]
            lv = volumes_df[common_cols].iloc[-1]
            up_vol = float(lv[lr > 0].sum())
            dn_vol = float(lv[lr < 0].sum())
            if up_vol + dn_vol > 0:
                vol_breadth = round(up_vol / (up_vol + dn_vol) * 100.0, 1)

    # Negative breadth divergence: benchmark within 2% of 20d high while pct_above_sma50 dropped over 10 days or < 45%
    divergence = False
    if benchmark_df is not None and len(benchmark_df) >= 55 and len(closes_df) >= 60:
        b_close = _ensure_ohlcv(benchmark_df)["Close"]
        near_high = float(b_close.iloc[-1]) >= 0.98 * float(b_close.tail(20).max())
        sma50_all = closes_df.rolling(50).mean()
        pct50_series = (closes_df > sma50_all).mean(axis=1) * 100.0
        if near_high and len(pct50_series) >= 11:
            if float(pct50_series.iloc[-1]) < float(pct50_series.iloc[-11]) - 5.0 and float(pct50_series.iloc[-1]) < 55.0:
                divergence = True

    sectors_summary = []
    if sector_map:
        for sec in sorted(set(sector_map.values())):
            syms = [s for s, g in sector_map.items() if g == sec and s in rets.columns]
            if syms:
                d1 = float(rets[syms].iloc[-1].mean()) * 100.0
                d20 = float((closes_df[syms].iloc[-1] / closes_df[syms].iloc[-21] - 1.0).mean()) * 100.0 if len(closes_df) >= 21 else None
                sectors_summary.append({"sector": sec, "count": len(syms), "ret_1d_pct": round(d1, 2), "ret_20d_pct": round(d20, 2) if d20 is not None else None})

    return {
        "status": "OK",
        "universe_size": int(total),
        "advancing": adv,
        "declining": dec,
        "unchanged": unch,
        "ad_ratio": ad_ratio,
        "ad_line_last": int(ad_line.iloc[-1]) if not ad_line.empty else 0,
        **pct_above,
        "highs_lows": highs_lows,
        "up_volume_pct": vol_breadth,
        "negative_divergence": divergence,
        "sectors": sorted(sectors_summary, key=lambda x: x["ret_1d_pct"], reverse=True),
    }


def classify_market_regime(
    benchmark_df: pd.DataFrame,
    breadth: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """9-dimension regime classifier (Trend x Volatility) + momentum/breadth confirmation & multi-horizon outlook."""
    ohlcv = _ensure_ohlcv(benchmark_df)
    if len(ohlcv) < 60:
        return {"status": "INSUFFICIENT_DATA", "regime": "INSUFFICIENT_DATA"}

    c = ohlcv["Close"]
    r = c.pct_change(fill_method=None).dropna()
    if len(r) < 30:
        return {"status": "INSUFFICIENT_DATA", "regime": "INSUFFICIENT_DATA"}

    sma20 = float(c.rolling(20).mean().iloc[-1])
    sma50 = float(c.rolling(50).mean().iloc[-1])
    last_c = float(c.iloc[-1])
    roc20 = float(c.iloc[-1] / c.iloc[-21] - 1.0) if len(c) >= 21 else 0.0

    # Trend dimension
    if last_c > sma20 and sma20 > sma50 and roc20 > 0.015:
        trend = "BULL"
    elif last_c < sma20 and sma20 < sma50 and roc20 < -0.015:
        trend = "BEAR"
    else:
        trend = "SIDEWAYS"

    # Volatility dimension (20-bar realized vol percentile over 120-252 bars)
    vol20 = r.rolling(20).std() * np.sqrt(252)
    cur_vol = float(vol20.iloc[-1])
    hist_vol = vol20.dropna().tail(252)
    vol_pctile = float((hist_vol <= cur_vol).mean()) if len(hist_vol) >= 20 else 0.5
    if vol_pctile >= 0.75:
        vol_state = "HIGH_VOL"
    elif vol_pctile <= 0.25:
        vol_state = "LOW_VOL"
    else:
        vol_state = "NORMAL_VOL"

    regime_9 = f"{trend}_{vol_state}"

    # Horizon outlooks
    rsi_last = _num(rsi(c, 14).iloc[-1]) or 50.0
    short_outlook = "POZİTİF" if (last_c > sma20 and rsi_last > 50) else ("NEGATİF" if (last_c < sma20 and rsi_last < 50) else "NÖTR")
    med_outlook = "POZİTİF" if (last_c > sma50 and roc20 > 0) else ("NEGATİF" if (last_c < sma50 and roc20 < 0) else "NÖTR")
    sma200 = float(c.rolling(200).mean().iloc[-1]) if len(c) >= 200 else None
    long_outlook = ("POZİTİF" if last_c > sma200 else "NEGATİF") if sma200 else "INSUFFICIENT_DATA"

    breadth_note = "Genişlik verisi yok."
    if breadth and breadth.get("status") == "OK":
        p50 = breadth.get("pct_above_sma50")
        breadth_note = f"SMA50 üstü hisse oranı %{p50 if p50 is not None else '—'}, A/D oranı {breadth.get('ad_ratio')}."
        if breadth.get("negative_divergence"):
            breadth_note += " Negatif genişlik uyumsuzluğu tespit edildi."

    return {
        "status": "OK",
        "regime": regime_9,
        "trend": trend,
        "volatility_state": vol_state,
        "annual_vol_pct": round(cur_vol * 100.0, 2),
        "vol_percentile": round(vol_pctile * 100.0, 1),
        "outlook": {"short_5d": short_outlook, "medium_20d": med_outlook, "long_200d": long_outlook},
        "breadth_note": breadth_note,
    }


def analyze_index_intelligence(
    benchmark_df: pd.DataFrame,
    closes_df: pd.DataFrame | None = None,
    volumes_df: pd.DataFrame | None = None,
    sector_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Unified entry point returning BIST100 technicals, S/R levels, market breadth, 9-state regime, and Turkish summary."""
    sr = compute_auto_sr_levels(benchmark_df)
    tech = compute_index_technicals(benchmark_df)
    breadth = compute_market_breadth(closes_df, benchmark_df, volumes_df, sector_map) if closes_df is not None else {"status": "INSUFFICIENT_DATA"}
    regime = classify_market_regime(benchmark_df, breadth)

    if tech.get("status") == "INSUFFICIENT_DATA":
        return {
            "status": "INSUFFICIENT_DATA",
            "levels": sr,
            "technicals": tech,
            "breadth": breadth,
            "regime": regime,
            "summary_tr": ["Endeks analizi için yeterli tarihsel bar bulunmuyor (minimum 60 seans gerekli)."],
        }

    summary_tr = [
        f"Rejim: {regime.get('regime')} (Yıllık volatilite %{regime.get('annual_vol_pct')}, Ufuklar: Kısa {regime['outlook']['short_5d']} / Orta {regime['outlook']['medium_20d']} / Uzun {regime['outlook']['long_200d']}).",
        f"Momentum & Trend: RSI(14)={tech['momentum']['rsi_14']}, ADX(14)={tech['momentum']['adx_14']}, Supertrend={'Boğa' if tech['trend_systems']['supertrend_bull'] else 'Ayı'}, Ichimoku={tech['trend_systems']['ichimoku_state']}.",
    ]
    if sr.get("support"):
        summary_tr.append(f"En yakın destek kümesi {sr['support'][0]['price']} ({sr['support'][0]['distance_pct']:+.2f}%, {sr['support'][0]['touches']} temas).")
    if sr.get("resistance"):
        summary_tr.append(f"En yakın direnç kümesi {sr['resistance'][0]['price']} ({sr['resistance'][0]['distance_pct']:+.2f}%, {sr['resistance'][0]['touches']} temas).")
    if breadth.get("status") == "OK":
        summary_tr.append(regime["breadth_note"])

    return {
        "status": "OK",
        "levels": sr,
        "technicals": tech,
        "breadth": breadth,
        "regime": regime,
        "summary_tr": summary_tr,
    }


FREE_MACRO_SOURCES = {
    "TCMB_EVDS": {"free": True, "revision_aware_required": True, "series": ["TP.PF.FF.GUN", "TP.FG.J0"]},
    "FX_BENCHMARKS": {"free": True, "revision_aware_required": False, "symbols": ["USDTRY=X", "EURTRY=X"]},
    "GLOBAL_RISK": {"free": True, "revision_aware_required": False, "symbols": ["^VIX", "GC=F", "BZ=F", "^GSPC"]},
    "BIST_BENCH": {"free": True, "revision_aware_required": False, "symbols": ["XU100.IS", "XU030.IS"]},
}


def analyze_down_day_regimes(
    strategy_returns: Sequence[float] | np.ndarray,
    market_returns: Sequence[float] | np.ndarray,
    min_obs_per_regime: int = 8,
) -> dict[str, Any]:
    """Separates signal-day market regime metrics with strict minimum sample guard.
    Never crowns a regime leader from 3 observations."""
    r = np.asarray(list(strategy_returns), dtype=float)
    m = np.asarray(list(market_returns), dtype=float)
    ok = np.isfinite(r) & np.isfinite(m)
    r, m = r[ok], m[ok]
    if len(r) == 0:
        return {"status": "INSUFFICIENT_DATA", "regimes": {}}

    buckets = {
        "PANIC_SELLOFF": m <= -0.03,
        "STRONG_DOWN": (m > -0.03) & (m <= -0.015),
        "MILD_DOWN": (m > -0.015) & (m <= -0.0025),
        "FLAT": (m > -0.0025) & (m < 0.0025),
        "MILD_UP": (m >= 0.0025) & (m < 0.015),
        "STRONG_UP": m >= 0.015,
    }
    out: dict[str, Any] = {}
    for name, mask in buckets.items():
        n = int(np.sum(mask))
        if n < int(min_obs_per_regime):
            out[name] = {"status": "INSUFFICIENT_DATA", "n_obs": n, "min_required": int(min_obs_per_regime)}
            continue
        rr, mm = r[mask], m[mask]
        exc = rr - mm
        out[name] = {
            "status": "OK",
            "n_obs": n,
            "positive_return_rate": round(float(np.mean(rr > 0.0)), 4),
            "outperform_rate": round(float(np.mean(exc > 0.0)), 4),
            "mean_net": round(float(np.mean(rr)), 6),
            "median_net": round(float(np.median(rr)), 6),
            "mean_excess": round(float(np.mean(exc)), 6),
        }
    return {"status": "OK", "min_obs_per_regime": int(min_obs_per_regime), "regimes": out}
