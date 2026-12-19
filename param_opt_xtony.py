"""XTONY Parameter, Exit & Weight Shrinkage Optimization Engine.
- Indicator parameter sweep + neighborhood stability
- Holding horizons (1..20) & 9 exit rules with conservative OHLC fill ordering
- Cohort vs Continuous metric separation
- Train-only weight optimization with 25%/50%/75% shrinkage -> OOS evaluation
- Incremental JSON checkpointing
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from indicators_xtony import divide, ema, rsi, supertrend, wild
from stats_reliability_xtony import parameter_neighborhood_stability


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def sweep_indicator_parameters(
    df: pd.DataFrame,
    forward_returns: pd.Series,
    indicators: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Causal parameter sweep across major indicator families with neighborhood stability."""
    if df is None or df.empty or len(df) < 60:
        return {"status": "INSUFFICIENT_DATA", "families": {}}

    c = df["Close"].astype(float)
    h = df["High"].astype(float) if "High" in df.columns else c
    l = df["Low"].astype(float) if "Low" in df.columns else c
    v = df["Volume"].astype(float) if "Volume" in df.columns else pd.Series(1.0, index=c.index)
    fwd = forward_returns.reindex(c.index).astype(float)

    requested = set(indicators) if indicators else {
        "RSI", "SMA", "EMA", "MACD", "ATR", "ADX", "Bollinger", "Supertrend", "Stoch", "StochRSI", "ROC", "CCI", "Donchian", "MFI"
    }

    def _eval_signal(sig: pd.Series) -> float | None:
        valid = sig.fillna(False).astype(bool) & fwd.notna()
        if int(valid.sum()) < 10:
            return None
        return float(fwd[valid].mean())

    families: dict[str, Any] = {}

    if "RSI" in requested:
        scores = {}
        for n in (7, 10, 14, 21, 28):
            r = rsi(c, n)
            scores[f"RSI_{n}"] = _eval_signal((r > 50) & (r < 70))
        families["RSI"] = _summarize_family(scores)

    if "SMA" in requested:
        scores = {f"SMA_{n}": _eval_signal(c > c.rolling(n).mean()) for n in (10, 20, 50, 100)}
        families["SMA"] = _summarize_family(scores)

    if "EMA" in requested:
        scores = {f"EMA_{n}": _eval_signal(c > ema(c, n)) for n in (8, 13, 21, 50)}
        families["EMA"] = _summarize_family(scores)

    if "MACD" in requested:
        scores = {}
        for fast, slow, sig_n in ((8, 21, 5), (12, 26, 9), (13, 34, 9)):
            m = ema(c, fast) - ema(c, slow)
            scores[f"MACD_{fast}_{slow}_{sig_n}"] = _eval_signal(m > ema(m, sig_n))
        families["MACD"] = _summarize_family(scores)

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    if "ATR" in requested:
        scores = {}
        for n in (7, 14, 21):
            atr = wild(tr, n)
            scores[f"ATR_{n}"] = _eval_signal(atr < atr.shift().rolling(20).median())
        families["ATR"] = _summarize_family(scores)

    if "ADX" in requested:
        scores = {}
        up, dn = h.diff(), -l.diff()
        for n in (10, 14, 21):
            plus = wild(up.where((up > dn) & (up > 0), 0), n)
            minus = wild(dn.where((dn > up) & (dn > 0), 0), n)
            adx = wild(100 * divide((plus - minus).abs(), plus + minus), n)
            scores[f"ADX_{n}"] = _eval_signal((adx > 20) & (plus > minus))
        families["ADX"] = _summarize_family(scores)

    if "Bollinger" in requested:
        scores = {}
        for n in (14, 20, 30):
            mid = c.rolling(n).mean()
            scores[f"BB_{n}"] = _eval_signal(c > mid)
        families["Bollinger"] = _summarize_family(scores)

    if "Supertrend" in requested:
        scores = {}
        atr14 = wild(tr, 14)
        for mult in (1.5, 2.0, 3.0, 4.0):
            st_line = supertrend(h, l, c, atr14 * mult / 3.0)
            scores[f"ST_{mult}"] = _eval_signal(c > st_line)
        families["Supertrend"] = _summarize_family(scores)

    if "Stoch" in requested:
        scores = {}
        for n in (10, 14, 21):
            lo, hi = l.rolling(n).min(), h.rolling(n).max()
            k = 100 * divide(c - lo, hi - lo)
            d_line = k.rolling(3).mean()
            scores[f"Stoch_{n}"] = _eval_signal((k > d_line) & (k > 20) & (k < 80))
        families["Stoch"] = _summarize_family(scores)

    if "StochRSI" in requested:
        scores = {}
        for n in (10, 14, 21):
            r = rsi(c, n)
            lo, hi = r.rolling(n).min(), r.rolling(n).max()
            srsi = 100 * divide(r - lo, hi - lo)
            scores[f"StochRSI_{n}"] = _eval_signal((srsi > 50) & (srsi < 80))
        families["StochRSI"] = _summarize_family(scores)

    if "ROC" in requested:
        scores = {f"ROC_{n}": _eval_signal(c.pct_change(n, fill_method=None) > 0) for n in (5, 10, 20, 40)}
        families["ROC"] = _summarize_family(scores)

    if "CCI" in requested:
        tp = (h + l + c) / 3.0
        scores = {}
        for n in (14, 20, 30):
            sma_tp = tp.rolling(n).mean()
            mad = (tp - sma_tp).abs().rolling(n).mean()
            cci = divide(tp - sma_tp, 0.015 * mad)
            scores[f"CCI_{n}"] = _eval_signal(cci > 0)
        families["CCI"] = _summarize_family(scores)

    if "Donchian" in requested:
        scores = {f"Donchian_{n}": _eval_signal(c > h.shift().rolling(n).max()) for n in (10, 20, 40)}
        families["Donchian"] = _summarize_family(scores)

    if "MFI" in requested:
        tp = (h + l + c) / 3.0
        money = tp * v
        scores = {}
        for n in (10, 14, 21):
            pos = money.where(tp.diff() > 0, 0.0).rolling(n).sum()
            neg = money.where(tp.diff() < 0, 0.0).rolling(n).sum()
            mfi = 100 * divide(pos, pos + neg)
            scores[f"MFI_{n}"] = _eval_signal((mfi > 50) & (mfi < 80))
        families["MFI"] = _summarize_family(scores)

    return {"status": "OK", "families": families}


def _summarize_family(scores: dict[str, float | None]) -> dict[str, Any]:
    valid = {k: v for k, v in scores.items() if v is not None and math.isfinite(v)}
    if not valid:
        return {"status": "INSUFFICIENT_DATA", "params": scores}
    stab = parameter_neighborhood_stability(list(valid.values()))
    best_k = max(valid, key=lambda k: valid[k])
    return {
        "status": "OK",
        "best_param": best_k,
        "best_mean_return": round(valid[best_k], 6),
        "stability": stab,
        "params": {k: (round(v, 6) if v is not None else None) for k, v in scores.items()},
    }


def evaluate_holding_and_exits(
    df: pd.DataFrame,
    signals: pd.Series,
    horizons: Sequence[int] = (1, 2, 3, 5, 7, 10, 15, 20),
    fee_bps: float = 15.0,
) -> dict[str, Any]:
    """Evaluates holding horizons and 9 exit rules with conservative OHLC fill ordering (SL before TP).
    Separates cohort (non-overlapping) vs continuous (all signal entries) metrics.
    """
    if df is None or df.empty or len(df) < 30:
        return {"status": "INSUFFICIENT_DATA", "horizons": {}, "exits": {}}

    o = df["Open"].to_numpy(dtype=float)
    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)
    c = df["Close"].to_numpy(dtype=float)
    sig = signals.reindex(df.index).fillna(False).to_numpy(dtype=bool)
    fee = (fee_bps * 2.0) / 10000.0  # round-trip cost

    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - df["Close"].shift()).abs(), (df["Low"] - df["Close"].shift()).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = wild(tr, 14).to_numpy(dtype=float)
    ema20 = ema(df["Close"], 20).to_numpy(dtype=float)
    rsi14 = rsi(df["Close"], 14).to_numpy(dtype=float)
    low10 = df["Low"].rolling(10).min().to_numpy(dtype=float)

    n = len(df)
    entry_indices = [i for i in range(n - 2) if sig[i]]
    if len(entry_indices) < 5:
        return {"status": "INSUFFICIENT_DATA", "n_signals": len(entry_indices)}

    def _simulate_exit(mode: str, max_hold: int) -> dict[str, Any]:
        all_trades: list[float] = []
        cohort_trades: list[float] = []
        excluded_incomplete = 0
        last_exit = -1

        for idx in entry_indices:
            entry_bar = idx + 1
            target_end = entry_bar + max_hold - 1
            if entry_bar >= n:
                excluded_incomplete += 1
                continue
            entry_px = o[entry_bar]
            if not math.isfinite(entry_px) or entry_px <= 0:
                continue

            atr_val = atr14[idx] if math.isfinite(atr14[idx]) and atr14[idx] > 0 else entry_px * 0.02
            prior_peak = entry_px
            exited_early = False
            exit_px = float("nan")
            exit_bar = target_end
            partial_done = False
            partial_pnl = 0.0

            end_loop = min(entry_bar + max_hold, n)
            for b in range(entry_bar, end_loop):
                hi_b, lo_b, cl_b, op_b = h[b], l[b], c[b], o[b]

                if mode == "FIXED_SL_TP":
                    sl, tp = entry_px * 0.95, entry_px * 1.10
                    if lo_b <= sl:  # conservative: SL checked first
                        exit_px, exit_bar, exited_early = min(op_b, sl), b, True
                        break
                    if hi_b >= tp:
                        exit_px, exit_bar, exited_early = max(op_b, tp), b, True
                        break
                elif mode == "ATR_SL_TP":
                    sl, tp = entry_px - 2.0 * atr_val, entry_px + 3.0 * atr_val
                    if lo_b <= sl:
                        exit_px, exit_bar, exited_early = min(op_b, sl), b, True
                        break
                    if hi_b >= tp:
                        exit_px, exit_bar, exited_early = max(op_b, tp), b, True
                        break
                elif mode == "VOL_DYNAMIC":
                    vol_pct = min(max(atr_val / entry_px, 0.01), 0.08)
                    sl, tp = entry_px * (1.0 - 1.5 * vol_pct), entry_px * (1.0 + 2.5 * vol_pct)
                    if lo_b <= sl:
                        exit_px, exit_bar, exited_early = min(op_b, sl), b, True
                        break
                    if hi_b >= tp:
                        exit_px, exit_bar, exited_early = max(op_b, tp), b, True
                        break
                elif mode == "TRAILING_STOP":
                    # Strictly causal: trailing stop level uses prior_peak before bar b's high
                    trail = prior_peak * 0.95
                    if lo_b <= trail:
                        exit_px, exit_bar, exited_early = min(op_b, trail), b, True
                        break
                elif mode == "MA_EXIT":
                    if math.isfinite(ema20[b]) and cl_b < ema20[b]:
                        exit_px, exit_bar, exited_early = cl_b, b, True
                        break
                elif mode == "SUPPORT_EXIT":
                    if math.isfinite(low10[b]) and cl_b < low10[b]:
                        exit_px, exit_bar, exited_early = cl_b, b, True
                        break
                elif mode == "MOMENTUM_FADE":
                    if math.isfinite(rsi14[b]) and rsi14[b] < 45.0:
                        exit_px, exit_bar, exited_early = cl_b, b, True
                        break
                elif mode == "PARTIAL_TP":
                    tp1 = entry_px * 1.06
                    sl = entry_px * 0.95
                    if not partial_done:
                        if lo_b <= sl:
                            exit_px, exit_bar, exited_early = min(op_b, sl), b, True
                            break
                        if hi_b >= tp1:
                            partial_done = True
                            partial_pnl = 0.5 * (tp1 / entry_px - 1.0)
                    else:
                        # Trailing stop uses strictly causal prior_peak from earlier bars
                        trail = prior_peak * 0.96
                        if lo_b <= trail:
                            exit_px, exit_bar, exited_early = min(op_b, trail), b, True
                            break

                prior_peak = max(prior_peak, hi_b)

            if not exited_early:
                # Exclude incomplete holding periods that have not reached target_end
                if target_end >= n:
                    excluded_incomplete += 1
                    continue
                exit_px = c[target_end]
                exit_bar = target_end

            if mode == "PARTIAL_TP" and partial_done:
                net = partial_pnl + 0.5 * (exit_px / entry_px - 1.0) - fee
            else:
                net = (exit_px / entry_px - 1.0) - fee

            all_trades.append(net)
            if entry_bar > last_exit:
                cohort_trades.append(net)
                last_exit = exit_bar

        return {
            "continuous_n": len(all_trades),
            "continuous_mean": round(float(np.mean(all_trades)), 6) if all_trades else None,
            "continuous_win_rate": round(float(np.mean(np.array(all_trades) > 0)), 4) if all_trades else None,
            "cohort_n": len(cohort_trades),
            "cohort_mean": round(float(np.mean(cohort_trades)), 6) if cohort_trades else None,
            "cohort_win_rate": round(float(np.mean(np.array(cohort_trades) > 0)), 4) if cohort_trades else None,
            "excluded_incomplete": excluded_incomplete,
        }

    horizon_res = {str(hz): _simulate_exit("FIXED_HOLD", hz) for hz in horizons}
    exit_modes = [
        "FIXED_HOLD", "FIXED_SL_TP", "ATR_SL_TP", "VOL_DYNAMIC",
        "TRAILING_STOP", "MA_EXIT", "SUPPORT_EXIT", "MOMENTUM_FADE", "PARTIAL_TP",
    ]
    exit_res = {m: _simulate_exit(m, 10) for m in exit_modes}

    return {"status": "OK", "horizons": horizon_res, "exits": exit_res}


def optimize_weights_shrinkage(
    feature_ic_df: pd.DataFrame,
    base_weights: dict[str, float],
    shrinkage_levels: Sequence[float] = (0.25, 0.50, 0.75),
    min_sessions: int = 30,
    train_ratio: float = 0.7,
) -> dict[str, Any]:
    """Fits IC-proportional weights strictly on train split, shrinks toward base_weights, evaluates OOS."""
    if feature_ic_df is None or feature_ic_df.empty or len(feature_ic_df) < min_sessions:
        return {"status": "INSUFFICIENT_DATA", "n_sessions": 0 if feature_ic_df is None else len(feature_ic_df)}

    cols = [c for c in base_weights if c in feature_ic_df.columns]
    if not cols:
        return {"status": "INSUFFICIENT_DATA", "reason": "no_matching_features"}

    df = feature_ic_df[cols].dropna(how="all")
    if len(df) < min_sessions:
        return {"status": "INSUFFICIENT_DATA", "n_sessions": len(df)}

    split = max(int(len(df) * train_ratio), 15)
    if len(df) - split < 10:
        return {"status": "INSUFFICIENT_DATA", "n_sessions": len(df), "reason": "oos_too_short"}

    train_ic = df.iloc[:split]
    test_ic = df.iloc[split:]

    raw_train = train_ic.mean().clip(lower=0.0)
    if float(raw_train.sum()) <= 1e-12:
        ic_w = pd.Series({c: base_weights[c] for c in cols})
    else:
        ic_w = raw_train / float(raw_train.sum())

    base_s = pd.Series({c: float(base_weights[c]) for c in cols})
    base_s = base_s / float(base_s.sum())

    results: dict[str, Any] = {}
    for s in shrinkage_levels:
        w = (1.0 - s) * ic_w + s * base_s
        w = w / float(w.sum())
        oos_score = float((test_ic.fillna(0.0) @ w).mean())
        base_oos = float((test_ic.fillna(0.0) @ base_s).mean())
        results[f"shrink_{int(s * 100)}"] = {
            "shrinkage": s,
            "weights": {c: round(float(w[c]), 4) for c in cols},
            "train_sessions": len(train_ic),
            "oos_sessions": len(test_ic),
            "ic_evaluation": {
                "oos_mean_ic": round(oos_score, 6),
                "base_oos_mean_ic": round(base_oos, 6),
                "oos_ic_improvement": round(oos_score - base_oos, 6),
                "note": "Yalnızca OOS Spearman IC sıralama iyileşmesidir; gerçekleşen portföy getirisi değildir.",
            },
            "portfolio_performance_status": "SEPARATE_EVALUATION_REQUIRED",
        }

    return {
        "status": "OK",
        "train_sessions": len(train_ic),
        "oos_sessions": len(test_ic),
        "evaluation_scope": "IC_ONLY_SEPARATE_FROM_PORTFOLIO_PNL",
        "candidates": results,
    }
