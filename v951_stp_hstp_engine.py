"""XTONY STP/HSTP Research Engine (V9.5.1).

METHODOLOGY TRANSPARENCY (verified from https://sentimentalgo.com/yardim):
- Original Sentiment Algo STP = "Kısa dönemde hissede işlem yapan büyük kurumların maliyetini ölçümleyen gösterge"
- Original Sentiment Algo HSTP = "Uzun dönemde hissede işlem yapan büyük kurumların maliyetini ölçümleyen gösterge"
- The proprietary mathematical formulas & API of Sentiment Algo are NOT publicly disclosed.
- Therefore, ALL indicators here are explicitly named and labeled as INDEPENDENT PROXIES
  (`XTONY_STP_PROXY`, `XTONY_HSTP_PROXY`, etc.), NEVER claiming to be the original Sentiment Algo indicators.
- Clearly separates `price_volume_composite` proxies (OHLCV-derived institutional VWAP cost proxies)
  from `sentiment_only` trends (which remain NaN until sufficient archived sentiment history accrues).
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from v90_research_engine import load_panel_v90


def _rolling_vwap(C: np.ndarray, V: np.ndarray, win: int) -> np.ndarray:
    """Strictly causal rolling volume-weighted average price (institutional cost proxy)."""
    pv = np.where(np.isfinite(C) & np.isfinite(V) & (V > 0), C * V, 0.0)
    vv = np.where(np.isfinite(C) & np.isfinite(V) & (V > 0), V, 0.0)
    cs_pv = np.cumsum(pv, axis=0)
    cs_vv = np.cumsum(vv, axis=0)
    num = cs_pv.copy()
    den = cs_vv.copy()
    if win < C.shape[0]:
        num[win:] = cs_pv[win:] - cs_pv[:-win]
        den[win:] = cs_vv[win:] - cs_vv[:-win]
    out = np.where(den > 0, num / den, np.nan)
    return out.astype(np.float32)


def compute_stp_hstp_proxies(
    panel: dict[str, Any],
    short_win: int = 10,
    long_win: int = 50,
) -> dict[str, np.ndarray]:
    """Compute clearly-labeled independent VWAP-based institutional cost proxies."""
    if short_win >= long_win:
        raise ValueError(f"short_win ({short_win}) must be < long_win ({long_win})")
    C = np.asarray(panel["C"], dtype=np.float64)
    V = np.asarray(panel["V"], dtype=np.float64)
    stp = _rolling_vwap(C, V, short_win)
    hstp = _rolling_vwap(C, V, long_win)
    spread = np.where((hstp > 0) & np.isfinite(stp) & np.isfinite(hstp), stp / hstp - 1.0, np.nan).astype(np.float32)
    price_vs_stp = np.where((stp > 0) & np.isfinite(C), C / stp - 1.0, np.nan).astype(np.float32)
    price_vs_hstp = np.where((hstp > 0) & np.isfinite(C), C / hstp - 1.0, np.nan).astype(np.float32)
    stp_slope = np.zeros_like(stp)
    stp_slope[1:] = np.where((stp[:-1] > 0) & np.isfinite(stp[1:]), stp[1:] / stp[:-1] - 1.0, 0.0)
    hstp_slope = np.zeros_like(hstp)
    hstp_slope[1:] = np.where((hstp[:-1] > 0) & np.isfinite(hstp[1:]), hstp[1:] / hstp[:-1] - 1.0, 0.0)
    stp_accel = np.zeros_like(stp)
    stp_accel[1:] = stp_slope[1:] - stp_slope[:-1]
    crossover = ((spread[1:] > 0) & (np.nan_to_num(spread[:-1], nan=0.0) <= 0)).astype(np.float32)
    cross_mat = np.zeros_like(stp)
    cross_mat[1:] = crossover
    return {
        "XTONY_STP_PROXY": stp,
        "XTONY_HSTP_PROXY": hstp,
        "XTONY_STP_HSTP_SPREAD": spread,
        "XTONY_STP_CROSSOVER": cross_mat,
        "XTONY_STP_SLOPE": stp_slope,
        "XTONY_HSTP_SLOPE": hstp_slope,
        "XTONY_STP_ACCELERATION": stp_accel,
        "XTONY_PRICE_VS_STP_PROXY": price_vs_stp,
        "XTONY_PRICE_VS_HSTP_PROXY": price_vs_hstp,
    }


def run_stp_hstp_optimization(repo: Path) -> dict[str, Any]:
    t0 = time.time()
    panel = load_panel_v90(repo / "data" / "market.sqlite")
    O = np.asarray(panel["O"], dtype=np.float64)
    C = np.asarray(panel["C"], dtype=np.float64)
    V = np.asarray(panel["V"], dtype=np.float64)
    n_days, n_syms = C.shape
    H_TGT = 10
    eval_ts = list(range(220, n_days - H_TGT - 1, 10))
    fwd10 = np.full((len(eval_ts), n_syms), np.nan)
    liq = np.zeros((len(eval_ts), n_syms), dtype=bool)
    for idx, t in enumerate(eval_ts):
        ok = np.isfinite(O[t + 1]) & (O[t + 1] > 0) & np.isfinite(C[t + H_TGT]) & (C[t + H_TGT] > 0)
        fwd10[idx, ok] = C[t + H_TGT, ok] / O[t + 1, ok] - 1.0
        dv = np.nanmean(C[t - 19 : t + 1] * V[t - 19 : t + 1], axis=0)
        liq[idx] = np.isfinite(C[t]) & (C[t] > 0) & np.isfinite(dv) & (dv > 0)

    shorts = (3, 5, 10, 14, 20)
    longs = (30, 50, 60, 90, 120, 200)
    grid_res = []
    for sw in shorts:
        for lw in longs:
            if sw >= lw:
                continue
            px = compute_stp_hstp_proxies(panel, short_win=sw, long_win=lw)
            spread = px["XTONY_STP_HSTP_SPREAD"]
            ics = []
            for idx, t in enumerate(eval_ts):
                m = liq[idx] & np.isfinite(spread[t]) & np.isfinite(fwd10[idx])
                if m.sum() >= 25:
                    v = spearmanr(spread[t, m], fwd10[idx, m]).statistic
                    if math.isfinite(v):
                        ics.append(float(v))
            grid_res.append({
                "short_win": sw,
                "long_win": lw,
                "spread_rank_ic_h10": round(float(np.mean(ics)) if ics else 0.0, 5),
                "n_periods": len(ics),
            })

    grid_res.sort(key=lambda x: x["spread_rank_ic_h10"], reverse=True)
    out = {
        "version": "XTONY-STP-HSTP-PROXY-V9.5.1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "original_formula_verified": False,
        "source_verified": "https://sentimentalgo.com/yardim",
        "original_definition_summary": {
            "STP": "Kısa dönemde hissede işlem yapan büyük kurumların maliyetini ölçümleyen gösterge (proprietary formula).",
            "HSTP": "Uzun dönemde hissede işlem yapan büyük kurumların maliyetini ölçümleyen gösterge (proprietary formula).",
        },
        "proxy_type": "price_volume_composite (rolling VWAP cost proxy — NOT original Sentiment Algo STP/HSTP)",
        "pairs_tested": len(grid_res),
        "top_10_pairs": grid_res[:10],
        "bottom_5_pairs": grid_res[-5:],
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (repo / "output" / "xtony" / "v951_stp_hstp_results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


if __name__ == "__main__":
    r = run_stp_hstp_optimization(Path(__file__).resolve().parent)
    print(f"[STP/HSTP PROXY] DONE in {r['elapsed_seconds']}s | pairs={r['pairs_tested']}")
    print("  Top 3:", r["top_10_pairs"][:3])
