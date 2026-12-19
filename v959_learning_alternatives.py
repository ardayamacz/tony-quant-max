"""XTONY V9.5.9 — Adaptive Learning Failure Diagnosis & 3 Alternative Testers.

Directly answers Task 4: why did the short-window adaptive learner lose to
fixed CORR_PRUNED_3 (-0.41% mean diff across 20 cutoffs), and test 3 concrete
alternatives strictly causally across the same 20 chronological cutoffs:
1. ADAPTIVE_SHORT_63D      (original 63d IC chasing)
2. ADAPTIVE_LONG_252D      (longer 252d IC lookback to reduce noise)
3. ADAPTIVE_SHRINK_50      (50% shrinkage toward fixed CORR_PRUNED_3 prior)
4. ADAPTIVE_DOWN_ONLY_252D (252d down-market-only IC ranking)
5. FIXED_CORR_PRUNED_3     (non-learning baseline)
"""
from __future__ import annotations

import csv
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from v89_research_engine import compute_signals_v89
from v90_research_engine import load_panel_v90
from v954_pit_alpha_reset import _compute_clean_extra_factors, _cs_zscore_nan_safe
from v955_clean_research import _compute_ewma_vol, _compute_vol_n, _pit_eligible_mask_v955
from v958_execution_engine import load_corporate_actions_from_db, run_causal_execution

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="An input array is constant")


def _mean_ic_window(
    z_mat: np.ndarray,
    O_raw: np.ndarray,
    C_raw: np.ndarray,
    raw_tv: np.ndarray,
    q_ok: np.ndarray,
    bm_r1: np.ndarray,
    cutoff_t: int,
    win_days: int,
    down_only: bool = False,
) -> float:
    ics = []
    start = max(65, cutoff_t - win_days)
    for t in range(start, cutoff_t - 10, 5):
        if down_only and not (np.isfinite(bm_r1[t]) and bm_r1[t] < 0):
            continue
        ok = _pit_eligible_mask_v955(C_raw, raw_tv, q_ok, t, min_adv=5_000_000.0, min_hist=60) & np.isfinite(z_mat[t])
        fwd = C_raw[t + 10] / np.where(O_raw[t + 1] > 0, O_raw[t + 1], np.nan) - 1.0
        ok &= np.isfinite(fwd)
        if ok.sum() < 25:
            continue
        v = spearmanr(z_mat[t, ok], fwd[ok]).statistic
        if math.isfinite(v):
            ics.append(float(v))
    return float(np.mean(ics)) if ics else 0.0


def main() -> None:
    repo = Path(__file__).resolve().parent
    db_path = repo / "data" / "market.sqlite"
    panel = load_panel_v90(db_path)
    O_raw = np.asarray(panel["O_raw"], dtype=np.float64)
    H_raw = np.asarray(panel["H_raw"], dtype=np.float64)
    L_raw = np.asarray(panel["L_raw"], dtype=np.float64)
    C_raw = np.asarray(panel["C_raw"], dtype=np.float64)
    V_raw = np.asarray(panel["V_raw"], dtype=np.float64)
    C_adj = np.asarray(panel["C"], dtype=np.float64)
    raw_tv = np.asarray(panel["raw_turnover"], dtype=np.float64)
    q_ok = np.asarray(panel["quality_ok"], dtype=bool)
    bm_O = np.asarray(panel["bm_O"], dtype=np.float64)
    bm_C = np.asarray(panel["bm_C"], dtype=np.float64)
    dates, syms = panel["dates"], panel["syms"]
    n_days, n_syms = C_raw.shape

    verified_ca, unverified_flags, _ = load_corporate_actions_from_db(db_path, dates, syms)
    _, base_mats, _, _ = compute_signals_v89(panel)
    extra = _compute_clean_extra_factors(panel)

    pool = {
        "LOW_EWMA_VOL_94": _cs_zscore_nan_safe(_compute_ewma_vol(C_adj, 0.94)),
        "LOW_VOL_30": _cs_zscore_nan_safe(_compute_vol_n(C_adj, 30)),
        "LOW_VOL_20": _cs_zscore_nan_safe(extra["LOW_VOL_20"]),
        "LOW_VOL_10": _cs_zscore_nan_safe(_compute_vol_n(C_adj, 10)),
        "OVEREXT_FILTER": _cs_zscore_nan_safe(base_mats["OVEREXT_FILTER"]),
        "LOW_ATR_PCT": _cs_zscore_nan_safe(base_mats["LOW_ATR_PCT"]),
        "EMA20_GT_EMA50": _cs_zscore_nan_safe(base_mats["EMA20_GT_EMA50"]),
        "MACD_POS": _cs_zscore_nan_safe(base_mats["MACD_POS"]),
        "RS_20": _cs_zscore_nan_safe(extra["RS_20"]),
        "MOM_20": _cs_zscore_nan_safe(extra["MOM_20"]),
        "VOL_PRICE_DIV": _cs_zscore_nan_safe(base_mats["VOL_PRICE_DIV"]),
        "CMF_POS": _cs_zscore_nan_safe(base_mats["CMF_POS"]),
    }
    pool_names = list(pool.keys())
    fixed_cp3 = (0.45 * pool["LOW_VOL_20"] + 0.30 * pool["OVEREXT_FILTER"] + 0.25 * pool["EMA20_GT_EMA50"]).astype(np.float32)

    bm_r1 = np.full(n_days, np.nan)
    bm_r1[1:] = bm_C[1:] / np.where(bm_C[:-1] > 0, bm_C[:-1], np.nan) - 1.0

    start_idx = next(i for i, d in enumerate(dates) if d >= "2023-03-01")
    end_limit = n_days - 45
    cutoffs = np.linspace(start_idx, end_limit, 20, dtype=int).tolist()

    rows: list[dict[str, Any]] = []
    agg = {k: [] for k in ("ADAPTIVE_SHORT_63D", "ADAPTIVE_LONG_252D", "ADAPTIVE_SHRINK_50", "ADAPTIVE_DOWN_ONLY_252D", "FIXED_CORR_PRUNED_3")}

    for ci, ct in enumerate(cutoffs, 1):
        oos_end = min(n_days - 1, ct + 42)
        def _pick_top3(win_days: int, down_only: bool) -> np.ndarray:
            sc = [( _mean_ic_window(pool[nm], O_raw, C_raw, raw_tv, q_ok, bm_r1, ct, win_days, down_only), nm) for nm in pool_names]
            sc.sort(key=lambda x: -x[0])
            top3 = [nm for _, nm in sc[:3]]
            return np.mean([np.nan_to_num(pool[nm], nan=0.0) for nm in top3], axis=0).astype(np.float32)

        m_s63 = _pick_top3(63, False)
        m_l252 = _pick_top3(252, False)
        m_sh50 = (0.5 * m_l252 + 0.5 * np.nan_to_num(fixed_cp3, nan=0.0)).astype(np.float32)
        m_dn252 = _pick_top3(252, True)

        mats = {
            "ADAPTIVE_SHORT_63D": m_s63,
            "ADAPTIVE_LONG_252D": m_l252,
            "ADAPTIVE_SHRINK_50": m_sh50,
            "ADAPTIVE_DOWN_ONLY_252D": m_dn252,
            "FIXED_CORR_PRUNED_3": fixed_cp3,
        }
        r_d: dict[str, Any] = {"cutoff_idx": ci, "cutoff_day": dates[ct], "oos_end_day": dates[oos_end]}
        for mname, sm in mats.items():
            res = run_causal_execution(
                dates[: oos_end + 1], syms,
                O_raw[: oos_end + 1], H_raw[: oos_end + 1], L_raw[: oos_end + 1], C_raw[: oos_end + 1],
                V_raw[: oos_end + 1], raw_tv[: oos_end + 1], q_ok[: oos_end + 1], sm[: oos_end + 1],
                ct, top_k=5, holding_days=20, min_adv=5_000_000.0, cost_bps=20.0, slippage_bps=5.0,
                participation_cap=0.05, rebalance_mode="ROLLING", initial_capital=100_000.0,
                corp_actions=verified_ca, unverified_ca_flags=unverified_flags, bm_O=bm_O[: oos_end + 1], bm_C=bm_C[: oos_end + 1],
            )
            r_d[mname] = res["total_return_pct"]
            agg[mname].append(res["total_return_pct"])
        rows.append(r_d)

    with (repo / "V959_LEARNING_ALTERNATIVES.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    base = np.asarray(agg["FIXED_CORR_PRUNED_3"], dtype=np.float64)
    print("=== 20-CUTOFF ADAPTIVE VS FIXED ALTERNATIVES ===")
    for k, vals in agg.items():
        va = np.asarray(vals, dtype=np.float64)
        beats = int(np.sum(va > base))
        diff = float(np.mean(va - base))
        print(f"  {k:24s} mean={np.mean(va):+6.2f}% median={np.median(va):+6.2f}% beats_fixed={beats:2d}/20 mean_diff={diff:+5.2f}%")


if __name__ == "__main__":
    main()
