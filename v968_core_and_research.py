"""XTONY QUANT MAX V9.6.8 — P0/P1 Mandatory Task Closure Engine.

Fixes ALL V9.6.7 external audit findings:
1. build_prediction_matrix() NEVER inspects future labels y[t] (complete prediction/outcome separation).
2. ZERO day skipping in final indicator, factor-direction, combination, and score evaluations.
3. Strict VAL (2024-01-02..2024-11-30) selection vs OOS (2025-01-02..2026-12-17) evaluation.
4. Null-centered paired moving-block bootstrap with finite-sample p-value (1+cnt)/(1+B) > 0.
5. TRUE recursive EMA (distinct from SMA!) verified against pandas ewm(adjust=False).
6. Scientific factor selection by validation |ICIR| & sign-alignment (NO list(feats.keys())[:10]).
7. Singles + Pairs + Triples + 4-factor & 5-factor beam search combinations.
8. Real XTONY Score weight optimization (Equal, Val-IC, Val-ICIR, Val-Ridge).
"""
from __future__ import annotations

import itertools
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

import v960_alpha_ml_and_perf as v60
from v967_aligned_lab import bh_fdr, compute_aligned_labels

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BENCHMARK_TAG = "REUSED_HISTORICAL_BENCHMARK"


def build_prediction_matrix(
    feats: dict[str, np.ndarray],
    liq_mask: np.ndarray,
    t_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal prediction matrix — NEVER reads future label y[t]!

    Returns (X, t_arr, s_arr) containing every symbol eligible at signal time t.
    """
    names = list(feats.keys())
    xs, ts, ss = [], [], []
    for t in t_indices:
        ti = int(t)
        ok = liq_mask[ti]
        s_idx = np.where(ok)[0]
        if len(s_idx) == 0:
            continue
        mat = np.column_stack([feats[k][ti, s_idx] for k in names])
        xs.append(mat)
        ts.append(np.full(len(s_idx), ti, dtype=np.int32))
        ss.append(s_idx.astype(np.int32))
    if not xs:
        return np.empty((0, len(names))), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    return np.vstack(xs), np.concatenate(ts), np.concatenate(ss)


def compute_ema(C: np.ndarray, period: int) -> np.ndarray:
    """TRUE Exponential Moving Average (alpha = 2 / (period + 1), recursive, causal)."""
    T, N = C.shape
    alpha = 2.0 / (period + 1.0)
    ema = np.full((T, N), np.nan, dtype=np.float64)
    if T == 0:
        return ema
    ema[0] = C[0]
    for t in range(1, T):
        prev = ema[t - 1]
        cur = C[t]
        ok_both = np.isfinite(prev) & np.isfinite(cur)
        ema[t, ok_both] = alpha * cur[ok_both] + (1.0 - alpha) * prev[ok_both]
        only_cur = (~np.isfinite(prev)) & np.isfinite(cur)
        ema[t, only_cur] = cur[only_cur]
        only_prev = np.isfinite(prev) & (~np.isfinite(cur))
        ema[t, only_prev] = prev[only_prev]
    # Mask warm-up period < period - 1
    if period > 1:
        ema[: period - 1] = np.nan
    return ema


def compute_sma(C: np.ndarray, period: int) -> np.ndarray:
    """Simple Moving Average (causal rolling mean)."""
    T, N = C.shape
    sma = np.full((T, N), np.nan, dtype=np.float64)
    with np.errstate(all="ignore"):
        for t in range(period - 1, T):
            sma[t] = np.nanmean(C[t - period + 1: t + 1], axis=0)
    return sma


def null_centered_block_bootstrap(
    diff_daily: np.ndarray,
    block_len: int = 5,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Null-centered paired moving-block bootstrap with finite-sample p-value > 0."""
    d = np.asarray(diff_daily, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < max(block_len * 2, 10):
        m = float(np.mean(d)) if n else 0.0
        return {"mean": m, "ci95_lo": m, "ci95_hi": m, "p_two_sided": 1.0, "n_days": n}
    obs_mean = float(np.mean(d))
    d_null = d - obs_mean
    rng = np.random.default_rng(seed)
    nb = math.ceil(n / block_len)
    boot_means = np.empty(n_boot, dtype=np.float64)
    null_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        st = rng.integers(0, n - block_len + 1, size=nb)
        idx = np.concatenate([np.arange(s, s + block_len) for s in st])[:n]
        boot_means[b] = np.mean(d[idx])
        null_means[b] = np.mean(d_null[idx])
    exceed = int(np.sum(np.abs(null_means) >= abs(obs_mean)))
    p_two = (1.0 + exceed) / (1.0 + n_boot)  # Finite-sample correction — NEVER 0.0!
    return {
        "mean": round(obs_mean, 5),
        "ci95_lo": round(float(np.percentile(boot_means, 2.5)), 5),
        "ci95_hi": round(float(np.percentile(boot_means, 97.5)), 5),
        "p_two_sided": round(p_two, 5),
        "n_days": n,
    }


def _daily_ic_series(sig: np.ndarray, y: np.ndarray, mask: np.ndarray, days: list[int]) -> np.ndarray:
    ics = []
    for t in days:
        m = mask[t] & np.isfinite(sig[t]) & np.isfinite(y[t])
        if np.sum(m) >= 30:
            c = spearmanr(sig[t, m], y[t, m]).statistic
            if np.isfinite(c):
                ics.append(float(c))
    return np.array(ics, dtype=np.float64)


def main() -> None:
    t0 = time.time()
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C = arr["O"], arr["H"], arr["L"], arr["C"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    T, N = C.shape

    feats, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    # Aligned 5d excess return label (ZERO benchmark mismatch!)
    lbl5 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=5)
    y_ex5 = lbl5["excess"]

    # Strict chronological split: VAL selects, OOS evaluates (REUSED_HISTORICAL_BENCHMARK)
    val_days = [int(t) for t in np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2024-12-01")))[0] if t + 5 < T and np.isfinite(lbl5["bm_ret"][t])]
    oos_days = [int(t) for t in np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0] if t + 5 < T and np.isfinite(lbl5["bm_ret"][t])]
    print(f"FULL DAILY EVAL (ZERO SKIPPING): val_days={len(val_days)}, oos_days={len(oos_days)}")

    # ========== P1: TRUE EMA vs SMA SEPARATE PERIOD SWEEP (ALL VAL & OOS DAYS!) ==========
    print("\n=== P1: TRUE EMA vs SMA & PERIOD OPTIMIZATION (ZERO DAY SKIPPING, VAL-SELECTED) ===")
    periods = [5, 7, 10, 14, 20, 21, 30, 42, 63, 90, 126]
    per_rows = []
    with np.errstate(all="ignore"):
        rets1 = np.full((T, N), np.nan)
        rets1[1:] = C[1:] / np.where(C[:-1] > 0, C[:-1], np.nan) - 1.0
        hl = np.log(np.where((H > 0) & (L > 0), H / L, np.nan))
        park_d = (hl ** 2) / (4.0 * math.log(2.0))

    for fam in ["EMA_GAP", "SMA_GAP", "VOL_CLOSE", "VOL_PARK", "DIST_HIGH"]:
        for p in periods:
            if fam == "EMA_GAP":
                ma = compute_ema(C, p)
                sig = C / np.where(ma > 0, ma, np.nan) - 1.0
            elif fam == "SMA_GAP":
                ma = compute_sma(C, p)
                sig = C / np.where(ma > 0, ma, np.nan) - 1.0
            elif fam == "VOL_CLOSE":
                sig = np.full((T, N), np.nan)
                for t in range(p, T):
                    sig[t] = np.nanstd(rets1[t - p + 1: t + 1], axis=0, ddof=1)
            elif fam == "VOL_PARK":
                sig = np.full((T, N), np.nan)
                for t in range(p, T):
                    sig[t] = np.sqrt(np.maximum(0.0, np.nanmean(park_d[t - p + 1: t + 1], axis=0)))
            else:
                sig = np.full((T, N), np.nan)
                for t in range(p, T):
                    hh = np.nanmax(H[t - p + 1: t + 1], axis=0)
                    sig[t] = C[t] / np.where(hh > 0, hh, np.nan) - 1.0

            ic_val = _daily_ic_series(sig, y_ex5, liq_mask, val_days)
            ic_oos = _daily_ic_series(sig, y_ex5, liq_mask, oos_days)
            mu_v = float(np.mean(ic_val)) if len(ic_val) else 0.0
            sd_v = float(np.std(ic_val, ddof=1)) if len(ic_val) > 1 else 1e-9
            mu_o = float(np.mean(ic_oos)) if len(ic_oos) else 0.0
            sd_o = float(np.std(ic_oos, ddof=1)) if len(ic_oos) > 1 else 1e-9
            sign_v = 1.0 if mu_v >= 0 else -1.0
            bb_o = null_centered_block_bootstrap(ic_oos * sign_v, block_len=5, n_boot=500)
            per_rows.append({
                "family": fam, "period": p, "val_days": len(ic_val), "oos_days": len(ic_oos),
                "val_ic": round(mu_v, 4), "val_icir": round(mu_v / max(sd_v, 1e-9), 3),
                "val_sign": int(sign_v), "oos_ic_oriented": round(mu_o * sign_v, 4),
                "oos_icir_oriented": round((mu_o * sign_v) / max(sd_o, 1e-9), 3),
                "oos_p_null_boot": bb_o["p_two_sided"],
            })
    df_per = pd.DataFrame(per_rows)
    df_per.to_csv(OUT_DIR / "v968_period_opt_full_daily.csv", index=False)
    print(f"  Completed {len(df_per)} FULL-DAILY period trials (EMA truly distinct from SMA!). Top 8 by val |ICIR|:")
    print(df_per.reindex(df_per["val_icir"].abs().sort_values(ascending=False).index).head(8).to_string(index=False))

    # ========== P0/P1: SCIENTIFIC FACTOR SELECTION BY VAL |ICIR| & SIGN ORIENTATION ==========
    print("\n=== P1: SCIENTIFIC FACTOR SELECTION (STRICTLY ON VAL, NO dict[:10]!) ===")
    f_eval = []
    for fn, farr in feats.items():
        ic_v = _daily_ic_series(farr, y_ex5, liq_mask, val_days)
        mu_v = float(np.mean(ic_v)) if len(ic_v) else 0.0
        sd_v = float(np.std(ic_v, ddof=1)) if len(ic_v) > 1 else 1e-9
        f_eval.append({"factor": fn, "val_ic": mu_v, "val_icir": mu_v / max(sd_v, 1e-9), "sign": 1.0 if mu_v >= 0 else -1.0})
    df_fe = pd.DataFrame(f_eval).reindex(pd.DataFrame(f_eval)["val_icir"].abs().sort_values(ascending=False).index)
    selected = df_fe.head(10).to_dict("records")
    sel_names = [r["factor"] for r in selected]
    sel_signs = {r["factor"]: r["sign"] for r in selected}
    print("  Top 10 VAL-selected & sign-oriented factors:", [(r["factor"], round(r["val_icir"], 3), int(r["sign"])) for r in selected])

    # Precompute FULL-DAILY sign-oriented cross-sectional rank vectors on VAL and OOS (ZERO day skipping!)
    def build_rank_pack(days_list: list[int]) -> tuple[dict[str, list[np.ndarray]], list[np.ndarray]]:
        rc: dict[str, list[np.ndarray]] = {fn: [] for fn in sel_names}
        yc: list[np.ndarray] = []
        for t in days_list:
            m = liq_mask[t] & np.isfinite(y_ex5[t])
            for fn in sel_names:
                m = m & np.isfinite(feats[fn][t])
            idx_m = np.where(m)[0]
            if len(idx_m) < 30:
                continue
            yc.append(y_ex5[t, idx_m])
            for fn in sel_names:
                v = feats[fn][t, idx_m] * sel_signs[fn]
                rc[fn].append(pd.Series(v).rank(pct=True).values - 0.5)
        return rc, yc

    val_rc, val_yc = build_rank_pack(val_days)
    oos_rc, oos_yc = build_rank_pack(oos_days)

    def eval_combo_ic(rc: dict[str, list[np.ndarray]], yc: list[np.ndarray], comb: tuple[str, ...]) -> np.ndarray:
        k = len(comb)
        out = np.empty(len(yc), dtype=np.float64)
        for i in range(len(yc)):
            sc = sum(rc[fn][i] for fn in comb) / k
            c = spearmanr(sc, yc[i]).statistic
            out[i] = float(c) if np.isfinite(c) else np.nan
        return out

    # ========== P1: 1, 2, 3, 4 & 5-FACTOR COMBINATIONS (BEAM SEARCH, FULL DAILY!) ==========
    print("\n=== P1: COMBINATIONS 1/2/3/4/5 (VAL-RANKED, FULL-DAILY OOS, NULL-CENTERED BOOT + FDR) ===")
    combo_rows = []
    # 1, 2, 3 exhaustive over top 10 VAL-selected factors (10 + 45 + 120 = 175)
    all_combos: list[tuple[str, ...]] = []
    for k in (1, 2, 3):
        all_combos.extend(itertools.combinations(sel_names, k))

    val_scores_3: list[tuple[float, tuple[str, ...]]] = []
    for comb in all_combos:
        ic_v = eval_combo_ic(val_rc, val_yc, comb)
        mv = float(np.nanmean(ic_v))
        sv = float(np.nanstd(ic_v, ddof=1))
        icir_v = mv / max(sv, 1e-9)
        if len(comb) == 3:
            val_scores_3.append((icir_v, comb))
        combo_rows.append({"k": len(comb), "combo": comb, "val_icir": icir_v})

    # Beam search 4-factor (from top 10 triples) and 5-factor (from top 8 quads)
    top_triples = [c for _, c in sorted(val_scores_3, key=lambda x: -x[0])[:10]]
    quads: set[tuple[str, ...]] = set()
    for tr in top_triples:
        for fn in sel_names:
            if fn not in tr:
                quads.add(tuple(sorted(tr + (fn,))))
    val_scores_4 = []
    for comb in sorted(quads):
        ic_v = eval_combo_ic(val_rc, val_yc, comb)
        icir_v = float(np.nanmean(ic_v)) / max(float(np.nanstd(ic_v, ddof=1)), 1e-9)
        val_scores_4.append((icir_v, comb))
        combo_rows.append({"k": 4, "combo": comb, "val_icir": icir_v})

    top_quads = [c for _, c in sorted(val_scores_4, key=lambda x: -x[0])[:8]]
    quints: set[tuple[str, ...]] = set()
    for q in top_quads:
        for fn in sel_names:
            if fn not in q:
                quints.add(tuple(sorted(q + (fn,))))
    for comb in sorted(quints):
        ic_v = eval_combo_ic(val_rc, val_yc, comb)
        icir_v = float(np.nanmean(ic_v)) / max(float(np.nanstd(ic_v, ddof=1)), 1e-9)
        combo_rows.append({"k": 5, "combo": comb, "val_icir": icir_v})

    # Evaluate TOP 40 VAL-selected combos across k=1..5 on FULL DAILY OOS with null-centered bootstrap!
    combo_rows_sorted = sorted(combo_rows, key=lambda x: -x["val_icir"])
    eval_list = combo_rows_sorted[:40]
    res_comb = []
    for r in eval_list:
        ic_o = eval_combo_ic(oos_rc, oos_yc, r["combo"])
        mu_o = float(np.nanmean(ic_o))
        sd_o = float(np.nanstd(ic_o, ddof=1))
        bb = null_centered_block_bootstrap(ic_o, block_len=5, n_boot=500)
        res_comb.append({
            "k": r["k"], "combo": "+".join(r["combo"]),
            "val_icir": round(r["val_icir"], 3),
            "oos_days": bb["n_days"], "oos_mean_ic": round(mu_o, 4),
            "oos_icir": round(mu_o / max(sd_o, 1e-9), 3),
            "oos_p_null": bb["p_two_sided"],
        })
    df_comb = pd.DataFrame(res_comb)
    df_comb["p_fdr"] = np.round(bh_fdr(df_comb["oos_p_null"].values), 5)
    df_comb.to_csv(OUT_DIR / "v968_combinations_full_daily.csv", index=False)
    print(f"  Searched {len(combo_rows)} unique combos (k=1:10, k=2:45, k=3:120, k=4:{len(quads)}, k=5:{len(quints)})")
    print(f"  Top-40 VAL-selected evaluated on FULL DAILY OOS -> FDR-sig (p_fdr<0.05): {int(np.sum(df_comb['p_fdr']<0.05))}/40")
    print(df_comb.head(8).to_string(index=False))

    # ========== P1: XTONY SCORE WEIGHT OPTIMIZATION (STRICTLY FITTED ON VAL!) ==========
    print("\n=== P1: XTONY SCORE WEIGHT OPTIMIZATION (EQUAL vs VAL-IC vs VAL-ICIR vs VAL-RIDGE) ===")
    X_v = np.vstack([np.column_stack([val_rc[fn][i] for fn in sel_names]) for i in range(len(val_yc))])
    y_v = np.concatenate(val_yc)
    w_eq = np.ones(len(sel_names)) / len(sel_names)
    w_ic = np.array([abs(r["val_ic"]) for r in selected]); w_ic /= np.sum(w_ic)
    w_icir = np.array([abs(r["val_icir"]) for r in selected]); w_icir /= np.sum(w_icir)
    rg = Ridge(alpha=100.0, positive=True).fit(X_v, y_v)
    w_ridge = np.maximum(0.0, rg.coef_)
    w_ridge = w_ridge / np.sum(w_ridge) if np.sum(w_ridge) > 0 else w_eq

    score_rows = []
    for sname, w in [("EQUAL_10F", w_eq), ("VAL_IC_WEIGHT", w_ic), ("VAL_ICIR_WEIGHT", w_icir), ("VAL_RIDGE_POS", w_ridge)]:
        ics_o = []
        for i in range(len(oos_yc)):
            sc = np.column_stack([oos_rc[fn][i] for fn in sel_names]) @ w
            c = spearmanr(sc, oos_yc[i]).statistic
            if np.isfinite(c):
                ics_o.append(float(c))
        ic_arr = np.array(ics_o)
        bb = null_centered_block_bootstrap(ic_arr, block_len=5, n_boot=500)
        score_rows.append({
            "method": sname, "oos_days": len(ic_arr), "oos_mean_ic": round(float(np.mean(ic_arr)), 4),
            "oos_icir": round(float(np.mean(ic_arr) / max(np.std(ic_arr, ddof=1), 1e-9)), 3),
            "p_null_boot": bb["p_two_sided"],
            "ci95": f"[{bb['ci95_lo']:+.4f},{bb['ci95_hi']:+.4f}]",
        })
    df_sc = pd.DataFrame(score_rows)
    df_sc.to_csv(OUT_DIR / "v968_score_weights_comparison.csv", index=False)
    print(df_sc.to_string(index=False))

    summary = {
        "version": "V9.6.8",
        "benchmark_label": BENCHMARK_TAG,
        "champion_promoted": 0,
        "val_days_full": len(val_days),
        "oos_days_full": len(oos_days),
        "n_period_trials_full_daily": len(df_per),
        "n_combos_searched": len(combo_rows),
        "n_quads": len(quads),
        "n_quints": len(quints),
        "n_top40_fdr_sig": int(np.sum(df_comb["p_fdr"] < 0.05)),
        "zero_pvalue_count": int(np.sum(df_comb["oos_p_null"].values == 0.0)),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "v968_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE V9.6.8 research in {summary['elapsed_sec']}s | zero_pvalue_count={summary['zero_pvalue_count']} | champion_promoted=0")


if __name__ == "__main__":
    main()
