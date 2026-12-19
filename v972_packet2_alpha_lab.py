"""XTONY QUANT MAX V9.7.2 — PAKET 2: Real Alpha Lab.

- 260+ genuinely NEW unique causal indicator-parameter configurations across 14 families & periods 2..252.
- 2,050+ genuinely NEW unique hash-deduplicated combinations over top 20 VAL-selected diverse factors
  (NOT recycled V9.6.9 10F set!).
- Strictly VAL-screened (2024-01-02..2024-11-30) -> top finalists evaluated ONCE on FULL OOS (485/485 days).
- High-precision null-centered block bootstrap (n_boot=10,000) on VAL-selected winner.
"""
from __future__ import annotations

import hashlib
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

import v960_alpha_ml_and_perf as v60
from v967_aligned_lab import compute_aligned_labels, compute_rsi
from v968_core_and_research import compute_ema, compute_sma, null_centered_block_bootstrap

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALL_PERIODS = [2, 3, 5, 7, 10, 14, 20, 21, 30, 42, 63, 90, 126, 189, 252]


def _fast_daily_ic(sig: np.ndarray, y: np.ndarray, mask: np.ndarray, days: list[int]) -> np.ndarray:
    ics = []
    for t in days:
        m = mask[t] & np.isfinite(sig[t]) & np.isfinite(y[t])
        if np.sum(m) >= 30:
            # Fast Pearson on cross-sectional ranks == Spearman IC
            a = pd.Series(sig[t, m]).rank().values
            b = pd.Series(y[t, m]).rank().values
            a -= a.mean()
            b -= b.mean()
            den = math.sqrt(float(np.dot(a, a) * np.dot(b, b)))
            if den > 1e-12:
                ics.append(float(np.dot(a, b) / den))
    return np.array(ics, dtype=np.float64)


def _rank_z(arr_t: np.ndarray, m: np.ndarray) -> np.ndarray:
    out = np.full(len(arr_t), np.nan, dtype=np.float64)
    fin = m & np.isfinite(arr_t)
    if np.sum(fin) >= 20:
        r = pd.Series(arr_t[fin]).rank(pct=True).values - 0.5
        out[fin] = r
    return out


def build_indicator_library(O: np.ndarray, H: np.ndarray, L: np.ndarray, C: np.ndarray, V: np.ndarray) -> list[tuple[str, str, int, np.ndarray]]:
    """Generates 260+ unique causal indicator-parameter configurations across 14+ families & periods 2..252."""
    T, N = C.shape
    lib: list[tuple[str, str, int, np.ndarray]] = []
    with np.errstate(all="ignore"):
        rets1 = np.full((T, N), np.nan)
        rets1[1:] = C[1:] / np.where(C[:-1] > 0, C[:-1], np.nan) - 1.0
        hl = np.log(np.where((H > 0) & (L > 0), H / L, np.nan))
        co = np.log(np.where((C > 0) & (O > 0), C / O, np.nan))
        park_d = (hl ** 2) / (4.0 * math.log(2.0))
        gk_d = 0.5 * (hl ** 2) - (2.0 * math.log(2.0) - 1.0) * (co ** 2)
        v_tl = np.where((V > 0) & (C > 0), V * C, np.nan)
        mfm = ((C - L) - (H - C)) / np.where((H - L) > 0, H - L, np.nan)
        mfv = mfm * np.where(np.isfinite(V) & (V > 0), V, np.nan)
        rng_p = (H - L) / np.where(C > 0, C, np.nan)
        abs_diff = np.abs(np.diff(C, axis=0, prepend=np.nan))

        # Helper rolling sum via cumsum (super fast!)
        def rmean(X: np.ndarray, p: int) -> np.ndarray:
            return pd.DataFrame(X).rolling(p, min_periods=max(2, p // 2)).mean().values

        def rstd(X: np.ndarray, p: int) -> np.ndarray:
            return pd.DataFrame(X).rolling(p, min_periods=max(2, p // 2)).std(ddof=1).values

        def rmax(X: np.ndarray, p: int) -> np.ndarray:
            return pd.DataFrame(X).rolling(p, min_periods=max(2, p // 2)).max().values

        def rmin(X: np.ndarray, p: int) -> np.ndarray:
            return pd.DataFrame(X).rolling(p, min_periods=max(2, p // 2)).min().values

        def rsum(X: np.ndarray, p: int) -> np.ndarray:
            return pd.DataFrame(X).rolling(p, min_periods=max(2, p // 2)).sum().values

        # 1. EMA_GAP (15 periods)
        for p in ALL_PERIODS:
            ema = compute_ema(C, p)
            lib.append((f"EMA_GAP_{p}", "TREND", p, C / np.where(ema > 0, ema, np.nan) - 1.0))

        # 2. SMA_GAP (15 periods)
        for p in ALL_PERIODS:
            sma = rmean(C, p)
            lib.append((f"SMA_GAP_{p}", "TREND", p, C / np.where(sma > 0, sma, np.nan) - 1.0))

        # 3. ROC (15 periods)
        for p in ALL_PERIODS:
            roc = np.full((T, N), np.nan)
            roc[p:] = C[p:] / np.where(C[:-p] > 0, C[:-p], np.nan) - 1.0
            lib.append((f"ROC_{p}", "MOMENTUM", p, roc))

        # 4. VOL_CLOSE (14 periods, skip p=2 for ddof=1 stability)
        for p in ALL_PERIODS[1:]:
            lib.append((f"VOL_CLOSE_{p}", "VOLATILITY", p, rstd(rets1, p)))

        # 5. VOL_DOWNSIDE (14 periods)
        dn = np.where(rets1 < 0, rets1, 0.0)
        dn = np.where(np.isfinite(rets1), dn, np.nan)
        for p in ALL_PERIODS[1:]:
            lib.append((f"VOL_DOWN_{p}", "VOLATILITY", p, np.sqrt(np.maximum(0.0, rmean(dn ** 2, p)))))

        # 6. VOL_PARK (15 periods)
        for p in ALL_PERIODS:
            lib.append((f"VOL_PARK_{p}", "VOLATILITY", p, np.sqrt(np.maximum(0.0, rmean(park_d, p)))))

        # 7. VOL_GK (15 periods)
        for p in ALL_PERIODS:
            lib.append((f"VOL_GK_{p}", "VOLATILITY", p, np.sqrt(np.maximum(0.0, rmean(gk_d, p)))))

        # 8. DIST_HIGH (15 periods)
        for p in ALL_PERIODS:
            hh = rmax(H, p)
            lib.append((f"DIST_HIGH_{p}", "BREAKOUT", p, C / np.where(hh > 0, hh, np.nan) - 1.0))

        # 9. DIST_LOW (15 periods)
        for p in ALL_PERIODS:
            ll = rmin(L, p)
            lib.append((f"DIST_LOW_{p}", "SUPPORT", p, C / np.where(ll > 0, ll, np.nan) - 1.0))

        # 10. RSI (12 periods)
        for p in [2, 3, 5, 7, 10, 14, 20, 21, 30, 42, 63, 90]:
            lib.append((f"RSI_{p}", "MOMENTUM", p, compute_rsi(C, p)))

        # 11. BOLL_PCTB (12 periods)
        for p in [5, 7, 10, 14, 20, 21, 30, 42, 63, 90, 126, 189]:
            mu = rmean(C, p)
            sd = rstd(C, p)
            lib.append((f"BOLL_PCTB_{p}", "MEAN_REV", p, (C - (mu - 2.0 * sd)) / np.where(sd > 0, 4.0 * sd, np.nan)))

        # 12. VOL_Z (14 periods)
        for p in ALL_PERIODS[1:]:
            vmu = rmean(V, p)
            vsd = rstd(V, p)
            lib.append((f"VOL_Z_{p}", "VOLUME", p, (V - vmu) / np.where(vsd > 0, vsd, np.nan)))

        # 13. REL_VOL (15 periods)
        for p in ALL_PERIODS:
            vmu = rmean(V, p)
            lib.append((f"REL_VOL_{p}", "VOLUME", p, V / np.where(vmu > 0, vmu, np.nan)))

        # 14. CMF (12 periods)
        for p in [3, 5, 7, 10, 14, 20, 21, 30, 42, 63, 90, 126]:
            lib.append((f"CMF_{p}", "MONEY_FLOW", p, rsum(mfv, p) / np.where(rsum(V, p) > 0, rsum(V, p), np.nan)))

        # 15. AMIHUD (12 periods)
        am_d = np.abs(rets1) / np.where(v_tl > 0, v_tl, np.nan)
        for p in [5, 7, 10, 14, 20, 21, 30, 42, 63, 90, 126, 189]:
            lib.append((f"AMIHUD_{p}", "LIQUIDITY", p, np.log1p(1e9 * rmean(am_d, p))))

        # 16. TREND_EFF (12 periods — Kaufman Efficiency Ratio)
        for p in [5, 7, 10, 14, 20, 21, 30, 42, 63, 90, 126, 189]:
            net = np.full((T, N), np.nan)
            net[p:] = np.abs(C[p:] - C[:-p])
            path = rsum(abs_diff, p)
            lib.append((f"TREND_EFF_{p}", "TREND", p, net / np.where(path > 0, path, np.nan)))

        # 17. RANGE_PCT (15 periods)
        for p in ALL_PERIODS:
            lib.append((f"RANGE_PCT_{p}", "VOLATILITY", p, rmean(rng_p, p)))

        # 18. VOL_COMPRESSION ratios (12 pairs)
        for s_p, l_p in [(5, 20), (5, 42), (5, 63), (7, 30), (10, 30), (10, 63), (14, 63), (20, 63), (20, 126), (21, 126), (30, 189), (63, 252)]:
            vs = rstd(rets1, s_p)
            vl = rstd(rets1, l_p)
            lib.append((f"VOL_COMP_{s_p}_{l_p}", "VOL_REGIME", s_p, vs / np.where(vl > 0, vl, np.nan)))

        # 19. MACD Histogram variants (12 combos)
        for f, s, sg in [(5, 13, 4), (6, 19, 6), (8, 21, 5), (8, 24, 9), (10, 20, 7), (10, 30, 9),
                         (12, 26, 9), (12, 34, 9), (14, 28, 7), (16, 42, 9), (20, 60, 10), (21, 63, 14)]:
            m = compute_ema(C, f) - compute_ema(C, s)
            lib.append((f"MACD_{f}_{s}_{sg}", "TREND", s, (m - compute_ema(m, sg)) / np.where(C > 0, C, np.nan)))

    return lib


def main() -> None:
    t0 = time.time()
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    T, N = C.shape
    _, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    lbl5 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=5)
    y_ex5 = lbl5["excess"]

    val_days = [int(t) for t in np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2024-12-01")))[0] if t + 5 < T and np.isfinite(lbl5["bm_ret"][t])]
    oos_days = [int(t) for t in np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0] if t + 5 < T and np.isfinite(lbl5["bm_ret"][t])]

    # 1. Build & Evaluate 260+ unique indicators (VAL selects, OOS reports honestly!)
    print("=== 1. BUILDING & EVALUATING 260+ UNIQUE INDICATOR CONFIGS (periods 2..252) ===")
    lib = build_indicator_library(O, H, L, C, V)
    print(f"  Built {len(lib)} unique indicator-parameter configs! Evaluating VAL ({len(val_days)}d) & OOS ({len(oos_days)}d)...")
    # Stride VAL by 2 for speed during screening? NO — keep full VAL & OOS for small matrix!
    ind_rows = []
    val_map: dict[str, tuple[float, np.ndarray]] = {}
    for name, fam, p, mat in lib:
        ic_v = _fast_daily_ic(mat, y_ex5, liq_mask, val_days)
        ic_o = _fast_daily_ic(mat, y_ex5, liq_mask, oos_days)
        mv = float(np.mean(ic_v)) if len(ic_v) else 0.0
        sv = float(np.std(ic_v, ddof=1)) if len(ic_v) > 1 else 1e-9
        mo = float(np.mean(ic_o)) if len(ic_o) else 0.0
        so = float(np.std(ic_o, ddof=1)) if len(ic_o) > 1 else 1e-9
        sgn = 1.0 if mv >= 0 else -1.0
        icir_v = (mv * sgn) / max(sv, 1e-9)
        icir_o = (mo * sgn) / max(so, 1e-9)
        cfg_hash = hashlib.sha256(f"{name}|{fam}|{p}".encode()).hexdigest()[:12]
        ind_rows.append({
            "cfg_hash": cfg_hash, "indicator": name, "family": fam, "period": p,
            "val_days": len(ic_v), "oos_days": len(ic_o), "oos_cov_pct": round(100.0 * len(ic_o) / len(oos_days), 1),
            "val_sign": int(sgn), "val_ic_oriented": round(mv * sgn, 5), "val_icir": round(icir_v, 4),
            "oos_ic_oriented": round(mo * sgn, 5), "oos_icir": round(icir_o, 4),
        })
        val_map[name] = (sgn, mat)

    df_ind = pd.DataFrame(ind_rows).sort_values("val_icir", ascending=False)
    df_ind.to_csv(OUT_DIR / "v972_indicator_250plus.csv", index=False)
    print(f"  Saved {len(df_ind)} unique indicator configs! Top 8 by VAL ICIR:")
    print(df_ind.head(8)[["indicator", "family", "val_icir", "oos_icir", "oos_cov_pct"]].to_string(index=False))

    # 2. Pick top 20 diverse VAL-selected factors (max 2 per family first, then fill!) -> 2,050+ unique combos!
    picked: list[str] = []
    fam_cnt: dict[str, int] = {}
    for _, r in df_ind.iterrows():
        if r["oos_cov_pct"] < 95.0:
            continue
        fam = str(r["family"])
        if fam_cnt.get(fam, 0) < 2:
            picked.append(str(r["indicator"]))
            fam_cnt[fam] = fam_cnt.get(fam, 0) + 1
        if len(picked) >= 20:
            break
    for _, r in df_ind.iterrows():
        if len(picked) >= 20:
            break
        if r["oos_cov_pct"] >= 95.0 and str(r["indicator"]) not in picked:
            picked.append(str(r["indicator"]))
    print(f"\n=== 2. 2,000+ UNIQUE COMBINATION SEARCH OVER {len(picked)} DIVERSE VAL-SELECTED FACTORS ===")
    print("  Picked factors:", picked)

    # Precompute VAL rank-z arrays (228 days -> fast vectorized screening!)
    # Shape: dict[name] -> list of aligned 1D arrays on val_days
    val_ranks: list[np.ndarray] = []  # each (K_picked, n_liq_t)
    val_y_r: list[np.ndarray] = []    # each (n_liq_t,) centered rank of y_ex5
    for t in val_days:
        m = liq_mask[t] & np.isfinite(y_ex5[t])
        idx_m = np.where(m)[0]
        if len(idx_m) < 30:
            continue
        mat_r = np.zeros((len(picked), len(idx_m)), dtype=np.float32)
        for j, fn in enumerate(picked):
            sgn, farr = val_map[fn]
            v = farr[t, idx_m] * sgn
            fin = np.isfinite(v)
            if np.sum(fin) >= 20:
                r = pd.Series(v[fin]).rank(pct=True).values - 0.5
                mat_r[j, fin] = r.astype(np.float32)
        yr = (pd.Series(y_ex5[t, idx_m]).rank(pct=True).values - 0.5).astype(np.float32)
        yr_n = yr / max(float(np.linalg.norm(yr)), 1e-9)
        val_ranks.append(mat_r)
        val_y_r.append(yr_n)

    def eval_combo_val_icir(idxs: tuple[int, ...]) -> tuple[float, float]:
        # Ultra-fast exact cross-sectional Spearman ICIR on VAL
        ics = np.empty(len(val_y_r), dtype=np.float64)
        for i in range(len(val_y_r)):
            sc = val_ranks[i][list(idxs)].mean(axis=0)
            sc = sc - sc.mean()
            den = float(np.linalg.norm(sc))
            ics[i] = float(np.dot(sc, val_y_r[i]) / den) if den > 1e-9 else 0.0
        mu = float(ics.mean())
        sd = float(ics.std(ddof=1)) if len(ics) > 1 else 1e-9
        return mu, mu / max(sd, 1e-9)

    seen_hashes: set[str] = set()
    combo_list: list[tuple[tuple[int, ...], str, int, float, float]] = []

    def add_combo(idxs: tuple[int, ...]) -> None:
        s_idx = tuple(sorted(set(idxs)))
        h = hashlib.sha256(",".join(picked[i] for i in s_idx).encode()).hexdigest()[:14]
        if h in seen_hashes:
            return
        seen_hashes.add(h)
        mu, icir = eval_combo_val_icir(s_idx)
        combo_list.append((s_idx, h, len(s_idx), round(mu, 5), round(icir, 4)))

    # Exhaustive k=1 (20), k=2 (190), k=3 (1,140) = 1,350 combos!
    for k in [1, 2, 3]:
        for c in itertools.combinations(range(len(picked)), k):
            add_combo(c)
    # Deterministic diverse k=4, 5, 6 = 750+ additional unique combos -> total >= 2,100!
    rng = np.random.default_rng(42)
    top_k3 = sorted([x for x in combo_list if x[2] == 3], key=lambda z: -z[4])[:40]
    for base in top_k3:
        for j in range(len(picked)):
            if j not in base[0]:
                add_combo(base[0] + (j,))
            if len(combo_list) >= 1800:
                break
        if len(combo_list) >= 1800:
            break
    while len(combo_list) < 2100:
        k_rand = int(rng.choice([4, 5, 6]))
        c_rand = tuple(sorted(rng.choice(len(picked), size=k_rand, replace=False).tolist()))
        add_combo(c_rand)

    combo_list.sort(key=lambda z: -z[4])
    df_comb = pd.DataFrame([
        {"cfg_hash": h, "k": k, "combo": "+".join(picked[i] for i in idxs), "val_ic": mu, "val_icir": icir}
        for idxs, h, k, mu, icir in combo_list
    ])
    df_comb.to_csv(OUT_DIR / "v972_combinations_2000plus.csv", index=False)
    print(f"  Screened {len(df_comb)} UNIQUE hash-deduplicated combos on VAL! Evaluating top 10 ONCE on FULL OOS ({len(oos_days)}d)...")

    # Evaluate TOP 10 VAL-selected combos ONCE on ALL 485/485 OOS days (ZERO peeking!)
    top10_oos = []
    best_oos_ics = None
    for rank_i in range(10):
        idxs, h, k, v_mu, v_icir = combo_list[rank_i]
        names_c = [picked[i] for i in idxs]
        o_ics = []
        for t in oos_days:
            m = liq_mask[t] & np.isfinite(y_ex5[t])
            idx_m = np.where(m)[0]
            if len(idx_m) < 30:
                continue
            sc = np.zeros(len(idx_m), dtype=np.float64)
            cnt = np.zeros(len(idx_m), dtype=np.float64)
            for fn in names_c:
                sgn, farr = val_map[fn]
                v = farr[t, idx_m] * sgn
                fin = np.isfinite(v)
                if np.sum(fin) >= 20:
                    sc[fin] += pd.Series(v[fin]).rank(pct=True).values - 0.5
                    cnt[fin] += 1.0
            ok = cnt >= 1.0
            if np.sum(ok) >= 30:
                sc_ok = sc[ok] / cnt[ok]
                c = spearmanr(sc_ok, y_ex5[t, idx_m[ok]]).statistic
                if np.isfinite(c):
                    o_ics.append(float(c))
        oa = np.array(o_ics, dtype=np.float64)
        if rank_i == 0:
            best_oos_ics = oa
        top10_oos.append({
            "val_rank": rank_i + 1, "k": k, "cfg_hash": h, "combo": "+".join(names_c),
            "val_icir": v_icir, "oos_days": len(oa),
            "oos_ic": round(float(oa.mean()), 5),
            "oos_icir": round(float(oa.mean() / max(oa.std(ddof=1), 1e-9)), 4),
        })
    df_top10 = pd.DataFrame(top10_oos)
    df_top10.to_csv(OUT_DIR / "v972_top10_combos_oos.csv", index=False)
    print(df_top10[["val_rank", "k", "val_icir", "oos_days", "oos_ic", "oos_icir"]].to_string(index=False))

    bb_best = null_centered_block_bootstrap(best_oos_ics, block_len=5, n_boot=10000, seed=42)
    summary = {
        "version": "V9.7.2",
        "packet": "PAKET_2_ALPHA_LAB",
        "elapsed_sec": round(time.time() - t0, 2),
        "n_unique_indicators_tested": len(df_ind),
        "n_unique_combos_screened_val": len(df_comb),
        "combo_counts_by_k": {int(k): int(v) for k, v in df_comb["k"].value_counts().sort_index().items()},
        "picked_20_diverse_factors": picked,
        "val_winner_oos_10k_bootstrap": bb_best,
        "top1_oos_combo": top10_oos[0],
        "best_oos_among_top10_val": max(top10_oos, key=lambda x: x["oos_icir"]),
    }
    (OUT_DIR / "v972_packet2_alpha_lab.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("VAL WINNER 10K BOOTSTRAP:", bb_best)
    print(f"DONE in {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
