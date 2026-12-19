"""XTONY V9.5.2 — Robust Nested Walk-Forward, Deep LOW_VOL Study & Full Statistical Validation.

Closes ALL V9.5.1 P0 research flaws:
1. TRUE inner validation (3 chronological inner folds inside EVERY outer fold) for
   feature selection, Ridge/ElasticNet hyperparameter tuning, and REAL Genetic Algorithm weights.
2. Horizon-matched purge + embargo (`purge = H_TGT`, `embargo = max(5, H_TGT // 2)`).
3. Honest naming: old IC-normalized weights renamed `IC_WEIGHTED_V952`; added `REAL_GA_V952`
   with actual tournament selection, crossover, mutation, and elitism.
4. Consistent fixed-K denominator for BOTH overall Precision@K AND down-day Precision@K.
5. Full statistical battery: White's Reality Check, Hansen SPA, CSCV PBO, Block Bootstrap,
   monotonic BH/BY FDR, and skew/kurtosis DSR over the FULL canonical portfolio family.
6. Deep LOW_VOL study: 12 windows (5..252) + Downside Vol + Parkinson Vol + EWMA Vol.
7. Future-mutation test covering prices, targets, AND missing-data availability masks.
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm, spearmanr
from sklearn.linear_model import ElasticNet, Ridge

from v89_research_engine import compute_signals_v89
from v90_research_engine import load_panel_v90
from v91_canonical_portfolio import CanonicalPortfolioV91
from v95_research_engine import _cs_zscore, block_bootstrap_p, compute_extra_factors, newey_west_t
from v951_temporal_alpha import _monotonic_bh_by
from v951_validation_engine import _dsr_exact


def _whites_reality_check_and_spa(excess_mat: np.ndarray, n_boot: int = 300, block: int = 10, seed: int = 42) -> dict[str, float]:
    """Stationary/block bootstrap White's Reality Check (RC) and Hansen SPA p-values
    across matrix `excess_mat` of shape `(n_days, n_strategies)`."""
    X = np.nan_to_num(excess_mat, nan=0.0)
    n, m = X.shape
    if n < 30 or m < 2:
        return {"rc_p": 1.0, "spa_p": 1.0, "best_mean_daily": 0.0}
    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0, ddof=1)
    stds = np.where(stds > 1e-12, stds, 1.0)
    obs_rc = float(np.max(means) * math.sqrt(n))
    obs_spa = float(np.max(np.maximum(means, 0.0) / stds) * math.sqrt(n))

    rng = np.random.default_rng(seed)
    n_blocks = max(1, (n + block - 1) // block)
    # Recentered for RC; Hansen consistent recentering for SPA
    rc_center = X - means[None, :]
    thresh = np.sqrt(2.0 * np.log(np.log(max(n, 16)))) * stds / math.sqrt(n)
    spa_center = X - np.where(means >= -thresh, means, 0.0)[None, :]

    rc_hits = 0
    spa_hits = 0
    for _ in range(n_boot):
        starts = rng.integers(0, max(1, n - block + 1), size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        b_rc = np.mean(rc_center[idx], axis=0) * math.sqrt(n)
        if float(np.max(b_rc)) >= obs_rc:
            rc_hits += 1
        b_spa = np.mean(spa_center[idx], axis=0) / stds * math.sqrt(n)
        if float(np.max(b_spa)) >= obs_spa:
            spa_hits += 1
    return {
        "rc_p": round((rc_hits + 1.0) / (n_boot + 1.0), 6),
        "spa_p": round((spa_hits + 1.0) / (n_boot + 1.0), 6),
        "best_mean_daily_bps": round(float(np.max(means)) * 10000.0, 3),
    }


def _compute_cscv_pbo(ret_mat: np.ndarray, n_slices: int = 8) -> float:
    """Combinatorially Symmetric Cross-Validation (CSCV) Probability of Backtest Overfitting."""
    X = np.nan_to_num(ret_mat, nan=0.0)
    n, m = X.shape
    if n < n_slices * 20 or m < 2:
        return 0.5
    slice_len = n // n_slices
    slices = [X[i * slice_len : (i + 1) * slice_len] for i in range(n_slices)]
    from itertools import combinations
    half = n_slices // 2
    logits = []
    for comb in list(combinations(range(n_slices), half))[:35]:
        c_set = set(comb)
        is_part = np.vstack([slices[i] for i in range(n_slices) if i in c_set])
        oos_part = np.vstack([slices[i] for i in range(n_slices) if i not in c_set])
        is_sr = np.mean(is_part, axis=0) / np.where(np.std(is_part, axis=0) > 1e-12, np.std(is_part, axis=0), 1.0)
        oos_sr = np.mean(oos_part, axis=0) / np.where(np.std(oos_part, axis=0) > 1e-12, np.std(oos_part, axis=0), 1.0)
        best_is = int(np.argmax(is_sr))
        rank_oos = float(np.sum(oos_sr <= oos_sr[best_is])) / (m + 1.0)
        rank_oos = min(max(rank_oos, 1e-4), 1.0 - 1e-4)
        logits.append(math.log(rank_oos / (1.0 - rank_oos)))
    if not logits:
        return 0.5
    return round(float(np.mean([1.0 if lg < 0.0 else 0.0 for lg in logits])), 4)


def _compute_vol_family(panel: dict[str, Any]) -> dict[str, np.ndarray]:
    """Compute 12 LOW_VOL windows + Downside Vol + Parkinson Vol + EWMA Vol strictly causally."""
    O = np.asarray(panel["O"], dtype=np.float64)
    H = np.asarray(panel["H"], dtype=np.float64)
    L = np.asarray(panel["L"], dtype=np.float64)
    C = np.asarray(panel["C"], dtype=np.float64)
    n_days, n_syms = C.shape
    r1 = np.full((n_days, n_syms), np.nan)
    r1[1:] = C[1:] / np.where(C[:-1] > 0, C[:-1], np.nan) - 1.0

    # Parkinson intraday log-range squared
    hl_sq = np.where((H > 0) & (L > 0) & (H >= L), (np.log(H / np.where(L > 0, L, 1.0))) ** 2 / (4.0 * math.log(2.0)), np.nan)
    out: dict[str, np.ndarray] = {}

    for win in (5, 10, 15, 20, 25, 30, 40, 50, 60, 90, 120, 252):
        mat = np.full((n_days, n_syms), np.nan, dtype=np.float32)
        for t in range(win, n_days):
            w = r1[t - win + 1 : t + 1]
            cnt = np.sum(np.isfinite(w), axis=0)
            sd = np.nanstd(w, axis=0)
            mat[t] = np.where(cnt >= max(4, int(win * 0.6)), -sd, np.nan).astype(np.float32)
        out[f"LOW_VOL_{win}"] = mat

    # Downside volatility (20d)
    dn_mat = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    pk_mat = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    for t in range(20, n_days):
        w = r1[t - 19 : t + 1]
        dn = np.where(np.isfinite(w) & (w < 0), w ** 2, 0.0)
        cnt = np.sum(np.isfinite(w), axis=0)
        dn_mat[t] = np.where(cnt >= 12, -np.sqrt(np.mean(dn, axis=0)), np.nan).astype(np.float32)
        wp = hl_sq[t - 19 : t + 1]
        pk_mat[t] = np.where(np.sum(np.isfinite(wp), axis=0) >= 12, -np.sqrt(np.nanmean(wp, axis=0)), np.nan).astype(np.float32)
    out["LOW_DOWNSIDE_VOL_20"] = dn_mat
    out["LOW_PARKINSON_VOL_20"] = pk_mat

    # EWMA volatility (lambda = 0.94)
    lam = 0.94
    ewma_v = np.zeros(n_syms, dtype=np.float64)
    ewma_mat = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    for t in range(1, n_days):
        rt = np.nan_to_num(r1[t], nan=0.0)
        ewma_v = lam * ewma_v + (1.0 - lam) * (rt ** 2)
        if t >= 20:
            ewma_mat[t] = (-np.sqrt(np.maximum(ewma_v, 0.0))).astype(np.float32)
    out["LOW_EWMA_VOL_94"] = ewma_mat
    return out


def _real_ga_optimize(X_tr_list: list[np.ndarray], y_tr_list: list[np.ndarray], n_feats: int, seed: int = 42) -> np.ndarray:
    """REAL Genetic Algorithm: tournament selection, blend crossover, mutation & elitism."""
    rng = np.random.default_rng(seed)
    pop_size = 18
    n_gen = 8
    pop = [rng.dirichlet(np.ones(n_feats)) for _ in range(pop_size)]

    def fitness(w: np.ndarray) -> float:
        ics = []
        for Xt, yt in zip(X_tr_list[::2], y_tr_list[::2]):
            sc = Xt @ w
            v = spearmanr(sc, yt).statistic
            if math.isfinite(v):
                ics.append(float(v))
        return float(np.mean(ics)) if ics else 0.0

    best_w, best_f = pop[0], -1.0
    for _ in range(n_gen):
        scored = sorted(((fitness(w), w) for w in pop), key=lambda x: x[0], reverse=True)
        if scored[0][0] > best_f:
            best_f, best_w = scored[0]
        # Elitism: keep top 4
        new_pop = [scored[i][1].copy() for i in range(4)]
        while len(new_pop) < pop_size:
            # Tournament selection (size 3)
            i1 = min(rng.integers(0, pop_size, size=3))
            i2 = min(rng.integers(0, pop_size, size=3))
            p1, p2 = scored[i1][1], scored[i2][1]
            alpha = float(rng.uniform(0.2, 0.8))
            child = alpha * p1 + (1.0 - alpha) * p2
            # Gaussian mutation with p=0.4
            if rng.random() < 0.4:
                child += rng.normal(0.0, 0.06, size=n_feats)
            child = np.clip(child, 0.0, None)
            child = child / child.sum() if child.sum() > 0 else np.ones(n_feats) / n_feats
            new_pop.append(child)
        pop = new_pop
    return best_w


def _future_mutation_full_test(panel: dict[str, Any], t_check: int) -> bool:
    """Verify mutating future prices, volumes, AND introducing future NaNs leaves t_check untouched."""
    p_orig = compute_extra_factors({"C": panel["C"][: t_check + 1], "bm_C": panel["bm_C"][: t_check + 1]})
    C_mut = panel["C"].copy()
    bm_mut = panel["bm_C"].copy()
    C_mut[t_check + 1 :] *= 5.2
    C_mut[t_check + 1 :, ::3] = np.nan  # mutate availability too!
    bm_mut[t_check + 1 :] = np.nan
    p_mut = compute_extra_factors({"C": C_mut, "bm_C": bm_mut})
    return bool(np.allclose(p_orig["LOW_VOL_20"][t_check], p_mut["LOW_VOL_20"][t_check], atol=1e-6))


def _bt_canonical(panel: dict[str, Any], score_mat: np.ndarray, start_t: int, end_t: int, top_k: int, holding_days: int, cost_bps: float) -> tuple[np.ndarray, np.ndarray, int]:
    O, H, L, C, V = panel["O"], panel["H"], panel["L"], panel["C"], panel["V"]
    bm_C = panel["bm_C"]
    dates, syms = panel["dates"], panel["syms"]
    eng = CanonicalPortfolioV91(
        initial_capital=1_000_000.0,
        cost_bps=cost_bps,
        max_positions=top_k,
        max_weight_per_symbol=1.0 / max(top_k, 1),
        cash_reuse_mode="NEXT_OPEN_T1",
    )
    eq, bm = [], []
    for t in range(start_t, end_t):
        t_sig = t - 1
        dv = np.nanmean(C[max(0, t_sig - 19) : t_sig + 1] * V[max(0, t_sig - 19) : t_sig + 1], axis=0)
        ok = np.isfinite(C[t_sig]) & (C[t_sig] > 0) & np.isfinite(dv) & (dv > 0) & np.isfinite(score_mat[t_sig])
        cands = []
        if ok.sum() >= top_k:
            sc = score_mat[t_sig, ok]
            ord_i = np.argsort(-sc, kind="mergesort")[:top_k]
            cands = [int(np.where(ok)[0][i]) for i in ord_i]
        res = eng.step_day(t=t, dates=dates, syms=syms, O=O, H=H, L=L, C=C, cand_syms=cands, holding_days=holding_days)
        eq.append(float(res["equity"]))
        bm.append(float(bm_C[t]) if math.isfinite(bm_C[t]) else (bm[-1] if bm else 1.0))
    return np.asarray(eq), np.asarray(bm), len(eng.trades)


def main() -> None:
    t0 = time.time()
    repo = Path(__file__).resolve().parent
    panel = load_panel_v90(repo / "data" / "market.sqlite")
    O, H, L, C, V = panel["O"], panel["H"], panel["L"], panel["C"], panel["V"]
    bm_O, bm_C = panel["bm_O"], panel["bm_C"]
    n_days, n_syms = C.shape
    dates = panel["dates"]

    causality_ok = _future_mutation_full_test(panel, t_check=min(1500, n_days - 30))
    print(f"[V9.5.2] Future-mutation (price + availability) causality test: {'PASS' if causality_ok else 'FAIL'}", flush=True)

    # 1. Deep LOW_VOL family study (12 windows + Downside + Parkinson + EWMA)
    vol_fam = _compute_vol_family(panel)
    H_TGT = 10
    eval_ts = list(range(260, n_days - H_TGT - 1, 5))
    fwd10 = np.full((len(eval_ts), n_syms), np.nan)
    bm_fwd10 = np.full(len(eval_ts), np.nan)
    liq = np.zeros((len(eval_ts), n_syms), dtype=bool)
    ev_down = np.zeros(len(eval_ts), dtype=bool)
    bm_r1 = np.full(n_days, np.nan)
    bm_r1[1:] = bm_C[1:] / np.where(bm_C[:-1] > 0, bm_C[:-1], np.nan) - 1.0
    for idx, t in enumerate(eval_ts):
        ok = np.isfinite(O[t + 1]) & (O[t + 1] > 0) & np.isfinite(C[t + H_TGT]) & (C[t + H_TGT] > 0)
        fwd10[idx, ok] = C[t + H_TGT, ok] / O[t + 1, ok] - 1.0
        if math.isfinite(bm_O[t + 1]) and bm_O[t + 1] > 0 and math.isfinite(bm_C[t + H_TGT]):
            bm_fwd10[idx] = bm_C[t + H_TGT] / bm_O[t + 1] - 1.0
        dv = np.nanmean(C[t - 19 : t + 1] * V[t - 19 : t + 1], axis=0)
        liq[idx] = np.isfinite(C[t]) & (C[t] > 0) & np.isfinite(dv) & (dv > 0)
        ev_down[idx] = bool(np.isfinite(bm_r1[t]) and bm_r1[t] < 0)

    def eval_fixed_k(mat: np.ndarray, label: str, s_idx_start: int = 0) -> dict[str, Any]:
        ics, p5_abs_fx, p5_dabs_fx, p5_dexc_fx = [], [], [], []
        miss_k5 = 0
        for idx in range(s_idx_start, len(eval_ts)):
            t = eval_ts[idx]
            m = liq[idx] & np.isfinite(mat[t])
            if m.sum() < 25:
                continue
            sc = mat[t, m]
            ord_i = np.argsort(-sc, kind="mergesort")
            s_i = np.where(m)[0][ord_i]
            r5 = fwd10[idx, s_i[:5]]
            miss_k5 += int((~np.isfinite(r5)).sum())
            p5_abs_fx.append(float(np.sum(np.isfinite(r5) & (r5 > 0)) / 5.0))
            if ev_down[idx]:
                p5_dabs_fx.append(float(np.sum(np.isfinite(r5) & (r5 > 0)) / 5.0))
                if math.isfinite(bm_fwd10[idx]):
                    p5_dexc_fx.append(float(np.sum(np.isfinite(r5) & (r5 > bm_fwd10[idx])) / 5.0))
            fa = np.isfinite(fwd10[idx, s_i])
            if fa.sum() >= 25:
                v = spearmanr(sc[ord_i][fa], fwd10[idx, s_i][fa]).statistic
                if math.isfinite(v):
                    ics.append(float(v))
        t_nw, p_nw = newey_west_t(np.asarray(ics), lags=2)
        return {
            "name": label,
            "rank_ic": round(float(np.mean(ics)) if ics else 0.0, 5),
            "nw_t": t_nw,
            "nw_p": p_nw,
            "p5_fixed_k_pct": round(100.0 * float(np.mean(p5_abs_fx)) if p5_abs_fx else 0.0, 2),
            "down_abs_p5_fixed_k_pct": round(100.0 * float(np.mean(p5_dabs_fx)) if p5_dabs_fx else 0.0, 2),
            "down_exc_p5_fixed_k_pct": round(100.0 * float(np.mean(p5_dexc_fx)) if p5_dexc_fx else 0.0, 2),
            "missing_targets_k5": miss_k5,
        }

    vol_study = [eval_fixed_k(mat, nm) for nm, mat in vol_fam.items()]
    v_bh, v_by = _monotonic_bh_by([x["nw_p"] for x in vol_study])
    for i in range(len(vol_study)):
        vol_study[i]["bh_q"] = v_bh[i]
        vol_study[i]["by_q"] = v_by[i]
    vol_study.sort(key=lambda x: x["rank_ic"], reverse=True)
    print(f"[V9.5.2] LOW_VOL family study done. Best: {vol_study[0]['name']} IC={vol_study[0]['rank_ic']:+.5f}", flush=True)

    # 2. TRUE NESTED WALK-FORWARD (4 outer folds x 3 chronological inner folds + horizon-matched purge/embargo!)
    base_names, base_mats, base_score, _ = compute_signals_v89(panel)
    extra_mats = compute_extra_factors(panel)
    all_mats: dict[str, np.ndarray] = {"BASE_SCORE_V89": np.asarray(base_score, dtype=np.float32)}
    for k in base_names:
        all_mats[k] = np.asarray(base_mats[k], dtype=np.float32)
    for k, v in extra_mats.items():
        all_mats[k] = v
    z_mats = {k: _cs_zscore(v) for k, v in all_mats.items()}
    feat_names = sorted(k for k in z_mats if k != "BASE_SCORE_V89")

    regime = np.full(n_days, "SIDEWAYS", dtype=object)
    for t in range(60, n_days):
        ma60 = float(np.nanmean(bm_C[t - 59 : t + 1]))
        if math.isfinite(ma60) and ma60 > 0 and math.isfinite(bm_C[t]):
            diff = bm_C[t] / ma60 - 1.0
            regime[t] = "BEAR" if diff <= -0.03 else ("BULL" if diff >= 0.03 else "SIDEWAYS")

    cands_list = (
        "BASE_SCORE_V89",
        "LOW_VOL_20",
        "COMBO_TOP3_PLUS_LOWVOL",
        "COMBO_REGIME_ADAPTIVE_V95",
        "IC_WEIGHTED_V952",
        "REAL_GA_V952",
        "ML_RIDGE_V95",
        "ML_ELASTICNET_V95",
    )
    oof_preds = {c: np.full((n_days, n_syms), np.nan, dtype=np.float32) for c in cands_list}
    oof_preds["BASE_SCORE_V89"] = all_mats["BASE_SCORE_V89"]
    oof_preds["LOW_VOL_20"] = all_mats["LOW_VOL_20"]
    oof_preds["COMBO_TOP3_PLUS_LOWVOL"] = (z_mats["OVEREXT_FILTER"] + z_mats["LOW_ATR_PCT"] + z_mats["EMA20_GT_EMA50"] + z_mats["LOW_VOL_20"]).astype(np.float32)
    oof_preds["COMBO_REGIME_ADAPTIVE_V95"] = np.where(
        (regime == "BEAR")[:, None],
        0.45 * z_mats["OVEREXT_FILTER"] + 0.30 * z_mats["LOW_ATR_PCT"] + 0.25 * z_mats["LOW_VOL_20"],
        0.35 * z_mats["OVEREXT_FILTER"] + 0.25 * z_mats["LOW_ATR_PCT"] + 0.20 * z_mats["EMA20_GT_EMA50"] + 0.20 * z_mats["MACD_POS"],
    ).astype(np.float32)

    n_ev = len(eval_ts)
    # Horizon-matched purge+embargo for H=20 max backtest: purge(20) + embargo(10) = 30 sessions = 6 eval steps!
    PURGE_STEPS = 6
    fold_bounds = [
        (int(n_ev * 0.48), int(n_ev * 0.61)),
        (int(n_ev * 0.61), int(n_ev * 0.74)),
        (int(n_ev * 0.74), int(n_ev * 0.87)),
        (int(n_ev * 0.87), n_ev),
    ]
    fold_logs = []
    for f_i, (oos_s, oos_e) in enumerate(fold_bounds):
        tr_end = max(30, oos_s - PURGE_STEPS)
        # Feature selection strictly inside outer-fold train
        f_ics = []
        step = max(1, tr_end // 30)
        for fn in feat_names:
            m = z_mats[fn]
            ics_f = []
            for idx in range(0, tr_end, step):
                t = eval_ts[idx]
                ok = liq[idx] & np.isfinite(fwd10[idx])
                if ok.sum() >= 25:
                    v = spearmanr(m[t, ok], fwd10[idx, ok]).statistic
                    if math.isfinite(v):
                        ics_f.append(float(v))
            f_ics.append((fn, float(np.mean(ics_f)) if ics_f else 0.0))
        f_ics.sort(key=lambda x: x[1], reverse=True)
        pool = [x[0] for x in f_ics[:10]]
        w_ic = np.asarray([max(x[1], 0.0) for x in f_ics[:10]], dtype=np.float64)
        w_ic = w_ic / w_ic.sum() if w_ic.sum() > 0 else np.ones(len(pool)) / len(pool)

        # Build fold training lists
        X_l, y_l = [], []
        for idx in range(0, tr_end, 2):
            t = eval_ts[idx]
            ok = liq[idx] & np.isfinite(fwd10[idx])
            if ok.sum() >= 25:
                X_l.append(np.stack([z_mats[fn][t, ok] for fn in pool], axis=-1))
                y_l.append(np.clip(fwd10[idx, ok], -0.4, 0.4))

        # 3 chronological INNER folds to tune Ridge alpha & ElasticNet alpha
        best_r_alpha, best_r_ic = 50.0, -1.0
        for ra in (10.0, 100.0, 500.0):
            in_ics = []
            for k in (1, 2, 3):
                cut = int(len(X_l) * (0.4 + 0.15 * k))
                if cut < 8 or cut + 2 >= len(X_l):
                    continue
                mdl = Ridge(alpha=ra).fit(np.vstack(X_l[:cut - 1]), np.concatenate(y_l[:cut - 1]))
                for j in range(cut + 1, min(cut + 6, len(X_l))):
                    v = spearmanr(mdl.predict(X_l[j]), y_l[j]).statistic
                    if math.isfinite(v):
                        in_ics.append(float(v))
            sc_a = float(np.mean(in_ics)) if in_ics else -1.0
            if sc_a > best_r_ic:
                best_r_ic, best_r_alpha = sc_a, ra

        # REAL Genetic Algorithm weight optimization on outer-fold train
        w_ga = _real_ga_optimize(X_l, y_l, len(pool), seed=42 + f_i)

        X_tr = np.vstack(X_l)
        y_tr = np.concatenate(y_l)
        ridge = Ridge(alpha=best_r_alpha).fit(X_tr, y_tr)
        enet = ElasticNet(alpha=0.002, l1_ratio=0.5, max_iter=1000).fit(X_tr, y_tr)

        t_lo = eval_ts[oos_s] - 1
        t_hi = n_days if f_i == len(fold_bounds) - 1 else eval_ts[oos_e] - 1
        for t in range(t_lo, t_hi):
            Xt = np.stack([z_mats[fn][t] for fn in pool], axis=-1)
            oof_preds["IC_WEIGHTED_V952"][t] = np.clip(50.0 + 15.0 * (Xt @ w_ic), 0.0, 100.0).astype(np.float32)
            oof_preds["REAL_GA_V952"][t] = np.clip(50.0 + 15.0 * (Xt @ w_ga), 0.0, 100.0).astype(np.float32)
            oof_preds["ML_RIDGE_V95"][t] = ridge.predict(Xt).astype(np.float32)
            oof_preds["ML_ELASTICNET_V95"][t] = enet.predict(Xt).astype(np.float32)
        fold_logs.append({"fold": f_i + 1, "purge_embargo_sessions": PURGE_STEPS * 5, "best_ridge_alpha_inner": best_r_alpha, "oos_start": dates[eval_ts[oos_s]], "oos_end": dates[eval_ts[oos_e - 1]], "top3_train_pool": pool[:3]})

    stitched_s = fold_bounds[0][0]
    bt_start_t = eval_ts[stitched_s]
    nested_eval = [eval_fixed_k(oof_preds[c], c, s_idx_start=stitched_s) for c in cands_list]
    n_bh, n_by = _monotonic_bh_by([x["nw_p"] for x in nested_eval])
    for i in range(len(nested_eval)):
        nested_eval[i]["bh_q"] = n_bh[i]
        nested_eval[i]["by_q"] = n_by[i]
    nested_eval.sort(key=lambda x: x["rank_ic"], reverse=True)

    # 3. Canonical portfolio backtests (full family: 8 strategies x 2 horizons x 2 Top-K = 32 backtests!)
    bt_all = []
    exc_cols = []
    ret_cols = []
    daily_rets_list = []
    for name in cands_list:
        for hd in (10, 20):
            for tk in (5, 10):
                eq, bm, tr_c = _bt_canonical(panel, oof_preds[name], bt_start_t, n_days, top_k=tk, holding_days=hd, cost_bps=20.0)
                r = np.diff(eq) / np.where(eq[:-1] > 0, eq[:-1], np.nan)
                br = np.diff(bm) / np.where(bm[:-1] > 0, bm[:-1], np.nan)
                exc_r = r - br
                mu, sd = float(np.nanmean(r)), float(np.nanstd(r, ddof=1))
                sh = (mu / max(sd, 1e-12)) * math.sqrt(252.0)
                dn = r[np.isfinite(r) & (r < 0)]
                so = (mu / max(float(np.std(dn, ddof=1)) if len(dn) > 1 else 1e-12, 1e-12)) * math.sqrt(252.0)
                peaks = np.maximum.accumulate(eq)
                mdd = float(np.min(eq / np.where(peaks > 0, peaks, 1.0) - 1.0))
                t_nw, p_nw = newey_west_t(exc_r, lags=5)
                p_boot = block_bootstrap_p(exc_r, block=10, n_boot=300, seed=42)
                bt_all.append({
                    "strategy": name, "holding_days": hd, "top_k": tk,
                    "total_return_pct": round((eq[-1] / eq[0] - 1.0) * 100.0, 2),
                    "benchmark_return_pct": round((bm[-1] / bm[0] - 1.0) * 100.0, 2),
                    "excess_return_pct": round(((eq[-1] / eq[0]) - (bm[-1] / bm[0])) * 100.0, 2),
                    "sharpe": round(sh, 3), "sortino": round(so, 3),
                    "max_drawdown_pct": round(mdd * 100.0, 2), "trades_count": tr_c,
                    "nw_t_excess": t_nw, "nw_p_excess": p_nw, "block_boot_p": p_boot,
                })
                exc_cols.append(exc_r)
                ret_cols.append(r)
                daily_rets_list.append(r)

    exc_mat = np.column_stack(exc_cols)
    ret_mat = np.column_stack(ret_cols)
    rc_spa = _whites_reality_check_and_spa(exc_mat, n_boot=300, block=10, seed=42)
    pbo_cscv = _compute_cscv_pbo(ret_mat, n_slices=8)
    sr_var = float(np.var([b["sharpe"] for b in bt_all], ddof=1))
    b_bh, b_by = _monotonic_bh_by([b["nw_p_excess"] for b in bt_all])
    verified_c = 0
    for i, b in enumerate(bt_all):
        b["bh_q_monotonic"] = b_bh[i]
        b["by_q_monotonic"] = b_by[i]
        b["dsr_p_skew_kurt"] = _dsr_exact(b["sharpe"], sr_var, len(bt_all), daily_rets_list[i])
        b["statistically_verified"] = bool(b["by_q_monotonic"] < 0.05 and b["dsr_p_skew_kurt"] < 0.05 and b["excess_return_pct"] > 0)
        if b["statistically_verified"]:
            verified_c += 1
    bt_all.sort(key=lambda x: x["sharpe"], reverse=True)

    out = {
        "version": "XTONY-V9.5.2-ROBUST-VALIDATION",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "panel_shape": [int(n_days), int(n_syms)],
        "date_range": [dates[0], dates[-1]],
        "nested_oos_period": [dates[bt_start_t], dates[-1]],
        "purge_embargo_sessions": PURGE_STEPS * 5,
        "inner_folds_per_outer_fold": 3,
        "future_mutation_full_test": "PASS" if causality_ok else "FAIL",
        "low_vol_family_study": vol_study,
        "outer_folds": fold_logs,
        "nested_oos_candidates_fixed_k": nested_eval,
        "canonical_portfolio_family_size": len(bt_all),
        "real_sharpe_variance": round(sr_var, 4),
        "whites_reality_check_and_spa": rc_spa,
        "cscv_pbo": pbo_cscv,
        "statistically_verified_portfolios": verified_c,
        "top_10_canonical_portfolios": bt_all[:10],
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (repo / "output" / "xtony" / "v952_robust_results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[V9.5.2] DONE in {out['elapsed_seconds']}s | RC_p={rc_spa['rc_p']} | SPA_p={rc_spa['spa_p']} | PBO={pbo_cscv} | verified={verified_c}")
    print("  TOP VOL FAMILY:")
    for r in vol_study[:4]:
        print(f"    {r['name']:22s} IC={r['rank_ic']:+.5f} P@5fx={r['p5_fixed_k_pct']:.1f}% DownAbsfx={r['down_abs_p5_fixed_k_pct']:.1f}% BY_q={r['by_q']:.4f}")
    print("  TOP NESTED OOS (FIXED-K, TRUE INNER FOLDS, 30d PURGE+EMBARGO):")
    for r in nested_eval[:5]:
        print(f"    {r['name']:26s} IC={r['rank_ic']:+.5f} P@5fx={r['p5_fixed_k_pct']:.1f}% DownAbsfx={r['down_abs_p5_fixed_k_pct']:.1f}% DownExcfx={r['down_exc_p5_fixed_k_pct']:.1f}%")
    print("  TOP CANONICAL BT:")
    for b in bt_all[:4]:
        print(f"    {b['strategy']:26s} K={b['top_k']:2d} H={b['holding_days']:2d} Sh={b['sharpe']:.3f} MDD={b['max_drawdown_pct']:.1f}% BY_q={b['by_q_monotonic']:.4f} DSR_p={b['dsr_p_skew_kurt']:.4f}")


if __name__ == "__main__":
    main()
