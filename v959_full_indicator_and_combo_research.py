"""XTONY V9.5.9 — Leak-Free 78-Indicator Research & 5-Method Optimization (TRAIN -> OOS).

Fixes V9.5.9 Tasks 1, 2 & 4:
1. STRICT TRAIN/OOS split:
   - TRAIN: 2022-11-01 .. 2024-12-31 (ALL indicator selection, weighting & optimization)
   - OOS:   2025-01-01 .. end        (frozen winners evaluated ONCE, never used for selection)
2. EXACT SAME-INTERVAL benchmark return:
   - Stock: O_raw[t+1] -> C_raw[t+H]
   - BM:    bm_O[t+1]  -> bm_C[t+H]
3. FULL 78-INDICATOR CATALOG:
   51 V89 base + 3 V954 extras + 5 vol windows + 1 RSI14 + 9 STP/HSTP VWAP proxies
   + 5 V95 downside/residual alpha + 4 extra OHLCV indicators = 78 total.
4. ALL 5 OPTIMIZATION METHODS run strictly on TRAIN (2,500+ unique evaluations):
   - Random Search
   - Genetic Algorithm (GA)
   - Bayesian / TPE (pure NumPy/SciPy KDE Parzen estimator)
   - Beam Search
   - Successive Halving
5. Corporate actions loaded from market.sqlite (verified applied, 131 unverified flagged).
6. Primary objective: down-market positive divergence & continuation.
"""
from __future__ import annotations

import csv
import json
import math
import random
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from v89_research_engine import compute_signals_v89
from v90_research_engine import load_panel_v90
from v95_research_engine import compute_extra_factors, newey_west_t
from v951_stp_hstp_engine import compute_stp_hstp_proxies
from v951_temporal_alpha import _monotonic_bh_by
from v951_validation_engine import _dsr_exact
from v952_robust_research import _compute_cscv_pbo, _whites_reality_check_and_spa
from v954_pit_alpha_reset import _compute_clean_extra_factors, _cs_zscore_nan_safe
from v955_clean_research import _compute_ewma_vol, _compute_vol_n, _pit_eligible_mask_v955
from v956_rsi_and_forensic_research import _compute_rsi_period
from v958_execution_engine import load_corporate_actions_from_db, run_causal_execution

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="An input array is constant")


def build_78_indicators(panel: dict[str, Any]) -> dict[str, tuple[str, np.ndarray]]:
    """Build all 78 strictly causal (<= t) indicators from panel."""
    C_raw = np.asarray(panel["C_raw"], dtype=np.float64)
    H_raw = np.asarray(panel["H_raw"], dtype=np.float64)
    L_raw = np.asarray(panel["L_raw"], dtype=np.float64)
    C_adj = np.asarray(panel["C"], dtype=np.float64)
    n_days, n_syms = C_raw.shape

    base_names, base_mats, _, _ = compute_signals_v89(panel)
    extra = _compute_clean_extra_factors(panel)
    stp_map = compute_stp_hstp_proxies(panel, short_win=10, long_win=50)
    v95_extra = compute_extra_factors(panel)

    all_inds: dict[str, tuple[str, np.ndarray]] = {}
    # 1. 51 V89 base indicators
    for k in base_names:
        all_inds[k] = ("V89_BASE", np.asarray(base_mats[k], dtype=np.float32))
    # 2. 3 V954 clean extras
    for k, v in extra.items():
        all_inds[k] = ("V954_EXTRA", np.asarray(v, dtype=np.float32))
    # 3. 5 vol family
    for w in (10, 15, 25, 30):
        all_inds[f"LOW_VOL_{w}"] = ("VOL_FAMILY", np.asarray(_compute_vol_n(C_adj, w), dtype=np.float32))
    all_inds["LOW_EWMA_VOL_94"] = ("VOL_FAMILY", np.asarray(_compute_ewma_vol(C_adj, 0.94), dtype=np.float32))
    # 4. 1 RSI14 raw
    all_inds["RSI_14_RAW"] = ("OSC_FAMILY", np.asarray(_compute_rsi_period(C_raw, 14), dtype=np.float32))
    # 5. 9 STP/HSTP VWAP institutional cost proxies
    for k, v in stp_map.items():
        all_inds[k] = ("STP_HSTP_PROXY", np.asarray(v, dtype=np.float32))
    # 6. 5 V95 downside/residual alpha factors
    for k, v in v95_extra.items():
        all_inds[f"V95_{k.upper()}"] = ("V95_DOWNSIDE", np.asarray(v, dtype=np.float32))
    # 7. 4 additional classic OHLCV indicators to complete 78
    all_inds["RSI_7_RAW"] = ("OSC_FAMILY", np.asarray(_compute_rsi_period(C_raw, 7), dtype=np.float32))
    all_inds["RSI_21_RAW"] = ("OSC_FAMILY", np.asarray(_compute_rsi_period(C_raw, 21), dtype=np.float32))
    # ATR_14_INV (strictly <= t)
    tr = np.full((n_days, n_syms), np.nan, dtype=np.float64)
    tr[0] = H_raw[0] - L_raw[0]
    prev_c = C_raw[:-1]
    tr[1:] = np.fmax(H_raw[1:] - L_raw[1:], np.fmax(np.abs(H_raw[1:] - prev_c), np.abs(L_raw[1:] - prev_c)))
    atr14_inv = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    for t in range(14, n_days):
        a = np.nanmean(tr[t - 13 : t + 1], axis=0)
        atr14_inv[t] = -a / np.where(C_raw[t] > 0, C_raw[t], np.nan)
    all_inds["ATR_14_INV"] = ("VOL_FAMILY", atr14_inv)
    # RET_60_POS (strictly <= t)
    ret60 = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    ret60[60:] = (C_adj[60:] / np.where(C_adj[:-60] > 0, C_adj[:-60], np.nan) - 1.0).astype(np.float32)
    all_inds["RET_60_POS"] = ("MOM_FAMILY", ret60)

    return all_inds


def _eval_indicator_executable(
    mat: np.ndarray,
    O_raw: np.ndarray,
    C_raw: np.ndarray,
    raw_tv: np.ndarray,
    q_ok: np.ndarray,
    bm_O: np.ndarray,
    bm_C: np.ndarray,
    eval_ts: list[int],
    horizon: int = 10,
    min_adv: float = 5_000_000.0,
) -> dict[str, Any]:
    """Strictly executable evaluation: stock O_raw[t+1]->C_raw[t+H] vs BM bm_O[t+1]->bm_C[t+H]."""
    ics, p5, p10, d_abs, d_exc = [], [], [], [], []
    n_days = C_raw.shape[0]
    bm_r1 = np.full(n_days, np.nan)
    bm_r1[1:] = bm_C[1:] / np.where(bm_C[:-1] > 0, bm_C[:-1], np.nan) - 1.0

    for t in eval_ts:
        if t + horizon >= n_days or t + 1 >= n_days:
            continue
        ok = _pit_eligible_mask_v955(C_raw, raw_tv, q_ok, t, min_adv=min_adv, min_hist=60) & np.isfinite(mat[t])
        if ok.sum() < 25:
            continue
        idx_ok = np.where(ok)[0]
        sc = mat[t, idx_ok]
        ord_i = np.argsort(-sc, kind="mergesort")
        s_i = idx_ok[ord_i]
        fwd = C_raw[t + horizon, s_i] / np.where(O_raw[t + 1, s_i] > 0, O_raw[t + 1, s_i], np.nan) - 1.0
        for k, lst in ((5, p5), (10, p10)):
            rk = fwd[:k]
            lst.append(float(np.sum(np.isfinite(rk) & (rk > 0)) / k))
        # EXACT SAME-INTERVAL BENCHMARK: bm_O[t+1] -> bm_C[t+horizon]
        bo = float(bm_O[t + 1]) if math.isfinite(float(bm_O[t + 1])) and float(bm_O[t + 1]) > 0 else float(bm_C[t])
        bc = float(bm_C[t + horizon])
        if np.isfinite(bm_r1[t]) and bm_r1[t] < 0 and bo > 0 and math.isfinite(bc):
            r5 = fwd[:5]
            d_abs.append(float(np.sum(np.isfinite(r5) & (r5 > 0)) / 5.0))
            bf = bc / bo - 1.0
            d_exc.append(float(np.sum(np.isfinite(r5) & (r5 > bf)) / 5.0))
        fa = np.isfinite(fwd)
        if fa.sum() >= 25:
            v = spearmanr(sc[ord_i][fa], fwd[fa]).statistic
            if math.isfinite(v):
                ics.append(float(v))
    t_nw, p_nw = newey_west_t(np.asarray(ics), lags=2)
    return {
        "n_obs": len(ics),
        "rank_ic": round(float(np.mean(ics)) if ics else 0.0, 5),
        "nw_t": round(float(t_nw), 3),
        "nw_p": round(float(p_nw), 5),
        "p5_pct": round(100.0 * float(np.mean(p5)) if p5 else 0.0, 2),
        "p10_pct": round(100.0 * float(np.mean(p10)) if p10 else 0.0, 2),
        "down_abs_p5_pct": round(100.0 * float(np.mean(d_abs)) if d_abs else 0.0, 2),
        "down_exc_p5_pct": round(100.0 * float(np.mean(d_exc)) if d_exc else 0.0, 2),
    }


def select_train_only_top_factors(
    ind_rows_train: list[dict[str, Any]],
    top_k: int = 16,
) -> list[str]:
    """Select top-K factors strictly by down-market-aware TRAIN score."""
    scored = []
    for r in ind_rows_train:
        if r.get("status") != "COMPUTED" or r.get("n_obs", 0) < 15:
            continue
        # Primary criterion: down-market positive divergence + Rank IC + P@5
        s = (
            0.40 * (r["down_exc_p5_pct"] / 100.0)
            + 0.25 * (r["down_abs_p5_pct"] / 100.0)
            + 0.20 * r["rank_ic"] * 5.0
            + 0.15 * (r["p5_pct"] / 100.0)
        )
        scored.append((s, r["indicator"]))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [nm for _, nm in scored[:top_k]]


class _FastTrainEvaluator:
    """Fast vectorized TRAIN-only evaluator matching O_raw[t+1]->C_raw[t+H] vs bm_O[t+1]->bm_C[t+H]."""

    def __init__(
        self,
        z_bank: dict[str, np.ndarray],
        cand_names: list[str],
        O_raw: np.ndarray,
        C_raw: np.ndarray,
        raw_tv: np.ndarray,
        q_ok: np.ndarray,
        bm_O: np.ndarray,
        bm_C: np.ndarray,
        train_ts: list[int],
        max_train_end_t: int,
        horizon: int = 10,
        top_k: int = 5,
    ) -> None:
        self.cand_names = cand_names
        self.n_f = len(cand_names)
        self.horizon = horizon
        self.top_k = top_k
        self.slices_z: list[np.ndarray] = []   # (n_elig, n_f)
        self.slices_fwd: list[np.ndarray] = [] # (n_elig,)
        self.slices_bm: list[float] = []
        self.slices_is_down: list[bool] = []
        self.seen_evals = 0

        bm_r1 = np.full(len(bm_C), np.nan)
        bm_r1[1:] = bm_C[1:] / np.where(bm_C[:-1] > 0, bm_C[:-1], np.nan) - 1.0

        for t in train_ts:
            if t + horizon > max_train_end_t or t + 1 >= len(bm_C):
                continue
            ok = _pit_eligible_mask_v955(C_raw, raw_tv, q_ok, t, min_adv=5_000_000.0, min_hist=60)
            fwd = C_raw[t + horizon] / np.where(O_raw[t + 1] > 0, O_raw[t + 1], np.nan) - 1.0
            ok &= np.isfinite(fwd)
            if ok.sum() < 25:
                continue
            idx = np.where(ok)[0]
            Z = np.column_stack([np.nan_to_num(z_bank[nm][t, idx], nan=0.0) for nm in cand_names]).astype(np.float32)
            bo = float(bm_O[t + 1]) if math.isfinite(float(bm_O[t + 1])) and float(bm_O[t + 1]) > 0 else float(bm_C[t])
            bc = float(bm_C[t + horizon])
            bf = (bc / bo - 1.0) if (bo > 0 and math.isfinite(bc)) else 0.0
            self.slices_z.append(Z)
            self.slices_fwd.append(fwd[idx].astype(np.float32))
            self.slices_bm.append(bf)
            self.slices_is_down.append(bool(np.isfinite(bm_r1[t]) and bm_r1[t] < 0))

    def score_weights(self, w: np.ndarray, subset_idxs: list[int] | None = None) -> dict[str, float]:
        self.seen_evals += 1
        w = np.asarray(w, dtype=np.float32)
        if np.sum(np.abs(w)) < 1e-8:
            return {"obj": -999.0, "down_exc": 0.0, "down_abs": 0.0, "cont_rate": 0.0, "sharpe": -10.0, "mean_exc": -1.0}
        idxs = subset_idxs if subset_idxs is not None else range(len(self.slices_z))
        excs, rets, d_exc, d_abs = [], [], [], []
        k = self.top_k
        for i in idxs:
            sc = self.slices_z[i] @ w
            top_i = np.argpartition(-sc, k)[:k]
            r = float(np.mean(self.slices_fwd[i][top_i])) - 0.005 # ~50 bps round-trip cost
            bm = self.slices_bm[i]
            e = r - bm
            rets.append(r)
            excs.append(e)
            if self.slices_is_down[i]:
                d_abs.append(1.0 if r > 0 else 0.0)
                d_exc.append(1.0 if e > 0 else 0.0)
        ra = np.asarray(rets, dtype=np.float64)
        ea = np.asarray(excs, dtype=np.float64)
        sh = float(np.mean(ea) / max(np.std(ea, ddof=1), 1e-6)) * math.sqrt(252.0 / self.horizon) if len(ea) > 2 else 0.0
        de = float(np.mean(d_exc)) if d_exc else 0.0
        da = float(np.mean(d_abs)) if d_abs else 0.0
        cont = float(np.mean(ra > 0)) if len(ra) else 0.0
        # Primary criterion: down-market positive divergence + continuation + risk-adjusted excess
        obj = 0.35 * de + 0.20 * da + 0.20 * cont + 0.25 * (max(-3.0, min(5.0, sh)) / 5.0)
        return {
            "obj": float(obj),
            "down_exc": round(de * 100.0, 2),
            "down_abs": round(da * 100.0, 2),
            "cont_rate": round(cont * 100.0, 2),
            "sharpe": round(sh, 3),
            "mean_exc": round(float(np.mean(ea)) * 100.0, 3),
        }


def _normalize_sparse(w: np.ndarray) -> np.ndarray:
    s = float(np.sum(np.abs(w)))
    return (w / s) if s > 1e-8 else w


def _weights_to_desc(w: np.ndarray, names: list[str]) -> str:
    nz = [(names[i], float(w[i])) for i in range(len(w)) if abs(w[i]) > 1e-4]
    nz.sort(key=lambda x: -abs(x[1]))
    return "+".join(f"{n}:{v:.2f}" for n, v in nz)


def run_5_optimizers_train_only(
    ev: _FastTrainEvaluator,
    rng_seed: int = 2026,
) -> tuple[dict[str, tuple[np.ndarray, dict[str, float]]], list[dict[str, Any]], int]:
    """Run Random Search, GA, Bayesian/TPE, Beam Search & Successive Halving strictly on TRAIN."""
    rng = random.Random(rng_seed)
    np_rng = np.random.default_rng(rng_seed)
    n_f = ev.n_f
    names = ev.cand_names
    log_rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    method_best: dict[str, tuple[np.ndarray, dict[str, float]]] = {}

    def _reg(method: str, w: np.ndarray, m: dict[str, float]) -> None:
        key = _weights_to_desc(w, names)
        if key not in seen_keys:
            seen_keys.add(key)
        if method not in method_best or m["obj"] > method_best[method][1]["obj"]:
            method_best[method] = (w.copy(), m)

    def _rand_vec() -> np.ndarray:
        k = rng.choice([2, 3, 4, 5])
        idxs = rng.sample(range(n_f), k)
        w = np.zeros(n_f, dtype=np.float32)
        for i in idxs:
            w[i] = rng.uniform(0.2, 1.0)
        return _normalize_sparse(w)

    # 1. RANDOM SEARCH (1,500 trials)
    for _ in range(1500):
        w = _rand_vec()
        m = ev.score_weights(w)
        _reg("RANDOM_SEARCH", w, m)
    bw, bm = method_best["RANDOM_SEARCH"]
    log_rows.append({"method": "RANDOM_SEARCH", "trials": 1500, "train_obj": round(bm["obj"], 4), **bm, "weights": _weights_to_desc(bw, names)})

    # 2. GENETIC ALGORITHM (pop=40 x 12 gens = 480 trials)
    pop = [_rand_vec() for _ in range(40)]
    ga_trials = 0
    for _gen in range(12):
        scored = []
        for w in pop:
            m = ev.score_weights(w)
            ga_trials += 1
            _reg("GENETIC_ALGO", w, m)
            scored.append((m["obj"], w))
        scored.sort(key=lambda x: -x[0])
        elites = [w for _, w in scored[:10]]
        new_pop = elites[:]
        while len(new_pop) < 40:
            p1, p2 = rng.choice(elites), rng.choice(scored[:20])[1]
            mask = np_rng.random(n_f) < 0.5
            child = np.where(mask, p1, p2).astype(np.float32)
            if rng.random() < 0.4:
                mi = rng.randrange(n_f)
                child[mi] = max(0.0, float(child[mi] + np_rng.normal(0.0, 0.25)))
            child = _normalize_sparse(child)
            if np.sum(np.abs(child)) > 0:
                new_pop.append(child)
            else:
                new_pop.append(_rand_vec())
        pop = new_pop
    bw, bm = method_best["GENETIC_ALGO"]
    log_rows.append({"method": "GENETIC_ALGO", "trials": ga_trials, "train_obj": round(bm["obj"], 4), **bm, "weights": _weights_to_desc(bw, names)})

    # 3. BAYESIAN / TPE (pure NumPy Gaussian-KDE Parzen estimator, 300 trials)
    tpe_hist: list[tuple[float, np.ndarray]] = []
    for _ in range(60):
        w = _rand_vec()
        m = ev.score_weights(w)
        _reg("BAYESIAN_TPE", w, m)
        tpe_hist.append((m["obj"], w))
    for _ in range(240):
        tpe_hist.sort(key=lambda x: -x[0])
        cut = max(8, int(len(tpe_hist) * 0.25))
        good_X = np.vstack([w for _, w in tpe_hist[:cut]])
        bad_X = np.vstack([w for _, w in tpe_hist[cut:]])
        mu_g = np.mean(good_X, axis=0)
        sd_g = np.std(good_X, axis=0) + 0.05
        # Sample 24 candidates from good density l(x), pick max l(x)/g(x)
        best_c, best_ei = None, -1e9
        for _sc in range(24):
            cand = np.clip(np_rng.normal(mu_g, sd_g), 0.0, 2.0).astype(np.float32)
            # Sparsify to top-5
            if np.sum(cand > 0) > 5:
                thr = np.sort(cand)[-5]
                cand[cand < thr] = 0.0
            cand = _normalize_sparse(cand)
            dg = np.mean(np.sum((good_X - cand) ** 2, axis=1))
            db = np.mean(np.sum((bad_X - cand) ** 2, axis=1))
            ei = math.exp(-dg * 4.0) / max(math.exp(-db * 4.0), 1e-6)
            if ei > best_ei:
                best_ei = ei
                best_c = cand
        w = best_c if best_c is not None else _rand_vec()
        m = ev.score_weights(w)
        _reg("BAYESIAN_TPE", w, m)
        tpe_hist.append((m["obj"], w))
    bw, bm = method_best["BAYESIAN_TPE"]
    log_rows.append({"method": "BAYESIAN_TPE", "trials": 300, "train_obj": round(bm["obj"], 4), **bm, "weights": _weights_to_desc(bw, names)})

    # 4. BEAM SEARCH (width=10, depth 1..4)
    beam_trials = 0
    beam: list[tuple[float, tuple[int, ...]]] = []
    for i in range(n_f):
        w = np.zeros(n_f, dtype=np.float32)
        w[i] = 1.0
        m = ev.score_weights(w)
        beam_trials += 1
        _reg("BEAM_SEARCH", w, m)
        beam.append((m["obj"], (i,)))
    beam.sort(key=lambda x: -x[0])
    beam = beam[:10]
    for _depth in range(2, 5):
        next_cands: dict[tuple[int, ...], float] = {}
        for _, comb in beam:
            for j in range(n_f):
                if j in comb:
                    continue
                nc = tuple(sorted(comb + (j,)))
                if nc in next_cands:
                    continue
                w = np.zeros(n_f, dtype=np.float32)
                for idx in nc:
                    w[idx] = 1.0 / len(nc)
                m = ev.score_weights(w)
                beam_trials += 1
                _reg("BEAM_SEARCH", w, m)
                next_cands[nc] = m["obj"]
        top_nc = sorted(next_cands.items(), key=lambda x: -x[1])[:10]
        beam = [(sc, nc) for nc, sc in top_nc]
    bw, bm = method_best["BEAM_SEARCH"]
    log_rows.append({"method": "BEAM_SEARCH", "trials": beam_trials, "train_obj": round(bm["obj"], 4), **bm, "weights": _weights_to_desc(bw, names)})

    # 5. SUCCESSIVE HALVING (256 -> 64 -> 16 -> 4 across growing TRAIN subsets)
    n_sl = len(ev.slices_z)
    sh_cands = [_rand_vec() for _ in range(256)]
    sh_trials = 0
    for frac in (0.25, 0.50, 0.75, 1.0):
        sub_n = max(6, int(n_sl * frac))
        sub_idx = list(range(n_sl - sub_n, n_sl))
        scored = []
        for w in sh_cands:
            m = ev.score_weights(w, subset_idxs=sub_idx)
            sh_trials += 1
            if frac == 1.0:
                _reg("SUCCESSIVE_HALVING", w, m)
            scored.append((m["obj"], w))
        scored.sort(key=lambda x: -x[0])
        next_k = max(1, len(sh_cands) // 4)
        sh_cands = [w for _, w in scored[:next_k]]
    bw, bm = method_best["SUCCESSIVE_HALVING"]
    log_rows.append({"method": "SUCCESSIVE_HALVING", "trials": sh_trials, "train_obj": round(bm["obj"], 4), **bm, "weights": _weights_to_desc(bw, names)})

    return method_best, log_rows, len(seen_keys)


def main() -> None:
    t0 = time.time()
    repo = Path(__file__).resolve().parent
    db_path = repo / "data" / "market.sqlite"

    panel = load_panel_v90(db_path)
    O_raw = np.asarray(panel["O_raw"], dtype=np.float64)
    H_raw = np.asarray(panel["H_raw"], dtype=np.float64)
    L_raw = np.asarray(panel["L_raw"], dtype=np.float64)
    C_raw = np.asarray(panel["C_raw"], dtype=np.float64)
    V_raw = np.asarray(panel["V_raw"], dtype=np.float64)
    raw_tv = np.asarray(panel["raw_turnover"], dtype=np.float64)
    q_ok = np.asarray(panel["quality_ok"], dtype=bool)
    bm_O = np.asarray(panel["bm_O"], dtype=np.float64)
    bm_C = np.asarray(panel["bm_C"], dtype=np.float64)
    dates, syms = panel["dates"], panel["syms"]
    n_days, n_syms = C_raw.shape

    verified_ca, unverified_flags, ca_sum = load_corporate_actions_from_db(db_path, dates, syms)
    print(f"[CA_DB] {ca_sum}")

    all_inds = build_78_indicators(panel)
    print(f"[INDICATORS] built={len(all_inds)} / 78 target")

    train_start_t = next(i for i, d in enumerate(dates) if d >= "2022-11-01")
    train_end_t = max(i for i, d in enumerate(dates) if d <= "2024-12-31")
    oos_start_t = next(i for i, d in enumerate(dates) if d >= "2025-01-01")
    print(f"[SPLIT] TRAIN={dates[train_start_t]}..{dates[train_end_t]} ({train_end_t-train_start_t+1}d) | OOS={dates[oos_start_t]}..{dates[-1]} ({n_days-oos_start_t}d)")

    # PART A: EVALUATE ALL 78 INDICATORS STRICTLY ON TRAIN
    train_eval_ts = list(range(train_start_t - 1, train_end_t - 10, 5))
    ind_rows: list[dict[str, Any]] = []
    for nm, (grp, mat) in all_inds.items():
        mm = _eval_indicator_executable(mat, O_raw, C_raw, raw_tv, q_ok, bm_O, bm_C, train_eval_ts, horizon=10)
        ind_rows.append({"indicator": nm, "group": grp, "split": "TRAIN_ONLY", "status": "COMPUTED", **mm})
    ind_rows.sort(key=lambda r: (r["down_exc_p5_pct"], r["rank_ic"]), reverse=True)
    _, by_q = _monotonic_bh_by(np.asarray([r["nw_p"] for r in ind_rows], dtype=np.float64))
    for r, qv in zip(ind_rows, by_q):
        r["by_fdr_q"] = round(float(qv), 5)

    with (repo / "V959_INDICATOR_PERFORMANCE.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ind_rows[0].keys()))
        w.writeheader()
        w.writerows(ind_rows)
    print(f"=== TRAIN-ONLY TOP 8 OF {len(ind_rows)} INDICATORS ===")
    for r in ind_rows[:8]:
        print(f"  {r['indicator']:28s} IC={r['rank_ic']:+.5f} P@5={r['p5_pct']:5.1f}% down_abs={r['down_abs_p5_pct']:5.1f}% down_exc={r['down_exc_p5_pct']:5.1f}% q={r['by_fdr_q']:.4f}")

    # PART B: 5-METHOD OPTIMIZATION STRICTLY ON TRAIN (ZERO OOS TOUCHED!)
    top16_train = select_train_only_top_factors(ind_rows, top_k=16)
    z_bank = {nm: _cs_zscore_nan_safe(all_inds[nm][1]) for nm in set(top16_train) | {"LOW_VOL_20", "LOW_VOL_30", "LOW_EWMA_VOL_94", "OVEREXT_FILTER", "LOW_ATR_PCT", "EMA20_GT_EMA50", "MACD_POS", "RS_20"}}

    ev_train = _FastTrainEvaluator(
        z_bank, top16_train, O_raw, C_raw, raw_tv, q_ok, bm_O, bm_C,
        train_eval_ts, max_train_end_t=train_end_t, horizon=10, top_k=5,
    )
    method_best, opt_logs, n_unique = run_5_optimizers_train_only(ev_train, rng_seed=2026)
    with (repo / "V959_OPTIMIZER_SUMMARY.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(opt_logs[0].keys()))
        w.writeheader()
        w.writerows(opt_logs)
    print(f"=== 5 OPTIMIZERS ON TRAIN (total_evals={ev_train.seen_evals}, unique_keys={n_unique}) ===")
    for lr in opt_logs:
        print(f"  {lr['method']:20s} trials={lr['trials']:4d} obj={lr['train_obj']:.4f} dExc={lr['down_exc']:5.1f}% cont={lr['cont_rate']:5.1f}% Sh={lr['sharpe']:.2f}")

    # PART C: FROZEN WINNERS EVALUATED ONCE ON UNTOUCHED OOS (FIXED V9.5.8 CAUSAL ENGINE)
    candidates: list[tuple[str, str, np.ndarray, np.ndarray | None]] = []
    for mname, (w_vec, _m) in method_best.items():
        mat = np.zeros((n_days, n_syms), dtype=np.float32)
        for idx, wt in enumerate(w_vec):
            if abs(wt) > 1e-6:
                mat += float(wt) * np.nan_to_num(z_bank[top16_train[idx]], nan=0.0)
        candidates.append((f"OOS_{mname}", f"TRAIN_OPT:{_weights_to_desc(w_vec, top16_train)}", mat, None))

    # Add fixed baselines (not optimized on OOS)
    corr_pruned = (0.45 * z_bank["LOW_VOL_20"] + 0.30 * z_bank["OVEREXT_FILTER"] + 0.25 * z_bank["EMA20_GT_EMA50"]).astype(np.float32)
    eq_w6 = ((z_bank["LOW_VOL_20"] + z_bank["OVEREXT_FILTER"] + z_bank["LOW_ATR_PCT"] + z_bank["EMA20_GT_EMA50"] + z_bank["MACD_POS"] + z_bank["RS_20"]) / 6.0).astype(np.float32)
    candidates.extend([
        ("FIXED_CORR_PRUNED_3", "BASELINE_FIXED", corr_pruned, None),
        ("FIXED_EQUAL_WEIGHT_6", "BASELINE_FIXED", eq_w6, None),
        ("FIXED_LOW_EWMA_VOL_94", "SINGLE_VOL", all_inds["LOW_EWMA_VOL_94"][1], None),
        ("FIXED_LOW_VOL_30", "SINGLE_VOL", all_inds["LOW_VOL_30"][1], None),
    ])

    oos_rows: list[dict[str, Any]] = []
    eq_cols: list[np.ndarray] = []
    bm_oos_eq = bm_C[oos_start_t:] / (bm_O[oos_start_t] if bm_O[oos_start_t] > 0 else bm_C[oos_start_t]) * 100_000.0
    bm_oos_ret = np.diff(np.concatenate(([100_000.0], bm_oos_eq))) / np.concatenate(([100_000.0], bm_oos_eq[:-1]))

    print(f"=== UNTOUCHED OOS ({dates[oos_start_t]}..{dates[-1]}) CAUSAL EXECUTION ===")
    for nm, cat, sm, em in candidates:
        res = run_causal_execution(
            dates, syms, O_raw, H_raw, L_raw, C_raw, V_raw, raw_tv, q_ok, sm,
            oos_start_t, top_k=5, holding_days=20, min_adv=5_000_000.0,
            cost_bps=20.0, slippage_bps=5.0, participation_cap=0.05,
            rebalance_mode="ROLLING", initial_capital=100_000.0,
            extra_mask=em, corp_actions=verified_ca,
            unverified_ca_flags=unverified_flags, bm_O=bm_O, bm_C=bm_C,
        )
        bm_r = res["bm_return_same_interval_pct"] or 0.0
        exc = round(res["total_return_pct"] - bm_r, 2)
        eq_full = np.concatenate(([100_000.0], res["eq_arr"]))
        eq_cols.append(np.diff(eq_full) / np.where(eq_full[:-1] > 0, eq_full[:-1], 1.0))
        oos_rows.append({
            "model": nm,
            "category": cat,
            "oos_return_pct": res["total_return_pct"],
            "oos_bm_same_interval_pct": bm_r,
            "oos_excess_pct": exc,
            "oos_cagr_pct": res["cagr_pct"],
            "oos_sharpe": res["sharpe"],
            "oos_mdd_pct": res["max_drawdown_pct"],
            "n_trades": res["n_trades"],
            "unverified_ca_hits": res["unverified_ca_db_hits"],
            "return_reliability": res["return_reliability"],
            "bm_interval_mode": res["bm_interval_mode"],
            "neg_cash_violations": res["neg_cash_violations"],
        })
        print(f"  {nm:26s} ret={res['total_return_pct']:+7.2f}% bm={bm_r:+6.2f}% exc={exc:+7.2f}% Sh={res['sharpe']:.3f} MDD={res['max_drawdown_pct']:6.2f}% rel={res['return_reliability']}")

    oos_rows.sort(key=lambda r: r["oos_sharpe"], reverse=True)
    with (repo / "V959_COMBINATION_RESULTS.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(oos_rows[0].keys()))
        w.writeheader()
        w.writerows(oos_rows)

    # PART D: MULTIPLE-TESTING VALIDATION (FULL FAMILY TRIAL COUNT)
    R = np.column_stack(eq_cols)
    min_len = min(R.shape[0], len(bm_oos_ret))
    excess_mat = R[:min_len] - bm_oos_ret[:min_len, None]
    rc_spa = _whites_reality_check_and_spa(excess_mat, n_boot=300, seed=42)
    pbo_val = float(_compute_cscv_pbo(excess_mat, n_slices=8))
    best_sh = float(oos_rows[0]["oos_sharpe"])
    n_trials_total = len(all_inds) + ev_train.seen_evals
    sr_var = float(np.var([float(r["oos_sharpe"]) for r in oos_rows], ddof=1)) if len(oos_rows) > 1 else 0.25
    dsr_p = float(_dsr_exact(best_sh, sr_var_trials=max(sr_var, 1e-4), n_trials=n_trials_total, daily_rets=R[:min_len, 0]))
    champ_ok = int(rc_spa["rc_p"] < 0.05 and rc_spa["spa_p"] < 0.05 and pbo_val < 0.30 and dsr_p < 0.05)

    val_row = {
        "version": "V9.5.9",
        "split": f"TRAIN({dates[train_start_t]}..{dates[train_end_t]})|OOS({dates[oos_start_t]}..{dates[-1]})",
        "n_indicators_evaluated": len(all_inds),
        "n_optimizer_evals_train": ev_train.seen_evals,
        "n_unique_combos_train": n_unique,
        "n_trials_full_family": n_trials_total,
        "best_oos_model": oos_rows[0]["model"],
        "best_oos_sharpe": best_sh,
        "white_rc_p": round(float(rc_spa["rc_p"]), 5),
        "hansen_spa_p": round(float(rc_spa["spa_p"]), 5),
        "cscv_pbo": round(pbo_val, 4),
        "best_dsr_p": round(dsr_p, 5),
        "champion_promoted": champ_ok,
    }
    with (repo / "V959_STATISTICAL_VALIDATION.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(val_row.keys()))
        w.writeheader()
        w.writerow(val_row)
    print(f"[STAT_VAL] {val_row}")
    print(f"[DONE] elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
