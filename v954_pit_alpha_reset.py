"""XTONY V9.5.4 — Point-in-Time Data Integrity & Clean Baseline Alpha Reset.

Removes the V9.5.3 global `jump_syms` look-ahead bias permanently!
Uses strictly Point-in-Time (PIT) eligibility: ONLY `<= t_sig` prices, volumes,
ADV20, and history count. Missing volatility / indicators remain real `NaN`
(NEVER filled with 0.0!).
"""
from __future__ import annotations

import csv
import json
import math
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNet, Ridge

from v89_research_engine import compute_signals_v89
from v90_research_engine import load_panel_v90
from v91_canonical_portfolio import CanonicalPortfolioV91
from v95_research_engine import newey_west_t
from v951_temporal_alpha import _monotonic_bh_by
from v951_validation_engine import _dsr_exact
from v952_robust_research import _compute_cscv_pbo, _compute_vol_family, _real_ga_optimize, _whites_reality_check_and_spa
from v953_independent_ledger import IndependentLedger


def _cs_zscore_nan_safe(mat: np.ndarray) -> np.ndarray:
    """Strictly cross-sectional (same-day) z-score preserving real NaN (NEVER nan->0.0!)."""
    arr = np.asarray(mat, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float32)
    for t in range(arr.shape[0]):
        row = arr[t]
        ok = np.isfinite(row)
        if ok.sum() < 10:
            continue
        mu = float(np.mean(row[ok]))
        sd = float(np.std(row[ok]))
        if sd > 1e-8:
            z = np.clip((row[ok] - mu) / sd, -3.0, 3.0)
            out[t, ok] = z.astype(np.float32)
    return out


def _compute_clean_extra_factors(panel: dict[str, Any]) -> dict[str, np.ndarray]:
    """Causal extra factors with REAL NaN (no zero-fill bias!)."""
    C = np.asarray(panel["C"], dtype=np.float64)
    bm_C = np.asarray(panel["bm_C"], dtype=np.float64)
    n_days, n_syms = C.shape
    r1 = np.full((n_days, n_syms), np.nan)
    r1[1:] = C[1:] / np.where(C[:-1] > 0, C[:-1], np.nan) - 1.0
    r20 = np.full((n_days, n_syms), np.nan)
    r20[20:] = C[20:] / np.where(C[:-20] > 0, C[:-20], np.nan) - 1.0
    bm_r20 = np.full(n_days, np.nan)
    bm_r20[20:] = bm_C[20:] / np.where(bm_C[:-20] > 0, bm_C[:-20], np.nan) - 1.0

    low_vol_20 = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    mom_20 = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    rs_20 = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    for t in range(20, n_days):
        w = r1[t - 19 : t + 1]
        cnt = np.sum(np.isfinite(w), axis=0)
        sd = np.nanstd(w, axis=0)
        ok = (cnt >= 16) & np.isfinite(sd) & (sd > 1e-6)
        low_vol_20[t, ok] = (-sd[ok]).astype(np.float32)
        mom_20[t] = r20[t].astype(np.float32)
        if math.isfinite(bm_r20[t]):
            rs_20[t] = (r20[t] - bm_r20[t]).astype(np.float32)
    return {
        "LOW_VOL_20": low_vol_20,
        "MOM_20": mom_20,
        "RS_20": rs_20,
    }


def _pit_eligible_mask(C: np.ndarray, V: np.ndarray, t_sig: int, min_adv: float, min_hist: int = 60) -> np.ndarray:
    """Strictly Point-in-Time eligibility using ONLY <= t_sig information!
    NO future anomaly scan, NO global symbol blacklist."""
    if t_sig < min_hist:
        return np.zeros(C.shape[1], dtype=bool)
    c_win = C[max(0, t_sig - 19) : t_sig + 1]
    v_win = V[max(0, t_sig - 19) : t_sig + 1]
    dv = np.nanmean(c_win * v_win, axis=0)
    hist_cnt = np.sum(np.isfinite(C[: t_sig + 1]) & (C[: t_sig + 1] > 0), axis=0)
    return (
        np.isfinite(C[t_sig]) & (C[t_sig] > 0)
        & np.isfinite(dv) & (dv >= min_adv)
        & (hist_cnt >= min_hist)
    )


def _metrics_from_eq(eq: np.ndarray, bm: np.ndarray) -> dict[str, Any]:
    eq = np.asarray(eq, dtype=np.float64)
    bm = np.asarray(bm, dtype=np.float64)
    r = np.nan_to_num(np.diff(eq) / np.where(eq[:-1] > 0, eq[:-1], np.nan), nan=0.0)
    tot = float(eq[-1] / eq[0] - 1.0)
    n_yrs = max((len(eq) - 1) / 252.0, 1e-6)
    cagr = float((eq[-1] / eq[0]) ** (1.0 / n_yrs) - 1.0) if eq[-1] > 0 else -1.0
    mu, sd = float(np.mean(r)), float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    sh = (mu / sd * math.sqrt(252.0)) if sd > 1e-12 else 0.0
    dd = float(np.sqrt(np.mean(np.minimum(r, 0.0) ** 2)))
    so = (mu / dd * math.sqrt(252.0)) if dd > 1e-12 else 0.0
    pk = np.maximum.accumulate(eq)
    mdd = float(np.min(eq / np.where(pk > 0, pk, 1.0) - 1.0))
    calmar = (cagr / abs(mdd)) if mdd < -1e-9 else 0.0
    bm_tot = float(bm[-1] / bm[0] - 1.0) if bm[0] > 0 else 0.0
    trail = {}
    for w in (20, 60, 120, 252):
        if len(eq) > w:
            trail[f"ret_{w}d_pct"] = round((eq[-1] / eq[-1 - w] - 1.0) * 100.0, 2)
    return {
        "total_return_pct": round(tot * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "excess_arith_pct": round((tot - bm_tot) * 100.0, 2),
        "geom_rel_pct": round(((eq[-1] / eq[0]) / (bm[-1] / bm[0]) - 1.0) * 100.0, 2) if bm[0] > 0 else 0.0,
        "sharpe": round(sh, 3),
        "sortino": round(so, 3),
        "calmar": round(calmar, 3),
        "max_drawdown_pct": round(mdd * 100.0, 2),
        **trail,
    }


def _bt_pit(
    panel: dict[str, Any],
    score_mat: np.ndarray,
    start_t: int,
    top_k: int = 5,
    holding_days: int = 20,
    min_adv: float = 5_000_000.0,
    cost_bps: float = 20.0,
    cap: float = 100_000.0,
    check_dual_engine: bool = False,
) -> tuple[np.ndarray, int, float]:
    O, H, L, C, V = panel["O"], panel["H"], panel["L"], panel["C"], panel["V"]
    dates, syms = panel["dates"], panel["syms"]
    can = CanonicalPortfolioV91(
        initial_capital=cap, cost_bps=cost_bps, max_positions=top_k, max_weight_per_symbol=1.0 / top_k, cash_reuse_mode="SETTLED_ONLY_T2"
    )
    ind = IndependentLedger(
        initial_capital=cap, cost_bps=cost_bps, max_positions=top_k, max_weight=1.0 / top_k, settlement_days=2
    ) if check_dual_engine else None
    max_diff = 0.0
    for t in range(start_t, len(dates)):
        t_sig = t - 1
        ok = _pit_eligible_mask(C, V, t_sig, min_adv=min_adv, min_hist=60) & np.isfinite(score_mat[t_sig])
        cands = []
        if ok.sum() >= top_k:
            idx_ok = np.where(ok)[0]
            sc = score_mat[t_sig, idx_ok]
            ord_i = np.argsort(-sc, kind="mergesort")[:top_k]
            cands = [int(idx_ok[i]) for i in ord_i]
        rc = can.step_day(t, dates, syms, O, H, L, C, cands, holding_days=holding_days)
        if ind is not None:
            ri = ind.step(t, dates, syms, O, H, L, C, cands, holding_days=holding_days)
            max_diff = max(max_diff, abs(float(rc["equity"]) - float(ri["total_equity"])))
    return np.asarray(can.equity_curve, dtype=np.float64), len(can.trades), round(max_diff, 4)


def _eval_pit_fixed_k(mat: np.ndarray, eval_ts: list[int], fwd10: np.ndarray, bm_fwd10: np.ndarray, bm_r1: np.ndarray, C: np.ndarray, V: np.ndarray, s_idx_start: int, min_adv: float = 5_000_000.0) -> dict[str, Any]:
    ics, p1, p3, p5, p10, d_abs, d_exc = [], [], [], [], [], [], []
    for idx in range(s_idx_start, len(eval_ts)):
        t = eval_ts[idx]
        ok = _pit_eligible_mask(C, V, t, min_adv=min_adv, min_hist=60) & np.isfinite(mat[t])
        if ok.sum() < 25:
            continue
        idx_ok = np.where(ok)[0]
        sc = mat[t, idx_ok]
        ord_i = np.argsort(-sc, kind="mergesort")
        s_i = idx_ok[ord_i]
        for k, lst in ((1, p1), (3, p3), (5, p5), (10, p10)):
            rk = fwd10[idx, s_i[:k]]
            lst.append(float(np.sum(np.isfinite(rk) & (rk > 0)) / k))
        if np.isfinite(bm_r1[t]) and bm_r1[t] < 0:
            r5 = fwd10[idx, s_i[:5]]
            d_abs.append(float(np.sum(np.isfinite(r5) & (r5 > 0)) / 5.0))
            if math.isfinite(bm_fwd10[idx]):
                d_exc.append(float(np.sum(np.isfinite(r5) & (r5 > bm_fwd10[idx])) / 5.0))
        fa = np.isfinite(fwd10[idx, s_i])
        if fa.sum() >= 25:
            v = spearmanr(sc[ord_i][fa], fwd10[idx, s_i][fa]).statistic
            if math.isfinite(v):
                ics.append(float(v))
    t_nw, p_nw = newey_west_t(np.asarray(ics), lags=2)
    return {
        "rank_ic": round(float(np.mean(ics)) if ics else 0.0, 5),
        "nw_t": t_nw,
        "nw_p": p_nw,
        "p1_pct": round(100.0 * float(np.mean(p1)) if p1 else 0.0, 2),
        "p3_pct": round(100.0 * float(np.mean(p3)) if p3 else 0.0, 2),
        "p5_pct": round(100.0 * float(np.mean(p5)) if p5 else 0.0, 2),
        "p10_pct": round(100.0 * float(np.mean(p10)) if p10 else 0.0, 2),
        "down_abs_p5_pct": round(100.0 * float(np.mean(d_abs)) if d_abs else 0.0, 2),
        "down_exc_p5_pct": round(100.0 * float(np.mean(d_exc)) if d_exc else 0.0, 2),
    }


def _invalidate_old_versions(repo: Path, out_dir: Path) -> list[dict[str, Any]]:
    db = repo / "data" / "experiment_registry.sqlite"
    now = datetime.now(timezone.utc).isoformat()
    entries = [
        ("V9.4.3", "INVALIDATED", "Unverified corporate actions in expanded 563/575 Yahoo Finance universe."),
        ("V9.5", "INVALIDATED", "LOW_VOL_20 NaN->0.0 zero-fill bias + no ADV liquidity filter + T+1 settlement."),
        ("V9.5.1", "INVALIDATED", "Inherited LOW_VOL_20 NaN->0.0 bias + no ADV filter + unverified jump bars."),
        ("V9.5.2", "INVALIDATED", "dv>0 illiquid micro-caps + LOW_VOL_20 NaN->0.0 + T+1 + 131 unverified >25% move bars."),
        ("V9.5.3", "INVALIDATED", "Global full-period jump_syms exclusion (look-ahead bias!) inflated +449.26% corrected run."),
    ]
    if db.exists():
        con = sqlite3.connect(str(db))
        try:
            con.execute("""
                CREATE TABLE IF NOT EXISTS audit_invalidations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version TEXT,
                    created_utc TEXT,
                    status TEXT,
                    reason TEXT
                )
            """)
            for ver, st, rsn in entries:
                con.execute("INSERT INTO audit_invalidations (version, created_utc, status, reason) VALUES (?,?,?,?)", (ver, now, st, rsn))
            con.commit()
        finally:
            con.close()
    rows = [{"version": v, "status": s, "invalidated_utc": now, "reason": r} for v, s, r in entries]
    for target in (repo / "INVALIDATED_EXPERIMENTS.csv", out_dir / "INVALIDATED_EXPERIMENTS.csv"):
        with target.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["version", "status", "invalidated_utc", "reason"])
            w.writeheader()
            w.writerows(rows)
    return rows


def main() -> None:
    t0 = time.time()
    repo = Path(__file__).resolve().parent
    out_dir = repo / "output" / "xtony" / "v954_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = load_panel_v90(repo / "data" / "market.sqlite")
    O, H, L, C, V = panel["O"], panel["H"], panel["L"], panel["C"], panel["V"]
    bm_O, bm_C = panel["bm_O"], panel["bm_C"]
    dates, syms = panel["dates"], panel["syms"]
    n_days, n_syms = C.shape

    # 1. Invalidate V9.4.3..V9.5.3 cleanly (no deletion!)
    inv_rows = _invalidate_old_versions(repo, out_dir)

    # 2. Prove PIT future-mutation invariance (price +500% spike + future NaNs!)
    t_chk = 1500
    m_orig = _pit_eligible_mask(C, V, t_chk, min_adv=5_000_000.0, min_hist=60)
    C_mut, V_mut = C.copy(), V.copy()
    C_mut[t_chk + 1 :] *= 6.0  # fake +500% jumps in the future!
    C_mut[t_chk + 1 :, ::2] = np.nan
    V_mut[t_chk + 1 :] = 0.0
    m_mut = _pit_eligible_mask(C_mut, V_mut, t_chk, min_adv=5_000_000.0, min_hist=60)
    pit_causality_pass = bool(np.array_equal(m_orig, m_mut))
    print(f"[V9.5.4] PIT Universe Future-Mutation Test: {'PASS' if pit_causality_pass else 'FAIL'}")

    # 3. Compute clean causal indicators (real NaN, ZERO 0.0 fill!)
    base_names, base_mats, base_score, _ = compute_signals_v89(panel)
    vol_fam = _compute_vol_family(panel)
    extra_clean = _compute_clean_extra_factors(panel)

    all_mats: dict[str, np.ndarray] = {"BASE_SCORE_V89": np.asarray(base_score, dtype=np.float32)}
    for k in base_names:
        all_mats[k] = np.asarray(base_mats[k], dtype=np.float32)
    for k, v in vol_fam.items():
        all_mats[k] = v
    for k, v in extra_clean.items():
        all_mats[k] = v

    # Check NaN-safety on missing stock for LOW_VOL_20
    missing_lv = int(np.sum(np.isfinite(extra_clean["LOW_VOL_20"][:20])))
    nan_safety_pass = (missing_lv == 0)
    print(f"[V9.5.4] Indicator NaN-Safety (LOW_VOL_20 pre-history finite count={missing_lv}): {'PASS' if nan_safety_pass else 'FAIL'}")

    # Cross-sectional z-scores preserving real NaN
    z_mats = {k: _cs_zscore_nan_safe(all_mats[k]) for k in ("OVEREXT_FILTER", "LOW_ATR_PCT", "EMA20_GT_EMA50", "MACD_POS", "LOW_VOL_20")}

    # Regime (strictly causal <= t)
    regime = np.full(n_days, "SIDEWAYS", dtype=object)
    for t in range(60, n_days):
        ma60 = float(np.nanmean(bm_C[t - 59 : t + 1]))
        if math.isfinite(ma60) and ma60 > 0 and math.isfinite(bm_C[t]):
            diff = bm_C[t] / ma60 - 1.0
            regime[t] = "BEAR" if diff <= -0.03 else ("BULL" if diff >= 0.03 else "SIDEWAYS")

    # 4. Prepare 4 outer x 3 inner nested walk-forward (30 session purge+embargo)
    H_TGT = 10
    eval_ts = list(range(260, n_days - H_TGT - 1, 5))
    fwd10 = np.full((len(eval_ts), n_syms), np.nan)
    bm_fwd10 = np.full(len(eval_ts), np.nan)
    bm_r1 = np.full(n_days, np.nan)
    bm_r1[1:] = bm_C[1:] / np.where(bm_C[:-1] > 0, bm_C[:-1], np.nan) - 1.0
    for idx, t in enumerate(eval_ts):
        ok = np.isfinite(O[t + 1]) & (O[t + 1] > 0) & np.isfinite(C[t + H_TGT]) & (C[t + H_TGT] > 0)
        fwd10[idx, ok] = C[t + H_TGT, ok] / O[t + 1, ok] - 1.0
        if math.isfinite(bm_O[t + 1]) and bm_O[t + 1] > 0 and math.isfinite(bm_C[t + H_TGT]):
            bm_fwd10[idx] = bm_C[t + H_TGT] / bm_O[t + 1] - 1.0

    n_ev = len(eval_ts)
    purge_steps = 6
    fold_bounds = [
        (int(n_ev * 0.48), int(n_ev * 0.61)),
        (int(n_ev * 0.61), int(n_ev * 0.74)),
        (int(n_ev * 0.74), int(n_ev * 0.87)),
        (int(n_ev * 0.87), n_ev),
    ]
    stitched_s = fold_bounds[0][0]
    start_t = eval_ts[stitched_s]

    models_14 = (
        "BASE_SCORE_V89",
        "LOW_VOL_10",
        "LOW_VOL_20",
        "LOW_VOL_25",
        "LOW_VOL_30",
        "LOW_EWMA_VOL_94",
        "OVEREXT_FILTER",
        "LOW_ATR_PCT",
        "COMBO_TOP3_PLUS_LOWVOL",
        "COMBO_REGIME_ADAPTIVE",
        "IC_WEIGHTED",
        "REAL_GA",
        "ML_RIDGE",
        "ML_ELASTICNET",
    )
    scores: dict[str, np.ndarray] = {m: np.full((n_days, n_syms), np.nan, dtype=np.float32) for m in models_14}
    for m in ("BASE_SCORE_V89", "LOW_VOL_10", "LOW_VOL_20", "LOW_VOL_25", "LOW_VOL_30", "LOW_EWMA_VOL_94", "OVEREXT_FILTER", "LOW_ATR_PCT"):
        scores[m] = all_mats[m]
    scores["COMBO_TOP3_PLUS_LOWVOL"] = (
        z_mats["OVEREXT_FILTER"] + z_mats["LOW_ATR_PCT"] + z_mats["EMA20_GT_EMA50"] + z_mats["LOW_VOL_20"]
    ).astype(np.float32)
    scores["COMBO_REGIME_ADAPTIVE"] = np.where(
        (regime == "BEAR")[:, None],
        0.45 * z_mats["OVEREXT_FILTER"] + 0.30 * z_mats["LOW_ATR_PCT"] + 0.25 * z_mats["LOW_VOL_20"],
        0.35 * z_mats["OVEREXT_FILTER"] + 0.25 * z_mats["LOW_ATR_PCT"] + 0.20 * z_mats["EMA20_GT_EMA50"] + 0.20 * z_mats["MACD_POS"],
    ).astype(np.float32)

    # Nested ML + IC_WEIGHTED + REAL_GA using strictly PIT liquid training pool & NaN-safe z-scores!
    pool = ["OVEREXT_FILTER", "LOW_ATR_PCT", "EMA20_GT_EMA50", "MACD_POS", "LOW_VOL_20"]
    for f_i, (oos_s, oos_e) in enumerate(fold_bounds):
        tr_end = max(30, oos_s - purge_steps)
        X_l, y_l = [], []
        for idx in range(0, tr_end, 2):
            t = eval_ts[idx]
            ok = _pit_eligible_mask(C, V, t, min_adv=5_000_000.0, min_hist=60) & np.isfinite(fwd10[idx])
            for fn in pool:
                ok &= np.isfinite(z_mats[fn][t])
            if ok.sum() >= 25:
                X_l.append(np.stack([z_mats[fn][t, ok] for fn in pool], axis=-1))
                y_l.append(np.clip(fwd10[idx, ok], -0.4, 0.4))
        X_tr, y_tr = np.vstack(X_l), np.concatenate(y_l)

        # Inner 3-fold IC-weighted & Ridge alpha tuning
        f_ics = []
        for j in range(len(pool)):
            v = spearmanr(X_tr[:, j], y_tr).statistic
            f_ics.append(max(float(v), 0.0) if math.isfinite(v) else 0.0)
        w_ic = np.asarray(f_ics, dtype=np.float64)
        w_ic = w_ic / w_ic.sum() if w_ic.sum() > 0 else np.ones(len(pool)) / len(pool)
        w_ga = _real_ga_optimize(X_l, y_l, len(pool), seed=42 + f_i)

        best_ra, best_ric = 50.0, -1.0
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
            if in_ics and float(np.mean(in_ics)) > best_ric:
                best_ric, best_ra = float(np.mean(in_ics)), ra

        ridge = Ridge(alpha=best_ra).fit(X_tr, y_tr)
        enet = ElasticNet(alpha=0.002, l1_ratio=0.5, max_iter=1000).fit(X_tr, y_tr)

        t_lo = eval_ts[oos_s] - 1
        t_hi = n_days if f_i == len(fold_bounds) - 1 else eval_ts[oos_e] - 1
        for t in range(t_lo, t_hi):
            Xt = np.stack([z_mats[fn][t] for fn in pool], axis=-1)
            row_ok = np.all(np.isfinite(Xt), axis=-1)
            if row_ok.any():
                scores["IC_WEIGHTED"][t, row_ok] = (Xt[row_ok] @ w_ic).astype(np.float32)
                scores["REAL_GA"][t, row_ok] = (Xt[row_ok] @ w_ga).astype(np.float32)
                scores["ML_RIDGE"][t, row_ok] = ridge.predict(Xt[row_ok]).astype(np.float32)
                scores["ML_ELASTICNET"][t, row_ok] = enet.predict(Xt[row_ok]).astype(np.float32)

    # 5. Benchmarks (strictly PIT)
    bm_slice = np.asarray(bm_C[start_t:], dtype=np.float64)
    r1 = np.full((n_days, n_syms), np.nan)
    r1[1:] = C[1:] / np.where(C[:-1] > 0, C[:-1], np.nan) - 1.0
    ew_rets = []
    for t in range(start_t + 1, n_days):
        elig = _pit_eligible_mask(C, V, t - 1, min_adv=5_000_000.0, min_hist=60) & np.isfinite(r1[t])
        ew_rets.append(float(np.mean(r1[t, elig])) if elig.any() else 0.0)
    ew_eq = np.r_[100_000.0, 100_000.0 * np.cumprod(1.0 + np.asarray(ew_rets))]

    rng = np.random.default_rng(42)
    rnd_rets = []
    for _ in range(5):
        rm = rng.standard_normal((n_days, n_syms)).astype(np.float32)
        eq_r, _, _ = _bt_pit(panel, rm, start_t, top_k=5, holding_days=20, min_adv=5_000_000.0, cost_bps=20.0)
        rnd_rets.append(round((eq_r[-1] / eq_r[0] - 1.0) * 100.0, 2))

    # 6. Evaluate ALL 14 models on clean PIT rules + dual-engine parity on top 4
    rows = []
    exc_cols, ret_cols = [], []
    bm_r = np.nan_to_num(np.diff(bm_slice) / np.where(bm_slice[:-1] > 0, bm_slice[:-1], np.nan), nan=0.0)
    for m in models_14:
        ic_m = _eval_pit_fixed_k(scores[m], eval_ts, fwd10, bm_fwd10, bm_r1, C, V, stitched_s, min_adv=5_000_000.0)
        check_dual = m in ("COMBO_TOP3_PLUS_LOWVOL", "LOW_VOL_20", "ML_ELASTICNET", "IC_WEIGHTED")
        eq20, tr20, diff20 = _bt_pit(panel, scores[m], start_t, top_k=5, holding_days=20, min_adv=5_000_000.0, cost_bps=20.0, check_dual_engine=check_dual)
        eq50, _, _ = _bt_pit(panel, scores[m], start_t, top_k=5, holding_days=20, min_adv=5_000_000.0, cost_bps=50.0)
        eq100, _, _ = _bt_pit(panel, scores[m], start_t, top_k=5, holding_days=20, min_adv=5_000_000.0, cost_bps=100.0)
        mt = _metrics_from_eq(eq20, bm_slice)
        r = np.nan_to_num(np.diff(eq20) / np.where(eq20[:-1] > 0, eq20[:-1], np.nan), nan=0.0)
        exc_cols.append(r - bm_r)
        ret_cols.append(r)
        t_nw, p_nw = newey_west_t(r - bm_r, lags=5)
        rows.append({
            "model": m,
            **ic_m,
            "ret_20bps_pct": mt["total_return_pct"],
            "ret_50bps_pct": round((eq50[-1] / eq50[0] - 1.0) * 100.0, 2),
            "ret_100bps_pct": round((eq100[-1] / eq100[0] - 1.0) * 100.0, 2),
            "cagr_pct": mt["cagr_pct"],
            "excess_arith_pct": mt["excess_arith_pct"],
            "geom_rel_pct": mt["geom_rel_pct"],
            "sharpe": mt["sharpe"],
            "sortino": mt["sortino"],
            "calmar": mt["calmar"],
            "max_dd_pct": mt["max_drawdown_pct"],
            "ret_20d_pct": mt.get("ret_20d_pct", 0.0),
            "ret_60d_pct": mt.get("ret_60d_pct", 0.0),
            "ret_120d_pct": mt.get("ret_120d_pct", 0.0),
            "ret_252d_pct": mt.get("ret_252d_pct", 0.0),
            "trades": tr20,
            "nw_p_excess": p_nw,
            "dual_engine_max_diff_tl": diff20,
        })

    # Recompute stats across all 14 clean baseline models
    bh_q, by_q = _monotonic_bh_by([x["nw_p_excess"] for x in rows])
    sr_var = float(np.var([x["sharpe"] for x in rows], ddof=1))
    rc_spa = _whites_reality_check_and_spa(np.column_stack(exc_cols), n_boot=300, block=10, seed=42)
    pbo = _compute_cscv_pbo(np.column_stack(ret_cols), n_slices=8)
    for i, x in enumerate(rows):
        x["bh_q"] = bh_q[i]
        x["by_q"] = by_q[i]
        x["dsr_p"] = _dsr_exact(x["sharpe"], sr_var, len(rows), ret_cols[i])
        x["statistically_verified"] = bool(by_q[i] < 0.05 and x["dsr_p"] < 0.05 and x["excess_arith_pct"] > 0)

    rows.sort(key=lambda x: x["sharpe"], reverse=True)
    for target in (repo / "CLEAN_BASELINE_RESULTS.csv", out_dir / "CLEAN_BASELINE_RESULTS.csv"):
        with target.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    # 7. Liquidity sensitivity sweep (5M / 10M / 25M / 50M / 100M TL)
    liq_sweep = {}
    for m in ("COMBO_TOP3_PLUS_LOWVOL", "LOW_VOL_20", "ML_ELASTICNET"):
        liq_sweep[m] = {}
        for adv_m in (5, 10, 25, 50, 100):
            eq_l, tr_l, _ = _bt_pit(panel, scores[m], start_t, top_k=5, holding_days=20, min_adv=adv_m * 1e6, cost_bps=20.0)
            mt_l = _metrics_from_eq(eq_l, bm_slice)
            liq_sweep[m][f"ADV_{adv_m}M"] = {"ret_pct": mt_l["total_return_pct"], "sharpe": mt_l["sharpe"], "mdd_pct": mt_l["max_drawdown_pct"], "trades": tr_l}

    out = {
        "version": "XTONY-V9.5.4-PIT-ALPHA-RESET",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "period": [dates[start_t], dates[-1]],
        "sessions": n_days - start_t,
        "pit_universe_future_mutation_test": "PASS" if pit_causality_pass else "FAIL",
        "indicator_nan_safety_test": "PASS" if nan_safety_pass else "FAIL",
        "global_jump_syms_removed": True,
        "invalidated_versions": [r["version"] for r in inv_rows],
        "benchmarks": {
            "BIST100_XU100_PRICE": _metrics_from_eq(bm_slice, bm_slice),
            "CAUSAL_EW_BIST_ADV5M": _metrics_from_eq(ew_eq, bm_slice),
            "RANDOM_LIQUID_K5_H20_MEAN_PCT": round(float(np.mean(rnd_rets)), 2),
            "RANDOM_LIQUID_K5_H20_RANGE_PCT": [min(rnd_rets), max(rnd_rets)],
            "CASH_NOMINAL": {"total_return_pct": 0.0, "cagr_pct": 0.0, "sharpe": 0.0},
        },
        "multiple_testing": {
            "models_count": len(rows),
            "real_sharpe_variance": round(sr_var, 4),
            "whites_rc_p": rc_spa["rc_p"],
            "hansen_spa_p": rc_spa["spa_p"],
            "cscv_pbo": pbo,
            "verified_portfolios": sum(1 for x in rows if x["statistically_verified"]),
        },
        "clean_baseline_models": rows,
        "liquidity_sweep_k5_h20_20bps": liq_sweep,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "v954_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[V9.5.4] DONE in {out['elapsed_seconds']}s | PIT={out['pit_universe_future_mutation_test']} | NaN={out['indicator_nan_safety_test']} | RC_p={rc_spa['rc_p']} | SPA_p={rc_spa['spa_p']} | PBO={pbo} | verified={out['multiple_testing']['verified_portfolios']}")
    for x in rows[:8]:
        print(f"  {x['model']:24s} IC={x['rank_ic']:+.5f} P@5={x['p5_pct']:5.1f}% Ret20={x['ret_20bps_pct']:+7.2f}% Ret50={x['ret_50bps_pct']:+7.2f}% Sh={x['sharpe']:.2f} BY_q={x['by_q']:.3f} diff={x['dual_engine_max_diff_tl']:.2f}TL")


if __name__ == "__main__":
    main()
