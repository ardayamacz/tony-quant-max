"""XTONY QUANT MAX V9.6.6 — Independent Forensic Audit, Label Lab, Factor Discovery,
Confidence Engine, Down-Market Specialist, Continuous Learning & Idempotent Daily Pipeline.

Strict rules:
- Zero look-ahead (signals <= d, execution at O[d+1], targets evaluated on O[d+1] -> C[d+1+h-1]).
- Zero manipulated results; honest reporting of negative BSS, low AUC, or failed hypotheses.
- champion_promoted = 0 preserved.
- REUSED_HISTORICAL_BENCHMARK label preserved on 2025-01-02..2026-12-17.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import v960_alpha_ml_and_perf as v60
import v961_risk_intelligence as v61
from v965_core_engines import TCMB_POLICY_RATE_EVENTS, build_tr_rf_daily, run_v965_backtest

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BENCHMARK_TAG = "REUSED_HISTORICAL_BENCHMARK"


def block_bootstrap_ci(vals: np.ndarray, block_len: int = 5, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    """Moving-block bootstrap 95% CI for daily time series with overlapping horizons."""
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < block_len * 2:
        m = float(np.mean(v)) if n else 0.0
        return m, m, m
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block_len)
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, n - block_len + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_len) for s in starts])[:n]
        means[b] = np.mean(v[idx])
    return float(np.mean(v)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def ece_score(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(y_true[m])) - float(np.mean(y_prob[m])))
    return float(ece)


def brier_skill_score(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float, float]:
    p_bar = float(np.mean(y_true))
    bs_model = float(brier_score_loss(y_true, y_prob))
    bs_ref = p_bar * (1.0 - p_bar)
    bss = 1.0 - (bs_model / bs_ref) if bs_ref > 1e-12 else 0.0
    return bs_model, bs_ref, bss


def compute_new_factors(O: np.ndarray, H: np.ndarray, L: np.ndarray, C: np.ndarray, V: np.ndarray | None, bm_C: np.ndarray) -> dict[str, np.ndarray]:
    """Compute strictly causal new factor families (Parkinson, Garman-Klass, KER, Amihud, Up/Down Vol)."""
    T, N = C.shape
    new_f: dict[str, np.ndarray] = {}
    with np.errstate(all="ignore"):
        hl = np.log(np.where((H > 0) & (L > 0), H / L, np.nan))
        co = np.log(np.where((C > 0) & (O > 0), C / O, np.nan))
        park_day = (hl ** 2) / (4.0 * math.log(2.0))
        gk_day = 0.5 * (hl ** 2) - (2.0 * math.log(2.0) - 1.0) * (co ** 2)
        rets = np.full((T, N), np.nan)
        rets[1:] = C[1:] / np.where(C[:-1] > 0, C[:-1], np.nan) - 1.0
        bm_ret = np.full(T, np.nan)
        bm_ret[1:] = bm_C[1:] / np.where(bm_C[:-1] > 0, bm_C[:-1], np.nan) - 1.0
        amihud_day = np.abs(rets) / np.where((V is not None) & (V * C > 1e3), (V * C) / 1e6, np.nan) if V is not None else np.full((T, N), np.nan)
        # Body/range candle ratio (Pin-bar proxy)
        rng_hl = np.where((H > L), H - L, np.nan)
        new_f["candle_body_ratio"] = np.abs(C - O) / rng_hl
        new_f["candle_close_pos"] = (C - L) / rng_hl

        park20 = np.full((T, N), np.nan)
        gk20 = np.full((T, N), np.nan)
        ker20 = np.full((T, N), np.nan)
        amihud20 = np.full((T, N), np.nan)
        updn_vol20 = np.full((T, N), np.nan)
        rs_20 = np.full((T, N), np.nan)
        rs_63 = np.full((T, N), np.nan)
        dist_h20 = np.full((T, N), np.nan)
        dist_l20 = np.full((T, N), np.nan)

        for t in range(63, T):
            park20[t] = np.sqrt(np.maximum(0.0, np.nanmean(park_day[t - 19: t + 1], axis=0)))
            gk20[t] = np.sqrt(np.maximum(0.0, np.nanmean(gk_day[t - 19: t + 1], axis=0)))
            # Kaufman Efficiency Ratio (20d): |C[t] - C[t-20]| / sum(|dC|)
            num = np.abs(C[t] - C[t - 20])
            den = np.nansum(np.abs(np.diff(C[t - 20: t + 1], axis=0)), axis=0)
            ker20[t] = np.where(den > 1e-9, num / den, np.nan)
            if V is not None:
                amihud20[t] = np.nanmean(amihud_day[t - 19: t + 1], axis=0)
                rw = rets[t - 19: t + 1]
                vw = V[t - 19: t + 1] * C[t - 19: t + 1]
                uv = np.nansum(np.where(rw > 0, vw, 0.0), axis=0)
                dv = np.nansum(np.where(rw < 0, vw, 0.0), axis=0)
                updn_vol20[t] = np.where(dv > 1e3, uv / dv, np.nan)
            rs_20[t] = (C[t] / C[t - 20] - 1.0) - (bm_C[t] / bm_C[t - 20] - 1.0)
            rs_63[t] = (C[t] / C[t - 63] - 1.0) - (bm_C[t] / bm_C[t - 63] - 1.0)
            h20 = np.nanmax(H[t - 19: t + 1], axis=0)
            l20 = np.nanmin(L[t - 19: t + 1], axis=0)
            dist_h20[t] = C[t] / np.where(h20 > 0, h20, np.nan) - 1.0
            dist_l20[t] = C[t] / np.where(l20 > 0, l20, np.nan) - 1.0

    new_f["parkinson_vol_20d"] = park20
    new_f["garman_klass_vol_20d"] = gk20
    new_f["ker_20d"] = ker20
    new_f["amihud_20d"] = amihud20
    new_f["updn_vol_ratio_20d"] = updn_vol20
    new_f["rs_bm_20d"] = rs_20
    new_f["rs_bm_63d"] = rs_63
    new_f["dist_high_20d"] = dist_h20
    new_f["dist_low_20d"] = dist_l20
    return new_f


def main() -> None:
    t0 = time.time()
    dates_idx, syms, arr, ca_set = v60.load_panel()
    dates = [d.strftime("%Y-%m-%d") for d in dates_idx]
    O, H, L, C = arr["O"], arr["H"], arr["L"], arr["C"]
    V = arr.get("V")
    V_tl = (V * C) if (V is not None and V.shape == C.shape) else None
    bm_C = arr["bm_C"]
    T, N = C.shape

    rf_daily, rf_ann = build_tr_rf_daily(dates)
    feats, y_ret20, y_aux, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    risk_score = v61.compute_risk_components(dates_idx, syms, arr, ca_set)["risk_score"]
    oos_idx = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]
    start_idx, end_idx = int(oos_idx[0]), int(oos_idx[-1])
    tr_idx = np.where((dates_idx >= pd.Timestamp("2020-01-02")) & (dates_idx < pd.Timestamp("2024-01-01")))[0]
    val_idx = np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2024-12-01")))[0]

    # ========== FAZ A.1: FIX RANDOM_LIQ_10SEED_MEAN SHARPE AUDIT ==========
    print("=== FAZ A: INDEPENDENT AUDIT ===")
    rng = np.random.default_rng(42)
    r_rets, r_sh0, r_sht, r_mdds, r_eqs = [], [], [], [], []
    for s in range(10):
        rp = np.where(liq_mask, rng.standard_normal((T, N)), np.nan)
        rr = run_v965_backtest(
            rp, dates, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx, end_idx,
            top_k=10, rebal_step=20, initial_capital=100_000.0, full_defense_rebalance=False,
        )
        r_rets.append(rr["ret_pct"])
        r_sh0.append(rr["sharpe_rf0"])
        r_sht.append(rr["sharpe_rf_tcmb"])
        r_mdds.append(rr["mdd_pct"])
        r_eqs.append(rr["daily_eq"])
    avg_eq = np.mean(np.stack(r_eqs, axis=0), axis=0)
    avg_dret = avg_eq[1:] / avg_eq[:-1] - 1.0
    avg_sh0 = float(np.mean(avg_dret) / max(np.std(avg_dret, ddof=1), 1e-9) * math.sqrt(252.0))
    rf_sl = rf_daily[start_idx + 1: end_idx + 1]
    avg_sht = float(np.mean(avg_dret - rf_sl) / max(np.std(avg_dret - rf_sl, ddof=1), 1e-9) * math.sqrt(252.0))
    print(f"  RANDOM_LIQ_10SEED (FIXED ROOT-CAUSE: V9.6.5 had hardcoded 0.0 placeholder!):")
    print(f"    per-seed ret_pct: mean={np.mean(r_rets):.2f}% | median={np.median(r_rets):.2f}% | min={np.min(r_rets):.2f}% | max={np.max(r_rets):.2f}%")
    print(f"    per-seed sharpe_rf0: mean={np.mean(r_sh0):.3f} | median={np.median(r_sh0):.3f} | min={np.min(r_sh0):.3f} | max={np.max(r_sh0):.3f}")
    print(f"    per-seed sharpe_tcmb: mean={np.mean(r_sht):.3f} | median={np.median(r_sht):.3f}")
    print(f"    equal-weighted AVG portfolio sharpe_rf0={avg_sh0:.3f} | sharpe_tcmb={avg_sht:.3f}")

    # ========== FAZ A.2: TCMB COMPOUNDING AUDIT ==========
    rf_cum_indep = 1.0
    cal_days_tot = 0
    for i in range(start_idx + 1, end_idx + 1):
        d0 = datetime.strptime(dates[i - 1], "%Y-%m-%d")
        d1 = datetime.strptime(dates[i], "%Y-%m-%d")
        cd = max(1, (d1 - d0).days)
        cal_days_tot += cd
        rf_cum_indep *= (1.0 + rf_ann[i]) ** (cd / 365.0)
    rf_cum_indep = (rf_cum_indep - 1.0) * 100.0
    print(f"  TCMB RF INDEPENDENT AUDIT: {cal_days_tot} calendar days across {end_idx - start_idx} steps -> {rf_cum_indep:.2f}% nominal TL (policy-rate proxy, NOT guaranteed net investor return)")

    # ========== FAZ B: LABEL ENGINEERING LAB (1, 2, 3, 5, 10, 20d NEXT-OPEN EXECUTABLE) ==========
    print("\n=== FAZ B: LABEL ENGINEERING LAB (NEXT-OPEN EXECUTABLE) ===")
    lbl_rows = []
    best_model_store = None
    for h in [1, 2, 3, 5, 10, 20]:
        y_st = np.full((T, N), np.nan)
        y_bm = np.full(T, np.nan)
        with np.errstate(all="ignore"):
            for t in range(T - h - 1):
                y_st[t] = C[t + h] / np.where(O[t + 1] > 0, O[t + 1], np.nan) - 1.0
                if np.isfinite(bm_C[t + 1]) and bm_C[t + 1] > 0 and np.isfinite(bm_C[t + h]):
                    y_bm[t] = bm_C[t + h] / bm_C[t + 1] - 1.0
        labels = {
            "ret_gt_0": np.where(np.isfinite(y_st), (y_st > 0.0).astype(float), np.nan),
            "ret_gt_cost25bp": np.where(np.isfinite(y_st), (y_st > 0.0025).astype(float), np.nan),
            "beat_bm": np.where(np.isfinite(y_st) & np.isfinite(y_bm[:, None]), (y_st > y_bm[:, None]).astype(float), np.nan),
            "pos_and_beat_bm": np.where(np.isfinite(y_st) & np.isfinite(y_bm[:, None]), ((y_st > 0.0) & (y_st > y_bm[:, None])).astype(float), np.nan),
        }
        for lname, larr in labels.items():
            X_tr, y_tr, _ = v60.build_matrix(feats, larr, liq_mask, tr_idx[::3], clip_y=1.0)
            X_va, y_va, _ = v60.build_matrix(feats, larr, liq_mask, val_idx[::3], clip_y=1.0)
            X_te, y_te, te_t = v60.build_matrix(feats, larr, liq_mask, oos_idx[::2], clip_y=1.0)
            X_tr = np.nan_to_num(X_tr); X_va = np.nan_to_num(X_va); X_te = np.nan_to_num(X_te)
            mt = np.isfinite(y_tr); X_tr, y_tr = X_tr[mt], y_tr[mt].astype(int)
            mv = np.isfinite(y_va); X_va, y_va = X_va[mv], y_va[mv].astype(int)
            me = np.isfinite(y_te); X_te, y_te, te_t = X_te[me], y_te[me].astype(int), te_t[me]
            if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
                continue
            clf = ExtraTreesClassifier(n_estimators=100, max_depth=6, min_samples_leaf=50, random_state=42, n_jobs=4)
            clf.fit(X_tr, y_tr)
            p_va = np.clip(clf.predict_proba(X_va)[:, 1], 1e-6, 1 - 1e-6)
            p_te = np.clip(clf.predict_proba(X_te)[:, 1], 1e-6, 1 - 1e-6)
            # Platt calibration strictly on val
            lv = np.log(p_va / (1.0 - p_va)).reshape(-1, 1)
            lt = np.log(p_te / (1.0 - p_te)).reshape(-1, 1)
            platt = LogisticRegression(C=1.0).fit(lv, y_va)
            p_cal = platt.predict_proba(lt)[:, 1]
            bs_m, bs_ref, bss = brier_skill_score(y_te, p_cal)
            auc = float(roc_auc_score(y_te, p_te))
            prauc = float(average_precision_score(y_te, p_te))
            # Daily Top-1, Top-3, Top-5 hit rates
            ut = np.unique(te_t)
            p1, p3, p5 = [], [], []
            for tt in ut:
                mm = te_t == tt
                if np.sum(mm) >= 10:
                    ord_i = np.argsort(-p_cal[mm])
                    p1.append(float(y_te[mm][ord_i[0]]))
                    p3.append(float(np.mean(y_te[mm][ord_i[:3]])))
                    p5.append(float(np.mean(y_te[mm][ord_i[:5]])))
            lbl_rows.append({
                "horizon_d": h, "label": lname, "base_rate": round(float(np.mean(y_te)), 4),
                "roc_auc": round(auc, 4), "pr_auc": round(prauc, 4),
                "brier_cal": round(bs_m, 4), "brier_ref": round(bs_ref, 4), "bss": round(bss, 4),
                "ece_cal": round(ece_score(y_te, p_cal), 4),
                "top1": round(float(np.mean(p1)), 4), "top3": round(float(np.mean(p3)), 4), "top5": round(float(np.mean(p5)), 4),
                "n_days": len(ut),
            })
            if h == 5 and lname == "pos_and_beat_bm":
                best_model_store = (clf, platt, X_te, y_te, te_t, p_te, p_cal, np.array(p1), np.array(p3), np.array(p5))
    df_lbl = pd.DataFrame(lbl_rows)
    df_lbl.to_csv(OUT_DIR / "v966_label_engineering_lab.csv", index=False)
    print(df_lbl.to_string(index=False))

    # ========== FAZ A.3 & A.4: BRIER SKILL SCORE + BLOCK BOOTSTRAP CI FOR TOP-1/3/5 ==========
    clf5, platt5, Xte5, yte5, tet5, praw5, pcal5, p1_arr, p3_arr, p5_arr = best_model_store
    bs_m5, bs_r5, bss5 = brier_skill_score(yte5, pcal5)
    base5 = float(np.mean(yte5))
    print(f"\n=== FAZ A: BRIER SKILL SCORE & BLOCK BOOTSTRAP 95% CI (pos_and_beat_5d, base_rate={base5:.4f}) ===")
    print(f"  Brier model={bs_m5:.4f} vs constant base-rate Brier={bs_r5:.4f} -> BSS={bss5:+.4f} ({'POSITIVE SKILL' if bss5 > 0 else 'WORSE THAN BASE-RATE'})")
    for kname, arr_k in [("Top-1", p1_arr), ("Top-3", p3_arr), ("Top-5", p5_arr)]:
        mu, lo, hi = block_bootstrap_ci(arr_k, block_len=5, n_boot=1000)
        sig = "SIGNIFICANT_GT_BASE" if lo > base5 else "NOT_SIGNIFICANT_VS_BASE"
        print(f"  {kname}: mean={mu:.4f} | 95% block-boot CI=[{lo:.4f}, {hi:.4f}] | n_days={len(arr_k)} | {sig}")

    # ========== FAZ G: CONFIDENCE ENGINE (TREE DISAGREEMENT QUINTILES) ==========
    print("\n=== FAZ G: CONFIDENCE ENGINE (ENSEMBLE TREE DISAGREEMENT) ===")
    tree_preds = np.array([tr.predict_proba(Xte5)[:, 1] for tr in clf5.estimators_])
    t_std = np.std(tree_preds, axis=0)
    qs = np.percentile(t_std, [0, 20, 40, 60, 80, 100])
    conf_rows = []
    for i in range(5):
        m = (t_std >= qs[i]) & (t_std <= qs[i + 1] if i == 4 else t_std < qs[i + 1])
        conf_rows.append({
            "quintile": f"Q{i + 1}_{'HIGH_CONF' if i == 0 else ('LOW_CONF' if i == 4 else 'MID')}",
            "mean_tree_std": round(float(np.mean(t_std[m])), 4),
            "hit_rate": round(float(np.mean(yte5[m])), 4),
            "mean_prob": round(float(np.mean(pcal5[m])), 4),
            "n": int(np.sum(m)),
        })
    df_conf = pd.DataFrame(conf_rows)
    df_conf.to_csv(OUT_DIR / "v966_confidence_quintiles.csv", index=False)
    print(df_conf.to_string(index=False))

    # ========== FAZ C: NEW FACTOR DISCOVERY (PARKINSON, GK, KER, AMIHUD, UPDN_VOL, RS) ==========
    print("\n=== FAZ C: NEW FACTOR DISCOVERY IC/ICIR (20d FORWARD RETURN, OOS) ===")
    new_f = compute_new_factors(O, H, L, C, V, bm_C)
    nf_rows = []
    for fn, farr in new_f.items():
        ics = []
        for t in oos_idx[::5]:
            m = liq_mask[t] & np.isfinite(farr[t]) & np.isfinite(y_ret20[t])
            if np.sum(m) >= 30:
                c = spearmanr(farr[t, m], y_ret20[t, m]).statistic
                if np.isfinite(c):
                    ics.append(float(c))
        mu_ic = float(np.mean(ics)) if ics else 0.0
        sd_ic = float(np.std(ics, ddof=1)) if len(ics) > 1 else 1e-9
        nf_rows.append({
            "factor": fn, "mean_rank_ic": round(mu_ic, 4),
            "icir": round(mu_ic / max(sd_ic, 1e-9), 3),
            "missing_pct": round(float(np.mean(~np.isfinite(farr[oos_idx])) * 100.0), 2),
        })
    df_nf = pd.DataFrame(nf_rows).sort_values("icir", key=abs, ascending=False)
    df_nf.to_csv(OUT_DIR / "v966_new_factors_ic.csv", index=False)
    print(df_nf.to_string(index=False))

    # Check redundancy (correlation) among V9.6.5 top volatility factors
    vol_names = ["vol_20d", "vol_63d", "downside_vol_63d", "vol_compression", "dist_high_63d"]
    avail_v = [vn for vn in vol_names if vn in feats]
    if len(avail_v) >= 2:
        t_snap = oos_idx[-25]
        mat = np.column_stack([feats[vn][t_snap] for vn in avail_v])
        mat_df = pd.DataFrame(mat, columns=avail_v).dropna()
        if len(mat_df) > 30:
            corr_df = mat_df.corr(method="spearman").round(3)
            corr_df.to_csv(OUT_DIR / "v966_vol_factor_corr.csv")
            print("\n  VOLATILITY CLUSTER SPEARMAN CORRELATION:")
            print(corr_df.to_string())

    # ========== FAZ H: DOWN-MARKET SPECIALIST (POST-HOC SEVERITY STRATIFICATION) ==========
    print("\n=== FAZ H: DOWN-MARKET SEVERITY STRATIFICATION (POST-HOC EVAL ONLY) ===")
    bm_r5 = np.full(T, np.nan)
    st_r5 = np.full((T, N), np.nan)
    with np.errstate(all="ignore"):
        for t in range(T - 6):
            bm_r5[t] = bm_C[t + 5] / bm_C[t + 1] - 1.0
            st_r5[t] = C[t + 5] / np.where(O[t + 1] > 0, O[t + 1], np.nan) - 1.0
    # Evaluate a simple LowVol + DistHigh + RS composite vs Top-5 ExtraTrees
    dm_rows = []
    park_s = new_f["parkinson_vol_20d"]
    dh_s = new_f["dist_high_20d"]
    for sev, cond in [
        ("ALL_OOS", lambda r: np.isfinite(r)),
        ("UP_MKT (bm>0)", lambda r: r > 0.0),
        ("MILD_DN (-2..0%)", lambda r: (r <= 0.0) & (r > -0.02)),
        ("SEVERE_DN (<-2%)", lambda r: r <= -0.02),
    ]:
        pos_rates, beat_rates = [], []
        n_d = 0
        for t in oos_idx[::2]:
            if t >= T - 6 or not np.isfinite(bm_r5[t]) or not cond(bm_r5[t]):
                continue
            m = liq_mask[t] & np.isfinite(park_s[t]) & np.isfinite(dh_s[t]) & np.isfinite(st_r5[t])
            if np.sum(m) < 20:
                continue
            idx_m = np.where(m)[0]
            # Rank composite: LOW parkinson vol + HIGH dist_high_20d
            r_lv = pd.Series(-park_s[t, idx_m]).rank(pct=True).values
            r_dh = pd.Series(dh_s[t, idx_m]).rank(pct=True).values
            sc = 0.6 * r_lv + 0.4 * r_dh
            top5 = idx_m[np.argsort(-sc)[:5]]
            pos_rates.append(float(np.mean(st_r5[t, top5] > 0.0)))
            beat_rates.append(float(np.mean(st_r5[t, top5] > bm_r5[t])))
            n_d += 1
        dm_rows.append({
            "regime": sev, "n_days": n_d,
            "top5_abs_pos_pct": round(float(np.mean(pos_rates) * 100.0), 1) if n_d else 0.0,
            "top5_beat_bm_pct": round(float(np.mean(beat_rates) * 100.0), 1) if n_d else 0.0,
        })
    df_dm = pd.DataFrame(dm_rows)
    df_dm.to_csv(OUT_DIR / "v966_down_market_specialist.csv", index=False)
    print(df_dm.to_string(index=False))

    # ========== FAZ I: CONTINUOUS LEARNING ENGINE (ISOLATED SQLITE) ==========
    print("\n=== FAZ I: CONTINUOUS LEARNING ENGINE ===")
    cl_db = ROOT / "data" / "v966_continuous_learning.sqlite"
    con = sqlite3.connect(cl_db)
    con.execute("""
        CREATE TABLE IF NOT EXISTS dynamic_hypotheses (
            hyp_id TEXT PRIMARY KEY,
            created_utc TEXT,
            source_evidence TEXT,
            rationale TEXT,
            test_method TEXT,
            status TEXT
        )
    """)
    now_utc = datetime.now(timezone.utc).isoformat()
    hyps = [
        ("H_V966_01_PARK_LOWVOL", now_utc, "v966_new_factors_ic.csv",
         "Parkinson/Garman-Klass intraday range volatility captures gap/tail risk better than close-to-close vol_20d.",
         "Walk-forward rank ICIR + portfolio MDD comparison vs vol_20d", "REGISTERED_FOR_CHALLENGER"),
        ("H_V966_02_ABSTENTION_K3", now_utc, "v966_label_engineering_lab.csv",
         "Concentrating to Top-1/Top-3 on calibrated ExtraTrees yields higher precision than K=10/20 under selective abstention.",
         "Block-bootstrap CI + net-of-cost replay over 2027 live forward window", "REGISTERED_FOR_CHALLENGER"),
        ("H_V966_03_LOWVOL_DH_COMP", now_utc, "v966_down_market_specialist.csv",
         "Simple 0.6*LowParkVol + 0.4*DistHigh20 rank avoids ML overfitting and speculative tail dependence.",
         "Shadow forward tracking alongside V965_LOWVOL_20D", "REGISTERED_FOR_CHALLENGER"),
    ]
    for hrow in hyps:
        con.execute("INSERT OR IGNORE INTO dynamic_hypotheses VALUES (?,?,?,?,?,?)", hrow)
    con.commit()
    n_hyp = con.execute("SELECT COUNT(*) FROM dynamic_hypotheses").fetchone()[0]
    con.close()
    print(f"  v966_continuous_learning.sqlite: dynamic_hypotheses={n_hyp} (isolated from frozen production model)")

    # ========== FAZ L: IDEMPOTENT DAILY WORKFLOW CHECK ==========
    reg_db = ROOT / "data" / "v965_production_registry.sqlite"
    con_r = sqlite3.connect(reg_db)
    n_mod = con_r.execute("SELECT COUNT(*) FROM model_registry").fetchone()[0]
    n_fp = con_r.execute("SELECT COUNT(*) FROM forward_predictions").fetchone()[0]
    n_pend = con_r.execute("SELECT COUNT(*) FROM forward_predictions WHERE status='PENDING_FUTURE_BARS'").fetchone()[0]
    con_r.close()

    summary = {
        "version": "V9.6.6",
        "benchmark_label": BENCHMARK_TAG,
        "champion_promoted": 0,
        "random_10seed_sharpe_rf0_mean": round(float(np.mean(r_sh0)), 3),
        "random_10seed_avg_port_sharpe_rf0": round(avg_sh0, 3),
        "random_10seed_avg_port_sharpe_tcmb": round(avg_sht, 3),
        "tcmb_rf_indep_cum_pct": round(rf_cum_indep, 2),
        "brier_model_posbeat5": round(bs_m5, 4),
        "brier_ref_base_rate": round(bs_r5, 4),
        "brier_skill_score_posbeat5": round(bss5, 4),
        "top1_ci95": [round(x, 4) for x in block_bootstrap_ci(p1_arr, 5, 1000)],
        "top3_ci95": [round(x, 4) for x in block_bootstrap_ci(p3_arr, 5, 1000)],
        "top5_ci95": [round(x, 4) for x in block_bootstrap_ci(p5_arr, 5, 1000)],
        "production_registry_models": n_mod,
        "production_forward_pending": n_pend,
        "production_forward_total": n_fp,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "v966_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE V9.6.6 in {summary['elapsed_sec']}s | champion_promoted=0")


if __name__ == "__main__":
    main()
