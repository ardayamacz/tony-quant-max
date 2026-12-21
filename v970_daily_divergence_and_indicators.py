"""XTONY QUANT MAX V9.7.0 — 1–20d Positive Divergence, Expanded Indicators, Ablation, Min-Factor Sensitivity,
ML Specialists (1–3d), Confidence Calibration, Adaptive Top-K & 10,000-Draw Bootstrap."""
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
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score


import v960_alpha_ml_and_perf as v60
from v967_aligned_lab import bh_fdr, compute_aligned_labels, compute_rsi
from v968_core_and_research import build_prediction_matrix, compute_ema, null_centered_block_bootstrap
from v969_full_coverage_and_exec import by_fdr, compute_dynamic_weighted_score, holm_bonferroni

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BENCHMARK_TAG = "REUSED_HISTORICAL_BENCHMARK"


def compute_extra_indicators(O: np.ndarray, H: np.ndarray, L: np.ndarray, C: np.ndarray, V: np.ndarray) -> dict[str, np.ndarray]:
    """Expanded causal indicator families beyond V9.6.9 10F set."""
    T, N = C.shape
    out: dict[str, np.ndarray] = {}
    with np.errstate(all="ignore"):
        # MACD histogram (12, 26, 9)
        ema12 = compute_ema(C, 12)
        ema26 = compute_ema(C, 26)
        macd = ema12 - ema26
        sig9 = compute_ema(macd, 9)
        out["macd_hist_12_26_9"] = (macd - sig9) / np.where(C > 0, C, np.nan)

        # ROC multi-horizon
        for p in [5, 10, 20, 63]:
            roc = np.full((T, N), np.nan)
            roc[p:] = C[p:] / np.where(C[:-p] > 0, C[:-p], np.nan) - 1.0
            out[f"roc_{p}d"] = roc

        # Bollinger %B (20d, 2 sigma)
        bb = np.full((T, N), np.nan)
        for t in range(19, T):
            w = C[t - 19: t + 1]
            mu = np.nanmean(w, axis=0)
            sd = np.nanstd(w, axis=0, ddof=1)
            bb[t] = (C[t] - (mu - 2.0 * sd)) / np.where(sd > 0, 4.0 * sd, np.nan)
        out["bb_pctb_20d"] = bb

        # Garman-Klass volatility (20d)
        hl = np.log(np.where((H > 0) & (L > 0), H / L, np.nan))
        co = np.log(np.where((C > 0) & (O > 0), C / O, np.nan))
        gk_d = 0.5 * (hl ** 2) - (2.0 * math.log(2.0) - 1.0) * (co ** 2)
        gk20 = np.full((T, N), np.nan)
        for t in range(19, T):
            gk20[t] = np.sqrt(np.maximum(0.0, np.nanmean(gk_d[t - 19: t + 1], axis=0)))
        out["vol_gk_20d"] = gk20

        # Chaikin Money Flow (20d)
        mfm = ((C - L) - (H - C)) / np.where((H - L) > 0, H - L, np.nan)
        mfv = mfm * np.where(np.isfinite(V) & (V > 0), V, np.nan)
        cmf = np.full((T, N), np.nan)
        for t in range(19, T):
            cmf[t] = np.nansum(mfv[t - 19: t + 1], axis=0) / np.where(np.nansum(V[t - 19: t + 1], axis=0) > 0, np.nansum(V[t - 19: t + 1], axis=0), np.nan)
        out["cmf_20d"] = cmf

        # Volume Z-score (20d)
        vz = np.full((T, N), np.nan)
        for t in range(19, T):
            vw = V[t - 19: t + 1]
            vmu = np.nanmean(vw, axis=0)
            vsd = np.nanstd(vw, axis=0, ddof=1)
            vz[t] = (V[t] - vmu) / np.where(vsd > 0, vsd, np.nan)
        out["vol_z_20d"] = vz

        # RSI 14d (reference verified in v967)
        out["rsi_14d"] = compute_rsi(C, 14)

    return out


def _ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(y_true[m])) - float(np.mean(y_prob[m])))
    return float(ece)


def main() -> None:
    import lightgbm as lgb
    import xgboost as xgb
    t0 = time.time()
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    T, N = C.shape

    base_feats, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    extra_feats = compute_extra_indicators(O, H, L, C, V)
    all_feats = {**base_feats, **extra_feats}

    # Chronological splits (strictly causal)
    val_days_5 = [int(t) for t in np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2024-12-01")))[0] if t + 5 < T]
    oos_days_all = [int(t) for t in np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]]

    # 1. Multi-Horizon Positive Divergence (1, 2, 3, 5, 10, 20d) with ALL 5 target definitions
    print("=== 1. MULTI-HORIZON POSITIVE DIVERGENCE (h=1,2,3,5,10,20) ===")
    clean_10 = ["vol_20d", "vol_63d", "down_day_vol_accum_21d", "downside_vol_63d", "vol_compression",
                "mom_5d", "amihud_liq_20d", "dist_high_63d", "trend_efficiency_21d", "rev_5d_vs_63d"]
    lbl5_val = compute_aligned_labels(O, C, bm_O, bm_C, horizon=5)
    signs_val: dict[str, float] = {}
    for fn in clean_10:
        ics = []
        for t in val_days_5:
            m = liq_mask[t] & np.isfinite(base_feats[fn][t]) & np.isfinite(lbl5_val["excess"][t])
            if np.sum(m) >= 30:
                c = spearmanr(base_feats[fn][t, m], lbl5_val["excess"][t, m]).statistic
                if np.isfinite(c):
                    ics.append(float(c))
        signs_val[fn] = 1.0 if (np.mean(ics) if ics else 0.0) >= 0 else -1.0
    eq_w = {fn: 1.0 / len(clean_10) for fn in clean_10}

    mh_rows = []
    for h in [1, 2, 3, 5, 10, 20]:
        lbl = compute_aligned_labels(O, C, bm_O, bm_C, horizon=h)
        ye, ya, bm = lbl["excess"], lbl["st_ret"], lbl["bm_ret"]
        h_days = [t for t in oos_days_all if t + h < T and np.isfinite(bm[t])]
        cost_rt = 0.0025
        ics, d_bm, p_abs, p_nabs, p_beat, p_joint, p_njoint = [], [], [], [], [], [], []
        for t in h_days:
            s_ok, sc, _ = compute_dynamic_weighted_score(base_feats, clean_10, signs_val, eq_w, liq_mask, t, min_factors=3)
            fin = np.isfinite(sc) & np.isfinite(ye[t, s_ok]) & np.isfinite(ya[t, s_ok])
            if np.sum(fin) < 30:
                continue
            sc_f, ye_f, ya_f = sc[fin], ye[t, s_ok][fin], ya[t, s_ok][fin]
            c = spearmanr(sc_f, ye_f).statistic
            if not np.isfinite(c):
                continue
            ics.append(float(c))
            d_bm.append(float(bm[t]))
            ord5 = np.argsort(-sc_f)[:5]
            ma, me = float(np.mean(ya_f[ord5])), float(np.mean(ye_f[ord5]))
            p_abs.append(ma > 0.0)
            p_nabs.append((ma - cost_rt) > 0.0)
            p_beat.append(me > 0.0)
            p_joint.append((ma > 0.0) and (me > 0.0))
            p_njoint.append(((ma - cost_rt) > 0.0) and ((me - cost_rt) > 0.0))

        bm_a = np.array(d_bm)
        down_m = bm_a <= 0.0
        sev_m = bm_a <= -0.02
        ic_a = np.array(ics)
        mh_rows.append({
            "horizon_d": h,
            "oos_days": len(ic_a),
            "oos_ic": round(float(np.mean(ic_a)), 5),
            "oos_icir": round(float(np.mean(ic_a) / max(np.std(ic_a, ddof=1), 1e-9)), 4),
            "top5_abs_pos": round(float(np.mean(p_abs)), 4),
            "top5_net_abs_25bps": round(float(np.mean(p_nabs)), 4),
            "top5_beat_bm": round(float(np.mean(p_beat)), 4),
            "top5_joint_pos_beat": round(float(np.mean(p_joint)), 4),
            "top5_net_joint_25bps": round(float(np.mean(p_njoint)), 4),
            "down_days": int(np.sum(down_m)),
            "down_abs_pos": round(float(np.mean(np.array(p_abs)[down_m])), 4) if np.any(down_m) else 0.0,
            "down_beat_bm": round(float(np.mean(np.array(p_beat)[down_m])), 4) if np.any(down_m) else 0.0,
            "severe_days": int(np.sum(sev_m)),
            "severe_abs_pos": round(float(np.mean(np.array(p_abs)[sev_m])), 4) if np.any(sev_m) else 0.0,
            "severe_beat_bm": round(float(np.mean(np.array(p_beat)[sev_m])), 4) if np.any(sev_m) else 0.0,
        })
    df_mh = pd.DataFrame(mh_rows)
    df_mh.to_csv(OUT_DIR / "v970_multi_horizon_divergence.csv", index=False)
    print(df_mh[["horizon_d", "oos_days", "oos_icir", "top5_beat_bm", "top5_joint_pos_beat", "down_abs_pos", "down_beat_bm", "severe_abs_pos"]].to_string(index=False))

    # 2. Minimum-Factor Sensitivity (min_factors = 3..10) on 5d OOS
    print("\n=== 2. MIN-FACTOR SENSITIVITY (3..10) ===")
    lbl5 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=5)
    oos5 = [t for t in oos_days_all if t + 5 < T and np.isfinite(lbl5["bm_ret"][t])]
    mf_rows = []
    for mf in range(3, 11):
        ics, t5b, d_abs, avg_f, sc_stds, stock_covs = [], [], [], [], [], []
        for t in oos5:
            s_ok, sc, cnt = compute_dynamic_weighted_score(base_feats, clean_10, signs_val, eq_w, liq_mask, t, min_factors=mf)
            fin = np.isfinite(sc) & np.isfinite(lbl5["excess"][t, s_ok])
            tot_liq = max(int(np.sum(liq_mask[t])), 1)
            if np.sum(fin) < 30:
                continue
            sc_f, ye_f, ya_f = sc[fin], lbl5["excess"][t, s_ok][fin], lbl5["st_ret"][t, s_ok][fin]
            c = spearmanr(sc_f, ye_f).statistic
            if not np.isfinite(c):
                continue
            ics.append(float(c))
            avg_f.append(float(np.mean(cnt[fin])))
            sc_stds.append(float(np.std(sc_f)))
            stock_covs.append(float(np.sum(fin)) / tot_liq)
            ord5 = np.argsort(-sc_f)[:5]
            t5b.append(float(np.mean(ye_f[ord5])) > 0.0)
            if lbl5["bm_ret"][t] <= 0.0:
                d_abs.append(float(np.mean(ya_f[ord5])) > 0.0)
        ia = np.array(ics)
        mf_rows.append({
            "min_factors": mf,
            "oos_days": len(ia),
            "day_coverage_pct": round(100.0 * len(ia) / len(oos5), 2),
            "avg_stock_cov_pct": round(100.0 * float(np.mean(stock_covs)), 2) if stock_covs else 0.0,
            "avg_factors_used": round(float(np.mean(avg_f)), 2) if avg_f else 0.0,
            "oos_icir": round(float(np.mean(ia) / max(np.std(ia, ddof=1), 1e-9)), 4) if len(ia) > 1 else 0.0,
            "top5_beat_bm": round(float(np.mean(t5b)), 4) if t5b else 0.0,
            "down_abs_pos": round(float(np.mean(d_abs)), 4) if d_abs else 0.0,
            "mean_score_std": round(float(np.mean(sc_stds)), 4) if sc_stds else 0.0,
        })
    df_mf = pd.DataFrame(mf_rows)
    df_mf.to_csv(OUT_DIR / "v970_min_factor_sensitivity.csv", index=False)
    print(df_mf.to_string(index=False))

    # 3. Expanded Indicator Research (ALL base + extra indicators across h=1 and h=5)
    print("\n=== 3. EXPANDED INDICATOR UNIVERSE (h=1 & h=5) ===")
    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    oos1 = [t for t in oos_days_all if t + 1 < T and np.isfinite(lbl1["bm_ret"][t])]
    ind_rows = []
    for fn, farr in all_feats.items():
        for h_name, y_h, d_h in [("1d", lbl1["excess"], oos1), ("5d", lbl5["excess"], oos5)]:
            ics = []
            for t in d_h:
                m = liq_mask[t] & np.isfinite(farr[t]) & np.isfinite(y_h[t])
                if np.sum(m) >= 30:
                    c = spearmanr(farr[t, m], y_h[t, m]).statistic
                    if np.isfinite(c):
                        ics.append(float(c))
            ia = np.array(ics)
            mu = float(np.mean(ia)) if len(ia) else 0.0
            sd = float(np.std(ia, ddof=1)) if len(ia) > 1 else 1e-9
            ind_rows.append({
                "indicator": fn, "horizon": h_name, "oos_days": len(ia),
                "oos_ic": round(mu, 5), "oos_icir": round(mu / max(sd, 1e-9), 4),
                "abs_icir": round(abs(mu / max(sd, 1e-9)), 4),
            })
    df_ind = pd.DataFrame(ind_rows).sort_values(["horizon", "abs_icir"], ascending=[True, False])
    df_ind.to_csv(OUT_DIR / "v970_indicator_research.csv", index=False)
    print(f"  Evaluated {len(all_feats)} indicators across 1d & 5d ({len(df_ind)} rows). Top 5 (1d):")
    print(df_ind[df_ind["horizon"] == "1d"].head(5).to_string(index=False))

    # 4. Single-Factor Ablation on EQUAL_10F_CLEAN_95PCT + Vol Redundancy Matrix
    print("\n=== 4. SINGLE-FACTOR ABLATION (LEAVE-ONE-OUT ON CLEAN 10F) ===")
    base_ics = []
    for t in oos5:
        s_ok, sc, _ = compute_dynamic_weighted_score(base_feats, clean_10, signs_val, eq_w, liq_mask, t, min_factors=3)
        fin = np.isfinite(sc) & np.isfinite(lbl5["excess"][t, s_ok])
        if np.sum(fin) >= 30:
            c = spearmanr(sc[fin], lbl5["excess"][t, s_ok][fin]).statistic
            if np.isfinite(c):
                base_ics.append(float(c))
    base_ic_a = np.array(base_ics)
    base_icir = float(np.mean(base_ic_a) / max(np.std(base_ic_a, ddof=1), 1e-9))

    abl_rows = []
    for drop_fn in clean_10:
        sub = [f for f in clean_10 if f != drop_fn]
        sw = {f: 1.0 / len(sub) for f in sub}
        s_ics = []
        for t in oos5:
            s_ok, sc, _ = compute_dynamic_weighted_score(base_feats, sub, signs_val, sw, liq_mask, t, min_factors=3)
            fin = np.isfinite(sc) & np.isfinite(lbl5["excess"][t, s_ok])
            if np.sum(fin) >= 30:
                c = spearmanr(sc[fin], lbl5["excess"][t, s_ok][fin]).statistic
                if np.isfinite(c):
                    s_ics.append(float(c))
        sa = np.array(s_ics)
        sub_icir = float(np.mean(sa) / max(np.std(sa, ddof=1), 1e-9))
        abl_rows.append({
            "dropped_factor": drop_fn,
            "base_icir": round(base_icir, 4),
            "ablated_icir": round(sub_icir, 4),
            "delta_icir_when_dropped": round(sub_icir - base_icir, 4),
            "incremental_contribution": "HURTS_WHEN_DROPPED" if sub_icir < base_icir else "REDUNDANT_OR_DRAG",
        })
    df_abl = pd.DataFrame(abl_rows).sort_values("delta_icir_when_dropped")
    df_abl.to_csv(OUT_DIR / "v970_factor_ablation.csv", index=False)
    print(df_abl.to_string(index=False))

    # 5. 10,000-Draw Null-Centered Block Bootstrap on Final Top Candidate (EQUAL_10F_CLEAN_95PCT)
    print("\n=== 5. HIGH-PRECISION BOOTSTRAP (n_boot=10,000) ===")
    bb_10k = null_centered_block_bootstrap(base_ic_a, block_len=5, n_boot=10000, seed=42)
    print("  EQUAL_10F_CLEAN_95PCT 5d IC (10,000 draws):", bb_10k)

    # 6. 1-Day ML Specialist Models + Confidence Calibration + Adaptive Top-K Frontier
    print("\n=== 6. 1-DAY ML SPECIALISTS, CONFIDENCE CALIBRATION & ADAPTIVE TOP-K ===")
    ml_cols = [fn for fn in all_feats.keys() if fn not in ("asymmetric_beta_63d", "downside_beta_63d", "dd_resilience_63d")]
    ml_dict = {fn: all_feats[fn] for fn in ml_cols}
    tr_idx = np.where((dates_idx >= pd.Timestamp("2022-01-03")) & (dates_idx < pd.Timestamp("2024-01-01")))[0]
    va_idx = np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2024-12-01")))[0]
    oo_idx = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]

    def make_xy(t_arr: np.ndarray, step: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t_sub = t_arr[::step]
        X, ti, si = build_prediction_matrix(ml_dict, liq_mask, t_sub)
        ye = lbl1["excess"][ti, si]
        ya = lbl1["st_ret"][ti, si]
        ok = np.isfinite(ye) & np.isfinite(ya)
        X, ti, si, ye, ya = X[ok], ti[ok], si[ok], ye[ok], ya[ok]
        y_bin = ((ya > 0.0) & (ye > 0.0)).astype(int)  # JOINT positive & beat!
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), y_bin, ti, ye, ya

    X_tr, y_tr, _, _, _ = make_xy(tr_idx, step=2)
    X_va, y_va, _, _, _ = make_xy(va_idx, step=2)
    X_oo, y_oo, t_oo, ye_oo, ya_oo = make_xy(oo_idx, step=1)

    models = {
        "EXTRA_TREES_1D": ExtraTreesClassifier(n_estimators=120, max_depth=8, min_samples_leaf=40, n_jobs=-1, random_state=42),
        "RANDOM_FOREST_1D": RandomForestClassifier(n_estimators=120, max_depth=8, min_samples_leaf=40, n_jobs=-1, random_state=42),
        "LOGISTIC_1D": LogisticRegression(C=0.05, max_iter=200),
        "HIST_GBM_1D": HistGradientBoostingClassifier(max_iter=100, max_depth=4, learning_rate=0.05, random_state=42),
        "LIGHTGBM_1D": lgb.LGBMClassifier(n_estimators=120, max_depth=4, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=42, verbose=-1, n_jobs=-1),
        "XGBOOST_1D": xgb.XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, random_state=42, verbosity=0, n_jobs=-1),
    }

    ml_rows = []
    oo_probs: dict[str, np.ndarray] = {}
    va_probs: dict[str, np.ndarray] = {}
    base_rate_tr = float(np.mean(y_tr))
    base_brier = float(brier_score_loss(y_oo, np.full_like(y_oo, base_rate_tr, dtype=np.float64)))

    for mname, clf in models.items():
        clf.fit(X_tr, y_tr)
        pv = clf.predict_proba(X_va)[:, 1]
        po = clf.predict_proba(X_oo)[:, 1]
        va_probs[mname] = pv
        oo_probs[mname] = po

        # Platt & Isotonic calibration fit STRICTLY on VAL
        platt = LogisticRegression()
        platt.fit(pv.reshape(-1, 1), y_va)
        po_platt = platt.predict_proba(po.reshape(-1, 1))[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(pv, y_va)
        po_iso = iso.predict(po)

        auc = float(roc_auc_score(y_oo, po))
        b_raw = float(brier_score_loss(y_oo, po))
        b_pl = float(brier_score_loss(y_oo, po_platt))
        b_is = float(brier_score_loss(y_oo, po_iso))
        bss_pl = 1.0 - b_pl / max(base_brier, 1e-12)
        ece_pl = _ece(y_oo, po_platt)

        ml_rows.append({
            "model": mname, "target": "1d_JOINT_POS_AND_BEAT",
            "n_features": X_tr.shape[1], "oos_rows": len(y_oo),
            "roc_auc": round(auc, 4),
            "brier_raw": round(b_raw, 5), "brier_platt": round(b_pl, 5), "brier_iso": round(b_is, 5),
            "causal_bss_platt": round(bss_pl, 5), "ece_platt": round(ece_pl, 5),
        })

    # Ensemble average (calibrated probabilities)
    ens_po = np.mean([oo_probs[k] for k in oo_probs], axis=0)
    ens_pv = np.mean([va_probs[k] for k in va_probs], axis=0)
    pl_e = LogisticRegression().fit(ens_pv.reshape(-1, 1), y_va)
    ens_pl = pl_e.predict_proba(ens_po.reshape(-1, 1))[:, 1]
    ml_rows.append({
        "model": "ENSEMBLE_6M_1D", "target": "1d_JOINT_POS_AND_BEAT",
        "n_features": X_tr.shape[1], "oos_rows": len(y_oo),
        "roc_auc": round(float(roc_auc_score(y_oo, ens_po)), 4),
        "brier_raw": round(float(brier_score_loss(y_oo, ens_po)), 5),
        "brier_platt": round(float(brier_score_loss(y_oo, ens_pl)), 5),
        "brier_iso": round(float(brier_score_loss(y_oo, ens_pl)), 5),
        "causal_bss_platt": round(1.0 - float(brier_score_loss(y_oo, ens_pl)) / max(base_brier, 1e-12), 5),
        "ece_platt": round(_ece(y_oo, ens_pl), 5),
    })
    df_ml = pd.DataFrame(ml_rows).sort_values("roc_auc", ascending=False)
    df_ml.to_csv(OUT_DIR / "v970_ml_specialists_1d.csv", index=False)
    print(df_ml.to_string(index=False))

    # Confidence Calibration Quintiles for ENSEMBLE_6M_1D
    qs = np.quantile(ens_pl, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    conf_rows = []
    for i in range(5):
        m = (ens_pl >= qs[i]) & (ens_pl <= qs[i + 1] if i == 4 else ens_pl < qs[i + 1])
        conf_rows.append({
            "quintile": f"Q{i+1}", "n_rows": int(np.sum(m)),
            "pred_mean": round(float(np.mean(ens_pl[m])), 4),
            "actual_joint_rate": round(float(np.mean(y_oo[m])), 4),
            "mean_1d_abs": round(float(np.mean(ya_oo[m])), 5),
            "mean_1d_excess": round(float(np.mean(ye_oo[m])), 5),
        })
    df_conf = pd.DataFrame(conf_rows)
    df_conf.to_csv(OUT_DIR / "v970_confidence_calibration.csv", index=False)
    print("\nConfidence Calibration Quintiles (ENSEMBLE_6M_1D):")
    print(df_conf.to_string(index=False))

    # Adaptive Top-K Coverage-Precision Frontier (K = 1, 2, 3, 5, 7, 10, 15, 20 + Adaptive threshold)
    unique_t = np.unique(t_oo)
    tk_rows = []
    for K in [1, 2, 3, 5, 7, 10, 15, 20]:
        j_hits, b_hits, abs_hits, ex_means, active_days = [], [], [], [], 0
        for td in unique_t:
            m = t_oo == td
            p_d, ye_d, ya_d = ens_pl[m], ye_oo[m], ya_oo[m]
            if len(p_d) < K:
                continue
            active_days += 1
            o_k = np.argsort(-p_d)[:K]
            j_hits.append(float(np.mean((ya_d[o_k] > 0.0) & (ye_d[o_k] > 0.0))))
            b_hits.append(float(np.mean(ye_d[o_k] > 0.0)))
            abs_hits.append(float(np.mean(ya_d[o_k] > 0.0)))
            ex_means.append(float(np.mean(ye_d[o_k])))
        tk_rows.append({
            "policy": f"FIXED_TOP_{K}", "active_days": active_days,
            "day_coverage_pct": round(100.0 * active_days / max(len(unique_t), 1), 2),
            "stock_joint_rate": round(float(np.mean(j_hits)), 4),
            "stock_beat_rate": round(float(np.mean(b_hits)), 4),
            "stock_abs_pos_rate": round(float(np.mean(abs_hits)), 4),
            "mean_1d_excess": round(float(np.mean(ex_means)), 5),
        })
    # Adaptive: only pick stocks above VAL 95th percentile (can produce Top-0 days!)
    thr = float(np.quantile(pl_e.predict_proba(ens_pv.reshape(-1, 1))[:, 1], 0.95))
    j_hits, b_hits, abs_hits, ex_means, active_days, zero_days = [], [], [], [], 0, 0
    for td in unique_t:
        m = t_oo == td
        p_d, ye_d, ya_d = ens_pl[m], ye_oo[m], ya_oo[m]
        sel = np.where(p_d >= thr)[0]
        if len(sel) == 0:
            zero_days += 1
            continue
        active_days += 1
        sel = sel[np.argsort(-p_d[sel])[:5]]
        j_hits.append(float(np.mean((ya_d[sel] > 0.0) & (ye_d[sel] > 0.0))))
        b_hits.append(float(np.mean(ye_d[sel] > 0.0)))
        abs_hits.append(float(np.mean(ya_d[sel] > 0.0)))
        ex_means.append(float(np.mean(ye_d[sel])))
    tk_rows.append({
        "policy": "ADAPTIVE_VAL_P95_CAP5", "active_days": active_days,
        "day_coverage_pct": round(100.0 * active_days / max(len(unique_t), 1), 2),
        "stock_joint_rate": round(float(np.mean(j_hits)), 4) if j_hits else 0.0,
        "stock_beat_rate": round(float(np.mean(b_hits)), 4) if b_hits else 0.0,
        "stock_abs_pos_rate": round(float(np.mean(abs_hits)), 4) if abs_hits else 0.0,
        "mean_1d_excess": round(float(np.mean(ex_means)), 5) if ex_means else 0.0,
    })
    df_tk = pd.DataFrame(tk_rows)
    df_tk.to_csv(OUT_DIR / "v970_adaptive_topk_frontier.csv", index=False)
    print("\nAdaptive Top-K Coverage-Precision Frontier (1d):")
    print(df_tk.to_string(index=False))

    # Save master JSON
    summary = {
        "version": "V9.7.0",
        "benchmark_tag": BENCHMARK_TAG,
        "elapsed_sec": round(time.time() - t0, 2),
        "n_indicators_evaluated": len(all_feats),
        "bootstrap_10k_equal_10f_clean": bb_10k,
        "base_icir_clean_10f": round(base_icir, 4),
        "adaptive_val_p95_threshold": round(thr, 4),
        "adaptive_zero_days": zero_days,
        "best_1d_ml_model": df_ml.iloc[0].to_dict(),
        "catboost_note": "NOT_INSTALLED_IN_OFFLINE_ENV (did not block 6 other ML families)",
    }
    (OUT_DIR / "v970_research_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE in {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
