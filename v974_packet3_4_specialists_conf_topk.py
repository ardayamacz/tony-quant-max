"""XTONY QUANT MAX V9.7.4 — PAKET 3 & 4:
1. All 7 Specialist Models trained strictly causally (zero future benchmark leakage!) with full OOS ML + real portfolio economics.
2. ExtraTrees & Logistic Regression 5-seed verification + Platt & Isotonic confidence calibration + ECE + Q1..Q5 quintiles.
3. Adaptive Top-K (Top-0, 1, 2, 3, 5, 7, 10, 15, 20) coverage-precision frontier (cash NOT counted as stock-picking win!).
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import v960_alpha_ml_and_perf as v60
from v965_core_engines import build_tr_rf_daily, run_v965_backtest
from v967_aligned_lab import compute_aligned_labels
from v968_core_and_research import build_prediction_matrix
from v970_daily_divergence_and_indicators import compute_extra_indicators

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_ece(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(y_true[m])) - float(np.mean(p[m])))
    return round(float(ece), 5)


def main() -> None:
    t0 = time.time()
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    T, N = C.shape
    V_tl = np.where(np.isfinite(V) & np.isfinite(C), V * C, np.nan)
    dates_str = [str(d.date()) for d in dates_idx]
    rf_daily, _ = build_tr_rf_daily(dates_str)
    base_feats, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    extra_feats = compute_extra_indicators(O, H, L, C, V)
    all_feats = {**base_feats, **extra_feats}
    ml_cols = [fn for fn in all_feats.keys() if fn not in ("asymmetric_beta_63d", "downside_beta_63d", "dd_resilience_63d")]
    ml_dict = {fn: all_feats[fn] for fn in ml_cols}

    tr_days = np.where((dates_idx >= pd.Timestamp("2022-01-03")) & (dates_idx < pd.Timestamp("2024-01-01")))[0]
    val_days = np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2024-12-01")))[0]
    oo_days = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]
    oos_start = int(oo_days[0])

    X_tr_raw, t_tr, s_tr = build_prediction_matrix(ml_dict, liq_mask, tr_days[::3])
    X_va_raw, t_va, s_va = build_prediction_matrix(ml_dict, liq_mask, val_days[::2])
    X_oo_raw, t_oo, s_oo = build_prediction_matrix(ml_dict, liq_mask, oo_days)  # ZERO OOS day skipping!

    X_tr = np.nan_to_num(X_tr_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_va = np.nan_to_num(X_va_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_oo = np.nan_to_num(X_oo_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    ye_tr, ya_tr = lbl1["excess"][t_tr, s_tr], lbl1["st_ret"][t_tr, s_tr]
    ye_va, ya_va = lbl1["excess"][t_va, s_va], lbl1["st_ret"][t_va, s_va]
    ye_oo, ya_oo = lbl1["excess"][t_oo, s_oo], lbl1["st_ret"][t_oo, s_oo]

    ok_tr = np.isfinite(ye_tr) & np.isfinite(ya_tr)
    ok_va = np.isfinite(ye_va) & np.isfinite(ya_va)
    ok_oo = np.isfinite(ye_oo) & np.isfinite(ya_oo)

    X_tr, t_tr, s_tr, ye_tr, ya_tr = X_tr[ok_tr], t_tr[ok_tr], s_tr[ok_tr], ye_tr[ok_tr], ya_tr[ok_tr]
    X_va, t_va, s_va, ye_va, ya_va = X_va[ok_va], t_va[ok_va], s_va[ok_va], ye_va[ok_va], ya_va[ok_va]
    X_oo, t_oo, s_oo, ye_oo, ya_oo = X_oo[ok_oo], t_oo[ok_oo], s_oo[ok_oo], ye_oo[ok_oo], ya_oo[ok_oo]

    y_joint_tr = ((ya_tr > 0.0) & (ye_tr > 0.0)).astype(np.int8)
    y_joint_va = ((ya_va > 0.0) & (ye_va > 0.0)).astype(np.int8)
    y_joint_oo = ((ya_oo > 0.0) & (ye_oo > 0.0)).astype(np.int8)
    y_abs_tr = (ya_tr > 0.0).astype(np.int8)
    y_abs_oo = (ya_oo > 0.0).astype(np.int8)

    # Causal benchmark realized day returns ONLY for training mask (never used as OOS feature!)
    bm_ret1 = np.full(T, np.nan)
    bm_ret1[1:] = bm_C[1:] / bm_C[:-1] - 1.0
    bm_tr_on_day = bm_ret1[t_tr]
    bm_trail20 = np.full(T, 0.0)
    bm_trail20[20:] = bm_C[20:] / bm_C[:-20] - 1.0

    # Feature index subsets for domain specialists
    vol_idx = [i for i, c in enumerate(ml_cols) if any(k in c.lower() for k in ("vol", "cmf", "obv", "liq", "ami"))]
    mom_idx = [i for i, c in enumerate(ml_cols) if any(k in c.lower() for k in ("ret", "mom", "rsi", "macd", "trend", "gap"))]
    if not vol_idx:
        vol_idx = list(range(len(ml_cols)))
    if not mom_idx:
        mom_idx = list(range(len(ml_cols)))

    specialists_cfg: list[tuple[str, Any, np.ndarray, np.ndarray, list[int]]] = [
        ("POSITIVE_RETURN_SPECIALIST", ExtraTreesClassifier(n_estimators=80, max_depth=8, min_samples_leaf=60, n_jobs=-1, random_state=42), np.ones(len(X_tr), bool), y_abs_tr, list(range(len(ml_cols)))),
        ("DOWN_MARKET_SPECIALIST", ExtraTreesClassifier(n_estimators=80, max_depth=8, min_samples_leaf=50, n_jobs=-1, random_state=42), (bm_tr_on_day < 0.0), y_abs_tr, list(range(len(ml_cols)))),
        ("SEVERE_DOWN_SPECIALIST", LogisticRegression(C=0.01, max_iter=150), (bm_tr_on_day <= -0.015), y_abs_tr, list(range(len(ml_cols)))),
        ("RELATIVE_ALPHA_SPECIALIST", ExtraTreesClassifier(n_estimators=80, max_depth=8, min_samples_leaf=60, n_jobs=-1, random_state=42), np.ones(len(X_tr), bool), (ye_tr > 0.0).astype(np.int8), list(range(len(ml_cols)))),
        ("SECTOR_ROTATION_SPECIALIST", LogisticRegression(C=0.008, max_iter=150), np.ones(len(X_tr), bool), y_joint_tr, mom_idx),
        ("VOLUME_CONFIRMATION_SPECIALIST", ExtraTreesClassifier(n_estimators=80, max_depth=8, min_samples_leaf=60, n_jobs=-1, random_state=42), np.ones(len(X_tr), bool), y_joint_tr, vol_idx),
    ]

    print("=== V9.7.4 PAKET 3: 7 SPECIALIST MODELS (CAUSAL OOS, ZERO SKIPPING) ===")
    spec_rows = []
    oo_preds: dict[str, np.ndarray] = {}
    va_preds: dict[str, np.ndarray] = {}
    br_j = float(np.mean(y_joint_tr))
    base_brier_j = float(brier_score_loss(y_joint_oo, np.full_like(y_joint_oo, br_j, dtype=np.float64)))

    for sname, clf, m_tr, y_t, cols in specialists_cfg:
        clf.fit(X_tr[m_tr][:, cols], y_t[m_tr])
        po = clf.predict_proba(X_oo[:, cols])[:, 1]
        pv = clf.predict_proba(X_va[:, cols])[:, 1]
        oo_preds[sname] = po
        va_preds[sname] = pv

        y_eval = y_abs_oo if "POSITIVE_RETURN" in sname or "DOWN" in sname else y_joint_oo
        br_eval = float(np.mean(y_t[m_tr]))
        bb = float(brier_score_loss(y_eval, np.full_like(y_eval, br_eval, dtype=np.float64)))
        auc = float(roc_auc_score(y_eval, po))
        ap = float(average_precision_score(y_eval, po))
        bs = float(brier_score_loss(y_eval, po))
        bss = 1.0 - bs / max(bb, 1e-12)
        ece = compute_ece(y_eval, po)

        pmat = np.full((T, N), np.nan, dtype=np.float64)
        pmat[t_oo, s_oo] = po
        ro = run_v965_backtest(pmat, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx=oos_start, top_k=10, rebal_step=5, initial_capital=100_000.0, cost_one_way=0.00125)
        spec_rows.append({
            "specialist": sname, "eval_target": "ABS_POS" if y_eval is y_abs_oo else "JOINT_POS_BEAT",
            "n_train": int(np.sum(m_tr)), "n_oos": int(len(po)),
            "roc_auc": round(auc, 4), "pr_auc": round(ap, 4),
            "brier": round(bs, 5), "causal_bss": round(bss, 5), "ece": ece,
            "oos_ret_no_brake_pct": ro["ret_pct"], "oos_mdd_pct": ro["mdd_pct"],
            "oos_down_pos_pct": ro["down_pos_pct"], "oos_turnover_ann_pct": ro["turnover_ann_pct"],
        })

    # 7. REGIME_ADAPTIVE_ENSEMBLE (strictly causal trailing 20d XU100 return!)
    ens_oo = np.where(bm_trail20[t_oo] < 0.0,
                      0.5 * oo_preds["DOWN_MARKET_SPECIALIST"] + 0.5 * oo_preds["VOLUME_CONFIRMATION_SPECIALIST"],
                      0.5 * oo_preds["RELATIVE_ALPHA_SPECIALIST"] + 0.5 * oo_preds["SECTOR_ROTATION_SPECIALIST"])
    ens_va = np.where(bm_trail20[t_va] < 0.0,
                      0.5 * va_preds["DOWN_MARKET_SPECIALIST"] + 0.5 * va_preds["VOLUME_CONFIRMATION_SPECIALIST"],
                      0.5 * va_preds["RELATIVE_ALPHA_SPECIALIST"] + 0.5 * va_preds["SECTOR_ROTATION_SPECIALIST"])
    bs_e = float(brier_score_loss(y_joint_oo, ens_oo))
    pmat_e = np.full((T, N), np.nan, dtype=np.float64)
    pmat_e[t_oo, s_oo] = ens_oo
    ro_e = run_v965_backtest(pmat_e, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx=oos_start, top_k=10, rebal_step=5, initial_capital=100_000.0, cost_one_way=0.00125)
    spec_rows.append({
        "specialist": "REGIME_ADAPTIVE_ENSEMBLE", "eval_target": "JOINT_POS_BEAT",
        "n_train": int(len(X_tr)), "n_oos": int(len(ens_oo)),
        "roc_auc": round(float(roc_auc_score(y_joint_oo, ens_oo)), 4),
        "pr_auc": round(float(average_precision_score(y_joint_oo, ens_oo)), 4),
        "brier": round(bs_e, 5), "causal_bss": round(1.0 - bs_e / max(base_brier_j, 1e-12), 5),
        "ece": compute_ece(y_joint_oo, ens_oo),
        "oos_ret_no_brake_pct": ro_e["ret_pct"], "oos_mdd_pct": ro_e["mdd_pct"],
        "oos_down_pos_pct": ro_e["down_pos_pct"], "oos_turnover_ann_pct": ro_e["turnover_ann_pct"],
    })
    df_spec = pd.DataFrame(spec_rows)
    df_spec.to_csv(OUT_DIR / "v974_7_specialists.csv", index=False)
    print(df_spec.to_string(index=False))

    # 2. 5-Seed ExtraTrees + Platt & Isotonic Confidence Calibration (JOINT_POS_BEAT h=1d)
    print("\n=== V9.7.4 PAKET 4A: 5-SEED EXTRATREES + PLATT & ISOTONIC CALIBRATION ===")
    seed_preds_va, seed_preds_oo, seed_aucs = [], [], []
    for sd in [42, 43, 44, 45, 46]:
        clf = ExtraTreesClassifier(n_estimators=80, max_depth=9, min_samples_leaf=60, n_jobs=-1, random_state=sd)
        clf.fit(X_tr, y_joint_tr)
        pv = clf.predict_proba(X_va)[:, 1]
        po = clf.predict_proba(X_oo)[:, 1]
        seed_preds_va.append(pv)
        seed_preds_oo.append(po)
        seed_aucs.append(float(roc_auc_score(y_joint_oo, po)))
    p_va_mean = np.mean(seed_preds_va, axis=0)
    p_oo_mean = np.mean(seed_preds_oo, axis=0)
    seed_std_oo = np.std(seed_preds_oo, axis=0)

    # Platt calibration (logistic on VAL logit/prob)
    platt = LogisticRegression(C=1.0).fit(p_va_mean.reshape(-1, 1), y_joint_va)
    p_oo_platt = platt.predict_proba(p_oo_mean.reshape(-1, 1))[:, 1]
    # Isotonic calibration on VAL
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_va_mean, y_joint_va)
    p_oo_iso = iso.predict(p_oo_mean)

    cal_rows = []
    for cname, pr in [("RAW_5SEED_ET", p_oo_mean), ("PLATT_CALIBRATED", p_oo_platt), ("ISOTONIC_CALIBRATED", p_oo_iso)]:
        bs = float(brier_score_loss(y_joint_oo, pr))
        cal_rows.append({
            "calibrator": cname,
            "roc_auc": round(float(roc_auc_score(y_joint_oo, pr)), 4),
            "pr_auc": round(float(average_precision_score(y_joint_oo, pr)), 4),
            "brier": round(bs, 5),
            "causal_bss": round(1.0 - bs / max(base_brier_j, 1e-12), 5),
            "ece": compute_ece(y_joint_oo, pr),
        })
    df_cal = pd.DataFrame(cal_rows)
    df_cal.to_csv(OUT_DIR / "v974_confidence_calibration.csv", index=False)
    print(df_cal.to_string(index=False))
    print(f"5-seed ROC-AUC: mean={np.mean(seed_aucs):.5f} +/- {np.std(seed_aucs):.5f}, mean seed_disagreement={np.mean(seed_std_oo):.5f}")

    # Confidence Quintiles (Q1 -> Q5)
    q_edges = pd.qcut(p_oo_platt, q=5, labels=["Q1_LOW", "Q2", "Q3", "Q4", "Q5_HIGH"])
    df_q = pd.DataFrame({"q": q_edges, "prob": p_oo_platt, "y_joint": y_joint_oo, "st_ret_pct": ya_oo * 100.0, "excess_pct": ye_oo * 100.0})
    q_sum = df_q.groupby("q", observed=True)[["prob", "y_joint", "st_ret_pct", "excess_pct"]].mean().round(4).reset_index()
    q_sum.to_csv(OUT_DIR / "v974_confidence_quintiles.csv", index=False)
    print("\nConfidence Quintiles (Platt-calibrated 5-seed ET):")
    print(q_sum.to_string(index=False))

    # 3. Adaptive Top-K (Top-0,1,2,3,5,7,10,15,20) coverage-precision frontier!
    print("\n=== V9.7.4 PAKET 4B: ADAPTIVE TOP-K FRONTIER (CASH != STOCK-PICKING WIN) ===")
    df_oo_all = pd.DataFrame({"day": t_oo, "prob": p_oo_platt, "y_joint": y_joint_oo, "st_ret": ya_oo, "excess": ye_oo})
    # VAL-selected probability threshold (70th percentile of VAL predictions)
    val_thr = float(np.quantile(platt.predict_proba(p_va_mean.reshape(-1, 1))[:, 1], 0.70))
    tk_rows = []
    for k in [0, 1, 2, 3, 5, 7, 10, 15, 20]:
        if k == 0:
            tk_rows.append({"mode": "FIXED_K0_CASH", "k": 0, "coverage_pct": 0.0, "n_picks": 0, "gross_joint_pct": None, "mean_ret_pct": 0.0, "mean_excess_pct": 0.0})
            continue
        picks = df_oo_all.sort_values(["day", "prob"], ascending=[True, False]).groupby("day").head(k)
        tk_rows.append({
            "mode": f"FIXED_TOP_{k}", "k": k, "coverage_pct": 100.0, "n_picks": int(len(picks)),
            "gross_joint_pct": round(float(picks["y_joint"].mean() * 100.0), 2),
            "mean_ret_pct": round(float(picks["st_ret"].mean() * 100.0), 3),
            "mean_excess_pct": round(float(picks["excess"].mean() * 100.0), 3),
        })
    # Adaptive: only pick up to 5 stocks whose Platt probability >= VAL 70th pct threshold
    ad_picks = df_oo_all[df_oo_all["prob"] >= val_thr].sort_values(["day", "prob"], ascending=[True, False]).groupby("day").head(5)
    n_oos_days = df_oo_all["day"].nunique()
    tk_rows.append({
        "mode": "ADAPTIVE_TOP5_VAL_THR", "k": 5, "coverage_pct": round(float(ad_picks["day"].nunique() / n_oos_days * 100.0), 1),
        "n_picks": int(len(ad_picks)),
        "gross_joint_pct": round(float(ad_picks["y_joint"].mean() * 100.0), 2),
        "mean_ret_pct": round(float(ad_picks["st_ret"].mean() * 100.0), 3),
        "mean_excess_pct": round(float(ad_picks["excess"].mean() * 100.0), 3),
    })
    df_tk = pd.DataFrame(tk_rows)
    df_tk.to_csv(OUT_DIR / "v974_adaptive_topk.csv", index=False)
    print(df_tk.to_string(index=False))
    print(f"\nDONE in {round(time.time() - t0, 2)}s")


if __name__ == "__main__":
    main()
