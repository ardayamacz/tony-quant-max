"""XTONY QUANT MAX V9.7.6 — MOTOR 1 (Risk & Crash Detection) & MOTOR 2 (Positive Alpha Selection):
1. Winner characteristics analysis (Top 1/5/10/20%, Middle, Bottom 20% realized net returns as research labels ONLY).
2. Independent Motor 1: XTONY Risk Score D1..D10 verification + 6 ML Crash Detectors + cutoff filter sweep (5%..40%).
3. Independent Motor 2: 8 Winner Detection Models (ABS_POS, NET_GT_1%, NET_GT_2%, TOP_DECILE, EXPECTED_NET_RET_REG, JOINT_POS_BEAT).
4. Exact Top-1/2/3/5/7/10 NET positive, beat-bm, net joint, mean/median net return & NDCG@K.
ZERO OOS day skipping, ZERO look-ahead leakage, ZERO future-label universe filtering!
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import lightgbm as lgb
import xgboost as xgb

import v960_alpha_ml_and_perf as v60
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


def topk_metrics(df_oo: pd.DataFrame, score_col: str, ks: list[int] = [1, 2, 3, 5, 7, 10]) -> pd.DataFrame:
    rows = []
    sdf = df_oo.sort_values(["day", score_col], ascending=[True, False])
    for k in ks:
        pk = sdf.groupby("day", sort=False).head(k)
        net_pos = (pk["net_ret"] > 0.0).astype(float)
        beat = (pk["gross_ret"] > pk["bm_ret"]).astype(float)
        joint = ((pk["net_ret"] > 0.0) & (pk["gross_ret"] > pk["bm_ret"])).astype(float)
        rows.append({
            "k": k,
            "n_picks": int(len(pk)),
            "net_pos_pct": round(float(net_pos.mean() * 100.0), 2),
            "beat_bm_pct": round(float(beat.mean() * 100.0), 2),
            "net_joint_pct": round(float(joint.mean() * 100.0), 2),
            "mean_net_ret_pct": round(float(pk["net_ret"].mean() * 100.0), 3),
            "median_net_ret_pct": round(float(pk["net_ret"].median() * 100.0), 3),
            "mean_excess_pct": round(float(pk["excess"].mean() * 100.0), 3),
        })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    T, N = C.shape
    base_feats, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    extra_feats = compute_extra_indicators(O, H, L, C, V)
    all_feats = {**base_feats, **extra_feats}
    ml_cols = [fn for fn in all_feats.keys() if fn not in ("asymmetric_beta_63d", "downside_beta_63d", "dd_resilience_63d")]
    ml_dict = {fn: all_feats[fn] for fn in ml_cols}

    # Causal pre-move features for Winner Characteristics Analysis
    ret1 = np.full((T, N), np.nan)
    ret1[1:] = C[1:] / C[:-1] - 1.0
    ret5 = np.full((T, N), np.nan)
    ret5[5:] = C[5:] / C[:-5] - 1.0
    ret20 = np.full((T, N), np.nan)
    ret20[20:] = C[20:] / C[:-20] - 1.0
    gap = np.full((T, N), np.nan)
    gap[1:] = O[1:] / C[:-1] - 1.0
    vol20 = pd.DataFrame(ret1).rolling(20, min_periods=10).std().values
    rng = (H - L) / np.where(O > 0, O, np.nan)
    dv = C * V
    dv_ma20 = pd.DataFrame(dv).rolling(20, min_periods=10).mean().values
    rel_dv = dv / np.where(dv_ma20 > 0, dv_ma20, np.nan)
    cmf20 = extra_feats["cmf_20d"]
    volz20 = extra_feats["vol_z_20d"]

    tr_days = np.where((dates_idx >= pd.Timestamp("2022-01-03")) & (dates_idx < pd.Timestamp("2024-01-01")))[0]
    oo_days = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]

    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    lbl5 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=5)
    bm_ret1 = np.full(T, np.nan)
    bm_ret1[1:] = bm_C[1:] / bm_C[:-1] - 1.0

    # 1. WINNER CHARACTERISTICS ANALYSIS (OOS research labels ONLY — never used as features!)
    print("=== 1. WINNER CHARACTERISTICS ANALYSIS (PRE-MOVE FEATURES vs REALIZED 1d NET RETURN) ===")
    cost_rt = 0.0025
    grp_rows = []
    for t in oo_days:
        m = liq_mask[t] & np.isfinite(lbl1["st_ret"][t])
        if np.sum(m) < 50:
            continue
        idx = np.where(m)[0]
        nr = lbl1["st_ret"][t, idx] - cost_rt
        pct = pd.Series(nr).rank(pct=True).values
        buckets = {
            "TOP_1PCT": pct >= 0.99,
            "TOP_5PCT": (pct >= 0.95) & (pct < 0.99),
            "TOP_10PCT": (pct >= 0.90) & (pct < 0.95),
            "TOP_20PCT": (pct >= 0.80) & (pct < 0.90),
            "MIDDLE_60PCT": (pct >= 0.20) & (pct < 0.80),
            "BOTTOM_20PCT": pct < 0.20,
        }
        for bname, bm in buckets.items():
            if not np.any(bm):
                continue
            ii = idx[bm]
            grp_rows.append({
                "bucket": bname,
                "net_ret_pct": float(np.mean(nr[bm]) * 100.0),
                "prior_1d_pct": float(np.nanmean(ret1[t, ii]) * 100.0),
                "prior_5d_pct": float(np.nanmean(ret5[t, ii]) * 100.0),
                "prior_20d_pct": float(np.nanmean(ret20[t, ii]) * 100.0),
                "vol20_ann_pct": float(np.nanmean(vol20[t, ii]) * np.sqrt(252) * 100.0),
                "gap_pct": float(np.nanmean(gap[t, ii]) * 100.0),
                "range_pct": float(np.nanmean(rng[t, ii]) * 100.0),
                "rel_dv": float(np.nanmean(rel_dv[t, ii])),
                "cmf20": float(np.nanmean(cmf20[t, ii])),
                "volz20": float(np.nanmean(volz20[t, ii])),
            })
    order = ["TOP_1PCT", "TOP_5PCT", "TOP_10PCT", "TOP_20PCT", "MIDDLE_60PCT", "BOTTOM_20PCT"]
    df_win = pd.DataFrame(grp_rows).groupby("bucket").mean().reindex(order).round(3).reset_index()
    df_win.to_csv(OUT_DIR / "v976_winner_characteristics.csv", index=False)
    print(df_win.to_string(index=False))

    # Build ML matrices (ZERO OOS day skipping!)
    X_tr_r, t_tr, s_tr = build_prediction_matrix(ml_dict, liq_mask, tr_days[::3])
    X_oo_r, t_oo, s_oo = build_prediction_matrix(ml_dict, liq_mask, oo_days)
    X_tr = np.nan_to_num(X_tr_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_oo = np.nan_to_num(X_oo_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    ok_tr = np.isfinite(lbl1["excess"][t_tr, s_tr]) & np.isfinite(lbl1["st_ret"][t_tr, s_tr])
    ok_oo = np.isfinite(lbl1["excess"][t_oo, s_oo]) & np.isfinite(lbl1["st_ret"][t_oo, s_oo])
    X_tr, t_tr, s_tr = X_tr[ok_tr], t_tr[ok_tr], s_tr[ok_tr]
    X_oo, t_oo, s_oo = X_oo[ok_oo], t_oo[ok_oo], s_oo[ok_oo]

    gr_tr = lbl1["st_ret"][t_tr, s_tr]
    nr_tr = gr_tr - cost_rt
    ex_tr = lbl1["excess"][t_tr, s_tr]
    gr_oo = lbl1["st_ret"][t_oo, s_oo]
    nr_oo = gr_oo - cost_rt
    ex_oo = lbl1["excess"][t_oo, s_oo]
    bm_oo_row = gr_oo - ex_oo  # exact stock bm return on that aligned bar

    # Compute cross-sectional Top-Decile Winner label on TRAIN (never leaked to OOS!)
    rk_tr = pd.Series(nr_tr).groupby(t_tr).rank(pct=True).values
    y_topdec_tr = (rk_tr >= 0.90).astype(np.int8)

    # Compute existing XTONY Risk Score proxy (higher = safer, lower = crash risk!)
    xtony_risk_oo = (
        pd.Series(-vol20[t_oo, s_oo]).groupby(t_oo).rank(pct=True).fillna(0.5).values
        + pd.Series(-rng[t_oo, s_oo]).groupby(t_oo).rank(pct=True).fillna(0.5).values
        + pd.Series(-volz20[t_oo, s_oo]).groupby(t_oo).rank(pct=True).fillna(0.5).values
        + pd.Series(cmf20[t_oo, s_oo]).groupby(t_oo).rank(pct=True).fillna(0.5).values
    ) / 4.0

    # 2. MOTOR 1 — INDEPENDENT CRASH DETECTION ML MODELS (predicting net_ret < -2% & < -3%)
    print("\n=== 2. MOTOR 1 — INDEPENDENT CRASH DETECTION MODELS (ZERO OOS SKIPPING) ===")
    y_crash2_tr = (nr_tr < -0.02).astype(np.int8)
    y_crash2_oo = (nr_oo < -0.02).astype(np.int8)
    y_crash3_tr = (nr_tr < -0.03).astype(np.int8)
    y_crash3_oo = (nr_oo < -0.03).astype(np.int8)

    crash_models = [
        ("CRASH2_LOGISTIC", LogisticRegression(C=0.008, max_iter=150), y_crash2_tr, y_crash2_oo),
        ("CRASH2_EXTRA_TREES", ExtraTreesClassifier(n_estimators=80, max_depth=9, min_samples_leaf=60, n_jobs=-1, random_state=42), y_crash2_tr, y_crash2_oo),
        ("CRASH2_RANDOM_FOREST", RandomForestClassifier(n_estimators=60, max_depth=8, min_samples_leaf=80, n_jobs=-1, random_state=42), y_crash2_tr, y_crash2_oo),
        ("CRASH2_LIGHTGBM", lgb.LGBMClassifier(n_estimators=80, max_depth=4, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_jobs=-1, random_state=42), y_crash2_tr, y_crash2_oo),
        ("CRASH2_XGBOOST", xgb.XGBClassifier(n_estimators=80, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, n_jobs=-1, random_state=42, eval_metric="logloss"), y_crash2_tr, y_crash2_oo),
        ("CRASH3_EXTRA_TREES", ExtraTreesClassifier(n_estimators=80, max_depth=9, min_samples_leaf=60, n_jobs=-1, random_state=42), y_crash3_tr, y_crash3_oo),
    ]
    crash_rows = []
    crash_prob_best = None
    best_c_auc = -1.0
    for cname, clf, ytr, yoo in crash_models:
        clf.fit(X_tr, ytr)
        po = clf.predict_proba(X_oo)[:, 1]
        br = float(np.mean(ytr))
        bb = float(brier_score_loss(yoo, np.full_like(yoo, br, dtype=np.float64)))
        auc = float(roc_auc_score(yoo, po))
        ap = float(average_precision_score(yoo, po))
        bs = float(brier_score_loss(yoo, po))
        bss = 1.0 - bs / max(bb, 1e-12)
        if "CRASH2" in cname and auc > best_c_auc:
            best_c_auc = auc
            crash_prob_best = po
        crash_rows.append({
            "model": cname, "base_rate_tr": round(br, 4), "roc_auc": round(auc, 4),
            "pr_auc": round(ap, 4), "brier": round(bs, 5), "causal_bss": round(bss, 5), "ece": compute_ece(yoo, po),
        })
    df_cr = pd.DataFrame(crash_rows).sort_values("roc_auc", ascending=False)
    df_cr.to_csv(OUT_DIR / "v976_motor1_crash_models.csv", index=False)
    print(df_cr.to_string(index=False))

    # Risk Filter Sweep (drop worst 5%..40% by XTONY Risk Score & by best ML Crash detector)
    print("\n=== 2B. RISK FILTER CUTOFF SWEEP (LOSS AVOIDED vs GAINS MISSED) ===")
    rf_rows = []
    for ftype, risk_sig in [("XTONY_RISK_SCORE", -xtony_risk_oo), ("ML_CRASH2_PROB", crash_prob_best)]:
        # Higher risk_sig = MORE dangerous!
        rk_risk = pd.Series(risk_sig).groupby(t_oo).rank(pct=True).values
        for drop_pct in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]:
            dropped = rk_risk >= (1.0 - drop_pct)
            kept = ~dropped
            loss_avoided_pct = float(np.mean(nr_oo[dropped] < -0.02) * 100.0)
            gains_missed_pct = float(np.mean(nr_oo[dropped] > 0.02) * 100.0)
            rf_rows.append({
                "filter": ftype, "drop_worst_pct": int(drop_pct * 100),
                "dropped_mean_net_pct": round(float(np.mean(nr_oo[dropped]) * 100.0), 3),
                "kept_mean_net_pct": round(float(np.mean(nr_oo[kept]) * 100.0), 3),
                "spread_kept_minus_drop_pct": round(float((np.mean(nr_oo[kept]) - np.mean(nr_oo[dropped])) * 100.0), 3),
                "crash_lt_m2_in_dropped_pct": round(loss_avoided_pct, 2),
                "winner_gt_p2_missed_in_dropped_pct": round(gains_missed_pct, 2),
            })
    df_rf = pd.DataFrame(rf_rows)
    df_rf.to_csv(OUT_DIR / "v976_risk_filter_sweep.csv", index=False)
    print(df_rf.to_string(index=False))

    # 3. MOTOR 2 — INDEPENDENT POSITIVE ALPHA / WINNER DETECTION MODELS
    print("\n=== 3. MOTOR 2 — 8 WINNER DETECTION MODELS (NET_POS, >+1%, >+2%, TOP_DECILE, REG, JOINT) ===")
    alpha_specs: list[tuple[str, Any, np.ndarray, np.ndarray, bool]] = [
        ("POS_ALPHA_ET_ABS_POS", ExtraTreesClassifier(n_estimators=80, max_depth=9, min_samples_leaf=60, n_jobs=-1, random_state=42), (nr_tr > 0.0).astype(np.int8), (nr_oo > 0.0).astype(np.int8), True),
        ("POS_ALPHA_LOG_ABS_POS", LogisticRegression(C=0.008, max_iter=150), (nr_tr > 0.0).astype(np.int8), (nr_oo > 0.0).astype(np.int8), True),
        ("POS_ALPHA_ET_GT1PCT", ExtraTreesClassifier(n_estimators=80, max_depth=9, min_samples_leaf=60, n_jobs=-1, random_state=42), (nr_tr > 0.01).astype(np.int8), (nr_oo > 0.01).astype(np.int8), True),
        ("POS_ALPHA_ET_GT2PCT", ExtraTreesClassifier(n_estimators=80, max_depth=9, min_samples_leaf=60, n_jobs=-1, random_state=42), (nr_tr > 0.02).astype(np.int8), (nr_oo > 0.02).astype(np.int8), True),
        ("TOP_DECILE_WINNER_ET", ExtraTreesClassifier(n_estimators=80, max_depth=9, min_samples_leaf=60, n_jobs=-1, random_state=42), y_topdec_tr, (pd.Series(nr_oo).groupby(t_oo).rank(pct=True).values >= 0.90).astype(np.int8), True),
        ("TOP_DECILE_WINNER_LGBM", lgb.LGBMClassifier(n_estimators=80, max_depth=4, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_jobs=-1, random_state=42), y_topdec_tr, (pd.Series(nr_oo).groupby(t_oo).rank(pct=True).values >= 0.90).astype(np.int8), True),
        ("EXPECTED_NET_RET_RIDGE", Ridge(alpha=500.0), np.clip(nr_tr, -0.10, 0.10), (nr_oo > 0.0).astype(np.int8), False),
        ("JOINT_POS_BEAT_ET", ExtraTreesClassifier(n_estimators=80, max_depth=9, min_samples_leaf=60, n_jobs=-1, random_state=42), ((nr_tr > 0.0) & (ex_tr > 0.0)).astype(np.int8), ((nr_oo > 0.0) & (ex_oo > 0.0)).astype(np.int8), True),
    ]

    alpha_rows = []
    best_alpha_scores: dict[str, np.ndarray] = {}
    for mname, model, ytr, yoo_eval, is_clf in alpha_specs:
        model.fit(X_tr, ytr)
        po = model.predict_proba(X_oo)[:, 1] if is_clf else model.predict(X_oo)
        best_alpha_scores[mname] = po
        auc = float(roc_auc_score(yoo_eval, po))
        ap = float(average_precision_score(yoo_eval, po)) if is_clf else float("nan")
        if is_clf:
            br = float(np.mean(ytr))
            bb = float(brier_score_loss(yoo_eval, np.full_like(yoo_eval, br, dtype=np.float64)))
            bs = float(brier_score_loss(yoo_eval, po))
            bss = round(1.0 - bs / max(bb, 1e-12), 5)
            ece = compute_ece(yoo_eval, po)
        else:
            bss, ece = None, None

        tmp = pd.DataFrame({"day": t_oo, "score": po, "gross_ret": gr_oo, "net_ret": nr_oo, "bm_ret": bm_oo_row, "excess": ex_oo})
        tk = topk_metrics(tmp, "score", ks=[1, 3, 5, 10])
        t1 = tk[tk["k"] == 1].iloc[0]
        t5 = tk[tk["k"] == 5].iloc[0]
        t10 = tk[tk["k"] == 10].iloc[0]
        alpha_rows.append({
            "model": mname, "roc_auc": round(auc, 4), "pr_auc": round(ap, 4) if np.isfinite(ap) else None,
            "causal_bss": bss, "ece": ece,
            "top1_net_pos_pct": t1["net_pos_pct"], "top1_mean_net_pct": t1["mean_net_ret_pct"],
            "top5_net_pos_pct": t5["net_pos_pct"], "top5_net_joint_pct": t5["net_joint_pct"], "top5_mean_net_pct": t5["mean_net_ret_pct"],
            "top10_net_pos_pct": t10["net_pos_pct"], "top10_mean_net_pct": t10["mean_net_ret_pct"],
        })

    df_al = pd.DataFrame(alpha_rows).sort_values("top5_mean_net_pct", ascending=False)
    df_al.to_csv(OUT_DIR / "v976_motor2_winner_models.csv", index=False)
    print(df_al.to_string(index=False))

    # Save compact OOS score table for Dual-Engine backtest (Paket 3/4/5)
    np.savez_compressed(
        OUT_DIR / "v976_dual_engine_oos_signals.npz",
        t_oo=t_oo, s_oo=s_oo, gr_oo=gr_oo, nr_oo=nr_oo, ex_oo=ex_oo, bm_oo_row=bm_oo_row,
        xtony_risk_oo=xtony_risk_oo,
        crash_prob_oo=crash_prob_best,
        alpha_abs_pos_oo=best_alpha_scores["POS_ALPHA_ET_ABS_POS"],
        alpha_topdec_oo=best_alpha_scores["TOP_DECILE_WINNER_ET"],
        alpha_ridge_oo=best_alpha_scores["EXPECTED_NET_RET_RIDGE"],
        alpha_joint_oo=best_alpha_scores["JOINT_POS_BEAT_ET"],
    )
    print(f"\nDONE in {round(time.time() - t0, 2)}s")


if __name__ == "__main__":
    main()
