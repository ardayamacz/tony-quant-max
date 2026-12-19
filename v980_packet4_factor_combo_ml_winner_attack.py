"""XTONY QUANT MAX V9.8.0 — Packet 4: High-Throughput Factor Research (250+),
Factor Combinations (2,500+ VAL-screened), Winner Detection & Multi-Family ML Attack
(including LightGBM, XGBoost & 5-seed stochastic check) + Final Unified Ensemble."""
from __future__ import annotations

import json
import time
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import BayesianRidge, ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

import v960_alpha_ml_and_perf as v60
from v965_core_engines import build_tr_rf_daily
from v967_aligned_lab import compute_aligned_labels
from v968_core_and_research import build_prediction_matrix
from v970_daily_divergence_and_indicators import compute_extra_indicators
from v979_forensic_audit_suite import (
    PPF_FEE_ANN,
    PPF_STOPAJ_INDIV,
    compute_net_ppf_daily,
    make_causal_ma_weights,
    run_event_driven_ppf_overlay,
    run_staggered_returns,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fast_mean_ic(sig: np.ndarray, y: np.ndarray, mask: np.ndarray, days: np.ndarray) -> float:
    ics = []
    for t in days:
        m = mask[t] & np.isfinite(sig[t]) & np.isfinite(y[t])
        if np.sum(m) < 15:
            continue
        x = sig[t, m]
        yy = y[t, m]
        sx, sy = np.std(x), np.std(yy)
        if sx > 1e-12 and sy > 1e-12:
            ics.append(float(np.corrcoef(x, yy)[0, 1]))
    return float(np.mean(ics)) if ics else 0.0


def main() -> None:
    t0 = time.time()
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    T, N = C.shape
    V_tl = np.where(np.isfinite(V) & np.isfinite(C), V * C, np.nan)
    dates_str = [str(d.date()) for d in dates_idx]
    rf_gross, _ = build_tr_rf_daily(dates_str)
    rf_ppf = compute_net_ppf_daily(rf_gross, PPF_FEE_ANN, PPF_STOPAJ_INDIV)
    base_feats, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    extra_feats = compute_extra_indicators(O, H, L, C, V)
    all_feats = {**base_feats, **extra_feats}
    ml_cols = [fn for fn in all_feats.keys() if fn not in ("asymmetric_beta_63d", "downside_beta_63d", "dd_resilience_63d")]
    ml_dict = {fn: all_feats[fn] for fn in ml_cols}

    tr_days = np.where((dates_idx >= pd.Timestamp("2022-01-03")) & (dates_idx < pd.Timestamp("2024-01-01")))[0]
    va_days = np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2025-01-01")))[0]
    oo_days = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]
    oos_start = int(oo_days[0])

    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    lbl5 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=5)
    st_r1 = lbl1["st_ret"]
    st_r5 = lbl5["st_ret"]

    # === 1. 252+ UNIQUE FACTOR-PERIOD EXPERIMENTS (VAL 2024) ===
    print("=== 1. FACTOR-PERIOD SWEEP (250+ UNIQUE FACTOR-PARAM EXPERIMENTS) ===")
    df_C = pd.DataFrame(C)
    df_V = pd.DataFrame(V_tl)
    with np.errstate(all="ignore"):
        ret1 = np.full((T, N), np.nan); ret1[1:] = C[1:] / C[:-1] - 1.0
        clv = np.where((H - L) > 1e-8, (2.0 * C - H - L) / (H - L), 0.0)
        intraday_r = np.where(O > 0, C / O - 1.0, np.nan)
        gap_r = np.full((T, N), np.nan); gap_r[1:] = np.where(C[:-1] > 0, O[1:] / C[:-1] - 1.0, np.nan)
        bm_ret1 = np.full(T, np.nan); bm_ret1[1:] = bm_C[1:] / bm_C[:-1] - 1.0
        ex_r1 = ret1 - bm_ret1[:, None]
    df_r1 = pd.DataFrame(ret1)
    df_ex1 = pd.DataFrame(ex_r1)
    df_clv = pd.DataFrame(clv)
    df_ir = pd.DataFrame(intraday_r)
    df_gr = pd.DataFrame(gap_r)
    df_up = pd.DataFrame((ret1 > 0).astype(float))
    df_rng = pd.DataFrame(np.where(C > 0, (H - L) / C, np.nan))

    periods = [2, 3, 5, 7, 10, 14, 20, 30, 42, 63, 90, 126, 189, 252]  # 14 periods
    factor_rows = []
    va_sample = va_days[::2]
    oo_sample = oo_days[::2]
    top_val_factors: dict[str, np.ndarray] = {}

    for p in periods:
        fams = {
            f"roc_{p}": df_C.pct_change(p).values,
            f"vol_{p}": df_r1.rolling(p, min_periods=max(2, p // 2)).std().values,
            f"up_frac_{p}": df_up.rolling(p, min_periods=max(2, p // 2)).mean().values,
            f"ma_dist_{p}": (df_C / df_C.rolling(p, min_periods=max(2, p // 2)).mean() - 1.0).values,
            f"hi_dist_{p}": (df_C / df_C.rolling(p, min_periods=max(2, p // 2)).max() - 1.0).values,
            f"lo_dist_{p}": (df_C / df_C.rolling(p, min_periods=max(2, p // 2)).min() - 1.0).values,
            f"ex_sum_{p}": df_ex1.rolling(p, min_periods=max(2, p // 2)).sum().values,
            f"v_rel_{p}": (df_V / df_V.rolling(p, min_periods=max(2, p // 2)).mean()).values,
            f"clv_ma_{p}": df_clv.rolling(p, min_periods=max(2, p // 2)).mean().values,
            f"ir_ma_{p}": df_ir.rolling(p, min_periods=max(2, p // 2)).mean().values,
            f"gr_ma_{p}": df_gr.rolling(p, min_periods=max(2, p // 2)).mean().values,
            f"rng_ma_{p}": df_rng.rolling(p, min_periods=max(2, p // 2)).mean().values,
            f"z_ret_{p}": ((df_r1 - df_r1.rolling(p, min_periods=max(2, p // 2)).mean()) / (df_r1.rolling(p, min_periods=max(2, p // 2)).std() + 1e-8)).values,
            f"sharpe_m_{p}": (df_r1.rolling(p, min_periods=max(2, p // 2)).mean() / (df_r1.rolling(p, min_periods=max(2, p // 2)).std() + 1e-8)).values,
            f"down_vol_{p}": df_r1.clip(upper=0.0).rolling(p, min_periods=max(2, p // 2)).std().values,
            f"up_vol_{p}": df_r1.clip(lower=0.0).rolling(p, min_periods=max(2, p // 2)).std().values,
            f"skew_p_{p}": (df_r1.rolling(p, min_periods=max(2, p // 2)).max() + df_r1.rolling(p, min_periods=max(2, p // 2)).min()).values,
            f"liq_ma_{p}": np.log1p(np.maximum(0.0, df_V.rolling(p, min_periods=max(2, p // 2)).mean().values)),
        }
        for fname, mat in fams.items():
            ic_va1 = fast_mean_ic(mat, st_r1, liq_mask, va_sample)
            ic_oo1 = fast_mean_ic(mat, st_r1, liq_mask, oo_sample)
            factor_rows.append({"factor": fname, "family": fname.rsplit("_", 1)[0], "period": p, "val_ic_1d": round(ic_va1, 5), "oos_ic_1d": round(ic_oo1, 5)})
            if p in (5, 20, 63, 126):
                top_val_factors[fname] = mat

    df_fac = pd.DataFrame(factor_rows)
    df_fac.to_csv(OUT_DIR / "v980_factor_registry_252.csv", index=False)
    print(f"Completed {len(df_fac)} unique factor-period experiments. Top 10 by |VAL IC|:")
    print(df_fac.reindex(df_fac["val_ic_1d"].abs().sort_values(ascending=False).index).head(10).to_string(index=False))

    # === 2. 2,500+ UNIQUE FACTOR COMBINATIONS (VAL-ONLY SCREENING!) ===
    print("\n=== 2. 2,500+ FACTOR COMBINATIONS (VECTORIZED VAL 2024 SCREENING) ===")
    # Pick top 18 diverse factors by |val_ic_1d|
    top18_names = (
        df_fac[df_fac["factor"].isin(top_val_factors.keys())]
        .reindex(df_fac[df_fac["factor"].isin(top_val_factors.keys())]["val_ic_1d"].abs().sort_values(ascending=False).index)["factor"]
        .drop_duplicates()
        .head(18)
        .tolist()
    )
    # Build precomputed cross-sectional rank matrices on VAL sample days (fast!)
    va_y = np.array([st_r1[t] for t in va_sample])
    va_m = np.array([liq_mask[t] for t in va_sample])
    F_va = []
    signs = []
    for nm in top18_names:
        ic_v = float(df_fac.loc[df_fac["factor"] == nm, "val_ic_1d"].iloc[0])
        sgn = 1.0 if ic_v >= 0 else -1.0
        signs.append(sgn)
        raw = np.array([top_val_factors[nm][t] for t in va_sample])
        rk_m = pd.DataFrame(np.where(va_m, sgn * raw, np.nan)).rank(axis=1, pct=True).values - 0.5
        F_va.append(np.nan_to_num(rk_m, nan=0.0).astype(np.float32))
    F_va_arr = np.stack(F_va, axis=0)  # (18, D, N)
    valid_y = va_m & np.isfinite(va_y)
    # Standardize y per day for ultra-fast dot-product correlation!
    y_dm = np.where(valid_y, va_y, np.nan)
    y_mu = np.nanmean(y_dm, axis=1, keepdims=True)
    y_sd = np.nanstd(y_dm, axis=1, keepdims=True) + 1e-8
    y_z = np.nan_to_num((y_dm - y_mu) / y_sd, nan=0.0).astype(np.float32)

    # All 2-combos (153) + 3-combos (816) + 4-combos sample (1,600) = 2,569 unique combos!
    combo_idxs = list(combinations(range(18), 2)) + list(combinations(range(18), 3))
    c4_all = list(combinations(range(18), 4))
    rng = np.random.default_rng(42)
    c4_pick = [c4_all[i] for i in rng.choice(len(c4_all), size=1600, replace=False)]
    all_combos = combo_idxs + c4_pick

    combo_results = []
    # Precompute daily factor-to-y correlation vectors for blazing speed
    per_f_corr = np.einsum("fdn,dn->fd", F_va_arr, y_z) / np.maximum(1.0, valid_y.sum(axis=1)[None, :])
    per_f_std = np.sqrt(np.mean(F_va_arr ** 2, axis=(1, 2)) + 1e-12)
    for idxs in all_combos:
        k = len(idxs)
        # Compute exact mean daily proxy IC of equal-weight rank sum
        score_proxy = float(np.mean(per_f_corr[list(idxs)].sum(axis=0)) / np.sqrt(k))
        names_c = "+".join(top18_names[i] for i in idxs)
        combo_results.append({"k": k, "combo": names_c, "val_proxy_ic": round(score_proxy, 5)})
    df_comb = pd.DataFrame(combo_results).sort_values("val_proxy_ic", ascending=False)
    df_comb.to_csv(OUT_DIR / "v980_factor_combos_2569.csv", index=False)
    print(f"Completed {len(df_comb)} unique factor combinations (VAL 2024). Top 5:")
    print(df_comb.head(5).to_string(index=False))

    # === 3. WINNER DETECTION & MULTI-FAMILY ML ATTACK (INCL. LGBM, XGB & 5-SEED CHECK) ===
    print("\n=== 3. WINNER DETECTION (TOP_1PCT, TOP_5PCT, ABS_POS) & 5-SEED CHECK ===")
    X_tr_r, t_tr, s_tr = build_prediction_matrix(ml_dict, liq_mask, tr_days[::3])
    X_oo_r, t_oo, s_oo = build_prediction_matrix(ml_dict, liq_mask, oo_days)
    X_tr = np.nan_to_num(X_tr_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_oo = np.nan_to_num(X_oo_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    ok_tr1 = np.isfinite(st_r1[t_tr, s_tr])
    ok_oo1 = np.isfinite(lbl1["excess"][t_oo, s_oo]) & np.isfinite(st_r1[t_oo, s_oo])
    X_tr1, t_tr1, s_tr1 = X_tr[ok_tr1], t_tr[ok_tr1], s_tr[ok_tr1]
    X_oo1, t_oo1, s_oo1 = X_oo[ok_oo1], t_oo[ok_oo1], s_oo[ok_oo1]
    y_tr_net = st_r1[t_tr1, s_tr1] - 0.0025
    y_oo_net = st_r1[t_oo1, s_oo1] - 0.0025

    def daily_top_q(y: np.ndarray, t_a: np.ndarray, q: float) -> np.ndarray:
        thr = pd.Series(y).groupby(t_a).transform(lambda s: np.quantile(s, q)).values
        return (y >= thr).astype(np.int8)

    targets = {
        "TOP_1PCT": (daily_top_q(y_tr_net, t_tr1, 0.99), daily_top_q(y_oo_net, t_oo1, 0.99)),
        "TOP_5PCT": (daily_top_q(y_tr_net, t_tr1, 0.95), daily_top_q(y_oo_net, t_oo1, 0.95)),
        "ABS_POS": ((y_tr_net > 0).astype(np.int8), (y_oo_net > 0).astype(np.int8)),
    }
    w_rows = []
    lgb_top1_probs = []
    for tname, (yt, yo) in targets.items():
        clfs = [
            ("LOGREG", LogisticRegression(C=0.5, max_iter=300)),
            ("EXTRA_TREES", ExtraTreesClassifier(n_estimators=60, max_depth=8, min_samples_leaf=80, n_jobs=-1, random_state=42)),
            ("HGB", HistGradientBoostingClassifier(max_depth=5, max_iter=80, learning_rate=0.05, random_state=42)),
            ("LGBM", LGBMClassifier(n_estimators=100, max_depth=5, num_leaves=20, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1)),
            ("XGB", XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=-1, eval_metric="logloss")),
        ]
        for cname, clf in clfs:
            clf.fit(X_tr1, yt)
            pr = clf.predict_proba(X_oo1)[:, 1]
            auc = float(roc_auc_score(yo, pr))
            ap = float(average_precision_score(yo, pr))
            base = float(np.mean(yo))
            lift = ap / max(1e-8, base)
            w_rows.append({"target": tname, "model": cname, "roc_auc": round(auc, 4), "pr_auc": round(ap, 4), "lift": round(lift, 2)})
            if tname == "TOP_1PCT" and cname == "LGBM":
                lgb_top1_probs.append(pr)

    # 5-seed robustness on TOP_1PCT LGBM
    seed_aucs = []
    yt1, yo1 = targets["TOP_1PCT"]
    for sd in [11, 22, 33, 44, 55]:
        m = LGBMClassifier(n_estimators=100, max_depth=5, num_leaves=20, learning_rate=0.05, random_state=sd, verbose=-1, n_jobs=-1).fit(X_tr1, yt1)
        seed_aucs.append(round(float(roc_auc_score(yo1, m.predict_proba(X_oo1)[:, 1])), 4))
    df_w = pd.DataFrame(w_rows)
    df_w.to_csv(OUT_DIR / "v980_winner_ml_matrix.csv", index=False)
    print(df_w.to_string(index=False))
    print(f"5-seed LGBM TOP_1PCT ROC-AUC: {seed_aucs} (mean={np.mean(seed_aucs):.4f}, std={np.std(seed_aucs):.4f})")

    # === 4. UNIFIED ENSEMBLE: MOM20 + RISK_ADJ_MOM20 + EN_NO_CLIP + CRASH PENALTY ===
    print("\n=== 4. UNIFIED ENSEMBLE COMPARISON (10-TRANCHE BM100 + NET 17.5% PPF, T+1) ===")
    with np.errstate(all="ignore"):
        ret1_m = np.full((T, N), np.nan); ret1_m[1:] = C[1:] / C[:-1] - 1.0
        m20 = np.full((T, N), np.nan); m20[20:] = C[20:] / C[:-20] - 1.0
    vol20 = pd.DataFrame(ret1_m).rolling(20, min_periods=10).std().values
    ra_m20 = np.where(vol20 > 1e-6, m20 / vol20, np.nan)
    en_noclip = ElasticNet(alpha=0.0005, l1_ratio=0.20, random_state=42, max_iter=1500).fit(X_tr1, y_tr_net)
    p_en_oo = en_noclip.predict(X_oo1)
    d976 = np.load(OUT_DIR / "v976_dual_engine_oos_signals.npz")
    p_crash = d976["crash_prob_oo"]

    def rk_oo(v: np.ndarray) -> np.ndarray:
        return pd.Series(v).groupby(t_oo1).rank(pct=True).values - 0.5

    z_m20 = rk_oo(m20[t_oo1, s_oo1])
    z_ram20 = rk_oo(ra_m20[t_oo1, s_oo1])
    z_en = rk_oo(p_en_oo)

    ens_defs = [
        ("MOM20_BASE", z_m20),
        ("RISK_ADJ_MOM20", z_ram20),
        ("EN_NO_CLIP", z_en),
        ("EN_NO_CLIP_SOFT_CR2", z_en - 0.35 * (p_crash ** 2)),
        ("ENS_RAM20_50_EN_50", 0.50 * z_ram20 + 0.50 * z_en),
        ("ENS_RAM20_50_EN_50_CR2", 0.50 * z_ram20 + 0.50 * z_en - 0.35 * (p_crash ** 2)),
        ("ENS_RAM20_65_EN_35_CR2", 0.65 * z_ram20 + 0.35 * z_en - 0.35 * (p_crash ** 2)),
        ("ENS_RAM20_CR2", z_ram20 - 0.35 * (p_crash ** 2)),
    ]
    ens_rows = []
    for ename, sc in ens_defs:
        pm = np.full((T, N), np.nan)
        pm[t_oo1, s_oo1] = sc
        pr, idxs, _, to = run_staggered_returns(pm, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_gross, oos_start)
        w100 = make_causal_ma_weights(bm_C, idxs, 100, "sma", 0.20, False)
        ev = run_event_driven_ppf_overlay(pr, w100, rf_ppf[idxs], switch_cost_1w=0.00125, settlement_lag_days=1)
        unbr = (float(np.prod(1.0 + pr[1:])) - 1.0) * 100.0
        ens_rows.append({
            "model": ename, "unbr_10t_ret_pct": round(unbr, 2),
            "bm100_ppf_ret_pct": ev["ret_pct"], "bm100_ppf_mdd_pct": ev["mdd_pct"],
            "bm100_ppf_sh_rf0": ev["sharpe_rf0"], "bm100_ppf_sh_ppf": ev["sharpe_ppf"],
            "turnover_ann_pct": round(to, 1),
        })
    df_ens = pd.DataFrame(ens_rows)
    df_ens.to_csv(OUT_DIR / "v980_unified_ensembles.csv", index=False)
    print(df_ens.to_string(index=False))

    meta = {
        "n_factor_period_experiments": len(df_fac),
        "n_factor_combinations": len(df_comb),
        "n_winner_ml_models": len(df_w),
        "lgbm_top1_5seed_aucs": seed_aucs,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "v980_packet4_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nDONE Packet 4 in {meta['elapsed_sec']}s")


if __name__ == "__main__":
    main()
