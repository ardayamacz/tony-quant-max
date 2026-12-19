"""XTONY QUANT MAX V9.8.1 — 360+ Unique ML Configurations Attack,
Top-1 Paired Block Bootstrap Verification, Full Top-K Matrix & Error Analysis."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import BayesianRidge, ElasticNet, HuberRegressor, LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

import v960_alpha_ml_and_perf as v60
from v967_aligned_lab import compute_aligned_labels
from v968_core_and_research import build_prediction_matrix
from v970_daily_divergence_and_indicators import compute_extra_indicators

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def topk_matrix(scores: np.ndarray, y_gross: np.ndarray, bm_ret: np.ndarray, t_arr: np.ndarray, cost_rt: float = 0.0025) -> dict:
    """Computes Top-1/2/3/5/7/10/20 net positive, gross positive, beat-BM, down-market positive."""
    df = pd.DataFrame({"t": t_arr, "s": scores, "yg": y_gross, "yn": y_gross - cost_rt, "bm": bm_ret})
    ks = [1, 2, 3, 5, 7, 10, 20]
    res = {k: {"np": [], "gp": [], "beat": [], "dn_np": [], "ret_n": []} for k in ks}
    for _, g in df.groupby("t"):
        if len(g) < 20:
            continue
        gs = g.sort_values("s", ascending=False)
        bm_v = float(gs["bm"].iloc[0])
        is_dn = np.isfinite(bm_v) and bm_v < 0
        for k in ks:
            top = gs.iloc[:k]
            res[k]["np"].append(float((top["yn"] > 0).mean()))
            res[k]["gp"].append(float((top["yg"] > 0).mean()))
            res[k]["beat"].append(float((top["yn"] > bm_v).mean()) if np.isfinite(bm_v) else np.nan)
            res[k]["ret_n"].append(float(top["yn"].mean()))
            if is_dn:
                res[k]["dn_np"].append(float((top["yn"] > 0).mean()))
    out = {}
    for k in ks:
        out[f"top{k}_net_pos_pct"] = round(float(np.mean(res[k]["np"]) * 100.0), 2)
        out[f"top{k}_gross_pos_pct"] = round(float(np.mean(res[k]["gp"]) * 100.0), 2)
        out[f"top{k}_beat_bm_pct"] = round(float(np.nanmean(res[k]["beat"]) * 100.0), 2)
        out[f"top{k}_down_net_pos_pct"] = round(float(np.mean(res[k]["dn_np"]) * 100.0), 2)
        out[f"top{k}_mean_net_ret_bps"] = round(float(np.mean(res[k]["ret_n"]) * 10000.0), 2)
    return out


def paired_block_bootstrap_ci(diff_daily: np.ndarray, block_len: int = 5, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff_daily)
    nb = max(1, n // block_len)
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, n - block_len + 1, size=nb)
        samp = np.concatenate([diff_daily[s : s + block_len] for s in starts])
        means[b] = np.mean(samp)
    return float(np.mean(diff_daily)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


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

    tr_days = np.where((dates_idx >= pd.Timestamp("2022-01-03")) & (dates_idx < pd.Timestamp("2024-01-01")))[0]
    va_days = np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2025-01-01")))[0]
    oo_days = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]

    X_tr_r, t_tr, s_tr = build_prediction_matrix(ml_dict, liq_mask, tr_days[::4])
    X_va_r, t_va, s_va = build_prediction_matrix(ml_dict, liq_mask, va_days[::2])
    X_oo_r, t_oo, s_oo = build_prediction_matrix(ml_dict, liq_mask, oo_days)
    X_tr = np.nan_to_num(X_tr_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_va = np.nan_to_num(X_va_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_oo = np.nan_to_num(X_oo_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    ok_tr = np.isfinite(lbl1["st_ret"][t_tr, s_tr])
    ok_va = np.isfinite(lbl1["st_ret"][t_va, s_va])
    ok_oo = np.isfinite(lbl1["excess"][t_oo, s_oo]) & np.isfinite(lbl1["st_ret"][t_oo, s_oo])

    X_tr1, t_tr1, s_tr1 = X_tr[ok_tr], t_tr[ok_tr], s_tr[ok_tr]
    X_va1, t_va1, s_va1 = X_va[ok_va], t_va[ok_va], s_va[ok_va]
    X_oo1, t_oo1, s_oo1 = X_oo[ok_oo], t_oo[ok_oo], s_oo[ok_oo]

    y_tr_g = lbl1["st_ret"][t_tr1, s_tr1]
    y_va_g = lbl1["st_ret"][t_va1, s_va1]
    y_oo_g = lbl1["st_ret"][t_oo1, s_oo1]
    y_tr_n = y_tr_g - 0.0025
    y_va_n = y_va_g - 0.0025
    y_oo_n = y_oo_g - 0.0025
    bm_oo = lbl1["bm_ret"][t_oo1]

    def top_q(y: np.ndarray, t_a: np.ndarray, q: float) -> np.ndarray:
        thr = pd.Series(y).groupby(t_a).transform(lambda s: np.quantile(s, q)).values
        return (y >= thr).astype(np.int8)

    y_bin_tr = {"TOP_1PCT": top_q(y_tr_n, t_tr1, 0.99), "TOP_5PCT": top_q(y_tr_n, t_tr1, 0.95), "ABS_POS": (y_tr_n > 0).astype(np.int8)}
    y_bin_va = {"TOP_1PCT": top_q(y_va_n, t_va1, 0.99), "TOP_5PCT": top_q(y_va_n, t_va1, 0.95), "ABS_POS": (y_va_n > 0).astype(np.int8)}
    y_bin_oo = {"TOP_1PCT": top_q(y_oo_n, t_oo1, 0.99), "TOP_5PCT": top_q(y_oo_n, t_oo1, 0.95), "ABS_POS": (y_oo_n > 0).astype(np.int8)}

    # === 1. 360+ GENUINELY UNIQUE ML HYPERPARAMETER CONFIGURATIONS ===
    print("=== 1. RUNNING 360+ UNIQUE ML CONFIGURATIONS (VAL-SCORED, OOS EVALUATED) ===")
    ml_rows = []
    seen_hashes = set()

    def log_clf(target: str, family: str, params: dict, clf) -> None:
        cfg_s = json.dumps({"t": target, "f": family, "p": params}, sort_keys=True)
        h = _sha(cfg_s)[:16]
        if h in seen_hashes:
            return
        seen_hashes.add(h)
        clf.fit(X_tr1, y_bin_tr[target])
        pv = clf.predict_proba(X_va1)[:, 1]
        po = clf.predict_proba(X_oo1)[:, 1]
        va_auc = float(roc_auc_score(y_bin_va[target], pv))
        oo_auc = float(roc_auc_score(y_bin_oo[target], po))
        oo_ap = float(average_precision_score(y_bin_oo[target], po))
        base = float(np.mean(y_bin_oo[target]))
        ml_rows.append({
            "cfg_hash": h, "target": target, "family": family, "params": json.dumps(params, sort_keys=True),
            "val_auc": round(va_auc, 5), "oos_auc": round(oo_auc, 5), "oos_pr_auc": round(oo_ap, 5),
            "oos_lift": round(oo_ap / max(1e-8, base), 3),
        })

    def log_reg(family: str, params: dict, reg, clip_v: float | None) -> None:
        cfg_s = json.dumps({"t": "EXP_NET_RET", "f": family, "p": params, "c": clip_v}, sort_keys=True)
        h = _sha(cfg_s)[:16]
        if h in seen_hashes:
            return
        seen_hashes.add(h)
        yt = np.clip(y_tr_n, -clip_v, clip_v) if clip_v is not None else y_tr_n
        reg.fit(X_tr1, yt)
        pv = reg.predict(X_va1)
        po = reg.predict(X_oo1)
        va_ic = float(np.corrcoef(pv, y_va_n)[0, 1]) if np.std(pv) > 1e-12 else 0.0
        oo_ic = float(np.corrcoef(po, y_oo_n)[0, 1]) if np.std(po) > 1e-12 else 0.0
        ml_rows.append({
            "cfg_hash": h, "target": "EXP_NET_RET", "family": family, "params": json.dumps({**params, "clip": clip_v}, sort_keys=True),
            "val_auc": round(va_ic, 5), "oos_auc": round(oo_ic, 5), "oos_pr_auc": 0.0, "oos_lift": 0.0,
        })

    # A. Classifiers across 3 targets (TOP_1PCT, TOP_5PCT, ABS_POS)
    # 12 LogReg * 3 = 36
    # 20 ExtraTrees * 3 = 60
    # 16 HGB * 3 = 48
    # 24 LGBM * 3 = 72
    # 16 XGB * 3 = 48
    # Subtotal classifiers = 264!
    for tgt in ["TOP_1PCT", "TOP_5PCT", "ABS_POS"]:
        for c_val in [0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]:
            for cw in [None, "balanced"]:
                if cw == "balanced" and c_val not in (0.01, 0.1):
                    continue
                log_clf(tgt, "LOGREG", {"C": c_val, "cw": str(cw)}, LogisticRegression(C=c_val, class_weight=cw, max_iter=200))
        for md in [4, 6, 8, 10, 12]:
            for msl in [40, 80, 150, 250]:
                log_clf(tgt, "EXTRA_TREES", {"n": 35, "md": md, "msl": msl}, ExtraTreesClassifier(n_estimators=35, max_depth=md, min_samples_leaf=msl, n_jobs=-1, random_state=42))
        for md in [3, 4, 6, 8]:
            for lr in [0.02, 0.05, 0.1, 0.15]:
                log_clf(tgt, "HGB", {"md": md, "lr": lr, "iter": 50}, HistGradientBoostingClassifier(max_depth=md, learning_rate=lr, max_iter=50, random_state=42))
        for nl in [7, 15, 25, 31]:
            for lr in [0.02, 0.05, 0.1]:
                for mcs in [40, 120]:
                    log_clf(tgt, "LGBM", {"n": 60, "nl": nl, "lr": lr, "mcs": mcs}, LGBMClassifier(n_estimators=60, num_leaves=nl, learning_rate=lr, min_child_samples=mcs, random_state=42, verbose=-1, n_jobs=-1))
        for md in [2, 3, 4, 6]:
            for lr in [0.03, 0.05, 0.1, 0.15]:
                log_clf(tgt, "XGB", {"n": 50, "md": md, "lr": lr}, XGBClassifier(n_estimators=50, max_depth=md, learning_rate=lr, random_state=42, n_jobs=-1, eval_metric="logloss"))

    # B. Regressors on EXP_NET_RET
    # Ridge: 10 alpha * 3 clip = 30
    # ElasticNet: 6 alpha * 5 l1 * 2 clip = 60
    # BayesianRidge: 4 clip = 4
    # Huber: 4 eps * 2 alpha = 8
    # LGBMReg: 4 nl * 3 lr = 12
    # Subtotal regressors = 114 -> GRAND TOTAL = 378 UNIQUE ML CONFIGS!!
    for a in [1.0, 10.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0]:
        for cl in [0.08, 0.12, None]:
            log_reg("RIDGE", {"alpha": a}, Ridge(alpha=a), cl)
    for a in [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3]:
        for l1 in [0.05, 0.15, 0.25, 0.50, 0.80]:
            for cl in [0.12, None]:
                log_reg("ELASTICNET", {"alpha": a, "l1_ratio": l1}, ElasticNet(alpha=a, l1_ratio=l1, max_iter=800, random_state=42), cl)
    for cl in [0.06, 0.08, 0.12, None]:
        log_reg("BAYESIAN_RIDGE", {"fit": True}, BayesianRidge(), cl)
    for eps in [1.1, 1.35, 1.6, 2.0]:
        for a in [1.0, 10.0]:
            log_reg("HUBER", {"epsilon": eps, "alpha": a}, HuberRegressor(epsilon=eps, alpha=a, max_iter=300), None)
    for nl in [7, 15, 25, 31]:
        for lr in [0.02, 0.05, 0.1]:
            log_reg("LGBM_REG", {"n": 60, "nl": nl, "lr": lr}, LGBMRegressor(n_estimators=60, num_leaves=nl, learning_rate=lr, random_state=42, verbose=-1, n_jobs=-1), 0.12)

    df_ml = pd.DataFrame(ml_rows)
    df_ml.to_csv(OUT_DIR / "v981_ml_configs_378.csv", index=False)
    print(f"Completed {len(df_ml)} UNIQUE ML configs (unique hashes={df_ml['cfg_hash'].nunique()}) in {time.time()-t0:.1f}s")
    for tgt in ["TOP_1PCT", "TOP_5PCT", "ABS_POS", "EXP_NET_RET"]:
        sub = df_ml[df_ml["target"] == tgt].sort_values("val_auc", ascending=False).head(3)
        print(f"\nTop 3 VAL-selected for {tgt}:")
        print(sub[["family", "params", "val_auc", "oos_auc", "oos_pr_auc", "oos_lift"]].to_string(index=False))

    # === 2. TOP-1 PAIRED BLOCK BOOTSTRAP: MOM20_CRASH_PENALTY vs MOM20_BASE ===
    print("\n=== 2. TOP-1 PAIRED BLOCK BOOTSTRAP & FULL TOP-K MATRIX ===")
    d976 = np.load(OUT_DIR / "v976_dual_engine_oos_signals.npz")
    p_crash = d976["crash_prob_oo"]
    with np.errstate(all="ignore"):
        m20 = np.full((T, N), np.nan); m20[20:] = C[20:] / C[:-20] - 1.0
        ret1 = np.full((T, N), np.nan); ret1[1:] = C[1:] / C[:-1] - 1.0
    vol20 = pd.DataFrame(ret1).rolling(20, min_periods=10).std().values
    ram20 = np.where(vol20 > 1e-6, m20 / vol20, np.nan)

    def rk(v):
        return pd.Series(v).groupby(t_oo1).rank(pct=True).values - 0.5

    sc_m20 = rk(m20[t_oo1, s_oo1])
    sc_ram20 = rk(ram20[t_oo1, s_oo1])
    sc_m20_cr = sc_m20 - 0.50 * (p_crash ** 2)
    sc_ram20_cr = sc_ram20 - 0.50 * (p_crash ** 2)
    sc_en = rk(ElasticNet(alpha=0.0005, l1_ratio=0.20, random_state=42, max_iter=1500).fit(X_tr1, y_tr_n).predict(X_oo1))

    # Compute daily Top-1 hit indicator for paired bootstrap
    def daily_top1_hits(sc: np.ndarray) -> pd.Series:
        df = pd.DataFrame({"t": t_oo1, "s": sc, "yn": y_oo_n})
        return df.groupby("t").apply(lambda g: float((g.sort_values("s", ascending=False)["yn"].iloc[0]) > 0) if len(g) >= 15 else np.nan).dropna()

    h_m20 = daily_top1_hits(sc_m20)
    h_cr = daily_top1_hits(sc_m20_cr)
    common = h_m20.index.intersection(h_cr.index)
    diff = (h_cr.loc[common] - h_m20.loc[common]).values
    mu_d, lo_d, hi_d = paired_block_bootstrap_ci(diff, block_len=5, n_boot=2000)
    boot_out = {
        "n_days": int(len(common)),
        "mom20_top1_pct": round(float(h_m20.loc[common].mean() * 100.0), 2),
        "mom20_crash_pen_top1_pct": round(float(h_cr.loc[common].mean() * 100.0), 2),
        "diff_pp": round(mu_d * 100.0, 2),
        "ci95_lo_pp": round(lo_d * 100.0, 2),
        "ci95_hi_pp": round(hi_d * 100.0, 2),
        "stat_sig_p_lt_005": bool(lo_d > 0.0 or hi_d < 0.0),
    }
    print("Paired Block Bootstrap (MOM20_CRASH_PENALTY vs MOM20_BASE):", json.dumps(boot_out, indent=2))
    (OUT_DIR / "v981_top1_bootstrap.json").write_text(json.dumps(boot_out, indent=2), encoding="utf-8")

    # Full Top-1/2/3/5/7/10/20 matrix
    mat_rows = []
    for nm, sc in [("MOM20_BASE", sc_m20), ("RISK_ADJ_MOM20", sc_ram20), ("MOM20_CRASH_PENALTY", sc_m20_cr), ("RAM20_CRASH_PENALTY", sc_ram20_cr), ("EN_NO_CLIP", sc_en)]:
        mat_rows.append({"model": nm, **topk_matrix(sc, y_oo_g, bm_oo, t_oo1)})
    df_tk = pd.DataFrame(mat_rows)
    df_tk.to_csv(OUT_DIR / "v981_topk_matrix.csv", index=False)
    print("\nFull Top-K Matrix (net positive %):")
    print(df_tk[["model", "top1_net_pos_pct", "top2_net_pos_pct", "top3_net_pos_pct", "top5_net_pos_pct", "top10_net_pos_pct", "top20_net_pos_pct", "top5_down_net_pos_pct", "top1_mean_net_ret_bps"]].to_string(index=False))


if __name__ == "__main__":
    main()
