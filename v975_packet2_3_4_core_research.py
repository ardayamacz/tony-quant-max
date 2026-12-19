"""XTONY QUANT MAX V9.7.5 — PAKET 2, 3 & 4:
1. Controlled Component Ensemble Ablation (Sector, Volume, ExtraTrees & combinations) + MDD Reduction on Sector Rotation.
2. Root-Cause Decile Analysis (D1..D10) proving why ALL 13 XTONY Score methods lost money in Top-10 long-only despite IC=+0.086!
3. TRUE Confidence-Adaptive Top-K with genuine Top-0 abstention (coverage < 100%, VAL-selected thresholds, paired block bootstrap!).
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression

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


def _rank_norm(p: np.ndarray, t_idx: np.ndarray) -> np.ndarray:
    out = np.zeros_like(p, dtype=np.float64)
    s = pd.Series(p).groupby(t_idx)
    return s.rank(pct=True).values - 0.5


def paired_block_bootstrap_p(diff: np.ndarray, block: int = 5, n_boot: int = 2000, seed: int = 42) -> float:
    x = np.asarray(diff, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20:
        return 1.0
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    hits = 0
    obs = float(np.mean(x))
    for _ in range(n_boot):
        starts = rng.integers(0, max(1, n - block + 1), size=n_blocks)
        idx = np.concatenate([np.arange(st, min(n, st + block)) for st in starts])[:n]
        if (np.mean(x[idx]) - obs) >= abs(obs):
            hits += 1
    return round(float(2.0 * (hits + 1) / (n_boot + 1)), 5)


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

    X_tr_r, t_tr, s_tr = build_prediction_matrix(ml_dict, liq_mask, tr_days[::3])
    X_va_r, t_va, s_va = build_prediction_matrix(ml_dict, liq_mask, val_days[::2])
    X_oo_r, t_oo, s_oo = build_prediction_matrix(ml_dict, liq_mask, oo_days)
    X_tr = np.nan_to_num(X_tr_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_va = np.nan_to_num(X_va_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_oo = np.nan_to_num(X_oo_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    lbl5 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=5)
    ok_tr = np.isfinite(lbl1["excess"][t_tr, s_tr]) & np.isfinite(lbl1["st_ret"][t_tr, s_tr])
    ok_va = np.isfinite(lbl1["excess"][t_va, s_va]) & np.isfinite(lbl1["st_ret"][t_va, s_va])
    ok_oo = np.isfinite(lbl1["excess"][t_oo, s_oo]) & np.isfinite(lbl1["st_ret"][t_oo, s_oo])

    X_tr, t_tr, s_tr = X_tr[ok_tr], t_tr[ok_tr], s_tr[ok_tr]
    X_va, t_va, s_va = X_va[ok_va], t_va[ok_va], s_va[ok_va]
    X_oo, t_oo, s_oo = X_oo[ok_oo], t_oo[ok_oo], s_oo[ok_oo]
    y_j_tr = ((lbl1["st_ret"][t_tr, s_tr] > 0) & (lbl1["excess"][t_tr, s_tr] > 0)).astype(np.int8)
    y_j_oo = ((lbl1["st_ret"][t_oo, s_oo] > 0) & (lbl1["excess"][t_oo, s_oo] > 0)).astype(np.int8)
    st_r1_oo = lbl1["st_ret"][t_oo, s_oo]
    ex_r1_oo = lbl1["excess"][t_oo, s_oo]

    vol_idx = [i for i, c in enumerate(ml_cols) if any(k in c.lower() for k in ("vol", "cmf", "obv", "liq", "ami"))]
    mom_idx = [i for i, c in enumerate(ml_cols) if any(k in c.lower() for k in ("ret", "mom", "rsi", "macd", "trend", "gap"))]

    # Train 3 base components
    m_sec = LogisticRegression(C=0.008, max_iter=150).fit(X_tr[:, mom_idx], y_j_tr)
    m_vol = ExtraTreesClassifier(n_estimators=80, max_depth=8, min_samples_leaf=60, n_jobs=-1, random_state=42).fit(X_tr[:, vol_idx], y_j_tr)
    p_sec_oo = m_sec.predict_proba(X_oo[:, mom_idx])[:, 1]
    p_vol_oo = m_vol.predict_proba(X_oo[:, vol_idx])[:, 1]
    # 5-seed ET
    et_va_l, et_oo_l = [], []
    for sd in [42, 43, 44, 45, 46]:
        clf = ExtraTreesClassifier(n_estimators=80, max_depth=9, min_samples_leaf=60, n_jobs=-1, random_state=sd).fit(X_tr, y_j_tr)
        et_va_l.append(clf.predict_proba(X_va)[:, 1])
        et_oo_l.append(clf.predict_proba(X_oo)[:, 1])
    p_et_va = np.mean(et_va_l, axis=0)
    p_et_oo = np.mean(et_oo_l, axis=0)

    r_sec = _rank_norm(p_sec_oo, t_oo)
    r_vol = _rank_norm(p_vol_oo, t_oo)
    r_et = _rank_norm(p_et_oo, t_oo)

    print("=== V9.7.5 PAKET 2: CONTROLLED COMPONENT ABLATION & MDD REDUCTION ===")
    combos = [
        ("SECTOR_ONLY_REBAL5", r_sec, 5, dict()),
        ("VOLUME_ONLY_REBAL5", r_vol, 5, dict()),
        ("ET5SEED_ONLY_REBAL5", r_et, 5, dict()),
        ("SECTOR_PLUS_VOL_REBAL5", 0.5 * r_sec + 0.5 * r_vol, 5, dict()),
        ("SECTOR_PLUS_ET_REBAL5", 0.5 * r_sec + 0.5 * r_et, 5, dict()),
        ("VOL_PLUS_ET_REBAL5", 0.5 * r_vol + 0.5 * r_et, 5, dict()),
        ("ALL3_EQUAL_REBAL5", (r_sec + r_vol + r_et) / 3.0, 5, dict()),
        ("SECTOR_ONLY_REBAL10", r_sec, 10, dict()),
        ("SECTOR_ONLY_REBAL20", r_sec, 20, dict()),
        ("SECTOR_VT18_REBAL5", r_sec, 5, dict(vol_target_ann=0.18)),
        ("SECTOR_DDB10_18_REBAL5", r_sec, 5, dict(dd_brake_soft=0.10, dd_brake_hard=0.18)),
        ("SECTOR_VT18_DDB10_18_REBAL5", r_sec, 5, dict(vol_target_ann=0.18, dd_brake_soft=0.10, dd_brake_hard=0.18)),
        ("ALL3_VT18_DDB10_18_REBAL10", (r_sec + r_vol + r_et) / 3.0, 10, dict(vol_target_ann=0.18, dd_brake_soft=0.10, dd_brake_hard=0.18)),
    ]
    ab_rows = []
    for cname, sc, reb, kw in combos:
        pmat = np.full((T, N), np.nan, dtype=np.float64)
        pmat[t_oo, s_oo] = sc
        ro = run_v965_backtest(
            pmat, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
            start_idx=oos_start, top_k=10, rebal_step=reb,
            initial_capital=100_000.0, cost_one_way=0.00125, **kw,
        )
        ab_rows.append({
            "variant": cname, "rebal_d": reb,
            "oos_ret_pct": ro["ret_pct"], "cagr_pct": ro["cagr_pct"],
            "mdd_pct": ro["mdd_pct"], "sharpe_rf0": ro["sharpe_rf0"],
            "sharpe_tcmb": ro["sharpe_rf_tcmb"], "down_pos_pct": ro["down_pos_pct"],
            "turnover_ann_pct": ro["turnover_ann_pct"], "total_costs_tl": ro["total_costs_tl"],
            "n_trades": len(ro["trade_log"]), "reconcile_max_diff": ro["max_reconcile_diff_tl"],
        })
    df_ab = pd.DataFrame(ab_rows)
    df_ab.to_csv(OUT_DIR / "v975_controlled_ensemble_ablation.csv", index=False)
    print(df_ab.to_string(index=False))

    # PAKET 3: Root-Cause Decile Analysis of XTONY Score (why ALL 13 lost in Top-10!)
    print("\n=== V9.7.5 PAKET 3: XTONY SCORE DECILE ROOT-CAUSE (D1_LOW -> D10_HIGH, 5d FORWARD) ===")
    ret1 = np.full((T, N), np.nan)
    ret1[1:] = C[1:] / C[:-1] - 1.0
    vol20 = pd.DataFrame(ret1).rolling(20, min_periods=10).std().values
    rng = (H - L) / np.where(O > 0, O, np.nan)
    cmf = extra_feats["cmf_20d"]
    vol_z = extra_feats["vol_z_20d"]
    dec_records = []
    for t in oo_days:
        m = liq_mask[t] & np.isfinite(lbl5["st_ret"][t]) & np.isfinite(lbl5["excess"][t])
        if np.sum(m) < 40:
            continue
        idx = np.where(m)[0]
        sc = (
            pd.Series(-vol20[t, idx]).rank(pct=True).fillna(0.5).values
            + pd.Series(-rng[t, idx]).rank(pct=True).fillna(0.5).values
            + pd.Series(-vol_z[t, idx]).rank(pct=True).fillna(0.5).values
            + pd.Series(cmf[t, idx]).rank(pct=True).fillna(0.5).values
        ) / 4.0
        dec = pd.qcut(pd.Series(sc).rank(method="first"), 10, labels=False).values + 1
        for d in range(1, 11):
            dm = dec == d
            dec_records.append({
                "decile": int(d),
                "mean_5d_gross_pct": float(np.mean(lbl5["st_ret"][t, idx[dm]]) * 100.0),
                "mean_5d_net_25bps_pct": float((np.mean(lbl5["st_ret"][t, idx[dm]]) - 0.0025) * 100.0),
                "mean_5d_excess_pct": float(np.mean(lbl5["excess"][t, idx[dm]]) * 100.0),
                "mean_vol20_ann_pct": float(np.nanmean(vol20[t, idx[dm]]) * np.sqrt(252) * 100.0),
            })
    df_dec = pd.DataFrame(dec_records).groupby("decile").mean().round(3).reset_index()
    df_dec.to_csv(OUT_DIR / "v975_xtony_score_decile_rootcause.csv", index=False)
    print(df_dec.to_string(index=False))

    # PAKET 4: TRUE Confidence-Adaptive Top-K (genuine Top-0 abstention, coverage < 100%!)
    print("\n=== V9.7.5 PAKET 4: TRUE CONFIDENCE-ADAPTIVE TOP-K (REAL TOP-0 ABSTENTION!) ===")
    df_oo = pd.DataFrame({"day": t_oo, "prob": p_et_oo, "y_joint": y_j_oo, "st_ret": st_r1_oo, "excess": ex_r1_oo})
    n_oos_days = df_oo["day"].nunique()
    # Daily FIXED_TOP_5 baseline series for paired block bootstrap
    f5 = df_oo.sort_values(["day", "prob"], ascending=[True, False]).groupby("day").head(5)
    f5_day_ret = f5.groupby("day")["st_ret"].mean()

    tk_rows = []
    for k in [1, 2, 3, 5, 7, 10, 20]:
        pk = df_oo.sort_values(["day", "prob"], ascending=[True, False]).groupby("day").head(k)
        day_r = pk.groupby("day")["st_ret"].mean().reindex(f5_day_ret.index, fill_value=0.0)
        p_boot = paired_block_bootstrap_p((day_r - f5_day_ret).values) if k != 5 else 1.0
        tk_rows.append({
            "mode": f"FIXED_TOP_{k}", "val_thr_pct": None, "active_days": int(pk["day"].nunique()),
            "top0_days": int(n_oos_days - pk["day"].nunique()), "coverage_pct": 100.0,
            "n_picks": int(len(pk)), "gross_joint_pct": round(float(pk["y_joint"].mean() * 100.0), 2),
            "mean_pick_ret_pct": round(float(pk["st_ret"].mean() * 100.0), 3),
            "mean_pick_excess_pct": round(float(pk["excess"].mean() * 100.0), 3),
            "boot_p_vs_fixed5": p_boot,
        })

    for qpct in [0.90, 0.95, 0.97, 0.98, 0.99]:
        thr = float(np.quantile(p_et_va, qpct))
        pk = df_oo[df_oo["prob"] >= thr].sort_values(["day", "prob"], ascending=[True, False]).groupby("day").head(5)
        act_days = int(pk["day"].nunique())
        cov = round(100.0 * act_days / n_oos_days, 1)
        if len(pk) == 0:
            tk_rows.append({
                "mode": f"ADAPTIVE_TOP5_Q{int(qpct*100)}", "val_thr_pct": round(thr, 4),
                "active_days": 0, "top0_days": int(n_oos_days), "coverage_pct": 0.0,
                "n_picks": 0, "gross_joint_pct": None, "mean_pick_ret_pct": None,
                "mean_pick_excess_pct": None, "boot_p_vs_fixed5": 1.0,
            })
            continue
        day_r = pk.groupby("day")["st_ret"].mean().reindex(f5_day_ret.index, fill_value=0.0)
        p_boot = paired_block_bootstrap_p((day_r - f5_day_ret).values)
        tk_rows.append({
            "mode": f"ADAPTIVE_TOP5_Q{int(qpct*100)}", "val_thr_pct": round(thr, 4),
            "active_days": act_days, "top0_days": int(n_oos_days - act_days), "coverage_pct": cov,
            "n_picks": int(len(pk)), "gross_joint_pct": round(float(pk["y_joint"].mean() * 100.0), 2),
            "mean_pick_ret_pct": round(float(pk["st_ret"].mean() * 100.0), 3),
            "mean_pick_excess_pct": round(float(pk["excess"].mean() * 100.0), 3),
            "boot_p_vs_fixed5": p_boot,
        })
    df_tk = pd.DataFrame(tk_rows)
    df_tk.to_csv(OUT_DIR / "v975_true_adaptive_topk.csv", index=False)
    print(df_tk.to_string(index=False))
    print(f"\nDONE in {round(time.time() - t0, 2)}s")


if __name__ == "__main__":
    main()
