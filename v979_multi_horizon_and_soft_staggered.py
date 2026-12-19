"""XTONY QUANT MAX V9.7.9 — Multi-Horizon Alpha Intelligence (1,2,3,5,10,20d),
Phase-Invariant Staggered Rebalance on E_EN_SOFT_NONLIN_CRASH2 (+170.21%) &
G_EN_VAL_SOFT_NONLIN_CRASH2 (+94.62%), Soft-Risk Penalty Shapes & Probability Monotonicity."""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import ElasticNet

import v960_alpha_ml_and_perf as v60
from v965_core_engines import build_tr_rf_daily, run_v965_backtest
from v967_aligned_lab import compute_aligned_labels
from v968_core_and_research import build_prediction_matrix
from v970_daily_divergence_and_indicators import compute_extra_indicators
from v978_packet1_2_elasticnet_and_staggered import run_staggered_backtest

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def enforce_prob_monotonicity(prob_matrix: np.ndarray) -> np.ndarray:
    """Enforce P(ret > t_0) >= P(ret > t_1) >= ... >= P(ret > t_k) row-wise."""
    out = np.clip(prob_matrix.copy(), 0.0, 1.0)
    for j in range(1, out.shape[1]):
        out[:, j] = np.minimum(out[:, j], out[:, j - 1])
    return out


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
    oo_days = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]
    oos_start = int(oo_days[0])
    cost_rt = 0.0025

    X_tr_r, t_tr, s_tr = build_prediction_matrix(ml_dict, liq_mask, tr_days[::3])
    X_oo_r, t_oo, s_oo = build_prediction_matrix(ml_dict, liq_mask, oo_days)
    X_tr = np.nan_to_num(X_tr_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_oo = np.nan_to_num(X_oo_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    ok_oo1 = np.isfinite(lbl1["excess"][t_oo, s_oo]) & np.isfinite(lbl1["st_ret"][t_oo, s_oo])
    X_oo1 = X_oo[ok_oo1]
    t_oo1 = t_oo[ok_oo1]
    s_oo1 = s_oo[ok_oo1]

    def rk(x: np.ndarray) -> np.ndarray:
        return pd.Series(x).groupby(t_oo1).rank(pct=True).values - 0.5

    # 1. MULTI-HORIZON ELASTICNET (h = 1, 2, 3, 5, 10, 20d)
    print("=== 1. MULTI-HORIZON ELASTICNET ALPHA (1, 2, 3, 5, 10, 20d + BLENDS) ===")
    hz_ranks: dict[int, np.ndarray] = {}
    mh_rows = []
    for h in [1, 2, 3, 5, 10, 20]:
        lbl_h = compute_aligned_labels(O, C, bm_O, bm_C, horizon=h)
        ok_tr_h = np.isfinite(lbl_h["st_ret"][t_tr, s_tr])
        nr_tr_h = lbl_h["st_ret"][t_tr[ok_tr_h], s_tr[ok_tr_h]] - cost_rt
        clip_h = min(0.25, 0.08 * np.sqrt(h))
        m_h = ElasticNet(alpha=0.0005, l1_ratio=0.20, random_state=42, max_iter=1500).fit(
            X_tr[ok_tr_h], np.clip(nr_tr_h, -clip_h, clip_h)
        )
        po = m_h.predict(X_oo1)
        hz_ranks[h] = rk(po)
        pm = np.full((T, N), np.nan, dtype=np.float64)
        pm[t_oo1, s_oo1] = hz_ranks[h]
        ro = run_v965_backtest(
            pm, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
            start_idx=oos_start, top_k=10, rebal_step=10,
            initial_capital=100_000.0, cost_one_way=0.00125,
        )
        mh_rows.append({
            "model": f"EN_H{h}D", "n_nonzero": int(np.sum(np.abs(m_h.coef_) > 1e-10)),
            "oos_ret_pct": ro["ret_pct"], "cagr_pct": ro["cagr_pct"],
            "mdd_pct": ro["mdd_pct"], "sharpe_rf0": ro["sharpe_rf0"],
            "sharpe_tcmb": ro["sharpe_rf_tcmb"], "down_pos_pct": ro["down_pos_pct"],
            "turnover_ann_pct": ro["turnover_ann_pct"], "reconcile_max_diff": ro["max_reconcile_diff_tl"],
        })

    # Blends
    blends = {
        "MH_EQUAL_ALL6": np.mean([hz_ranks[h] for h in [1, 2, 3, 5, 10, 20]], axis=0),
        "MH_SHORT_1_3_5": (hz_ranks[1] + hz_ranks[3] + hz_ranks[5]) / 3.0,
        "MH_SWING_5_10_20": (hz_ranks[5] + hz_ranks[10] + hz_ranks[20]) / 3.0,
    }
    for bname, bsc in blends.items():
        pm = np.full((T, N), np.nan, dtype=np.float64)
        pm[t_oo1, s_oo1] = bsc
        ro = run_v965_backtest(
            pm, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
            start_idx=oos_start, top_k=10, rebal_step=10,
            initial_capital=100_000.0, cost_one_way=0.00125,
        )
        mh_rows.append({
            "model": bname, "n_nonzero": -1,
            "oos_ret_pct": ro["ret_pct"], "cagr_pct": ro["cagr_pct"],
            "mdd_pct": ro["mdd_pct"], "sharpe_rf0": ro["sharpe_rf0"],
            "sharpe_tcmb": ro["sharpe_rf_tcmb"], "down_pos_pct": ro["down_pos_pct"],
            "turnover_ann_pct": ro["turnover_ann_pct"], "reconcile_max_diff": ro["max_reconcile_diff_tl"],
        })
    df_mh = pd.DataFrame(mh_rows)
    df_mh.to_csv(OUT_DIR / "v979_multi_horizon_elasticnet.csv", index=False)
    print(df_mh.to_string(index=False))

    # 2. STAGGERED REBALANCE & ALL 10 PHASES ON SOFT-RISK ELASTICNET MODELS!
    d976 = np.load(OUT_DIR / "v976_dual_engine_oos_signals.npz")
    p_crash = d976["crash_prob_oo"]
    ok_tr1 = np.isfinite(lbl1["st_ret"][t_tr, s_tr])
    nr_tr1 = lbl1["st_ret"][t_tr[ok_tr1], s_tr[ok_tr1]] - cost_rt
    en_val = ElasticNet(alpha=0.0005, l1_ratio=0.05, random_state=42, max_iter=1500).fit(
        X_tr[ok_tr1], np.clip(nr_tr1, -0.06, 0.06)
    )
    z_env = rk(en_val.predict(X_oo1))
    z_en02 = hz_ranks[1]

    sig_e = z_en02 - 0.35 * (p_crash ** 2)
    sig_g = z_env - 0.35 * (p_crash ** 2)
    sig_mh = blends["MH_EQUAL_ALL6"] - 0.35 * (p_crash ** 2)

    pm_e = np.full((T, N), np.nan, dtype=np.float64); pm_e[t_oo1, s_oo1] = sig_e
    pm_g = np.full((T, N), np.nan, dtype=np.float64); pm_g[t_oo1, s_oo1] = sig_g
    pm_mh = np.full((T, N), np.nan, dtype=np.float64); pm_mh[t_oo1, s_oo1] = sig_mh

    print("\n=== 2. ALL 10 REBALANCE PHASES (OFFSET 0..9, rebal=10d) ON SOFT-RISK MODELS ===")
    ph_rows = []
    for mname, pm in [("E_EN_SOFT_CR2", pm_e), ("G_EN_VAL_SOFT_CR2", pm_g), ("MH_ALL6_SOFT_CR2", pm_mh)]:
        for off in range(10):
            r = run_v965_backtest(
                pm, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
                start_idx=oos_start + off, top_k=10, rebal_step=10,
                initial_capital=100_000.0, cost_one_way=0.00125,
            )
            ph_rows.append({
                "model": mname, "offset": off, "oos_ret_pct": r["ret_pct"],
                "mdd_pct": r["mdd_pct"], "sharpe_rf0": r["sharpe_rf0"], "sharpe_tcmb": r["sharpe_rf_tcmb"],
                "reconcile_max_diff": r["max_reconcile_diff_tl"],
            })
    df_ph = pd.DataFrame(ph_rows)
    df_ph.to_csv(OUT_DIR / "v979_soft_risk_10phases.csv", index=False)
    print(df_ph.groupby("model")[["oos_ret_pct", "mdd_pct", "sharpe_rf0"]].agg(["min", "median", "mean", "max"]).round(2))
    print("Positive phase rate:", df_ph.groupby("model")["oos_ret_pct"].apply(lambda s: round(float((s > 0).mean() * 100.0), 1)).to_dict())

    print("\n=== 3. STAGGERED TRANCHE PORTFOLIOS (1, 2, 5, 10 TRANCHES) ===")
    st_rows = []
    for mname, pm in [("E_EN_SOFT_CR2", pm_e), ("G_EN_VAL_SOFT_CR2", pm_g), ("MH_ALL6_SOFT_CR2", pm_mh)]:
        for nt in [1, 2, 5, 10]:
            st = run_staggered_backtest(pm, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, oos_start, rebal_step=10, n_tranches=nt)
            st_rows.append({"model": mname, **st})
    df_st = pd.DataFrame(st_rows)
    df_st.to_csv(OUT_DIR / "v979_soft_risk_staggered.csv", index=False)
    print(df_st[["model", "n_tranches", "oos_ret_pct", "mdd_pct", "sharpe_rf0", "sharpe_tcmb", "ann_vol_pct"]].to_string(index=False))

    # 4. SOFT-RISK PENALTY SHAPE COMPARISON (LINEAR, QUADRATIC, CUBIC, EXP, NONE)
    print("\n=== 4. SOFT-RISK PENALTY SHAPE COMPARISON (ON EN_L1_02, rebal=10d) ===")
    shapes = [
        ("NONE", z_en02),
        ("LINEAR_015", z_en02 - 0.15 * p_crash),
        ("QUADRATIC_035", z_en02 - 0.35 * (p_crash ** 2)),
        ("CUBIC_070", z_en02 - 0.70 * (p_crash ** 3)),
        ("EXP_020", z_en02 - 0.20 * (np.exp(p_crash) - 1.0)),
    ]
    sh_rows = []
    for sname, sc in shapes:
        pm = np.full((T, N), np.nan, dtype=np.float64)
        pm[t_oo1, s_oo1] = sc
        ro = run_v965_backtest(pm, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx=oos_start, top_k=10, rebal_step=10, initial_capital=100_000.0, cost_one_way=0.00125)
        sh_rows.append({
            "shape": sname, "oos_ret_pct": ro["ret_pct"], "mdd_pct": ro["mdd_pct"],
            "sharpe_rf0": ro["sharpe_rf0"], "sharpe_tcmb": ro["sharpe_rf_tcmb"],
            "down_beat_pct": ro["down_beat_pct"], "reconcile_max_diff": ro["max_reconcile_diff_tl"],
        })
    df_sh = pd.DataFrame(sh_rows)
    df_sh.to_csv(OUT_DIR / "v979_soft_risk_shapes.csv", index=False)
    print(df_sh.to_string(index=False))

    # 5. PROBABILITY MONOTONICITY CHECK (P(>0) >= P(>1%) >= P(>2%) >= P(>3%) >= P(>5%))
    print("\n=== 5. PROBABILITY MONOTONICITY CHECK ===")
    nr_oo1 = lbl1["st_ret"][t_oo1, s_oo1] - cost_rt
    raw_probs = []
    for thr in [0.0, 0.01, 0.02, 0.03, 0.05]:
        clf = ExtraTreesClassifier(n_estimators=40, max_depth=8, min_samples_leaf=80, n_jobs=-1, random_state=42).fit(
            X_tr[ok_tr1], (nr_tr1 > thr).astype(np.int8)
        )
        raw_probs.append(clf.predict_proba(X_oo1)[:, 1])
    P_raw = np.column_stack(raw_probs)
    raw_violations = int(np.sum(P_raw[:, 1:] > P_raw[:, :-1]))
    P_mono = enforce_prob_monotonicity(P_raw)
    mono_violations = int(np.sum(P_mono[:, 1:] > P_mono[:, :-1]))
    prob_check = {
        "n_oos_rows": int(P_raw.shape[0]),
        "thresholds": [0.0, 0.01, 0.02, 0.03, 0.05],
        "raw_monotonicity_violations": raw_violations,
        "enforced_monotonicity_violations": mono_violations,
        "mean_probs_enforced": [round(float(x), 4) for x in np.mean(P_mono, axis=0)],
    }
    print(json.dumps(prob_check, indent=2))
    (OUT_DIR / "v979_probability_monotonicity.json").write_text(json.dumps(prob_check, indent=2), encoding="utf-8")
    print(f"\nDONE in {round(time.time() - t0, 2)}s")


if __name__ == "__main__":
    main()
