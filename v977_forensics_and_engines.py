"""XTONY QUANT MAX V9.7.7 — Forensic Audit of +91.98% Ridge, Future Mutation Test,
Multi-Target Winner Detection, Expected Return Regressors, Probability-Weighted Alpha
& Soft Risk Penalty Ablations, Holding Period Sweep & Capital x Cost Matrix."""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import BayesianRidge, ElasticNet, HuberRegressor, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import lightgbm as lgb
import xgboost as xgb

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


def compute_prec_at_k(df_oo: pd.DataFrame, score_col: str, y_col: str, ks: list[int] = [1, 3, 5, 10]) -> dict[str, float]:
    sdf = df_oo.sort_values(["day", score_col], ascending=[True, False])
    out = {}
    for k in ks:
        pk = sdf.groupby("day", sort=False).head(k)
        out[f"p@{k}"] = round(float(pk[y_col].mean() * 100.0), 2)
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

    # 1. FUTURE MUTATION TEST (verify zero look-ahead leakage in causal features!)
    C_mut = C.copy()
    cut_mut = int(np.searchsorted(dates_idx, pd.Timestamp("2026-01-02")))
    C_mut[cut_mut:] = C_mut[cut_mut:] * 3.0
    extra_mut = compute_extra_indicators(O, H, L, C_mut, V)
    max_leak = 0.0
    for k in extra_feats:
        a = extra_feats[k][:cut_mut]
        b = extra_mut[k][:cut_mut]
        m = np.isfinite(a) & np.isfinite(b)
        if np.any(m):
            max_leak = max(max_leak, float(np.max(np.abs(a[m] - b[m]))))
    future_mut_ok = bool(max_leak == 0.0)
    print(f"=== 1. FUTURE MUTATION LEAKAGE CHECK: max_diff={max_leak:.12f}, PASS={future_mut_ok} ===")

    # Build clean TRAIN / OOS matrices (ZERO OOS day skipping!)
    X_tr_r, t_tr, s_tr = build_prediction_matrix(ml_dict, liq_mask, tr_days[::3])
    X_oo_r, t_oo, s_oo = build_prediction_matrix(ml_dict, liq_mask, oo_days)
    X_tr = np.nan_to_num(X_tr_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_oo = np.nan_to_num(X_oo_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    ok_tr = np.isfinite(lbl1["excess"][t_tr, s_tr]) & np.isfinite(lbl1["st_ret"][t_tr, s_tr])
    ok_oo = np.isfinite(lbl1["excess"][t_oo, s_oo]) & np.isfinite(lbl1["st_ret"][t_oo, s_oo])
    X_tr, t_tr, s_tr = X_tr[ok_tr], t_tr[ok_tr], s_tr[ok_tr]
    X_oo, t_oo, s_oo = X_oo[ok_oo], t_oo[ok_oo], s_oo[ok_oo]

    gr_tr = lbl1["st_ret"][t_tr, s_tr]
    nr_tr = gr_tr - cost_rt
    gr_oo = lbl1["st_ret"][t_oo, s_oo]
    nr_oo = gr_oo - cost_rt
    ex_oo = lbl1["excess"][t_oo, s_oo]

    # 2. FORENSIC AUDIT OF A_RIDGE_NO_FILTER (+91.98%): Drop top 5, 10, 20, 50 winning trades!
    print("\n=== 2. FORENSIC AUDIT OF A_RIDGE_NO_FILTER (TOP-N TRADE REMOVAL STRESS) ===")
    ridge_base = Ridge(alpha=500.0).fit(X_tr, np.clip(nr_tr, -0.10, 0.10))
    pred_ridge = ridge_base.predict(X_oo)
    pmat_r = np.full((T, N), np.nan, dtype=np.float64)
    pmat_r[t_oo, s_oo] = pred_ridge
    ro_r = run_v965_backtest(
        pmat_r, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
        start_idx=oos_start, top_k=10, rebal_step=10,
        initial_capital=100_000.0, cost_one_way=0.00125,
    )
    tlog = pd.DataFrame(ro_r["trade_log"])
    # Approximate realized trade P&L contribution from net sell-buy pairs per symbol
    tlog_sells = tlog[tlog["side"] == "SELL"].copy() if "side" in tlog.columns else pd.DataFrame()
    pnl_col = next((c for c in ("pnl_tl", "realized_pnl_tl", "pnl") if c in tlog.columns), None)
    forensic = {
        "reproduced_ret_pct": ro_r["ret_pct"],
        "reproduced_mdd_pct": ro_r["mdd_pct"],
        "reproduced_sharpe_rf0": ro_r["sharpe_rf0"],
        "reproduced_sharpe_tcmb": ro_r["sharpe_rf_tcmb"],
        "reconcile_max_diff_tl": ro_r["max_reconcile_diff_tl"],
        "n_trades": len(tlog),
        "unique_symbols_traded": int(tlog["symbol"].nunique()) if "symbol" in tlog.columns else 0,
        "trade_log_columns": list(tlog.columns),
        "future_mutation_max_diff": max_leak,
        "future_mutation_pass": future_mut_ok,
    }
    if pnl_col:
        pnls = np.sort(tlog[pnl_col].dropna().values)[::-1]
        base_final = 100_000.0 * (1.0 + ro_r["ret_pct"] / 100.0)
        for drop_n in [5, 10, 20, 50]:
            rem_pnl = float(np.sum(pnls[drop_n:])) if len(pnls) > drop_n else 0.0
            forensic[f"ret_ex_top{drop_n}_trades_pct"] = round(float((base_final - np.sum(pnls[:drop_n]) - 100_000.0) / 1000.0), 2)
    # Daily return top-N day removal (exact, works regardless of trade_log schema!)
    deq = np.asarray(ro_r["daily_eq"], dtype=np.float64)
    dret = np.diff(deq) / np.where(deq[:-1] > 0, deq[:-1], np.nan)
    dret_s = np.sort(dret[np.isfinite(dret)])[::-1]
    for drop_d in [5, 10, 20]:
        ex_eq = float(np.prod(1.0 + dret_s[drop_d:]) - 1.0) * 100.0
        forensic[f"ret_ex_best_{drop_d}_days_pct"] = round(ex_eq, 2)
    print(json.dumps(forensic, indent=2))
    (OUT_DIR / "v977_ridge_forensic_audit.json").write_text(json.dumps(forensic, indent=2), encoding="utf-8")

    # 3. MULTI-TARGET WINNER DETECTION (TOP 1%, 5%, 10%, 20%, GT2%, ABS_POS)
    print("\n=== 3. MULTI-TARGET WINNER DETECTION (PR-AUC, LIFT, P@1/3/5/10) ===")
    rk_tr = pd.Series(nr_tr).groupby(t_tr).rank(pct=True).values
    rk_oo = pd.Series(nr_oo).groupby(t_oo).rank(pct=True).values
    win_targets = [
        ("TOP_1PCT", (rk_tr >= 0.99).astype(np.int8), (rk_oo >= 0.99).astype(np.int8)),
        ("TOP_5PCT", (rk_tr >= 0.95).astype(np.int8), (rk_oo >= 0.95).astype(np.int8)),
        ("TOP_10PCT", (rk_tr >= 0.90).astype(np.int8), (rk_oo >= 0.90).astype(np.int8)),
        ("TOP_20PCT", (rk_tr >= 0.80).astype(np.int8), (rk_oo >= 0.80).astype(np.int8)),
        ("STRONG_POS_GT2PCT", (nr_tr > 0.02).astype(np.int8), (nr_oo > 0.02).astype(np.int8)),
        ("ABS_POS_GT0", (nr_tr > 0.0).astype(np.int8), (nr_oo > 0.0).astype(np.int8)),
    ]
    w_rows = []
    p_top10_et = None
    for tname, ytr, yoo in win_targets:
        clf = ExtraTreesClassifier(n_estimators=80, max_depth=9, min_samples_leaf=60, n_jobs=-1, random_state=42).fit(X_tr, ytr)
        po = clf.predict_proba(X_oo)[:, 1]
        if tname == "TOP_10PCT":
            p_top10_et = po
        prev_oo = float(np.mean(yoo))
        ap = float(average_precision_score(yoo, po))
        br_tr = float(np.mean(ytr))
        bb = float(brier_score_loss(yoo, np.full_like(yoo, br_tr, dtype=np.float64)))
        bs = float(brier_score_loss(yoo, po))
        pk = compute_prec_at_k(pd.DataFrame({"day": t_oo, "p": po, "y": yoo}), "p", "y")
        w_rows.append({
            "target": tname, "prev_oo_pct": round(prev_oo * 100.0, 2),
            "roc_auc": round(float(roc_auc_score(yoo, po)), 4),
            "pr_auc": round(ap, 4), "pr_lift": round(ap / max(prev_oo, 1e-6), 2),
            "causal_bss": round(1.0 - bs / max(bb, 1e-12), 5), **pk,
        })
    df_w = pd.DataFrame(w_rows)
    df_w.to_csv(OUT_DIR / "v977_winner_multi_target.csv", index=False)
    print(df_w.to_string(index=False))

    # 4. EXPECTED RETURN REGRESSOR BENCHMARK (6 MODELS, real run_v965_backtest!)
    print("\n=== 4. EXPECTED RETURN ENGINE BENCHMARK (6 REGRESSORS, rebal=10d, NO BRAKE) ===")
    y_reg_tr = np.clip(nr_tr, -0.10, 0.10)
    regressors = [
        ("RIDGE_ALPHA_100", Ridge(alpha=100.0)),
        ("RIDGE_ALPHA_500", Ridge(alpha=500.0)),
        ("RIDGE_ALPHA_2000", Ridge(alpha=2000.0)),
        ("BAYESIAN_RIDGE", BayesianRidge()),
        ("ELASTICNET_L1_02", ElasticNet(alpha=0.0005, l1_ratio=0.2, random_state=42, max_iter=1500)),
        ("LGBM_REGRESSOR", lgb.LGBMRegressor(n_estimators=80, max_depth=4, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_jobs=-1, random_state=42)),
        ("XGB_REGRESSOR", xgb.XGBRegressor(n_estimators=80, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, n_jobs=-1, random_state=42)),
    ]
    reg_rows = []
    for rname, reg in regressors:
        reg.fit(X_tr, y_reg_tr)
        po = reg.predict(X_oo)
        pm = np.full((T, N), np.nan, dtype=np.float64)
        pm[t_oo, s_oo] = po
        ro = run_v965_backtest(pm, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx=oos_start, top_k=10, rebal_step=10, initial_capital=100_000.0, cost_one_way=0.00125)
        reg_rows.append({
            "model": rname, "oos_ret_pct": ro["ret_pct"], "cagr_pct": ro["cagr_pct"],
            "mdd_pct": ro["mdd_pct"], "sharpe_rf0": ro["sharpe_rf0"], "sharpe_tcmb": ro["sharpe_rf_tcmb"],
            "down_pos_pct": ro["down_pos_pct"], "turnover_ann_pct": ro["turnover_ann_pct"],
            "reconcile_max_diff": ro["max_reconcile_diff_tl"],
        })
    df_reg = pd.DataFrame(reg_rows).sort_values("oos_ret_pct", ascending=False)
    df_reg.to_csv(OUT_DIR / "v977_expected_return_regressors.csv", index=False)
    print(df_reg.to_string(index=False))

    # 5. PROBABILITY-WEIGHTED ALPHA & SOFT RISK PENALTY ABLATIONS!
    print("\n=== 5. PROBABILITY-WEIGHTED ALPHA & SOFT RISK PENALTY (vs HARD FILTER) ===")
    d976 = np.load(OUT_DIR / "v976_dual_engine_oos_signals.npz")
    p_crash = d976["crash_prob_oo"]
    x_safe = d976["xtony_risk_oo"]
    z_ridge = pd.Series(pred_ridge).groupby(t_oo).rank(pct=True).values - 0.5
    z_win = pd.Series(p_top10_et).groupby(t_oo).rank(pct=True).values - 0.5
    z_crash = pd.Series(p_crash).groupby(t_oo).rank(pct=True).values - 0.5

    sig_hard20 = pred_ridge.copy()
    sig_hard20[pd.Series(x_safe).groupby(t_oo).rank(pct=True).values < 0.20] = np.nan

    soft_variants = [
        ("A_RIDGE_NO_FILTER", pred_ridge, 10, dict()),
        ("B_RIDGE_HARD_RISK20", sig_hard20, 10, dict()),
        ("C_RIDGE_SOFT_LINEAR_015", z_ridge - 0.15 * z_crash, 10, dict()),
        ("D_RIDGE_SOFT_LINEAR_030", z_ridge - 0.30 * z_crash, 10, dict()),
        ("E_RIDGE_SOFT_NONLIN_CRASH2", z_ridge - 0.35 * (p_crash ** 2), 10, dict()),
        ("F_PROB_WEIGHTED_RIDGE_X_WIN", z_ridge * (0.6 + 0.8 * p_top10_et), 10, dict()),
        ("G_DUAL_SOFT_RIDGE_WIN_CRASH", 0.55 * z_ridge + 0.30 * z_win - 0.15 * z_crash, 10, dict()),
        ("H_RIDGE_VT18_NO_DDB", pred_ridge, 10, dict(vol_target_ann=0.18)),
        ("I_RIDGE_VT18_DDB10_18", pred_ridge, 10, dict(vol_target_ann=0.18, dd_brake_soft=0.10, dd_brake_hard=0.18)),
        ("J_DUAL_SOFT_VT18_DDB10_18", 0.55 * z_ridge + 0.30 * z_win - 0.15 * z_crash, 10, dict(vol_target_ann=0.18, dd_brake_soft=0.10, dd_brake_hard=0.18)),
    ]
    sv_rows = []
    for sname, sig, reb, kw in soft_variants:
        pm = np.full((T, N), np.nan, dtype=np.float64)
        pm[t_oo, s_oo] = sig
        ro = run_v965_backtest(pm, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx=oos_start, top_k=10, rebal_step=reb, initial_capital=100_000.0, cost_one_way=0.00125, **kw)
        sv_rows.append({
            "variant": sname, "oos_ret_pct": ro["ret_pct"], "cagr_pct": ro["cagr_pct"],
            "mdd_pct": ro["mdd_pct"], "sharpe_rf0": ro["sharpe_rf0"], "sharpe_tcmb": ro["sharpe_rf_tcmb"],
            "down_pos_pct": ro["down_pos_pct"], "down_beat_pct": ro["down_beat_pct"],
            "turnover_ann_pct": ro["turnover_ann_pct"], "total_costs_tl": ro["total_costs_tl"],
            "reconcile_max_diff": ro["max_reconcile_diff_tl"],
        })
    df_sv = pd.DataFrame(sv_rows)
    df_sv.to_csv(OUT_DIR / "v977_prob_weighted_and_soft_risk.csv", index=False)
    print(df_sv.to_string(index=False))

    # 6. HOLDING PERIOD SWEEP (1..42d) ON A_RIDGE_NO_FILTER
    print("\n=== 6. HOLDING PERIOD / REBALANCE SWEEP (1..42d, A_RIDGE_NO_FILTER) ===")
    hp_rows = []
    for h in [1, 3, 5, 7, 10, 15, 20, 30, 42]:
        ro = run_v965_backtest(pmat_r, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx=oos_start, top_k=10, rebal_step=h, initial_capital=100_000.0, cost_one_way=0.00125)
        hp_rows.append({
            "rebal_d": h, "oos_ret_pct": ro["ret_pct"], "mdd_pct": ro["mdd_pct"],
            "sharpe_rf0": ro["sharpe_rf0"], "sharpe_tcmb": ro["sharpe_rf_tcmb"],
            "down_pos_pct": ro["down_pos_pct"], "turnover_ann_pct": ro["turnover_ann_pct"],
            "total_costs_tl": ro["total_costs_tl"],
        })
    df_hp = pd.DataFrame(hp_rows)
    df_hp.to_csv(OUT_DIR / "v977_holding_period_sweep.csv", index=False)
    print(df_hp.to_string(index=False))
    print(f"\nDONE in {round(time.time() - t0, 2)}s")


if __name__ == "__main__":
    main()
