"""XTONY QUANT MAX V9.7.8 — PAKET 1, 2 & 6:
1. Forensic Audit of ELASTICNET_L1_02 (+142.64%): exact reproduction, factor sparsity vs Ridge,
   ex-best 5/10/20/50 day stress, skew/kurtosis, monthly positive ratio.
2. 60 unique ElasticNet hyperparameter configurations (VAL-selected, zero OOS peeking!).
3. ALL 10 rebalance start phases (offset 0..9) for rebal=10d on ELASTICNET_L1_02 & RIDGE_ALPHA_500.
4. TRUE Staggered Rebalance Tranche Portfolio (2, 5, 10 overlapping tranches) killing phase sensitivity!
"""
from __future__ import annotations

import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.linear_model import BayesianRidge, ElasticNet, Ridge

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


def run_staggered_backtest(
    pmat: np.ndarray,
    dates_str: list[str],
    syms: list[str],
    O: np.ndarray, H: np.ndarray, L: np.ndarray, C: np.ndarray,
    V_tl: np.ndarray, bm_C: np.ndarray, rf_daily: np.ndarray,
    oos_start: int,
    rebal_step: int = 10,
    n_tranches: int = 5,
    top_k: int = 10,
    cost_one_way: float = 0.00125,
    initial_capital: float = 100_000.0,
) -> dict:
    offsets = np.linspace(0, rebal_step - 1, n_tranches, dtype=int).tolist()
    eqs = []
    tot_costs = 0.0
    tot_trades = 0
    for off in offsets:
        r = run_v965_backtest(
            pmat, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
            start_idx=oos_start + int(off), top_k=top_k, rebal_step=rebal_step,
            initial_capital=initial_capital / n_tranches, cost_one_way=cost_one_way,
        )
        # Pad initial capital before tranche start so all curves align
        pad = [initial_capital / n_tranches] * int(off)
        eqs.append(np.asarray(pad + list(r["daily_eq"]), dtype=np.float64))
        tot_costs += float(r["total_costs_tl"])
        tot_trades += int(len(r["trade_log"]))
    min_len = min(len(e) for e in eqs)
    comb_eq = np.sum([e[:min_len] for e in eqs], axis=0)
    ret_pct = (comb_eq[-1] / comb_eq[0] - 1.0) * 100.0
    peak = np.maximum.accumulate(comb_eq)
    mdd_pct = float(np.min(comb_eq / peak - 1.0) * 100.0)
    dret = np.diff(comb_eq) / np.where(comb_eq[:-1] > 0, comb_eq[:-1], np.nan)
    dret = dret[np.isfinite(dret)]
    ann_mu = float(np.mean(dret) * 252.0)
    ann_sd = float(np.std(dret, ddof=1) * np.sqrt(252.0))
    rf_ann = float(np.mean(rf_daily[oos_start:oos_start + min_len - 1]) * 252.0)
    sh0 = ann_mu / max(ann_sd, 1e-8)
    sht = (ann_mu - rf_ann) / max(ann_sd, 1e-8)
    return {
        "n_tranches": n_tranches,
        "offsets": offsets,
        "oos_ret_pct": round(float(ret_pct), 2),
        "mdd_pct": round(mdd_pct, 2),
        "sharpe_rf0": round(sh0, 3),
        "sharpe_tcmb": round(sht, 3),
        "ann_vol_pct": round(ann_sd * 100.0, 2),
        "total_costs_tl": round(tot_costs, 2),
        "n_trades_sum": tot_trades,
    }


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
    va_days = np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2024-12-01")))[0]
    oo_days = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]
    val_start, val_end, oos_start = int(va_days[0]), int(va_days[-1]), int(oo_days[0])
    cost_rt = 0.0025

    X_tr_r, t_tr, s_tr = build_prediction_matrix(ml_dict, liq_mask, tr_days[::3])
    X_va_r, t_va, s_va = build_prediction_matrix(ml_dict, liq_mask, va_days[::2])
    X_oo_r, t_oo, s_oo = build_prediction_matrix(ml_dict, liq_mask, oo_days)
    X_tr = np.nan_to_num(X_tr_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_va = np.nan_to_num(X_va_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_oo = np.nan_to_num(X_oo_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    ok_tr = np.isfinite(lbl1["st_ret"][t_tr, s_tr])
    ok_va = np.isfinite(lbl1["st_ret"][t_va, s_va])
    ok_oo = np.isfinite(lbl1["st_ret"][t_oo, s_oo])
    X_tr, t_tr, s_tr = X_tr[ok_tr], t_tr[ok_tr], s_tr[ok_tr]
    X_va, t_va, s_va = X_va[ok_va], t_va[ok_va], s_va[ok_va]
    X_oo, t_oo, s_oo = X_oo[ok_oo], t_oo[ok_oo], s_oo[ok_oo]
    nr_tr = lbl1["st_ret"][t_tr, s_tr] - cost_rt
    nr_va = lbl1["st_ret"][t_va, s_va] - cost_rt
    nr_oo = lbl1["st_ret"][t_oo, s_oo] - cost_rt

    # 1. FORENSIC AUDIT + FACTOR SPARSITY OF ELASTICNET_L1_02 vs RIDGE_ALPHA_500
    print("=== 1. FORENSIC AUDIT & FACTOR SPARSITY (ELASTICNET_L1_02 vs RIDGE_500) ===")
    en = ElasticNet(alpha=0.0005, l1_ratio=0.2, random_state=42, max_iter=1500).fit(X_tr, np.clip(nr_tr, -0.10, 0.10))
    rg = Ridge(alpha=500.0).fit(X_tr, np.clip(nr_tr, -0.10, 0.10))
    p_en_oo = en.predict(X_oo)
    p_rg_oo = rg.predict(X_oo)

    pm_en = np.full((T, N), np.nan, dtype=np.float64)
    pm_en[t_oo, s_oo] = p_en_oo
    pm_rg = np.full((T, N), np.nan, dtype=np.float64)
    pm_rg[t_oo, s_oo] = p_rg_oo

    ro_en = run_v965_backtest(pm_en, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, start_idx=oos_start, top_k=10, rebal_step=10, initial_capital=100_000.0, cost_one_way=0.00125)
    deq = np.asarray(ro_en["daily_eq"], dtype=np.float64)
    dret = np.diff(deq) / np.where(deq[:-1] > 0, deq[:-1], np.nan)
    dret_f = dret[np.isfinite(dret)]
    dret_s = np.sort(dret_f)[::-1]
    en_monthly = pd.Series(deq, index=pd.to_datetime(dates_str[oos_start:])).resample("ME").last().pct_change().dropna()

    forensic = {
        "reproduced_ret_pct": ro_en["ret_pct"],
        "reproduced_mdd_pct": ro_en["mdd_pct"],
        "reproduced_sharpe_rf0": ro_en["sharpe_rf0"],
        "reproduced_sharpe_tcmb": ro_en["sharpe_rf_tcmb"],
        "reconcile_max_diff_tl": ro_en["max_reconcile_diff_tl"],
        "n_trades": len(ro_en["trade_log"]),
        "en_nonzero_features": int(np.sum(np.abs(en.coef_) > 1e-10)),
        "total_features": len(ml_cols),
        "daily_ret_skew": round(float(skew(dret_f)), 3),
        "daily_ret_kurtosis": round(float(kurtosis(dret_f)), 3),
        "monthly_positive_pct": round(float((en_monthly > 0).mean() * 100.0), 1),
        "n_months": int(len(en_monthly)),
        "ret_ex_best_5_days_pct": round(float((np.prod(1.0 + dret_s[5:]) - 1.0) * 100.0), 2),
        "ret_ex_best_10_days_pct": round(float((np.prod(1.0 + dret_s[10:]) - 1.0) * 100.0), 2),
        "ret_ex_best_20_days_pct": round(float((np.prod(1.0 + dret_s[20:]) - 1.0) * 100.0), 2),
        "ret_ex_best_50_days_pct": round(float((np.prod(1.0 + dret_s[50:]) - 1.0) * 100.0), 2),
    }
    print(json.dumps(forensic, indent=2))
    (OUT_DIR / "v978_elasticnet_forensic.json").write_text(json.dumps(forensic, indent=2), encoding="utf-8")

    df_coef = pd.DataFrame({"feature": ml_cols, "elasticnet_coef": en.coef_, "ridge_coef": rg.coef_})
    df_coef["abs_en"] = df_coef["elasticnet_coef"].abs()
    df_coef = df_coef.sort_values("abs_en", ascending=False).round(6)
    df_coef.to_csv(OUT_DIR / "v978_elasticnet_vs_ridge_coefs.csv", index=False)
    print("\nTop 8 ElasticNet Selected Features:")
    print(df_coef.head(8)[["feature", "elasticnet_coef", "ridge_coef"]].to_string(index=False))

    # 2. 60 UNIQUE ELASTICNET CONFIGURATIONS (VAL-ONLY SCORING, ZERO OOS PEEKING!)
    print("\n=== 2. 60 UNIQUE ELASTICNET CONFIGURATIONS (VAL-RANKED) ===")
    alphas = [1e-4, 2e-4, 3e-4, 5e-4, 8e-4, 1.2e-3]
    l1s = [0.05, 0.10, 0.20, 0.35, 0.50]
    clips = [0.06, 0.10]
    en_rows = []
    for a in alphas:
        for l1 in l1s:
            for cl in clips:
                cfg_h = hashlib.sha256(f"{a}|{l1}|{cl}".encode()).hexdigest()[:12]
                m = ElasticNet(alpha=a, l1_ratio=l1, random_state=42, max_iter=1200).fit(X_tr, np.clip(nr_tr, -cl, cl))
                pv = m.predict(X_va)
                ic_va = float(pd.Series(pv).corr(pd.Series(nr_va), method="spearman"))
                # VAL mean top-10 daily net return
                tmp_v = pd.DataFrame({"d": t_va, "p": pv, "r": nr_va})
                t10_v = float(tmp_v.sort_values(["d", "p"], ascending=[True, False]).groupby("d").head(10)["r"].mean() * 100.0)
                en_rows.append({
                    "cfg_hash": cfg_h, "alpha": a, "l1_ratio": l1, "clip": cl,
                    "n_nonzero": int(np.sum(np.abs(m.coef_) > 1e-10)),
                    "val_ic": round(ic_va, 4), "val_top10_mean_net_pct": round(t10_v, 4),
                })
    df_en60 = pd.DataFrame(en_rows).sort_values("val_top10_mean_net_pct", ascending=False).reset_index(drop=True)
    df_en60.to_csv(OUT_DIR / "v978_elasticnet_60configs.csv", index=False)
    print(f"Completed {len(df_en60)} unique ElasticNet configs (unique hashes={df_en60['cfg_hash'].nunique()}). Top 5 VAL:")
    print(df_en60.head(5).to_string(index=False))

    # 3. ALL 10 REBALANCE START PHASES (OFFSET 0..9) FOR rebal=10d
    print("\n=== 3. ALL 10 REBALANCE PHASES (OFFSET 0..9, rebal=10d) ===")
    phase_rows = []
    for mname, pm in [("ELASTICNET_L1_02", pm_en), ("RIDGE_ALPHA_500", pm_rg)]:
        for off in range(10):
            r = run_v965_backtest(
                pm, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
                start_idx=oos_start + off, top_k=10, rebal_step=10,
                initial_capital=100_000.0, cost_one_way=0.00125,
            )
            phase_rows.append({
                "model": mname, "offset": off, "oos_ret_pct": r["ret_pct"],
                "mdd_pct": r["mdd_pct"], "sharpe_rf0": r["sharpe_rf0"], "sharpe_tcmb": r["sharpe_rf_tcmb"],
                "reconcile_max_diff": r["max_reconcile_diff_tl"],
            })
    df_ph = pd.DataFrame(phase_rows)
    df_ph.to_csv(OUT_DIR / "v978_rebalance_phases_10d.csv", index=False)
    print(df_ph.groupby("model")[["oos_ret_pct", "mdd_pct", "sharpe_rf0"]].agg(["min", "median", "mean", "max", "std"]).round(2))
    print("Positive phase rate:", df_ph.groupby("model")["oos_ret_pct"].apply(lambda s: round(float((s > 0).mean() * 100.0), 1)).to_dict())

    # 4. TRUE STAGGERED REBALANCE TRANCHE PORTFOLIOS (2, 5, 10 TRANCHES!)
    print("\n=== 4. TRUE STAGGERED REBALANCE TRANCHE PORTFOLIOS (2, 5, 10 TRANCHES) ===")
    st_rows = []
    for mname, pm in [("ELASTICNET_L1_02", pm_en), ("RIDGE_ALPHA_500", pm_rg)]:
        for nt in [1, 2, 5, 10]:
            st = run_staggered_backtest(pm, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily, oos_start, rebal_step=10, n_tranches=nt)
            st_rows.append({"model": mname, **st})
    df_st = pd.DataFrame(st_rows)
    df_st.to_csv(OUT_DIR / "v978_staggered_rebalance.csv", index=False)
    print(df_st[["model", "n_tranches", "oos_ret_pct", "mdd_pct", "sharpe_rf0", "sharpe_tcmb", "ann_vol_pct", "total_costs_tl"]].to_string(index=False))

    print(f"\nDONE in {round(time.time() - t0, 2)}s")


if __name__ == "__main__":
    main()
