"""XTONY QUANT MAX V9.8.2 — P0-01, P0-02, P0-03 Full Recompute & Forensic Proof.

1. Re-runs key strategies under the true integrated single-loop event-driven engine
   (`v982_execution_engine.run_integrated_execution`):
   - real equity lots, PPF units, T+1 settlement cash (0% overnight),
   - limit-down/up locks, liquidity participation caps,
   - lot-based realized-gain stopaj WITHOUT clipping negative PPF daily returns,
   - real position-based replacement hysteresis tied to held lots per tranche.
2. Runs independent order-replay conservation check (use_ppf_sleeve=False).
3. Re-evaluates ML models strictly via `v982_prediction_api.predict_universe()`
   (outcome-free!) and proves 0.0 diff under future label/coverage mutation.
4. Compares honestly against V9.8.1 headlines.
"""
from __future__ import annotations

from market_rules import FROZEN_982
import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

import v960_alpha_ml_and_perf as v60
from v965_core_engines import build_tr_rf_daily
from v967_aligned_lab import compute_aligned_labels
from v968_core_and_research import build_prediction_matrix
from v970_daily_divergence_and_indicators import compute_extra_indicators
from v979_forensic_audit_suite import make_causal_ma_weights
from v982_execution_engine import (
    ExecutionConfig,
    compute_uncipped_ppf_daily,
    independent_verify_orders_replay,
    run_integrated_execution,
)
from v982_prediction_api import predict_universe

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)

V981_HEADLINES = {
    "MOM20_BM100_PPF": {"ret_pct": 358.50, "mdd_pct": -25.34, "sharpe_ppf": 1.896},
    "MOM42_BM100_PPF": {"ret_pct": 456.61, "mdd_pct": -21.95, "sharpe_ppf": 2.222},
    "RISK_ADJ_MOM20_BM100_PPF": {"ret_pct": 443.50, "mdd_pct": -19.82, "sharpe_ppf": 2.399},
    "RISK_ADJ_MOM20_HYST030_BM100_PPF": {"ret_pct": 472.47, "mdd_pct": -17.18, "sharpe_ppf": 2.524},
    "RISK_ADJ_MOM63_BM100_PPF": {"ret_pct": 407.51, "mdd_pct": None, "sharpe_ppf": None},
    "MOM20_DVOL20_BM100_PPF": {"ret_pct": 432.00, "mdd_pct": -17.08, "sharpe_ppf": 2.648},
    "MOM20_CRASH_PENALTY_BM100_PPF": {"ret_pct": 421.01, "mdd_pct": None, "sharpe_ppf": None},
    "EN_NO_CLIP_SOFT_CR2_BM100_PPF": {"ret_pct": 250.70, "mdd_pct": -12.11, "sharpe_ppf": 2.225},
    "PURE_PPF_100PCT": {"ret_pct": 68.26, "mdd_pct": 0.0, "sharpe_ppf": 0.0},
    "EW_LIQ_UNIVERSE": {"ret_pct": None, "mdd_pct": None, "sharpe_ppf": None},
}


def compute_mom(C: np.ndarray, lb: int) -> np.ndarray:
    T, N = C.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    prev = C[:-lb]
    curr = C[lb:]
    with np.errstate(divide="ignore", invalid="ignore"):
        out[lb:] = curr / prev - 1.0
    return out


def compute_vol(rets: np.ndarray, win: int, downside_only: bool = False) -> np.ndarray:
    df = pd.DataFrame(rets)
    if downside_only:
        df = df.where(df < 0.0, 0.0)
    return df.rolling(win, min_periods=max(5, win // 2)).std().values


def close_scores(sig, liq_mask):
    """Keep row t on its own date. The engine alone shifts scores to next open."""
    return np.where(liq_mask, sig, np.nan)


def evaluate_predictions_downstream(
    pred_frame,
    y_future: np.ndarray,
    is_classifier: bool,
) -> dict:
    """Strictly downstream evaluation: applies outcome mask ONLY inside evaluation."""
    ok = np.isfinite(y_future)
    n_total = int(pred_frame.prediction_count)
    n_eval = int(np.sum(ok))
    n_unsettled = n_total - n_eval
    sc_ok = pred_frame.score[ok]
    y_ok = y_future[ok]
    t_ok = pred_frame.t_idx[ok]
    if is_classifier:
        auc = float(roc_auc_score(y_ok, sc_ok)) if len(np.unique(y_ok)) > 1 else float("nan")
        ap = float(average_precision_score(y_ok, sc_ok)) if np.sum(y_ok) > 0 else float("nan")
        base = float(np.mean(y_ok)) if n_eval > 0 else float("nan")
        lift = float(ap / max(1e-8, base)) if np.isfinite(ap) and base > 0 else float("nan")
        return {
            "n_predicted": n_total,
            "n_evaluated": n_eval,
            "n_unsettled_or_nan": n_unsettled,
            "oos_auc": round(auc, 5),
            "oos_pr_auc": round(ap, 5),
            "oos_base_rate": round(base, 5),
            "oos_lift": round(lift, 3),
        }
    ic = float(np.corrcoef(sc_ok, y_ok)[0, 1]) if n_eval > 5 and np.std(sc_ok) > 1e-12 else 0.0
    # Daily top-5 net return mean
    df = pd.DataFrame({"t": pred_frame.t_idx, "sc": pred_frame.score, "y": y_future})
    top5 = df.sort_values("sc", ascending=False, kind="stable").groupby("t").head(5)
    days = top5.groupby("t")["y"].agg(["count", "mean"])
    complete = days.loc[days["count"] == 5, "mean"]
    t5_mean = float(complete.mean() * 100.0) if len(complete) else None
    return {
        "n_predicted": n_total,
        "n_evaluated": n_eval,
        "n_unsettled_or_nan": n_unsettled,
        "oos_ic": round(ic, 5),
        "oos_top5_daily_net_pct": round(t5_mean, 4) if t5_mean is not None else None,
    }


def top_k_indices_per_day(pred_frame, k: int = 5) -> dict[int, list[int]]:
    df = pd.DataFrame({"t": pred_frame.t_idx, "s": pred_frame.s_idx, "sc": pred_frame.score})
    out: dict[int, list[int]] = {}
    for t_v, grp in df.groupby("t"):
        out[int(t_v)] = grp.sort_values("sc", ascending=False, kind="stable")["s"].head(k).astype(int).tolist()
    return out


def main() -> None:
    t0 = time.time()
    ts_utc = datetime.now(timezone.utc).isoformat()
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    T, N = C.shape
    V_tl = C * V
    dates_str = [d.strftime("%Y-%m-%d") for d in dates_idx]
    rf_daily = build_tr_rf_daily(dates_str)[0]
    ppf_unclipped = compute_uncipped_ppf_daily(rf_daily, fee_ann=0.0150)

    oo_days = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]
    start_idx = int(oo_days[0])
    # Require a broad final mark for performance reporting. Never filter
    # individual signals or inner dates on the basis of a future return.
    valid_close = np.isfinite(C) & (C > 0)
    covered = (valid_close.mean(axis=1) >= 0.90) & np.isfinite(bm_C)
    end_idx = int(oo_days[covered[oo_days]][-1])
    if end_idx < int(oo_days[-1]):
        print("Incomplete trailing session excluded from headline", dates_str[end_idx+1])
    bm100_w = make_causal_ma_weights(bm_C, np.arange(T), 100, kind="sma", risk_off_w=0.20)
    always_eq_w = np.ones(T, dtype=np.float64)
    pure_ppf_w = np.zeros(T, dtype=np.float64)

    # Panel features & ML signals
    base_feats, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    extra_feats = compute_extra_indicators(O, H, L, C, V)
    all_feats = {**base_feats, **extra_feats}
    ml_cols = [fn for fn in all_feats.keys() if fn not in ("asymmetric_beta_63d", "downside_beta_63d", "dd_resilience_63d")]
    ml_dict = {fn: all_feats[fn] for fn in ml_cols}

    tr_days = np.where((dates_idx >= pd.Timestamp("2022-01-03")) & (dates_idx < pd.Timestamp("2024-01-01")))[0]
    X_tr_r, t_tr, s_tr = build_prediction_matrix(ml_dict, liq_mask, tr_days[::4])
    X_oo_r, t_oo, s_oo = build_prediction_matrix(ml_dict, liq_mask, oo_days)
    X_tr = np.nan_to_num(X_tr_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    ok_tr = np.isfinite(lbl1["st_ret"][t_tr, s_tr])
    X_tr1, t_tr1 = X_tr[ok_tr], t_tr[ok_tr]
    y_tr_n = lbl1["st_ret"][t_tr[ok_tr], s_tr[ok_tr]] - FROZEN_982.round_trip_bps / 10000

    def top_q(y: np.ndarray, t_a: np.ndarray, q: float) -> np.ndarray:
        thr = pd.Series(y).groupby(t_a).transform(lambda s: np.quantile(s, q)).values
        return (y >= thr).astype(np.int8)

    y_oo_n_raw = lbl1["st_ret"][t_oo, s_oo] - FROZEN_982.round_trip_bps / 10000
    y_oo_valid_bm = np.isfinite(lbl1["excess"][t_oo, s_oo]) & np.isfinite(lbl1["st_ret"][t_oo, s_oo])
    y_oo_n_for_q = np.where(y_oo_valid_bm, y_oo_n_raw, np.nan)
    y_bin_oo_top1 = np.full(len(t_oo), np.nan)
    y_bin_oo_top5 = np.full(len(t_oo), np.nan)
    y_bin_oo_abs = np.full(len(t_oo), np.nan)
    y_bin_oo_top1[y_oo_valid_bm] = top_q(y_oo_n_for_q[y_oo_valid_bm], t_oo[y_oo_valid_bm], 0.99)
    y_bin_oo_top5[y_oo_valid_bm] = top_q(y_oo_n_for_q[y_oo_valid_bm], t_oo[y_oo_valid_bm], 0.95)
    y_bin_oo_abs[y_oo_valid_bm] = (y_oo_n_for_q[y_oo_valid_bm] > 0).astype(np.float64)

    # Fit ElasticNet (no clip) for execution strategy + P0-01 audit
    en_noclip = ElasticNet(alpha=0.0005, l1_ratio=0.2, max_iter=2000, random_state=42)
    en_noclip.fit(X_tr1, y_tr_n)
    pf_en = predict_universe(en_noclip, X_oo_r, t_oo, s_oo, ts_utc, mode="OOS_EVAL", is_classifier=False)

    # Fit classifiers for P0-01 audit
    et_top1 = ExtraTreesClassifier(n_estimators=120, max_depth=8, min_samples_leaf=25, random_state=42, n_jobs=-1)
    et_top1.fit(X_tr1, top_q(y_tr_n, t_tr1, 0.99))
    pf_et1 = predict_universe(et_top1, X_oo_r, t_oo, s_oo, ts_utc, mode="OOS_EVAL", is_classifier=True)

    et_top5 = ExtraTreesClassifier(n_estimators=120, max_depth=8, min_samples_leaf=25, random_state=42, n_jobs=-1)
    et_top5.fit(X_tr1, top_q(y_tr_n, t_tr1, 0.95))
    pf_et5 = predict_universe(et_top5, X_oo_r, t_oo, s_oo, ts_utc, mode="OOS_EVAL", is_classifier=True)

    lr_abs = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
    lr_abs.fit(X_tr1, (y_tr_n > 0).astype(np.int8))
    pf_lra = predict_universe(lr_abs, X_oo_r, t_oo, s_oo, ts_utc, mode="OOS_EVAL", is_classifier=True)

    # Rebuild all features after perturbing future data, then compare the prefix.
    cutoff = int(oo_days[len(oo_days)//2])
    altered = {k: a.copy() for k, a in arr.items()}
    for field in ("O","H","L","C","V","bm_O","bm_C"):
        altered[field][cutoff+1:] *= 3.0
    altered["C"][cutoff+1:,::2] = np.nan
    changed_base, _, _, changed_mask = v60.compute_features(dates_idx, syms, altered, ca_set)
    changed_feats = {**changed_base, **compute_extra_indicators(*(altered[k] for k in ("O","H","L","C","V")))}
    Xm, tm, sm = build_prediction_matrix({k:changed_feats[k] for k in ml_cols}, changed_mask, oo_days[oo_days<=cutoff])
    prefix = t_oo <= cutoff
    if not (np.array_equal(t_oo[prefix],tm) and np.array_equal(s_oo[prefix],sm)
            and np.allclose(X_oo_r[prefix], Xm, equal_nan=True, rtol=0, atol=1e-12)):
        raise RuntimeError("Look-ahead in feature matrix")
    pf_et5_mut = predict_universe(et_top5, Xm, tm, sm, ts_utc, mode="MUTATION_TEST", is_classifier=True)
    # Also verify Top-K sets match identically
    tk_orig = {t: v for t,v in top_k_indices_per_day(pf_et5, k=10).items() if t<=cutoff}
    tk_mut = top_k_indices_per_day(pf_et5_mut, k=10)
    topk_diff_days = sum(1 for d in tk_orig if tk_orig[d] != tk_mut.get(d))
    max_score_diff = float(np.max(np.abs(pf_et5.score[prefix] - pf_et5_mut.score)))
    max_rank_diff = float(np.max(np.abs(pf_et5.rank_pct[prefix] - pf_et5_mut.rank_pct)))

    p01_audit = {
        "timestamp_utc": ts_utc,
        "api": "v982_prediction_api.predict_universe",
        "accepts_labels_or_outcomes": False,
        "total_oo_eligible_rows": int(len(t_oo)),
        "v981_dropped_rows_by_outcome_mask": int(np.sum(~y_oo_valid_bm)),
        "mutation_proof": {
            "cutoff": dates_str[cutoff], "checked_rows": int(prefix.sum()),
            "prediction_count_diff": int(int(prefix.sum()) - pf_et5_mut.prediction_count),
            "universe_t_diff": int(np.sum(pf_et5.t_idx[prefix] != pf_et5_mut.t_idx)),
            "universe_s_diff": int(np.sum(pf_et5.s_idx[prefix] != pf_et5_mut.s_idx)),
            "max_prob_diff": max_score_diff,
            "max_rank_diff": max_rank_diff,
            "topk_diff_days": topk_diff_days,
            "passed": bool(
                int(prefix.sum()) == pf_et5_mut.prediction_count
                and max_score_diff <= 1e-12
                and max_rank_diff == 0.0
                and topk_diff_days == 0
            ),
        },
        "downstream_evaluations": {
            "EXTRA_TREES_TOP1": evaluate_predictions_downstream(pf_et1, y_bin_oo_top1, is_classifier=True),
            "EXTRA_TREES_TOP5": evaluate_predictions_downstream(pf_et5, y_bin_oo_top5, is_classifier=True),
            "LOGREG_ABS_POS": evaluate_predictions_downstream(pf_lra, y_bin_oo_abs, is_classifier=True),
            "ELASTICNET_NO_CLIP": evaluate_predictions_downstream(pf_en, y_oo_n_for_q, is_classifier=False),
        },
    }
    if not p01_audit["mutation_proof"]["passed"]:
        raise AssertionError("Future mutation changed predictions")
    (OUT_DIR / "v982_p01_mutation_proof.json").write_text(json.dumps(p01_audit, indent=2), encoding="utf-8")
    print("P0-01 audit saved:", json.dumps(p01_audit["mutation_proof"]))

    # === 2. Build causal signals for integrated execution (P0-02 & P0-03) ===
    rets = np.full((T, N), np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        rets[1:] = C[1:] / C[:-1] - 1.0
    mom20 = compute_mom(C, 20)
    mom42 = compute_mom(C, 42)
    mom63 = compute_mom(C, 63)
    vol20 = compute_vol(rets, 20, downside_only=False)
    dvol20 = compute_vol(rets, 20, downside_only=True)
    vol63 = compute_vol(rets, 63, downside_only=False)
    crash_flag = pd.DataFrame((rets <= -0.05).astype(np.float64)).rolling(20, min_periods=5).sum().values

    with np.errstate(divide="ignore", invalid="ignore"):
        radj20 = mom20 / np.where(vol20 > 1e-6, vol20, np.nan)
        radj63 = mom63 / np.where(vol63 > 1e-6, vol63, np.nan)
        m20_dvol = mom20 / np.where(dvol20 > 1e-6, dvol20, np.nan)
        m20_crash = mom20 - 0.03 * crash_flag

    # EN_NO_CLIP matrix (strictly lagged: prediction on day t-1's features applied to t open)
    en_mat = np.full((T, N), np.nan, dtype=np.float64)
    en_mat[pf_en.t_idx, pf_en.s_idx] = pf_en.score
    en_sig = en_mat
    ew_sig = np.where(liq_mask, 1.0, np.nan)

    strategies = [
        ("MOM20_BM100_PPF", close_scores(mom20, liq_mask), bm100_w, 0.0, True),
        ("MOM42_BM100_PPF", close_scores(mom42, liq_mask), bm100_w, 0.0, True),
        ("RISK_ADJ_MOM20_BM100_PPF", close_scores(radj20, liq_mask), bm100_w, 0.0, True),
        ("RISK_ADJ_MOM20_HYST030_BM100_PPF", close_scores(radj20, liq_mask), bm100_w, 0.30, True),
        ("RISK_ADJ_MOM63_BM100_PPF", close_scores(radj63, liq_mask), bm100_w, 0.0, True),
        ("MOM20_DVOL20_BM100_PPF", close_scores(m20_dvol, liq_mask), bm100_w, 0.0, True),
        ("MOM20_CRASH_PENALTY_BM100_PPF", close_scores(m20_crash, liq_mask), bm100_w, 0.0, True),
        ("EN_NO_CLIP_BM100_PPF", en_sig, bm100_w, 0.0, True),
        ("EW_LIQ_UNIVERSE", ew_sig, always_eq_w, 0.0, False),
        ("PURE_PPF_100PCT", np.full((T, N), np.nan), pure_ppf_w, 0.0, True),
    ]

    rows = []
    for name, sig, tw, hyst, use_ppf in strategies:
        cfg = ExecutionConfig(
            initial_capital=100_000.0,
            top_k=N if name == "EW_LIQ_UNIVERSE" else 10,
            rebal_step=10,
            n_tranches=10,
            cost_one_way=FROZEN_982.side,
            slippage_one_way=0.0,
            max_part_rate=0.10,
            equity_settlement_lag=1,
            ppf_stopaj_rate=0.175,
            risk_off_weight=0.20,
            limit_pct=0.095,
            min_replacement_adv_rank=hyst,
            lot_integer=True,
            use_ppf_sleeve=use_ppf,
        )
        res = run_integrated_execution(sig, O, H, L, C, V_tl, tw, ppf_unclipped, start_idx, end_idx, cfg)
        trace = []
        independent_verify_orders_replay(res["orders_log"], C, ppf_unclipped, start_idx, end_idx,
            initial_capital=cfg.initial_capital, equity_settlement_lag=cfg.equity_settlement_lag,
            use_ppf_sleeve=use_ppf, fund_log=res["fund_log"], ppf_stopaj_rate=cfg.ppf_stopaj_rate,
            daily_trace=trace)
        diff = float(np.max(np.abs(res["daily_eq"] - np.asarray(trace))))
        if not np.isfinite(diff) or diff > 0.005:
            raise AssertionError(f"Daily NAV mismatch {name} {diff}")
        old = V981_HEADLINES.get(name, {})
        old_ret = old.get("ret_pct")
        delta_pp = round(res["ret_pct"] - old_ret, 2) if old_ret is not None else None
        rows.append({
            "strategy": name,
            "start": dates_str[start_idx], "end": dates_str[end_idx],
            "max_daily_diff_tl": diff,
            "fund_events": len(res["fund_log"]),
            "v982_ret_pct": res["ret_pct"],
            "v981_ret_pct": old_ret,
            "delta_pp": delta_pp,
            "v982_mdd_pct": res["mdd_pct"],
            "v981_mdd_pct": old.get("mdd_pct"),
            "v982_sharpe_rf0": res["sharpe_rf0"],
            "v982_sharpe_ppf": res["sharpe_ppf"],
            "v981_sharpe_ppf": old.get("sharpe_ppf"),
            "avg_exposure_pct": res["avg_exposure_pct"],
            "turnover_ann_pct": res["turnover_ann_pct"],
            "total_costs_tl": res["total_costs_tl"],
            "total_tax_tl": res["total_tax_tl"],
            "blocked_sells": res["blocked_sells"],
            "blocked_buys": res["blocked_buys"],
            "partial_fills": res["partial_fills"],
            "deferred_riskoff_sells": res["deferred_riskoff_sells"],
            "swaps_blocked_hyst": res["swaps_blocked_hyst"],
            "swaps_executed": res["swaps_executed"],
            "n_orders": res["n_orders"],
            "final_nav_tl": res["final_nav_tl"],
        })
        print(
            f"  {name:34s} | V9.8.2={res['ret_pct']:+7.2f}% (V9.8.1={str(old_ret):>7s}) | "
            f"MDD={res['mdd_pct']:6.2f}% | ShPPF={res['sharpe_ppf']:+5.3f} | "
            f"blkS={res['blocked_sells']} pFill={res['partial_fills']} defRO={res['deferred_riskoff_sells']} "
            f"tax={res['total_tax_tl']:.0f}TL"
        )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "v982_recomputed_vs_v981.csv", index=False)

    # Independent reference ledger verification (equity + cash conservation, use_ppf_sleeve=False)
    cfg_eq = ExecutionConfig(
        initial_capital=100_000.0, top_k=10, rebal_step=10, n_tranches=10,
        cost_one_way=FROZEN_982.side, max_part_rate=0.10, equity_settlement_lag=1,
        use_ppf_sleeve=False, lot_integer=True,
    )
    res_eq = run_integrated_execution(
        close_scores(mom20, liq_mask), O, H, L, C, V_tl, always_eq_w, ppf_unclipped, start_idx, end_idx, cfg_eq
    )
    replay_nav = independent_verify_orders_replay(
        res_eq["orders_log"], C, ppf_unclipped, start_idx, end_idx,
        initial_capital=100_000.0, equity_settlement_lag=1, use_ppf_sleeve=False,
    )
    diff_tl = abs(float(res_eq["daily_eq"][-1]) - float(replay_nav))
    ref_check = {
        "strategy": "MOM20_EQUITY_ONLY_NO_PPF",
        "engine_final_nav_tl": res_eq["final_nav_tl"],
        "independent_replay_nav_tl": round(float(replay_nav), 2),
        "abs_diff_tl": round(diff_tl, 4),
        "n_orders": res_eq["n_orders"],
        "passed": bool(diff_tl < 0.005),
    }
    (OUT_DIR / "v982_ref_ledger_check.json").write_text(json.dumps(ref_check, indent=2), encoding="utf-8")
    print(f"Independent replay check: diff_tl={diff_tl:.4f} TL (passed={ref_check['passed']})")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
