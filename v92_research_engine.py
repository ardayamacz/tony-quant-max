"""XTONY V9.2 — Strategy Fidelity, Downside Alpha & Forward Validation Engine.

P0 Fixes enforced end-to-end:
  1. STRICT STRATEGY FIDELITY: exact indicator matching & exact decision rules
     (AND, OR, MAJORITY, K_OF_N, WEIGHTED_VOTE, VETO, CONFIRMATION).
     Zero silent dropping, substitution, or rule flattening.
     Explicitly audits `d42deca7529cb0fc079f1de8` (H15 WEIGHTED_VOTE).
  2. FULL-FAMILY STATISTICAL VALIDATION: HAC/Newey-West, BH/BY FDR, PSR, DSR,
     White's Reality Check, Hansen SPA, and CSCV PBO over ALL valid backtested
     strategies (NOT capped at 40!), separately for absolute return & benchmark alpha.
  3. TRUE MULTI-INNER-FOLD NESTED WALK-FORWARD + FULL RAW-DATA PERTURBATION TEST:
     mutates raw OHLCV >= o_start, recomputes ALL indicators/signals/scores from scratch,
     and proves identical inner-fold decisions.
  4. FULL-CONTENT SHA-256 hash over 100% of O, H, L, C, V bytes.
  5. Direct Downside Alpha & Predictive Accuracy (Precision@1/3/5/10, Rank IC,
     down-day absolute positive rate, continuation 3..20d, coverage).
  6. Persistent stateful Champion-Challenger ledger across 3 consecutive sessions
     (never resets capital!) + immutable ForwardArchive audit.
"""
from __future__ import annotations

import hashlib
import json
import math
import resource
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler

from stats_reliability_xtony import (
    assert_json_finite,
    benjamini_hochberg_fdr,
    benjamini_yekutieli_fdr,
    deflated_sharpe_ratio,
    hac_newey_west_tstat,
    hansen_spa_test,
    probability_of_backtest_overfitting,
    probabilistic_sharpe_ratio,
    whites_reality_check_stationary,
)
from v89_research_engine import compute_signals_v89
from v90_research_engine import load_panel_v90
from v91_canonical_portfolio import CanonicalPortfolioV91
from v91_registry_audit import (
    make_experiment_id_v91,
    record_experiments_non_destructive,
)
from v92_champion_challenger import ChampionChallengerLedgerV92
from v92_strategy_executor import (
    build_exact_ranks_by_day,
    compute_exact_trigger_matrix,
    compute_full_content_data_hash,
    validate_strategy_spec,
)


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _safe(x: Any) -> float | None:
    try:
        v = float(x)
        return round(v, 6) if math.isfinite(v) else None
    except Exception:
        return None


def _compute_panel_signals(panel: dict[str, Any]) -> tuple[list[str], dict[str, np.ndarray], np.ndarray]:
    names, mats, score_mat, _fam_map = compute_signals_v89(panel)
    clean = {k: np.nan_to_num(np.asarray(mats[k], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0) for k in names}
    sc = np.nan_to_num(np.asarray(score_mat, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return list(names), clean, sc


def _downside_and_return_metrics(rets: np.ndarray, bm: np.ndarray, lag: int = 10) -> dict[str, Any]:
    if len(rets) < 5:
        return {"compounded_return": 0.0, "max_drawdown": 0.0, "sharpe": None}
    eq = np.cumprod(1.0 + np.clip(rets, -0.95, 5.0))
    pk = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    mdd = float(np.min(eq / pk - 1.0))
    comp = float(eq[-1] - 1.0)
    n_yrs = max(len(rets) / 252.0, 1e-6)
    cagr = float(eq[-1] ** (1.0 / n_yrs) - 1.0) if eq[-1] > 0 else -1.0
    sd = float(np.std(rets, ddof=1))
    sr = float(np.mean(rets) / sd * math.sqrt(252)) if sd > 1e-12 else None
    dd_sd = float(np.sqrt(np.mean(np.minimum(rets, 0.0) ** 2)))
    so = float(np.mean(rets) / dd_sd * math.sqrt(252)) if dd_sd > 1e-12 else None
    calmar = float(cagr / abs(mdd)) if mdd < -1e-9 else None

    hac_abs = hac_newey_west_tstat(rets, max_lag=max(1, min(lag, len(rets) // 4)))
    t_abs = float(hac_abs["t_stat_hac"]) if hac_abs.get("t_stat_hac") is not None and math.isfinite(hac_abs["t_stat_hac"]) else 0.0
    p_abs_one = float(1.0 - stats.norm.cdf(t_abs))

    ex = rets - bm
    hac_ex = hac_newey_west_tstat(ex, max_lag=max(1, min(lag, len(ex) // 4)))
    t_ex = float(hac_ex["t_stat_hac"]) if hac_ex.get("t_stat_hac") is not None and math.isfinite(hac_ex["t_stat_hac"]) else 0.0
    p_ex_one = float(1.0 - stats.norm.cdf(t_ex))

    down = np.isfinite(bm) & (bm <= -0.0025)
    down_pos = float(np.mean(rets[down] > 0.0)) if down.sum() >= 5 else None
    down_beat = float(np.mean(rets[down] > bm[down])) if down.sum() >= 5 else None
    down_ex = float(np.mean(ex[down])) if down.sum() >= 5 else None
    b_var = float(np.var(bm[down])) if down.sum() >= 5 else 0.0
    down_beta = float(np.cov(rets[down], bm[down])[0, 1] / b_var) if b_var > 1e-12 else None
    b_mean = float(np.mean(bm[down])) if down.sum() >= 5 else 0.0
    down_cap = float(np.mean(rets[down]) / b_mean) if abs(b_mean) > 1e-8 else None

    return {
        "compounded_return": round(comp, 6),
        "cagr": round(cagr, 4),
        "mean_daily_net": round(float(np.mean(rets)), 6),
        "mean_excess": round(float(np.mean(ex)), 6),
        "max_drawdown": round(mdd, 4),
        "sharpe": round(sr, 4) if sr is not None else None,
        "sortino": round(so, 4) if so is not None else None,
        "calmar": round(calmar, 4) if calmar is not None else None,
        "hac_t_abs": round(t_abs, 4),
        "hac_p1_abs": round(p_abs_one, 6),
        "hac_t_alpha": round(t_ex, 4),
        "hac_p1_alpha": round(p_ex_one, 6),
        "down_pos_rate": round(down_pos, 4) if down_pos is not None else None,
        "down_beat_rate": round(down_beat, 4) if down_beat is not None else None,
        "down_excess": round(down_ex, 6) if down_ex is not None else None,
        "downside_beta": round(down_beta, 4) if down_beta is not None and math.isfinite(down_beta) else None,
        "downside_capture": round(down_cap, 4) if down_cap is not None and math.isfinite(down_cap) else None,
    }


def _select_600_registry_candidates(registry_path: Path, target_n: int = 600) -> list[dict[str, Any]]:
    """Selects 600 unique strategies from the existing pool (deterministic round-robin
    by holding period & rule, always including d42deca7529cb0fc079f1de8 for direct audit)."""
    with closing(sqlite3.connect(str(registry_path), timeout=30.0)) as conn:
        rows = conn.execute(
            """
            SELECT strategy_id, indicators_json, decision_rule, holding_period, weights_json, families_json
            FROM experiments
            WHERE indicators_json IS NOT NULL AND indicators_json != '[]'
            GROUP BY strategy_id
            """
        ).fetchall()

    featured = None
    by_bucket: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for sid, ind_j, rule, hp, w_j, fam_j in rows:
        try:
            inds = json.loads(ind_j)
            w = json.loads(w_j) if w_j else {}
            fams = json.loads(fam_j) if fam_j else []
        except Exception:
            continue
        item = {
            "strategy_id": sid,
            "indicators": inds if isinstance(inds, list) else [],
            "rule": str(rule or ""),
            "holding_period": int(hp) if hp is not None else 0,
            "weights": w if isinstance(w, dict) else {},
            "families": fams if isinstance(fams, list) else [],
        }
        if sid.startswith("d42deca7529c"):
            featured = item
            continue
        key = (item["holding_period"], item["rule"])
        by_bucket.setdefault(key, []).append(item)

    selected: list[dict[str, Any]] = []
    if featured is not None:
        selected.append(featured)
    bucket_keys = sorted(by_bucket.keys())
    for k in bucket_keys:
        by_bucket[k].sort(key=lambda x: hashlib.sha256(x["strategy_id"].encode("utf-8")).hexdigest())

    idx = 0
    while len(selected) < target_n:
        added = False
        for k in bucket_keys:
            lst = by_bucket[k]
            if idx < len(lst):
                selected.append(lst[idx])
                added = True
                if len(selected) >= target_n:
                    break
        idx += 1
        if not added:
            break
    return selected


def run_exact_600_portfolio_audit(
    panel: dict[str, Any],
    sigs: dict[str, np.ndarray],
    score_mat: np.ndarray,
    registry_path: Path,
    data_hash: str,
    run_id: str,
    target_n: int = 600,
) -> dict[str, Any]:
    """Re-runs 600 portfolio backtests with STRICT exact indicators & rules.
    Zero silent fallback or indicator substitution. Full-family WRC/SPA/PBO!"""
    t0 = time.time()
    n_days = len(panel["dates"])
    eval_s = int(n_days * 0.55) + 1
    eval_e = int(n_days * 0.85)
    bm_eval = panel["bm_C"][eval_s:eval_e] / np.r_[panel["bm_C"][eval_s - 1], panel["bm_C"][eval_s : eval_e - 1]] - 1.0
    bm_eval = np.nan_to_num(bm_eval, nan=0.0)
    liq_mask = np.nan_to_num(panel["liq_score"], nan=0.0) >= 0.25

    candidates = _select_600_registry_candidates(registry_path, target_n=target_n)
    valid_results: list[dict[str, Any]] = []
    invalid_records: list[dict[str, Any]] = []
    pvals_abs: list[float] = []
    pvals_alpha: list[float] = []
    all_eq_rets: list[np.ndarray] = []
    db_rows: list[dict[str, Any]] = []
    d42_audit = None

    for cand in candidates:
        trig, status_msg = compute_exact_trigger_matrix(
            cand["indicators"],
            cand["rule"],
            sigs,
            weights=cand["weights"] or None,
        )
        if trig is None:
            invalid_records.append({
                "strategy_id": cand["strategy_id"],
                "indicators": cand["indicators"],
                "rule": cand["rule"],
                "holding_period": cand["holding_period"],
                "reason": status_msg,
            })
            continue

        hp = cand["holding_period"]
        same_day = hp == 0
        eff_h = 1 if same_day else max(1, min(hp, 30))
        ranks, avg_trig = build_exact_ranks_by_day(trig, score_mat, eval_s, eval_e, top_n=10, liq_mask=liq_mask)

        eng = CanonicalPortfolioV91(
            initial_capital=1_000_000.0,
            cost_bps=20.0,
            max_positions=5,
            max_weight_per_symbol=0.20,
            cash_reuse_mode="NEXT_OPEN_T1",
        )
        res = eng.simulate(
            panel["dates"], panel["syms"], panel["O"], panel["H"], panel["L"], panel["C"],
            ranks, holding_days=eff_h, same_day_o2c=same_day, start_day=eval_s, end_day=eval_e,
        )
        if res.get("status") != "OK":
            invalid_records.append({
                "strategy_id": cand["strategy_id"],
                "indicators": cand["indicators"],
                "rule": cand["rule"],
                "holding_period": hp,
                "reason": f"SIM_STATUS:{res.get('status')}",
            })
            continue

        dr = res["daily_returns"]
        m = _downside_and_return_metrics(dr, bm_eval, lag=max(4, min(eff_h, 20)))
        psr = probabilistic_sharpe_ratio(dr, benchmark_sr=0.0)
        # DSR computed ONLY after full family Sharpe variance is measured below (zero dummy variance!).
        dsr = {"dsr": None}

        eid = make_experiment_id_v91(cand["strategy_id"], "V9.2_EXACT", data_hash, 20.0, f"EVAL_{eval_s}_{eval_e}", "NEXT_OPEN_T1")
        row = {
            "experiment_id": eid,
            "strategy_id": cand["strategy_id"],
            "indicators": cand["indicators"],
            "rule": cand["rule"],
            "holding_period": hp,
            "avg_daily_triggered": avg_trig,
            "trades_closed": res["trades_closed"],
            "mean_exposure": res["mean_exposure"],
            "mean_daily_turnover": res["mean_daily_turnover"],
            "future_cash_violations": res["future_cash_violations"],
            "pnl_reconciliation_diff": res["pnl_reconciliation_diff"],
            "psr": _safe(psr.get("psr")),
            "dsr": _safe(dsr.get("dsr")),
            **m,
        }
        valid_results.append(row)
        pvals_abs.append(m["hac_p1_abs"])
        pvals_alpha.append(m["hac_p1_alpha"])
        all_eq_rets.append(dr)

        if cand["strategy_id"].startswith("d42deca7529c"):
            d42_audit = {
                **row,
                "v91_reported_return_flattened_avg": 5.366618,
                "v91_reported_sharpe_flattened_avg": 2.233,
                "note": "Re-evaluated with EXACT WEIGHTED_VOTE trigger rule (no flattening to equal-weight average).",
            }

        db_rows.append({
            "experiment_id": eid,
            "strategy_id": cand["strategy_id"],
            "indicators": cand["indicators"],
            "families": cand["families"],
            "decision_rule": cand["rule"],
            "holding_period": hp,
            "cost_bps": 20.0,
            "train_dates": [panel["dates"][0], panel["dates"][eval_s - 1]],
            "oos_dates": [panel["dates"][eval_s], panel["dates"][eval_e - 1]],
            "generation_method": "V92_EXACT_PORTFOLIO",
            "net_return": m["compounded_return"],
            "excess_return": m["mean_excess"],
            "sharpe": m["sharpe"],
            "sortino": m["sortino"],
            "max_drawdown": m["max_drawdown"],
            "dsr": _safe(dsr.get("dsr")),
            "p_value": m["hac_p1_alpha"],
            "status": "PORTFOLIO_BACKTESTED",
            "trades_count": res["trades_closed"],
            "oos_trades": res["trades_closed"],
            "fdr_family": f"V92_EXACT_H{hp}",
            "dsr_variance_source": "per_period",
            "dsr_n_trials": len(candidates),
            "validation_stage": "PORTFOLIO_BACKTESTED_V92_EXACT",
            "cash_reuse_mode": "NEXT_OPEN_T1",
            "hac_tstat": m["hac_t_alpha"],
            "hac_pvalue": m["hac_p1_alpha"],
            "down_pos_rate": m["down_pos_rate"],
            "down_excess": m["down_excess"],
            "downside_beta": m["downside_beta"],
        })

    # Recompute DSR with actual comparable family Sharpe variance (per-period scale!)
    valid_pp_srs = []
    for dr in all_eq_rets:
        sd = float(np.std(dr, ddof=1))
        if sd > 1e-12:
            valid_pp_srs.append(float(np.mean(dr) / sd))
    fam_var_pp = float(np.var(valid_pp_srs, ddof=1)) if len(valid_pp_srs) > 2 else (1.0 / max(len(bm_eval), 10))
    for i, r in enumerate(valid_results):
        dsr_fam = deflated_sharpe_ratio(
            all_eq_rets[i],
            n_trials=max(len(valid_results), 2),
            variance_of_trials=fam_var_pp,
            variance_scale="per_period",
        )
        r["dsr_family_var"] = _safe(dsr_fam.get("dsr"))
        db_rows[i]["dsr"] = r["dsr_family_var"]

    # BH / BY FDR separately for ABSOLUTE RETURN and BENCHMARK ALPHA
    bh_abs = benjamini_hochberg_fdr(pvals_abs, alpha=0.05) if pvals_abs else {"adjusted_p": [], "rejected": []}
    by_abs = benjamini_yekutieli_fdr(pvals_abs, alpha=0.05) if pvals_abs else {"adjusted_p": [], "rejected": []}
    bh_alp = benjamini_hochberg_fdr(pvals_alpha, alpha=0.05) if pvals_alpha else {"adjusted_p": [], "rejected": []}
    by_alp = benjamini_yekutieli_fdr(pvals_alpha, alpha=0.05) if pvals_alpha else {"adjusted_p": [], "rejected": []}

    stat_supp_alpha = 0
    for i, r in enumerate(valid_results):
        r["bh_abs_q"] = _safe(bh_abs["adjusted_p"][i])
        r["by_abs_q"] = _safe(by_abs["adjusted_p"][i])
        r["bh_abs_reject"] = bool(bh_abs["rejected"][i])
        r["by_abs_reject"] = bool(by_abs["rejected"][i])
        r["bh_alpha_q"] = _safe(bh_alp["adjusted_p"][i])
        r["by_alpha_q"] = _safe(by_alp["adjusted_p"][i])
        r["bh_alpha_reject"] = bool(bh_alp["rejected"][i])
        r["by_alpha_reject"] = bool(by_alp["rejected"][i])
        db_rows[i]["bh_adjusted_p"] = r["bh_alpha_q"]
        db_rows[i]["by_adjusted_p"] = r["by_alpha_q"]
        db_rows[i]["bh_reject"] = int(r["bh_alpha_reject"])
        db_rows[i]["by_reject"] = int(r["by_alpha_reject"])
        if r["by_alpha_reject"] and (r["dsr_family_var"] or 0.0) >= 0.95 and (r["mean_excess"] or -1.0) > 0:
            r["status"] = "STATISTICALLY_SUPPORTED"
            db_rows[i]["status"] = "STATISTICALLY_SUPPORTED"
            stat_supp_alpha += 1
        else:
            r["status"] = "PORTFOLIO_BACKTESTED"

    # FULL-FAMILY White's Reality Check, Hansen SPA & CSCV PBO (NOT capped at 40!)
    wrc_full, spa_full, pbo_full = {}, {}, {}
    if len(all_eq_rets) >= 4:
        mat = np.column_stack(all_eq_rets)
        ex_mat = mat - bm_eval[: mat.shape[0], None]
        wrc_full = whites_reality_check_stationary(ex_mat, n_boot=300, avg_block_len=10, seed=92)
        spa_full = hansen_spa_test(mat, bm_eval[: mat.shape[0]], n_boot=300, avg_block_len=10, seed=92)
        pbo_full = probability_of_backtest_overfitting(mat, n_splits=8)
        for d in (wrc_full, spa_full, pbo_full):
            for k in list(d.keys()):
                if isinstance(d[k], np.ndarray):
                    d[k] = d[k].tolist()

    # Record invalid records count & valid rows non-destructively
    db_stats = record_experiments_non_destructive(registry_path, db_rows, run_id, "V9.2_EXACT", data_hash)
    top_sharpe = sorted(valid_results, key=lambda x: (x["sharpe"] or -99.0), reverse=True)
    top_downside = sorted(valid_results, key=lambda x: ((x["down_pos_rate"] or 0.0), (x["down_excess"] or -1.0)), reverse=True)

    inv_reasons: dict[str, int] = {}
    for rec in invalid_records:
        key = rec["reason"].split(":")[0]
        inv_reasons[key] = inv_reasons.get(key, 0) + 1

    return {
        "elapsed_seconds": round(time.time() - t0, 2),
        "window": {"start": panel["dates"][eval_s], "end": panel["dates"][eval_e - 1], "sessions": eval_e - eval_s},
        "total_candidates_attempted": len(candidates),
        "valid_portfolio_backtests": len(valid_results),
        "invalid_rejected_count": len(invalid_records),
        "invalid_reason_counts": inv_reasons,
        "positive_return_count": sum(1 for r in valid_results if r["compounded_return"] > 0),
        "positive_alpha_count": sum(1 for r in valid_results if r["mean_excess"] > 0),
        "fdr_absolute_bh_survivors": sum(1 for r in valid_results if r["bh_abs_reject"]),
        "fdr_absolute_by_survivors": sum(1 for r in valid_results if r["by_abs_reject"]),
        "fdr_alpha_bh_survivors": sum(1 for r in valid_results if r["bh_alpha_reject"]),
        "fdr_alpha_by_survivors": sum(1 for r in valid_results if r["by_alpha_reject"]),
        "statistically_supported_alpha_count": stat_supp_alpha,
        "comparable_family_sr_var_per_period": round(fam_var_pp, 8),
        "max_future_cash_violations": max((r["future_cash_violations"] for r in valid_results), default=0),
        "max_pnl_reconciliation_diff": max((r["pnl_reconciliation_diff"] for r in valid_results), default=0.0),
        "whites_reality_check_full_family": {k: v for k, v in wrc_full.items() if not isinstance(v, (list, dict)) or k == "status"},
        "hansen_spa_full_family": {k: v for k, v in spa_full.items() if not isinstance(v, (list, dict)) or k == "status"},
        "pbo_cscv_full_family": {k: v for k, v in pbo_full.items() if not isinstance(v, (list, dict)) or k == "status"},
        "d42deca7529c_exact_audit": d42_audit,
        "top_15_by_sharpe": top_sharpe[:15],
        "top_10_by_downside_resilience": top_downside[:10],
        "db_persistence": db_stats,
    }


def run_multi_inner_nested_wf_with_raw_perturbation(panel: dict[str, Any]) -> dict[str, Any]:
    """TRUE multi-inner-fold nested walk-forward + FULL RAW-DATA PERTURBATION TEST.
    Mutates raw OHLCV data AFTER o_start, recomputes ALL indicators/signals/scores
    from scratch, and proves ZERO leakage into past fold decisions."""
    n_days = len(panel["dates"])
    holdout_s = int(n_days * 0.85)
    outer_windows = [
        (int(n_days * 0.45), int(n_days * 0.58)),
        (int(n_days * 0.58), int(n_days * 0.71)),
        (int(n_days * 0.71), holdout_s),
    ]
    cand_horizons = (5, 10, 15, 20)
    cand_rules = ("AND", "MAJORITY", "WEIGHTED_VOTE")

    def _fit_nested_from_raw(raw_panel: dict[str, Any], o_start: int) -> dict[str, Any]:
        names, sigs, sc = _compute_panel_signals(raw_panel)
        purge = max(cand_horizons)  # 20 sessions
        embargo = 5
        tr_end = o_start - purge - embargo
        # 2 inner expanding validation splits inside [0, tr_end)
        in1_s, in1_e = int(tr_end * 0.45), int(tr_end * 0.70)
        in2_s, in2_e = int(tr_end * 0.70), tr_end
        combo_pool = [names[i : i + 3] for i in range(0, min(15, len(names) - 2), 3)]
        best = {"obj": -1e9, "combo": combo_pool[0], "rule": "MAJORITY", "h": 10}
        for combo in combo_pool:
            for rule in cand_rules:
                trig, _ = compute_exact_trigger_matrix(combo, rule, sigs)
                if trig is None:
                    continue
                ranks1, _ = build_exact_ranks_by_day(trig, sc, in1_s, in1_e, top_n=10)
                ranks2, _ = build_exact_ranks_by_day(trig, sc, in2_s, in2_e, top_n=10)
                for h in cand_horizons:
                    e1 = CanonicalPortfolioV91(cost_bps=20.0, max_positions=5, max_weight_per_symbol=0.20)
                    r1 = e1.simulate(raw_panel["dates"], raw_panel["syms"], raw_panel["O"], raw_panel["H"], raw_panel["L"], raw_panel["C"], ranks1, holding_days=h, start_day=in1_s, end_day=in1_e)
                    e2 = CanonicalPortfolioV91(cost_bps=20.0, max_positions=5, max_weight_per_symbol=0.20)
                    r2 = e2.simulate(raw_panel["dates"], raw_panel["syms"], raw_panel["O"], raw_panel["H"], raw_panel["L"], raw_panel["C"], ranks2, holding_days=h, start_day=in2_s, end_day=in2_e)
                    if r1.get("status") == "OK" and r2.get("status") == "OK":
                        s1 = r1["sharpe"] if r1["sharpe"] is not None else -5.0
                        s2 = r2["sharpe"] if r2["sharpe"] is not None else -5.0
                        obj = 0.5 * (s1 + s2)
                        if obj > best["obj"]:
                            best = {
                                "obj": round(obj, 4),
                                "combo": combo,
                                "rule": rule,
                                "h": h,
                                "inner_folds": [[raw_panel["dates"][in1_s], raw_panel["dates"][in1_e - 1]], [raw_panel["dates"][in2_s], raw_panel["dates"][in2_e - 1]]],
                                "purge": purge,
                                "embargo": embargo,
                            }
        return best

    names_orig, sigs_orig, sc_orig = _compute_panel_signals(panel)
    fold_out = []
    oos_dr_all, oos_bm_all = [], []
    last_sel = None
    for fi, (os_, oe_) in enumerate(outer_windows):
        sel = _fit_nested_from_raw(panel, os_)
        last_sel = sel
        trig, _ = compute_exact_trigger_matrix(sel["combo"], sel["rule"], sigs_orig)
        ranks, _ = build_exact_ranks_by_day(trig, sc_orig, os_, oe_, top_n=10)
        eng = CanonicalPortfolioV91(cost_bps=20.0, max_positions=5, max_weight_per_symbol=0.20)
        res = eng.simulate(panel["dates"], panel["syms"], panel["O"], panel["H"], panel["L"], panel["C"], ranks, holding_days=sel["h"], start_day=os_, end_day=oe_)
        bm_o = panel["bm_C"][os_:oe_] / np.r_[panel["bm_C"][os_ - 1], panel["bm_C"][os_ : oe_ - 1]] - 1.0
        bm_o = np.nan_to_num(bm_o, nan=0.0)
        oos_dr_all.append(res["daily_returns"])
        oos_bm_all.append(bm_o)
        fold_out.append({
            "fold": fi + 1,
            "outer_oos_range": [panel["dates"][os_], panel["dates"][oe_ - 1]],
            "inner_folds": sel["inner_folds"],
            "purge": sel["purge"],
            "embargo": sel["embargo"],
            "selected": {"combo": sel["combo"], "rule": sel["rule"], "h": sel["h"], "inner_mean_sharpe": sel["obj"]},
            "outer_oos_metrics": _downside_and_return_metrics(res["daily_returns"], bm_o, lag=sel["h"]),
        })

    # FULL RAW-DATA PERTURBATION TEST (recomputes ALL DataFrames, indicators, signals & scores!)
    os0 = outer_windows[0][0]
    O_m, H_m, L_m, C_m, V_m = panel["O"].copy(), panel["H"].copy(), panel["L"].copy(), panel["C"].copy(), panel["V"].copy()
    O_m[os0:] *= 2.1; H_m[os0:] *= 2.1; L_m[os0:] *= 2.1; C_m[os0:] *= 2.1; V_m[os0:] *= 3.0
    bm_C_m = panel["bm_C"].copy(); bm_C_m[os0:] *= 1.8
    raw_mut = {
        **panel,
        "O": O_m, "H": H_m, "L": L_m, "C": C_m, "V": V_m,
        "O_df": pd.DataFrame(O_m, index=panel["dates"], columns=panel["syms"]),
        "H_df": pd.DataFrame(H_m, index=panel["dates"], columns=panel["syms"]),
        "L_df": pd.DataFrame(L_m, index=panel["dates"], columns=panel["syms"]),
        "C_df": pd.DataFrame(C_m, index=panel["dates"], columns=panel["syms"]),
        "V_df": pd.DataFrame(V_m, index=panel["dates"], columns=panel["syms"]),
        "bm_C": bm_C_m,
        "bm_c_s": pd.Series(bm_C_m, index=panel["dates"]),
        "bm_r1": pd.Series(bm_C_m, index=panel["dates"]).pct_change(fill_method=None),
    }
    sel_a = _fit_nested_from_raw(panel, os0)
    sel_b = _fit_nested_from_raw(raw_mut, os0)
    raw_pert_ok = (sel_a["combo"] == sel_b["combo"] and sel_a["rule"] == sel_b["rule"] and sel_a["h"] == sel_b["h"] and sel_a["obj"] == sel_b["obj"])

    # Late-period evaluation (historically explored caveat!)
    trig_h, _ = compute_exact_trigger_matrix(last_sel["combo"], last_sel["rule"], sigs_orig)
    ranks_h, _ = build_exact_ranks_by_day(trig_h, sc_orig, holdout_s, n_days, top_n=10)
    eng_h = CanonicalPortfolioV91(cost_bps=20.0, max_positions=5, max_weight_per_symbol=0.20)
    res_h = eng_h.simulate(panel["dates"], panel["syms"], panel["O"], panel["H"], panel["L"], panel["C"], ranks_h, holding_days=last_sel["h"], start_day=holdout_s, end_day=n_days)
    bm_h = panel["bm_C"][holdout_s:n_days] / np.r_[panel["bm_C"][holdout_s - 1], panel["bm_C"][holdout_s : n_days - 1]] - 1.0
    bm_h = np.nan_to_num(bm_h, nan=0.0)

    return {
        "note": "2018-2026 history was explored in prior versions; true untouched validation requires new ForwardArchive sessions.",
        "outer_folds": fold_out,
        "combined_nested_oos": _downside_and_return_metrics(np.concatenate(oos_dr_all), np.concatenate(oos_bm_all), lag=10),
        "full_raw_data_perturbation_passed": raw_pert_ok,
        "late_eval_2025_2026": {
            "window": [panel["dates"][holdout_s], panel["dates"][n_days - 1]],
            "selected": {"combo": last_sel["combo"], "rule": last_sel["rule"], "h": last_sel["h"]},
            "metrics": _downside_and_return_metrics(res_h["daily_returns"], bm_h, lag=last_sel["h"]),
        },
    }


def run_predictive_accuracy_and_scoring_suite(panel: dict[str, Any], sigs: dict[str, np.ndarray], sig_names: list[str], base_score: np.ndarray) -> dict[str, Any]:
    """Direct predictive accuracy (Precision@1/3/5/10, Rank IC, down-day absolute positive rate,
    continuation 3..20d) & scoring weight comparison (Current, Equal, Ridge, ElasticNet, IC-weighted)."""
    n_days, n_syms = panel["C"].shape
    tr_s, tr_e = 60, int(n_days * 0.55)
    oos_s, oos_e = int(n_days * 0.55) + 1, int(n_days * 0.85)
    bm_r1 = np.nan_to_num(panel["bm_r1"].to_numpy(), nan=0.0)
    down_mask_oos = np.zeros(n_days, dtype=bool)
    down_mask_oos[oos_s:oos_e] = bm_r1[oos_s:oos_e] <= -0.0025

    # Next-open to close[t+1] & continuation horizons
    fwd_ret_1 = np.full((n_days, n_syms), np.nan)
    ok1 = (panel["O"][1:] > 0) & np.isfinite(panel["O"][1:]) & np.isfinite(panel["C"][1:])
    fwd_ret_1[:-1] = np.where(ok1, panel["C"][1:] / panel["O"][1:] - 1.0, np.nan)

    feat_names = sig_names[:16]
    F = np.stack([sigs[k] for k in feat_names], axis=-1).astype(np.float32)

    # Fit scoring weights strictly on train window (purged by 10d)
    X_tr, y_tr = [], []
    for t in range(tr_s, tr_e - 10, 4):
        yt = fwd_ret_1[t]
        ok = np.isfinite(yt)
        if ok.sum() > 20:
            X_tr.append(F[t, ok])
            y_tr.append(yt[ok])
    X_tr = np.vstack(X_tr)
    y_tr = np.concatenate(y_tr)
    scaler = StandardScaler().fit(X_tr)
    Xs = scaler.transform(X_tr)
    ridge = Ridge(alpha=200.0).fit(Xs, y_tr)
    enet = ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=1000).fit(Xs, y_tr)
    ic_w = np.array([stats.spearmanr(X_tr[:, j], y_tr)[0] if np.std(X_tr[:, j]) > 1e-8 else 0.0 for j in range(len(feat_names))])
    ic_w = np.nan_to_num(ic_w, nan=0.0)

    scores_dict: dict[str, np.ndarray] = {
        "CURRENT_V89_SCORE": base_score,
        "EQUAL_WEIGHT_16": np.mean(F, axis=-1),
        "RIDGE_SCORING": np.zeros((n_days, n_syms), dtype=np.float32),
        "ELASTICNET_SCORING": np.zeros((n_days, n_syms), dtype=np.float32),
        "IC_WEIGHTED": np.tensordot(F, ic_w, axes=([-1], [0])).astype(np.float32),
    }
    for t in range(oos_s - 1, oos_e):
        Xts = scaler.transform(F[t])
        scores_dict["RIDGE_SCORING"][t] = ridge.predict(Xts)
        scores_dict["ELASTICNET_SCORING"][t] = enet.predict(Xts)

    out = {}
    for name, smat in scores_dict.items():
        ics = []
        p_at = {1: [], 3: [], 5: [], 10: []}
        down_pos_5, down_beat_5 = [], []
        cont = {3: [], 5: [], 7: [], 10: [], 15: [], 20: []}
        for t in range(oos_s - 1, oos_e - 21):
            pr = smat[t]
            yt = fwd_ret_1[t]
            ok_pred = np.isfinite(pr)
            if ok_pred.sum() < 10:
                continue
            ok_ic = ok_pred & np.isfinite(yt)
            if ok_ic.sum() >= 20:
                ic, _ = stats.spearmanr(pr[ok_ic], yt[ok_ic])
                if np.isfinite(ic):
                    ics.append(float(ic))
            cand_idx = np.where(ok_pred)[0]
            ord_idx = cand_idx[np.argsort(-pr[cand_idx], kind="mergesort")]
            for k in (1, 3, 5, 10):
                r_k = yt[ord_idx[:k]]
                fin_k = np.isfinite(r_k)
                if fin_k.any():
                    p_at[k].append(float(np.mean(r_k[fin_k] > 0.0)))
            top5_idx = ord_idx[:5]
            if down_mask_oos[t + 1]:
                top5_r = yt[top5_idx]
                fin5 = np.isfinite(top5_r)
                if fin5.any():
                    down_pos_5.append(float(np.mean(top5_r[fin5] > 0.0)))
                    down_beat_5.append(float(np.mean(top5_r[fin5] > bm_r1[t + 1])))
            # Continuation over 3, 5, 7, 10, 15, 20 sessions
            for ch in (3, 5, 7, 10, 15, 20):
                if t + ch < n_days:
                    cr = (panel["C"][t + ch, top5_idx] / panel["O"][t + 1, top5_idx]) - 1.0
                    cok = np.isfinite(cr)
                    if cok.any():
                        cont[ch].append(float(np.mean(cr[cok] > 0.0)))
        out[name] = {
            "rank_ic": round(float(np.mean(ics)), 5) if ics else None,
            "precision_at_1": round(float(np.mean(p_at[1])), 4) if p_at[1] else None,
            "precision_at_3": round(float(np.mean(p_at[3])), 4) if p_at[3] else None,
            "precision_at_5": round(float(np.mean(p_at[5])), 4) if p_at[5] else None,
            "precision_at_10": round(float(np.mean(p_at[10])), 4) if p_at[10] else None,
            "down_day_abs_pos_at_5": round(float(np.mean(down_pos_5)), 4) if down_pos_5 else None,
            "down_day_beat_bm_at_5": round(float(np.mean(down_beat_5)), 4) if down_beat_5 else None,
            "continuation_pos_rate": {f"H{ch}": round(float(np.mean(v)), 4) for ch, v in cont.items() if v},
        }
    return out


def run_stateful_cc_3day_check(repo: Path, panel: dict[str, Any], top_cands: list[dict[str, Any]], base_score: np.ndarray) -> dict[str, Any]:
    """Steps real persistent Champion-Challenger ledger across 3 consecutive sessions
    (explicitly marked HISTORICAL_SIM, never resetting capital!)."""
    cc_path = repo / "data" / "champion_challenger_v92.sqlite"
    ledger = ChampionChallengerLedgerV92(cc_path)
    dates = panel["dates"]
    syms = panel["syms"]
    for i, c in enumerate(top_cands[:5]):
        pid = f"CHALLENGER_{i+1}_{c['strategy_id'][:10]}"
        ledger.register_portfolio(
            portfolio_id=pid,
            role="CHALLENGER",
            strategy_id=c["strategy_id"],
            indicators=c["indicators"],
            decision_rule=c["rule"],
            holding_period=c["holding_period"],
            initial_capital=1_000_000.0,
            cost_bps=20.0,
            max_positions=5,
            status="SHADOW_TRACKING",
            is_historical_sim=1,
        )
    # Run 3 consecutive sessions: dates[-3], dates[-2], dates[-1]
    step_logs = []
    for offset in (-3, -2, -1):
        t = len(dates) + offset
        day = dates[t]
        exit_day = dates[min(t + 5, len(dates) - 1)]
        sc = np.nan_to_num(base_score[t - 1], nan=-1e9)
        top_syms = [syms[int(j)] for j in np.argsort(-sc)[:10]]
        o_map = {syms[j]: float(panel["O"][t, j]) for j in range(len(syms)) if math.isfinite(panel["O"][t, j])}
        c_map = {syms[j]: float(panel["C"][t, j]) for j in range(len(syms)) if math.isfinite(panel["C"][t, j])}
        for i, c in enumerate(top_cands[:5]):
            pid = f"CHALLENGER_{i+1}_{c['strategy_id'][:10]}"
            step_logs.append(ledger.step_session(pid, day, exit_day, top_syms, o_map, c_map, float(panel["bm_C"][t]), is_historical_sim=1))
    return {"step_logs_sample": step_logs[:6], "summary": ledger.snapshot_summary()}


def audit_forward_archive(repo: Path) -> dict[str, Any]:
    fa = repo / "data" / "forward_archive.sqlite"
    if not fa.exists():
        return {"exists": False}
    with closing(sqlite3.connect(str(fa), timeout=30.0)) as conn:
        sigs = int(conn.execute("SELECT COUNT(*) FROM signals").fetchone()[0])
        outs = int(conn.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0])
        unex = int(conn.execute("SELECT COUNT(*) FROM unexecutable_outcomes").fetchone()[0])
    return {
        "exists": True,
        "signals_archived": sigs,
        "realized_outcomes": outs,
        "unexecutable_outcomes": unex,
        "forward_validated_strategies": 0,
        "note": "Awaiting sufficient new live market sessions (>=60) before any strategy can be declared FORWARD_VALIDATED.",
    }


def main() -> None:
    t0 = time.time()
    repo = Path(__file__).resolve().parent
    out_dir = repo / "output" / "xtony"
    out_dir.mkdir(parents=True, exist_ok=True)
    registry_path = repo / "data" / "experiment_registry.sqlite"
    market_path = repo / "data" / "market.sqlite"
    run_id = f"RUN92_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"

    print("[V9.2] Loading panel & computing full-content SHA-256 hash...")
    panel = load_panel_v90(market_path)
    full_hash = compute_full_content_data_hash(panel["O"], panel["H"], panel["L"], panel["C"], panel["V"])
    sig_names, sigs, base_score = _compute_panel_signals(panel)
    print(f"  -> {len(panel['syms'])} stocks, {len(panel['dates'])} sessions, {len(sig_names)} signals, full_hash={full_hash[:16]}...")

    print("[V9.2] Stage 1 & 2: Re-running 600 EXACT strategy backtests + FULL-FAMILY WRC/SPA/PBO...")
    port_exact = run_exact_600_portfolio_audit(panel, sigs, base_score, registry_path, full_hash, run_id, target_n=600)
    print(f"  -> Valid={port_exact['valid_portfolio_backtests']} Invalid={port_exact['invalid_rejected_count']} | BH/BY(alpha)={port_exact['fdr_alpha_bh_survivors']}/{port_exact['fdr_alpha_by_survivors']} STAT_SUPP={port_exact['statistically_supported_alpha_count']}")
    if port_exact["d42deca7529c_exact_audit"]:
        da = port_exact["d42deca7529c_exact_audit"]
        print(f"  -> d42deca7529c EXACT WEIGHTED_VOTE: ret={da['compounded_return']:+.4f} sr={da['sharpe']} (V9.1 flattened avg: +5.3666 sr=2.233)")

    print("[V9.2] Stage 3: True multi-inner-fold nested WF + FULL raw-data perturbation test...")
    nested_v92 = run_multi_inner_nested_wf_with_raw_perturbation(panel)
    print(f"  -> Full raw-data perturbation invariance: {nested_v92['full_raw_data_perturbation_passed']}")

    print("[V9.2] Stage 4 & 5: Direct predictive accuracy & scoring weight comparison...")
    pred_scoring = run_predictive_accuracy_and_scoring_suite(panel, sigs, sig_names, base_score)

    print("[V9.2] Stage 6: Persistent stateful Champion-Challenger (3 sessions) & ForwardArchive audit...")
    cc_v92 = run_stateful_cc_3day_check(repo, panel, port_exact["top_15_by_sharpe"], base_score)
    fa_v92 = audit_forward_archive(repo)

    elapsed = round(time.time() - t0, 2)
    payload = {
        "version": "XTONY-V9.2-STRATEGY-FIDELITY",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "full_content_data_hash": full_hash,
        "total_elapsed_seconds": elapsed,
        "peak_rss_mb": _peak_rss_mb(),
        "data_coverage": {
            "stocks_in_db": len(panel["syms"]),
            "target_universe": 575,
            "historical_coverage_pct": round(100.0 * len(panel["syms"]) / 575.0, 2),
            "sessions": len(panel["dates"]),
            "date_range": [panel["dates"][0], panel["dates"][-1]],
        },
        "exact_600_portfolio_audit": port_exact,
        "nested_walk_forward_v92": nested_v92,
        "predictive_accuracy_and_scoring": pred_scoring,
        "champion_challenger_v92": cc_v92,
        "forward_archive_audit": fa_v92,
        "all_json_finite": True,
    }
    payload["all_json_finite"] = bool(assert_json_finite(payload))

    (out_dir / "adaptive_research_v92.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "combo_leaderboard_v92.json").write_text(json.dumps({
        "version": "V9.2_EXACT",
        "generated_utc": payload["generated_utc"],
        "valid_portfolio_backtests": port_exact["valid_portfolio_backtests"],
        "invalid_rejected_count": port_exact["invalid_rejected_count"],
        "d42deca7529c_exact_audit": port_exact["d42deca7529c_exact_audit"],
        "top_15_by_sharpe": port_exact["top_15_by_sharpe"],
        "top_10_by_downside_resilience": port_exact["top_10_by_downside_resilience"],
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[V9.2] DONE in {elapsed}s | Peak RSS {payload['peak_rss_mb']} MB | all_json_finite={payload['all_json_finite']}")


if __name__ == "__main__":
    main()
