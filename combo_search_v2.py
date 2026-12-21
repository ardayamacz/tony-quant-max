"""XTONY V8.4 Leak-Free Nested Purged Walk-Forward, Normalized Scoring & Adaptive Research Engine.

Key V8.4 upgrades:
  - nested_purged_walk_forward(): selects top finalists STRICTLY inside each outer fold's prior
    training window. Zero overlap between any fold's train dates and its OOS test dates.
  - score_strategy_v84(): normalized 100%-weight research scoring prioritizing BIST DOWN-day
    positive net returns (25%) and excess returns (20%).
  - run_adaptive_research_cycle(): persistent ExperimentRegistry-backed loop that reads history,
    identifies strong indicator families, proposes cross-family AND/OR/MAJORITY rules, skips
    duplicates, ACTUALLY evaluates them, and records every experiment.
"""
from __future__ import annotations

from market_rules import PRODUCTION, net_return
import itertools
import math
from typing import Any, Callable, Sequence

import numpy as np
from scipy import stats

from experiment_registry_v84 import ExperimentRegistry, make_experiment_id
from indicator_experiments import CATALOG
from stats_reliability_xtony import (
    benjamini_hochberg_fdr,
    benjamini_yekutieli_fdr,
    deflated_sharpe_ratio,
    hac_newey_west_tstat,
)

V84_WEIGHTS = {
    "down_positive_rate": 0.25,
    "down_excess": 0.20,
    "next_session_hit": 0.15,
    "oos_mean_net": 0.10,
    "stat_reliability": 0.10,
    "fold_consistency": 0.10,
    "drawdown_risk": 0.05,
    "liquidity_cost": 0.05,
}


def jaccard_similarity(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    union = len(sa | sb)
    return len(sa & sb) / union if union > 0 else 0.0


def family_vector(indicators: Sequence[str]) -> set[str]:
    fams = set()
    for ind in indicators:
        fam = CATALOG.get(ind)
        fams.add(fam if fam else str(ind).split()[0])
    return fams


def family_overlap(a: Sequence[str], b: Sequence[str]) -> float:
    fa, fb = family_vector(a), family_vector(b)
    if not fa and not fb:
        return 1.0
    union = len(fa | fb)
    return len(fa & fb) / union if union > 0 else 0.0


def build_purged_folds(
    n_sessions: int,
    train_size: int = 25,
    test_size: int = 15,
    purge: int = 1,
    embargo: int = 0,
    step: int | None = None,
) -> list[dict[str, Any]]:
    """Generates non-overlapping purged+embargoed walk-forward folds (step >= test_size)."""
    if step is None:
        step = test_size
    if step < test_size:
        raise ValueError("step must be >= test_size for non-overlapping OOS test windows")
    folds: list[dict[str, Any]] = []
    start = 0
    while start + train_size + purge + test_size <= n_sessions:
        tr_end = start + train_size
        te_start = tr_end + purge
        te_end = te_start + test_size
        folds.append({
            "train_start": start,
            "train_end": tr_end,
            "purge_gap": purge,
            "embargo": embargo,
            "test_start": te_start,
            "test_end": te_end,
        })
        start += step + embargo
    return folds


def score_strategy_v84(metrics: dict[str, Any]) -> float:
    """Normalized 0-100 composite score using V8.4 100%-sum weights."""
    def _clip01(x: float) -> float:
        return max(0.0, min(1.0, x))

    down_pos = _clip01(float(metrics.get("down_positive_rate") or 0.0))
    down_exc = _clip01((float(metrics.get("down_excess") or 0.0) + 0.02) / 0.04)
    next_hit = _clip01(float(metrics.get("oos_hit_rate") or 0.0))
    oos_net = _clip01((float(metrics.get("oos_mean_net") or 0.0) + 0.01) / 0.02)
    dsr_v = _clip01(float(metrics.get("dsr") or 0.0))
    cons = _clip01(float(metrics.get("fold_pass_rate") or 0.0))
    dd_score = _clip01(1.0 - abs(float(metrics.get("oos_max_drawdown") or 0.0)) / 0.25)
    liq_cost = _clip01(float(metrics.get("liquidity_cost_score", 0.5)))

    total = (
        V84_WEIGHTS["down_positive_rate"] * down_pos
        + V84_WEIGHTS["down_excess"] * down_exc
        + V84_WEIGHTS["next_session_hit"] * next_hit
        + V84_WEIGHTS["oos_mean_net"] * oos_net
        + V84_WEIGHTS["stat_reliability"] * dsr_v
        + V84_WEIGHTS["fold_consistency"] * cons
        + V84_WEIGHTS["drawdown_risk"] * dd_score
        + V84_WEIGHTS["liquidity_cost"] * liq_cost
    )
    return round(total * 100.0, 4)


def nested_purged_walk_forward(
    dates: Sequence[str],
    candidate_returns: dict[str, Sequence[float]],
    market_returns: Sequence[float],
    train_size: int = 25,
    test_size: int = 15,
    holding_period: int = 1,
    embargo: int = 0,
    min_folds: int = 2,
    min_oos_sessions: int = 20,
    total_trials: int | None = None,
    selector_fn: Callable[[dict[str, np.ndarray], np.ndarray], str] | None = None,
) -> dict[str, Any]:
    """STRICTLY leak-free Nested Purged Walk-Forward evaluation.
    For each outer test fold, the winning strategy is chosen SOLELY from that fold's prior
    training window [train_start:train_end]. Changing future OOS returns CANNOT alter selection.
    """
    n = len(dates)
    m_arr = np.asarray(list(market_returns), dtype=float)
    if n != len(m_arr) or not candidate_returns:
        return {"status": "INSUFFICIENT_DATA", "reason": "mismatched_or_empty_inputs"}

    purge = max(1, int(holding_period))
    folds = build_purged_folds(n, train_size=train_size, test_size=test_size, purge=purge, embargo=embargo, step=test_size)
    if len(folds) < min_folds:
        return {"status": "INSUFFICIENT_DATA", "reason": f"folds_{len(folds)}_below_min_{min_folds}", "folds_tested": len(folds)}

    cand_arrays = {k: np.asarray(list(v), dtype=float)[:n] for k, v in candidate_returns.items()}

    def _default_selector(train_map: dict[str, np.ndarray], train_mkt: np.ndarray) -> str:
        # Select strictly on training data prioritizing DOWN-day positive rate & excess + mean net
        best_id = next(iter(train_map))
        best_sc = -1e18
        down_mask = train_mkt <= -0.0025
        for cid, arr in train_map.items():
            valid = np.isfinite(arr) & np.isfinite(train_mkt)
            if int(valid.sum()) < 5:
                continue
            mean_net = float(np.nanmean(arr[valid]))
            dm = valid & down_mask
            if int(dm.sum()) >= 3:
                d_pos = float(np.mean(arr[dm] > 0.0))
                d_exc = float(np.mean(arr[dm] - train_mkt[dm]))
            else:
                d_pos = 0.0
                d_exc = 0.0
            sc = mean_net * 10.0 + d_pos * 0.5 + d_exc * 5.0
            if sc > best_sc:
                best_sc = sc
                best_id = cid
        return best_id

    pick = selector_fn or _default_selector

    fold_audits: list[dict[str, Any]] = []
    seen_oos_dates: set[str] = set()
    stitched_dates: list[str] = []
    stitched_oos_r: list[float] = []
    stitched_oos_m: list[float] = []

    for fi, f in enumerate(folds):
        tr_slice = slice(f["train_start"], f["train_end"])
        te_idx = [i for i in range(f["test_start"], f["test_end"]) if dates[i] not in seen_oos_dates]
        if not te_idx:
            continue
        tr_dates = list(dates[tr_slice])
        te_dates = [dates[i] for i in te_idx]
        # Hard leak assertion
        assert set(tr_dates).isdisjoint(te_dates), "DATA LEAKAGE: train and OOS dates overlap!"

        train_map = {cid: arr[tr_slice] for cid, arr in cand_arrays.items()}
        chosen_id = pick(train_map, m_arr[tr_slice])

        chosen_te_r = cand_arrays[chosen_id][te_idx]
        chosen_te_m = m_arr[te_idx]
        seen_oos_dates.update(te_dates)

        valid_te = np.isfinite(chosen_te_r) & np.isfinite(chosen_te_m)
        for i_local, is_ok in enumerate(valid_te):
            if is_ok:
                stitched_dates.append(te_dates[i_local])
                stitched_oos_r.append(float(chosen_te_r[i_local]))
                stitched_oos_m.append(float(chosen_te_m[i_local]))

        tr_chosen = train_map[chosen_id]
        tr_mean = float(np.nanmean(tr_chosen)) if np.isfinite(tr_chosen).any() else 0.0
        te_mean = float(np.nanmean(chosen_te_r[valid_te])) if valid_te.any() else 0.0
        decay = (te_mean / tr_mean) if tr_mean > 1e-6 else (1.0 if te_mean > 0 else 0.0)
        fold_audits.append({
            "fold": fi + 1,
            "train_start": tr_dates[0],
            "train_end": tr_dates[-1],
            "oos_start": te_dates[0],
            "oos_end": te_dates[-1],
            "purge_gap": purge,
            "selected_strategy_id": chosen_id,
            "train_mean_net": round(tr_mean, 6),
            "oos_mean_net": round(te_mean, 6),
            "oos_valid_sessions": int(valid_te.sum()),
            "decay_ratio": round(float(decay), 4),
            "passed": bool(tr_mean > 0 and te_mean > 0 and decay >= 0.35),
        })

    if len(stitched_oos_r) < min_oos_sessions:
        return {
            "status": "INSUFFICIENT_DATA",
            "reason": f"oos_sessions_{len(stitched_oos_r)}_below_min_{min_oos_sessions}",
            "folds": fold_audits,
        }

    oos_r = np.asarray(stitched_oos_r, dtype=float)
    oos_m = np.asarray(stitched_oos_m, dtype=float)
    trials = max(int(total_trials or len(candidate_returns)), 1)

    hac = hac_newey_west_tstat(oos_r)
    dsr = deflated_sharpe_ratio(oos_r, n_trials=trials)

    eq = np.cumprod(1.0 + oos_r)
    peak = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
    max_dd = float((eq / peak - 1.0).min())

    down_mask = oos_m <= -0.0025
    down_n = int(down_mask.sum())
    down_pos = float(np.mean(oos_r[down_mask] > 0.0)) if down_n >= 3 else None
    down_exc = float(np.mean(oos_r[down_mask] - oos_m[down_mask])) if down_n >= 3 else None
    fold_pass_rate = float(np.mean([f["passed"] for f in fold_audits])) if fold_audits else 0.0

    # Unrounded p-value for downstream FDR
    p_val = hac.get("p_value_hac") if hac.get("status") == "OK" else None

    result = {
        "status": "OK",
        "evaluation_scope": "NESTED_PURGED_NON_OVERLAPPING_OOS",
        "data_scope": "CURRENT_UNIVERSE_BACKTEST",
        "zero_leakage_verified": True,
        "folds_tested": len(fold_audits),
        "fold_pass_rate": round(fold_pass_rate, 3),
        "oos_sessions": len(oos_r),
        "oos_dates": stitched_dates,
        "daily_oos_returns": [round(float(x), 6) for x in oos_r],
        "daily_market_returns": [round(float(x), 6) for x in oos_m],
        "oos_mean_net": round(float(oos_r.mean()), 6),
        "oos_total_net": round(float(eq[-1] - 1.0), 6),
        "oos_max_drawdown": round(max_dd, 6),
        "oos_hit_rate": round(float(np.mean(oos_r > 0.0)), 4),
        "down_sessions": down_n,
        "down_positive_rate": round(down_pos, 4) if down_pos is not None else None,
        "down_excess": round(down_exc, 6) if down_exc is not None else None,
        "hac": hac,
        "p_value": p_val,
        "dsr": dsr.get("dsr") if dsr.get("status") == "OK" else None,
        "dsr_variance_source": dsr.get("variance_source"),
        "total_trials": trials,
        "folds": fold_audits,
    }
    result["score_v84"] = score_strategy_v84(result)
    return result


def evaluate_combo_walk_forward_v83(
    combo_indicators: Sequence[str],
    session_returns: Sequence[float],
    market_returns: Sequence[float],
    total_trials: int = 83253,
    train_size: int = 25,
    test_size: int = 15,
    purge: int = 1,
    min_folds: int = 2,
    min_oos_sessions: int = 20,
    already_net: bool = True,
    round_trip_cost_bps: float = PRODUCTION.round_trip_bps,
) -> dict[str, Any]:
    """Single-strategy non-overlapping purged walk-forward evaluator (backward-compatible)."""
    r = np.asarray(list(session_returns), dtype=float)
    m = np.asarray(list(market_returns), dtype=float)
    n = min(len(r), len(m))
    if n < train_size + purge + test_size:
        return {"indicators": list(combo_indicators), "status": "INSUFFICIENT_DATA", "n_sessions": int(n)}
    valid_mask = np.isfinite(r[:n]) & np.isfinite(m[:n])
    r_v, m_v = r[:n][valid_mask], m[:n][valid_mask]
    if not already_net:
        # Gross observations represent executed trades, including a flat exit.
        r_v = net_return(1., 1. + r_v, round_trip_cost_bps / 20000.)
    folds = build_purged_folds(len(r_v), train_size=train_size, test_size=test_size, purge=purge, step=test_size)
    if len(folds) < min_folds:
        return {"indicators": list(combo_indicators), "status": "INSUFFICIENT_DATA", "folds_tested": len(folds)}

    seen: set[int] = set()
    oos_idx: list[int] = []
    fold_results: list[dict[str, Any]] = []
    for f in folds:
        te_idx = [i for i in range(f["test_start"], f["test_end"]) if i not in seen]
        if not te_idx:
            continue
        seen.update(te_idx)
        oos_idx.extend(te_idx)
        tr_m = float(r_v[f["train_start"]:f["train_end"]].mean())
        te_m = float(r_v[te_idx].mean())
        decay = (te_m / tr_m) if tr_m > 1e-6 else (1.0 if te_m > 0 else 0.0)
        fold_results.append({"passed": bool(tr_m > 0 and te_m > 0 and decay >= 0.35), "decay_ratio": round(float(decay), 4)})

    if len(oos_idx) < min_oos_sessions:
        return {"indicators": list(combo_indicators), "status": "INSUFFICIENT_DATA", "oos_sessions": len(oos_idx)}

    oos_r = r_v[sorted(oos_idx)]
    oos_m = m_v[sorted(oos_idx)]
    hac = hac_newey_west_tstat(oos_r)
    if hac.get("status") == "INVALID_DATA":
        return {"indicators": list(combo_indicators), "status": "INVALID_DATA", "reason": hac.get("reason")}
    dsr_res = deflated_sharpe_ratio(oos_r, n_trials=max(1, int(total_trials)))
    eq = np.cumprod(1.0 + oos_r)
    peak = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
    max_dd = float((eq / peak - 1.0).min())

    down_mask = oos_m <= -0.0025
    down_n = int(down_mask.sum())
    down_pos = float(np.mean(oos_r[down_mask] > 0.0)) if down_n >= 3 else None
    down_exc = float(np.mean(oos_r[down_mask] - oos_m[down_mask])) if down_n >= 3 else None
    reg_stats: dict[str, dict[str, Any]] = {}
    for label, mask in (("DOWN", oos_m <= -0.0025), ("FLAT", (oos_m > -0.0025) & (oos_m < 0.0025)), ("UP", oos_m >= 0.0025)):
        sr, sm = oos_r[mask], oos_m[mask]
        reg_stats[label] = {
            "n": int(len(sr)),
            "mean_net": round(float(sr.mean()), 6) if len(sr) >= 3 else None,
            "mean_excess": round(float((sr - sm).mean()), 6) if len(sr) >= 3 else None,
            "hit_rate": round(float((sr > 0).mean()), 4) if len(sr) >= 3 else None,
        }

    p_val = hac.get("p_value_hac") if hac.get("status") == "OK" else None
    out = {
        "indicators": list(combo_indicators),
        "families": sorted(family_vector(combo_indicators)),
        "status": "OK",
        "evaluation_scope": "STRICT_NON_OVERLAPPING_OOS_ONLY",
        "oos_sessions": int(len(oos_r)),
        "oos_mean_net": round(float(oos_r.mean()), 6),
        "oos_total_net": round(float(eq[-1] - 1.0), 6),
        "oos_max_drawdown": round(max_dd, 6),
        "oos_hit_rate": round(float((oos_r > 0).mean()), 4),
        "down_positive_rate": round(down_pos, 4) if down_pos is not None else None,
        "down_excess": round(down_exc, 6) if down_exc is not None else None,
        "p_value": p_val,
        "p_value_method": "HAC_NEWEY_WEST_OOS_ONLY",
        "dsr": dsr_res.get("dsr") if dsr_res.get("status") == "OK" else None,
        "dsr_variance_source": dsr_res.get("variance_source"),
        "folds_tested": len(fold_results),
        "folds_passed": sum(1 for x in fold_results if x["passed"]),
        "fold_pass_rate": round(float(np.mean([x["passed"] for x in fold_results])), 3),
        "regimes": reg_stats,
        "daily_oos_returns": [round(float(x), 6) for x in oos_r],
    }
    out["score_v84"] = score_strategy_v84(out)
    out["quality_score"] = out["score_v84"]
    return out


def build_combo_leaderboard_v84(
    combo_records: list[dict[str, Any]],
    total_trials: int,
    fdr_alpha: float = 0.05,
    top_n: int = 10,
) -> dict[str, Any]:
    """Separates research_leaders from statistically_supported_leaders using BH + BY FDR."""
    valid = [
        r for r in combo_records
        if r.get("status") == "OK" and isinstance(r.get("p_value"), (int, float)) and 0.0 <= float(r["p_value"]) <= 1.0
    ]
    if not valid:
        return {
            "version": "combo-leaderboard-v8.4",
            "status": "INSUFFICIENT_DATA",
            "production_changed": False,
            "total_trials": int(total_trials),
            "research_leaders": [],
            "statistically_supported_leaders": [],
            "bh_survivors": 0,
            "by_survivors": 0,
        }

    p_vals = [float(r["p_value"]) for r in valid]
    m = max(int(total_trials), len(valid))
    bh = benjamini_hochberg_fdr(p_vals, alpha=fdr_alpha, total_hypotheses=m)
    by = benjamini_yekutieli_fdr(p_vals, alpha=fdr_alpha, total_hypotheses=m)

    enriched: list[dict[str, Any]] = []
    for i, rec in enumerate(valid):
        item = dict(rec)
        item["bh_adjusted_p"] = bh["adjusted_p"][i] if bh.get("status") == "OK" else None
        item["bh_significant"] = bool(bh["rejected"][i]) if bh.get("status") == "OK" else False
        item["by_adjusted_p"] = by["adjusted_p"][i] if by.get("status") == "OK" else None
        item["by_significant"] = bool(by["rejected"][i]) if by.get("status") == "OK" else False
        item["consensus_significant"] = bool(item["bh_significant"] and item["by_significant"])
        item["support_method"] = (
            "BH_AND_BY_FDR" if item["consensus_significant"]
            else ("BH_ONLY_NOT_BY" if item["bh_significant"] else "NONE")
        )
        enriched.append(item)

    enriched.sort(key=lambda x: -float(x.get("score_v84", x.get("quality_score", 0.0))))
    bh_sup = [x for x in enriched if x["bh_significant"]]
    by_sup = [x for x in enriched if x["by_significant"]]
    consensus_sup = [x for x in enriched if x["consensus_significant"]]

    return {
        "version": "combo-leaderboard-v8.5",
        "status": "EXPLORATORY",
        "production_changed": False,
        "total_trials": m,
        "evaluated_count": len(enriched),
        "bh_survivors": len(bh_sup),
        "by_survivors": len(by_sup),
        "consensus_survivors": len(consensus_sup),
        "support_rule": "CONSENSUS_BH_AND_BY_FDR",
        "research_leaders": enriched[:top_n],
        "statistically_supported_leaders": consensus_sup[:top_n],
        "bh_only_leaders": [x for x in bh_sup if not x["by_significant"]][:top_n],
        "note": "V8.5: İstatistiksel destekli liderler için hem BH hem BY FDR konsensüsü raporlanır. Yalnızca OOS verisi kullanılmıştır.",
    }


def run_adaptive_research_cycle(
    registry: ExperimentRegistry,
    seed_leaders: list[dict[str, Any]],
    evaluator_fn: Callable[[list[str], str], dict[str, Any]],
    data_version: str,
    max_new_experiments: int = 12,
    decision_rules: Sequence[str] = ("AND", "MAJORITY"),
) -> dict[str, Any]:
    """Real Adaptive Research Loop: reads memory, proposes cross-family 2/3/4-indicator rules,
    deduplicates against persistent registry, ACTUALLY evaluates them, and persists results.
    """
    pool = sorted({ind for c in seed_leaders[:10] for ind in c.get("indicators", [])})
    tested_new = 0
    skipped_duplicates = 0
    recorded_ids: list[str] = []

    candidates_to_try: list[tuple[list[str], str]] = []
    # Balanced sampling across sizes 2, 3, 4 (preventing pairs from starving triples/quads!)
    per_size = max(1, max_new_experiments // 3)
    for r_len in (2, 3, 4):
        if len(pool) < r_len:
            continue
        added_this_size = 0
        for comb in itertools.combinations(pool, r_len):
            if len(family_vector(comb)) < 2:
                continue
            for rule_mode in decision_rules:
                candidates_to_try.append((list(comb), rule_mode))
                added_this_size += 1
                if added_this_size >= per_size:
                    break
            if added_this_size >= per_size:
                break

    for inds, rule_mode in candidates_to_try:
        if tested_new >= max_new_experiments:
            break
        spec = {
            "indicators": inds,
            "decision_rule": rule_mode,
            "data_version": data_version,
            "holding_period": 1,
            "cost_bps": PRODUCTION.round_trip_bps,
        }
        exp_id = make_experiment_id(spec)
        if registry.exists(exp_id):
            skipped_duplicates += 1
            continue
        eval_res = evaluator_fn(inds, rule_mode)
        registry.record({
            **spec,
            "experiment_id": exp_id,
            "families": sorted(family_vector(inds)),
            "generation_method": "ADAPTIVE_CROSS_FAMILY",
            "net_return": eval_res.get("oos_mean_net"),
            "excess_return": eval_res.get("down_excess"),
            "hit_rate": eval_res.get("oos_hit_rate"),
            "max_drawdown": eval_res.get("oos_max_drawdown"),
            "dsr": eval_res.get("dsr"),
            "p_value": eval_res.get("p_value"),
            "status": eval_res.get("status", "EXPLORATORY"),
            "failure_reason": eval_res.get("reason"),
            "train_dates": eval_res.get("train_dates", []),
            "oos_dates": eval_res.get("oos_dates", []),
        })
        recorded_ids.append(exp_id)
        tested_new += 1

    return {
        "status": "OK",
        "tested_new": tested_new,
        "skipped_duplicates": skipped_duplicates,
        "recorded_ids": recorded_ids,
        "registry_summary": registry.get_summary_counts(),
    }


def build_combo_leaderboard_v83(
    combo_records: list[dict[str, Any]],
    total_trials: int = 83253,
    fdr_alpha: float = 0.05,
    top_n: int = 10,
    max_jaccard: float = 0.55,
    max_return_corr: float = 0.80,
) -> dict[str, Any]:
    """Backward-compatible wrapper delegating to V8.4 leaderboard."""
    res = build_combo_leaderboard_v84(combo_records, total_trials=total_trials, fdr_alpha=fdr_alpha, top_n=top_n)
    res["diverse_leaders"] = res.get("research_leaders", [])
    res["fdr_survivors"] = res.get("bh_survivors", 0)
    return res


_FUNCTIONAL_GROUPS = {
    "SMA": "MA_TREND", "EMA": "MA_TREND", "WMA": "MA_TREND", "HMA": "MA_TREND", "DEMA": "MA_TREND", "TEMA": "MA_TREND",
    "RSI": "OSC_MOM", "STOCH": "OSC_MOM", "CCI": "OSC_MOM", "WILLR": "OSC_MOM", "MFI": "OSC_MOM",
    "MACD": "TREND_MOM", "PPO": "TREND_MOM", "TRIX": "TREND_MOM",
    "ADX": "TREND_STRENGTH", "AROON": "TREND_STRENGTH", "SUPERTREND": "TREND_BAND", "ICHIMOKU": "TREND_CLOUD",
    "OBV": "VOLUME_FLOW", "CMF": "VOLUME_FLOW", "VWAP": "VOLUME_FLOW", "AD": "VOLUME_FLOW",
    "ATR": "VOLATILITY", "BB": "VOLATILITY", "KC": "VOLATILITY", "DONCHIAN": "VOLATILITY",
}


def _functional_group(name: str) -> str:
    up = str(name).upper()
    for token, grp in _FUNCTIONAL_GROUPS.items():
        if token in up:
            return grp
    return f"OTHER_{up.split()[0]}"


def functional_similarity_score(a: Sequence[str], b: Sequence[str]) -> float:
    """Computes mathematical/functional overlap between two indicator combinations
    even when names differ (e.g. SMA 20 vs EMA 20 share MA_TREND)."""
    ga = {_functional_group(x) for x in a}
    gb = {_functional_group(x) for x in b}
    if not ga and not gb:
        return 0.0
    return float(len(ga & gb)) / float(len(ga | gb))


def evolutionary_combo_search(
    registry: ExperimentRegistry,
    indicator_pool: Sequence[str],
    evaluator_fn: Callable[[list[str], str], dict[str, Any]],
    data_version: str,
    target_sizes: Sequence[int] = (3, 4, 5, 6),
    population_size: int = 16,
    generations: int = 3,
    mutation_rate: float = 0.35,
    decision_rule: str = "MAJORITY",
    seed: int = 42,
) -> dict[str, Any]:
    """Genetic/evolutionary search across 3-6 indicator combinations.
    Deduplicates via ExperimentRegistry, actually evaluates candidates, and persists results."""
    import random
    pool = sorted(set(str(x) for x in indicator_pool))
    if len(pool) < min(target_sizes):
        return {"status": "INSUFFICIENT_DATA", "tested_new": 0, "best": None}

    rng = random.Random(seed)
    population: list[list[str]] = []
    for _ in range(population_size):
        k = min(rng.choice(list(target_sizes)), len(pool))
        population.append(sorted(rng.sample(pool, k)))

    tested_new = 0
    skipped_dups = 0
    best_rec: dict[str, Any] | None = None
    best_score = -1e18

    for gen in range(int(generations)):
        scored_pop: list[tuple[float, list[str]]] = []
        for inds in population:
            from experiment_registry_v84 import make_experiment_id
            exp_id = make_experiment_id({
                "indicators": inds,
                "decision_rule": decision_rule,
                "data_version": data_version,
            })
            if registry.exists(exp_id):
                skipped_dups += 1
                continue
            res = evaluator_fn(inds, decision_rule)
            sc = float(res.get("score_v84", res.get("oos_mean_net", -999.0)) or -999.0)
            registry.record({
                "experiment_id": exp_id,
                "indicators": inds,
                "families": sorted({_functional_group(x) for x in inds}),
                "decision_rule": decision_rule,
                "data_version": data_version,
                "generation_method": f"EVOLUTIONARY_GEN_{gen}",
                "net_return": res.get("oos_mean_net"),
                "excess_return": res.get("down_excess"),
                "hit_rate": res.get("oos_hit_rate"),
                "max_drawdown": res.get("oos_max_drawdown"),
                "dsr": res.get("dsr"),
                "p_value": res.get("p_value"),
                "status": res.get("status", "EXPLORATORY"),
                "failure_reason": res.get("reason"),
            })
            tested_new += 1
            scored_pop.append((sc, inds))
            if sc > best_score:
                best_score = sc
                best_rec = {"experiment_id": exp_id, "indicators": inds, "score": sc, "generation": gen, "result": res}

        if len(scored_pop) < 2:
            break
        scored_pop.sort(key=lambda x: -x[0])
        elites = [x[1] for x in scored_pop[: max(2, len(scored_pop) // 2)]]
        next_pop: list[list[str]] = list(elites[:2])
        while len(next_pop) < population_size:
            p1, p2 = rng.sample(elites, 2)
            merged = sorted(set(p1) | set(p2))
            k = min(rng.choice(list(target_sizes)), len(pool))
            child = sorted(rng.sample(merged, min(k, len(merged))))
            while len(child) < k:
                cand = rng.choice(pool)
                if cand not in child:
                    child.append(cand)
            child.sort()
            if rng.random() < mutation_rate and len(child) >= 1:
                drop_idx = rng.randrange(len(child))
                repl_choices = [x for x in pool if x not in child]
                if repl_choices:
                    child[drop_idx] = rng.choice(repl_choices)
                    child.sort()
            next_pop.append(child)
        population = next_pop

    return {
        "status": "OK",
        "tested_new": tested_new,
        "skipped_duplicates": skipped_dups,
        "generations_run": int(generations),
        "best": best_rec,
        "registry_summary": registry.get_summary_counts(),
    }


def successive_halving_search(
    candidates: Sequence[Any],
    eval_stage_fn: Callable[[Any, int], float],
    budgets: Sequence[int] = (20, 40, 80),
    halving_factor: int = 2,
) -> dict[str, Any]:
    """Multi-fidelity successive halving to save free-tier compute by pruning weak candidates early."""
    active = list(candidates)
    history: list[dict[str, Any]] = []
    for stage_idx, budget in enumerate(budgets):
        if not active:
            break
        scored = [(float(eval_stage_fn(c, int(budget))), c) for c in active]
        scored.sort(key=lambda x: -x[0])
        keep_n = max(1, len(scored) // max(2, int(halving_factor))) if stage_idx < len(budgets) - 1 else len(scored)
        history.append({"stage": stage_idx, "budget": int(budget), "evaluated": len(scored), "kept": keep_n})
        active = [c for _, c in scored[:keep_n]]
    return {"status": "OK", "survivors": active, "stages": history}
