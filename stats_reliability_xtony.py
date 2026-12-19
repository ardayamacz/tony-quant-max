"""XTONY Statistical Reliability & Overfitting Guardrails (V8.4).
Implements:
  - Bootstrap, Block Bootstrap, Moving Block Bootstrap, and Stationary Bootstrap CI
  - Politis-Romano (1994) Stationary Bootstrap White's Reality Check (finite-sample adjusted)
  - HAC / Newey-West standard error & effective sample size
  - Monte Carlo drawdown permutation
  - PSR & DSR (explicitly marking approximate vs empirical trial variance)
  - PBO (skips invalid IS->OOS pairs, proper tie handling)
  - Benjamini-Hochberg, Benjamini-Yekutieli, and Holm-Bonferroni (strict p-value validation)
  - Finite JSON check helper
Pure numpy/scipy/pandas.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy import stats


def _clean_returns(returns: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(list(returns), dtype=float)
    return arr[np.isfinite(arr)]


def _validate_p_values(p_values: Sequence[float]) -> np.ndarray | None:
    arr = np.asarray(list(p_values), dtype=float)
    if len(arr) == 0 or not np.isfinite(arr).all():
        return None
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        return None
    return arr


def assert_json_finite(obj: Any) -> bool:
    """Recursively verifies no NaN or Infinity exists inside JSON-bound objects."""
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(assert_json_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(assert_json_finite(v) for v in obj)
    return True


def hac_newey_west_tstat(
    returns: Sequence[float] | np.ndarray,
    max_lag: int | None = None,
) -> dict[str, Any]:
    """Newey-West HAC standard error, lag-1 autocorrelation, effective N, and one-sided p-value."""
    r = _clean_returns(returns)
    n = len(r)
    if n < 20:
        return {"status": "INSUFFICIENT_DATA", "n": n}
    sd = float(r.std(ddof=1))
    if sd <= 1e-12:
        return {"status": "INVALID_DATA", "reason": "zero_variance", "n": n}

    mean_r = float(r.mean())
    e = r - mean_r
    lag = max_lag if (max_lag is not None and max_lag >= 0) else max(1, int(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0)))))
    lag = min(lag, n - 2)

    gamma0 = float(np.dot(e, e) / n)
    var_hac = gamma0
    for k in range(1, lag + 1):
        w = 1.0 - k / (lag + 1.0)
        gamma_k = float(np.dot(e[k:], e[:-k]) / n)
        var_hac += 2.0 * w * gamma_k

    # Guard against negative finite-sample HAC variance
    var_hac = max(var_hac, gamma0 * 1e-4)
    se_hac = math.sqrt(var_hac / n)
    t_hac = mean_r / se_hac
    p_hac = float(stats.t.sf(t_hac, df=n - 1))

    # Lag-1 autocorrelation & effective sample size
    rho1 = float(np.dot(e[1:], e[:-1]) / np.dot(e, e)) if np.dot(e, e) > 0 else 0.0
    rho1_clipped = max(min(rho1, 0.99), -0.99)
    n_eff = float(n * (1.0 - rho1_clipped) / (1.0 + rho1_clipped))

    return {
        "status": "OK",
        "n": n,
        "n_eff": round(max(1.0, min(float(n), n_eff)), 2),
        "lag1_autocorr": round(rho1, 4),
        "hac_lag": int(lag),
        "mean": mean_r,
        "se_hac": se_hac,
        "t_stat_hac": round(t_hac, 4),
        "p_value_hac": p_hac,  # Unrounded for downstream FDR
    }


def bootstrap_ci(
    returns: Sequence[float] | np.ndarray,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    r = _clean_returns(returns)
    if len(r) < 15:
        return {"status": "INSUFFICIENT_DATA", "n": len(r)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(r), size=(n_boot, len(r)))
    means = r[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return {
        "status": "OK",
        "n": len(r),
        "mean": float(r.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "prob_positive": float((means > 0).mean()),
    }


def block_bootstrap_ci(
    returns: Sequence[float] | np.ndarray,
    block_size: int = 5,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    r = _clean_returns(returns)
    if len(r) < max(20, block_size * 3):
        return {"status": "INSUFFICIENT_DATA", "n": len(r)}
    rng = np.random.default_rng(seed)
    n = len(r)
    n_blocks = int(math.ceil(n / block_size))
    max_start = n - block_size
    means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        sample = np.concatenate([r[s : s + block_size] for s in starts])[:n]
        means[b] = sample.mean()
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return {
        "status": "OK",
        "method": "MOVING_BLOCK_BOOTSTRAP",
        "n": n,
        "block_size": block_size,
        "mean": float(r.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "prob_positive": float((means > 0).mean()),
    }


def moving_block_bootstrap_ci(
    returns: Sequence[float] | np.ndarray,
    block_size: int = 5,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    return block_bootstrap_ci(returns, block_size=block_size, n_boot=n_boot, ci=ci, seed=seed)


def stationary_bootstrap_indices(n: int, avg_block_len: int, rng: np.random.Generator) -> np.ndarray:
    """Politis & Romano (1994) stationary bootstrap index generator with geometric block lengths."""
    q = 1.0 / max(int(avg_block_len), 1)
    idx = np.empty(n, dtype=int)
    idx[0] = int(rng.integers(0, n))
    for t in range(1, n):
        if rng.random() < q:
            idx[t] = int(rng.integers(0, n))
        else:
            idx[t] = (idx[t - 1] + 1) % n
    return idx


def stationary_bootstrap_ci(
    returns: Sequence[float] | np.ndarray,
    avg_block_len: int = 5,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    r = _clean_returns(returns)
    if len(r) < 20:
        return {"status": "INSUFFICIENT_DATA", "n": len(r)}
    rng = np.random.default_rng(seed)
    n = len(r)
    means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = stationary_bootstrap_indices(n, avg_block_len, rng)
        means[b] = r[idx].mean()
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return {
        "status": "OK",
        "method": "STATIONARY_BLOCK_BOOTSTRAP",
        "n": n,
        "avg_block_len": int(avg_block_len),
        "mean": float(r.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "prob_positive": float((means > 0).mean()),
    }


def monte_carlo_drawdown_profile(
    returns: Sequence[float] | np.ndarray,
    n_sim: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    r = _clean_returns(returns)
    if len(r) < 20:
        return {"status": "INSUFFICIENT_DATA", "n": len(r)}
    rng = np.random.default_rng(seed)
    max_dds = np.empty(n_sim, dtype=float)
    final_rets = np.empty(n_sim, dtype=float)
    for i in range(n_sim):
        perm = rng.permutation(r)
        eq = np.cumprod(1.0 + perm)
        peak = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
        dd = eq / peak - 1.0
        max_dds[i] = float(dd.min())
        final_rets[i] = float(eq[-1] - 1.0)
    return {
        "status": "OK",
        "method": "RETURN_PERMUTATION",
        "n": len(r),
        "median_max_dd": float(np.median(max_dds)),
        "p95_worst_dd": float(np.quantile(max_dds, 0.05)),
        "median_total_return": float(np.median(final_rets)),
    }


def probabilistic_sharpe_ratio(
    returns: Sequence[float] | np.ndarray,
    benchmark_sr: float = 0.0,
    periods_per_year: int = 252,
) -> dict[str, Any]:
    """Bailey & Lopez de Prado Probabilistic Sharpe Ratio (PSR)."""
    r = _clean_returns(returns)
    if len(r) < 20:
        return {"status": "INSUFFICIENT_DATA", "n": len(r)}
    sd = float(r.std(ddof=1))
    if sd <= 1e-12:
        return {"status": "INVALID_DATA", "n": len(r), "reason": "zero_variance"}
    sr_bar = float(r.mean() / sd)
    sr_ann = sr_bar * math.sqrt(periods_per_year)
    skew = float(stats.skew(r, bias=False)) if len(r) >= 3 else 0.0
    kurt = float(stats.kurtosis(r, fisher=False, bias=False)) if len(r) >= 4 else 3.0
    denom_sq = max(1.0 - skew * sr_bar + ((kurt - 1.0) / 4.0) * (sr_bar ** 2), 1e-9)
    z = (sr_bar - benchmark_sr / math.sqrt(periods_per_year)) * math.sqrt(len(r) - 1) / math.sqrt(denom_sq)
    psr = float(stats.norm.cdf(z))
    return {
        "status": "OK",
        "n": len(r),
        "sharpe_ann": round(sr_ann, 4),
        "psr": round(psr, 6),
        "skew": round(skew, 3),
        "kurtosis": round(kurt, 3),
    }


def deflated_sharpe_ratio(
    returns: Sequence[float] | np.ndarray,
    n_trials: int = 1,
    variance_of_trials: float | None = None,
    periods_per_year: int = 252,
    variance_scale: str = "per_period",
) -> dict[str, Any]:
    """Bailey & Lopez de Prado Deflated Sharpe Ratio (DSR) correcting for multiple testing.
    Explicitly labels variance_source as EMPIRICAL_TRIALS vs APPROXIMATE_1_OVER_N.
    """
    r = _clean_returns(returns)
    if len(r) < 20:
        return {"status": "INSUFFICIENT_DATA", "n": len(r)}
    base = probabilistic_sharpe_ratio(r, benchmark_sr=0.0, periods_per_year=periods_per_year)
    if base.get("status") != "OK":
        return base

    trials = max(int(n_trials), 1)
    if trials == 1:
        return {**base, "n_trials": 1, "sr_threshold_ann": 0.0, "dsr": base["psr"], "variance_source": "SINGLE_TRIAL"}

    emc = 0.5772156649
    z1 = stats.norm.ppf(1.0 - 1.0 / trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (trials * math.e))
    if variance_of_trials is not None and math.isfinite(variance_of_trials) and variance_of_trials > 0:
        scale_key = str(variance_scale).strip().lower()
        if scale_key in ("annualized", "ann", "annual"):
            sr_var = float(variance_of_trials) / float(max(periods_per_year, 1))
            var_source = "EMPIRICAL_TRIALS_ANN_CONVERTED"
        else:
            sr_var = float(variance_of_trials)
            var_source = "EMPIRICAL_TRIALS_PER_PERIOD"
    else:
        sr_var = 1.0 / max(len(r), 1)
        var_source = "APPROXIMATE_1_OVER_N"
    sr0_bar = math.sqrt(sr_var) * ((1.0 - emc) * z1 + emc * z2)
    sr0_ann = sr0_bar * math.sqrt(periods_per_year)
    dsr_res = probabilistic_sharpe_ratio(r, benchmark_sr=sr0_ann, periods_per_year=periods_per_year)
    return {
        "status": "OK",
        "n": len(r),
        "n_trials": trials,
        "sharpe_ann": base["sharpe_ann"],
        "sr_threshold_ann": round(sr0_ann, 4),
        "dsr": dsr_res["psr"],
        "variance_source": var_source,
    }


def probability_of_backtest_overfitting(
    returns_matrix: np.ndarray,
    n_splits: int = 8,
) -> dict[str, Any]:
    """CSCV-based Probability of Backtest Overfitting (PBO) with missing-value skipping & tie handling."""
    mat = np.asarray(returns_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] < 40 or mat.shape[1] < 3:
        return {"status": "INSUFFICIENT_DATA", "shape": list(mat.shape) if mat.ndim == 2 else []}
    t_len, n_strat = mat.shape
    splits = min(n_splits, max(4, t_len // 10))
    if splits % 2 == 1:
        splits -= 1
    if splits < 4:
        return {"status": "INSUFFICIENT_DATA", "shape": [t_len, n_strat]}

    blocks = np.array_split(mat, splits, axis=0)
    half = splits // 2
    from itertools import combinations

    logits: list[float] = []
    skipped = 0
    for train_idx in combinations(range(splits), half):
        test_idx = [i for i in range(splits) if i not in train_idx]
        is_data = np.vstack([blocks[i] for i in train_idx])
        oos_data = np.vstack([blocks[i] for i in test_idx])

        is_std = np.nanstd(is_data, axis=0)
        oos_std = np.nanstd(oos_data, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            is_sr = np.where(is_std > 1e-12, np.nanmean(is_data, axis=0) / is_std, np.nan)
            oos_sr = np.where(oos_std > 1e-12, np.nanmean(oos_data, axis=0) / oos_std, np.nan)
        if not np.isfinite(is_sr).any() or not np.isfinite(oos_sr).any():
            skipped += 1
            continue
        best_is = int(np.nanargmax(is_sr))
        if not math.isfinite(oos_sr[best_is]):
            skipped += 1
            continue
        valid_oos = oos_sr[np.isfinite(oos_sr)]
        if len(valid_oos) < 2:
            skipped += 1
            continue
        # Proper mid-rank tie handling
        less = float(np.sum(valid_oos < oos_sr[best_is]))
        eq = float(np.sum(valid_oos == oos_sr[best_is]))
        rank_oos = (less + 0.5 * eq) / float(len(valid_oos))
        w_c = min(max(rank_oos, 1e-4), 1.0 - 1e-4)
        logits.append(math.log(w_c / (1.0 - w_c)))

    if len(logits) < 3:
        return {"status": "INSUFFICIENT_DATA", "shape": [t_len, n_strat], "skipped_splits": skipped}
    pbo = float(np.mean(np.array(logits) < 0.0))
    return {
        "status": "OK",
        "pbo": round(pbo, 4),
        "n_combinations": len(logits),
        "skipped_splits": skipped,
        "n_strategies": n_strat,
    }


def benjamini_hochberg_fdr(
    p_values: Sequence[float],
    alpha: float = 0.05,
    total_hypotheses: int | None = None,
) -> dict[str, Any]:
    p = _validate_p_values(p_values)
    if p is None:
        return {"status": "INVALID_DATA", "reason": "invalid_p_values", "rejected": [], "adjusted_p": []}
    n = len(p)
    m = max(int(total_hypotheses), n) if total_hypotheses is not None else n
    order = np.argsort(p)
    sorted_p = p[order]
    adj = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, sorted_p[i] * m / (i + 1))
        adj[i] = val
        prev = val
    adj_orig = np.empty(n, dtype=float)
    adj_orig[order] = np.clip(adj, 0.0, 1.0)
    return {
        "status": "OK",
        "method": "BENJAMINI_HOCHBERG",
        "alpha": alpha,
        "total_hypotheses": m,
        "evaluated_count": n,
        "adjusted_p": [float(x) for x in adj_orig],
        "rejected": [bool(x <= alpha) for x in adj_orig],
        "significant_count": int(np.sum(adj_orig <= alpha)),
    }


def benjamini_yekutieli_fdr(
    p_values: Sequence[float],
    alpha: float = 0.05,
    total_hypotheses: int | None = None,
) -> dict[str, Any]:
    """Conservative Benjamini-Yekutieli FDR valid under arbitrary dependence."""
    p = _validate_p_values(p_values)
    if p is None:
        return {"status": "INVALID_DATA", "reason": "invalid_p_values", "rejected": [], "adjusted_p": []}
    n = len(p)
    m = max(int(total_hypotheses), n) if total_hypotheses is not None else n
    c_m = sum(1.0 / k for k in range(1, m + 1))
    order = np.argsort(p)
    sorted_p = p[order]
    adj = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, sorted_p[i] * m * c_m / (i + 1))
        adj[i] = val
        prev = val
    adj_orig = np.empty(n, dtype=float)
    adj_orig[order] = np.clip(adj, 0.0, 1.0)
    return {
        "status": "OK",
        "method": "BENJAMINI_YEKUTIELI",
        "alpha": alpha,
        "total_hypotheses": m,
        "evaluated_count": n,
        "c_m": round(c_m, 4),
        "adjusted_p": [float(x) for x in adj_orig],
        "rejected": [bool(x <= alpha) for x in adj_orig],
        "significant_count": int(np.sum(adj_orig <= alpha)),
    }


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> dict[str, Any]:
    p = _validate_p_values(p_values)
    if p is None:
        return {"status": "INVALID_DATA", "reason": "invalid_p_values", "rejected": [], "adjusted_p": []}
    m = len(p)
    order = np.argsort(p)
    sorted_p = p[order]
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for i in range(m):
        val = max(prev, min(1.0, sorted_p[i] * (m - i)))
        adj[i] = val
        prev = val
    adj_orig = np.empty(m, dtype=float)
    adj_orig[order] = adj
    return {
        "status": "OK",
        "alpha": alpha,
        "adjusted_p": [float(x) for x in adj_orig],
        "rejected": [bool(x <= alpha) for x in adj_orig],
        "significant_count": int(np.sum(adj_orig <= alpha)),
    }


def whites_reality_check_stationary(
    excess_returns_matrix: np.ndarray,
    n_boot: int = 500,
    avg_block_len: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """White's Reality Check using Politis & Romano (1994) stationary bootstrap
    with finite-sample p-value adjustment (count + 1) / (n_boot + 1).
    """
    mat = np.asarray(excess_returns_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] < 25 or mat.shape[1] < 1:
        return {"status": "INSUFFICIENT_DATA"}
    # Drop completely missing strategy columns
    valid_cols = np.any(np.isfinite(mat), axis=0)
    if not valid_cols.any():
        return {"status": "INVALID_DATA", "reason": "all_columns_nan"}
    mat = mat[:, valid_cols]
    n = mat.shape[0]
    block_len = avg_block_len if (avg_block_len is not None and avg_block_len >= 1) else max(5, int(round(n ** (1.0 / 3.0))))
    obs_means = np.nanmean(mat, axis=0)
    if not np.isfinite(obs_means).any():
        return {"status": "INVALID_DATA", "reason": "nan_obs_means"}
    t_stat = float(np.nanmax(obs_means) * math.sqrt(n))
    centered = mat - obs_means[None, :]
    rng = np.random.default_rng(seed)
    boot_exceed = 0
    valid_boot = 0
    for _ in range(n_boot):
        idx = stationary_bootstrap_indices(n, block_len, rng)
        sample = centered[idx]
        if not np.any(np.isfinite(sample)):
            continue
        b_means = np.nanmean(sample, axis=0)
        if not np.isfinite(b_means).any():
            continue
        valid_boot += 1
        if float(np.nanmax(b_means) * math.sqrt(n)) >= t_stat:
            boot_exceed += 1
    if valid_boot < 20:
        return {"status": "INSUFFICIENT_DATA", "reason": "too_few_valid_bootstrap_samples"}
    # Finite-sample Phipson-Smyth adjustment
    p_val = float((boot_exceed + 1) / (valid_boot + 1))
    return {
        "status": "OK",
        "method": "POLITIS_ROMANO_STATIONARY_BOOTSTRAP",
        "avg_block_len": int(block_len),
        "n_obs": int(n),
        "n_models": int(mat.shape[1]),
        "valid_boot": valid_boot,
        "max_mean_excess": float(np.nanmax(obs_means)),
        "p_value": p_val,
        "passes_05": bool(p_val <= 0.05),
    }


def whites_reality_check_approx(
    excess_returns_matrix: np.ndarray,
    n_boot: int = 500,
    avg_block_len: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    return whites_reality_check_stationary(excess_returns_matrix, n_boot=n_boot, avg_block_len=avg_block_len, seed=seed)


def parameter_neighborhood_stability(scores: Sequence[float]) -> dict[str, Any]:
    arr = _clean_returns(scores)
    if len(arr) < 3:
        return {"status": "INSUFFICIENT_DATA", "n": len(arr)}
    peak = float(np.max(arr))
    pos_frac = float(np.mean(arr > 0))
    near_peak_frac = float(np.mean(arr >= 0.75 * peak)) if peak > 0 else 0.0
    return {
        "status": "OK",
        "n": len(arr),
        "peak": round(peak, 6),
        "median": round(float(np.median(arr)), 6),
        "positive_fraction": round(pos_frac, 3),
        "near_peak_fraction": round(near_peak_frac, 3),
        "stable": bool(pos_frac >= 0.6 and near_peak_frac >= 0.3),
    }


def audit_leakage_and_survivorship(
    has_delisted: bool = False,
    uses_future_bars: bool = False,
    uses_in_sample_selection: bool = False,
    universe_coverage_pct: float | None = None,
) -> dict[str, Any]:
    flags: list[str] = []
    if uses_future_bars:
        flags.append("LOOKAHEAD_BIAS")
    if uses_in_sample_selection:
        flags.append("IN_SAMPLE_SELECTION_LEAKAGE")
    if not has_delisted:
        flags.append("SURVIVORSHIP_RISK_NO_DELISTED")
    if universe_coverage_pct is not None and universe_coverage_pct < 90.0:
        flags.append("COVERAGE_BELOW_90_PCT")
    status = "BLOCKED" if (uses_future_bars or uses_in_sample_selection) else ("WARNING" if flags else "CLEAN")
    return {"status": status, "flags": flags}


def build_strategy_reliability_card(
    returns: Sequence[float] | np.ndarray,
    n_trials: int = 1,
    param_scores: Sequence[float] | None = None,
    has_delisted: bool = False,
    universe_coverage_pct: float | None = None,
    fdr_significant: bool = False,
    forward_validated: bool = False,
) -> dict[str, Any]:
    r = _clean_returns(returns)
    if len(r) < 20:
        return {
            "status": "INSUFFICIENT_DATA",
            "n_obs": len(r),
            "label": "Yetersiz Veri (<20 seans)",
            "audit": audit_leakage_and_survivorship(has_delisted=has_delisted, universe_coverage_pct=universe_coverage_pct),
        }

    hac = hac_newey_west_tstat(r)
    if hac.get("status") == "INVALID_DATA":
        return {"status": "INVALID_DATA", "n_obs": len(r), "label": "Geçersiz / Sıfır Varyanslı Seri"}

    boot = bootstrap_ci(r)
    block = stationary_bootstrap_ci(r)
    dsr = deflated_sharpe_ratio(r, n_trials=n_trials)
    mc = monte_carlo_drawdown_profile(r)
    neigh = parameter_neighborhood_stability(param_scores) if param_scores else {"status": "NOT_TESTED"}
    audit = audit_leakage_and_survivorship(has_delisted=has_delisted, universe_coverage_pct=universe_coverage_pct)

    dsr_val = float(dsr.get("dsr") or 0.0)
    ci_pos = (block.get("ci_low", -1.0) or -1.0) > 0
    if audit["status"] == "BLOCKED":
        verdict, label = "BLOCKED", "Sızıntı / Engel Tespit Edildi"
    elif forward_validated and len(r) >= 60 and fdr_significant:
        verdict, label = "FORWARD_VALIDATED", "İleri Dönem Doğrulandı"
    elif len(r) >= 60 and dsr_val >= 0.80 and ci_pos and fdr_significant:
        verdict, label = "STATISTICALLY_SUPPORTED", "İstatistiksel Olarak Desteklendi"
    elif len(r) >= 30 and dsr_val >= 0.50:
        verdict, label = "PRELIMINARY", "Ön Bulgular (Ek Gözlem Gerekli)"
    else:
        verdict, label = "FRAGILE", "Zayıf / Aşırı Uyum Riski"

    return {
        "status": verdict,
        "label": label,
        "n_obs": len(r),
        "hac": hac,
        "bootstrap_ci": boot,
        "stationary_bootstrap_ci": block,
        "dsr": dsr,
        "monte_carlo": mc,
        "neighborhood": neigh,
        "audit": audit,
    }


def hansen_spa_test(
    strategy_matrix: np.ndarray,
    benchmark_returns: Sequence[float] | np.ndarray | None = None,
    n_boot: int = 500,
    avg_block_len: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Hansen's Superior Predictive Ability (SPA) test using stationary bootstrap.
    Evaluates Studentized max t-statistic with consistent re-centering (Hansen 2005)
    and finite-sample Phipson-Smyth adjustment: (b + 1) / (B + 1).
    strategy_matrix shape: (T_observations, K_strategies).
    """
    mat = np.asarray(strategy_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] < 20 or mat.shape[1] < 1:
        return {"status": "INSUFFICIENT_DATA", "p_value_spa": None}

    if benchmark_returns is not None:
        b = np.asarray(list(benchmark_returns), dtype=float).reshape(-1, 1)
        if b.shape[0] != mat.shape[0]:
            return {"status": "INVALID_DATA", "reason": "benchmark_length_mismatch", "p_value_spa": None}
        diff = mat - b
    else:
        diff = mat.copy()

    # Drop columns that are completely NaN or zero-variance
    valid_cols = []
    for j in range(diff.shape[1]):
        col = diff[:, j]
        fin = col[np.isfinite(col)]
        if len(fin) >= 15 and float(np.std(fin, ddof=1)) > 1e-12:
            valid_cols.append(j)
    if not valid_cols:
        return {"status": "INVALID_DATA", "reason": "no_valid_non_constant_strategies", "p_value_spa": None}

    d = diff[:, valid_cols]
    # Keep only rows with all valid values for synchronized bootstrap
    row_ok = np.all(np.isfinite(d), axis=1)
    d = d[row_ok]
    t_len, k = d.shape
    if t_len < 15:
        return {"status": "INSUFFICIENT_DATA", "reason": "insufficient_common_rows", "p_value_spa": None}

    means = np.mean(d, axis=0)
    stds = np.std(d, axis=0, ddof=1)
    ses = stds / math.sqrt(t_len)
    t_obs = float(np.max(means / ses))
    best_col_idx = int(valid_cols[int(np.argmax(means / ses))])

    # Hansen's consistent recentering threshold: -sqrt(2 * log(log(T)))
    thresh = -math.sqrt(2.0 * max(math.log(max(math.log(max(t_len, 3)), 1.01)), 0.01))
    mu_c = np.where((means / ses) >= thresh, means, 0.0)
    centered = d - mu_c

    rng = np.random.default_rng(seed)
    exceed = 0
    valid_boots = 0
    for _ in range(int(n_boot)):
        idx = stationary_bootstrap_indices(t_len, max(1, int(avg_block_len)), rng)
        samp = centered[idx]
        s_std = np.std(samp, axis=0, ddof=1)
        if np.any(~np.isfinite(s_std)) or np.any(s_std <= 1e-12):
            continue
        t_boot = float(np.max(np.mean(samp, axis=0) / (s_std / math.sqrt(t_len))))
        if math.isfinite(t_boot):
            valid_boots += 1
            if t_boot >= t_obs:
                exceed += 1

    if valid_boots < 50:
        return {"status": "INSUFFICIENT_DATA", "reason": "too_few_valid_bootstrap_draws", "p_value_spa": None}

    p_spa = (exceed + 1.0) / (valid_boots + 1.0)
    return {
        "status": "OK",
        "method": "HANSEN_SPA_CONSISTENT_STATIONARY_BOOTSTRAP",
        "t_spa": round(t_obs, 4),
        "p_value_spa": float(p_spa),
        "best_strategy_index": best_col_idx,
        "valid_strategies": k,
        "common_observations": t_len,
        "valid_bootstrap_draws": valid_boots,
        "significant_05": bool(p_spa < 0.05),
    }


def regime_bootstrap_mc(
    returns: Sequence[float] | np.ndarray,
    market_returns: Sequence[float] | np.ndarray,
    n_sims: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Regime-aware Monte Carlo resampling preserving market UP/DOWN/FLAT regimes.
    Unlike pure return permutation, total compound return AND drawdown both vary.
    """
    r = np.asarray(list(returns), dtype=float)
    m = np.asarray(list(market_returns), dtype=float)
    ok = np.isfinite(r) & np.isfinite(m)
    r, m = r[ok], m[ok]
    if len(r) < 20:
        return {"status": "INSUFFICIENT_DATA"}

    regimes = np.where(m <= -0.0025, -1, np.where(m >= 0.0025, 1, 0))
    pools = {reg: r[regimes == reg] for reg in (-1, 0, 1) if np.sum(regimes == reg) > 0}

    rng = np.random.default_rng(seed)
    tot_rets = []
    max_dds = []
    for _ in range(int(n_sims)):
        sim = np.empty_like(r)
        for reg in (-1, 0, 1):
            mask = regimes == reg
            cnt = int(np.sum(mask))
            if cnt == 0:
                continue
            pool = pools.get(reg, r)
            sim[mask] = rng.choice(pool, size=cnt, replace=True)
        eq = np.cumprod(1.0 + sim)
        peak = np.maximum.accumulate(eq)
        dd = eq / peak - 1.0
        tot_rets.append(float(eq[-1] - 1.0))
        max_dds.append(float(np.min(dd)))

    return {
        "status": "OK",
        "method": "REGIME_AWARE_RESAMPLING_MC",
        "n_sims": int(n_sims),
        "n_obs": len(r),
        "total_return_p05": round(float(np.percentile(tot_rets, 5)), 6),
        "total_return_p50": round(float(np.percentile(tot_rets, 50)), 6),
        "total_return_p95": round(float(np.percentile(tot_rets, 95)), 6),
        "max_dd_p05": round(float(np.percentile(max_dds, 5)), 6),
        "max_dd_p50": round(float(np.percentile(max_dds, 50)), 6),
        "max_dd_p95": round(float(np.percentile(max_dds, 95)), 6),
    }
