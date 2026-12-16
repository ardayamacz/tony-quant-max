"""XTONY Statistical Reliability & Overfitting Guardrails.
Implements Bootstrap CI, Block Bootstrap, Monte Carlo drawdown, PSR, DSR, PBO,
Benjamini-Hochberg FDR, Holm-Bonferroni, White's Reality Check / SPA approximation,
and leakage/survivorship audits. Pure numpy/scipy/pandas.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy import stats


def _clean_returns(returns: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(list(returns), dtype=float)
    return arr[np.isfinite(arr)]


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
        "n": n,
        "block_size": block_size,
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
        return {"status": "INSUFFICIENT_DATA", "n": len(r), "reason": "zero_variance"}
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
        "psr": round(psr, 4),
        "skew": round(skew, 3),
        "kurtosis": round(kurt, 3),
    }


def deflated_sharpe_ratio(
    returns: Sequence[float] | np.ndarray,
    n_trials: int = 1,
    variance_of_trials: float | None = None,
    periods_per_year: int = 252,
) -> dict[str, Any]:
    """Bailey & Lopez de Prado Deflated Sharpe Ratio (DSR) correcting for multiple testing."""
    r = _clean_returns(returns)
    if len(r) < 20:
        return {"status": "INSUFFICIENT_DATA", "n": len(r)}
    base = probabilistic_sharpe_ratio(r, benchmark_sr=0.0, periods_per_year=periods_per_year)
    if base.get("status") != "OK":
        return base

    trials = max(int(n_trials), 1)
    if trials == 1:
        return {**base, "n_trials": 1, "sr_threshold_ann": 0.0, "dsr": base["psr"]}

    # Expected maximum Sharpe ratio under null
    emc = 0.5772156649
    z1 = stats.norm.ppf(1.0 - 1.0 / trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (trials * math.e))
    sr_var = variance_of_trials if (variance_of_trials is not None and variance_of_trials > 0) else (1.0 / max(len(r), 1))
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
    }


def probability_of_backtest_overfitting(
    returns_matrix: np.ndarray,
    n_splits: int = 8,
) -> dict[str, Any]:
    """CSCV-based Probability of Backtest Overfitting (PBO) across candidate strategies."""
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
    for train_idx in combinations(range(splits), half):
        test_idx = [i for i in range(splits) if i not in train_idx]
        is_data = np.vstack([blocks[i] for i in train_idx])
        oos_data = np.vstack([blocks[i] for i in test_idx])

        is_sr = np.nanmean(is_data, axis=0) / np.where(np.nanstd(is_data, axis=0) > 1e-12, np.nanstd(is_data, axis=0), np.nan)
        oos_sr = np.nanmean(oos_data, axis=0) / np.where(np.nanstd(oos_data, axis=0) > 1e-12, np.nanstd(oos_data, axis=0), np.nan)
        if not np.isfinite(is_sr).any() or not np.isfinite(oos_sr).any():
            continue
        best_is = int(np.nanargmax(is_sr))
        rank_oos = float(np.sum(oos_sr <= oos_sr[best_is])) / float(max(np.sum(np.isfinite(oos_sr)), 1))
        w_c = min(max(rank_oos, 1e-4), 1.0 - 1e-4)
        logits.append(math.log(w_c / (1.0 - w_c)))

    if not logits:
        return {"status": "INSUFFICIENT_DATA", "shape": [t_len, n_strat]}
    pbo = float(np.mean(np.array(logits) < 0.0))
    return {"status": "OK", "pbo": round(pbo, 4), "n_combinations": len(logits), "n_strategies": n_strat}


def benjamini_hochberg_fdr(p_values: Sequence[float], alpha: float = 0.05) -> dict[str, Any]:
    p = np.asarray(list(p_values), dtype=float)
    m = len(p)
    if m == 0 or not np.isfinite(p).all():
        return {"status": "INSUFFICIENT_DATA", "rejected": [], "adjusted_p": []}
    order = np.argsort(p)
    sorted_p = p[order]
    adj = np.empty(m, dtype=float)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, sorted_p[i] * m / (i + 1))
        adj[i] = val
        prev = val
    adj_orig = np.empty(m, dtype=float)
    adj_orig[order] = np.clip(adj, 0.0, 1.0)
    return {
        "status": "OK",
        "alpha": alpha,
        "adjusted_p": [round(float(x), 6) for x in adj_orig],
        "rejected": [bool(x <= alpha) for x in adj_orig],
        "significant_count": int(np.sum(adj_orig <= alpha)),
    }


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> dict[str, Any]:
    p = np.asarray(list(p_values), dtype=float)
    m = len(p)
    if m == 0 or not np.isfinite(p).all():
        return {"status": "INSUFFICIENT_DATA", "rejected": [], "adjusted_p": []}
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
        "adjusted_p": [round(float(x), 6) for x in adj_orig],
        "rejected": [bool(x <= alpha) for x in adj_orig],
        "significant_count": int(np.sum(adj_orig <= alpha)),
    }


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


def whites_reality_check_stationary(
    excess_returns_matrix: np.ndarray,
    n_boot: int = 500,
    avg_block_len: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """White's Reality Check using Politis & Romano (1994) stationary bootstrap."""
    mat = np.asarray(excess_returns_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] < 25 or mat.shape[1] < 1:
        return {"status": "INSUFFICIENT_DATA"}
    n = mat.shape[0]
    block_len = avg_block_len if (avg_block_len is not None and avg_block_len >= 1) else max(5, int(round(n ** (1.0 / 3.0))))
    obs_means = np.nanmean(mat, axis=0)
    t_stat = float(np.nanmax(obs_means) * math.sqrt(n))
    centered = mat - obs_means[None, :]
    rng = np.random.default_rng(seed)
    boot_max = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = stationary_bootstrap_indices(n, block_len, rng)
        b_means = np.nanmean(centered[idx], axis=0)
        boot_max[b] = float(np.nanmax(b_means) * math.sqrt(n))
    p_val = float(np.mean(boot_max >= t_stat))
    return {
        "status": "OK",
        "method": "POLITIS_ROMANO_STATIONARY_BOOTSTRAP",
        "avg_block_len": int(block_len),
        "n_obs": int(n),
        "n_models": int(mat.shape[1]),
        "max_mean_excess": float(np.nanmax(obs_means)),
        "p_value": round(p_val, 4),
        "passes_05": bool(p_val <= 0.05),
    }


def whites_reality_check_approx(
    excess_returns_matrix: np.ndarray,
    n_boot: int = 500,
    avg_block_len: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Backward-compatible alias delegating to stationary bootstrap White's Reality Check."""
    return whites_reality_check_stationary(excess_returns_matrix, n_boot=n_boot, avg_block_len=avg_block_len, seed=seed)


def parameter_neighborhood_stability(scores: Sequence[float]) -> dict[str, Any]:
    """Measures stability across neighboring parameter settings (fraction >= 75% of peak and fraction positive)."""
    arr = _clean_returns(scores)
    if len(arr) < 3:
        return {"status": "INSUFFICIENT_DATA", "n": len(arr)}
    peak = float(np.max(arr))
    pos_frac = float(np.mean(arr > 0))
    if peak <= 0:
        near_peak_frac = 0.0
    else:
        near_peak_frac = float(np.mean(arr >= 0.75 * peak))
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
) -> dict[str, Any]:
    r = _clean_returns(returns)
    if len(r) < 20:
        return {
            "status": "INSUFFICIENT_DATA",
            "n_obs": len(r),
            "label": "Yetersiz Veri (<20 seans)",
            "audit": audit_leakage_and_survivorship(has_delisted=has_delisted, universe_coverage_pct=universe_coverage_pct),
        }

    boot = bootstrap_ci(r)
    block = block_bootstrap_ci(r)
    dsr = deflated_sharpe_ratio(r, n_trials=n_trials)
    mc = monte_carlo_drawdown_profile(r)
    neigh = parameter_neighborhood_stability(param_scores) if param_scores else {"status": "NOT_TESTED"}
    audit = audit_leakage_and_survivorship(has_delisted=has_delisted, universe_coverage_pct=universe_coverage_pct)

    dsr_val = dsr.get("dsr", 0.0) or 0.0
    ci_pos = (boot.get("ci_low", -1.0) or -1.0) > 0
    if len(r) >= 60 and dsr_val >= 0.80 and ci_pos and audit["status"] != "BLOCKED":
        verdict = "RELIABLE"
        label = "İstatistiksel Ön Güvenilir"
    elif len(r) >= 30 and dsr_val >= 0.50:
        verdict = "PRELIMINARY"
        label = "Ön Bulgular (Ek Gözlem Gerekli)"
    else:
        verdict = "FRAGILE"
        label = "Zayıf / Aşırı Uyum Riski"

    return {
        "status": verdict,
        "label": label,
        "n_obs": len(r),
        "bootstrap_ci": boot,
        "block_bootstrap_ci": block,
        "dsr": dsr,
        "monte_carlo": mc,
        "neighborhood": neigh,
        "audit": audit,
    }
