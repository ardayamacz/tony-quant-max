import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from index_intel_xtony import (
    analyze_index_intelligence,
    classify_market_regime,
    compute_auto_sr_levels,
    compute_market_breadth,
)
from param_opt_xtony import (
    evaluate_holding_and_exits,
    load_checkpoint,
    optimize_weights_shrinkage,
    save_checkpoint,
    sweep_indicator_parameters,
)
from portfolio_analytics_xtony import (
    analyze_portfolio_correlations,
    compute_portfolio_metrics,
    pareto_frontier,
    stress_test_portfolio,
)
from stats_reliability_xtony import (
    audit_leakage_and_survivorship,
    benjamini_hochberg_fdr,
    block_bootstrap_ci,
    bootstrap_ci,
    build_strategy_reliability_card,
    deflated_sharpe_ratio,
    holm_bonferroni,
    monte_carlo_drawdown_profile,
    parameter_neighborhood_stability,
    probabilistic_sharpe_ratio,
    probability_of_backtest_overfitting,
    whites_reality_check_approx,
)


def _make_ohlcv(n: int = 160, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=n)
    rets = rng.normal(0.001, 0.015, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    open_ = close * (1.0 + rng.normal(0.0, 0.004, size=n))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.002, 0.015, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.002, 0.015, size=n))
    vol = rng.integers(100_000, 1_000_000, size=n).astype(float)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "adj_close": close, "Volume": vol},
        index=dates.strftime("%Y-%m-%d"),
    )


class TestIndexIntelligence(unittest.TestCase):
    def test_insufficient_data_guard(self):
        short_df = _make_ohlcv(25)
        res = analyze_index_intelligence(short_df)
        self.assertEqual(res["status"], "INSUFFICIENT_DATA")
        self.assertEqual(classify_market_regime(short_df)["status"], "INSUFFICIENT_DATA")

    def test_full_index_and_breadth(self):
        bench = _make_ohlcv(160, seed=11)
        closes = pd.DataFrame({f"SYM{i}": _make_ohlcv(160, seed=20 + i)["Close"] for i in range(12)}, index=bench.index)
        res = analyze_index_intelligence(bench, closes_df=closes)
        self.assertEqual(res["status"], "OK")
        self.assertEqual(res["levels"]["status"], "OK")
        self.assertEqual(res["breadth"]["status"], "OK")
        self.assertIn(res["regime"]["trend"], ("BULL", "SIDEWAYS", "BEAR"))
        self.assertIn(res["regime"]["volatility_state"], ("LOW_VOL", "NORMAL_VOL", "HIGH_VOL"))
        self.assertTrue(len(res["summary_tr"]) >= 2)
        self.assertEqual(compute_market_breadth(closes.iloc[:10])["status"], "INSUFFICIENT_DATA")


class TestStatsReliability(unittest.TestCase):
    def test_bootstrap_psr_dsr_fdr_pbo(self):
        rng = np.random.default_rng(101)
        rets = rng.normal(0.002, 0.012, size=90)
        b = bootstrap_ci(rets, n_boot=300)
        bb = block_bootstrap_ci(rets, block_size=5, n_boot=300)
        mc = monte_carlo_drawdown_profile(rets, n_sim=200)
        psr = probabilistic_sharpe_ratio(rets)
        dsr = deflated_sharpe_ratio(rets, n_trials=50)
        self.assertEqual(b["status"], "OK")
        self.assertEqual(bb["status"], "OK")
        self.assertEqual(mc["status"], "OK")
        self.assertEqual(psr["status"], "OK")
        self.assertEqual(dsr["status"], "OK")
        self.assertLessEqual(dsr["dsr"], psr["psr"] + 1e-6)

        fdr = benjamini_hochberg_fdr([0.001, 0.02, 0.5, 0.8])
        holm = holm_bonferroni([0.001, 0.02, 0.5, 0.8])
        self.assertEqual(fdr["significant_count"], 2)
        self.assertGreaterEqual(holm["adjusted_p"][1], fdr["adjusted_p"][1])

        mat = rng.normal(0.001, 0.015, size=(80, 6))
        pbo = probability_of_backtest_overfitting(mat, n_splits=6)
        wrc = whites_reality_check_approx(mat, n_boot=200)
        self.assertEqual(pbo["status"], "OK")
        self.assertEqual(wrc["status"], "OK")

    def test_insufficient_and_audit(self):
        self.assertEqual(bootstrap_ci([0.01, 0.02])["status"], "INSUFFICIENT_DATA")
        card = build_strategy_reliability_card([0.01] * 5)
        self.assertEqual(card["status"], "INSUFFICIENT_DATA")
        audit = audit_leakage_and_survivorship(has_delisted=False, uses_future_bars=True, universe_coverage_pct=18.0)
        self.assertEqual(audit["status"], "BLOCKED")
        self.assertIn("LOOKAHEAD_BIAS", audit["flags"])
        self.assertIn("COVERAGE_BELOW_90_PCT", audit["flags"])
        stab = parameter_neighborhood_stability([0.02, 0.018, 0.016, 0.015])
        self.assertTrue(stab["stable"])


class TestPortfolioAnalytics(unittest.TestCase):
    def test_metrics_corr_pareto_stress(self):
        rng = np.random.default_rng(55)
        r1 = rng.normal(0.0015, 0.01, size=80)
        r2 = r1 * 0.98 + rng.normal(0.0, 0.001, size=80)
        r3 = rng.normal(0.0005, 0.012, size=80)
        m = compute_portfolio_metrics(r1, turnover=0.25)
        self.assertEqual(m["status"], "OK")
        self.assertIsNotNone(m["sharpe"])
        self.assertIsNotNone(m["var_95"])
        self.assertEqual(m["turnover"], 0.25)

        df = pd.DataFrame({"P1": r1, "P2": r2, "P3": r3})
        corr = analyze_portfolio_correlations(df, corr_threshold=0.85)
        self.assertEqual(corr["status"], "OK")
        self.assertEqual(len(corr["duplicate_pairs"]), 1)
        self.assertEqual(corr["n_clusters"], 2)

        pf = pareto_frontier([
            {"strategy": "A", "total_net": 0.20, "max_drawdown": -0.10},
            {"strategy": "B", "total_net": 0.15, "max_drawdown": -0.15},
            {"strategy": "C", "total_net": 0.10, "max_drawdown": -0.04},
        ])
        self.assertEqual([x["strategy"] for x in pf], ["A", "C"])

        stress = stress_test_portfolio(r1)
        self.assertEqual(stress["mode"], "HYPOTHETICAL_STRESS")
        self.assertEqual(len(stress["scenarios"]), 14)
        self.assertEqual([x["scenario"] for x in stress["scenarios"]], [
            "1_MARKET_CRASH", "2_PROLONGED_BEAR", "3_LOW_VOL_SIDEWAYS",
            "4_VOLATILITY_SPIKE", "5_HIGH_COST", "6_ILLIQUIDITY_SLIPPAGE",
            "7_OVERNIGHT_GAP", "8_MISSING_BARS_CASH", "9_CONCENTRATION_SHOCK",
            "10_RATE_SHOCK", "11_FX_SHOCK", "12_CIRCUIT_BREAKER",
            "13_CONSECUTIVE_FLOOR", "14_DATA_PROVIDER_OUTAGE",
        ])
        for scenario in stress["scenarios"]:
            self.assertEqual(scenario["mode"], "HYPOTHETICAL_STRESS")
            self.assertTrue(-1 <= scenario["max_drawdown"] <= 0)
            self.assertTrue(np.isfinite(scenario["total_net"]))


class TestParamOpt(unittest.TestCase):
    def test_sweep_exits_shrinkage_and_checkpoint(self):
        df = _make_ohlcv(140, seed=99)
        fwd = df["Close"].pct_change().shift(-1)
        sw = sweep_indicator_parameters(df, fwd, indicators=["RSI", "SMA", "MACD", "Supertrend"])
        self.assertEqual(sw["status"], "OK")
        self.assertIn("RSI", sw["families"])

        sigs = df["Close"] > df["Close"].rolling(10).mean()
        exits = evaluate_holding_and_exits(df, sigs)
        self.assertEqual(exits["status"], "OK")
        self.assertIn("FIXED_SL_TP", exits["exits"])
        self.assertIn("PARTIAL_TP", exits["exits"])

        # Conservative SL-before-TP check on a synthetic wide bar
        wide_df = pd.DataFrame({
            "Open": [100.0] * 35,
            "High": [100.0] * 31 + [125.0, 100.0, 100.0, 100.0],
            "Low": [100.0] * 31 + [85.0, 100.0, 100.0, 100.0],
            "Close": [100.0] * 35,
            "Volume": [1000.0] * 35,
        })
        wide_sig = pd.Series([True] * 30 + [False] * 5, index=wide_df.index)
        wide_ex = evaluate_holding_and_exits(wide_df, wide_sig, fee_bps=0.0)
        # Bar 31 hits both SL (95) and TP (110); SL must win -> negative mean
        self.assertLess(wide_ex["exits"]["FIXED_SL_TP"]["continuous_mean"], 0.0)

        rng = np.random.default_rng(12)
        ic_df = pd.DataFrame({
            "resilience": rng.normal(0.05, 0.02, 50),
            "relative": rng.normal(0.03, 0.02, 50),
            "trend": rng.normal(0.01, 0.02, 50),
        })
        base_w = {"resilience": 0.5, "relative": 0.3, "trend": 0.2}
        opt = optimize_weights_shrinkage(ic_df, base_w)
        self.assertEqual(opt["status"], "OK")
        self.assertIn("shrink_50", opt["candidates"])

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ckpt.json"
            save_checkpoint(p, {"step": 1, "status": "OK"})
            self.assertEqual(load_checkpoint(p)["step"], 1)



    def test_v81_audit_fixes(self):
        # 1. Missing OHLCV must not be artificially filled
        close_only = pd.DataFrame({"Close": [100.0 + i * 0.1 for i in range(80)]})
        self.assertEqual(analyze_index_intelligence(close_only)["status"], "INSUFFICIENT_DATA")
        self.assertEqual(compute_auto_sr_levels(close_only)["status"], "INSUFFICIENT_DATA")

        # 2. White Reality Check uses Politis-Romano stationary bootstrap
        rng = np.random.default_rng(77)
        mat = rng.normal(0.001, 0.015, size=(60, 4))
        wrc = whites_reality_check_approx(mat, n_boot=100)
        self.assertEqual(wrc["method"], "POLITIS_ROMANO_STATIONARY_BOOTSTRAP")
        self.assertGreaterEqual(wrc["avg_block_len"], 4)

        # 3. Realized returns are not clipped in compute_portfolio_metrics
        crash_rets = [0.01] * 14 + [-0.98]
        pm = compute_portfolio_metrics(crash_rets)
        self.assertEqual(pm["status"], "OK")
        self.assertLess(pm["max_drawdown"], -0.97)

        # 4 & 5. Incomplete holds excluded & trailing stop uses strictly causal prior_peak
        # Bar 30 signals; Bar 31 enters at Open=100, High=120, Low=96, Close=115.
        # prior_peak=100 -> trail=95 -> Low=96 does NOT trigger!
        n_bars = 35
        df_t = pd.DataFrame({
            "Open": [100.0] * n_bars,
            "High": [101.0] * 31 + [120.0, 115.0, 115.0, 115.0],
            "Low": [99.0] * 31 + [96.0, 115.0, 115.0, 115.0],
            "Close": [100.0] * 31 + [115.0, 115.0, 115.0, 115.0],
            "Volume": [1000.0] * n_bars,
        })
        sig_t = pd.Series([True] * 5 + [False] * 25 + [True] + [False] * 4, index=df_t.index)
        ex = evaluate_holding_and_exits(df_t, sig_t, horizons=(1, 10), fee_bps=0.0)
        self.assertEqual(ex["horizons"]["10"]["continuous_n"], 5)
        self.assertGreaterEqual(ex["horizons"]["10"]["excluded_incomplete"], 1)
        self.assertIn("TRAILING_STOP", ex["exits"])
        # On bar 31, prior_peak=100 -> trail=95 -> Low=96 does NOT trigger trailing stop;
        # therefore the 6th trade at bar 30 is excluded as incomplete for 10-day trailing stop too
        self.assertGreaterEqual(ex["exits"]["TRAILING_STOP"]["excluded_incomplete"], 1)



class TestComboSearchV83(unittest.TestCase):
    def test_non_overlapping_folds_exact_oos_fdr_and_diversity(self):
        from combo_search_v2 import (
            build_combo_leaderboard_v83,
            build_purged_folds,
            evaluate_combo_walk_forward_v83,
            jaccard_similarity,
        )
        # Non-overlapping OOS folds: step == test_size
        folds = build_purged_folds(80, train_size=25, test_size=15, purge=1)
        self.assertGreaterEqual(len(folds), 2)
        for i in range(len(folds) - 1):
            self.assertLessEqual(folds[i]["test_end"], folds[i + 1]["test_start"])
        for f in folds:
            self.assertEqual(f["test_start"] - f["train_end"], 1)

        # Reject overlapping step < test_size
        with self.assertRaises(ValueError):
            build_purged_folds(80, train_size=25, test_size=15, step=5)

        rng = np.random.default_rng(2026)
        mkt = rng.normal(0.0, 0.015, 90)
        r_good = mkt * 0.5 + rng.normal(0.004, 0.008, 90)
        r_clone = r_good + rng.normal(0.0, 0.0005, 90)
        r_other = rng.normal(0.002, 0.010, 90)

        c1 = evaluate_combo_walk_forward_v83(["RSI 14", "SMA 50", "CMF 20"], r_good, mkt, total_trials=83253)
        c2 = evaluate_combo_walk_forward_v83(["RSI 14", "SMA 50", "EMA 50"], r_clone, mkt, total_trials=83253)
        c3 = evaluate_combo_walk_forward_v83(["ADX 14", "OBV", "ATR 14"], r_other, mkt, total_trials=83253)
        self.assertEqual(c1["status"], "OK")
        self.assertEqual(c1["evaluation_scope"], "STRICT_NON_OVERLAPPING_OOS_ONLY")
        self.assertEqual(c1["p_value_method"], "HAC_NEWEY_WEST_OOS_ONLY")
        self.assertEqual(len(c1["daily_oos_returns"]), c1["oos_sessions"])
        self.assertLessEqual(jaccard_similarity(["RSI 14", "SMA 50"], ["ADX 14", "OBV"]), 0.01)

        # Insufficient folds guard
        short_c = evaluate_combo_walk_forward_v83(["RSI 14"], [0.01] * 40, [0.0] * 40, min_folds=2)
        self.assertEqual(short_c["status"], "INSUFFICIENT_DATA")

        # Full-universe FDR adjustment (m=83253 >> 3 finalists)
        lb = build_combo_leaderboard_v83([c1, c2, c3], total_trials=83253, top_n=2, max_jaccard=0.55)
        self.assertEqual(lb["version"], "combo-leaderboard-v8.5")
        self.assertFalse(lb["production_changed"])
        self.assertEqual(lb["total_trials"], 83253)
        self.assertGreater(lb["diverse_leaders"][0]["bh_adjusted_p"], lb["diverse_leaders"][0]["p_value"])
        # V8.4 adaptive engine replaces proposal-only stub (covered in test_v84_integrity.py)

    def test_no_zero_fill_correlation(self):
        # Disjoint non-overlapping dates must NOT produce spurious zero-filled correlation
        idx1 = pd.date_range("2025-01-01", periods=20).strftime("%Y-%m-%d")
        idx2 = pd.date_range("2025-03-01", periods=20).strftime("%Y-%m-%d")
        s1 = pd.Series(np.linspace(-0.01, 0.01, 20), index=idx1)
        s2 = pd.Series(np.linspace(-0.01, 0.01, 20), index=idx2)
        df = pd.DataFrame({"A": s1, "B": s2})
        res = analyze_portfolio_correlations(df, corr_threshold=0.5)
        self.assertEqual(res["status"], "INSUFFICIENT_DATA")


if __name__ == "__main__":
    unittest.main()
