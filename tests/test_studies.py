import unittest
import numpy as np
import pandas as pd
from test_intelligence_xtony import frame
from indicators_xtony import calculate
from indicator_experiments import flags
from research_features import indicator_votes, patterns, grid, regime_frame
from study_combos import compile_masks, picks
from study_scores import weight_bank, baskets, summary, bootstrap
from study_data import exits
from study_models import logistic


class ResearchTests(unittest.TestCase):
    def test_vectorized_votes_match_legacy_on_every_family(self):
        d = calculate(frame(310))
        votes = indicator_votes(d)
        for i in [1, 7, 21, 60, 149, 211, 300, 310]:
            expected = [x is True for x in flags(d.iloc[:i]).values()]
            self.assertEqual(expected, votes.iloc[i - 1].tolist())

    def test_bit_vector_operators_cross_word_boundaries(self):
        for n in (0, 1, 17, 63, 64, 65, 160):
            votes = np.random.default_rng(n).random((n, 6)) > 0.45
            votes[:62] = False
            rules = [
                ("AND", (0, 1)),
                ("OR", (1, 2)),
                ("2/3", (0, 1, 3)),
                ("WEIGHT", (1, 2, 3, 4)),
            ]
            result = picks(votes, compile_masks(rules))
            for j, (op, r) in enumerate(rules):
                v = votes[:, list(r)]
                expected = {
                    "AND": v.all(1),
                    "OR": v.any(1),
                    "2/3": v.sum(1) >= 2,
                    "WEIGHT": v.sum(1) + v[:, 0] >= 3,
                }[op]
                self.assertEqual(
                    result[j].tolist(),
                    (np.flatnonzero(expected).tolist() + [n] * 3)[:3],
                )

    def test_grid_causal(self):
        d = calculate(frame(280))
        a = grid(d)
        self.assertEqual(len(a.columns), 205)
        pd.testing.assert_frame_equal(a.iloc[:241], grid(d.iloc[:241]))
        pd.testing.assert_frame_equal(patterns(d).iloc[:241], patterns(d.iloc[:241]))

    def test_regime_causal(self):
        f = frame()
        c = pd.DataFrame({"A": f.close, "B": frame(seed=2).close})
        pd.testing.assert_series_equal(
            regime_frame(f, c)[:201], regime_frame(f.iloc[:201], c.iloc[:201])
        )

    def test_weight_grid_and_random_sample(self):
        w = weight_bank()
        np.testing.assert_array_equal(w, weight_bank())
        np.testing.assert_allclose(w.sum(axis=1), 1.0)
        self.assertEqual(len(np.unique(w, axis=0)), 248)

    def test_missing_trade_and_cash(self):
        p = pd.DataFrame({"net1": [np.nan, 0.8]})
        v = baskets(
            p, np.array([[0, 2, 2], [2, 2, 2], [1, 2, 2]]), np.zeros(3, bool), "net1"
        )
        self.assertTrue(np.isnan(v[0]))
        self.assertEqual(v[1], 0.0)
        m = summary(
            v, np.zeros(3), np.zeros(3), np.ones(3, bool), np.array([True, False, True])
        )
        self.assertEqual((m["missing"], m["cash"], m["active"]), (1, 1, 1))

    def test_stop_first_gap_and_unobservable(self):
        f = frame(90)
        f[["open", "high", "low", "close", "adj_close"]] = [
            100.0,
            101.0,
            99.0,
            100.0,
            100.0,
        ]
        f.iloc[40, 1:3] = [120.0, 80.0]
        f.iloc[50, :5] = [90.0, 94.0, 88.0, 93.0, 93.0]
        f.iloc[60, 4] = 90.0
        y = exits(f, calculate(f), pd.Series("OFF", index=f.index))
        self.assertAlmostEqual(y["exit_fix0.03_2"].iloc[39], 97 * 0.999 / 100.1 - 1)
        self.assertAlmostEqual(y["exit_fix0.03_2"].iloc[48], 90 * 0.999 / 100.1 - 1)
        self.assertTrue(np.isnan(y.net5.iloc[56]))
        self.assertTrue(np.isnan(y["exit_atr"].iloc[56]))

    def test_candle_invalidation_wins(self):
        d = calculate(frame(80))
        d.loc[d.index[-3] :, ["Open", "High", "Low", "Close"]] = [
            [100, 101, 97, 98],
            [97, 104, 96, 102],
            [102, 110, 95, 107],
        ]
        r = patterns(d)
        self.assertTrue(r.bull_engulf.iloc[-2] and r.bull_engulf_cancelled.iloc[-1])
        self.assertFalse(r.bull_engulf_confirmed.iloc[-1])

    def test_logistic_and_bootstrap(self):
        x = np.linspace(-1, 1, 200)[:, None]
        prob = logistic(x, x[:, 0] > 0, x)
        self.assertTrue((np.diff(prob) > 0).all())
        v = x[:, 0]
        self.assertEqual(bootstrap(v, v, v < 0, 1000)["bonferroni"], 1.0)
