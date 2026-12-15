import tempfile
import unittest
from datetime import datetime, date
from pathlib import Path
import numpy as np
import pandas as pd
from market_rules import (
    prior_session,
    completed_session,
    intraday_open,
    fresh_symbols,
    tradable_path,
    net_return,
    TZ,
)
from lab_xtony import quote
from model_xtony import FEATURES, evaluate
from paper_xtony import simulate, initial
from test_lab_xtony import frame, cohort
import tony


class MarketAudit(unittest.TestCase):
    def test_holiday_and_short_session(self):
        self.assertEqual(prior_session(date(2026, 6, 1)), "2026-05-26")
        self.assertEqual(prior_session(date(2026, 3, 23)), "2026-03-19")
        self.assertEqual(prior_session(date(2027, 1, 4)), "2026-12-31")
        self.assertFalse(intraday_open(datetime(2026, 10, 28, 12, 30, tzinfo=TZ)))
        self.assertEqual(
            completed_session(datetime(2026, 10, 29, 19, 30, tzinfo=TZ)), "2026-10-28"
        )
        self.assertEqual(
            completed_session(datetime(2026, 12, 15, 19, 14, tzinfo=TZ)), "2026-12-14"
        )

    def test_fresh_count_by_day(self):
        logs = [
            dict(symbol=k, status="ok", detail=f"120 bars; last 2026-12-{d}")
            for k, d in zip("ABC", [14, 15, 16])
        ]
        self.assertEqual(fresh_symbols(logs, "2026-12-15"), {"B"})

    def test_zero_volume_index_only(self):
        x = frame()
        x.volume = 0
        self.assertIsNone(quote(x, x.index[-1]))
        self.assertIsNotNone(quote(x, x.index[-1], index=True))
        self.assertIsNone(
            simulate(initial(), cohort(), x, lambda s: frame(), "2026-12-16")[1]
        )

    def test_duplicate_trade_rejected(self):
        c = cohort()
        c["strategies"]["BASE"] = ["A", "A"]
        self.assertIsNone(
            simulate(initial(), c, frame(), lambda s: frame(), "2026-12-16")[0]
        )

    def test_nonfinite_and_invalid_bars(self):
        a = frame()
        a.iloc[0, 0] = np.inf
        a.iloc[1, 1] = 1
        self.assertEqual(len(tony.normalize(a)), 1)

    def test_path_rejects_corporate_action_and_flat(self):
        x = frame()
        self.assertTrue(tradable_path(x, 2).iloc[0])
        x.iloc[-1, x.columns.get_loc("adj_close")] *= 0.5
        self.assertFalse(tradable_path(x, 2).iloc[0])
        x.loc[x.index[1], "high"] = x.low.iloc[1]
        self.assertFalse(tradable_path(x, 1).iloc[0])
        self.assertAlmostEqual(net_return(100, 105), 105 * 0.999 / 100.1 - 1)

    def test_store_idempotent_and_correctable(self):
        with tempfile.TemporaryDirectory() as d:
            db = tony.connect(Path(d) / "ledger")
            x = frame()
            tony.store(db, "A", x, "fixture")
            before = db.total_changes
            tony.store(db, "A", x, "fixture")
            self.assertEqual(before, db.total_changes)
            x.iloc[0, 0] = 99
            tony.store(db, "A", x, "fixture")
            self.assertEqual(db.total_changes, before + 1)
            db.close()

    def test_ridge_missing_top_does_not_substitute(self):
        dates = pd.bdate_range("2025-01-01", periods=170).strftime("%Y-%m-%d")
        p = pd.DataFrame({k: np.tile(np.arange(6.0), len(dates)) for k in FEATURES})
        p["day"] = np.repeat(dates, 6)
        p["symbol"] = list("ABCDEF") * len(dates)
        p["target1"] = p["net1"] = p.daily_excess * 0.001
        p["market"] = 0.01
        p.loc[(p.day >= dates[125]) & (p.symbol == "F"), "net1"] = np.nan
        self.assertEqual(
            evaluate(p, dates, 1, dates[-1])["status"], "INSUFFICIENT_DATA"
        )
