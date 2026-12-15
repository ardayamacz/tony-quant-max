import json
import tempfile
import unittest
from pathlib import Path
from datetime import datetime
import pandas as pd
from intraday_study import fill
from market_rules import TZ, net_return
from ops_xtony import check_account, account_metrics, validate_intraday, read
from paper_xtony import simulate, initial
from test_lab_xtony import frame, cohort
import tony


class Release(unittest.TestCase):
    def make_account(self):
        a = initial()
        (r, orders), error = simulate(
            a, cohort(), frame(), lambda s: frame(), "2026-12-16"
        )
        self.assertIsNone(error)
        a.update(
            orders=orders,
            sessions=[r],
            cash=r["equity"],
            equity=r["equity"],
            peak=max(r["equity"], a["initial_cash"]),
        )
        return a

    def test_paper_reconcile(self):
        a = self.make_account()
        self.assertEqual(check_account(a), 1)
        m = account_metrics(a)
        self.assertAlmostEqual(m["realized"], a["cash"] - a["initial_cash"])
        self.assertIsNone(m["sharpe"])
        self.assertIsNone(m["profit_factor"])
        self.assertGreater(m["daily_turnover"], 0)
        self.assertIsNone(account_metrics(initial())["win_rate"])

    def test_tampered_order(self):
        a = self.make_account()
        a["orders"][0]["credit"] += 0.01
        with self.assertRaises(ValueError):
            check_account(a)

    def test_duplicate_fill(self):
        a = self.make_account()
        a["orders"] *= 2
        with self.assertRaises(ValueError):
            check_account(a)

    def test_same_job_cache(self):
        with tempfile.TemporaryDirectory() as t:
            db = tony.connect(Path(t) / "cache.db")
            tony.store(db, "A", frame(), "Yahoo Finance via yfinance")
            db.execute(
                "insert into fetch_log values (?,?,?,?)",
                ("2026-12-17T17:00:00+00:00", "A", "ok", "3 bars; last 2026-12-17"),
            )
            get = lambda since, day="2026-12-17": tony.reuse_prices(
                db, "A", day, "2026-12-17T" + since + ":00+00:00"
            )
            self.assertIsNone(get("17:05"))
            self.assertIsNone(get("16:30", "2026-12-16"))
            self.assertEqual(len(get("16:30")), 3)
            db.execute(
                "insert into fetch_log values (?,?,?,?)",
                ("2026-12-17T17:01:00+00:00", "A", "error", "timeout"),
            )
            self.assertIsNone(get("16:30"))
            db.close()

    def test_intraday_complete_and_missing(self):
        day = "2026-12-15"
        idx = pd.date_range(day + " 11:00", day + " 16:45", freq="15min", tz=TZ)
        f = pd.DataFrame(
            {
                "Open": 100.0,
                "High": 102.0,
                "Low": 99.0,
                "Close": 101.0,
                "Volume": 120.0,
            },
            index=idx,
        )
        self.assertAlmostEqual(fill(f, day), net_return(100, 101))
        self.assertIsNone(fill(f.iloc[1:], day))
        self.assertIsNone(fill(pd.concat((f, f)), day))
        f.loc[idx[2], "Volume"] = 0
        self.assertIsNone(fill(f, day))

    def test_report_age_and_numeric_quality(self):
        with tempfile.TemporaryDirectory() as t:
            now = datetime(2026, 12, 15, 11, 35, tzinfo=TZ)
            p = Path(t) / "intraday.json"
            p.write_text('{"value":NaN}')
            with self.assertRaises(ValueError):
                read(p)
            p.write_text(
                json.dumps(
                    dict(
                        session="2026-12-15",
                        bar_end="2026-12-15T10:15:00+03:00",
                        status="CANDIDATES",
                    )
                )
            )
            with self.assertRaises(ValueError):
                validate_intraday(Path(t), now)

    def test_screen_navigation(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(tony.ROOT / "app.py"), default_timeout=20).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.radio[0].options), 9)
        for name in app.radio[0].options:
            app.radio[0].set_value(name).run()
            self.assertFalse(app.exception, name)
