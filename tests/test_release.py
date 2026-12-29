import json
import tempfile
import unittest
from unittest.mock import patch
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

    @patch("bist_daily.download", side_effect=OSError("offline"))
    def test_screen_navigation(self, bulletin):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(tony.ROOT / "app.py"), default_timeout=20).run()
        self.assertFalse(app.exception)
        expected = {
            "Genel Bakış", "Hisse Radar", "Portföyler", "Diğer",
        }
        self.assertEqual(app.radio(key="xt_navigation").options,
                         ["Özet", "Hisseler", "Sonuçlar", "Diğer"])
        for name in sorted(expected):
            app.radio(key="xt_navigation").set_value(name).run()
            self.assertEqual(app.radio(key="xt_navigation").value, name)
            self.assertFalse(app.exception, name)
            if name == "Diğer":
                self.assertEqual(app.selectbox(key="xt_more").options,
                                 ["Araştırma ve geçmiş testler", "Veri durumu ve hatalar"])
                for extra in ("Araştırma", "Sistem"):
                    app.selectbox(key="xt_more").set_value(extra).run()
                    self.assertEqual(app.selectbox(key="xt_more").value, extra)
                    self.assertFalse(app.exception, extra)


class Reports(unittest.TestCase):
    def test_missing_publication_is_not_cash(self):
        from league_xtony import paired

        def a(st):
            return {"sessions": [{"day": "2026-12-15", "signal_status": st}]}

        base = a("SELECTED")
        self.assertFalse(paired(a("NO_PUBLISHED_SETUP"), base))
        self.assertFalse(paired(base, a("NO_PUBLISHED_SETUP")))
        self.assertEqual(len(paired(a("NO_SELECTION"), base)), 1)

    def test_stale_report(self):
        from ops_xtony import check_market

        with tempfile.TemporaryDirectory() as t:
            target = Path(t) / "market"
            target.mkdir()
            (target / "report.json").write_text(
                json.dumps(
                    dict(
                        last_bar="2026-12-14",
                        quality=dict(
                            benchmark_last_bar="2026-12-14", benchmark_fresh=True
                        ),
                    )
                )
            )
            with self.assertRaises(ValueError):
                check_market(Path(t) / "xtony", "2026-12-15")

    def test_future_archived_result(self):
        from score_xtony import forward

        with tempfile.TemporaryDirectory() as t:
            path = Path(t)
            (path / "score-2026-12-15.json").write_text('{"session":"2026-12-15"}')
            (path / "result-2026-12-15.json").write_text(
                '{"day":"2026-12-16","returns":{}}'
            )
            self.assertEqual(
                forward(path, None, None, None, "2026-12-15")["observed"], 0
            )

    def test_exposure_matched_basket(self):
        from study_followup import matched_paths, NAMES, HORIZONS

        days = ["2026-12-14", "2026-12-15"]
        b = pd.DataFrame({"adj_close": [12.0, 10.0]}, index=days)
        rows = []
        for name, val, hit in [
            ("A", 0.01, False),
            ("B", 0.03, True),
            ("C", -0.05, False),
        ]:
            row = {k: False for k in NAMES}
            row.update(day=days[0], excess=1.0, rel20=0.2, symbol=name)
            row[NAMES[0]] = hit
            for h in HORIZONS:
                row["net" + str(h)] = val if h == 1 else float("nan")
            rows.append(row)
        cfg = {
            "splits": [[days[0]]],
            "rules": 1,
            "results": [dict(operator="AND", indicators=[NAMES[0]])],
        }
        r = matched_paths(pd.DataFrame(rows), b, cfg)[0]["horizons"]
        self.assertAlmostEqual(r["1"]["down_diff"], 0.002)
        self.assertIsNone(r["2"]["down_diff"])

    def test_frozen_factor_cannot_be_silently_revised(self):
        from performance_xtony import evaluate_cohort

        c = dict(
            session="2026-12-15",
            generated_utc="2026-12-15T19:00:00+03:00",
            symbols=["A"],
            factors={"A": 0.96},
        )
        r = evaluate_cohort(c, frame(), lambda symbol: frame(), "2026-12-16")
        self.assertEqual(r["horizons"]["1"]["status"], "INCOMPLETE")

    def test_duplicate_execution_in_aggregates(self):
        from performance_xtony import evaluate_cohort, summary

        c = dict(
            session="2026-12-15",
            generated_utc="2026-12-15T19:00:00+03:00",
            symbols=["A"],
        )
        r = evaluate_cohort(c, frame(), lambda symbol: frame(), "2026-12-16")
        agg = summary({"baskets": [r, r]})
        self.assertEqual(agg["stats"]["1"]["observed"], 1)
        self.assertEqual(agg["stats"]["1"]["duplicates_excluded"], 1)
        self.assertEqual(agg["stats"]["1"]["pending_or_incomplete"], 0)
