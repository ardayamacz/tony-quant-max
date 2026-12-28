"""A frequency changes the publication date, never the original BASE-3 decision."""

from copy import deepcopy
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from feedback_store import freeze
from market_rules import TZ
from recommendation_periods import (
    active,
    capture,
    path_for,
    schedule,
    starting,
    validate,
)

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "output" / "xtony"
FIRST = "2026-12-28"
JAN = "2027-01-04"


def at(day):
    return datetime.fromisoformat(day + "T09:45:00").replace(tzinfo=TZ)


class RecommendationPeriods(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_exchange_week_not_five_bars(self):
        self.assertEqual(
            starting(FIRST),
            {
                "week": {
                    "first": FIRST,
                    "last": "2026-12-31",
                    "source": "2026-12-25",
                    "renewal": JAN,
                }
            },
        )
        self.assertEqual(starting("2026-12-29"), {})
        self.assertEqual(starting("2027-01-01"), {})
        self.assertEqual(starting("2027-05-20")["week"]["source"], "2027-05-14")
        self.assertEqual(set(starting("2027-06-01")), {"month"})
        self.assertEqual(schedule(date(2027, 5, 1), "month")["first"], "2027-05-03")
        with self.assertRaises(ValueError):
            schedule(date(2028, 1, 4), "week")

    def test_real_week_retains_published_order_and_is_not_forward_evidence(self):
        span, book = active(ROOT, "week", at("2026-12-31"))
        self.assertEqual(book["source"], "ARCHIVED_DECISION")
        self.assertEqual(span["source"], "2026-12-25")
        self.assertEqual(
            [r["symbol"] for r in book["candidates"]],
            ["RTALB.IS", "MHRGY.IS", "EFOR.IS"],
        )
        self.assertEqual(book["latest"][0]["alert"], "LOCKED")
        self.assertIsNone(active(ROOT, "month", at(FIRST))[1])
        with self.assertRaises(ValueError):
            active(ROOT, "week", datetime(2026, 12, 28, 0, 1, tzinfo=TZ))

    def fixture(self):
        # Synthetic calendar fixture in a temporary directory, never published.
        day, cutoff = "2026-12-31", "2026-12-31T16:20:00+00:00"
        row = {"symbol": "TEST.IS", "score": 1, "score_points": {"x": 1}, "x": 1}
        pred = {
            "day": day,
            "cutoff": cutoff,
            "target": JAN,
            "strategy": "BASE-3",
            "evidence": "TRUE_FORWARD",
            "recorded": "2026-12-31T16:21:00+00:00",
            "rows": [
                {
                    "symbol": row["symbol"],
                    "points": row["score_points"],
                    "score": 1,
                    "features": {"x": 1},
                    "failed": [],
                    "rank": 1,
                    "selected": True,
                }
            ],
        }
        radar = {
            "session": day,
            "generated_utc": cutoff,
            "candidates": [row],
            "status": "CANDIDATES",
        }
        return pred, radar, "2026-12-31T16:22:00+00:00"

    def test_one_file_two_clocks_no_replacement_on_rescan(self):
        pred, radar, stamp = self.fixture()
        freeze(self.root / "feedback_v1" / "prediction-2026-12-31.json.gz", pred)
        book = capture(self.root, pred, radar, saved=stamp)
        f = path_for(self.root, JAN)
        before = f.read_bytes()
        self.assertEqual(book["latest"][0]["alert"], "MISSING")
        self.assertEqual(set(book["periods"]), {"week", "month"})
        self.assertIsNone(active(self.root, "month", at("2027-01-01"))[1])
        self.assertEqual(active(self.root, "week", at(JAN))[1], book)
        self.assertEqual(active(self.root, "month", at("2027-01-29"))[1], book)
        self.assertIsNone(active(self.root, "week", at("2027-01-11"))[1])
        self.assertIsNone(active(self.root, "month", at("2027-02-01"))[1])
        self.assertEqual(capture(self.root, pred, {"session": JAN}), book)
        self.assertEqual(f.read_bytes(), before)
        self.assertEqual(len(list(f.parent.iterdir())), 1)
        f.write_bytes(b"bad")
        with self.assertRaises(OSError):
            active(self.root, "week", at(JAN))

    def test_late_wrong_source_replay_or_mismatched_values_never_publish(self):
        pred, radar, stamp = self.fixture()
        for decision, scan, saved in [
            (pred, radar, "2027-01-04T10:00:00+03:00"),
            (pred, radar, pred["cutoff"]),
            (dict(pred, evidence="ARCHIVED_DECISION"), radar, stamp),
            (dict(pred, evidence="RESCAN"), radar, stamp),
            (pred, dict(radar, generated_utc=stamp), stamp),
            (pred, dict(radar, session="2026-12-30"), stamp),
        ]:
            with self.assertRaises(ValueError):
                capture(self.root, decision, scan, saved=saved)
        for changes in (
            {"score": 2},
            {"symbol": "OTHER.IS"},
            {"x": 2},
            {"ohlcv": [{"day": JAN}]},
            {"diagnostics": {"as_of": JAN}},
            {"score_points": {"x": 2}},
        ):
            with self.assertRaises(ValueError):
                capture(
                    self.root,
                    pred,
                    dict(radar, candidates=[dict(radar["candidates"][0], **changes)]),
                    saved=stamp,
                )
        self.assertFalse(path_for(self.root, JAN).exists())
        book = deepcopy(capture(self.root, pred, radar, saved=stamp))
        book["latest"][0]["alert"] = "CHECK_OPEN"
        with self.assertRaises(ValueError):
            validate(self.root, book, pred)

    def test_no_qualifying_stocks_is_a_recorded_decision(self):
        pred, radar, stamp = self.fixture()
        pred["rows"] = [
            {"symbol": "TEST.IS", "selected": False, "failed": ["liquidity"]}
        ]
        radar.update(candidates=[], status="NO_QUALIFYING_CANDIDATES")
        freeze(self.root / "feedback_v1" / "prediction-2026-12-31.json.gz", pred)
        capture(self.root, pred, radar, saved=stamp)
        self.assertEqual(active(self.root, "month", at(JAN))[1]["candidates"], [])

    def test_home_and_radar_share_period_without_leaking_daily_details(self):
        # Pin the calendar lookup, even when CI runs after the fixture week.
        def fixture_period(root, kind, now):
            # Presentation fixture only. Real archived mirrors must never be accepted as SHADOW.
            from horizon_shadow import PROFILES

            span, old = active(root, kind, at(FIRST))
            if old is None:
                return span, None
            rows = [
                dict(
                    r,
                    rank=i,
                    selected=True,
                    entry=70,
                    signal_close=r["close_try"],
                    reasons=[],
                    points={k: 10 for k in PROFILES[kind]},
                )
                for i, r in enumerate(old["candidates"], 1)
            ]
            return span, dict(
                rows=rows,
                latest=None,
                span=span,
                kind=kind,
                factors=PROFILES[kind],
                charts={r["symbol"]: r["ohlcv"] for r in rows},
            )

        with patch("horizon_shadow.active", side_effect=fixture_period):
            app = AppTest.from_file(str(PROJECT / "app.py"), default_timeout=25).run()
            self.assertEqual(app.radio(key="qh_period").value, "Günlük")
            app.radio(key="qh_period").set_value("Haftalık").run()
            app.button(key="xt_radar_open").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.radio(key="qh_period").value, "Haftalık")
            self.assertEqual(
                app.selectbox(key="qh_stock").options, ["RTALB", "MHRGY", "EFOR"]
            )
            self.assertNotIn(
                "Şirket ve haberler", app.selectbox(key="qh_topic").options
            )
            app.selectbox(key="qh_topic").set_value("Grafik ve göstergeler").run()
            self.assertEqual(len(app.get("plotly_chart")), 1)
            app.radio(key="qh_period").set_value("Aylık").run()
            self.assertFalse(app.exception)
            self.assertEqual([w.key for w in app.selectbox], ["v982_radar"])
            self.assertFalse(app.get("plotly_chart"))
            app.radio(key="xt_navigation").set_value("Genel Bakış").run()
            self.assertEqual(app.radio(key="qh_period").value, "Aylık")
            app.radio(key="qh_period").set_value("Günlük").run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.button), 1)
