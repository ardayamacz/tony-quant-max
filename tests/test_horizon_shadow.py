"""No network or production writes. Artificial sessions live in temporary folders only."""

import json
import sqlite3
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch

import horizon_shadow as hs
from feedback_store import digest, freeze, read
from market_rules import TZ, prior_session
from regime_desk import price_path
from xtony import WEIGHTS

SOURCE = "2026-12-31"
FIRST = "2027-01-04"
SYMS = [f"TEST{i}.IS" for i in range(6)]


def stamp(day, minute=31):
    return f"{day}T19:{minute:02d}:00+03:00"


def daybar(start, finish, **extra):
    data = {
        "o": start,
        "ao": start,
        "c": finish,
        "cc": finish,
        "h": max(start, finish) + 1,
        "l": min(start, finish) - 1,
        "prev": start,
        "bid": True,
        "av": 10000,
        "cv": 10000,
        "v": 1e6,
        "action": False,
        "suspended": False,
        "gross": False,
    }
    data.update(extra)
    return data


def feed(day, start, finish):
    return {
        "day": day,
        "seen": stamp(day, 20),
        "benchmark": [100, 101],
        "digest": "THB" + day,
        "bars": {s: daybar(start, finish) for s in SYMS},
    }


class IndependentBooks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.execute(
            "create table bars(symbol,day,open,high,low,close,adj_close,volume)"
        )
        days = [SOURCE]
        for _ in range(259):
            days.append(prior_session(date.fromisoformat(days[-1])))
        bars = []
        for i, d in enumerate(reversed(days)):
            for j, s in enumerate(SYMS + ["XU100.IS"]):
                c = 100 - (259 - i) * (0.015 + 0.002 * j)
                if i == 254:
                    c -= 0.1 * j
                bars.append(
                    (
                        s,
                        d,
                        c,
                        c + (9 if i == 250 else 0.5),
                        c - 0.5,
                        c,
                        c,
                        100000 if i < 259 else 75000,
                    )
                )
        self.db.executemany("insert into bars values(?,?,?,?,?,?,?,?)", bars)
        self.pred = {
            "day": SOURCE,
            "target": FIRST,
            "cutoff": stamp(SOURCE, 17),
            "recorded": stamp(SOURCE, 22),
            "strategy": "BASE-3",
            "weights": WEIGHTS,
            "evidence": "TRUE_FORWARD",
            "rows": [
                {
                    "id": s,
                    "symbol": s,
                    "rank": None,
                    "failed": ["not_positive_today"],
                    "features": {
                        "close_try": 100,
                        "daily_return": -0.01,
                        "relative_20": (7 - j) * 0.01,
                        "volume_ratio": 0.7 + 0.01 * j,
                        "down_hit_rate": 0.8 - 0.04 * j,
                        "median_turnover_try": 2e7,
                    },
                }
                for j, s in enumerate(SYMS)
            ],
        }
        state = price_path(self.db, SOURCE, SYMS)[0][SOURCE]
        self.desk = {
            "day": SOURCE,
            "source": self.pred["cutoff"],
            "target": FIRST,
            "kind": "SHADOW",
            "recorded": stamp(SOURCE, 25),
            "prediction": digest(self.pred),
            "system": {},
            "portfolio": {},
            "regime": state,
            "market": "THB" + SOURCE,
        }
        self.origin = feed(SOURCE, 100, 100)

    def init(self):
        (self.root / "latest.json").write_text(
            json.dumps(
                {
                    "session": SOURCE,
                    "generated_utc": self.pred["cutoff"],
                    "requested": len(SYMS),
                }
            )
        )
        freeze(self.root / "feedback_v1" / f"prediction-{SOURCE}.json.gz", self.pred)
        freeze(self.root / "research_v1" / "desk" / f"plan-{SOURCE}.json.gz", self.desk)
        freeze(self.root / "feedback_v1" / f"market-{SOURCE}.json.gz", self.origin)
        hs.prepare(self.root, self.db, SOURCE, stamp(SOURCE))

    def book(self, kind="week"):
        return read(hs.folder(self.root, kind, FIRST) / "decision.json.gz")

    def observation(self, d, o, c, reference=True):
        freeze(self.root / "feedback_v1" / f"market-{d}.json.gz", feed(d, o, c))
        if reference:
            x = {
                "day": d,
                "sha256": "a" * 64,
                "observed": stamp(d, 23),
                "sessions": [
                    {
                        "day": d,
                        "quote_day": prior_session(date.fromisoformat(d)),
                        "annual": 0.365,
                    }
                ],
            }
            (self.root / "research_v1" / "reference.json").write_text(json.dumps(x))

    def test_profiles_separate_on_same_pool_and_no_future_prices(self):
        self.db.execute(
            "insert into bars values(?,?,?,?,?,?,?,?)",
            (SYMS[0], FIRST, 101, 102, 100, 101, 101, 10000),
        )
        self.init()
        week, month = self.book(), self.book("month")
        self.assertEqual(week["prediction"], month["prediction"])
        self.assertEqual(week["mode"], "SHADOW")
        self.assertEqual(week["span"]["last"], "2027-01-08")
        self.assertEqual(month["span"]["last"], "2027-01-29")

        def picks(b):
            return {r["symbol"] for r in b["rows"] if r["selected"]}

        self.assertEqual(
            len(picks(week)), 3, [(r["entry"], r["reasons"]) for r in week["rows"]]
        )
        self.assertEqual(len(picks(month)), 3)
        self.assertNotEqual(picks(week), picks(month))
        self.assertTrue(all(r["daily_rank"] is None for r in week["rows"]))
        self.assertTrue(all(h[-1]["day"] == SOURCE for h in week["charts"].values()))
        self.assertEqual(hs.verify(self.root), 2)
        self.assertIsNone(
            hs.active(self.root, "month", datetime(2027, 1, 1, 11, tzinfo=TZ))[1]
        )
        self.assertIsNotNone(
            hs.active(self.root, "week", datetime(2027, 1, 4, 8, tzinfo=TZ))[1]
        )
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        with patch("horizon_shadow.universe", side_effect=AssertionError):
            hs.prepare(self.root, self.db, SOURCE, stamp(SOURCE, 58))
            hs.prepare(self.root, self.db, FIRST, stamp(FIRST))
        self.assertTrue(all(p.read_bytes() == v for p, v in before.items()))

    def test_full_calendar_labels_and_no_daily_writes(self):
        self.init()
        decisions = {k: self.book(k) for k in hs.PROFILES}
        days = hs.sessions(FIRST, "2027-01-29")
        for i, d in enumerate(days):
            self.observation(d, 100 + i, 101 + i, reference=False)
        before = {
            f: f.read_bytes() for f in self.root.rglob("*.gz") if hs.AREA not in f.parts
        }
        for i, d in enumerate(days):
            self.observation(d, 100 + i, 101 + i)
            for k in ["week", "month"] if i < 5 else ["month"]:
                mark = hs.track(self.root, k, d, stamp(d))
                final = d == decisions[k]["span"]["last"]
                self.assertEqual(mark["status"], "CLOSED" if final else "PENDING")
                self.assertEqual(
                    (hs.folder(self.root, k, FIRST) / "learning.json.gz").exists(),
                    final,
                )
                self.assertEqual(hs.track(self.root, k, d, stamp(d, 55)), mark)
                self.assertEqual(len(mark["rows"]), 6)
                self.assertIsNotNone(mark["tlref"])
                if final:
                    for r in mark["rows"]:
                        self.assertIn("entry", r)
                        self.assertIn("score", r)
                        self.assertIn("reasons", r)
                        self.assertAlmostEqual(
                            r["net"], (101 + i) * 0.999 / (100 * 1.001) - 1
                        )
                        self.assertAlmostEqual(r["benchmark_gap"], r["net"] - 0.01)
                        self.assertAlmostEqual(r["tlref_gap"], r["net"] - mark["tlref"])
                        self.assertAlmostEqual(r["cost"], r["gross"] - r["net"])
                        self.assertLess(r["net_5bps"], r["net"])
                        self.assertIsNone(r["slippage_actual"])
        self.assertEqual(hs.verify(self.root), 2 + 5 + len(days))
        for k in hs.PROFILES:
            self.assertEqual(self.book(k), decisions[k])
        self.assertTrue(all(f.read_bytes() == v for f, v in before.items()))
        self.assertFalse((self.root / "research_v1" / "snapshots").exists())
        f = hs.folder(self.root, "week", FIRST) / f"track-{FIRST}.json.gz"
        f.unlink()
        with self.assertRaises(ValueError):
            hs.verify(self.root)

    def test_missing_or_unobservable_reference_no_zero(self):
        self.init()
        self.observation(FIRST, 100, 90)
        with self.assertRaises(ValueError):
            hs.track(self.root, "week", FIRST, stamp("2027-01-05"))
        a = hs.track(self.root, "week", FIRST, stamp(FIRST, 21))
        self.assertIsNone(a["tlref"])
        self.assertIsNone(a["rows"][0]["tlref_gap"])
        self.assertAlmostEqual(a["rows"][0]["drawdown"], -0.1)
        freeze(
            self.root / "feedback_v1" / "market-2027-01-05.json.gz",
            dict(feed("2027-01-05", 90, 92), seen=stamp("2027-01-05", 55)),
        )
        b = hs.track(self.root, "week", "2027-01-05", stamp("2027-01-05"))
        self.assertEqual(b["previous"], digest(a))
        self.assertIsNone(b["rows"][0]["net"])
        self.assertEqual(b["rows"][0]["status"], "MISSING")
        self.assertEqual(hs.verify(self.root), 4)

    def test_risk_exclusions_and_missing_scores(self):
        self.origin["bars"][SYMS[0]].update(h=100, l=100)
        self.pred["rows"][1].update(failed=["not_fresh"], features={})
        self.desk.update(prediction=digest(self.pred))
        self.init()
        for kind in hs.PROFILES:
            a, b, *_ = self.book(kind)["rows"]
            self.assertFalse(a["selected"])
            self.assertIn("SINGLE_PRICE", a["reasons"])
            self.assertEqual(b["reasons"], ["DATA_MISSING"])
            self.assertIsNone(b["score"])
            self.assertIsNone(b["entry"])

    def test_invalid_time_and_legacy_mirror_excluded(self):
        stamp0 = stamp(FIRST)
        self.pred["recorded"] = stamp0
        self.desk.update(prediction=digest(self.pred), recorded=stamp0)
        with self.assertRaises(ValueError):
            self.init()
        legacy = Path(__file__).resolve().parents[1] / "output" / "xtony"
        self.assertIsNone(
            hs.active(legacy, "week", datetime(2026, 12, 28, 14, tzinfo=TZ))[1]
        )

    def test_archived_decision_blocked(self):
        self.pred.update(evidence="ARCHIVED_DECISION")
        self.desk.update(prediction=digest(self.pred))
        with self.assertRaises(ValueError):
            self.init()

    def test_capacity_and_breakers_no_phantom_net(self):
        market = feed(FIRST, 100, 110)
        row = {"id": "id", "symbol": SYMS[0], "selected": False, "signal_close": 100}
        for changes, reason in [
            ({"av": 1}, "CAPACITY"),
            ({"cv": 0}, "EXIT_UNVERIFIED"),
            ({"gross": True}, "GROSS_SETTLEMENT"),
            ({"action": True}, "INVALID_PATH"),
            ({"prev": 101}, "DISCONTINUITY"),
        ]:
            market["bars"][SYMS[0]] = daybar(100, 110, **changes)
            y = hs.outcome(row, [FIRST], {FIRST: market}, None)
            self.assertEqual(y["status"], reason)
            self.assertIsNone(y["net"])

    def test_resealed_wrong_score_and_rescan_are_rejected(self):
        self.init()
        file = hs.folder(self.root, "week", FIRST) / "decision.json.gz"
        book = read(file)
        book["rows"][0]["score"] += 1
        file.unlink()
        freeze(file, book)
        with self.assertRaisesRegex(ValueError, "rank or score"):
            hs.verify(self.root)
        file.unlink()
        (self.root / "latest.json").write_text(
            json.dumps(
                {
                    "session": SOURCE,
                    "generated_utc": stamp(SOURCE, 29),
                    "requested": len(SYMS),
                }
            )
        )
        with self.assertRaisesRegex(ValueError, "rescan"):
            hs.prepare(self.root, self.db, SOURCE, stamp(SOURCE, 45))
        self.assertFalse(file.exists())

    def test_period_gap_is_explicit_and_immutable(self):
        self.init()
        day = "2027-01-05"
        self.observation(day, 100, 105)
        y = hs.track(self.root, "week", day, stamp(day))
        self.assertEqual(y["missing_updates"], [FIRST])
        self.assertIsNone(y["tlref"])
        self.assertIsNone(y["rows"][0]["gross"])
        with self.assertRaisesRegex(ValueError, "retrospective"):
            hs.track(self.root, "week", FIRST, stamp(FIRST))
        self.assertEqual(hs.verify(self.root), 3)

    def test_reference_includes_weekend_without_forward_filling(self):
        days = ["2027-01-08", "2027-01-11"]
        q = {
            d: {
                "annual": 0.365,
                "day": d,
                "quote_day": prior_session(date.fromisoformat(d)),
            }
            for d in days
        }
        self.assertAlmostEqual(
            hs.cash_rate(days, q), (1 + 0.001 * 8 / 24) * (1 + 0.003) - 1
        )
        self.assertIsNone(hs.cash_rate(days, {days[1]: q[days[1]]}))
