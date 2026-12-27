from bist_daily import restriction
import unittest, tempfile
from pathlib import Path
import numpy as np
from feedback_store import freeze, read, window
from market_rules import FEE
from learning_cycle import drift_report
import regime_desk as rd
from strategy_lab import km, scenarios


class RegimeTest(unittest.TestCase):
    def test_causal_minimum_duration_and_late_event(self):
        a = dict(above20=0.6, above50=0.56, vol_pct=0.4)
        b = dict(a, vol_pct=0.99)
        d = {"2026-12-21": a, "2026-12-22": a, "2026-12-23": b, "2026-12-24": b}
        states, changes = rd.regimes(d)
        self.assertEqual(
            [x["state"] for x in states.values()], [rd.TREND] * 3 + [rd.VOL]
        )
        self.assertEqual(sum(changes.values()), 3)
        with self.assertRaises(ValueError):
            rd.regimes(
                d, {"2026-12-24": dict(known="2026-12-25T00:00:00+03:00", risk=True)}
            )
        self.assertEqual(
            rd.regimes(
                d, {"2026-12-24": dict(known="2026-12-23T12:00:00+03:00", risk=True)}
            )[0]["2026-12-24"]["state"],
            rd.EVENT,
        )

    def test_no_future_smoothing(self):
        # Deterministic unit fixture. Never persisted as market evidence.
        ds = window("2026-08-10", 85)
        m = {
            d: dict(
                benchmark=[100, 100 + i],
                bars={
                    "A": dict(
                        h=i + 12,
                        l=i + 8,
                        c=i + 10,
                        v=3,
                        prev=i + 9,
                        suspended=False,
                        action="",
                    )
                },
            )
            for i, d in enumerate(ds)
        }
        a, _, f = rd.indicators(m)
        m[ds[-1]]["bars"]["A"]["c"] = 7
        b, _, g = rd.indicators(m)
        self.assertEqual(a[ds[-2]], b[ds[-2]])
        self.assertEqual(f["ema20"].at[ds[-2], "A"], g["ema20"].at[ds[-2], "A"])
        self.assertIsNone(b[ds[-2]]["above200"])
        self.assertEqual(km(a), km(b))
        del m[ds[10]]
        with self.assertRaises(ValueError):
            rd.indicators(m)

    def test_breaker(self):
        good = dict(adv=2e7, rr=2, atr_pct=0.04)
        self.assertTrue(rd.breaker({}, {}, good)["allowed"])
        for k in [
            "429",
            "timeout",
            "bad_json",
            "stale_cache",
            "calendar",
            "duplicate",
            "missing",
            "reconciliation",
            "drift",
        ]:
            self.assertFalse(rd.breaker({k: True}, {}, good)["allowed"])
        for k, v in [
            ("sector", 0.6),
            ("drawdown", -0.12),
            ("correlation", 0.9),
            ("turnover", 1.3),
            ("expectancy", -0.001),
        ]:
            self.assertFalse(
                rd.breaker({}, {k: v, "observations": 20}, good)["allowed"]
            )
        for k, v in [
            ("adv", 1),
            ("rr", 0.1),
            ("atr_pct", 0.12),
            ("stale", True),
            ("locked", True),
            ("atr_pct", np.nan),
        ]:
            self.assertFalse(rd.breaker({}, {}, dict(good, **{k: v}))["allowed"])

    def test_risk_and_gap(self):
        n = rd.budget(100, 97, 2e7, 0.003, rd.CHOP)
        self.assertLessEqual(n * (100 * (1 + FEE) - 97 * (1 - FEE)), 300)
        self.assertLessEqual(n * 100 * (1 + FEE), 1e4)
        self.assertEqual(rd.budget(100, 97, 2e7, 0.003, rd.VOL, 0.89), 0)
        bar = dict(o=100, h=110, l=90, c=101, v=40, suspended=False)
        self.assertEqual(rd.stop_fill(bar, 97, 106), (97, "BOTH_STOP"))
        self.assertEqual(rd.stop_fill(dict(bar, o=94), 97, 106), (94, "GAP"))
        self.assertIsNone(rd.stop_fill(dict(bar, h=90), 97, 106)[0])

    def test_forward_plan_and_settlement(self):
        src = Path("output/xtony/feedback_v1")
        day = "2026-12-21"
        target = window(day, 1)[0]
        market = read(src / ("market-" + target + ".json.gz"))
        s = next(
            k
            for k, v in market["bars"].items()
            if not restriction(v) and min(v["av"], v["cv"]) > 1e4 and v["o"] >= 10
        )
        row = dict(
            symbol=s,
            signal_close=market["bars"][s]["prev"],
            adv=1e8,
            timing=dict(atr=1),
        )
        plan = dict(
            target=target,
            kind="SHADOW",
            picks=[s],
            rows=[row],
            regime=dict(state=rd.CHOP),
            recorded=day + "T18:42:00+00:00",
        )
        result = rd.settle(plan, market)
        self.assertEqual(result["kind"], "SHADOW")
        self.assertAlmostEqual(result["pnl"], result["net"] * 100000)
        self.assertEqual(result, rd.settle(plan, market))
        for p in [
            dict(plan, kind="REPLAY"),
            dict(plan, recorded=target + "T00:00:00+00:00"),
        ]:
            with self.assertRaises(ValueError):
                rd.settle(p, market)
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            freeze(
                path / ("fill-" + target + ".json.gz"), dict(result, pnl=99, net=0.99)
            )
            self.assertTrue(rd.risk_history(path)[1])

    def test_replay_not_drift(self):
        self.assertEqual(drift_report([dict(source="REPLAY")])["days"], 0)
        rows = [
            dict(
                source="TRUE_FORWARD",
                day=d,
                x={k: 100 if i >= 20 else 1 for k in rd_test_features()},
                selected=True,
                rank=j,
                y=dict(error="FP", feasible=True, net=j * 0.01 - 0.05, hit=False),
            )
            for i, d in enumerate(window("2026-10-01", 40))
            for j in (1, 2, 3)
        ]
        self.assertEqual(drift_report(rows)["state"], "QUARANTINED")

    def test_late_book_rejected(self):
        with self.assertRaises(ValueError):
            rd.daily(
                Path("output/xtony"),
                None,
                dict(session="2026-12-25", generated_utc="2026-12-25T17:00:00+00:00"),
                [],
                seen="2026-12-28T00:00:00+00:00",
            )

    def test_breakout_uses_following_open(self):
        d = "2026-12-21"
        a, b = window(d, 2)
        bar = dict(
            o=100,
            h=104,
            l=99,
            c=102,
            v=10000,
            suspended=False,
            cv=500,
            ao=100,
            av=500,
            gross=False,
        )
        bars = {
            a: {"bars": {"X": bar}},
            b: {"bars": {"X": dict(bar, o=101, ao=101, c=103)}},
        }
        row = dict(
            symbol="X",
            features={"median_turnover_try": 1e8},
            outcomes={
                1: dict(
                    status="PROXY",
                    capacity=1000,
                    net=0.01,
                    mae=-0.01,
                    mfe=0.04,
                    gross=0.02,
                    bm=0,
                ),
                2: dict(status="PROXY", net=0.02),
            },
        )
        signal = dict(atr=2, ema20=98, prior_high=101, c=99, h=100, vcb=True)
        val = scenarios(d, row, signal, bars, rd.CHOP)["timing"]
        self.assertAlmostEqual(val["BREAKOUT"], 103 * (1 - FEE) / (101 * (1 + FEE)) - 1)
        self.assertEqual(val["BREAKOUT"], val["VCB"])


def rd_test_features():
    from feedback_store import FEATURES

    return FEATURES


class ForwardBook(unittest.TestCase):
    """Synthetic fixtures are isolated from both ledgers and from published statistics."""

    def setUp(self):
        from feedback_store import decision, FEATURES, settlement, digest
        import research_race as race
        from test_feedback import BAR
        from unittest.mock import patch

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "feedback_v1"
        self.desk = self.root / "research_v1" / "desk"
        self.day = d = "2026-12-28"
        self.target = t = window(d, 1)[0]
        self.seen = t + "T17:00:00Z"
        cutoff = d + "T16:17:00Z"
        names = list("ABCD")
        radar = dict(
            session=d,
            requested=4,
            generated_utc=cutoff,
            version="test",
            market_return=-0.01,
            regime=rd.CHOP,
            selection_audit=dict(weights=race.WEIGHTS),
            rules={},
            candidates=[
                dict(
                    symbol=s,
                    score=10 - i,
                    close_try=10.0,
                    median_turnover_try=1e8,
                    relative_20=0.01,
                )
                for i, s in enumerate(names)
            ],
        )
        cohort = dict(session=d, published=cutoff, strategies={"BASE": names[:3]}, items=[])
        raw = {
            s: dict(
                rank=i + 1,
                failed=[],
                features=dict(dict.fromkeys(FEATURES, i * 0.02), close_try=10.0),
            )
            for i, s in enumerate(names)
        }
        self.pred = decision(radar, raw, {}, cohort, d + "T16:18:00Z")
        freeze(self.src / f"prediction-{d}.json.gz", self.pred)
        slots = {s: dict(BAR, prev=10.0) for s in names}
        m = dict(
            day=d,
            seen=cutoff,
            bars={s: dict(b, c=10.0, cc=10.0) for s, b in slots.items()},
            digest="day",
            benchmark=[100.0, 101.0],
        )
        freeze(self.src / f"market-{d}.json.gz", m)
        rd.write(self.desk.parent / "index.json", dict(day=d, run=self.pred["run"], issues=[]))
        mats = ({d: dict(state=rd.CHOP, n=4)}, {}, {"c": names})
        with (
            patch.object(rd, "price_path", return_value=mats),
            patch.object(
                rd, "timing", return_value=dict(atr=0.5, c=10.0, prior_high=10.5, entry=60.0)
            ),
        ):
            rd.daily(self.root, None, radar, [], seen=d + "T16:19:00Z")
            # Same-day rerun reads the first sealed intent.
            rd.daily(self.root, None, radar, [], seen=d + "T16:20:00Z")
        self.plan = read(self.desk / f"plan-{d}.json.gz")
        self.market = dict(
            day=t, seen=self.seen, digest=digest(slots), bars=slots, benchmark=[100.0, 99.0]
        )
        self.batch = settlement(self.pred, 1, {t: self.market}, t, self.seen)

    def test_common_day_only_after_matching_close(self):
        from research_race import ALL, forward_report

        def progress():
            return forward_report(self.desk, self.target)

        self.assertEqual(progress()["paired"], 0)
        freeze(self.src / f"market-{self.target}.json.gz", self.market)
        rd.close_books(self.root, self.target, self.seen)
        self.assertEqual(progress()["pending"], [self.day])
        freeze(self.src / f"outcome-{self.day}-01.json.gz", self.batch)
        rd.close_books(self.root, self.target, self.seen)
        first = progress()
        rd.close_books(self.root, self.target, self.seen)
        self.assertEqual(progress(), first)
        self.assertEqual(first["down"], 1)
        self.assertEqual(set(first["models"]), set(ALL))
        self.assertEqual({m["paired"] for m in first["models"].values()}, {1})
        fill = read(self.desk / f"fill-{self.target}.json.gz")
        self.assertEqual(fill["race"]["books"]["BASE"]["symbols"], list("ABC"))
        self.assertEqual(self.plan["race"]["policy"]["fee"], FEE)
        self.assertTrue(
            all(r["sole"] and r["breakout"] and r["net"] > 0 for r in fill["review"]["rows"])
        )
        self.assertFalse(first["promoted"])

    def test_missing_capacity_is_not_a_zero_return_or_a_common_day(self):
        from feedback_store import settlement
        from research_race import forward_report

        self.market["bars"]["A"]["av"] = 1
        freeze(self.src / f"market-{self.target}.json.gz", self.market)
        batch = settlement(self.pred, 1, {self.target: self.market}, self.target, self.seen)
        freeze(self.src / f"outcome-{self.day}-01.json.gz", batch)
        rd.close_books(self.root, self.target, self.seen)
        result = forward_report(self.desk, self.target)
        self.assertEqual(result["paired"], 0)
        self.assertEqual(result["incomplete"][self.day]["BASE"], "CAPACITY")
        self.assertIsNone(
            read(self.desk / f"fill-{self.target}.json.gz")["review"]["rows"][0]["net"]
        )

    def test_mismatches_fail_closed(self):
        from research_race import match, intent
        from copy import deepcopy

        for key in ("run", "snapshot", "day", "bar_digests"):
            with self.assertRaises(ValueError):
                match(self.plan, self.pred, dict(self.batch, **{key: "other"}), self.market)
        for key in ("fee", "slippage_bps"):
            bad = deepcopy(self.plan)
            bad["race"]["policy"][key] = 0.05
            with self.assertRaises(ValueError):
                match(bad, self.pred, self.batch, self.market)
        for bad in (dict(self.pred, evidence="ARCHIVED_DECISION"), dict(self.pred, weights={})):
            with self.assertRaises(ValueError):
                intent(bad)
        with self.assertRaises(ValueError):
            match(dict(self.plan, recorded=self.seen), self.pred, self.batch, self.market)

    def test_review_separates_overlapping_and_untradable_cases(self):
        self.plan["rows"][0]["risk"]["stock"].append("locked")
        self.market["bars"]["B"]["gross"] = True
        self.market["bars"]["C"].update(c=9.0, cc=9.0)
        del self.market["bars"]["D"]
        r = rd.distance_review(self.plan, self.market)["rows"]
        self.assertFalse(r[0]["sole"])
        self.assertIn("SINGLE_PRICE", r[0]["codes"])
        self.assertEqual(r[1]["status"], "GROSS_SETTLEMENT")
        self.assertIsNone(r[1]["net"])
        self.assertLess(r[2]["net"], 0.0)
        self.assertIsNone(r[3]["net"])
        self.assertIsNone(r[3]["breakout"])
