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
