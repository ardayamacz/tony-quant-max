"""Independent day checks including the first close. No live output or network."""

from copy import deepcopy
from datetime import date
from random import Random
from unittest import TestCase
from unittest.mock import patch

from feedback_store import digest, read
from market_rules import trading_end
from shadow_follow.coverage import (
    MODES,
    closing_check,
    compact_check,
    decision_check,
    examine,
    source_check,
    volume_gate,
)
from shadow_follow.sensitivity import opportunity, panel_before
from weighted_book import market, verify_day
from weighted_sim import minute_proof, position

from .capacity import ROOT, close_time

D = "2026-12-30"
T = "2026-12-31"
Z = close_time(T)


def synthetic(bars):
    official = {
        "av": 9000,
        "cv": 9000,
        "bid": 100,
        "cc": 100,
        "ao": 100,
        "o": 100,
        "c": 100,
        "h": max(a[2] for a in bars),
        "l": min(a[3] for a in bars),
    }
    p = minute_proof(T, bars, official)
    r = {"proof": p, "weight": 36, **position(p, 100, 100)}
    return {"day": T}, r, official


class Evidence(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tape = verify_day(ROOT, T)
        cls.bulletin = market(ROOT, T)
        cls.source = read(ROOT / "technical_v1" / f"picks-{D}.json.gz")

    def test_two_sources(self):
        info = source_check(self.source, self.source["picks"])
        self.assertEqual(
            [info["common"], info["union"], len(info["different"])], [41, 48, 7]
        )
        self.assertEqual(info["disputed_picks"], [])
        self.assertFalse(info["single_source"])
        new = deepcopy(self.source)
        new["measures"]["sources"].pop()
        new["measures"]["blocked"] = sorted(new["measures"]["sources"][0]["active"])
        self.assertTrue(source_check(new, new["picks"])["single_source"])

    def test_reject_late_or_changed(self):
        for at, h in [("2026-12-30T15:00:00Z", digest(self.source)), (Z, "invalid")]:
            with self.assertRaises(ValueError):
                decision_check(ROOT, D, self.source["picks"], at, h)
        for bad in ("repeated", "late", "target"):
            z = deepcopy(self.source)
            src = z["measures"]["sources"]
            if bad == "repeated":
                src.append(deepcopy(src[0]))
            elif bad == "late":
                src[0]["seen"] = Z
            else:
                z["target"] = "2027-01-04"
            with self.assertRaises(ValueError):
                source_check(z, z["picks"])

    def test_actual_first_day_excluded_history(self):
        self.assertEqual(closing_check(ROOT, T, Z, {})["state"], "OUTSIDE_FORWARD")
        self.assertEqual(
            closing_check(ROOT, "2027-01-04", close_time("2027-01-04"), {})["state"],
            "MISSING_TAPE",
        )
        with self.assertRaises(ValueError):
            closing_check(ROOT, T, "2026-12-31T09:00:00+03:00", {})

    def test_first_close_diagnostic_only(self):
        # A test double in memory. The historical file is never changed.
        test = dict(self.tape, series="NEW")
        with patch("shadow_follow.coverage.verify_day", return_value=test):
            r = closing_check(ROOT, T, Z, {})
        x = compact_check(r)
        self.assertFalse(x["prior_shadow"] or x["promoted"])
        self.assertEqual((x["expected"], x["price_known"]["standard"]), (5, 5))
        self.assertEqual(
            (x["price_known"]["atr"], x["full_minutes"], x["common"]), (0, 0, 0)
        )
        self.assertTrue(all(v is None for v in x["price_means"].values()))
        self.assertEqual(x["conditions"], {"BLOCKED": 1, "NO_FLAG": 4})
        self.assertEqual(x["previous_sources"]["technical"], digest(self.source))

    def test_previous_shadow_or_mismatch(self):
        test = dict(self.tape, series="NEW")
        rec = {
            "day": D,
            "target": T,
            "issued": close_time(D),
            "technical": digest(self.source),
            "atr": dict.fromkeys(self.source["picks"], 0.04),
        }
        with patch("shadow_follow.coverage.verify_day", return_value=test):
            observed = closing_check(ROOT, T, Z, {D: rec})
            self.assertTrue(observed["prior_shadow"])
            self.assertEqual(compact_check(observed)["price_known"]["atr"], 5)
            for bad in (
                dict(rec, technical="stale"),
                dict(rec, issued=Z),
                dict(rec, day=T),
            ):
                with self.assertRaises(ValueError):
                    closing_check(ROOT, T, Z, {D: bad})
            test["rows"] = list(reversed(test["rows"]))
            with self.assertRaises(ValueError):
                closing_check(ROOT, T, Z, {D: rec})

    def test_late_tape_and_early_window(self):
        with (
            patch(
                "shadow_follow.coverage.verify_day",
                return_value=dict(self.tape, series="NEW", observed=Z),
            ),
            self.assertRaises(ValueError),
        ):
            closing_check(ROOT, T, Z, {})
        with self.assertRaises(ValueError):
            panel_before(dict(self.tape, day=D), {})

    def test_missing_quote_never_becomes_a_zero(self):
        z = examine(self.tape, {"error": "MISSING_0955"}, {})
        self.assertFalse(z["arms"])
        self.assertEqual(z["state"], "MISSING")

    def test_reject_wrong_minute_and_damaged_extrema(self):
        r = self.tape["rows"][0]
        b = self.bulletin["bars"][r["symbol"]]
        with self.assertRaises(ValueError):
            examine(self.tape, r, b, 0.02, [[595, 50, 50, 50, 50, 99]])
        for change in ({"last": 590}, {"count": 0}, {"sha256": "broken"}):
            with self.assertRaises(ValueError):
                examine(self.tape, dict(r, proof={**r["proof"], **change}), b)
        with self.assertRaises(ValueError):
            examine(self.tape, r, dict(b, h=b["h"] * 1.1))

    def test_bahkm_and_two_unmatched_cases(self):
        cases = [
            ("2026-12-17", "BAHKM.IS"),
            ("2026-12-17", "OZYSR.IS"),
            ("2026-12-25", "RTALB.IS"),
        ]
        for day, s in cases:
            x = verify_day(ROOT, day)
            r = next(q for q in x["rows"] if q["symbol"] == s)
            a = examine(x, r, market(ROOT, day)["bars"][s], 0.04)
            self.assertFalse(a["full"])
            self.assertEqual({m["basis"] for m in a["arms"].values()}, {"EXTREMA_ONLY"})
            if s == "BAHKM.IS":
                self.assertEqual(a["arms"]["standard"]["volume"]["state"], "UNKNOWN")

    def test_unseen_delay_retouch(self):
        bars = [
            [595, 100, 100, 100, 100, 99],
            [600, 100, 100, 97, 100, 99],
            [611, 100, 100, 98, 99, 40],
            [1079, 100, 100, 100, 100, 22],
        ]
        x, r, b = synthetic(bars)
        partial = examine(x, r, b)
        self.assertIsNone(partial["arms"]["delay"]["net"])
        full = examine(x, r, b, bars=bars)
        self.assertLess(full["arms"]["delay"]["net"], 0)
        self.assertIsNone(full["arms"]["atr"]["net"])

    def test_trail_cannot_assume_missing_minute(self):
        bars = [
            [595, 100, 100, 100, 100, 150],
            [605, 100, 103, 100, 103, 90],
            [609, 102, 102, 100, 101, 90],
            [1079, 100, 100, 100, 100, 2],
        ]
        x, r, b = synthetic(bars)
        a = examine(x, r, b)
        self.assertIsNone(a["arms"]["trail"]["net"])
        self.assertIsNotNone(a["arms"]["delay"]["net"])
        self.assertEqual(a["arms"]["standard"]["volume"]["state"], "UNKNOWN")

    def test_grouped_and_uneven_lot_volume(self):
        end = trading_end(date.fromisoformat(T))
        events = [(615, -1, 1, 99), (615, -2, 2, 98)]
        bars = [[615, 100, 100, 98, 99, 75]]
        self.assertEqual(volume_gate(events, 90, bars, end)["state"], "SHORT")
        self.assertEqual(volume_gate(events[:1], 226, bars, end)["state"], "ROUNDING")
        self.assertEqual(volume_gate(events[:1], 224, bars, end)["state"], "COVERED")
        self.assertEqual(volume_gate([], 90, None, end)["state"], "NO_SALE")
        self.assertEqual(volume_gate(events, 90, None, end)["state"], "UNKNOWN")
        self.assertEqual(volume_gate(events, 90, bars, 615)["state"], "UNKNOWN")
        self.assertEqual(
            volume_gate(
                [(649, -1, 1, 12.92)], 382, [[649, 12.92, 12.92, 12.92, 12.92, 81]], end
            )["state"],
            "SHORT",
        )

    def test_generated_paths_cannot_certify_a_wrong_trade(self):
        rng = Random(9308)
        counts = dict.fromkeys(MODES, 0)
        for _ in range(360):
            bars = [[595, 100, 100, 100, 100, 200]]
            cur = 100
            for t in [*range(600, 621), 635, 730, 1079]:
                p = cur + rng.choice([-1, 0, 0, 0, 1])
                cur = p + rng.choice([-1, 0, 0, 0, 1])
                bars.append(
                    [
                        t,
                        p,
                        max(cur, p) + rng.randrange(2),
                        min(cur, p) - rng.randrange(2),
                        cur,
                        1200,
                    ]
                )
            x, r, b = synthetic(bars)
            # examine() compares each non-ambiguous event list to the complete path.
            a = examine(x, r, b, 0.04, bars)
            for m in MODES:
                counts[m] += a["arms"][m]["gap"] is None
        self.assertEqual((counts["standard"], counts["atr"]), (360, 360))
        for m in ("delay", "trail"):
            self.assertTrue(0 < counts[m] < 360)

    def test_net_and_cash_kept_apart(self):
        z = [
            {
                "day": T,
                "symbol": s,
                "weight": w,
                "pass_flat": f,
                "pass_sized": n,
                "standard": p,
                "pnl": w * 1000 * p,
            }
            for s, w, f, n, p in (
                ("A", 36, True, False, 0.01),
                ("B", 28, True, False, -0.01),
                ("C", 5, False, True, 0.03),
            )
        ]
        out = opportunity(z, [D, T])
        self.assertAlmostEqual(out["groups"]["extra_skips"]["skipped_net"], 80)
        self.assertEqual(out["groups"]["reinstated"]["count"], 1)
        self.assertAlmostEqual(out["basket"]["sized"]["net"], 0.0015)
        self.assertEqual(out["basket"]["sized"]["active"], 1)
