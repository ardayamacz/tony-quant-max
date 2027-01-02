from unittest import TestCase

from .capacity import REFERENCE_DAY, ROOT, close_time
from .regimes import PROFILES, SCALE, plan, profile_scores
from .threshold import decision


class Regimes(TestCase):
    def test_dimensions(self):
        for name, w in PROFILES.items():
            self.assertAlmostEqual(sum(w), 1)
            rows = {"A": [0] * 9, "B": w}
            s = profile_scores(rows, name)
            self.assertGreater(s["B"], s["A"])

    def test_crash_volatility(self):
        from .threshold import regime

        for a, v, name in [
            (-0.03, 0.9, "SELL"),
            (-0.01, 0.1, "DOWN"),
            (0.04, 0.2, "RALLY"),
            (0, 0.9, "VOL"),
            (0.01, 0.2, "RANGE"),
        ]:
            self.assertEqual(regime(a, {"state": "CHOP", "vol_pct": v}), name)
        self.assertEqual(SCALE["VOL"], 0.5)
        self.assertEqual(profile_scores({"X": [0] * 9}, "SELL"), {})

    def test_no_lookahead(self):
        p, x, r = decision(ROOT, REFERENCE_DAY, close_time(REFERENCE_DAY))
        z = plan(p, x, r)
        self.assertEqual(z["scored"], 7)
        self.assertEqual(z["missing"], 0)
        with self.assertRaises(ValueError):
            decision(ROOT, REFERENCE_DAY, p["cutoff"])
