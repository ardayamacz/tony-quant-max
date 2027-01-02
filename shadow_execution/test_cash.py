from unittest import TestCase

from feedback_store import window

from .capacity import close_time, dates
from .cash import calibrate, choose, fixed


class Sizing(TestCase):
    def test_all_sizes(self):
        s = list("ABCDE")
        p = {k: {"up": 0.7, "net": 0.03, "loss": 0.05, "stop": 0.05} for k in s}
        for level, k in [(0.7, 5), (0.60, 3), (0.55, 1), (0.4, 0)]:
            c = {"state": "READY", "bins": {7: level}}
            self.assertEqual(choose(s, p, c, "RALLY"), k)
            self.assertEqual(choose(s, p, c, "SELL"), 0)
        self.assertEqual(choose(s, p, {"state": "COLLECTING"}, "DOWN"), 0)

    def test_reliability(self):
        a = []
        for d in dates("2026-12-30", 20):
            for u in [0, 1]:
                a.append(
                    {
                        "symbol": str(u),
                        "day": d,
                        "issued": close_time(d),
                        "available": close_time(window(d, 1)[0]),
                        "prob": 0.8 if u else 0.2,
                        "up": u,
                    }
                )
        self.assertEqual(calibrate(a, a[-1]["available"])["state"], "COLLECTING")
        self.assertEqual(calibrate(a, close_time("2027-01-01"))["state"], "READY")
        self.assertEqual(
            calibrate([dict(t, up=1 - t["up"]) for t in a], close_time("2027-01-01"))["state"],
            "UNSKILLED",
        )
        with self.assertRaises(ValueError):
            calibrate(a + a, close_time("2027-01-01"))

    def test_replay(self):
        x = fixed()
        self.assertAlmostEqual(x["5"]["net"], 0.05091535422580651)
        self.assertEqual(x["0"]["net"], 0.0)
        self.assertAlmostEqual(x["1"]["average_invested"], 0.36)
