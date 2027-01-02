from unittest import TestCase

from feedback_store import window

from .capacity import close_time, dates
from .ensemble import HEADS, historical, orders, performance


class Weighting(TestCase):
    def test_reliability(self):
        a = [
            {
                "day": d,
                "available": close_time(window(d, 1)[0]),
                "net": dict(zip(HEADS, [0.01, 0.03, -0.01, 0.0])),
            }
            for d in dates("2026-12-29", 20)
        ]
        self.assertFalse(performance(a, close_time("2026-12-30"))["active"])
        w = performance(a, close_time("2026-12-31"))
        self.assertTrue(w["active"])
        self.assertAlmostEqual(sum(w["weights"].values()), 1)
        self.assertGreater(w["weights"]["net"], w["weights"]["risk"])
        z = a + [{"day": "2026-12-31", "available": close_time("2027-01-04"), "net": {"up": 0.99}}]
        self.assertEqual(performance(z, close_time("2026-12-31")), w)
        self.assertFalse(
            performance(a[:-1] + [dict(a[-1], net={})], close_time("2026-12-31"))["active"]
        )

    def test_inputs(self):
        p = {
            s: {"up": i / 10, "loss": 0.2 - i / 100, "net": i / 100, "stop": 0.3, "rank": i}
            for i, s in enumerate("ABCDEF")
        }
        o = orders(p, dict.fromkeys(HEADS, 0.25))
        self.assertEqual(o["weighted"], o["equal"])
        self.assertEqual(o["weighted"], list("FEDCB"))

    def test_offline(self):
        z = historical()
        self.assertEqual(z["matched"], 15)
        self.assertTrue(all(x["used"] >= 20 for x in z["rows"] if x["active"]))
