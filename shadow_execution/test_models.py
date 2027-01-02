import unittest
from copy import deepcopy

from .capacity import close_time, dates
from .models import CORE, audit, research, run, scores, targets, window


def generated():
    result = []
    for j, d in enumerate(dates("2026-12-30", 102)):
        t = window(d, 1)[0]
        for i in range(10):
            n = (i - 4.5) / 100
            y = {
                "entry_day": t,
                "end": t,
                "status": "PROXY",
                "available": close_time(t),
                "mae": min(0, n),
                "mfe": max(0, n),
                "open": 100,
                "close": 100 + 100 * n,
                "net": n - 0.002,
                "bm": 0.002,
            }
            result.append(
                {
                    "day": d,
                    "symbol": str(i),
                    "cutoff": close_time(d),
                    "x": [(j + i * k) % 11 / 10 for k in range(len(CORE))],
                    "outcomes": {1: y},
                }
            )
    return result


class FourGoals(unittest.TestCase):
    def test_frozen(self):
        d, m = run()
        self.assertEqual((d["days"], d["labels"], d["needs"]), (2, 669, 102))
        self.assertIsNone(m)
        self.assertFalse(d["qualifies"])

    def test_barrier(self):
        a = generated()[0]
        self.assertEqual(targets(a)["loss"], 1)
        self.assertEqual(targets(a)["stop"], 1)
        a["outcomes"][1]["mfe"] = 0.08
        self.assertIsNone(targets(a)["stop"])

    def test_late(self):
        r = generated()
        with self.assertRaises(ValueError):
            audit(r, r[-1]["outcomes"][1]["available"])
        with self.assertRaises(ValueError):
            audit([r[0], r[0]], "2027-01-01T00:00:00Z")

    def test_chronological_fit(self):
        r = generated()
        at = "2027-01-01T00:00:00Z"
        cut = lambda ts: [x for x in r if x["outcomes"][1]["available"] < ts]
        z, m = research(r, at, cut)
        self.assertEqual([len(z["split"][s]) for s in ["train", "validation", "oos"]], [60, 20, 20])
        self.assertEqual(set(m), {"up", "net", "loss", "stop", "rank"})
        test = deepcopy(r[-10:])
        for t in test:
            t.pop("outcomes")
        self.assertEqual(scores(m, test), scores(m, r[-10:]))
        r[-1]["outcomes"][1]["net"] = -0.35
        z2, _ = research(r, at, cut)
        self.assertEqual(z["validation"], z2["validation"])
        self.assertNotEqual(z["oos"]["net"], z2["oos"]["net"])
        self.assertIsNone(research(r, at, lambda ts: [])[1])
