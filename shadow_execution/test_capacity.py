import unittest

from .capacity import (
    ASOF,
    REFERENCE_DAY,
    ROOT,
    close_time,
    count,
    history,
    lots,
    matches,
    reference,
    screen,
)


class Capacity(unittest.TestCase):
    def test_control(self):
        x = reference()
        self.assertEqual(list(x["passed"].values()), [198, 122, 137, 154, 192, 198])
        self.assertEqual([r["matches"] for r in x["reference"]["slots"]], [20, 18, 19, 20, 20])

    def test_no_substitution(self):
        b = {"o": 2, "c": 2, "ao": 2, "cc": 2, "av": 5000, "cv": 5000}
        p = [{"A": b, "B": dict(b, cv=20000, av=20000)}] * 20
        self.assertEqual(count(p, "A", 10000), 20)
        self.assertEqual(screen(p, ["A", "B"])["cash"], 72000)
        self.assertEqual(screen(p, ["A", "B"], 0.5)["cash"], 86000)
        self.assertEqual(screen(p[:-1], ["B"])["slots"][0]["state"], "MISSING")
        self.assertFalse(matches(dict(b, action="SPLIT"), 5000))
        self.assertFalse(matches(dict(b, cv=4999), 10000))
        self.assertEqual(lots(10000, 0.1), 100000)

    def test_dates(self):
        with self.assertRaises(ValueError):
            history(ROOT, REFERENCE_DAY, ASOF)
        self.assertFalse(any(history(ROOT, "2026-12-16", close_time("2026-12-16"))))
