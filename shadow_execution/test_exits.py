from unittest import TestCase

from .exits import evaluate, replay


class Stops(TestCase):
    def test_record(self):
        data = evaluate({})
        self.assertEqual((len(data["rows"]), data["flips"], data["protected"]), (50, 6, 10))
        self.assertEqual(data["comparisons"]["atr"]["n"], 7)
        self.assertIsNone(data["comparisons"]["delay"]["delta"])

    def test_grace_and_gap(self):
        path = [[595, 100, 100, 100, 100], [609, 100, 100, 95, 98], [610, 97, 104, 96, 100]]
        r = replay(path, 100, 100, "delay")
        self.assertEqual(r["events"], [(610, -1, 1, 97), (610, -2, 2, 97)])
        self.assertEqual(r["remaining"], 0)

    def test_shift_next_bar(self):
        path = [[595, 100, 103, 99.5, 102], [600, 102, 102.5, 101, 101]]
        t = replay(path, 100, 101, "trail")
        self.assertEqual(t["events"][0][:3], (595, 200, 1))
        self.assertEqual(t["events"][1][0], 600)
        self.assertFalse(replay(path, 100, 101, "standard")["stopped"])

    def test_ambiguity(self):
        path = [[595, 100, 107, 97, 104]]
        self.assertEqual(replay(path, 100, 104, "standard")["events"][0][1], -1)
        with self.assertRaises(ValueError):
            replay(path, 100, 104, "atr")
        self.assertFalse(replay(path, 100, 104, "atr", 0.08)["stopped"])

    def test_corrupt(self):
        with self.assertRaises(ValueError):
            evaluate({"2026-12-16": {"HRKET.IS": [[595, 10, 10, 10, 10, 0]]}})
