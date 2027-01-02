from unittest import TestCase

from .diversify import ROOT, analyse, check, sectors


class Limits(TestCase):
    def test_group(self):
        rows = [
            {"symbol": s, "allocated": v} for s, v in [("A", 36000), ("B", 20000), ("C", 14000)]
        ]
        r = check(rows, dict.fromkeys("ABC", "F"), [], corr=False)
        self.assertEqual(r["cash"], 50000)
        self.assertEqual(r["rows"][1]["limits"], ["SECTOR_CAP"])

    def test_dependence(self):
        panel = [{s: {"c": 100 + i, "prev": 100, "v": 1} for s in "AB"} for i in range(20)]
        rows = [{"symbol": s, "allocated": 10000} for s in "AB"]
        self.assertEqual(check(rows, {}, panel, sector=False)["cash"], 90000)
        self.assertEqual(check(rows, {}, panel[:-1], sector=False)["cash"], 100000)
        self.assertEqual(check(rows, {}, panel)["cash"], 100000)

    def test_dated(self):
        with self.assertRaises(ValueError):
            sectors(ROOT, "2026-12-31", "2026-12-31T13:30:00+03:00")
        v = analyse()["2026-12-31"]
        self.assertEqual(v["combined"]["cash"], 16000)
        self.assertEqual(v["after_capacity"]["cash"], 16000)
