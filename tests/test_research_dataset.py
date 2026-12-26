import unittest
import tempfile
from pathlib import Path
from copy import deepcopy
from datetime import date
from decision_dataset import AREA, ROOT, build, samples, target
from feedback_store import ledger, instant
import research_race as race
from market_rules import next_session
import numpy as np


class PointInTime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cut = "2026-12-26T07:47:10.462705+00:00"
        cls.r = next(
            r
            for r in ledger(ROOT / "feedback_v1", "2026-12-25", cls.cut)
            if r["selected"] and r["outcomes"].get(1, {}).get("net")
        )

    def test_unknown_cannot_enter_training(self):
        r = deepcopy(self.r)
        self.assertIsNone(target(r, 20, self.cut))
        r["outcomes"][1]["status"] = "PENDING"
        self.assertIsNone(target(r, 1, self.cut))

    def test_late_and_wrong_link(self):
        for field, val in [
            ("available", self.r["cutoff"]),
            ("id", "alien"),
            ("entry_day", "2026-12-21"),
        ]:
            r = deepcopy(self.r)
            r["outcomes"][1][field] = val
            with self.assertRaises(ValueError):
                target(r, 1, self.cut)

    def test_untradable_rally_is_not_false_negative(self):
        r = deepcopy(self.r)
        r["selected"] = False
        r["outcomes"][1]["status"] = "LOCKED"
        out = target(r, 1, self.cut)
        self.assertFalse(out["train"])
        self.assertEqual(out["error"], "EXECUTION")

    def test_descriptive_and_train_cutoffs(self):
        self.assertEqual(list(samples(ROOT, "2026-12-26T07:37:33.542129+00:00")), [])
        rows = list(samples(ROOT, self.cut))
        self.assertEqual(len(rows), 135)
        self.assertEqual(sum(x["selected"] for x in rows), 9)
        self.assertTrue(
            all(instant(x["y"]["available"]) < instant(self.cut) for x in rows)
        )

    def test_frozen_index_and_damage(self):
        import shutil

        with tempfile.TemporaryDirectory() as t:
            p = Path(t)
            shutil.copytree(ROOT / "feedback_v1", p / "feedback_v1")
            shutil.copy(ROOT / "feedback.json", p)
            i = build(p)
            f = p / AREA / "dataset" / i["parts"][0]["file"]
            before = f.stat().st_mtime_ns
            self.assertEqual(i, build(p))
            self.assertEqual(f.stat().st_mtime_ns, before)
            f.write_bytes(b"damaged")
            with self.assertRaises((ValueError, OSError)):
                build(p)


class Ranking(unittest.TestCase):
    def test_groups_purge(self):
        days = ["2026-05-05"]
        for _ in range(101):
            days.append(next_session(date.fromisoformat(days[-1])))
        p = race.splits(days + days[:10])
        self.assertEqual(list(map(len, p.values())), [60, 20, 20])
        self.assertTrue(set(p["train"]).isdisjoint(p["oos"]))
        with self.assertRaises(ValueError):
            race.splits(days[1:])

    def test_no_autopromotion(self):
        for e in [
            {},
            dict(approved=True, paired=30),
            dict(approved=True, paired=60, down=30, changed=25),
        ]:
            with self.assertRaises(ValueError):
                race.transition("CHALLENGER", "CHAMPION", e)
        self.assertEqual(race.transition("SHADOW", "QUARANTINED"), "QUARANTINED")
        self.assertEqual(race.transition("QUARANTINED", "RESEARCH"), "RESEARCH")

    def test_intervals_repeat(self):
        self.assertEqual(
            race.intervals([1, 2, -4, 5, 6], 13), race.intervals([1, 2, -4, 5, 6], 13)
        )
        np.testing.assert_array_equal(race.adaptive({}, []), race.PRIOR)
