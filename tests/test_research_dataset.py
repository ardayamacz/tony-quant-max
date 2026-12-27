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


class EvidenceControls(unittest.TestCase):
    def test_preserve_legacy_counts_without_forward_credit(self):
        from learning_cycle import weekly_errors, eligible

        cutoff = "2026-12-26T07:47:10.462705+00:00"
        rows = list(samples(ROOT, cutoff))
        summary = weekly_errors(ROOT, rows, "2026-12-25", cutoff)
        self.assertEqual(summary["errors"], dict(FN_CANDIDATE=50, FP=2, CAPACITY=13, TN=63, TP=7))
        self.assertFalse(any(map(eligible, rows)))
        self.assertTrue(all(r["codes"] for r in summary["labels"]))
        self.assertEqual(sum("CAPACITY" in r["codes"] for r in summary["labels"]), 13)
        self.assertEqual(
            sum(
                "DOWN_HIT_RATE" in r["codes"] and r["error"] == "FN_CANDIDATE"
                for r in summary["labels"]
            ),
            35,
        )

    def test_risk_labels_are_evidence_based(self):
        from decision_dataset import reasons
        from selection_watch import load

        replay = load(ROOT / AREA / "offline/desk-replay.json")
        labels = {r["symbol"]: reasons({}, {}, r) for r in replay["rows"]}
        self.assertEqual(sum("PRIOR_HIGH_DISTANCE" in v for v in labels.values()), 6)
        self.assertIn("SINGLE_PRICE", labels["RTALB.IS"])
        self.assertEqual(
            reasons(dict(failed=["regime", "entry", "not_fresh"]), {}),
            ["DATA_MISSING", "ENTRY_TIMING", "REGIME"],
        )

    def test_late_revision_never_enters_previous_cut(self):
        from feedback_store import freeze, settlement, digest
        from selection_watch import write
        from test_feedback import prediction, market, D, E, U

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "feedback_v1"
            p = prediction()
            freeze(src / f"prediction-{D}.json.gz", p)
            original = settlement(p, 1, market(), E, U)
            freeze(src / f"outcome-{D}-01.json.gz", original)
            # Source identity and decision-day index are checked by build().
            second = deepcopy(p)
            second.update(day=E, recorded=U, cutoff=U, target=next_session(date.fromisoformat(E)))
            freeze(src / f"prediction-{E}.json.gz", second)
            info = dict(day=E, run=p["run"], seen="2026-12-22T17:15:00Z", issues=[])
            write(root / "feedback.json", info)
            build(root)
            correction = deepcopy(original)
            late = "2026-12-23T18:00:00Z"
            correction.update(seen=late, reason="synthetic fixture", supersedes=digest(original))
            correction["rows"][0]["status"] = "LOCKED"
            freeze(src / f"correction-{D}-01-001.json.gz", correction)
            self.assertEqual(len(list(samples(root, late))), 1)
            later = "2026-12-23T18:00:01Z"
            with self.assertRaises(ValueError):
                list(samples(root, later))
            write(root / "feedback.json", dict(info, seen=later), replace=True)
            build(root)
            self.assertEqual(list(samples(root, later)), [])
            self.assertEqual(len(list(samples(root, late))), 1)
            self.assertEqual(len(list((root / AREA / "dataset").glob("*.gz"))), 2)

    def test_rewritten_or_missing_sealed_record_fails(self):
        import shutil
        from ops_xtony import evidence_archive

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for directory in ("feedback_v1", AREA):
                shutil.copytree(ROOT / directory, root / directory)
            for name in ("feedback.json", "decision_watch.json"):
                shutil.copy(ROOT / name, root)
            original = evidence_archive(root)
            self.assertEqual(evidence_archive(root, seal=True), original)
            f = root / "feedback_v1/prediction-2026-12-25.json.gz"
            f.write_bytes(f.read_bytes() + b"unexpected")
            with self.assertRaises(ValueError):
                evidence_archive(root, seal=True)
            f.unlink()
            with self.assertRaises(ValueError):
                evidence_archive(root)

    def test_locked_champion_and_isolated_rollback(self):
        from feedback_store import digest, freeze, read
        from selection_watch import write, load
        from xtony import WEIGHTS

        ev = dict(
            evidence="TRUE_FORWARD",
            paired=60,
            down=20,
            changed=20,
            ci=[0.001, 0.02],
            p_adjusted=0.05,
            regimes=["QUIET_TREND", "MEAN_REVERT_CHOP"],
            oos=True,
            independent=True,
            approved=True,
            risk_ok=True,
            multiple_tests=True,
        )
        self.assertTrue(race.qualifies(ev))
        for k, v in (
            ("evidence", "REPLAY"),
            ("paired", 59),
            ("down", 19),
            ("changed", 19),
            ("ci", [0.0, 0.01]),
            ("ci", [0.02, 0.01]),
            ("regimes", ["UNKNOWN", "QUIET_TREND"]),
            ("p_adjusted", 0.051),
            ("p_adjusted", float("nan")),
            ("p_adjusted", False),
            ("multiple_tests", False),
            ("independent", False),
            ("risk_ok", False),
            ("oos", False),
        ):
            self.assertFalse(race.qualifies(dict(ev, **{k: v})), k)
        with self.assertRaisesRegex(ValueError, "locked champion"):
            race.transition("CHALLENGER", "CHAMPION", ev)
        # Exercise a registry pointer rollback offline, with no promotion path in production.
        baseline = dict(model="BASE-3", weights=dict(WEIGHTS))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            backup = path / "baseline.json.gz"
            pointer = path / "active.json"
            freeze(backup, baseline)
            write(pointer, baseline)
            write(pointer, dict(model="DRILL", state="CHAMPION"), replace=True)
            self.assertNotEqual(load(pointer), baseline)
            write(pointer, read(backup), replace=True)
            self.assertEqual(digest(load(pointer)), digest(baseline))
        self.assertEqual(WEIGHTS, baseline["weights"])

    def test_no_daily_fit_or_archived_training(self):
        from feedback_research import challenger
        from feedback_store import window, FEATURES
        from unittest.mock import patch

        days = window("2026-01-02", 103)
        rows = []
        for d, t in zip(days, days[1:]):
            rows.append(
                dict(
                    id=d,
                    source="TRUE_FORWARD",
                    day=d,
                    target=t,
                    cutoff=d + "T17:00:00Z",
                    recorded=d + "T17:01:00Z",
                    failed=[],
                    features=dict.fromkeys(FEATURES, 0.1),
                    outcomes={
                        1: dict(
                            n=1,
                            status="PROXY",
                            end=t,
                            open=10.0,
                            capacity=1e6,
                            available=t + "T17:10:00Z",
                        )
                    },
                )
            )
        with patch("feedback_research.fit") as fit:
            at = "2026-12-25T17:00:00Z"
            self.assertEqual(challenger(rows, at, offline=False)["days"], 102)
            self.assertEqual(challenger(rows[:-1], at, offline=True)["days"], 101)
            self.assertEqual(
                challenger([dict(r, source="ARCHIVED_DECISION") for r in rows], at)["days"], 0
            )
            rows[0]["outcomes"][1]["available"] = days[62] + "T18:00:00Z"
            self.assertEqual(challenger(rows, at, offline=True)["status"], "COLLECTING")
            fit.assert_not_called()

    def test_backfill_older_than_26_sessions_and_missing_index(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        import pandas as pd
        from feedback_store import collect, freeze, window, settle, read
        from feedback_xtony import prepare
        from test_feedback import prediction, market, D, E

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "feedback_v1"
            freeze(folder / f"prediction-{D}.json.gz", prediction())
            missing = market()[E]
            del missing["benchmark"]
            core = SimpleNamespace(CFG={"benchmark": "INDEX"}, load=lambda *a: pd.DataFrame())
            with patch("feedback_xtony.collect", return_value=({E: missing}, [])):
                m, issues = prepare(None, core, root, E)
            self.assertEqual(issues, [[E, "MISSING_INDEX"]])
            self.assertNotIn(E, m)
            self.assertFalse((folder / f"market-{E}.json.gz").exists())
            later = window(D, 32)[-1]
            calls = []

            def fetch(day):
                calls.append(day)
                if day == E:
                    return market()[day]
                return dict(
                    day=day, seen=day + "T17:00:00Z", bars={}, benchmark=[1.0, 1.0], digest=day
                )

            markets, _ = collect(folder, later, fetch)
            self.assertIn(E, calls)
            stamp = later + "T17:01:00Z"
            settle(folder, markets, later, stamp)
            self.assertEqual(read(folder / f"outcome-{D}-01.json.gz")["seen"], stamp)
