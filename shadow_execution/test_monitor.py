"""Offline validation. No trading, backfill, network or production writes."""

import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from feedback_store import digest
from shadow_ml_lab.exits import study
from shadow_ml_lab.integration import scorecard
from shadow_ml_lab.learn import RESPONSES, assess
from shadow_ml_lab.monitor import (
    VERSION,
    feature_report,
    forward_checks,
    issue,
    separation,
    targets,
)
from shadow_ml_lab.protocol import FEATURES, PROTOCOL
from shadow_ml_lab.reconcile import method, source
from shadow_ml_lab.recovery import forward_summary, groups, observation
from weighted_book import market, verify_day

from .audit import brief
from .capacity import ASOF, ROOT, close_time
from .capacity import REFERENCE_DAY as DAY
from .forward import build
from .test_ml_lab import fixture
from .ui_fixture import DB_FILE, ensure, verify_db
from .ui_fixture import ROOT as CHECKOUT


class LocalIndex(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((ROOT / "latest.json").read_bytes())

    def test_missing_db_cannot_be_created_by_reader(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(ValueError):
                ensure(root, self.report)
            self.assertFalse((root / DB_FILE).exists())

    def test_restore_only_missing_copy_and_reject_wrong_day(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            if not (CHECKOUT / ".git").exists():
                self.skipTest("not a Git checkout")
            gitdir = subprocess.check_output(
                ["git", "rev-parse", "--absolute-git-dir"], cwd=CHECKOUT, text=True
            ).strip()
            with patch.dict(os.environ, {"GIT_DIR": gitdir, "GIT_WORK_TREE": folder}):
                result = ensure(root, self.report, restore=True)
                self.assertEqual((result["bars"], result["day"]), (380, DAY))
                path = root / DB_FILE
                with self.assertRaises(ValueError):
                    verify_db(path, {**self.report, "session": "2027-01-04"})
                path.write_bytes(b"existing wrong data")
                with self.assertRaises(ValueError):
                    ensure(root, self.report, restore=True)
                self.assertEqual(path.read_bytes(), b"existing wrong data")

    def test_close_matches_with_sqlite_unavailable(self):
        at = close_time(DAY)
        standard = build(ROOT, DAY, at, {}, None)
        with patch("sqlite3.connect", side_effect=AssertionError("unexpected SQLite access")):
            other = build(ROOT, DAY, at, {}, None)
        self.assertEqual(digest(standard), digest(other))
        out = brief(dict(other, issued=at))
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)
        self.assertFalse(out["promoted"])
        lab = out["lab"]
        self.assertEqual(lab["scorecard"]["forecast_days"], 0)
        self.assertFalse(other["lab"]["factor_forecasts"])
        self.assertEqual({v["state"] for v in lab["features"].values()}, {"COLLECTING"})
        self.assertEqual(lab["execution"]["coverage"]["positions"], 0)


class StopEvidence(TestCase):
    @classmethod
    def setUpClass(cls):
        snapshot = json.loads((CHECKOUT / "shadow_ml_lab/december_review.json").read_bytes())
        if digest(snapshot["data"]) != snapshot["sha256"]:
            raise ValueError("bad reconciliation seal")
        cls.z = snapshot["data"]

    def test_original_and_expanded_are_separate(self):
        z = self.z
        orig, extended = z["original"], z["expanded"]
        self.assertEqual(orig["coverage"], extended["coverage"])
        self.assertEqual(
            orig["coverage"]["states"], {"UNVERIFIED": 35, "BLOCKED": 11, "NO_FLAG": 4}
        )
        self.assertEqual(orig["coverage"]["missing"], {"METHOD_UNKNOWN": 43, "VBTS_UNKNOWN": 45})
        self.assertEqual(z["later_reports_among_unverified"], {"0": 22, "1": 2, "2": 11})
        self.assertEqual(z["method_rechecked"], {"SI": 50})
        kap = z["retrospective"]
        self.assertEqual((kap["restricted"], kap["still_uncertain"]), (13, 22))
        self.assertEqual(len(kap["notice_ids"]), kap["restricted"])
        self.assertEqual((orig["paths"], extended["paths"], len(z["unmatched"])), (42, 47, 3))
        for group, n in [(orig, 8), (extended, 9)]:
            self.assertEqual([g["n"] for g in group["cohorts"].values()], [n, n])
        self.assertEqual(groups(z["events"]), extended["cohorts"])
        initial = [r for r in z["events"] if [r["day"], r["symbol"]] not in z["new_matching_paths"]]
        self.assertEqual(groups(initial), orig["cohorts"])
        self.assertEqual(orig["cohorts"]["positive"]["second_before"], 5)
        self.assertEqual(orig["cohorts"]["nonpositive"]["second_before"], 5)
        with self.assertRaises(ValueError):
            groups([initial[0], initial[0]])

    def test_event_proofs_and_ledger_returns(self):
        cases = {(r["day"], r["symbol"]): r for r in study()["details"]}
        for t in self.z["events"]:
            case = cases[t["day"], t["symbol"]]
            self.assertEqual(case["arms"]["10"]["hold"], t["close_net"])
            self.assertEqual(case["arms"]["10"]["stage"], t["staged_net"])
            book = verify_day(ROOT, t["day"])
            self.assertEqual(book["rows"][t["position"] - 1]["proof"]["sha256"], t["sha256"])

    def test_late_sources_do_not_establish_clearance(self):
        bar = market(ROOT, DAY)
        sym = "CRFSA.IS"
        self.assertEqual(method(bar, bar, sym), "SI")
        with self.assertRaises(ValueError):
            method(bar, {**bar, "digest": "changed"}, sym)
        edited = deepcopy(bar)
        edited["bars"][sym]["c"] += 0.1
        with self.assertRaises(ValueError):
            method(bar, edited, sym)
        with self.assertRaises(ValueError):
            source(CHECKOUT / "shadow_ml_lab/december_review.json", "wrong")

    def test_no_future_fill_for_missing_minutes(self):
        case = {
            "day": DAY,
            "symbol": "AA",
            "rank": 1,
            "first_stop": "10:00",
            "execution": {"state": "UNVERIFIED"},
            "arms": {"10": {"stage": -0.01, "hold": 0}},
            "path": {"recovered_minute": 601, "sha256": "fixture"},
        }
        row = {"events": [{"bp": -200, "at": "10:01"}], "entry": 100}
        bars = [
            [600, 99, 99, 98, 99, 2],
            [601, 99, 100, 99, 100, 2],
            [616, 101, 101, 101, 101, 0],
            [617, 101, 101, 101, 101, 1],
        ]
        x = observation(case, row, bars)
        self.assertFalse(x["second_stop_before"])
        self.assertTrue(x["second_stop_same_minute"])
        self.assertLess(x["at_regain"], 0)
        self.assertIsNone(x["at_15"])
        self.assertEqual(groups([x])["nonpositive"]["n"], 1)
        self.assertIsNone(observation({**case, "path": None}, row, None))

    def test_stops_without_full_paths_stay_unobserved(self):
        cases = [r for r in study()["details"] if r["day"] == DAY]
        result = forward_summary(
            {
                "2026-12-30": {
                    "target": DAY,
                    "expected": 5,
                    "cases": cases,
                    "events": [],
                    "state": "OBSERVED",
                }
            }
        )
        self.assertEqual(result["coverage"]["states"], {"NO_FLAG": 4, "BLOCKED": 1})
        self.assertEqual((result["unobserved_after_stop"], result["observed_later"]), (2, 0))
        self.assertEqual(result["all_stop_close"]["close_net_positive"], 1)
        self.assertEqual(result["cohorts"]["positive"]["n"], 0)


class ProspectiveOnly(TestCase):
    def test_auc_ties_risk_and_no_between_day_pairs(self):
        self.assertIsNone(separation([("a", 1, 4), ("b", 0, 1)])["auc"])
        self.assertEqual(separation([("a", 1, 4), ("a", 0, 4)])["auc"], 0.5)

        def pair(net, win):
            y = dict.fromkeys(RESPONSES, 1)
            y.update(net=net, hit=win, stop_recovery=None)
            return {"day": "a", "y": y}, {
                "hit": 0.7 if win else 0.3,
                "severe": 0.1 if win else 0.4,
                "stop_recovery": 0.1,
            }

        z = targets([pair(0.01, 0), pair(0.04, 1), pair(-0.01, 0)])
        self.assertEqual((z["net_positive"], z["beats"], z["lags"]), (2, 1, 1))
        self.assertEqual(len(z["by_target"]), 10)
        self.assertEqual(z["by_target"]["hit"]["auc"], 1)
        self.assertEqual(z["by_target"]["severe"]["auc"], 1)
        self.assertIsNone(z["by_target"]["stop_recovery"]["auc"])
        self.assertIsNone(z["by_target"]["net"]["auc"])

    def test_paired_factor_freeze_no_missing_substitution(self):
        data = fixture()
        status, _ = assess(data, lambda t: [r for r in data if r["seen"] < t])
        inputs = {r["symbol"]: deepcopy(r) for r in data[:2]}
        inputs["0"]["extra"][FEATURES[0]] = None
        with patch("shadow_ml_lab.monitor.estimate", side_effect=AssertionError):
            self.assertFalse(issue(data, {**status, "days": 101}, inputs))
        x = issue(data, status, inputs)
        self.assertEqual(len(x), 8)
        self.assertEqual(len(x[FEATURES[0]]["pairs"]), 1)
        self.assertEqual(len(x[FEATURES[1]]["pairs"]), 2)
        self.assertFalse(issue(data[:-10], status, inputs))

    def test_factor_time_alignment_week_blocks_and_holm(self):
        rows = [r for r in fixture() if r["symbol"] == "1"]
        key = FEATURES[0]
        book = {}
        for r in rows:
            d = r["day"]
            lab = {
                "protocol": PROTOCOL,
                "monitor": VERSION,
                "status": {"state": "SHADOW_FIT", "days": 102},
                "factor_forecasts": {key: {"pairs": {"1": [0.1, 0]}}},
                "capture": {"inputs": {"1": r}},
            }
            book[d] = {"issued": close_time(d), "lab": lab}
        result = forward_checks(book, rows, ASOF)
        self.assertEqual(result[key]["days"], 102)
        self.assertLess(result[key]["weeks"], 102)
        self.assertAlmostEqual(result[key]["test"]["holm"], 8 * result[key]["test"]["p"])
        self.assertIsNone(result[FEATURES[-1]]["mean_error_delta"])
        self.assertEqual(forward_checks(book, rows[:-1], ASOF)[key]["unavailable"], 1)
        with self.assertRaises(ValueError):
            forward_checks(book, rows + [rows[-1]], ASOF)
        book[rows[0]["day"]]["issued"] = rows[0]["seen"]
        with self.assertRaises(ValueError):
            forward_checks(book, rows, ASOF)

    def test_validation_reversal_never_promotes(self):
        status = {
            "feature_tests": {
                k: {
                    "days": {},
                    "state": "DIAGNOSTIC",
                    "validation": {"daily_error_delta": -0.01},
                    "test": {"daily_error_delta": 0.001},
                }
                for k in FEATURES
            }
        }
        results = feature_report(status, forward_checks({}, [], ASOF))
        self.assertEqual({r["state"] for r in results.values()}, {"OVERFIT_RISK"})
        self.assertFalse(scorecard({}, [])["positive_separation"]["net_positive"])
