"""No archival forecasts are written here. Fitting and simulated execution use fixtures only."""

import json
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from adaptive_ml.engine import archive
from adaptive_ml.inputs import training
from feedback_store import digest
from market_rules import net_return
from shadow_ml_lab.exits import bp_returns, paired, study
from shadow_ml_lab.features import augmented
from shadow_ml_lab.integration import planning, scorecard, snapshots, trace
from shadow_ml_lab.learn import assess, correct, examples, forecast, label_counts
from shadow_ml_lab.protocol import FEATURES, PROTOCOL, REGISTRY
from weighted_book import market, verify_day

from .capacity import ASOF, REFERENCE_DAY, ROOT, close_time
from .forward import build
from .test_models import generated


def fixture():
    rows = generated()
    for r in rows:
        y = r["outcomes"][1]
        y["net"] = net_return(y["open"], y["close"])
        r["id"] = r["day"] + "-" + r["symbol"]
        r["features"] = {"close_try": 98}
        y.update(id=r["id"], symbol=r["symbol"], n=1, hit=y["net"] > max(0, y["bm"]), capacity=300)
    raw = examples(rows, ASOF, {}, {})
    for r in raw:
        r["extra"] = {k: float(r["symbol"]) + j for j, k in enumerate(FEATURES)}
    return raw


class PriceEvidence(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = training(ROOT, REFERENCE_DAY, ASOF, archive(ROOT)[0])[0]

    def test_locked_clock_and_counts(self):
        data = examples(self.rows, ASOF, {}, {})
        with patch("shadow_ml_lab.learn.estimate", side_effect=AssertionError):
            status, m = assess(data, None)
        self.assertEqual((status["labels"], status["days"], status["needs"]), (669, 2, 102))
        self.assertEqual(status["by_decision"]["2026-12-30"]["positive_below_or_equal_index"], 140)
        self.assertEqual(status["by_decision"]["2026-12-29"]["positive_below_or_equal_index"], 6)
        ys = label_counts(data)
        self.assertEqual([ys[k]["positive"] for k in ("hit", "net", "severe")], [371, 517, 19])
        self.assertEqual(
            [ys[k]["observed"] for k in ("dip_recovery", "stop_recovery", "hold_edge")], [251, 0, 0]
        )
        self.assertFalse(any(r["extra"] for r in data))
        self.assertEqual(forecast(m, {}), ({}, {}))
        self.assertFalse(status["promoted"])

    def test_duplicate_premature_and_bad_outcome(self):
        r = self.rows[0]
        with self.assertRaises(ValueError):
            examples([r, r], ASOF, {}, {})
        with self.assertRaises(ValueError):
            examples([r], r["outcomes"][1]["available"], {}, {})
        for k, v in {
            "capacity": 0,
            "n": 3,
            "net": 999,
            "symbol": "OTHER",
            "status": "PARTIAL",
        }.items():
            bad = deepcopy(r)
            bad["outcomes"][1][k] = v
            with self.subTest(field=k), self.assertRaises(ValueError):
                examples([bad], ASOF, {}, {})

    def test_conditional_targets_and_real_prices_must_match(self):
        r = self.rows[0]
        d, s = r["day"], r["symbol"]
        y = r["outcomes"][1]
        inp = {"id": r["id"], "core": r["x"][:9], "extra": {}}
        frozen = {d: {"issued": close_time(d), "inputs": {s: inp}}}
        path = {
            "id": r["id"],
            "entry": y["open"],
            "close": y["close"],
            "stop_recovery": None,
            "hold_edge": 0.02,
            "seen": ASOF,
        }
        self.assertIsNone(examples([r], ASOF, frozen, {(d, s): path})[0]["y"]["hold_edge"])
        path["seen"] = y["available"]
        a = examples([r], ASOF, frozen, {(d, s): path})[0]["y"]
        self.assertEqual(a["hold_edge"], 0.02)
        self.assertIsNone(a["stop_recovery"])
        for k, v in {"entry": 0, "close": 0, "id": "other", "seen": close_time(d)}.items():
            with self.subTest(field=k), self.assertRaises(ValueError):
                examples([r], ASOF, frozen, {(d, s): {**path, k: v}})

    def test_capture_no_backfill_or_unobserved_substitution(self):
        d = REFERENCE_DAY
        with patch("shadow_execution.forward.freeze", side_effect=AssertionError):
            z = build(ROOT, d, close_time(d), {}, None)
        self.assertFalse(z["lab"]["orders"])
        self.assertFalse(z["lab"]["scores"])
        self.assertFalse(any(k.startswith("lab_") for k in z["plans"]))
        capture = z["lab"]["capture"]
        self.assertEqual(capture["context"]["valid_series"], 198)
        self.assertEqual(capture["context"]["coverage"]["consecutive_picks"], 195)
        self.assertEqual(set(capture["context"]["coverage"]), set(FEATURES))
        self.assertEqual(z["lab"]["protocol"], digest(REGISTRY))
        self.assertFalse(REGISTRY["live"] or REGISTRY["promotion"])
        z["issued"] = z["at"]
        frozen, paths = snapshots(ROOT, {d: z}, ASOF)
        self.assertEqual(len(frozen[d]["inputs"]), 198)
        self.assertFalse(paths)
        capture["input_hash"] = "wrong"
        with self.assertRaises(ValueError):
            snapshots(ROOT, {d: z}, ASOF)
        self.assertEqual(snapshots(ROOT, {d: {}}, ASOF), ({}, {}))

    def test_no_self_sector_and_no_fill_for_holes(self):
        a = {"o": 100, "c": 100, "h": 103, "l": 99.9, "v": 10, "prev": 100}
        panel = [{"A": dict(a), "B": dict(a)} for _ in range(20)]
        panel[-1]["A"]["c"] = 102
        names = ["A", "B"]
        sectors = {"A": "x", "B": "x"}
        extra, scope = augmented(names, panel, sectors, {})
        self.assertAlmostEqual(extra["A"]["sector_relative"], 0.02)
        self.assertIsNone(extra["A"]["dip_recovery_20"])
        self.assertEqual(scope["breadth"], 0.5)
        panel[3]["B"]["action"] = True
        extra, scope = augmented(names, panel, sectors, {})
        self.assertEqual(scope["valid_series"], 1)
        self.assertIsNone(extra["A"]["sector_relative"])
        self.assertIsNone(extra["B"]["extension_5"])

    def test_equal_costs_and_full_close(self):
        r = study()
        self.assertEqual(r["paths"], 0)
        self.assertEqual(r["without_path"], 50)
        self.assertEqual(r["policy_checked"]["positions"], 4)
        self.assertEqual(r["no_price_warning"]["positions"], 37)
        added = {a["symbol"] for a in r["details"] if a["flags"] == ["FULL_CLOSE_UNVERIFIED"]}
        self.assertEqual(added, {"USHOL.IS", "BAHKM.IS"})
        for bp in [0, 5, 10, 15]:
            self.assertAlmostEqual(bp_returns(100, 105, bp), net_return(100, 105, bp / 10000))
        s = r["all_price"]["by_bp"]["10"]
        self.assertAlmostEqual(s["stage_minus_hold"], -0.008994199925788789)
        self.assertGreater(s["worst_stage"], s["worst_hold"])
        self.assertEqual((s["lost_winner"], s["loss_cushioned"]), (6, 14))

    def test_wrong_paths_and_ambiguous_bars(self):
        x = verify_day(ROOT, REFERENCE_DAY)
        r = deepcopy(x["rows"][0])
        b = market(ROOT, REFERENCE_DAY)["bars"][r["symbol"]]
        with self.assertRaises(ValueError):
            paired(x, r, b, [[600, 1, 1, 1, 1, 1]])
        r["ties"] = ["10:11"]
        self.assertIn("ORDER_AMBIGUOUS", paired(x, r, b)["flags"])
        r["remaining"] += 1
        with self.assertRaises(ValueError):
            paired(x, r, b)


class SyntheticFit(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()
        cls.status, cls.models = assess(cls.data, lambda t: [r for r in cls.data if r["seen"] < t])

    def test_protocol_and_holes(self):
        self.assertEqual([len(d) for d in self.status["split"].values()], [60, 20, 20])
        self.assertEqual(len(self.status["feature_tests"]), 8)
        self.assertTrue({"hit", "net", "severe", "downside"} <= self.models.keys())
        self.assertFalse({"stop_recovery", "hold_edge"} & self.models.keys())
        for item in self.status["feature_tests"].values():
            self.assertEqual(item["test"]["core"]["n"], item["test"]["with_feature"]["n"])
            self.assertGreaterEqual(item["test"]["holm"], item["test"]["p"])
        short, _ = assess(self.data[:-10], None)
        self.assertEqual(short["state"], "COLLECTING")
        self.assertFalse(assess(self.data, lambda t: [])[1])
        with self.assertRaises(ValueError):
            assess(self.data, lambda t: [{**r, "seen": t} for r in self.data])

    def test_no_leak_from_last_outcome(self):
        rows = deepcopy(self.data)
        rows[-1]["y"]["net"] = -0.75
        for r in rows:
            r["extra"][FEATURES[0]] = None
        status, _ = assess(rows, lambda t: [r for r in rows if r["seen"] < t])
        self.assertEqual(status["validation"], self.status["validation"])
        self.assertNotEqual(status["hashes"]["test"], self.status["hashes"]["test"])
        self.assertNotEqual(status["test"]["net"], self.status["test"]["net"])
        self.assertEqual(status["feature_tests"][FEATURES[0]]["state"], "INSUFFICIENT_DATES")

    def test_family_size_and_ties(self):
        z = correct(
            {
                "a": {"state": "DIAGNOSTIC", "test": {"p": 0.002}},
                "b": {"state": "DIAGNOSTIC", "test": {"p": 0.002}},
                "c": {"state": "INSUFFICIENT_DATES"},
            }
        )
        self.assertEqual(z["a"]["test"]["holm"], 0.016)
        self.assertEqual(z["b"]["test"]["holm"], 0.016)

    def test_negative_utility_means_cash_without_replacement(self):
        inputs = {r["symbol"]: r for r in self.data[:10]}
        m = deepcopy(self.models)
        m["net"]["coef"] = [-0.02] + [0] * 9
        scores, orders = forecast(m, inputs)
        self.assertEqual(len(orders["hit_only"]), 5)
        self.assertEqual(orders["cash_if_nonpositive"], [])
        self.assertTrue(all(x["utility"] < 0 for x in scores.values()))
        self.assertTrue(all(len(x["drivers"]["net"]) == 3 for x in scores.values()))
        json.dumps([scores, orders, self.status], allow_nan=False)

    def test_unknown_and_cash_never_claim_an_advantage(self):
        lab = {
            "protocol": PROTOCOL,
            "references": {"BASE-3": ["A"], "BIRLESIK-1": ["B"]},
            "orders": {k: ["C"] for k in REGISTRY["comparisons"]},
        }
        plans = {}

        def add(k, names, *args):
            plans[k] = {
                "rows": [
                    {"symbol": n, "state": "PASS", "limits": [], "unverified": []} for n in names
                ]
            }

        planning(lab, add)
        self.assertEqual(len(plans), 11)
        results = {k: {"net": 0.03, "orders": 1} for k in plans}
        results["lab_ref_3"]["net"] = 0.01
        results["lab_cash_if_nonpositive_3"].update(orders=0, net=0.0)
        results["lab_hit_only_3"]["net"] = None
        plans["lab_hit_only_5"]["rows"][0]["unverified"] = ["METHOD_UNKNOWN"]
        d = "2026-12-30"
        book = {
            d: {
                "lab": lab,
                "day": d,
                "target": REFERENCE_DAY,
                "profile": {"regime": "RALLY"},
                "plans": plans,
            }
        }
        z = trace(book, {d: results})["summary"]["ALL"]
        self.assertAlmostEqual(z["lab_expected_net_3"]["mean_delta"], 0.02)
        self.assertAlmostEqual(z["lab_cash_if_nonpositive_3"]["including_cash_delta"], -0.01)
        self.assertIsNone(z["lab_hit_only_5"]["including_cash_delta"])
        for k in ["lab_hit_only_3", "lab_hit_only_5", "lab_cash_if_nonpositive_3"]:
            self.assertIsNone(z[k]["mean_delta"])
            self.assertEqual(z[k]["days"], 0)

    def test_scorecard_never_scores_preinstall_days(self):
        self.assertEqual(scorecard({}, self.data)["matched"], 0)
        first = self.data[0]
        d, s = first["day"], first["symbol"]
        lab = {
            "protocol": PROTOCOL,
            "status": self.status,
            "capture": {"inputs": {s: first}},
            "scores": {s: {"hit": 0.5, "net": 0.02}, "missing": {"hit": 0.2}},
        }
        score = scorecard({d: {"issued": close_time(d), "lab": lab}}, self.data)
        self.assertEqual((score["matched"], score["unavailable"]), (1, 1))
        self.assertAlmostEqual(score["metrics"]["hit"]["error"], 0.25)
