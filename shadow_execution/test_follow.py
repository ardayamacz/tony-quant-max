"""Small deterministic contracts for follow-up audit and frozen monitoring."""

import json
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from feedback_store import digest, read
from shadow_execution import audit, forward
from shadow_execution.capacity import ASOF, REFERENCE_DAY, ROOT, close_time
from shadow_follow.history import cash, compare, inputs, liquidity
from shadow_follow.monitor import binary, opportunity, paired_plan, path_stats, score
from shadow_follow.receipt import certify, match

D = "2026-12-30"
T = REFERENCE_DAY


def sample():
    codes = list("ABCDE")
    r = {
        "day": D,
        "kind": "SHADOW",
        "issued": close_time(D),
        "target": T,
        "ml": {"days": 102, "state": "SHADOW_FIT", "promoted": False},
        "plans": {},
        "weights": {"active": False},
        "lab": {"capture": {"inputs": {k: {"id": k} for k in codes}}},
        "predictions": {
            s: {
                "up": 0.7,
                "loss": 0.21 if i == 0 else 0.03,
                "stop": 0.3,
                "net": 0.01,
                "rank": i,
            }
            for i, s in enumerate(codes)
        },
    }
    q = {
        s: {
            "symbol": s,
            "id": s,
            "entry_day": T,
            "end": T,
            "n": 1,
            "available": close_time(T),
            "status": "PROXY",
            "open": 100,
            "close": 96 + i * 2,
            "net": -0.04 + i * 0.02,
            "bm": 0,
            "capacity": 1200,
            "mae": -0.05 if i == 0 else 0,
            "mfe": 0.08 if i == 0 else 0.01,
        }
        for i, s in enumerate(codes)
    }
    return {D: r}, {D: q}


class Follow(TestCase):
    def test_metrics(self):
        z = score(*sample(), {}, ASOF)
        self.assertEqual(z["observations"], 5)
        self.assertEqual(z["loss"]["events"], 1)
        self.assertEqual(z["loss"]["auc"], 1)
        self.assertEqual(z["loss"]["precision"], 1)
        self.assertEqual(z["top5_overlap"], 1)
        self.assertEqual(z["ambiguous_stop"], 1)
        self.assertEqual(z["stop_touch"]["n"], 4)
        self.assertIsNone(z["stop_touch"]["auc"])
        self.assertAlmostEqual(z["rank_ic"], 1.0)

    def test_after_cutoff(self):
        b, q = sample()
        z = score(b, q, {}, close_time(T))
        self.assertEqual(z["pending"], 5)
        self.assertIsNone(z["net_mae"])
        self.assertEqual(z["rank_days"], 0)
        self.assertEqual(z["loss"]["n"], 0)

    def test_wrong_symbol_and_early(self):
        for field, value in [
            ("id", "X"),
            ("n", 5),
            ("available", close_time(D)),
            ("entry_day", D),
        ]:
            b, q = sample()
            q[D]["A"][field] = value
            with self.assertRaises(ValueError):
                score(b, q, {}, ASOF)

    def test_capacity_and_incomplete(self):
        b, q = sample()
        q[D]["A"]["capacity"] = 0
        z = score(b, q, {}, ASOF)
        self.assertEqual(z["unusable"], 1)
        self.assertIsNone(z["top5_overlap"])
        self.assertIsNone(z["loss"]["auc"])

    def test_collecting(self):
        b, q = sample()
        b[D]["ml"]["days"] = 2
        with self.assertRaises(ValueError):
            score(b, q, {}, ASOF)
        z = score({}, q, {}, ASOF)
        self.assertFalse(z["promoted"])
        self.assertIsNone(z["weights_active"]["delta_mean"])

    def test_tied(self):
        self.assertAlmostEqual(binary([(0.5, 0), (0.5, 1)], 0.5)["auc"], 0.5)
        with self.assertRaises(ValueError):
            binary([(1.1, 0)], 0.5)

    def test_cash_keeps_rank(self):
        rows = [
            {
                "day": D,
                "rank": 1,
                "weight": 36,
                "archive_net": 0.30,
                "old": "BLOCKED",
                "status": "BLOCKED",
            },
            {
                "day": D,
                "rank": 2,
                "weight": 28,
                "archive_net": -0.01,
                "old": "NO_FLAG",
                "status": "NO_FLAG",
            },
        ]
        z = cash([dict(r, symbol=str(r["rank"])) for r in rows], "archive_net")
        self.assertEqual(z["strict"][1]["count"], 0)
        self.assertAlmostEqual(z["minus11"][5]["net"], -0.0028)
        self.assertAlmostEqual(z["strict"][3]["dd"], -0.0028)
        self.assertEqual(z["strict"][3]["daily"][0]["amount"], 28000)

    def test_experiment_pairs(self):
        b, _ = sample()
        for k in ["equal", "weighted"]:
            b[D]["plans"][k] = {"rows": []}
        obs = {
            D: {
                k: {"net": 0.02 if k == "weighted" else 0.01, "orders": 1, "errors": []}
                for k in ["equal", "weighted"]
            }
        }

        def evaluate():
            return paired_plan(b, obs, "equal", "weighted", active=True)

        self.assertEqual(evaluate()["matched"], 0)
        b[D]["weights"]["active"] = True
        self.assertAlmostEqual(evaluate()["delta_mean"], 0.01)
        obs[D]["equal"]["orders"] = 0
        self.assertEqual(evaluate()["no_common_trade"], 1)
        obs[D]["equal"]["net"] = None
        self.assertEqual(evaluate()["missing"], 1)

    def test_drawdown(self):
        self.assertIsNone(path_stats([])["dd"])
        self.assertAlmostEqual(path_stats([0.02, -0.05, 0.03])["dd"], -0.05)

    def test_only_reconciled(self):
        with TemporaryDirectory() as t:
            (Path(t) / "paths.json.gz").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                inputs(Path(t), "paths")
        with self.assertRaises(ValueError):
            compare([{"atr": None, "day": D, "standard": 0}])

    def test_two_excluded_gains(self):
        scenario = liquidity(None)[D]
        r = {
            "day": D,
            "target": T,
            "issued": close_time(D),
            "at": close_time(D),
            "plans": {"birlesik5": scenario["base"]},
            "atr": {},
            "technical": digest(read(ROOT / "technical_v1/picks-2026-12-30.json.gz")),
        }
        a = opportunity(ROOT, {D: r}, T, ASOF)
        self.assertEqual((a["capacity_exclusions"], a["measurable_skips"]), (3, 2))
        self.assertAlmostEqual(a["skipped_gains"], 1688.49150849, places=5)
        self.assertEqual(opportunity(ROOT, {}, T, ASOF)["state"], "NO_PRIOR_SHADOW")
        with self.assertRaises(ValueError):
            opportunity(ROOT, {D: dict(r, technical="missing")}, T, ASOF)

    def test_receipt(self):
        class Clock(datetime):
            @classmethod
            def now(cls, tz):
                return datetime.fromisoformat("2026-12-31T21:00:00+03:00").astimezone(
                    tz
                )

        with (
            TemporaryDirectory() as tmp,
            patch.object(forward, "datetime", Clock),
            patch.object(forward, "HOME", Path(tmp) / "observations"),
            patch.object(forward, "__file__", str(Path(tmp) / "forward.py")),
            patch("shadow_follow.receipt.HOME", Path(tmp) / "observations"),
        ):
            item = forward.close()
            info = json.loads((ROOT / "feedback.json").read_bytes())
            ml = json.loads((ROOT / "adaptive_ml_v1/status.json").read_bytes())
            summary = audit.brief(item)
            self.assertFalse(summary["promoted"])
            self.assertEqual(summary["tracking"]["days"], 0)
            self.assertEqual(summary["execution_review"]["state"], "NO_PRIOR_SHADOW")
            self.assertTrue(
                all(k in item["plans"] for k in ["sector5", "correlation5", "limited5"])
            )
            f = Path(tmp) / "summary.json"
            f.write_text(json.dumps(summary))
            certify(f, T, "a" * 40)
            self.assertEqual(
                json.loads(f.read_text())["receipt"]["record_sha256"],
                sha256((forward.HOME / (T + ".json.gz")).read_bytes()).hexdigest(),
            )
            for delta in [{"promoted": True}, {"source_run": "X"}, {"day": D}]:
                with self.assertRaises(ValueError):
                    match(item, {**summary, **delta}, T, info, ml)
            self.assertIsNone(forward.close())
