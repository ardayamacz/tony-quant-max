import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from .capacity import ASOF, REFERENCE_DAY, ROOT, close_time
from .forward import VERSION, archive, build, freeze, settle, settle_archive
from .models import research
from .test_models import generated


class Combined(TestCase):
    def test_pretraining_and_isolation(self):
        z = build(ROOT, REFERENCE_DAY, close_time(REFERENCE_DAY), {}, None)
        self.assertFalse(z["predictions"])
        self.assertEqual(z["plans"]["fixed45"]["cash"], 100000)
        self.assertEqual(z["plans"]["limited5"]["cash"], 16000)
        self.assertEqual(z["plans"]["birlesik5"]["cash"], 0)
        self.assertEqual(z["ml"]["state"], "COLLECTING")
        self.assertNotIn("combined", z["plans"])
        self.assertFalse(z["settled"])

    def test_after_fit(self):
        # Synthetic estimators on the sealed panel exercise wiring, never store or report scores.
        rows = generated()
        fit = research(
            rows, ASOF, lambda t: [r for r in rows if r["outcomes"][1]["available"] < t]
        )
        with patch("shadow_execution.forward.run", return_value=fit):
            z = build(ROOT, REFERENCE_DAY, close_time(REFERENCE_DAY), {}, None)
        self.assertEqual(len(z["predictions"]), 198)
        self.assertEqual(z["plans"]["combined"]["cash"], 100000)
        self.assertEqual(z["plans"]["equal"], z["plans"]["weighted"])
        for v in z["plans"].values():
            self.assertEqual(sum(r["invested"] for r in v["rows"]) + v["cash"], 100000)
        json.dumps(z, allow_nan=False)

    def test_ledger(self):
        with TemporaryDirectory() as temp:
            home = Path(temp)
            rec = {
                "version": VERSION,
                "kind": "SHADOW",
                "parent": None,
                "day": REFERENCE_DAY,
                "target": "2027-01-04",
                "issued": close_time(REFERENCE_DAY),
            }
            f = home / (REFERENCE_DAY + ".json.gz")
            freeze(f, rec)
            self.assertEqual(len(archive(home, ASOF)[0]), 1)
            with self.assertRaises(ValueError):
                freeze(f, dict(rec, kind="OTHER"))
            with self.assertRaises(ValueError):
                archive(home, rec["issued"])

    def test_cash_and_unknown(self):
        z = {"rows": [{"symbol": "AA", "invested": 36000}], "cash": 64000}
        self.assertIsNone(settle(z, {})["net"])
        y = {"status": "PROXY", "open": 100, "close": 101, "capacity": 10}
        self.assertIsNone(settle(z, {"AA": y})["net"])
        self.assertAlmostEqual(
            settle(z, {"AA": dict(y, capacity=360)})["net"],
            359 * (101 * 0.999 - 100 * 1.001) / 100000,
        )
        self.assertEqual(settle({"rows": [], "cash": 100000}, {})["net"], 0)

    def test_december_settlement(self):
        from .threshold import decision

        d = "2026-12-30"
        p, _, _ = decision(ROOT, d, close_time(d))
        rec = {
            "issued": close_time(d),
            "run": p["run"],
            "target": p["target"],
            "up": {},
            "plans": {
                "ref": {
                    "rows": [{"symbol": "NUHCM.IS", "invested": 20000}],
                    "cash": 80000,
                }
            },
        }
        _, _, z = settle_archive(ROOT, {d: rec}, REFERENCE_DAY, ASOF)
        self.assertEqual(z[d]["ref"]["errors"][0][1], "ORDER_CAPACITY")

        # All-cash settlements never add days to performance-based weighting.
        from .ensemble import HEADS

        rec["plans"] = {k: {"rows": [], "cash": 100000} for k in HEADS}
        _, observed, z = settle_archive(ROOT, {d: rec}, REFERENCE_DAY, ASOF)
        self.assertEqual(observed, [])
        self.assertEqual(z[d]["risk"]["net"], 0)
