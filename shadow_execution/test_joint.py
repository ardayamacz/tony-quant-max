from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import forward
from .capacity import REFERENCE_DAY
from .exits import evaluate
from .joint import compare


class PairedReplay(TestCase):
    def test_joint(self):
        result = compare(evaluate({})["rows"])
        self.assertEqual((result["eligible"], len(result["skipped"])), (1, 10))
        z = result["sessions"][0]
        self.assertEqual(z["day"], REFERENCE_DAY)
        self.assertEqual(z["original"]["warnings"], ["NUHCM.IS"])
        self.assertEqual(z["sized"]["warnings"], [])
        self.assertEqual(z["sized"]["cash"], 84000)
        self.assertIsNone(z["sized"]["price_only"]["delay"])
        self.assertAlmostEqual(
            z["sized"]["price_only"]["standard"],
            0.11 * 0.04124875124875125 - 0.05 * 0.01863136863136863,
        )
        self.assertGreater(
            z["sized"]["price_only"]["atr"], z["sized"]["price_only"]["standard"]
        )

    def test_once_in_sandbox(self):
        class Closing(datetime):
            @classmethod
            def now(cls, tz):
                return datetime.fromisoformat("2026-12-31T23:30:00+03:00").astimezone(
                    tz
                )

        with (
            TemporaryDirectory() as tmp,
            patch.object(forward, "datetime", Closing),
            patch.object(forward, "HOME", Path(tmp) / "observations"),
            patch.object(forward, "__file__", str(Path(tmp) / "forward.py")),
        ):
            record = forward.close()
            self.assertEqual(record["day"], REFERENCE_DAY)
            self.assertEqual(record["kind"], "SHADOW")
            self.assertIsNone(forward.close())
            self.assertEqual(len(list(forward.HOME.iterdir())), 1)
