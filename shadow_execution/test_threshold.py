from unittest import TestCase

from .capacity import ASOF, REFERENCE_DAY, ROOT, close_time
from .threshold import analyse, decision, parallel, rerank


class Gates(TestCase):
    def test_reference(self):
        x = analyse()
        self.assertEqual(
            [x[k] for k in ("affected", "won", "exclusive", "recovered", "lost", "hit_ranks")],
            [640, 361, 33, 7, 5, [4, 12]],
        )

    def test_unchanged_switch(self):
        p, _, _ = decision(ROOT, "2026-12-30", close_time("2026-12-30"))
        x = parallel(p, "RANGE")
        self.assertEqual(x["control"], x["adaptive"])
        with self.assertRaises(ValueError):
            decision(ROOT, "2026-12-30", ASOF)

    def test_harder(self):
        p, _, _ = decision(ROOT, REFERENCE_DAY, close_time(REFERENCE_DAY))
        self.assertTrue(set(rerank(p["rows"], 0.55)) <= set(rerank(p["rows"], 0.45)))
