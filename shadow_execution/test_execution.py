from unittest import TestCase

from .execution import classify, evidence


class OrderEvidence(TestCase):
    def test_counts(self):
        x = evidence()
        self.assertEqual(x["flagged"], 11)
        self.assertEqual(x["codes"]["OPEN_CAPACITY"], 4)
        self.assertEqual(x["codes"]["CLOSE_CAPACITY"], 2)
        self.assertEqual(x["codes"]["GROSS"], 5)
        self.assertEqual(x["codes"]["VBTS_UNKNOWN"], 45)
        self.assertEqual(x["codes"]["METHOD_UNKNOWN"], 43)

    def test_missing(self):
        x = classify("A", {"h": 4, "l": 4, "gross": False}, [], None)
        self.assertIn("FLAT_BAR", x["policy"])
        self.assertNotIn("SINGLE_PRICE", x["policy"])
        self.assertIn("VBTS_UNKNOWN", x["unknown"])
        self.assertEqual(classify("A", {}, [], set())["state"], "UNVERIFIED")

    def test_overlap(self):
        x = classify("AAA", {"method": "TF", "gross": True}, ["OPEN_CAPACITY"], {"AAA"})
        self.assertEqual(len(x["policy"]), 3)
        self.assertEqual(len(x["capacity"]), 1)
        self.assertEqual(x["state"], "BLOCKED")
