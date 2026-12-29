"""Use frozen fixture dates, including after further forward records arrive."""
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

from feedback_store import read
from first_five import compare_closes, exit_detail, item, late_check, report, result_day, snapshot, stats

ROOT = Path(__file__).resolve().parents[1] / "output" / "xtony"
ASOF = {"day": "2026-12-25", "seen": "2026-12-26T07:47:10.462705+00:00",
        "run": read(ROOT / "feedback_v1/prediction-2026-12-25.json.gz")["run"]}


class FirstFive(unittest.TestCase):
    def test_latest_matured_even_when_unpublished(self):
        records = report(ROOT, ASOF, "2026-12-28")
        self.assertEqual(result_day(records, "2026-12-25"), "2026-12-24")
        self.assertEqual(result_day(records, "2026-12-28"), "2026-12-25")
        self.assertEqual(result_day({"d": {"target": "tomorrow"}}, "today"), "d")

    def test_bulletin_is_separate_from_first_check(self):
        day = ASOF["day"]
        market = read(ROOT / "feedback_v1" / f"market-{day}.json.gz")
        selected = snapshot(read(ROOT / "feedback_v1" / f"prediction-{day}.json.gz")["rows"])
        rows = [dict(symbol=r["symbol"], close_try=r["features"]["close_try"],
                     reference_matched=False) for r in selected]
        stamp = "2026-12-25T17:00:21+00:00"
        latest = dict(session=day, generated_utc=stamp, candidates=rows)
        health = dict(as_of=day, radar_generated=stamp, checked_utc="2026-12-25T17:00:53+00:00")
        check = compare_closes(latest, health, market)
        self.assertEqual(check, dict(total=5, initial=0, matched=5, missing=0, conflicts=0))
        self.assertFalse(any(r["reference_matched"] for r in rows))
        self.assertIsNone(compare_closes(latest, dict(health, radar_generated="different"), market))
        self.assertIsNone(compare_closes(latest, health, dict(market, day="2026-12-24")))
        self.assertIsNone(compare_closes(latest, health, dict(market, seen=stamp)))
        bars = dict(market["bars"])
        del bars[rows[0]["symbol"]]
        bars[rows[1]["symbol"]] = {"c": 100000}
        checked = compare_closes(latest, health, dict(market, bars=bars))
        self.assertEqual(checked, dict(total=5, initial=0, matched=3, missing=1, conflicts=1))

    def test_exit_evidence_is_specific(self):
        self.assertIn("hacmi", exit_detail(dict(cv=0)))
        self.assertIn("eşleşmedi", exit_detail(dict(cv=500, cc=3, c=4)))
        self.assertIn("alış", exit_detail(dict(cv=500, cc=4, c=4, bid=0)))

    def test_order_and_no_promotion(self):
        group = [dict(rank=i, selected=i <= 3, symbol=f"T{i}.IS") for i in range(1, 7)]
        self.assertEqual(snapshot(group[::-1]), group[:5])
        self.assertEqual(snapshot(group[:2]), group[:2])
        self.assertFalse(snapshot([]))
        self.assertFalse(group[3]["selected"])
        with self.assertRaises(ValueError):
            snapshot(group[:2] + group[3:])
        with self.assertRaises(ValueError):
            snapshot(group[:3] + [dict(group[3], selected=True)])

    def test_capacity_is_not_a_loss_or_a_win(self):
        row = dict(rank=5, symbol="TEST.IS")
        y = dict(status="PROXY", error="CAPACITY", hit=True, net=.04, excess=.02)
        result = item(row, y, "2026-12-25", "2026-12-25")
        self.assertEqual(result["status"], "CAPACITY")
        self.assertIsNone(result["net"])
        self.assertEqual(stats([result]), (0, 0, None))

    def test_four_archived_days_keep_separate_denominators(self):
        records = report(ROOT, ASOF, "2026-12-25")
        self.assertEqual([r["symbol"] for r in records["2026-12-25"]["rows"]],
                         ["RTALB.IS", "MHRGY.IS", "EFOR.IS", "ENERY.IS", "USHOL.IS"])
        self.assertEqual({r["status"] for r in records["2026-12-25"]["rows"]}, {"PENDING"})
        self.assertTrue(all(v["source"] == "ARCHIVED_DECISION" for v in records.values()))
        for start, end, win, n, avg in [(0, 3, 7, 9, .01308736), (3, 5, 3, 5, .02892128),
                                         (0, 5, 10, 14, .01874233)]:
            rows = [r for v in records.values() for r in v["rows"][start:end]]
            hits, total, net = stats(rows)
            self.assertEqual((hits, total), (win, n))
            self.assertAlmostEqual(avg, net, places=7)

    def test_missing_is_not_zero(self):
        unresolved = report(ROOT, ASOF, "2026-12-28")["2026-12-25"]
        self.assertEqual({r["status"] for r in unresolved["rows"]}, {"MISSING"})
        self.assertEqual(stats(unresolved["rows"]), (0, 0, None))
        with self.assertRaises(ValueError):
            report(ROOT, dict(ASOF, run="wrong publication"), "2026-12-28")

    def test_late_check_reproduces_known_prices_without_persisting(self):
        day, target = "2026-12-24", "2026-12-25"
        name = f"prediction-{day}.json.gz"
        known = report(ROOT, ASOF, target)[day]
        market = read(ROOT / "feedback_v1" / f"market-{target}.json.gz")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "feedback_v1"
            folder.mkdir()
            src = (ROOT / "feedback_v1" / name).read_bytes()
            (folder / name).write_bytes(src)
            group = dict(known, rows=[dict(r, status="MISSING", net=None, hit=None, excess=None)
                                      for r in known["rows"]])
            self.assertEqual(late_check(root, day, group, target, market), known["rows"])
            with self.assertRaises(ValueError):
                late_check(root, day, group, day, market)
            with self.assertRaises(ValueError):
                late_check(root, day, group, target, dict(market, day=day))
            with self.assertRaises(ValueError):
                late_check(root, day, known, target, market)
            self.assertEqual(list(folder.iterdir()), [folder / name])
            self.assertEqual((folder / name).read_bytes(), src)

    @patch("bist_daily.download", side_effect=OSError("offline"))
    def test_five_results_screen(self, bulletin):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(ROOT.parents[1] / "app.py"), default_timeout=25).run()
        app.radio(key="xt_navigation").set_value("Portföyler").run()
        self.assertFalse(app.exception)
        self.assertTrue(any("İlk 5" in h.value for h in app.subheader))
        self.assertTrue(app.selectbox(key="five_day").options)
        if bulletin.called:
            self.assertTrue(any("birlikte doğrulanamadı" in c.value for c in app.caption))
            self.assertTrue(all(v == "—" for v in app.dataframe[0].value["Net"]))
        self.assertLessEqual(len(app.dataframe[0].value), 5)
