import tempfile
import unittest
from pathlib import Path
import pandas as pd
from bist_secondary_xtony import cross_validate, load_bist_csv, merge_missing_tail
from walk_forward_xtony import filter_surviving_portfolios, suggest_regularized_weights, walk_forward_score

class TestBistAndWalkforward(unittest.TestCase):
    def test_bist_csv_and_cross_validate(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bist.csv"
            p.write_text(
                "Tarih,Kod,Acilis,Yuksek,Dusuk,Kapanis,Lot,adj_close\n"
                "2026-12-10,THYAO.E,300,305,298,302,1000000,302\n"
                "2026-12-11,THYAO.E,302,308,301,306,1200000,306\n"
                "2026-12-14,THYAO.E,306,310,304,309,1100000,309\n"
                "2026-12-15,THYAO.E,309,315,308,314,1500000,314\n", encoding="utf-8")
            sec = load_bist_csv(p, as_of="2026-12-15")["THYAO.IS"]
            self.assertEqual(len(sec), 4)
            dates = ["2026-12-08","2026-12-09","2026-12-10","2026-12-11","2026-12-14"]
            prim = pd.DataFrame({"open":[295.,298.,300.,302.,306.],"high":[299.,301.,305.,308.,310.],"low":[294.,297.,298.,301.,304.],"close":[298.,300.,302.,306.,309.],"volume":[900000.,950000.,1000000.,1200000.,1100000.],"adj_close":[298.,300.,302.,306.,309.]}, index=dates)
            chk = cross_validate(prim, sec)
            self.assertTrue(chk["matched"])
            self.assertEqual(chk["overlap_bars"], 3)
            full = pd.concat([prim.iloc[:2], sec])
            cal = pd.Index(dates + ["2026-12-15"])
            merged, used = merge_missing_tail(prim, full, cal, min_overlap=5)
            self.assertTrue(used)
            self.assertEqual(merged.index[-1], "2026-12-15")
            full.loc[dates[-1], "adj_close"] = 200
            self.assertFalse(merge_missing_tail(prim, full, cal)[1])

    def test_missing_adjusted_close_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "raw.csv"
            p.write_text("Tarih,Kod,Acilis,Yuksek,Dusuk,Kapanis,Lot\n2026-12-15,THYAO,300,305,298,302,1000000\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_bist_csv(p)

    def test_combo_pair_evidence_and_decay(self):
        from walk_forward_xtony import evaluate_combo_pair
        train = {"mean_net": 0.01}
        test = {"observed": 20, "mean_net": 0.008, "down_mean": 0.004,
                "paired_down_difference": 0.002, "common_down": 8, "down_active": 5}
        self.assertEqual(evaluate_combo_pair(train, test)["status"], "PASS")
        self.assertTrue(evaluate_combo_pair(train, dict(test, mean_net=0.001))["overfit_risk"])
        self.assertTrue(evaluate_combo_pair(train, dict(test, down_mean=-0.001))["overfit_risk"])
        self.assertEqual(evaluate_combo_pair(train, dict(test, common_down=0))["status"], "INSUFFICIENT_OOS")
        self.assertEqual(evaluate_combo_pair(train, dict(test, down_mean=None))["status"], "INSUFFICIENT_OOS")

    def test_walk_forward_overfit_and_portfolio_filter(self):
        good = walk_forward_score([0.01]*30,[0.008]*20,min_oos_sessions=15,cost_bps=20)
        self.assertEqual(good["status"],"PASS")
        self.assertFalse(good["overfit_risk"])
        self.assertTrue(walk_forward_score([0.02]*30,[-0.002]*20)["overfit_risk"])
        self.assertEqual(walk_forward_score([0.01]*30,[0.008]*5)["status"],"INSUFFICIENT_OOS")
        surviving = filter_surviving_portfolios([
            {"name":"A","sessions":25,"net_return":0.12,"max_drawdown":-0.04},
            {"name":"B","sessions":5,"net_return":0.50,"max_drawdown":-0.01},
            {"name":"C","sessions":30,"net_return":-0.02,"max_drawdown":-0.10}], min_sessions=15,top_n=5)
        self.assertEqual([x["name"] for x in surviving],["A"])
        w = suggest_regularized_weights({"a":0.5,"b":0.5},{"a":0.04,"b":0.0},shrinkage=0.5)
        self.assertAlmostEqual(sum(w.values()),1.0,places=3)
        self.assertGreater(w["a"],w["b"])

if __name__ == "__main__":
    unittest.main()
