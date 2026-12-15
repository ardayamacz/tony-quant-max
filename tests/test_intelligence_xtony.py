import unittest
import numpy as np
import pandas as pd
from diagnostics_xtony import analyze,risk,levels
from indicators_xtony import calculate
from model_xtony import feature_panel,evaluate,train_predict,FEATURES
from timeframe_xtony import weekly,hourly,four_hour
from sector_xtony import compare
from kap_xtony import classify

def frame(n=280,seed=7):
    idx=pd.bdate_range("2025-01-01",periods=n).strftime("%Y-%m-%d")
    rng=np.random.default_rng(seed);c=100*np.cumprod(1+rng.normal(.001,.012,n))
    return pd.DataFrame({"open":c*.998,"high":c*1.02,"low":c*.98,"close":c,"adj_close":c,"volume":np.full(n,500000.)},index=idx)
class TestIntel(unittest.TestCase):
    def test_family_and_risk(self):
        f=frame();d=analyze(f,f)
        self.assertEqual(len(d["matrix"]["families"]),4)
        self.assertLessEqual(d["matrix"]["available"],4)
        self.assertAlmostEqual(d["risk"]["60"]["beta"],1.)
        self.assertAlmostEqual(d["risk"]["60"]["correlation"],1.)
        self.assertTrue(all(r["distance_pct"]<0 for r in d["levels"]["support"]))
        self.assertTrue(all(r["distance_pct"]>0 for r in d["levels"]["resistance"]))
    def test_risk_gap(self):
        f=frame()
        self.assertIsNone(risk(f.drop(f.index[-5]),f)["20"]["beta"])
    def test_features_causal(self):
        b=frame();f=frame(seed=8);a=feature_panel(f,b,"X")
        short=feature_panel(f.iloc[:220],b.iloc[:220],"X")
        pd.testing.assert_frame_equal(a.loc[a.index<=b.index[219],FEATURES],short[FEATURES])
    def test_model_temporal_gap(self):
        days=pd.bdate_range("2025-01-01",periods=240).strftime("%Y-%m-%d")
        rng=np.random.default_rng(2)
        p=pd.DataFrame(rng.normal(size=(len(days)*5,len(FEATURES))),columns=FEATURES)
        p["day"]=np.repeat(days,5);p["symbol"]=list("ABCDE")*len(days)
        p["market"]=-.01;p["target5"]=rng.normal(0,.03,len(p));p["net5"]=p["target5"]+.01
        d=evaluate(p,days,5,days[-1]);self.assertTrue(d["folds"])
        for fold in d["folds"]:self.assertGreaterEqual(days.get_loc(fold["test_start"])-days.get_loc(fold["train_end"]),6)
    def test_weekly_cutoff(self):
        f=frame();d=weekly(f,"2025-01-08")
        self.assertTrue(all(x.weekday()==4 for x in d.index))
        self.assertTrue(all(x<=pd.Timestamp("2025-01-08") for x in d.index))
    def test_hourly_and_four_hour(self):
        from zoneinfo import ZoneInfo
        from datetime import datetime
        tz=ZoneInfo("Europe/Istanbul")
        idx=pd.date_range("2026-12-15 10:00",periods=8,freq="h",tz=tz)
        d=pd.DataFrame({k:[1.]*8 for k in ["Open","High","Low","Close","Volume"]},index=idx)
        h=hourly(d,datetime(2026,12,15,14,5,tzinfo=tz))
        self.assertEqual(len(h),4);self.assertEqual(len(four_hour(h)),1)
        self.assertTrue(four_hour(h.iloc[:3]).empty)
    def test_sector_and_kap(self):
        f=frame();s=f.close
        self.assertAlmostEqual(compare(s,s,s.index[-1])["relative20"],0)
        self.assertIsNone(compare(s.iloc[:-1],s,s.index[-1]))
        self.assertIn("Sermaye işlemi",classify("Bedelsiz Sermaye Artırımı"))
if __name__=="__main__":unittest.main()
