import unittest
import numpy as np
import pandas as pd
from xtony import measure,markdown,RULES

class XTonyTests(unittest.TestCase):
    def fixtures(self,last=.02):
        idx=pd.bdate_range("2025-01-01",periods=62).strftime("%Y-%m-%d")
        br=np.array([-.01,.01]*30+[-.01])
        sr=np.array([.008,.004]*30+[last])
        def frame(r):
            c=np.r_[100.,100*np.cumprod(1+r)]
            return pd.DataFrame({"adj_close":c,"close":c,"volume":np.full(len(c),500000.)},index=idx)
        return frame(sr),frame(br)
    def test_positive_down_market(self):
        f,b=self.fixtures();r,e=measure(f,b)
        self.assertIsNone(e);self.assertGreater(r["daily_return"],0)
        self.assertGreater(r["daily_excess"],0);self.assertEqual(r["down_hit_rate"],1)
    def test_less_negative_not_candidate(self):
        f,b=self.fixtures(-.005);r,e=measure(f,b)
        self.assertIsNone(r);self.assertEqual(e,"not_positive_today")
    def test_low_liquidity_excluded(self):
        f,b=self.fixtures();f["volume"]=1
        self.assertEqual(measure(f,b)[1],"liquidity")
    def test_history_alignment(self):
        f,b=self.fixtures();self.assertEqual(measure(f.iloc[1:],b)[1],"history_or_alignment")
    def test_large_adjustment_flag(self):
        f,b=self.fixtures(.30);self.assertEqual(measure(f,b)[1],"corporate_action_or_anomaly")
    def test_today_not_counted_as_prior(self):
        f,b=self.fixtures();self.assertEqual(measure(f,b)[0]["down_sessions"],30)
if __name__=="__main__":unittest.main()
