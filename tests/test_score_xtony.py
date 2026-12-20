import unittest
import numpy as np
import pandas as pd
from score_xtony import panel,add_scores,SPECS,WEIGHTS,exit_name,outcomes,research

def fixtures(n=300):
    dates=pd.bdate_range("2025-01-01",periods=n).strftime("%Y-%m-%d")
    rng=np.random.default_rng(16);mr=np.tile([-.01,.003],n//2+1)[:n]
    sr=np.where(mr<0,.009,.012)+rng.normal(0,.001,n)
    def f(r):
        c=100*np.cumprod(1+r);op=c*.997
        return pd.DataFrame({"open":op,"high":c*1.015,"low":c*.985,"close":c,"adj_close":c,"volume":np.full(n,500000.)},index=dates)
    return f(sr),f(mr)
class TestScoring(unittest.TestCase):
    def test_absolute_score_range_and_peer_invariance(self):
        f,b=fixtures();p=panel(f,b,"A");self.assertGreater(len(p),100)
        a=add_scores(p);other=p.copy();other["symbol"]="B";other["relative"]=0.
        z=add_scores(pd.concat([p,other],ignore_index=True))
        self.assertTrue(a.BALANCED.dropna().between(0,100).all())
        np.testing.assert_allclose(a.BALANCED,z.loc[z.symbol=="A","BALANCED"],equal_nan=True)
        self.assertEqual(len(SPECS),64)
    def test_features_causal(self):
        f,b=fixtures();a=panel(f,b,"A");z=panel(f.iloc[:240],b.iloc[:240],"A")
        cols=list(WEIGHTS["BALANCED"])+["daily_excess","relative_20","beta","atr14","rsi7"]
        pd.testing.assert_frame_equal(a.loc[a.index<=b.index[239],cols],z[cols],check_exact=False,rtol=1e-9,atol=1e-9)
    def test_missing_selected_is_not_replaced(self):
        f,b=fixtures();p=add_scores(panel(f,b,"A"));day=p.day.iloc[0]
        q=p[p.day==day].copy();q["symbol"]="B";q["BASE"]=0
        p.loc[p.day==day,"net1"]=np.nan
        q["net1"]=.2
        o=outcomes(pd.concat([p,q],ignore_index=True),b.index)
        self.assertNotIn(day,o["BASE/1/net1"])
    def test_stop_wins_ambiguous_bar(self):
        f,b=fixtures();day=f.index[100];nxt=f.index[101];f.loc[nxt,"high"]=f.loc[nxt,"open"]*1.2;f.loc[nxt,"low"]=f.loc[nxt,"open"]*.8
        p=panel(f,b,"A");self.assertIn(day,p.index)
        self.assertLess(p.loc[day,exit_name(14,1,2)],0)
    def test_historical_purge(self):
        f,b=fixtures()
        # The original synthetic index always rose intraday despite its alternating
        # close-to-close returns. Use both execution directions for the purge test.
        b.loc[b.index[::2],"open"] = b.close.iloc[::2] * 1.005
        p=add_scores(panel(f,b,"A"))
        self.assertGreater(p.execution_down.sum(), 12)
        d=research(p,b.index)
        self.assertTrue(d["outer_folds"])
        for row in d["outer_folds"]:
            self.assertGreaterEqual(b.index.get_loc(row["test_start"])-b.index.get_loc(row["train_end"]),row["horizon"]+1)
if __name__=="__main__":unittest.main()
