import unittest,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
from indicators_xtony import calculate,GROUPS
from performance_xtony import evaluate_cohort,summary
from archive_xtony import update

def fixture(n=300):
    dates=pd.bdate_range("2025-01-01",periods=n).strftime("%Y-%m-%d")
    rng=np.random.default_rng(42);c=100*np.cumprod(1+rng.normal(.001,.01,n))
    return pd.DataFrame({"open":c*.997,"high":c*1.02,"low":c*.98,"close":c,"adj_close":c,"volume":np.full(n,500000)},index=dates)

class TestXtonyPro(unittest.TestCase):
    def test_indicator_catalog_and_causality(self):
        f=fixture();d=calculate(f)
        names=[n for group in GROUPS.values() for n in group]
        self.assertEqual(len(names),len(set(names)))
        self.assertTrue(set(names).issubset(d.columns))
        self.assertTrue(set(names).issubset(calculate(f.iloc[:250]).columns))
        pd.testing.assert_frame_equal(d.iloc[:250],calculate(f.iloc[:250]),check_exact=False,rtol=1e-9,atol=1e-9)
        self.assertTrue(d["RSI 14"].dropna().between(0,100).all())
    def test_supertrend_copy_on_write(self):
        f=fixture(381)
        from contextlib import nullcontext
        ctx=nullcontext() if int(pd.__version__.split(".")[0])>=3 else pd.option_context("mode.copy_on_write",True)
        with ctx:
            before=f.copy(deep=True)
            d=calculate(f)
            self.assertGreater(d["Supertrend 10/3"].notna().sum(),350)
            pd.testing.assert_frame_equal(f,before)
    def test_forward_only_and_frozen_result(self):
        f=fixture(30);b=f.copy();s=f.index[3]
        rec={"session":s,"generated_utc":s+"T18:00:00+03:00","symbols":["A.IS"]}
        evaluate_cohort(rec,b,lambda sym:f,f.index[5])
        self.assertEqual(rec["horizons"]["1"]["entry"],f.index[4])
        self.assertEqual(rec["horizons"]["3"]["status"],"PENDING")
        v=rec["horizons"]["1"]["net_proxy"]
        evaluate_cohort(rec,b,lambda sym:f*2,f.index[10])
        self.assertEqual(rec["horizons"]["1"]["net_proxy"],v)
        self.assertEqual(summary({"baskets":[rec]})["observed_sessions"],1)
    def test_archive_never_mixes_replay_and_real(self):
        f=fixture(80);day=f.index[-1];calls=[]
        core=SimpleNamespace(CFG={"benchmark":"B.IS","symbols":["A.IS"]},load=lambda db,sym:f)
        rad={"session":day,"generated_utc":day+"T18:00:00+03:00","status":"CANDIDATES","regime":"UP","candidates":[{"symbol":"A.IS","score":90}]}
        def fake_radar(db,proxy,report):
            cutoff=report["quality"]["benchmark_last_bar"]
            self.assertEqual(proxy.load(db,"A.IS").index[-1],cutoff)
            calls.append(cutoff)
            return dict(rad,session=cutoff,candidates=[{"symbol":"A.IS","score":30}])
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"archive.json";h=Path(tmp)/"history.json"
            with patch("xtony.radar",side_effect=fake_radar):
                a=update(None,core,rad,p,h)
                self.assertTrue(calls)
                self.assertEqual(set(a["actual"]),{day})
                self.assertTrue(all(x<day for x in a["replay"]))
                rad["candidates"][0]["score"]=50
                a=update(None,core,rad,p,h)
                self.assertEqual(a["actual"][day]["candidates"][0]["score"],90)
                self.assertFalse(h.exists())
if __name__=="__main__":unittest.main()
