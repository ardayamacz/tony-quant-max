import unittest,tempfile,sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import tony
class TestTony(unittest.TestCase):
    def test_metrics(self):
        m=tony.metrics([.1,-.1]);self.assertAlmostEqual(m['net_return'],-.01);self.assertAlmostEqual(m['max_drawdown'],-.1)
    def test_lag(self):
        with tempfile.TemporaryDirectory() as p:
            db=tony.connect(Path(p)/'x.sqlite');tony.demo(db);f=tony.load(db,'THYAO.IS','2024-01-01');b=tony.load(db,tony.CFG['benchmark'],'2024-01-01');x=tony.backtest(f,b,10);np.testing.assert_array_equal(x.position,tony.signal(f).shift(1).fillna(0).reindex(x.index));self.assertLess(f.index[-1],'2024-01-01');self.assertTrue((tony.backtest(f,b,20).strategy<=x.strategy+1e-12).all())
    def test_no_acceptance_and_idempotence(self):
        with tempfile.TemporaryDirectory() as p:
            db=tony.connect(Path(p)/'x.sqlite');tony.demo(db);r=tony.research(db);self.assertTrue(r);self.assertTrue(all('NOT APPROVED' in x['status'] for x in r));n=db.execute('select count(*) from trials').fetchone()[0];tony.research(db);self.assertEqual(n,db.execute('select count(*) from trials').fetchone()[0]);self.assertEqual(tony.paper_state()['positions'],[])
    def test_bootstrap(self):self.assertIsNotNone(tony.bootstrap_p(np.arange(100)/1000,1000))
    def test_universe_snapshots(self):
        import json
        all_u=json.loads((tony.ROOT/'universe_all.json').read_text())['symbols']
        self.assertEqual(len(set(tony.CFG['symbols'])),100)
        self.assertEqual(len(set(all_u)),575)
        self.assertTrue(set(tony.CFG['symbols']).issubset(all_u))
    def test_joint_bootstrap(self):
        from research_v21 import max_stat
        rng=np.random.default_rng(42);a=rng.normal(0,.01,(120,3))
        p=max_stat(a,100,42)
        self.assertEqual(p,max_stat(a,100,42))
        self.assertTrue(all(0<x<=1 for x in p))
    def test_new_family_lag(self):
        from research_v21 import FAMILIES,family_signal,family_backtest
        with tempfile.TemporaryDirectory() as p:
            db=tony.connect(Path(p)/'x.sqlite');tony.demo(db)
            f=tony.load(db,'THYAO.IS','2024-01-01');b=tony.load(db,tony.CFG['benchmark'],'2024-01-01')
            for family in FAMILIES:
                x=family_backtest(f,b,10,family)
                np.testing.assert_array_equal(x.position,family_signal(f,family).shift(1).fillna(0).reindex(x.index))
                self.assertTrue((family_backtest(f,b,20,family).strategy<=x.strategy+1e-12).all())
if __name__=='__main__':unittest.main()
