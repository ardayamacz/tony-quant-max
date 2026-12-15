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
if __name__=='__main__':unittest.main()
