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
    def test_reference_comparison(self):
        from quality_v22 import compare_reference
        with tempfile.TemporaryDirectory() as p:
            db=tony.connect(Path(p)/'x.sqlite');tony.demo(db)
            sym=tony.CFG['symbols'][0];f=tony.load(db,sym);day=f.index[-1];c=f.close.iloc[-1]
            ref=Path(p)/'ref.csv'
            ref.write_text('symbol,day,close,source\n'+f'{sym},{day},{c},https://example.org/reference\n')
            result=compare_reference(db,tony,ref,day)
            self.assertEqual(result['matched'],1)
            ref.write_text('symbol,day,close,source\n'+f'{sym},{day},{c*2},https://example.org/reference\n')
            self.assertEqual(compare_reference(db,tony,ref,day)['mismatched'],1)
    def test_walk_forward_no_future_selection(self):
        from quality_v22 import walk_forward_selector
        x=pd.DataFrame({'a':[.02]*126+[-.05]*63,'b':[.01]*126+[.1]*63})
        r=walk_forward_selector(x,126,63)
        self.assertEqual(r['folds'][0]['selected'],'a')
        self.assertEqual(r['oos_days'],63)
        self.assertAlmostEqual(r['mean_daily_excess'],-.05)
    def test_paper_baseline_idempotence(self):
        from quality_v22 import paper_ledger
        with tempfile.TemporaryDirectory() as p:
            db=tony.connect(Path(p)/'x.sqlite')
            r={'mode':'MARKET_DATA_UNVERIFIED','quality':{'benchmark_last_bar':'2026-12-14','benchmark_fresh':True}}
            state=paper_ledger(db,tony,r);state=paper_ledger(db,tony,r)
            self.assertEqual(len(state['ledger']),1)
            self.assertEqual(state['cash_baseline'],100000)
            self.assertFalse(state['orders_enabled'])
    def test_macro_parse(self):
        from macro_v23 import parse_fred,parse_tcmb
        self.assertEqual(parse_fred(b'observation_date,DGS10\n2026-12-14,4.2\n2026-12-15,.\n','DGS10'),[('2026-12-14',4.2)])
        xml='<Tarih_Date Tarih="14.12.2026">'+''.join('<Currency CurrencyCode="'+s+'"><Unit>1</Unit><ForexBuying>40</ForexBuying><ForexSelling>41</ForexSelling></Currency>' for s in ('USD','EUR','GBP'))+'</Tarih_Date>'
        self.assertEqual(len(parse_tcmb(xml.encode())),3)
    def test_paper_risk_and_gap(self):
        from paper_v23 import entry,stop_exit
        b={'open':100,'low':95,'high':105,'volume':100000,'executable':True}
        args=('2026-12-14','2026-12-15',b,95,100000,100000,0,0,0,100000)
        self.assertEqual(entry(*args)['status'],'REJECTED')
        e=entry(*args,eligible=True)
        self.assertEqual(e['status'],'SIMULATED_ENTRY')
        self.assertLessEqual(e['planned_risk'],500)
        self.assertLessEqual(e['cash_debit'],10000)
        stop=stop_exit({'open':90,'low':89,'high':95,'executable':True},e)
        self.assertLess(stop['price'],95)
    def test_ml_temporal_split(self):
        from ml_v23 import evaluate
        rng=np.random.default_rng(3)
        p=pd.DataFrame(rng.normal(size=(400,6)),columns=['mom5','mom20','trend100','vol20','volume','target'])
        p['day']=pd.bdate_range('2020-01-01',periods=400).strftime('%Y-%m-%d')
        result=evaluate(p,252,63)
        self.assertEqual(result['status'],'EXPLORATORY_NOT_APPROVED')
        self.assertTrue(all(f['train_end']<f['test_start'] for f in result['folds']))
if __name__=='__main__':unittest.main()
