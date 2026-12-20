import unittest,tempfile
import numpy as np
import pandas as pd
from pathlib import Path
from types import SimpleNamespace
from indicators_xtony import calculate,GROUPS
from indicator_experiments import flags,CATALOG,regime
from league_xtony import DEFINITIONS,account,freeze,advance,review,update

def frame(n=280):
    idx=pd.bdate_range("2025-11-18",periods=n).strftime("%Y-%m-%d")
    rng=np.random.default_rng(44);c=100*np.cumprod(1+rng.normal(.001,.012,n))
    return pd.DataFrame({"open":c*.998,"high":c*1.02,"low":c*.98,"close":c,"adj_close":c,"volume":np.full(n,500000.)},index=idx)
def radar(f,i):
    x=f.iloc[:i+1];session=x.index[-1]
    return {"status":"CANDIDATES","session":session,"generated_utc":session+"T20:00:00+03:00","market_return":-.01,"candidates":[{"symbol":"A","score":80,"relative_20":.1,"volume_ratio":1.2,"diagnostics":{"matrix":{"positive":4,"negative":0},"risk":{"60":{"beta":.6}}},"ohlcv":[dict(day=str(d),**row.to_dict()) for d,row in x.iterrows()]}]}
class TestLeague(unittest.TestCase):
    def test_catalog_complete(self):
        d=calculate(frame())
        self.assertEqual(len(CATALOG),78)
        self.assertEqual(set(flags(d)),{x for names in GROUPS.values() for x in names})
        self.assertTrue(all(v is None or isinstance(v,bool) for v in flags(d).values()))
        self.assertEqual(len(DEFINITIONS),103)
    def test_freeze_all_accounts_and_regime(self):
        f=frame();c=freeze(radar(f,250))
        self.assertEqual(set(c["strategies"]),set(DEFINITIONS))
        self.assertEqual(c["setup_regime"],"DOWN")
        self.assertEqual(c["strategies"]["REGIME_DOWN"],["A"])
        self.assertEqual(c["strategies"]["REGIME_UP"],[])
        self.assertEqual(regime(.0008),"FLAT")
    def test_independent_cash_and_idempotence(self):
        f=frame();core=SimpleNamespace(CFG={"benchmark":"B"},load=lambda db,s:f)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"league.json"
            r=radar(f,250);d=update(None,core,r,p)
            self.assertTrue(all(a["equity"]==100000 and not a["orders"] for a in d["accounts"].values()))
            nxt=radar(f,251);a=update(None,core,nxt,p);b=update(None,core,nxt,p)
            self.assertEqual(a,b)
            self.assertEqual(len(b["accounts"]["BASE"]["orders"]),1)
            self.assertEqual(b["accounts"]["REGIME_UP"]["equity"],100000)
            self.assertEqual(b["accounts"]["REGIME_UP"]["sessions"][0]["signal_status"],"NO_SELECTION")
    def test_confirmation_is_delayed(self):
        f=frame();c=freeze(radar(f,250));c["strategies"]["CANDLE"]=["A"]
        a=account("CANDLE");advance(a,"CANDLE",[c],f,lambda s:f,f.index[251])
        self.assertEqual(len(a["orders"]),0)
        self.assertEqual(a["sessions"][0]["signal_status"],"NO_PUBLISHED_SETUP")
    def test_pause_requires_two_completed_windows(self):
        a=account("RSI");base=account("BASE")
        for i,day in enumerate(pd.bdate_range("2025-01-01",periods=120).strftime("%Y-%m-%d")):
            for x,ret in [(a,-.002),(base,.001)]:
                x["sessions"].append({"day":day,"net_return":ret,"orders":1,"market_down":i%2==0,"signal_status":"SELECTED"})
        review(a,base);self.assertIsNone(a["review"]["paused_after"])
        review(a,base);self.assertEqual(a["review"]["paused_after"],a["sessions"][-1]["day"])



class FrozenOrder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f=frame(n=122)
        cls.f=f
        cls.signal=radar(f,120)

    def signal_with_tie(self):
        snap=self.signal.copy()
        first=snap["candidates"][0]
        snap["candidates"]=[dict(first,symbol=s,score=score,daily_excess=excess)
                            for s,score,excess in (("X",98,.05),("Y",88,.07),("Z",70,.08),("A",70,.02))]
        return snap

    def test_daily_excess_tie_keeps_original_third_stock_in_both_ledgers(self):
        import lab_xtony
        snap=self.signal_with_tie()
        for fn in (lab_xtony.freeze,freeze):
            data=fn(snap)
            self.assertEqual(data["strategies"]["BASE"],["X","Y","Z"])
            self.assertEqual([i["symbol"] for i in data["items"]],list("XYZA"))
            self.assertEqual(data["strategies"]["CONSENSUS"],["X","Y","Z"])

    def test_absent_setup_cannot_promote_fourth_name(self):
        import lab_xtony
        from paper_xtony import simulate,initial
        snap=self.signal_with_tie()
        snap["candidates"][1]["ohlcv"]=[]
        data=freeze(snap)
        self.assertEqual(data["strategies"]["BASE"],list("XYZ"))
        target=self.f.index[-1]
        result=lab_xtony.outcome(data,"BASE",self.f,lambda _:self.f,target)
        self.assertEqual(result["status"],"INCOMPLETE")
        (row,orders),err=simulate(initial(),data,self.f,lambda _:self.f,target)
        self.assertIsNone(err)
        self.assertEqual([o["symbol"] for o in orders],["X","Z"])
        self.assertEqual([i["symbol"] for i in row["skips"]],["Y"])

    def test_duplicates_rejected_even_beyond_top_three(self):
        snap=self.signal_with_tie()
        snap["candidates"][-1]["symbol"]="X"
        with self.assertRaisesRegex(ValueError,"duplicate"):
            freeze(snap)

    def test_release_check_compares_with_first_published_order(self):
        from ops_xtony import check_frozen_order
        snap=self.signal_with_tie()
        data=freeze(snap)
        ledger=dict(cohorts=[data])
        check_frozen_order(snap,ledger)
        data["strategies"]["BASE"][-1]="A"
        with self.assertRaisesRegex(ValueError,"top three changed"):
            check_frozen_order(snap,ledger)
        data["strategies"]["BASE"][-1]="Z"
        data["items"].reverse()
        with self.assertRaisesRegex(ValueError,"order changed"):
            check_frozen_order(snap,ledger)

    def test_empty_published_radar_is_not_a_missing_cohort(self):
        from ops_xtony import check_frozen_order
        snap=dict(self.signal,candidates=[],status="NO_QUALIFYING_CANDIDATES")
        data=freeze(snap)
        check_frozen_order(snap,dict(cohorts=[data]))
        self.assertTrue(all(v==[] for v in data["strategies"].values()))
        for entries in ([],[data,data]):
            with self.assertRaisesRegex(ValueError,"cohort"):
                check_frozen_order(snap,dict(cohorts=entries))

    def test_indicators_calculated_once_for_all_103_accounts(self):
        import lab_xtony
        import league_xtony
        from unittest.mock import patch
        snap=self.signal_with_tie()
        with patch.object(lab_xtony,"calculate",wraps=calculate) as calc, \
             patch.object(league_xtony,"calculate",side_effect=AssertionError("redundant pass"),create=True):
            data=freeze(snap)
        self.assertEqual(calc.call_count,4)
        self.assertEqual(len(data["strategies"]),103)
        self.assertEqual(len(data["items"][0]["indicator_flags"]),78)


if __name__=="__main__":unittest.main()
