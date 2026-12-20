import unittest,tempfile
import pandas as pd
from pathlib import Path
from types import SimpleNamespace
from lab_xtony import outcome
from paper_xtony import initial,simulate,update

def frame():
    idx=["2026-12-15","2026-12-16","2026-12-17"]
    return pd.DataFrame({"open":[100.,103.,104.],"high":[102.,106.,108.],"low":[98.,102.,103.],"close":[101.,105.,107.],"adj_close":[101.,105.,107.],"volume":[100000.]*3},index=idx)
def cohort():
    return {"session":"2026-12-15","published":"2026-12-15T20:00:00+03:00","items":[{"symbol":"A","factor":1.,"setup_high":102.,"setup_low":98.,"atr_pct":.02,"median_volume":100000.,"patterns":["Boğa yutan"]}],"strategies":{"BASE":["A"],"CANDLE":["A"]},"outcomes":{}}
class TestLab(unittest.TestCase):
    def test_candle_confirmation_never_enters_same_day(self):
        f=frame();c=cohort()
        self.assertEqual(outcome(c,"CANDLE",f,lambda s:f,"2026-12-16")["status"],"PENDING")
        self.assertEqual(outcome(c,"CANDLE",f,lambda s:f,"2026-12-17")["entry"],"2026-12-17")
        self.assertEqual(outcome(c,"BASE",f,lambda s:f,"2026-12-15")["status"],"PENDING")
    def test_candle_low_breach_cancels(self):
        f=frame();f.loc["2026-12-16","low"]=97.
        self.assertEqual(outcome(cohort(),"CANDLE",f,lambda s:f,"2026-12-17")["status"],"NOT_CONFIRMED")
    def test_risk_and_cost(self):
        f=frame();result,error=simulate(initial(),cohort(),f,lambda s:f,"2026-12-16")
        self.assertIsNone(error)
        r,orders=result;o=orders[0]
        self.assertLessEqual(o["debit"],10000.)
        self.assertLessEqual(o["planned_risk"],500.)
        self.assertAlmostEqual(r["equity"],100000.+o["pnl"])
    def test_paper_idempotent(self):
        f=frame();core=SimpleNamespace(CFG={"benchmark":"B"},load=lambda db,s:f)
        rad={"session":"2026-12-16","status":"CANDIDATES"};lab={"cohorts":[cohort()]}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"paper.json"
            a=update(None,core,rad,lab,p);b=update(None,core,rad,lab,p)
            self.assertEqual(a,b);self.assertEqual(len(b["orders"]),1)
    def test_missing_bar_fails_closed(self):
        f=frame();result,error=simulate(initial(),cohort(),f,lambda s:f.iloc[:1],"2026-12-16")
        self.assertIsNone(result);self.assertTrue(error)



class InvalidSizing(unittest.TestCase):
    def test_prior_risk_is_finite_and_never_uses_todays_volume(self):
        for k,v in [("atr_pct",None),("median_volume",float("nan")),("median_volume",float("inf"))]:
            c=cohort()
            c["items"][0][k]=v
            (rec,orders),err=simulate(initial(),c,frame(),lambda _:frame(),"2026-12-16")
            self.assertIsNone(err)
            self.assertEqual(orders,[])
            self.assertEqual(rec["starting_cash"],rec["equity"])
            self.assertEqual(rec["skips"][0]["symbol"],"A")


if __name__=="__main__":unittest.main()
