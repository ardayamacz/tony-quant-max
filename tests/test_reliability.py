"""Independent checks for the published radar, forward snapshots and portfolio."""
from pathlib import Path
import unittest
import json

import numpy as np
from v982_execution_engine import ExecutionConfig, run_integrated_execution
from v982_prediction_api import PredictionFrame, evaluate_predictions

ROOT = Path(__file__).resolve().parents[1]

class MoneyTests(unittest.TestCase):
    def test_actual_lots_high_zero_and_partial_cost(self):
        from market_rules import FEE
        self.assertEqual(ExecutionConfig().cost_one_way, FEE)
        op = np.array([[100.], [100.], [104.]])
        for cost, slip in [(0.,0.),(.001,0.),(.005,.0025)]:
            res = run_integrated_execution(
                np.ones_like(op),op,op,op,op,np.array([[10000.],[100000.],[0.]]),
                np.array([0.,1.,0.]),np.zeros(3),1,
                cfg=ExecutionConfig(top_k=1,n_tranches=1,rebal_step=1,cost_one_way=cost,slippage_one_way=slip,use_ppf_sleeve=False))
            self.assertEqual([o['lots'] for o in res['orders_log']], [10,10])
            self.assertAlmostEqual(res['daily_eq'][-1],100040-2040*(cost+slip))
        with self.assertRaises(ValueError):
            run_integrated_execution(op,op,op,op,op,None,np.ones(3),np.zeros(3),1,cfg=ExecutionConfig(cost_one_way=-1))

    def test_unsettled_winner_is_not_replaced(self):
        from v982_prediction_api import predict_universe
        class Fixed:
            def predict(self,x):return -np.arange(len(x))
        p=predict_universe(Fixed(),np.zeros((12,2)),np.zeros(12,int),np.arange(12),'test',mode='SYNTHETIC_TEST',is_classifier=False)
        gross=np.ones((1,12))*.01
        gross[0,0]=np.nan
        r=evaluate_predictions(p,gross,np.zeros(1))
        self.assertIsNone(r['top1_net_pos_pct'])
        self.assertEqual(r['missing_outcome_count'],1)

    def test_forward_cash_against_notionals(self):
        from market_rules import net_return
        for price in (50.,100.,127.5):
            self.assertAlmostEqual(net_return(100.,price),(price-price/1000-100-.1)/100.1)

class BookChecks(unittest.TestCase):
    @staticmethod
    def records():
        return {k:json.loads((ROOT/"output"/"xtony"/(k+".json")).read_text())
                for k in ("history","archive","paper_experimental","league","lab")}

    def test_frozen_cash_reference_and_one_cent_mutation(self):
        from reconciliation import reconcile
        records = self.records()
        def check():
            return reconcile(records, ROOT/"data"/"market.sqlite")["2026-12-17"]
        result = check()
        self.assertEqual(result["status"], "MATCH")
        # Independent raw lots and prices, including both commissions.
        fills = [(2108,4.599999904632568,4.639999866485596),
                 (15,184.3000030517578,197.3000030517578),
                 (465,7.139999866485596,7.570000171661377)]
        cash = 99799.34471341563
        for n,b,s in fills:
            cash += n * (s-b) - (n*s+n*b)/1000
        self.assertAlmostEqual(cash, result["end"])
        self.assertAlmostEqual(result["net"],.04439476760388161)
        self.assertAlmostEqual(result["paper"],.004481271827489364)
        self.assertAlmostEqual(result["cash_weight"] + sum(r["weight"] for r in result["rows"]),1)
        self.assertEqual(result["ppf_weight"],0)
        self.assertAlmostEqual(sum(result["bridge"].values()), result["paper"]-result["net"])
        order = next(x for x in records["league"]["accounts"]["BASE"]["orders"]
                     if x["signal_day"]=="2026-12-17")
        order["credit"] += .01
        self.assertEqual(check()["status"],"MISMATCH")

    def test_unknown_price_and_corrupt_benchmark(self):
        from reconciliation import reconcile
        records = self.records()
        day = "2026-12-17"
        rec = next(x for x in records["history"]["baskets"] if x["session"]==day)
        rec["horizons"]["1"]["benchmark"]+=.0001
        self.assertEqual(reconcile(records, ROOT/"data"/"market.sqlite")[day]["status"],"MISMATCH")
        self.assertNotEqual(reconcile(self.records(), ROOT/"missing_db")[day]["status"],"MATCH")
