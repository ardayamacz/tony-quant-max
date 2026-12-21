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

class ForwardChecks(unittest.TestCase):
    def test_real_frozen_release_no_imputation_drift(self):
        import run_daily_forward as daily
        from v982_prediction_api import predict_universe
        from tempfile import TemporaryDirectory
        from v970_daily_divergence_and_indicators import compute_extra_indicators
        from v968_core_and_research import build_prediction_matrix
        frozen = daily.verify_frozen_manifest()
        expected = {"V982_ELASTICNET_NO_CLIP":-.010332012549042702,
                    "V982_EXTRA_TREES_TOP1":.0070743386722610015,
                    "V982_EXTRA_TREES_TOP5":.037988241064704914,
                    "V982_LOGREG_ABS_POS":.4218010902404785}
        for e in frozen["artifacts"]:
            if e["kind"]=="deterministic_strategy":
                spec = json.loads((ROOT/e["relative_path"]).read_text())
                self.assertEqual(spec["params"], e["params"])
                self.assertEqual(spec["champion_promoted"],0)
                continue
            x = np.zeros((3,25))
            x[1,::2] = np.nan
            x[2,:] = np.inf
            pred = predict_universe(daily.load_model(e), x, np.zeros(3,int),np.arange(3),"test",
                                    mode="SYNTHETIC_TEST",is_classifier=e["kind"]=="ml_classifier")
            np.testing.assert_allclose(pred.score, expected.pop(e["artifact_id"]), rtol=1e-6)
        self.assertFalse(expected)
        with TemporaryDirectory() as t:
            path = Path(t)/"unreviewed.json"
            frozen["artifacts"][0]["feature_schema"].reverse()
            path.write_text(json.dumps(frozen))
            with self.assertRaises(RuntimeError):
                daily.verify_frozen_manifest(path)
            frozen["champion_promoted"]=1
            path.write_text(json.dumps(frozen))
            with self.assertRaises(RuntimeError):
                daily.verify_frozen_manifest(path)

    def test_missing_schema_and_blocked_fills(self):
        import run_daily_forward as daily
        from tempfile import TemporaryDirectory
        from contextlib import closing
        import sqlite3
        with TemporaryDirectory() as td:
            path=Path(td)/"prices.sqlite"
            self.assertFalse(daily.inspect_market(path)["parity_ok"])
            self.assertFalse(path.exists())
            with closing(sqlite3.connect(path)) as db, closing(daily._init_forward_db(Path(td)/"test.db")) as con:
                db.execute("create table bars(symbol,day,open,close,low,high,volume,adj_close,source)")
                db.executescript("""insert into bars values ('S','2025-06-05',100,100,99,100,10,100,'test');
                    insert into bars values ('S','2025-06-10',100,103,98,105,0,103,'test');""")
                con.execute("insert into forward_predictions values ('x','2025-06-05','m','hash','S',1,1,'BACKFILLED_HISTORICAL','PENDING_OUTCOME','u')")
                self.assertIn("missing table: data_quality",daily.inspect_market(path)["errors"])
                self.assertEqual(daily._settle(con,db)["newly_settled"],0)
                db.execute("update bars set volume=10")
                self.assertEqual(daily._settle(con,db)["newly_settled"],1)
                self.assertEqual(daily._settle(con,db)["newly_settled"],0)
                self.assertAlmostEqual(con.execute("select net_return from settlement_costs").fetchone()[0],102.897/100.1-1)
                self.assertAlmostEqual(con.execute("select net_ret_25bps from forward_settlements").fetchone()[0],.0275)

class CapacityChecks(unittest.TestCase):
    def test_prior_volume_is_not_relative_volume_or_a_confirmed_lock(self):
        from liquidity import capacity
        from market_rules import next_session
        from datetime import date
        days=["2026-06-01"]
        for i in range(60):
            days.append(next_session(date.fromisoformat(days[-1])))
        bars=[dict(day=d,volume=1000000,close=20,high=21,low=19) for d in days]
        bars[-1]["volume"]=250000
        result=capacity(bars)
        self.assertEqual((result["adv20"],result["adv60"],result["ratio"]),(20e6,20e6,.25))
        self.assertAlmostEqual(result["normal"],.05)
        self.assertAlmostEqual(result["stress"],.5)
        self.assertIsNone(result["confirmed_halt"])
        self.assertIsNone(capacity(bars[:-4]+bars[-3:])["share"])
        bars[-1].update(close=22,high=22,low=22)
        self.assertTrue(capacity(bars)["lock_proxy"])
        bars[-1]["volume"]=0
        self.assertEqual(capacity(bars)["status"],"Sıfır hacim")
        self.assertEqual(capacity(bars,suspended=True)["status"],"İşlem durduruldu")
        bars[-1]["volume"]=None
        self.assertEqual(capacity(bars)["status"],"Eksik veri")

    def test_block_and_missing_mark_preserve_wealth(self):
        op=np.array([[100.],[100.],[90.],[np.nan]])
        r=run_integrated_execution(np.ones_like(op),op,op,op,op,np.ones_like(op)*2e6,
            np.array([0,1,0,0]),np.zeros(4),1,cfg=ExecutionConfig(top_k=1,n_tranches=1,
                                        rebal_step=1,cost_one_way=0,use_ppf_sleeve=False))
        self.assertEqual(r["n_orders"],1)
        self.assertEqual(r["blocked_sells"],2)
        self.assertEqual({b["reason"] for b in r["blocked_details"]},{"limit_proxy","missing_open"})
        self.assertEqual(r["stale_marks"],{0:1})
        np.testing.assert_allclose(r["daily_eq"],[100000,90000,90000])

class SnapshotChecks(unittest.TestCase):
    def test_rate_limit_blocks_other_symbols_and_preserves_last_success(self):
        import pandas as pd
        from datetime import datetime, timezone, timedelta
        from tempfile import TemporaryDirectory
        from company_xtony import fetch, TABLES
        from provider import Breaker
        from snapshots import atomic_json
        class Stub:
            def get_info(self):
                return {"marketCap":100}
            def get_income_stmt(self,freq):
                return pd.DataFrame({"2026-09-30":{fields[0]:5 for fields in TABLES.values()}})
            get_balance_sheet=get_cashflow=get_income_stmt
            def get_news(self,count):return []
        clock=[0.]
        calls=[]
        def limited(sym):
            calls.append(sym)
            raise RuntimeError("Crumb fetch rate-limited HTTP 429")
        with TemporaryDirectory() as d:
            opts=dict(directory=d,breaker=Breaker(lambda:clock[0]))
            latest=fetch("A",factory=lambda _:Stub(),**opts)
            self.assertFalse(latest["stale"])
            self.assertFalse(fetch("A",factory=limited,**opts)["stale"])
            path=next(Path(d).glob("*.json"))
            stored=json.loads(path.read_text())
            stored["fetched_utc"]=(datetime.now(timezone.utc)-timedelta(hours=2)).isoformat()
            atomic_json(path,stored)
            for sym in ("A","B","A"):
                out=fetch(sym,factory=limited,refresh=True,**opts)
                self.assertTrue(out["stale"])
                self.assertIn("429",out["errors"][0])
            self.assertEqual(out["metrics"],latest["metrics"])
            self.assertEqual(calls,["A"])
            with self.assertRaises(ValueError):
                atomic_json(path,{"x":float('nan')})
            self.assertEqual(json.loads(path.read_text()),stored)
            clock[0]=301
            self.assertFalse(fetch("A",factory=lambda _:Stub(),**opts)["stale"])
            path.write_text("{")
            self.assertIsNone(fetch("A",factory=limited,**opts)["fetched_utc"])

    def test_real_http_429_stops_transport_before_second_hit(self):
        from http.server import HTTPServer, BaseHTTPRequestHandler
        from threading import Thread
        from unittest.mock import patch
        import provider
        class Reject(BaseHTTPRequestHandler):
            def do_GET(self):
                self.server.hits+=1
                self.send_response(429)
                self.send_header("Retry-After","500")
                self.end_headers()
        with HTTPServer(("127.0.0.1",0),Reject) as server, patch.object(provider,"YAHOO",provider.Breaker(lambda:10)):
            server.hits=0
            thread=Thread(target=server.serve_forever,daemon=True)
            thread.start()
            try:
                for _ in range(2):
                    with self.assertRaises(provider.RateLimited):
                        provider.session().get(f"http://127.0.0.1:{server.server_port}/")
                self.assertEqual(server.hits,1)
                self.assertEqual(provider.YAHOO.until,510)
            finally:
                server.shutdown()
                thread.join(2)
