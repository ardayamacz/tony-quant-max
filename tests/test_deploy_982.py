"""Release regressions, runnable even without a research market database."""
from datetime import datetime
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import run_daily_forward as daily
from v982_execution_engine import ExecutionConfig, independent_verify_orders_replay, run_integrated_execution


class ReleaseGates(unittest.TestCase):
    def sim(self, opens, *, close=None, vol=None, high=None, weights=None, **params):
        op = np.array(opens, float)[:,None]
        close = op.copy() if close is None else np.array(close, float)[:,None]
        vol = np.full_like(op, 1e8) if vol is None else np.array(vol,float)[:,None]
        high = op if high is None else np.array(high,float)[:,None]
        tw = np.ones(len(op)) if weights is None else np.array(weights)
        cfg = ExecutionConfig(top_k=1, rebal_step=1, **params)
        return run_integrated_execution(np.ones_like(op),op,high,op,close,vol,tw,
                                        np.zeros(len(op)),1,cfg=cfg)

    def test_open_cannot_see_high_or_future_volume(self):
        baseline = self.sim([100,110], n_tranches=1)
        changed = self.sim([100,110], high=[100,118], n_tranches=1)
        self.assertEqual(baseline["orders_log"], changed["orders_log"])
        self.assertFalse(changed["orders_log"])
        a = self.sim([100,100],vol=[1e7,100],n_tranches=1)
        b = self.sim([100,100],vol=[1e7,1e7],n_tranches=1)
        self.assertEqual(a["orders_log"], b["orders_log"])
        self.assertGreater(a["n_orders"], 0)

    def test_total_symbol_cap_and_missing_volume(self):
        r = self.sim([100,100],vol=[50000,1e7],n_tranches=4)
        self.assertEqual(sum(x["lots"] for x in r["orders_log"]),50)
        for cap in [0., np.nan]:
            self.assertEqual(self.sim([100,100],vol=[cap,1e7])["n_orders"],0)

    def test_initial_day_loss_included(self):
        r = self.sim([100,100],close=[100,95],n_tranches=1,cost_one_way=0)
        self.assertEqual((r["ret_pct"],r["mdd_pct"]),(-5.,-5.))

    def test_ppf_and_pending_cash_daily_replay(self):
        c = np.full((6,1),100.)
        w = np.array([0,0,1,0,0,1])
        rf = np.array([0,0,0.01,0.01,-0.01,0.01])
        x = run_integrated_execution(c,c,c,c,c,None,w,rf,1,
            cfg=ExecutionConfig(top_k=1,n_tranches=1,rebal_step=1))
        self.assertGreater(x["total_tax_tl"],0.)
        trace = []
        independent_verify_orders_replay(x["orders_log"],c,rf,1,5,
            use_ppf_sleeve=True, fund_log=x["fund_log"],daily_trace=trace)
        np.testing.assert_allclose(trace,x["daily_eq"],atol=1e-7,rtol=0)
        # The share sale on session 3 is pending until session 4.
        sale = next(o for o in x["orders_log"] if o["side"] == "SELL" and o["t"] == 3)
        pending = sale["lots"] * sale["px"] - sale["fee"]
        self.assertGreater(pending, 100000.)
        # Only the small residual from rounding to whole lots earns the fund return.
        self.assertAlmostEqual(trace[3],pending+(trace[2]-pending)*(1+rf[4]),places=6)

    def test_forward_time_and_coverage(self):
        for ts,cov in [("2026-12-21T10:00:00+03:00",1),("2026-12-21T09:15:00+03:00",27/575),
                       ("2026-12-20T09:15:00+03:00",1)]:
            with self.assertRaises(ValueError):
                daily.live_guard("2026-12-18",datetime.fromisoformat(ts),cov)
        daily.live_guard("2026-12-18",datetime.fromisoformat("2026-12-21T09:15:00+03:00"),1)

    def test_settlement_does_not_jump_over_missing_target_day(self):
        with tempfile.TemporaryDirectory() as root, patch.object(daily,"_append_log"), \
                patch.object(daily,"completed_session",return_value="2026-12-18"), \
                patch.object(daily,"MARKET_DB",Path(root)/"market.sqlite"):
            f = Path(root)/"forward.sqlite"
            con = daily._init_forward_db(f)
            con.execute("INSERT INTO forward_predictions VALUES ('test','2026-12-16','m','hash','A',1,1,'SYNTHETIC_TEST','PENDING_OUTCOME','test')")
            con.commit()
            mk = sqlite3.connect(daily.MARKET_DB)
            mk.execute("create table bars(symbol,day,open,close)")
            mk.execute("insert into bars values('A','2026-12-18',100,105)")
            mk.commit()
            daily.cmd_settle_run(f)
            self.assertEqual(con.execute('select count(*) from forward_settlements').fetchone()[0],0)
            mk.execute("insert into bars values('A','2026-12-17',100,102)")
            mk.commit()
            daily.cmd_settle_run(f)
            daily.cmd_settle_run(f)
            self.assertEqual(con.execute('select settle_day from forward_settlements').fetchall(),[('2026-12-17',)])
            mk.close()
            con.close()
