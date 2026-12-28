import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

import archive_xtony
import lab_xtony
import league_xtony
from market_rules import net_return
from performance_xtony import evaluate_cohort, summary
from radar_research import basket
from radar_review import alternatives, outcome, paired_monitor, points, record_for, target
from score_xtony import panel
import xtony


ROOT = Path(__file__).resolve().parents[1]


def frame(dates):
    return pd.DataFrame(dict(open=100., high=109., low=94., close=101.,
                             adj_close=101., volume=1e6), index=dates)


def cohort():
    return {"session":"2026-12-17", "generated_utc":"2026-12-17T18:00:00+00:00",
            "symbols":["A"], "factors":{"A":1.}}


def setup():
    dates=pd.bdate_range("2026-08-31",periods=62).strftime("%Y-%m-%d")
    b=frame(dates)
    b["adj_close"]=b["close"]=np.tile([101.,100.],31)
    x=frame(dates)
    x["adj_close"]=x["close"]=100 + np.arange(62)*.03
    return x,b


class JournalTests(unittest.TestCase):
    def test_gap_and_missing_stock_must_not_roll_or_reduce(self):
        b=frame(["2026-12-17","2026-12-21"])
        r=cohort()
        evaluate_cohort(r,b,lambda s:b,b.index[-1])
        self.assertEqual(r["horizons"]["1"]["status"],"INCOMPLETE")
        self.assertEqual(r["horizons"]["1"]["missing_sessions"],["2026-12-18"])
        self.assertEqual(lab_xtony.day_after(b,"2026-12-17"),"2026-12-18")
        a=league_xtony.account("BASE")
        c=dict(session=r["session"],published=r["generated_utc"],strategies={"BASE":[]},items=[])
        league_xtony.advance(a,"BASE",[c],b,lambda s:b,"2026-12-21")
        self.assertEqual(a["blocked"]["day"],"2026-12-18")
        self.assertFalse(a["sessions"])
        b=frame(["2026-12-17","2026-12-18","2026-12-21"])
        r["symbols"].append("B")
        evaluate_cohort(r,b,lambda s:b if s=="A" else b.iloc[:1],b.index[-1])
        self.assertEqual(r["horizons"]["1"]["missing_symbols"],["B"])
        evaluate_cohort(r,b,lambda s:b,b.index[-1])
        self.assertEqual(r["horizons"]["1"]["status"],"OBSERVED")
        self.assertEqual(r["horizons"]["2"]["end"],"2026-12-21")
        self.assertEqual(r["horizons"]["3"]["status"],"PENDING")

    def test_downside_and_signal_day_have_distinct_windows(self):
        b=frame(["2026-12-17","2026-12-18"])
        b.loc["2026-12-17",["close","adj_close"]]=96
        b.loc["2026-12-18","open"]=105
        r=cohort()
        evaluate_cohort(r,b,lambda s:b,"2026-12-18")
        h,ret=outcome(r)
        self.assertGreater(h["market_close_return"],0)
        self.assertLess(h["benchmark"],0)
        self.assertAlmostEqual(ret["A"],net_return(105,101))
        self.assertEqual(summary({"baskets":[r]})["stats"]["1"]["down_market_observations"],1)
        lab=dict(session=r["session"],published=r["generated_utc"],
                 strategies={"BASE":["A"]},items=[{"symbol":"A","factor":1.}])
        self.assertTrue(lab_xtony.outcome(lab,"BASE",b,lambda s:b,"2026-12-18")["market_down"])

    def test_duplicate_summary_uses_earliest_basket_in_curve_and_stats(self):
        b=frame(["2026-12-17","2026-12-18"])
        r=evaluate_cohort(cohort(),b,lambda s:b,"2026-12-18")
        late=copy.deepcopy(r)
        late["generated_utc"]="2026-12-17T19:00:00+00:00"
        late["horizons"]["1"]["net_proxy"]=.4
        v=summary({"baskets":[late,r]})
        self.assertEqual(v["stats"]["1"]["duplicates_excluded"],1)
        self.assertAlmostEqual(v["stats"]["1"]["mean_net_proxy"],v["curve"][0]["net_proxy"])

    def test_archive_without_precise_publication_cannot_count_as_forward(self):
        from tempfile import TemporaryDirectory
        from score_xtony import forward
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root/"score-2026-12-17.json"
            for stamp in (None,"","2026-12-17T19:00:00","invalid"):
                path.write_text(json.dumps({"session":"2026-12-17","published":stamp}))
                self.assertEqual(forward(root,None,None,None,"2026-12-18")["observed"],0)
            self.assertFalse(list(root.glob("result-*.json")))

    def test_duplicate_and_invalid_quotes_rejected(self):
        f,b=setup()
        self.assertIsNone(xtony.measure(f,b)[1])
        f.iloc[-5, f.columns.get_loc("adj_close")]=np.nan
        self.assertEqual(xtony.measure(f,b)[1],"nonfinite")
        a=frame(["2026-12-17","2026-12-18","2026-12-18"])
        self.assertIsNone(lab_xtony.quote(a,"2026-12-18"))
        self.assertEqual(evaluate_cohort(cohort(),a,lambda _:a,"2026-12-18")["horizons"]["1"]["status"],"INCOMPLETE")

    def test_score_panel_direction_and_missing_day(self):
        f,b=setup()
        d="2026-11-25"
        b.loc[d]=[105,109,94,101,101,1e6]
        f.loc[d]=[100,109,94,101,101,1e6]
        p=panel(f,b,"A")
        self.assertLess(p.execution_market.iloc[-1],0)
        self.assertAlmostEqual(p.execution_market.iloc[-1],101/105-1)
        f.index=b.index=[*f.index[:-1],"2026-11-26"]
        p=panel(f,b,"A")
        self.assertTrue(pd.isna(p.execution_market.iloc[-1]))
        self.assertTrue(pd.isna(p.net1.iloc[-1]))

    def test_full_pool_ranking_reject_log_and_frozen_breakdown(self):
        f,b=setup()
        stocks=["A"+str(i) for i in range(18)]
        def load(_,s):
            if s=="INDEX":return b
            g=f.copy()
            g.loc[g.index[-1],"volume"]+=100*int(s[1:])
            if s=="A0":g.loc[g.index[-1],["close","adj_close"]]=g.close.iloc[-2]
            return g
        core=SimpleNamespace(CFG={"symbols":stocks,"benchmark":"INDEX"},load=load)
        r=xtony.radar(None,core,dict(quality={"benchmark_last_bar":b.index[-1],"benchmark_fresh":True},
            generated_utc="2026-11-24T18:00:00Z",mode="live",fetch_log=[{"symbol":s,"status":"ok"} for s in stocks]))
        self.assertEqual(len(r["candidates"]),15)
        self.assertEqual(len(r["selection_audit"]["below_cap"]),2)
        self.assertEqual(r["selection_audit"]["single_gate"][0]["symbol"],"A0")
        snap=archive_xtony.snapshot(r)
        self.assertAlmostEqual(points(snap)["A17"]["volume_ratio"],10.)
        self.assertAlmostEqual(points(snap)["A3"]["volume_ratio"],30/17,places=5)
        for x in snap["candidates"]:
            self.assertAlmostEqual(sum(x.pop("score_points").values()),x["score"],delta=.00501)
        self.assertEqual(points(snap),{})

    def test_preopen_and_late_alternatives_do_not_rewrite_frozen_rows(self):
        b=frame(["2026-12-17","2026-12-18"])
        r=evaluate_cohort(cohort(),b,lambda s:b,"2026-12-18")
        snap={"session":r["session"],"published":r["generated_utc"],
              "rankings":{"BASE":[{"symbol":"A"}],"DEFENSIVE":[{"symbol":"A"}]}}
        orig=copy.deepcopy(r)
        self.assertEqual(len(paired_monitor({"baskets":[r]},lambda name:snap)[0]),1)
        snap["published"]="2026-12-18T08:01:00Z"
        self.assertFalse(alternatives(r,snap,{}))
        self.assertEqual(orig,r)
        r["horizons"]["1"]["entry"]="2026-12-21"
        self.assertFalse(outcome(r)[1])
        self.assertEqual(target(dict(r,session="2026-12-18")),"2026-12-21")
        self.assertNotIn("score",record_for(r,{"replay":{r["session"]:snap}})["candidates"][0])

    def test_research_never_replaces_missing_winner(self):
        p=pd.DataFrame({"symbol":["AAA","BBB"],"day":["2026-12-16"]*2,"daily_excess":[.02,.01],
                        "BASE":[90,80],"net1":[np.nan,.09],"benchmark":[.02,.02]})
        r=basket(p,("BASE",1,None)).iloc[0]
        self.assertTrue(np.isnan(r.net))
        self.assertEqual(r.matched,0)

    def test_navigate_from_overview_and_change_day(self):
        from streamlit.testing.v1 import AppTest
        at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=20).run()
        self.assertFalse(at.exception)
        at.radio(key="xt_navigation").set_value("Hisse Radar").run()
        at.selectbox(key="v982_radar").set_value("Seçim günlüğü").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.selectbox(key="v982_radar").value,"Seçim günlüğü")
        latest=max(x["session"] for x in json.loads((ROOT/"output/xtony/history.json").read_text())["baskets"])
        at.selectbox(key="review_session").set_value(latest).run()
        self.assertFalse(at.exception)
        self.assertGreater(len(at.dataframe),1)
