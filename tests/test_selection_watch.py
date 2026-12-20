"""Behavioral tests for the isolated selection lab. No return target is used to pass a test."""
from copy import deepcopy
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import market_rules as cal
import selection_lab as lab
import selection_watch as sw
import sector_xtony as sector


DAY="2026-12-18"
TS=DAY+"T16:56:00+00:00"
NOW=datetime.fromisoformat(DAY+"T17:00:00+00:00")
ENTRY="2026-12-21"
CLOSE=datetime.fromisoformat(ENTRY+"T17:30:00+00:00")


def fixture():
    days=pd.bdate_range("2026-02-01","2026-12-18")
    dates=[d.date().isoformat() for d in days if cal.trading_end(d.date())]
    rng=np.random.default_rng(368)
    rows=[]
    for d in dates:
        for k,sym in enumerate(["A","B","C","D"]):
            rows.append(dict(day=d,symbol=sym,BASE=95.-10*k,daily_excess=.03,market=-.004,
                        **{c:float(rng.uniform(1,99)) for c in lab.COMP},net1=float(rng.normal(0,.04)),
                        benchmark=.001))
    return pd.DataFrame(rows)


class Research(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel=fixture()
        cls.model=lab.fit_month(cls.panel,"2026-12")
        cls.data=cls.panel.loc[cls.panel.day==DAY,lab.KNOWN]

    def test_date_guards(self):
        self.assertEqual(cal.next_session(date(2024,4,9)),"2024-04-15")
        self.assertEqual(cal.next_session(date(2024,6,14)),"2024-06-20")
        self.assertTrue(cal.is_half_day(date(2024,4,9)))
        self.assertFalse(cal.is_half_day(date(2024,6,15)))
        self.assertFalse(cal.is_calendar_verified(date(2027,2,4)))

    def test_month_purge_and_mutation(self):
        self.assertEqual(self.model["last_label"],"2026-11-30")
        # The training label for the 30th would require a December bar.
        other=self.panel.copy()
        other.loc[other.day>="2026-11-30",["net1","BASE","benchmark"]]=1000.
        self.assertEqual(lab.fit_month(other,"2026-12"),self.model)
        with self.assertRaisesRegex(ValueError,"history"):
            lab.fit_month(other[other.day<"2026-09-15"],"2026-12")

    def test_non_signal_fields_and_model_tampering_rejected(self):
        with self.assertRaisesRegex(ValueError,"signal"):
            lab.predict(self.data.assign(net1=.5),self.model)
        bad=deepcopy(self.model)
        bad["joint"][0]+=.01
        with self.assertRaisesRegex(ValueError,"artifact"):
            lab.predict(self.data,bad)
        with self.assertRaisesRegex(ValueError,"boundary"):
            lab.predict(self.data.assign(day="2027-01-11"),self.model)
        with self.assertRaisesRegex(ValueError,"invalid feature"):
            lab.predict(self.data.assign(BASE=np.nan),self.model)

    def test_missing_selected_unchanged_and_no_substitution(self):
        p=lab.predict(self.data,self.model)
        labels=pd.DataFrame({"net1":[.01,.02,np.nan,1.0],"benchmark":0.},index=p.index)
        self.assertEqual(lab.pick(p,"BASE").symbol.tolist(),["A","B","C"])
        out=lab.outcomes(p,labels,"BASE",[DAY],20).iloc[0]
        self.assertTrue(out.missing)
        self.assertTrue(np.isnan(out.net))
        self.assertFalse(out.abstain)
        labels["net1"]=[.01,.02,-.04,.10]
        a=lab.outcomes(p,labels,"BASE",[DAY],20).iloc[0]
        self.assertAlmostEqual(a.losses,1/3)
        self.assertLess(lab.outcomes(p,labels,"BASE",[DAY],100).iloc[0].net,a.net)

    def test_cash_is_not_a_win_or_a_missing_fill(self):
        p=lab.predict(self.data,self.model).assign(SELECTIVE=np.nan)
        y=pd.DataFrame({"net1":.01,"benchmark":-.04},index=p.index)
        a=lab.outcomes(p,y,"SELECTIVE",[DAY],20)
        b=lab.outcomes(p,y,"BASE",[DAY],20)
        x=lab.comparison(a,b,pd.Series([-.04],index=[DAY]))
        self.assertEqual([x[k] for k in ("cash","active_paired","missing","success_calendar","joint_diff")],[1,0,0,0,-1])
        self.assertIsNone(x["down_positive"])
        self.assertIsNone(x["loss_rate"])

    def test_votes_and_empty_set(self):
        v=sw.votes({"A":["A","B"],"B":["B","A"],"C":["B"],"D":[]},["A","B"])
        self.assertEqual((v["accounts"],v["active"],v["distinct"]),(4,3,2))
        self.assertEqual(v["by_symbol"]["B"],{"raw":3,"distinct":2})
        with self.assertRaisesRegex(ValueError,"ballot"):
            sw.votes({"X":["B","B"]},["B"])
        with self.assertRaisesRegex(ValueError,"ballot"):
            sw.votes({"X":["C"]},["B"])

    def test_selective_and_holm(self):
        a=self.panel[self.panel.day>=DAY]
        pred=lab.predict(self.data,self.model)
        for row in lab.pick(pred,"SELECTIVE").to_dict("records"):
            self.assertGreaterEqual(row["prob"],.5)
            self.assertLessEqual(row["tail"],row["tail_prior"])
        self.assertEqual(lab.diagnostic(pred,a[["net1","benchmark"]])["missing"],0)
        days=pd.RangeIndex(60)
        control=pd.DataFrame({"net":np.tile([-.01,.01],30)},index=days)
        data={k:control.copy() for k in lab.TRIALS}
        data["ADAPT"]["net"]=.012
        p=lab.family_check(data,pd.Series(0.,index=days))
        self.assertGreater(p["ADAPT"]["bootstrap_p"],0)
        self.assertGreaterEqual(p["ADAPT"]["holm_p"],p["ADAPT"]["bootstrap_p"])
        self.assertEqual(p["TAIL"]["holm_p"],1.)

    def test_monthly_refit_is_write_once(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            sw.write(root/"selection_study.json",{"models":{}})
            training=self.panel.assign(execution_market=self.panel.benchmark)
            old=sw.month_model(root,DAY,training)
            self.assertEqual(old,self.model)
            self.assertEqual(sw.month_model(root,DAY,training.assign(net1=-.9)),old)


class Forward(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        p=fixture()
        model=lab.fit_month(p,"2026-12")
        points=p[p.day==DAY].to_dict("records")
        symbols=[i["symbol"] for i in points]
        self.radar=dict(session=DAY,generated_utc=TS,requested=575,fresh_equities=573,status="CANDIDATES",
            market_return=-.004,candidates=[dict(symbol=r["symbol"],score=r["BASE"],daily_excess=.03,
                                                 close_try=10.) for r in points])
        self.score=dict(session=DAY,published=DAY+"T16:57:00+00:00",rankings={
            "BASE":[dict(symbol=r["symbol"],score=r["BASE"],close=10.,
                         components={k:r[k] for k in lab.COMP}) for r in points]})
        self.hist={"baskets":[dict(session=DAY,generated_utc=TS,symbols=symbols,horizons={})]}
        self.cohort=dict(session=DAY,published=TS,strategies={"A":["B","A"],"B":["A","B"],"C":["B","C"]})
        self.score_file=self.root/"score_research"/("score-"+DAY+".json")
        sw.write(self.score_file,self.score)
        sw.write(self.root/"selection_study.json",dict(models={"2026-12":model}))
        sw.write(self.root/"history.json",self.hist)
        sw.write(self.root/"league.json",{"cohorts":[self.cohort]})
        self.truth=dict(status="OBSERVED",entry=ENTRY,end=ENTRY,benchmark=.005,net_proxy=.015,
                member_returns=[dict(symbol=s,net_proxy=v) for s,v in zip(symbols,[.01,.02,.04,-.01])])
        self.folder=self.root/sw.SHADOW

    def run_signal(self,**kwargs):
        return sw.daily(self.root,self.radar,NOW,ref=self.root,**kwargs)

    def test_lifecycle_idempotency_immutable_and_exact_target(self):
        first=self.run_signal()
        self.assertEqual(self.run_signal(),first)
        self.assertEqual(first["forward"]["pending"],[ENTRY])
        rec=first["signal"]
        self.assertEqual(rec["picks"]["BASE"],["A","B","C"])
        self.assertNotIn("SECTOR",rec["picks"])
        wrong=self.hist["baskets"][0]["horizons"]
        wrong["1"]=dict(self.truth,entry="2026-12-22",end="2026-12-22")
        self.assertEqual(sw.resolve(self.root,self.hist,"2026-12-22")["incomplete"],[ENTRY])
        wrong["1"]=self.truth
        self.assertEqual(sw.resolve(self.root,self.hist,DAY)["observed"],0)
        sw.write(self.root/"history.json",self.hist,replace=True)
        empty=dict(session=ENTRY,status="NO_QUALIFYING_CANDIDATES")
        report=sw.daily(self.root,empty,CLOSE,self.root)
        self.assertEqual(report["forward"]["observed"],1)
        self.assertEqual(report["forward"]["rules"]["BASE"]["hits"],1)
        self.assertFalse(report["forward"]["rules"]["BASE"]["review_ready"])
        self.assertEqual(sw.daily(self.root,empty,CLOSE,self.root),report)
        self.assertEqual(len(list(self.folder.glob("result-*.json"))),1)
        self.assertEqual(rec,sw.load(self.folder/("picks-"+DAY+".json")))
        with self.assertRaisesRegex(ValueError,"conflicting"):
            sw.write(self.folder/("picks-"+DAY+".json"),dict(rec,session="1999-01-01"))
        wrong["1"]["benchmark"]=.35
        with self.assertRaisesRegex(ValueError,"source changed"):
            sw.resolve(self.root,self.hist,ENTRY)

    def test_late_data_coverage_and_hash_fail_closed(self):
        self.radar["fresh_equities"]=395
        with self.assertRaisesRegex(ValueError,"coverage"):
            self.run_signal()
        self.radar["fresh_equities"]=575
        self.score["published"]=DAY+"T19:30:00+00:00"
        sw.write(self.score_file,self.score,replace=True)
        with self.assertRaisesRegex(ValueError,"closing record"):
            self.run_signal()
        self.assertFalse(self.folder.exists())
        self.score["published"]=TS
        sw.write(self.score_file,self.score,replace=True)
        rec=self.run_signal()["signal"]
        rec["picks"]["BASE"].reverse()
        with self.assertRaisesRegex(ValueError,"broken"):
            sw.verify(rec)

    def test_preview_never_enters_forward(self):
        self.assertEqual(sw.daily(self.root,self.radar,CLOSE,self.root)["status"],"OUTSIDE_WINDOW")
        rec=self.run_signal(preview=True)["signal"]
        self.assertFalse(self.folder.exists())
        with self.assertRaisesRegex(ValueError,"invalid publication"):
            sw.verify(rec)

    def test_late_sector_info_cannot_change_live_order(self):
        sectors=self.root/"selection_sectors.csv"
        sectors.write_text("day,symbol,broad,industry,source,captured\n"+"".join(
            f"{DAY},{s},XUSIN,FOOD,https://example.org,2026-12-20\n" for s in "ABCD"))
        self.assertEqual(len(self.run_signal(preview=True)["signal"]["picks"]["SECTOR"]),1)
        self.assertNotIn("SECTOR",self.run_signal()["signal"]["picks"])

    def test_price_conflict_blocks_without_row_removal(self):
        (self.root/"closes.csv").write_text("symbol,day,close,source\nA,"+DAY+",20,https://example.org\n")
        with self.assertRaisesRegex(ValueError,"price discrepancy"):
            self.run_signal()
        self.assertFalse(self.folder.exists())


class SectorTests(unittest.TestCase):
    def test_retry_missing_index_uses_same_source_and_fails_closed_on_bad_benchmark(self):
        d=pd.bdate_range(end=DAY,periods=22)
        s=pd.Series(np.linspace(100,120,len(d)),index=d)
        frame=pd.DataFrame({"Close":s})
        b=s.copy()
        b.index=b.index.strftime("%Y-%m-%d")
        src=SimpleNamespace(CFG={"benchmark":"M"},load=lambda db,s:pd.DataFrame({"adj_close":b}))
        with patch.dict(sector.SECTORS,{"TEST.IS":"Test"},clear=True),patch("yfinance.download",return_value={}),patch("yfinance.Ticker") as retry:
            retry.return_value.history.return_value=frame
            out=sector.collect(None,src,{"status":"CANDIDATES","session":DAY})
            self.assertEqual(out["rows"][0]["via"],"same_provider_retry")
            self.assertAlmostEqual(out["rows"][0]["relative20"],0.)
            self.assertIsNone(sector.compare(b,b*0,DAY))
            self.assertIsNone(sector.compare(b.iloc[:-1],b,DAY))
            self.assertIsNone(sector.compare(pd.concat([b,b]),b,DAY))

    def test_no_rate_limit_loop(self):
        with patch("yfinance.download",return_value={}),patch("yfinance.Ticker") as retry:
            retry.return_value.history.side_effect=RuntimeError("HTTP 429")
            src=SimpleNamespace(CFG={"benchmark":"BM"},load=lambda *x:pd.DataFrame({"adj_close":[1.]},index=[DAY]))
            result=sector.collect(None,src,{"status":"CANDIDATES","session":DAY})
            self.assertEqual(retry.call_count,1)
            self.assertEqual(len(result["errors"]),len(sector.SECTORS))


class ViewAndArchive(unittest.TestCase):
    def test_research_view_all_inputs(self):
        from streamlit.testing.v1 import AppTest
        root=Path(__file__).resolve().parents[1]
        a=AppTest.from_file(str(root/"app.py"),default_timeout=28).run()
        a.radio(key="xt_navigation").set_value("Araştırma").run()
        a.selectbox(key="qh_research").set_value("Seçim deneyleri").run()
        self.assertFalse(a.exception)
        for option in a.selectbox(key="sx_period").options:
            a.selectbox(key="sx_period").set_value(option).run()
            self.assertFalse(a.exception,option)
        for rule in lab.TRIALS[1:]:
            a.selectbox(key="sx_rule").set_value(rule).run()
            self.assertFalse(a.exception,rule)

    def test_archive_has_reproducible_inputs_no_champion(self):
        folder=Path(__file__).resolve().parents[1]/"output"/"xtony"
        p=sw.load(folder/"selection_preview.json")
        self.assertEqual(p["status"],"RETROSPECTIVE_PREVIEW")
        self.assertEqual(p["forward"]["observed"],0)
        s=p["signal"]
        report=sw.load(folder/"selection_study.json")
        self.assertEqual(report["champion_promoted"],0)
        model=report["models"][s["session"][:7]]
        self.assertEqual(model["model_hash"],s["model_hash"])
        preds=lab.predict(pd.DataFrame(s["inputs"])[lab.KNOWN],model)
        for rule in lab.TRIALS:
            self.assertEqual(lab.pick(preds,rule).symbol.tolist(),s["picks"][rule])
        v=report["periods"]["all_20"]["rules"]
        for record in v.values():
            self.assertEqual(record["days"],record["traded"]+record["cash"])
            self.assertLessEqual(record["paired"],record["days"]-record["missing"])

    def test_missing_training_period_reported_whole(self):
        p=fixture()
        p=p[(p.day<"2026-09-01") | (p.day>="2026-10-01")]
        skipped={}
        _,models=lab.rolling(p,"2026-10-01",skipped=skipped)
        self.assertIn("2026-10",skipped)
        self.assertNotIn("2026-10",models)
        self.assertEqual(skipped["2026-10"]["days"],p[p.day.str.startswith("2026-10")].day.nunique())

    def test_casebook_counts_only_frozen_members_and_observed_entries(self):
        from selection_watch_view import recent_cases
        syms=list("ABCDE")
        rec=dict(session=DAY,generated_utc=TS,symbols=syms,horizons={"1":dict(status="OBSERVED",entry=ENTRY,
            end=ENTRY,benchmark=.01,net_proxy=.01,member_returns=[
            dict(symbol=s,net_proxy=r) for s,r in zip(syms,[.01,.02,-.03,.05,0.])])})
        rows=recent_cases({"baskets":[rec,deepcopy(rec),dict(rec,horizons={})]}, {})
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["wins"],1)
        self.assertEqual(rows[0]["weakest"],"C")
        self.assertEqual(rows[0]["missed"],[("D",.05,"—")])

    def test_empty_trades_cannot_unlock_review(self):
        a=dict(picks={"BASE":["A"],"SELECTIVE":[]},forecasts=[])
        b=dict(benchmark=-.01,rules={"BASE":dict(active=True,net=.01,n=1,loss=0,joint=True),
                                     "SELECTIVE":dict(active=False,net=0.,n=0,loss=0,joint=False)})
        stats=sw.aggregate([(a,b)]*75)["rules"]["SELECTIVE"]
        self.assertFalse(stats["review_ready"])
        self.assertEqual((stats["active"],stats["base_hits"]),(0,75))
