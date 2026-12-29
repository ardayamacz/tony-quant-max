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
        self.assertTrue(cal.is_calendar_verified(date(2027,2,4)))
        self.assertFalse(cal.is_calendar_verified(date(2028,2,4)))
        self.assertEqual(cal.next_session(date(2027,3,8)), "2027-03-12")
        self.assertEqual(cal.next_session(date(2027,5,14)), "2027-05-20")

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

    def test_changed_third_pick_cannot_become_the_frozen_reference(self):
        self.cohort["strategies"]["BASE"]=["A","B","D"]
        sw.write(self.root/"league.json",{"cohorts":[self.cohort]},replace=True)
        with self.assertRaisesRegex(ValueError,"league base differs"):
            self.run_signal()
        self.assertFalse(list(self.folder.glob("picks-*.json")))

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


    def partial_history(self, excluded=()):
        from performance_xtony import evaluate_cohort
        book=deepcopy(self.hist)
        b=book["baskets"][0]
        b["factors"]={s:1. for s in b["symbols"]}
        def frame(symbol):
            if symbol in excluded:
                return None
            close={"A":104.,"B":102.,"C":98.,"D":101.}.get(symbol,100.)
            return pd.DataFrame(dict(open=[100.],high=[108.],low=[90.],close=[close],
                                     adj_close=[close],volume=[1000.]),index=[ENTRY])
        evaluate_cohort(b,frame("M"),frame,ENTRY)
        return book

    def test_missing_unselected_does_not_censor_complete_first_three(self):
        from radar_review import outcome
        self.run_signal()
        history=self.partial_history({"D"})
        b=history["baskets"][0]
        self.assertEqual(b["horizons"]["1"]["status"],"INCOMPLETE")
        self.assertEqual(outcome(b)[1],{})
        out=sw.resolve(self.root,history,ENTRY)
        self.assertEqual(out["observed"],1)
        self.assertEqual(out["incomplete"],[ENTRY])
        self.assertEqual(out["rules"]["BASE"]["n"],1)
        self.assertEqual(out["scored"],3)
        self.assertEqual(out,sw.resolve(self.root,history,ENTRY))
        self.assertEqual(len(list(self.folder.glob("partial-*"))),1)
        complete=sw.resolve(self.root,self.partial_history(),ENTRY)
        self.assertEqual(complete["incomplete"],[])
        self.assertEqual(complete["observed"],1)
        self.assertEqual(complete["scored"],4)
        self.assertEqual(complete["rules"]["BASE"],out["rules"]["BASE"])

    def test_missing_selected_is_not_repaired_or_counted_as_cash(self):
        self.run_signal()
        out=sw.resolve(self.root,self.partial_history({"C"}),ENTRY)
        self.assertEqual(out["observed"],0)
        self.assertTrue(all(r["n"]==0 for r in out["rules"].values()))
        self.assertEqual(out["incomplete"],[ENTRY])
        self.assertEqual(out["scored"],3)
        evidence=sw.load(next(self.folder.glob("partial-*")))
        self.assertNotIn("BASE",evidence["rules"])
        self.assertNotIn("C",evidence["net"])

    def test_late_member_cannot_overwrite_measured_prices(self):
        self.run_signal()
        h=self.partial_history({"D"})
        sw.resolve(self.root,h,ENTRY)
        x=self.partial_history()
        z=x["baskets"][0]["horizons"]["1"]
        z["member_returns"][0]["net_proxy"]+=.01
        z["net_proxy"]+=.0025
        with self.assertRaisesRegex(ValueError,"partial settlement"):
            sw.resolve(self.root,x,ENTRY)

    def test_rounded_index_keeps_first_shadow_result_with_dated_evidence_only(self):
        from feedback_store import freeze
        from bist_daily import source
        self.run_signal()
        book=self.partial_history({"D"})
        quote=book["baskets"][0]["horizons"]["1"]["verified_index"]
        quote.update(open=11116.4501953125,close=11073.509765625)
        sw.resolve(self.root,book,ENTRY)
        original=next(self.folder.glob("partial-*"))
        before=original.read_bytes()
        pair=[quote["open"],quote["close"]]
        quote.update(open=11116.5,close=11073.5)
        later="2026-12-22"
        with self.assertRaisesRegex(ValueError,"index"):
            sw.resolve(self.root,book,later)
        freeze(self.root/"feedback_v1"/("market-"+ENTRY+".json.gz"),
               dict(day=ENTRY,url=source(ENTRY),benchmark=pair,seen=CLOSE.isoformat()))
        with self.assertRaisesRegex(ValueError,"index"):
            sw.resolve(self.root,book,ENTRY)
        result=sw.resolve(self.root,book,later)
        self.assertEqual(result["incomplete"],[ENTRY])
        self.assertEqual(original.read_bytes(),before)
        quote["close"]=11073.6
        with self.assertRaisesRegex(ValueError,"index"):
            sw.resolve(self.root,book,later)
        self.assertEqual(original.read_bytes(),before)

    def test_old_index_conflict_preserves_independent_new_signal_only(self):
        self.run_signal()
        history=self.partial_history({"D"})
        sw.resolve(self.root,history,ENTRY)
        partial=next(self.folder.glob("partial-*"))
        untouched=partial.read_bytes()
        monitor=(self.root/"shadow_monitor.json").read_bytes()
        h=history["baskets"][0]["horizons"]["1"]
        h["verified_index"]["close"]=99.
        stamp=ENTRY+"T16:56:00+00:00"
        history["baskets"].append(dict(self.hist["baskets"][0],session=ENTRY,generated_utc=stamp))
        sw.write(self.root/"history.json",history,replace=True)
        cohort=dict(self.cohort,session=ENTRY,published=stamp)
        sw.write(self.root/"league.json",{"cohorts":[self.cohort,cohort]},replace=True)
        sw.write(self.root/"score_research"/("score-"+ENTRY+".json"),dict(self.score,session=ENTRY,published=stamp))
        current=dict(self.radar,session=ENTRY,generated_utc=stamp)
        new_file=self.folder/("picks-"+ENTRY+".json")
        with self.assertRaisesRegex(ValueError,"coverage"):
            sw.daily(self.root,dict(current,fresh_equities=1),CLOSE,self.root)
        self.assertFalse(new_file.exists())
        for _ in range(2):
            with self.assertRaisesRegex(ValueError,ENTRY+" index"):
                sw.daily(self.root,current,CLOSE,self.root)
            self.assertEqual(partial.read_bytes(),untouched)
            self.assertEqual((self.root/"shadow_monitor.json").read_bytes(),monitor)
            self.assertFalse((self.folder/("result-"+DAY+".json")).exists())
            sw.verify(sw.load(new_file))
        self.assertEqual(sw.load(new_file)["source_utc"],stamp)
        h["verified_index"]["close"]=100.
        sw.write(self.root/"history.json",history,replace=True)
        self.assertEqual(sw.daily(self.root,current,CLOSE,self.root)["forward"]["incomplete"],[ENTRY])

    def test_partial_price_and_membership_must_reconcile(self):
        self.run_signal()
        h=self.partial_history({"D"})
        row=h["baskets"][0]["horizons"]["1"]["verified_members"][0]
        row["net_proxy"]+=.002
        with self.assertRaisesRegex(ValueError,"partial net"):
            sw.resolve(self.root,h,ENTRY)
        row["symbol"]="D"
        with self.assertRaisesRegex(ValueError,"incomplete basket"):
            sw.resolve(self.root,h,ENTRY)

    def test_partial_scope_is_identical_in_casebook_and_comparison(self):
        from radar_review import alternatives, measured_baskets, paired_monitor
        from selection_watch_view import recent_cases
        h=self.partial_history({"D"})
        rows=self.score["rankings"]["BASE"]
        self.score["rankings"]["DEFENSIVE"]=rows[:3]
        self.assertEqual(list(measured_baskets(h)),[])
        case=recent_cases(h,{})[0]
        self.assertEqual(case["missing"],1)
        self.assertEqual(case["missed"],[])
        pair=paired_monitor(h,lambda _: self.score)[0][0]
        self.assertAlmostEqual(pair["base"],case["top"])
        self.score["rankings"]["DEFENSIVE"]=rows[1:]
        self.assertIsNone(alternatives(h["baskets"][0],self.score,{})[-1][2])
        self.assertEqual(paired_monitor(h,lambda _:self.score),([],1))
        self.assertEqual(recent_cases(self.partial_history({"B"}),{}),[])

    def test_corrupt_partial_snapshot_is_excluded_from_display(self):
        from selection_watch_view import recent_cases
        h=self.partial_history({"D"})
        h["baskets"][0]["horizons"]["1"]["verified_index"]["open"]=0.
        self.assertEqual(recent_cases(h,{}),[])
        with self.assertRaisesRegex(ValueError,"partial prices"):
            sw.observations_by_source(h)

    def test_duplicate_sources_rejected(self):
        self.run_signal()
        h=self.partial_history()
        h["baskets"].append(deepcopy(h["baskets"][0]))
        with self.assertRaisesRegex(ValueError,"duplicate"):
            sw.resolve(self.root,h,ENTRY)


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
        a.radio(key="xt_navigation").set_value("Diğer").run()
        a.selectbox(key="xt_more").set_value("Araştırma").run()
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


class EligibilityAndExecution(unittest.TestCase):
    def test_consecutive_gaps_do_not_move_an_outcome_to_a_later_session(self):
        from score_xtony import aligned_benchmark
        idx=["2026-12-15","2026-12-18"]
        frame=pd.DataFrame({"close":[100.,120.]},index=idx)
        result=aligned_benchmark(frame)
        self.assertEqual(result.index.tolist(),["2026-12-15","2026-12-16","2026-12-17","2026-12-18"])
        self.assertTrue(result.close.iloc[1:3].isna().all())
        with self.assertRaisesRegex(ValueError,"ambiguous"):
            aligned_benchmark(pd.concat([frame,frame]))

    def test_validity_matches_scalar_future_prices_for_all_horizons(self):
        rng=np.random.default_rng(731)
        c=rng.uniform(12,120,100)
        x=pd.DataFrame(dict(open=c,high=c*1.1,low=c*.9,close=c,adj_close=c,volume=1000.))
        x.loc[7,["high","low"]]=x.loc[7,"close"]
        x.loc[18,"open"]=np.nan
        x.loc[36:,"adj_close"]*=.8
        x.loc[53,"volume"]=np.inf
        x.loc[60,"volume"]=0.
        x.loc[75,"high"]=np.inf
        x.loc[82,"close"]=np.nan
        horizons=(1,3,5,10,110)
        masks=cal.tradable_paths(x,horizons)
        bars=list(x.itertuples())
        for n in horizons:
            for i,bar in enumerate(bars):
                expected=(i+n<len(x) and bar.close>0 and all(
                    np.isfinite(t[1:]).all() and t.low>0 and t.high>t.low and t.volume>0 and
                    t.low<=t.open<=t.high and t.low<=t.close<=t.high and
                    abs((t.adj_close/t.close)/(bar.adj_close/bar.close)-1)<=.001
                    for t in bars[i+1:i+n+1]))
                self.assertEqual(masks[n].iloc[i],expected,(i,n))

    def test_model_cannot_train_or_report_on_any_day_after_cutoff(self):
        import model_xtony as model
        days=list(pd.bdate_range("2025-01-02",periods=205).strftime("%Y-%m-%d"))
        rng=np.random.default_rng(37)
        p=pd.DataFrame(rng.normal(size=(len(days)*6,len(model.FEATURES))),columns=model.FEATURES)
        p["day"]=np.repeat(days,6)
        p["symbol"]=list("ABCDEF")*len(days)
        p["market"]=.01
        p["target5"]=rng.normal(scale=.03,size=len(p))
        p["net5"]=p["target5"]+.002
        end=days[164]
        original=model.evaluate(p[p.day<=end],days[:165],5,end,optimize=True)
        self.assertGreater(len(original["folds"]),0)
        p.loc[p.day>end,model.FEATURES]=1000.
        p.loc[p.day>days[159],["target5","net5"]]=-.99
        self.assertEqual(original,model.evaluate(p,days,5,end,optimize=True))

    def test_missing_stock_or_index_history_cannot_pass_either_model(self):
        import score_xtony as score
        import model_xtony as model
        dates=pd.bdate_range("2026-08-31",periods=90).strftime("%Y-%m-%d")
        def frame(c):
            return pd.DataFrame(dict(open=c,high=c+1,low=c-1,close=c,adj_close=c,volume=1000000.),index=dates)
        b=frame(np.tile([101.,100.],45))
        f=frame(100.+.03*np.arange(len(dates)))
        for fn in (score.panel,model.feature_panel):
            self.assertGreater(len(fn(f,b,"A")),0)
            self.assertEqual(len(fn(f,b.drop(index=dates[45]),"A")),0)
            bad=f.copy()
            bad.loc[dates[-3],"volume"]=np.inf
            self.assertNotIn(dates[-1],fn(bad,b,"A").index)


class ScoreSettlement(unittest.TestCase):
    def setUp(self):
        folder=TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        self.snap=dict(session=DAY,published=TS,rankings={
            "BASE":[dict(symbol="A",factor=1.)],
            "DEFENSIVE":[dict(symbol="A",factor=1.),dict(symbol="B",factor=1.)]})
        sw.write(self.root/("score-"+DAY+".json"),self.snap)
        self.index=self.bars(99.)
        self.quotes={"A":self.bars(103.),"B":self.bars(92.).drop(index=ENTRY)}
        self.core=SimpleNamespace(load=Mock(side_effect=lambda db,s:self.quotes[s]))

    def bars(self,price):
        return pd.DataFrame(dict(open=100.,close=[100.,price,109.],adj_close=[100.,price,109.],
                                 high=110.,low=91.,volume=1000.),index=[DAY,ENTRY,"2026-12-22"])

    def check(self,asof=ENTRY):
        import score_xtony
        return score_xtony.forward(self.root,None,self.core,self.index,asof)

    def test_missing_late_quote_resolves_once_without_changing_completed_scores(self):
        old=self.check()
        self.assertEqual(old["scores"]["BASE"]["common"],1)
        self.assertEqual(old["scores"]["DEFENSIVE"]["common"],0)
        self.assertEqual(old,self.check("2026-12-22"))
        self.quotes["B"]=self.bars(92.)
        complete=self.check("2026-12-22")
        self.assertEqual(complete["scores"]["BASE"],old["scores"]["BASE"])
        defense=complete["scores"]["DEFENSIVE"]
        self.assertEqual(defense["common"],1)
        self.assertAlmostEqual(defense["mean"],.1*(cal.net_return(100.,103.)+cal.net_return(100.,92.)))
        self.quotes["B"]=self.bars(109.)
        self.assertEqual(self.check("2026-12-22"),complete)
        self.assertEqual(self.check(ENTRY),old)
        self.assertEqual(complete["observed"],1)
        self.assertEqual(self.check(DAY)["observed"],0)

    def test_missing_base_is_not_observed_or_a_next_day_fill(self):
        self.quotes["A"]=self.quotes["A"].drop(index=ENTRY)
        out=self.check("2026-12-22")
        self.assertEqual(out["observed"],0)
        self.assertEqual(out["scores"]["BASE"]["common"],0)

    def test_partial_quote_revision_must_not_reprice_old_scores(self):
        self.check()
        self.quotes.update(A=self.bars(98.),B=self.bars(92.))
        with self.assertRaisesRegex(ValueError,"changed"):
            self.check("2026-12-22")

    def test_score_rounding_requires_original_pair_and_cannot_mask_an_equity_revision(self):
        from feedback_store import freeze
        from bist_daily import source
        self.root=self.root/"score_research"
        sw.write(self.root/("score-"+DAY+".json"),self.snap)
        self.index.loc[ENTRY,["open","close"]]=[100.041,99.009]
        self.check()
        first=self.root/("result-"+DAY+".json")
        before=first.read_bytes()
        self.index.loc[ENTRY,["open","close"]]=[100.,99.]
        self.quotes["B"]=self.bars(92.)
        with self.assertRaisesRegex(ValueError,"benchmark changed"):
            self.check("2026-12-22")
        freeze(self.root.parent/"feedback_v1"/("market-"+ENTRY+".json.gz"),
               dict(day=ENTRY,url=source(ENTRY),benchmark=[100.041,99.009],seen=CLOSE.isoformat()))
        self.quotes["A"]=self.bars(98.)
        with self.assertRaisesRegex(ValueError,"price changed"):
            self.check("2026-12-22")
        self.quotes["A"]=self.bars(103.)
        self.assertEqual(self.check("2026-12-22")["scores"]["DEFENSIVE"]["common"],1)
        update=sw.load(next(self.root.glob("late-*")))
        self.assertEqual(update["evidence"]["index"],[100.041,99.009])
        self.assertEqual(first.read_bytes(),before)

    def test_old_index_conflict_keeps_next_dated_score_but_blocks_totals(self):
        self.check()
        partial=self.root/("result-"+DAY+".json")
        before=partial.read_bytes()
        self.index.loc[ENTRY,"close"]=98.
        sw.write(self.root/("score-"+ENTRY+".json"),dict(self.snap,session=ENTRY,
                                                          published=ENTRY+"T17:15:00+00:00"))
        for _ in range(2):
            with self.assertRaisesRegex(ValueError,ENTRY+" score source or benchmark changed"):
                self.check("2026-12-22")
            self.assertEqual(partial.read_bytes(),before)
            self.assertEqual(sw.load(self.root/("result-"+ENTRY+".json"))["day"],"2026-12-22")
            self.assertFalse(list(self.root.glob("late-*")))
        self.index.loc[ENTRY,"close"]=99.
        self.assertEqual(self.check("2026-12-22")["observed"],2)

    def test_shared_quotes_are_read_once_and_snapshot_drift_is_rejected(self):
        self.quotes["B"]=self.bars(92.)
        self.check()
        self.assertEqual(self.core.load.call_count,2)
        self.snap["rankings"]["BASE"][0]["symbol"]="B"
        sw.write(self.root/("score-"+DAY+".json"),self.snap,replace=True)
        with self.assertRaisesRegex(ValueError,"ranking changed"):
            self.check()
