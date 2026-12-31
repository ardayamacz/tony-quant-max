"""Synthetic boundary paths and the sealed December inputs. No market requests."""
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import bist_daily
from feedback_store import freeze, read
from market_rules import TZ
from minute_batch import batch, groups, legacy, ROOT
from weighted_book import (CUT, LATE, RESET, close, filename, prior_five,
                           records, replay_only, totals, verify_day)
from weighted_sim import WEIGHTS, basket, minute_proof, position, summarize, FIELDS
from weighted_display import details, daily, comparison


def point(*bars,close_px=100):
    return position(dict(extrema=[[595,100,100,100,100],*bars]),100,close_px)


def trade(t,hi=100,lo=100,op=100):
    return [t,op,hi,lo,op]


def ohlc(o=100):
    return dict(o=o,ao=o,c=o,h=o+1,l=o-1,av=2000,cc=o,cv=5000,bid=1,gross=False,method="SI")


def bars():
    return [[595,100,100,100,100,1000],[600,100,101,99,100,5000],[1079,100,100,100,100,100]]


class Thresholds(unittest.TestCase):
    def test_exact_accounting_independent_of_row_reduction_order(self):
        rows=[dict(weight=w,**{k:v for k in FIELDS})
              for w,v in [(36,.125),(28,1e-18),(20,-.225),(11,.0),(5,.01)]]
        self.assertEqual(summarize(rows),summarize(rows[::-1]))
        for x in records(ROOT,CUT):
            self.assertEqual(summarize(x["rows"][::-1]),x["total"])

    def test_inclusive_repeated_and_symmetric_resolution(self):
        r=point(trade(600,101,99),trade(601,101,99),trade(604,101,98),trade(605,108,91))
        self.assertEqual([(v["at"],v["bp"],v["thirds"]) for v in r["events"]],
                         [("10:00",-100,1),("10:04",-200,2)])
        self.assertEqual(r["remaining"],0)
        self.assertAlmostEqual(r["gross"],-.05/3)
        r=point(trade(600,106.5))
        self.assertEqual([v["bp"] for v in r["events"]],[200,450,650])
        self.assertAlmostEqual(r["realized"],.13/3)
        self.assertEqual(r["mark"],0)

    def test_mix_never_oversells(self):
        r=point(trade(601,102),trade(609,100,98))
        self.assertEqual([v["thirds"] for v in r["events"]],[1,1,1])
        r=point(trade(601,104.5),trade(603,100,97))
        self.assertEqual([v["bp"] for v in r["events"]],[200,450,-100])
        self.assertEqual(r["remaining"],0)
        self.assertAlmostEqual(r["gross"],.055/3)
        r=point(trade(600,100,99),trade(601,107))
        self.assertEqual([v["bp"] for v in r["events"]],[-100,200,450])

    def test_ambiguous_stops_first_but_observed_open_must_win(self):
        r=point(trade(600,107,97))
        self.assertEqual(r["ties"],["10:00"])
        self.assertEqual([v["bp"] for v in r["events"]],[-100,-200])
        r=point(trade(600,103,97,102))
        self.assertEqual([v["bp"] for v in r["events"]],[200,-100,-200])
        self.assertFalse(r["ties"])
        r=point(trade(600,107,97,102))
        self.assertEqual([v["bp"] for v in r["events"]],[200,-100,-200])
        self.assertEqual(r["ties"],["10:00"])
        r=point(trade(601,100,96,97))
        self.assertAlmostEqual(r["gross"],-.03)
        self.assertTrue(all(x["gap"] for x in r["events"]))

    def test_unsold_mark_is_not_a_sale(self):
        r=point(trade(602,103),close_px=101)
        self.assertEqual(r["remaining"],2)
        self.assertAlmostEqual(r["realized"],.02/3)
        self.assertAlmostEqual(r["mark"],.02/3)
        self.assertAlmostEqual(r["net10"],(102*.999+202)/300.3-1)
        r=point(trade(605,101),close_px=101)
        self.assertEqual(r["events"],[])
        self.assertAlmostEqual(r["net10"],101/100.1-1)

    def test_no_interpolation_or_lookahead(self):
        for seq in ([],bars()[1:],bars()[::-1],bars()[:-1],bars()+bars(),bars()+[[1100,100,100,100,100,0]]):
            with self.assertRaises(ValueError):
                minute_proof(RESET,seq,ohlc())
        for update in (dict(h=107),dict(ao=99),dict(av=0),dict(suspended=True)):
            with self.assertRaises(ValueError):
                minute_proof(RESET,bars(),dict(ohlc(),**update))

    def test_five_slots_cash_and_incomplete_session(self):
        self.assertEqual(WEIGHTS,(36,28,20,11,5))
        data={s:bars() for s in "ABCDE"}
        market=dict(day=RESET,bars={s:ohlc() for s in data})
        for n in (0,2,5):
            choice=dict(symbols=list(data)[:n])
            b=basket(RESET,choice,data,market)
            self.assertEqual(b["cash"],100-sum(WEIGHTS[:n]))
            self.assertAlmostEqual(b["total"]["gross"],-.01/3*(1-b["cash"]/100))
        data["D"]=[]
        b=basket(RESET,choice,data,market)
        self.assertIsNone(b["total"])
        self.assertEqual(b["rows"][4]["weight"],5)
        self.assertEqual(b["rows"][3]["error"],"MISSING_0955")
        with self.assertRaises(ValueError):
            basket(RESET,dict(symbols=["A","A"]),data,market)


class Book(unittest.TestCase):
    def test_once_on_the_fourth_no_poll_no_backfill(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"paper_experimental.json").write_text('{"sessions":[]}')
            markets=dict(day=RESET,url=bist_daily.source(RESET),seen=RESET+"T19:20:00+03:00",
                         bars={"AAA":ohlc()})
            freeze(root/"feedback_v1"/("market-"+RESET+".json.gz"),markets)
            picks=dict(signal=CUT,symbols=["AAA"],source="BIRLESIK-1")
            fetch=Mock(return_value={RESET:{"AAA":bars()}})
            with patch("weighted_book.prior_five",return_value=picks):
                for d,h in ((1,21),(2,21),(3,21),(4,10),(4,18)):
                    self.assertFalse(close(root,datetime(2027,1,d,h,tzinfo=TZ),fetch))
                self.assertFalse(fetch.called)
                now=datetime(2027,1,4,20,tzinfo=TZ)
                self.assertTrue(close(root,now,fetch))
                path=filename(root,RESET)
                original=path.read_bytes()
                self.assertEqual(read(path)["series"],"NEW")
                self.assertFalse(close(root,now,fetch))
                self.assertEqual(path.read_bytes(),original)
                fetch.assert_called_once_with({RESET:["AAA"]},through=RESET)

    def test_three_bounded_history_batches(self):
        plan={d:v["symbols"] for d,v in legacy(ROOT).items()}
        calls=groups(plan)
        self.assertEqual(len(calls),3)
        self.assertTrue(all((b-a).days<8 for a,b in calls))
        for day,names in plan.items():
            for name in names:
                self.assertEqual(sum((a.isoformat()<=day<=b.isoformat() and name in tickers)
                                     for (a,b),tickers in calls.items()),1)
        with self.assertRaises(ValueError):
            batch(plan,through="2026-12-15",download=Mock())

    def test_old_net_and_late_signal_segregation(self):
        selections=legacy(ROOT)
        items=[verify_day(ROOT,d,selections[d]) for d in sorted(selections)]
        self.assertEqual(replay_only(ROOT)["source"],"LATE_REPLAY")
        self.assertEqual(len(prior_five(ROOT,CUT)["symbols"]),5)
        self.assertEqual(sum(len(b["rows"]) for b in items),45)
        self.assertEqual(sum(r["proof"]["count"] for b in items for r in b["rows"]),18225)
        self.assertEqual(items[-1]["cash"],36)
        self.assertEqual(totals(items),totals(items+[dict(items[0],series="REPLAY_ONLY")]))
        t=totals(items)
        self.assertEqual((t["days"],t["common"]),(10,9))
        self.assertAlmostEqual(t["net"],.026289847602236405)
        self.assertAlmostEqual(t["delta"],.006783899192803311)
        self.assertIn("+0,68",comparison(items))
        self.assertEqual(len(daily(items,"2026-12-16",CUT)),12)
        self.assertEqual(details(items[-1])[-1]["Net"],"+0,88%")

    def test_full_month_and_separate_ambiguous_replay(self):
        history=records(ROOT,CUT)
        self.assertEqual(len(history),12)
        self.assertEqual(sum(len(d["rows"]) for d in history),55)
        late=verify_day(ROOT,LATE)
        self.assertEqual(late["rows"][0]["ties"],["10:00"])
        self.assertEqual(late["series"],"REPLAY_ONLY")
        last=verify_day(ROOT,CUT)
        self.assertEqual([r["weight"] for r in last["rows"]],list(WEIGHTS))
        self.assertEqual(last["rows"][2]["flags"],["OPEN_CAPACITY"])
        self.assertEqual([e["at"] for e in last["rows"][0]["events"]],["10:03","10:27","12:41"])
        self.assertAlmostEqual(last["total"]["realized"],.0218)
        self.assertAlmostEqual(last["total"]["net10"],.023994689883275914)
        self.assertAlmostEqual(totals(history)["net"],.05091535422580651)
        self.assertEqual(totals(history)["days"],11)
        self.assertEqual(totals(history)["common"],9)
        self.assertEqual(totals(history),totals([d for d in history if d["day"]!=LATE]))
        for d in history:
            for r in d["rows"]:
                self.assertEqual(sum(e["thirds"] for e in r["events"])+r["remaining"],3)
                self.assertAlmostEqual(r["gross"],r["realized"]+r["mark"])

    def test_one_call_per_session_and_nothing_on_december_reentry(self):
        loader=Mock()
        self.assertFalse(close(ROOT,datetime(2026,12,31,21,tzinfo=TZ),loader))
        loader.assert_not_called()
        ticks=bars()+[[1080,105,105,105,105,0]]
        proof=minute_proof(RESET,ticks,dict(ohlc(),h=105,c=105))
        trade_record=position(proof,100,105)
        self.assertEqual([q["bp"] for q in trade_record["events"]],[-100])
        self.assertEqual(trade_record["remaining"],2)
