import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from technical_radar import (VERSION, ceiling, dates, evaluate, freeze, load_panel, prepare,
                             rank, read, rsi14, screen, settle, streaks, window)
import bist_daily

DAY = '2026-12-29'
NEXT = '2026-12-30'
STAMP = DAY+'T18:00:00+00:00'


def series(values):
    return [dict(prev=p, c=c, method='SI', v=200_000, o=c, h=c+.1, l=c-.1, suspended=False,
                 action='', gross=False, av=5000, cv=3000, cc=c, ao=c, bid=1000)
            for p, c in zip([values[0]]+values, values)]


def sample(last=101):
    return series([100]*20+[last])


def fixture():
    panel = {d:dict(day=d, url=bist_daily.source(d), digest='d'*64, bars={'T.IS':b},
                    seen=DAY+'T17:00:00+00:00') for d,b in zip(dates(DAY), sample())}
    pred = dict(day=DAY,target=NEXT,recorded=STAMP, market=.02, evidence='TRUE_FORWARD',
                rows=[dict(id='test',symbol='T.IS',selected=False,failed=['not_fresh'])])
    return pred, panel


class Technical(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root/'technical_v1'

    def test_market_inclusive_and_no_downside_or_relative_gates(self):
        x = evaluate("T", sample(), .02)
        self.assertEqual(x['failed'], [])
        self.assertTrue(x["cross"])
        self.assertEqual(x['week'], .01)
        self.assertIn("market", evaluate("T",sample(100.99),.02)['failed'])
        self.assertNotIn("market",evaluate("T",sample(99),0)['failed'])
        self.assertEqual(evaluate("T", series([92]*16+[100]*4+[99]),-.02)['failed'], [])

    def test_daily_bounds_and_rolling_five(self):
        for price, reason, block in [(108,"above8",False),(108.01,"above8",True),
                                     (95,"below5",False),(94.99,"below5",True)]:
            self.assertEqual(reason in evaluate("T", sample(price), -.1)["failed"],block)
        for last, blocked in [(130,True),(129.99,False)]:
            x=evaluate("T",series([100]*16+[106,112,118,124,last]),0)
            self.assertEqual('hot_week' in x['failed'],blocked)
        self.assertIn("momentum",evaluate("T",sample(100),0)['failed'])

    def test_touched_ceiling_still_out_and_explicit_cap(self):
        self.assertEqual(ceiling(4.18),4.59)
        self.assertEqual(ceiling(58.01),63.8)
        b=sample()
        b[-1].update(h=110)
        self.assertIn("ceiling",evaluate("T",b,0)["failed"])
        b[-1].update(h=105,upper_limit=105)
        self.assertIn("ceiling",evaluate("T",b,0)["failed"])

    def test_rolling_cross_and_liquidity(self):
        self.assertIn('trend',evaluate('T',series([110]*13+[100]*7+[101]),.01)['failed'])
        b=sample()
        for bar in b[:20]:
            bar["v"]=99_999
        b[-1]["v"]=40_000_000
        self.assertIn('volume',evaluate('T',b,.01)['failed'])
        self.assertFalse(evaluate('T',series([97]*12+[100]*8+[101]),.01)['cross'])

    def test_gaps_actions_and_no_synthetic_fills(self):
        b=sample()
        for change in [None,dict(b[1],v=0),dict(b[1],action='SPLIT'),dict(b[1],suspended=True),
                       dict(b[1],prev=98),dict(b[1],c=float('nan'))]:
            seq=b.copy()
            seq[1]=change
            self.assertIn("history",evaluate("T",seq,0)['failed'])
        b[-1]['v']=0
        self.assertEqual(evaluate("T",b,0)['failed'],['no_volume'])
        self.assertEqual(rsi14([10]*21),50)

    def test_ranking_warning_first_five_and_no_padding(self):
        rows=[evaluate(str(i),sample(101+i),.02,source_rsi=70 if i==6 else 67) for i in range(7)]
        rows[3]["cross"]=False
        self.assertEqual(rank(rows),['5','4','2','1','0'])
        self.assertEqual(len(rank([rows[0]])),1)
        self.assertTrue(rows[6]["hot"])
        self.assertIn("repeat",evaluate("T",sample(),.02,previous=5)['failed'])

    def test_repeats_need_five_consecutive_technical_records(self):
        for day in dates(DAY,6)[:-1]:
            freeze(self.folder/f"picks-{day}.json.gz",dict(day=day,picks=['T'],model=VERSION,
                                                          evidence='FORWARD_SCREEN'))
        self.assertEqual(streaks(self.root,DAY)['T'],5)
        self.assertEqual(streaks(self.root,NEXT)['T'],0)

    def test_calendar_preview_no_lookahead_and_no_backdating(self):
        p,m=fixture()
        a=screen(self.root,p,m,stamp=STAMP)
        self.assertEqual(a['picks'],['T.IS'])
        self.assertEqual(a['evidence'],'PREVIEW')
        self.assertEqual(a['rows'][0]['rsi_source'],'THB21')
        self.assertEqual(window('2026-12-31',1),['2027-01-04'])
        with self.assertRaises(ValueError):
            screen(self.root,p,m,forward=True,stamp=NEXT+'T03:00:00+00:00')
        with self.assertRaises(ValueError):
            screen(self.root,p,{**m,NEXT:m[DAY]},stamp=STAMP)
        m.pop(min(m))
        self.assertEqual(screen(self.root,p,m,stamp=STAMP)['picks'],[])
        with self.assertRaises(ValueError):
            screen(self.root,p,m,stamp=STAMP,forward=True)

    def test_attempt_immutable_daily_and_result_linkage(self):
        from daily_measures import SOURCES
        day,nxt="2026-12-30","2026-12-31"
        stamp=day+"T18:00:00+00:00"
        p,m=fixture()
        p.update(day=day,target=nxt,recorded=stamp)
        m={d:dict(x,day=d,url=bist_daily.source(d)) for d,x in zip(dates(day),m.values())}
        active=[s+".IS" for s in ("AAA","BBB","CCC","DDD","EEE")]
        measures=dict(day=day,target=nxt,blocked=active,sources=[
            dict(seen=stamp,sha256="0"*64,url=SOURCES[0],active=active)])
        f=self.root/'feedback_v1'
        freeze(f/f'prediction-{day}.json.gz',p)
        with patch('technical_radar.load_panel',return_value=m), patch('technical_radar.utc',return_value=stamp), patch('daily_measures.collect',return_value=measures):
            preview=prepare(self.root,day,save=False)
            settle(self.root,nxt)
            self.assertFalse(any(self.folder.glob('result*')))
            doc=prepare(self.root,day,forward=True)
            self.assertEqual(doc['picks'],preview['picks'])
            self.assertEqual(prepare(self.root,day,forward=True),doc)
        close=nxt+'T18:00:00+00:00'
        market=dict(day=nxt, url=bist_daily.source(nxt),bars={'T.IS':series([101,105])[-1]},
                    benchmark=[100,101],seen=close)
        freeze(f/f'market-{nxt}.json.gz',market)
        settle(self.root,nxt,stamp=nxt+'T12:00:00+00:00')
        self.assertFalse(any(self.folder.glob('result*')))
        settle(self.root,nxt,stamp=close)
        res=read(self.folder/f'result-{day}.json.gz')['rows'][0]
        self.assertEqual(res["status"],"PROXY")
        self.assertTrue(res['pick'])
        self.assertLess(res['net'],0)

    def test_bad_bulletin_date_never_used(self):
        p,m=fixture()
        with self.assertRaises(ValueError):
            load_panel(self.root,DAY,lambda d: m[DAY],save=True)


class Live(unittest.TestCase):
    def setUp(self):
        from datetime import datetime
        from market_rules import TZ
        import pandas as pd
        self.now=datetime(2026,12,30,10,36,tzinfo=TZ)
        times=pd.date_range('2026-12-30 10:00',periods=3,freq='15min',tz=TZ)
        self.frames={"X":pd.DataFrame({"Close":[102.,102.,115.]},index=times),
                     "T":pd.DataFrame({"Open":[100.,100.,101.],"High":[102.,101.,110.],
                                       "Low":[100.,100.,100.],"Close":[100.,101.,110.],
                                       "Volume":[200_000]*3},index=times)}
        self.book=dict(day=NEXT,prior=DAY,initial=1,benchmark="X",benchmark_close=100,
                       history={'T':sample()[:-1]},counts={})

    def test_no_future_bars_and_no_old_downside_prefilter(self):
        from technical_live import live_scan
        result=live_scan(self.book,self.frames,self.now)
        self.assertEqual(result["picks"],["T"])
        self.assertAlmostEqual(result["threshold"],.01)
        self.assertEqual(result["rows"][0]["high"],102)

    def test_no_hidden_high_and_no_stale_price(self):
        from technical_live import live_scan
        self.frames["T"].iloc[0,1]=110
        self.assertEqual(live_scan(self.book,self.frames,self.now)["picks"],[])
        self.frames["T"]=self.frames["T"].iloc[1:]
        self.assertEqual(live_scan(self.book,self.frames,self.now)["status"],"NO_FRESH_DATA")
        self.assertFalse(live_scan(self.book,self.frames,self.now.replace(hour=14)))

    def test_prior_inputs_match_market_and_do_not_require_prior_selection(self):
        from technical_live import inputs
        from datetime import datetime
        from market_rules import TZ
        pred,panel=fixture()
        panel[DAY]["benchmark"]=[100,102]
        with patch("technical_live.load_panel",return_value=panel),patch("technical_live.read",return_value=pred):
            with tempfile.TemporaryDirectory() as root:
                book=inputs(Path(root),datetime(2026,12,30,11,tzinfo=TZ))
                self.assertIn("T.IS",book['history'])
                self.assertEqual(book['benchmark_close'],102)

    def smaller(self):
        import pandas as pd
        from market_rules import TZ
        times=pd.date_range('2026-12-30 10:00',periods=7,freq="5min",tz=TZ)
        return pd.DataFrame({"Open":[100.]*7,"High":[102.]*6+[110.],
            "Low":[100.]*7,"Close":[100.]*5+[101.,110.],"Volume":[90_000]*7},index=times)

    def test_missing_interval_can_use_only_complete_smaller_bars(self):
        from technical_live import live_scan
        from unittest.mock import Mock
        self.frames["T"]=self.frames["T"].iloc[1:]
        download=Mock(return_value=self.smaller())
        t=live_scan(self.book,self.frames,self.now,download=download)
        self.assertEqual((t["picks"],t["repaired_5m"],t["missing"]),(["T"],["T"],{}))
        self.assertEqual(download.call_args.kwargs["interval"],"5m")
        for bad in (self.smaller().iloc[1:],self.smaller().assign(Close=100.)):
            t=live_scan(self.book,self.frames,self.now,download=Mock(return_value=bad))
            self.assertEqual(t["missing"],{"T":"missing_intervals"})
            self.assertFalse(t["picks"])

    def test_known_high_is_never_replaced_by_incomplete_source(self):
        from technical_live import live_scan
        from unittest.mock import Mock
        self.frames["T"].iloc[0,1]=110
        self.frames["T"]=self.frames["T"].iloc[:1]
        t=live_scan(self.book,self.frames,self.now,download=Mock(return_value=self.smaller()))
        self.assertFalse(t["picks"])
        self.assertEqual(t["missing"],{"T":"missing_intervals"})

    def test_technical_publication_checks_are_independent_of_old_down_filter(self):
        import json
        from ops_xtony import validate_intraday
        from technical_live import live_scan
        t=live_scan(self.book,self.frames,self.now)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            f=root/"intraday.json"
            record=dict(session=NEXT,status="NO_FRESH_DATA",candidates=[],technical=t)
            f.write_text(json.dumps(record))
            self.assertEqual(validate_intraday(root,self.now)['picks'],["T"])
            t["picks"]=["unverified"]
            f.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                validate_intraday(root,self.now)
