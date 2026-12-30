"""Daily score checks use in-memory rows and disposable test directories only."""
import copy
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import daily_score as scoring
import daily_measures as measures
import technical_radar as scan
from test_technical_radar import sample,fixture,DAY,STAMP

class ScoreTests(unittest.TestCase):
    def test_bounds_and_transparency(self):
        for v,expected in [(-2,0),(0,11),(2,22)]:
            p=scoring.points(50,dict(cmf10=v,aroon14=100*v,room=.5))
            self.assertEqual(p["cmf"]+p["aroon"],expected)
            self.assertEqual((p["pivot"],p["base"]),(4,35))
        self.assertEqual(sum(scoring.points(100,dict(cmf10=1,aroon14=100,room=1)).values()),100)

    def test_repeated_extreme_uses_latest_and_flat_range_not_infinite(self):
        b=sample()
        b[-1].update(h=102,l=99)
        self.assertEqual(scoring.factors(b)["aroon14"],0)
        b[-1].update(h=101,l=101)
        self.assertAlmostEqual(scoring.factors(b)["cmf10"],0)
        b[-2].update(h=100,l=100)
        self.assertIsNone(scoring.factors(b))

    def test_pivot_uses_only_prior_hlc(self):
        b=sample()
        b[-2].update(h=102,l=98)
        for c,w in [(99,0),(100,1),(102,1),(103,.5),(104,0)]:
            b[-1].update(c=c,h=c,l=c)
            self.assertEqual(scoring.factors(b)["room"],w)

    def test_all_vetoes_recorded_and_no_padding(self):
        b=sample()
        b[-1].update(gross=True,method="TF")
        row=scan.evaluate("ABC.IS",b,.02)
        scoring.gate(row,b,{"ABC.IS"})
        self.assertEqual(set(row["decision_codes"]),{"GROSS_SETTLEMENT","SINGLE_PRICE","VBTS"})
        self.assertEqual(scoring.order([row],scan.priority),[])
        self.assertIsNone(row["birlesik_score"])
        b[-1].update(gross=False,method=None)
        row=scan.evaluate("ABC.IS",b,.02)
        scoring.gate(row,b,None)
        self.assertEqual(set(row["decision_codes"]),{"METHOD_MISSING","VBTS_PENDING"})

    def test_no_older_or_new_historical_publication(self):
        p,m=fixture()
        with tempfile.TemporaryDirectory() as tmp,patch("technical_radar.utc",return_value=STAMP):
            root=Path(tmp)
            scan.freeze(root/"feedback_v1"/f"prediction-{DAY}.json.gz",p)
            with self.assertRaises(ValueError):
                scan.prepare(root,DAY,forward=True)
            with self.assertRaises(ValueError):
                scan.prepare(root,DAY)
            self.assertFalse((root/"technical_v1").exists())

    def test_zero_overwrite_even_when_fresh_source_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            p,m=fixture()
            p.update(day="2026-12-30",target="2026-12-31")
            d=p['day']
            stamp=d+"T18:13:00+00:00"
            p["recorded"]=stamp
            panel={day:dict(book,day=day) for day,book in zip(scan.dates(d),m.values())}
            tickers=['AAA.IS','BBB.IS','CCC.IS','DDD.IS','EEE.IS']
            inputs=dict(day=d,target=p["target"],blocked=tickers,
                        sources=[dict(url=measures.SOURCES[0],seen=stamp,sha256="a"*64,active=tickers)])
            scan.freeze(root/"feedback_v1"/f"prediction-{d}.json.gz",p)
            with patch("technical_radar.utc",return_value=stamp),patch("technical_radar.load_panel",return_value=panel),patch("daily_measures.collect",return_value=inputs) as call:
                doc=scan.prepare(root,d,forward=True)
                file=root/'technical_v1'/f'picks-{d}.json.gz'
                before=file.read_bytes()
                self.assertEqual(doc['rows'][0]['base_score'],100.)
                self.assertEqual(doc['model'],scoring.MODEL)
                self.assertEqual(doc['rows'][0]['decision_codes'],['SELECTED'])
                panel[d]["bars"]["T.IS"]["gross"]=True
                self.assertEqual(scan.prepare(root,d,forward=True),doc)
                call.assert_called_once()
                bad=copy.deepcopy(doc)
                bad["rows"][0]["birlesik_score"]=0
                with self.assertRaises(ValueError):
                    scoring.verify(bad,scan.priority)
                with self.assertRaises(ValueError):
                    scan.freeze(file,bad)
                self.assertEqual(file.read_bytes(),before)
                file.write_bytes(before[:-8]+b"corrupt!")
                with self.assertRaises((OSError,EOFError,ValueError)):
                    scan.read(file)

    def test_measures_inclusive_current_and_target(self):
        text=''.join(f'<tr><td>XYZ{k}</td><td>1.12.2026</td><td>30.12.2026</td></tr>' for k in range(5))
        text+='<tr><td>AAA</td><td>31.12.2026</td><td>29.01.2027</td></tr>'
        text+='<tr><td>BBB</td><td>29.11.2026</td><td>29.12.2026</td></tr>'
        blocked=measures.parse(text.encode(),"2026-12-30","2026-12-31")
        self.assertIn('AAA.IS',blocked)
        self.assertNotIn('BBB.IS',blocked)
        self.assertEqual(len(blocked),6)
        with self.assertRaises(ValueError):
            measures.parse(b"bad response","2026-12-30","2026-12-31")
        with patch("daily_measures.urlopen",side_effect=OSError("offline")),self.assertRaisesRegex(ValueError,"PENDING"):
            measures.collect("2026-12-30","2026-12-31")

    def test_same_universe_score_effect_no_historical_write(self):
        root=Path(__file__).resolve().parents[1]/'output/xtony'
        fixture_path=root/'technical_v1'/f'preview-{DAY}.json.gz'
        if not fixture_path.exists():
            self.skipTest("Dated archive not present")
        before=fixture_path.read_bytes()
        old=scan.read(fixture_path)
        panel=scan.load_panel(root,DAY)
        # Freeze the original eligible population. Deliberately isolate weights from new gates.
        rows=[x for x in old["rows"] if not x["failed"]]
        self.assertEqual(len(rows),24)
        for row in rows:
            row['factors']=scoring.factors([b["bars"][row["symbol"]] for b in panel.values()])
        self.assertEqual(scan.rank(rows),old["picks"])
        picks=scoring.order(rows,scan.priority)
        self.assertEqual(picks,["YUNSA.IS","ENKAI.IS","INTET.IS","BKRGY.IS","TRGYO.IS"])
        self.assertEqual(sum(x["selected"] for x in rows),5)
        self.assertEqual(len([x for x in rows if x["decision_codes"]==["RANK_LIMIT"]]),19)
        self.assertEqual(fixture_path.read_bytes(),before)
        print("TEST same eligible",len(rows),old["picks"],picks)

    def test_intraday_never_selects_or_changes_a_score(self):
        from datetime import datetime
        from market_rules import TZ
        from intraday_xtony import price_update
        import pandas as pd
        now=datetime(2026,12,31,11,36,tzinfo=TZ)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch("intraday_xtony.fetch_intraday") as fetch:
                self.assertEqual(price_update(root,now,None)["status"],"PENDING")
                fetch.assert_not_called()
                bars=sample()
                r=scan.evaluate("TEST.IS",bars,.02)
                scoring.gate(r,bars,set())
                doc=dict(day="2026-12-30",target="2026-12-31",model=scoring.MODEL,
                         evidence="FORWARD_SCREEN",universe=1,eligible=1,measures=dict(blocked=[]),
                         scoring=scoring.POLICY,rows=[r],picks=scoring.order([r],scan.priority))
                path=root/"technical_v1"/"picks-2026-12-30.json.gz"
                scan.freeze(path,doc)
                data=pd.DataFrame(dict(Close=[102.,111.]),index=pd.date_range(
                    "2026-12-31 11:15",tz=TZ,freq="15min",periods=2))
                fetch.return_value=({"XU100.IS":data,"TEST.IS":data,"OTHER.IS":data},[],[])
                result=price_update(root,now,None)
                self.assertEqual(fetch.call_args.args[0]["rows"],[{"symbol":"TEST.IS"}])
                self.assertNotIn("picks",result)
                self.assertEqual(scoring.checked_prices(result,doc,now),{"TEST.IS":102.})
                self.assertEqual(scan.read(path),doc)
                bad=dict(result,quotes={"OTHER.IS":123.})
                with self.assertRaises(ValueError):
                    scoring.checked_prices(bad,doc,now)
                with self.assertRaises(ValueError):
                    scoring.checked_prices(result,doc,now.replace(hour=13))

    def test_signed_replay_rejects_tampering_even_with_a_new_hash(self):
        d="2026-12-30"
        stamp=d+"T18:13:00+00:00"
        p,m=fixture()
        p.update(day=d,target="2026-12-31",recorded=stamp)
        panel={dt:dict(book,day=dt) for dt,book in zip(scan.dates(d),m.values())}
        active=["AAA.IS","BBB.IS","CCC.IS","DDD.IS","EEE.IS"]
        evidence=dict(day=d,target=p["target"],blocked=active,sources=[
            dict(url=measures.SOURCES[0],seen=stamp,sha256="b"*64,active=active)])
        with tempfile.TemporaryDirectory() as tmp,patch("technical_radar.load_panel",return_value=panel):
            root=Path(tmp)
            scan.freeze(root/"feedback_v1"/f"prediction-{d}.json.gz",p)
            doc=scan.screen(root,p,panel,forward=True,stamp=stamp,measures=evidence)
            path=root/"technical_v1"/f"picks-{d}.json.gz"
            scan.freeze(path,doc)
            self.assertEqual(scan.verify_archive(root),1)
            panel[d]["bars"]["T.IS"]["gross"]=True
            with self.assertRaisesRegex(ValueError,"replay"):
                scan.verify_archive(root)

    def test_high_above_eight_cannot_hide_behind_a_lower_close(self):
        for high,expected in [(108.,[]),(108.1,["INTRADAY_ABOVE8"])]:
            b=sample()
            b[-1].update(h=high)
            row=scan.evaluate("ABC.IS",b,.02)
            scoring.gate(row,b,set())
            self.assertEqual(row["failed"],expected)
