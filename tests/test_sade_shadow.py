"""Small synthetic fixtures. Never update the published accounts or study."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

import adjusted_inputs as adj
import bist_daily
from daily_measures import SOURCES
from feedback_store import freeze, read, window
import sade_shadow as shadow
from sade_series import filters, indicators, lots, matched_count
from sade_study import dsr, folds, metrics, tail_weights
import technical_radar as daily

DAY = "2026-12-31"
STAMP = DAY+"T17:01:00+00:00"


def history():
    ds = adj.calendar(DAY)
    c = 100 + 2*np.sin(np.arange(len(ds))*.85)
    c[-21:] = [100.3]*13+[99.8]*7+[104.]
    return pd.DataFrame(dict(close=c, adj_close=c, high=c+.1, low=c-.1, open=c, volume=200000.,
                             source="Yahoo Finance fixture"), index=ds)


def bar(prev=100., c=100., **kw):
    b = dict(c=c,prev=prev,o=c,ao=c,cc=c,l=c-.1,h=c+.1,v=200000,av=100,cv=100,
             bid=10,gross=False,action="",suspended=False,method="SI")
    return dict(b,**kw)


def market(root,day,obs):
    b = dict(day=day,url=bist_daily.source(day),digest="b"*64,seen=day+"T16:30:00+00:00",
             bars={**{str(i):bar() for i in range(400)}, **obs})
    freeze(root/"feedback_v1"/f"market-{day}.json.gz",b)


def simulate(root):
    f=history()
    names=["A.IS","B.IS"]
    for i,d in enumerate(daily.dates(DAY)):
        j=f.index.get_loc(d)
        data=bar(float(f.close.iloc[j-1]),float(f.close.iloc[j]),av=200,cv=200)
        market(root,d,{"A.IS":dict(data,cv=10 if i in (1,2) else 200),
                       "B.IS":dict(data,cv=10 if i in (1,2,3) else 200)})
    target = window(DAY,1)[0]
    pred=dict(day=DAY, target=target, cutoff=DAY+"T16:45:00+00:00",recorded=DAY+"T16:50:00+00:00",
              evidence="TRUE_FORWARD",strategy="BASE-3",market=0.,
              rows=[dict(id=s,symbol=s,failed=[],rank=i,selected=True,scan={"rsi14":1.},
                         features={"close_try":104.}) for i,s in enumerate(names,1)])
    freeze(root/"feedback_v1"/f"prediction-{DAY}.json.gz",pred)
    block = [f"Z{i}.IS" for i in range(5)]
    vbts = dict(day=DAY,target=target,blocked=block,sources=[
        dict(seen=STAMP,sha256="a"*64,url=SOURCES[0],active=block)])
    with patch("technical_radar.utc",return_value=STAMP),patch("daily_measures.collect",return_value=vbts):
        return daily.prepare(root,DAY,forward=True,history=lambda s:f)


class Series(TestCase):
    def test_arithmetic_seed_and_gaps(self):
        f=history()
        x=indicators(f.adj_close)
        self.assertTrue(x.rsi14.iloc[:99].isna().all())
        dif=np.diff(f.adj_close)
        def reduce(v):
            m=sum(v[:14])/14
            for e in v[14:]:
                m=(13*m+e)/14
            return m
        a,b = reduce(np.maximum(dif,0)), reduce(np.maximum(-dif,0))
        self.assertAlmostEqual(x.rsi14.iloc[-1],100*a/(a+b),places=11)
        self.assertAlmostEqual(x.macd.iloc[-1],x.ema12.iloc[-1]-x.ema26.iloc[-1])
        self.assertTrue(pd.isna(adj.chart_values(f.tail(21))["RSI 14"].iloc[-1]))
        self.assertAlmostEqual(adj.chart_values(f)["MACD"].iloc[-1], x.macd.iloc[-1])
        self.assertAlmostEqual(adj.custom_value(adj.chart_values(f),"RSI",14).iloc[-1],x.rsi14.iloc[-1])
        self.assertEqual(adj.features(f.drop(f.index[-50]),DAY,bar(c=104.))["bars"],49)
        self.assertEqual(adj.features(f,DAY,bar(c=102.))["state"],"CLOSE_PENDING")
        with self.assertRaises(ValueError):
            indicators(f.adj_close.iloc[::-1])

    def test_no_future_values_or_short_fallback(self):
        f=history()
        x=adj.features(f,DAY,bar(c=104.))
        f.loc["2027-01-04"]=f.iloc[0]
        self.assertEqual(adj.features(f,DAY,bar(c=104.)),x)
        self.assertEqual(adj.features(f.tail(22),DAY,bar(c=104.))["state"],"WARMUP")
        self.assertIn("SERIES_PENDING",filters(dict(x,bars=100),18,.02))
        self.assertFalse(filters(x,18,.02))
        self.assertIn("FIVE_DAY_LIMIT",filters(x,18,.30))
        self.assertIn("MACD",filters(dict(x,macd=0.),18,.02))
        for r in (20.,80.):
            self.assertFalse(filters(dict(x,rsi14=r),18,.02))

    def test_both_auctions_same_lots_same_days(self):
        self.assertEqual(lots(100),100)
        seq=[bar() for _ in range(20)]
        seq[0]["av"]=99
        seq[1]["cv"]=99
        self.assertEqual(matched_count(seq),18)
        seq[2]["cv"]=99
        self.assertEqual(matched_count(seq),17)
        self.assertIsNone(matched_count(seq[1:]))
        self.assertIsNone(matched_count(seq[1:]+[None]))
        self.assertNotIn("LIQUIDITY_18_20",filters(None,18,.02))
        self.assertIn("LIQUIDITY_18_20",filters(None,17,.02))

    def test_costs_and_restrictions_are_orthogonal(self):
        p=shadow.evaluate_path("A",bar(),[bar(100,102,o=100,ao=100,l=99,gross=True,av=3)],[{"A"}])
        self.assertEqual(p["codes"],["CAPACITY","GROSS","VBTS"])
        self.assertAlmostEqual(p["proxy"]["raw"],.02)
        for b in (5,10,15):
            self.assertAlmostEqual(p["proxy"]["net"+str(b)],1.02*(1-b/10000)/(1+b/10000)-1)
        other=shadow.evaluate_path("X",bar(),[bar()],[None])
        self.assertEqual(other["codes"],["VBTS_PENDING"])
        basket=shadow.compare({"SADE-1":["A"]},{"rows":{"A":p}})[-1]
        self.assertTrue(basket["proxy"])
        self.assertIsNone(basket["checked"])
        self.assertIsNone(shadow.compare({"SADE-1":["A","B"]},
            {"rows":{"A":p,"B":dict(codes=["MISSING"],proxy=None)}})[-1]["proxy"])

    def test_ties_fold_embargo_and_small_sample(self):
        x=np.arange(10,dtype=float)
        ic,spread=metrics(x,x/100)
        self.assertAlmostEqual(ic,1)
        self.assertAlmostEqual(spread,.08)
        np.testing.assert_allclose(tail_weights(np.array([0.,1,2,2,2])),[0,0,1/3,1/3,1/3])
        self.assertEqual(metrics(np.ones(5),x[:5]),(None,None))
        ds=list(range(147))
        for h in (1,2,3):
            pairs=list(folds(ds,h,set(ds)))
            self.assertTrue(pairs)
            self.assertTrue(all(train[-1]+h<test[0] for train,test in pairs))
        self.assertIsNone(dsr(x,[.1,.2],114))

    def test_frozen_historical_study(self):
        file=Path(__file__).resolve().parents[1]/"docs/research/sade-2026-12-30.json.gz"
        study=read(file)
        self.assertEqual((study["trials"],study["arms"],study["live_days"]),(114,38,0))
        self.assertFalse(study["promotion"])
        self.assertIsNone(study["weekly_target"])
        self.assertEqual({x["state"] for x in study["source"]["checks"]},{"OK"})
        self.assertEqual(len(study["source"]["checks"]),4)
        for names in study["results"].values():
            for k in ("SMA","RSI","CMF","Aroon","Pivot","M5"):
                self.assertIn("no_"+k,names)
                self.assertIn(k,names)
            self.assertEqual(len(names),38)


class Forward(TestCase):
    def test_decide_settle_verify_and_no_rewrite(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            doc=simulate(root)
            self.assertEqual(doc["picks"],["A.IS","B.IS"])
            self.assertTrue(all(x["rsi_source"]==adj.VERSION and x["rsi14"]>70 for x in doc["rows"]))
            self.assertEqual(daily.verify_archive(root),1)
            frozen={p:p.read_bytes() for p in root.rglob("*.gz")}
            shadow.close(root,STAMP)
            book=shadow.checked(root,DAY)
            self.assertEqual(book["picks"]["SADE-1"],["A.IS"])
            self.assertEqual(book["picks"]["BASE-3"],["A.IS","B.IS"])
            self.assertEqual(book["picks"]["BIRLESIK-1"],doc["picks"])
            self.assertFalse(shadow.location(root,DAY,1).exists())
            shadow.close(root,DAY+"T18:00:00+00:00")
            self.assertEqual(book,shadow.checked(root,DAY))
            self.assertTrue(all(p.read_bytes()==v for p,v in frozen.items()))
            for i,d in enumerate(book["targets"],1):
                market(root,d,{s:bar(103+i,104+i,av=500,cv=500) for s in ("A.IS","B.IS")})
                shadow.close(root,d+"T17:15:00+00:00")
                self.assertEqual(shadow.verify(root),i+1)
                settled = read(shadow.location(root,DAY,i))
                self.assertEqual(settled["end"],d)
                self.assertEqual(settled["rows"]["A.IS"]["codes"],[] if i==1 else ["VBTS_PENDING"])
            with self.assertRaises(ValueError):
                shadow.decide(root,DAY,"2027-01-04T18:00:00+00:00")
            with self.assertRaises(ValueError):
                freeze(shadow.location(root,DAY),dict(book,eligible=2))
            shadow.location(root,DAY).unlink()
            freeze(shadow.location(root,DAY),dict(book,eligible=2))
            with self.assertRaises(ValueError):
                shadow.verify(root)

    def test_real_locked_reference_and_no_backfill(self):
        root=shadow.ROOT
        p,b=shadow.references(root,"2026-12-30")
        self.assertEqual(len(shadow.controls(p,b)["BASE-3"]),3)
        self.assertEqual(len(b["picks"]),5)
        with self.assertRaises(ValueError):
            shadow.decide(root,"2026-12-30","2026-12-30T18:00:00+00:00")
        daily.verify_archive(root,only_day="2026-12-30")
