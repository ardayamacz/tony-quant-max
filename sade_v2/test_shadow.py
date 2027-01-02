"""Offline contracts for the isolated SHADOW ledger, prices, restrictions and clocks."""
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from feedback_store import freeze, read, window
from sade_v2 import book
from sade_v2.exits import (HORIZONS, SLIPS, WEIGHTS, basket, capacity, first_touch,
                           net, outcomes, simulate, stops)
from sade_v2.metrics import evaluate, market_session, statistics, study
from sade_v2.signals import (MODELS, REQUIRED, anomalies, indicators, load_db, rank,
                             rma)

DAY = "2026-12-31"
ROOT = Path(__file__).resolve().parents[1]/"output/xtony"


def series(n=140, seed=1):
    c = 100 + np.random.default_rng(seed).normal(0, 1, n).cumsum()
    return pd.DataFrame(dict(open=c-.2, high=c+1, low=c-1, close=c,
                             adj_close=c, volume=c*100),
                        index=pd.bdate_range("2024-01-01",periods=n).strftime("%Y-%m-%d"))


def bar(o=100, c=100, low=99, prev=100, **extra):
    return dict(dict(o=o, h=max(o, c)+1, l=low, c=c, prev=prev, ao=o, cc=c,
                     av=10000, cv=10000, v=20000, bid=1, gross=False, method="SI",
                     action="", suspended=False), **extra)


def slot():
    return dict(symbol="X", close=100, stops=stops(.03),
                matches={"20000": 20, "36000": 20})


def trade(bars, rule="DISASTER_STOP_8PCT", restricted=None, plan=None):
    return simulate(plan or slot(), rule, WEIGHTS[rule][0], window(DAY, len(bars)), bars,
                    [set() for _ in bars] if restricted is None else restricted)


class SignalTests(unittest.TestCase):
    def test_wilder_seed_and_reset(self):
        x = pd.Series([*range(1,16), np.nan, *range(1,15)])
        z = rma(x)
        self.assertTrue(z[:13].isna().all())
        self.assertEqual(z[13], 7.5)
        self.assertAlmostEqual(z[14], 7.5 + (15-7.5)/14)
        self.assertTrue(z[15:29].isna().all())
        self.assertEqual(z[29], 7.5)

    def test_continuous_100_and_causality(self):
        f = series()
        x = indicators(f, f.index)
        self.assertFalse(x.valid.iloc[98])
        self.assertTrue(x.valid.iloc[99])
        pd.testing.assert_frame_equal(x.iloc[:101], indicators(f, f.index[:101]))
        self.assertFalse(indicators(f.drop(f.index[60]), f.index).valid.iloc[-1])
        f.iloc[-1, -1] = 0
        self.assertFalse(indicators(f, f.index).valid.iloc[-1])

    def test_adjust_all_prices(self):
        f = series()
        a = indicators(f, f.index)
        f.loc[f.index[:120], ["open","high","low","close"]] *= 2
        b = indicators(f, f.index)
        pd.testing.assert_frame_equal(a.drop(columns="turnover"), b.drop(columns="turnover"))

    def test_ambiguous_index(self):
        f = series()
        with self.assertRaises(ValueError):
            indicators(pd.concat([f,f]), f.index)

    def test_anomaly_edges(self):
        self.assertEqual(len(anomalies({"rsi14": .1, "momentum_20": -.75,
                                       "volume_ratio": np.nan}, {"v": 0})), 4)
        self.assertFalse(anomalies({"rsi14": .11, "momentum_20": -.74,
                                    "volume_ratio": 1}, {"v": 10}))

    def test_rank_and_no_duplicate_factors(self):
        x = pd.DataFrame({k: np.arange(10, dtype=float) for k in REQUIRED},
                         index=list("ABCDEFGHIJ"))
        base, audit = rank(x, "UP")
        self.assertEqual(set(base), set(MODELS))
        self.assertEqual(audit["gap_excluded"], ["J","I"])
        self.assertIn("rsi14_inv", audit["original_chop_slots"][0]["factors"])
        self.assertEqual(base["SADE-2-CORE-V2"][0]["symbol"], "J")
        self.assertEqual(base["SADE-2-NOGAP"][0]["symbol"], "H")
        for k in ("relative_20", "scan_relative_20", "scan_momentum_20", "mom20", "amihud_20"):
            x[k] = range(10,0,-1)
        self.assertEqual(rank(x, "UP")[0], base)
        self.assertNotIn("rsi14_inv", base["SADE-2-CHOP"][0]["factors"])
        self.assertIn("rsi14_inv", rank(x, "DOWN")[0]["SADE-2-CHOP"][0]["factors"])
        self.assertEqual(rank(x.iloc[::-1], "UP")[0], base)

    def test_read_only_database(self):
        with TemporaryDirectory() as folder:
            db = Path(folder)/"input.sqlite"
            with self.assertRaises(FileNotFoundError):
                load_db(db, "2024", "2025")
            con = sqlite3.connect(db)
            f = series().rename_axis("day").reset_index()
            f.assign(symbol="X", source="Yahoo Finance").to_sql("bars", con)
            con.close()
            before = db.read_bytes()
            self.assertEqual(len(load_db(db,"2024","2025")["X"]), 140)
            self.assertEqual(before, db.read_bytes())


class ExitTests(unittest.TestCase):
    def test_no_take_profit_or_tight_stop(self):
        r = trade([bar(low=95, c=115), bar(120,140,110,115)])
        self.assertAlmostEqual(r["PROXY"]["raw"], .40)
        self.assertEqual(r["reason"], "HORIZON_CLOSE")
        self.assertEqual(r["PROXY"], r["checked"])
        self.assertEqual(r["level"], 92)
        self.assertEqual(set(r["PROXY"]), {"raw","5","10","15"})
        for b in SLIPS:
            self.assertAlmostEqual(r["PROXY"][str(b)], 1.40*(1-b/10000)/(1+b/10000)-1)

    def test_actual_open_no_overnight_credit(self):
        r = trade([bar(110,110,109)])
        self.assertEqual(r["PROXY"]["raw"], 0)
        self.assertAlmostEqual(r["level"], 101.2)
        self.assertLess(net(0,5), 0)

    def test_stop_gap_and_no_post_exit_leak(self):
        r = trade([bar(),bar(80,96,79),None], restricted=[set(),set(),{"X"}])
        self.assertEqual(r["reason"], "GAP_STOP")
        self.assertEqual(r["exit"], 80)
        self.assertEqual(r["codes"], [])

    def test_touch_does_not_prove_fill(self):
        r = trade([bar(low=92)])
        self.assertEqual(r["reason"], "STOP")
        self.assertEqual(r["codes"], ["EXIT_UNVERIFIED"])
        self.assertIsNone(r["checked"])
        self.assertAlmostEqual(r["PROXY"]["raw"], -.08)

    def test_stops_and_weights(self):
        for x, expected in ((.001,.03),(.0275,.055),(.10,.12)):
            self.assertEqual(stops(x)["ATR_STOP_2X_HOLD"], expected)
        self.assertEqual(WEIGHTS["DISASTER_STOP_8PCT"], (.36,.28,.20,.11,.05))
        self.assertEqual(WEIGHTS["DISASTER_STOP_6PCT"], (.20,)*5)
        self.assertEqual(trade([bar(low=94)],"DISASTER_STOP_6PCT")["exit"],94)
        self.assertEqual(trade([bar(low=94)],"ATR_STOP_2X_HOLD")["exit"],94)

    def test_distinct_evidence(self):
        r = trade([bar(gross=True, method="TF", av=1, ao=0, cv=1, cc=0)],
                  restricted=[{"X"}])
        self.assertEqual(set(r["codes"]), {"CAPACITY","VBTS","GROSS_SETTLEMENT",
                                          "EXIT_UNVERIFIED","LOCKED","OPEN_UNVERIFIED"})
        self.assertIsNotNone(r["PROXY"])
        self.assertIsNone(r["checked"])
        self.assertIn("VBTS_UNVERIFIED", trade([bar()], restricted=[None])["codes"])

    def test_size_dependent_capacity(self):
        hist = [bar(av=220)]*18+[bar(cv=0)]*2
        self.assertEqual(capacity(hist, 20000), 18)
        self.assertEqual(capacity(hist, 36000), 0)
        self.assertIsNone(capacity(hist[1:], 20000))
        p = slot()
        p["matches"]["36000"] = 17
        self.assertIn("CAPACITY", trade([bar()], plan=p)["codes"])

    def test_no_imputation_or_reweight(self):
        for bars in ([None], [bar(),None], [bar(prev=98)], [bar(action="X")]):
            self.assertIsNone(trade(bars)["PROXY"])
        r = trade([bar(c=110)])
        self.assertAlmostEqual(basket([r])["PROXY"]["raw"], .036)
        self.assertEqual(basket([r])["cash"],64000)
        self.assertIsNone(basket([r,trade([None])])["PROXY"])
        self.assertIsNone(basket([])["PROXY"])

    def test_horizons_and_inclusive_last_day(self):
        for h in HORIZONS:
            plan = dict(targets=window(DAY, 10), picks={"M":[slot()]})
            market = [{"X":bar()}]*(h-1)+[{"X":bar(c=125)}]
            x = outcomes(plan, h, market, [set()]*h)["M"]
            self.assertEqual(set(x),set(WEIGHTS))
            self.assertEqual(x["HOLD"]["rows"][0]["exit_day"],plan["targets"][h-1])
            self.assertAlmostEqual(x["HOLD"]["PROXY"]["raw"], .05)
            self.assertAlmostEqual(x["DISASTER_STOP_8PCT"]["PROXY"]["raw"], .09)
        with self.assertRaises(ValueError):
            outcomes(plan, 1, market, [None]*h)

    def test_incomplete_or_immature_metrics(self):
        self.assertIsNone(statistics([.1,None,.1],5)["max_dd"])
        self.assertIsNone(statistics([.1],10)["cagr"])
        self.assertAlmostEqual(statistics([-.1,.1],5)["max_dd"],-.1)
        self.assertIsNone(first_touch([(None,1,1)], .06))


class ArchiveTests(unittest.TestCase):
    def test_real_sealed_controls(self):
        p,b,v,panel,_ = book.evidence(ROOT, DAY, "2027-01-02T12:00:00+03:00")
        x = book.screen(p,b,v,panel,{})
        self.assertEqual(x["universe"],575)
        self.assertEqual(x["DATA_ANOMALY"]["DUNYH.IS"]["reasons"],
                         ["rsi14","momentum_20","volume_ratio"])
        self.assertEqual(x["controls"]["BASE-3"]["DMRGD.IS"],["GROSS_SETTLEMENT","VBTS"])
        self.assertTrue(all("VBTS" in codes for codes in x["controls"]["BASE-3"].values()))
        self.assertEqual(x["eligible"],0)

    def test_scan_warmup_and_anomaly_are_distinct(self):
        p,b,v,panel,_ = book.evidence(ROOT, DAY, "2027-01-02T12:00:00+03:00")
        x = book.screen(p,b,v,panel,{})
        self.assertIn("WARMUP",x["rows"]["BKRGY.IS"]["excluded"])
        self.assertNotIn("BKRGY.IS", x["DATA_ANOMALY"])
        self.assertIn("ISATR.IS",x["DATA_ANOMALY"])

    def test_calendar_and_no_backfill(self):
        self.assertEqual(window(DAY,1),["2027-01-04"])
        for stamp in ("2027-01-02T21:00:00+03:00","2027-01-04T11:00:00+03:00",
                      "2027-01-05T20:00:00+03:00"):
            with patch.object(book, "utc", return_value=stamp), self.assertRaises(ValueError):
                book.close(None,None,None,"2027-01-04","a"*40,"b"*40)

    def test_seal_append_conflict(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)/"a.json.gz"
            freeze(p, {"x":1})
            before = p.read_bytes()
            freeze(p, {"x":1})
            with self.assertRaises(ValueError):
                freeze(p, {"x":2})
            self.assertEqual(before,p.read_bytes())
            p.write_bytes(before[:-5])
            with self.assertRaises((OSError,EOFError)):
                read(p)

    def test_no_promotion_even_after_102(self):
        rows = [{"h":10,"day":str(i),"results":{s:{"HOLD":{"PROXY":{}, "checked":{}}}
                for s in MODELS}} for i in range(102)]
        for n in (0,59,60,101,102):
            x = book.gate(rows[:n]*2,n)
            self.assertFalse(x["promoted"] or x["live"] or x["auto_promote"])
            self.assertEqual(x["review_60"],n>=60)
            self.assertEqual(x["adaptive_102"],n>=102)
            self.assertEqual(x["counts"]["H10_checked"],n)

    def test_close_to_maturity_and_idempotent_ledger(self):
        import bist_daily
        from sade_v2_core_shadow import check
        days = window(DAY, 11)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            home = root/"journal"

            def fake_decision(root, db, d, stamp, mode):
                r = dict(slot(), rank=1)
                return dict(version=book.VERSION, kind="SHADOW", mode=mode, promoted=False,
                            targets=window(d,10), day=d, issued=stamp, policy=book.POLICY,
                            picks={m:[r] for m in MODELS}, rows={"X":{"bars":101}},
                            DATA_ANOMALY={}, audit={"gap_excluded":[]}, adaptive_days=2)

            for day in days:
                at = day+"T21:00:00+03:00"
                freeze(root/"feedback_v1"/f"market-{day}.json.gz",
                       dict(day=day, url=bist_daily.source(day), seen=day+"T20:00:00+03:00",
                            bars={"X":bar()}))
                with patch.object(book,"decision",fake_decision), patch.object(book,"utc",return_value=at):
                    rec = book.close(root,None,home,day,"a"*40,"b"*40)
                    check(rec)
                    self.assertEqual(rec,book.close(root,None,home,day,"a"*40,"b"*40))
            self.assertEqual(len(book.archive(home)[0]),11)
            self.assertEqual(rec["gate"]["counts"]["H5_PROXY"],6)
            self.assertEqual(rec["gate"]["counts"]["H10_PROXY"],1)
            self.assertEqual(rec["gate"]["counts"]["H10_checked"],0)
            self.assertEqual(rec["opening_levels"]["X"]["DISASTER_STOP_8PCT"],92)
            self.assertEqual(len(rec["metrics"]),240)
            self.assertFalse(rec["promoted"])
            (home/(days[1]+".json.gz")).unlink()
            with self.assertRaises(ValueError):
                book.archive(home)

    def test_closed_dates_and_short_universe_are_auditable(self):
        data = {str(i):series(135,i) for i in range(7)}
        for k in data:
            if k != "0":
                data[k].iloc[115, -1] = 0
        report = study(data,"0")
        self.assertIn("2024-04-10", report["calendar_excluded"])
        self.assertIn(data["1"].index[115], report["source_gaps"])
        self.assertTrue(report["thin_sessions"])
        x = report["series"]["5/SADE-2-CORE/HOLD/10"]["all"]
        self.assertGreater(x["missing"],0)
        self.assertIsNone(x["cagr"])

    def test_exceptional_bist_closure(self):
        self.assertTrue(market_session("2023-02-07"))
        self.assertFalse(market_session("2023-02-08"))
        self.assertFalse(market_session("2023-02-14"))
        self.assertTrue(market_session("2023-02-15"))
        self.assertTrue(market_session("2024-04-09"))
        self.assertFalse(market_session("2024-04-10"))

    def test_observed_never_overwrites_total(self):
        rows = [dict(raw=[(1., .005)],universe=.003)]*26 + [dict(raw=None,universe=.1)]
        stats = evaluate(rows,10,10)
        self.assertIsNone(stats["cagr"])
        self.assertEqual(stats["observed_only"]["omitted"],1)
        self.assertGreater(stats["observed_only"]["annualized_observed"],0)
        self.assertNotIn("cagr",stats["observed_only"])

    def test_fixed_replay(self):
        ds = {str(i):series(121,i) for i in range(9)}
        result = study(ds,"0")
        self.assertEqual(len(result["series"]),120)
        self.assertFalse(result["promoted"])
        self.assertNotIn("1",result["series"])
        self.assertEqual(result["kind"],"HISTORICAL_PROXY")


if __name__ == "__main__":
    unittest.main()
