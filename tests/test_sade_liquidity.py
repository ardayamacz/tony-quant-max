from copy import deepcopy
from unittest import TestCase

from feedback_store import read
from sade_blocks import totals, breakdown
from sade_liquidity import PAIR, select, results, forward_exclusions, compare_days, uncertainty
from sade_series import returns


def share(symbol,matches=18,raw=.01,flags=("VBTS_PENDING",)):
    return dict(symbol=symbol,matches=matches,raw=raw,flags=flags)


class Accounts(TestCase):
    def test_reference_never_in_league_denominator(self):
        for ids,league,ref in [([],0,0),(["z"],1,0),(["reference"],0,1),(["z","reference"],1,1)]:
            d=totals(dict(accounts=2,blocked=ids))
            self.assertEqual([d["league_blocked"],d["reference_blocked"],d["total_blocked"],
                              d["league_total"],d["total_accounts"]],[league,ref,league+ref,2,3])
        with self.assertRaises(ValueError):
            totals(dict(accounts=1,blocked=["x","x"]))

    def test_group_by_event_not_number_of_shares(self):
        reason=dict(day="2026-12-28",reason="EXIT_UNVERIFIED BBB.IS")
        d="2026-12-30"
        health=dict(accounts=2,blocked=["a","reference"],as_of=d)
        board=dict(as_of=d,scoreboard=[dict(strategy="a",blocked=reason),dict(strategy="b")])
        ref=dict(as_of=d,blocked=reason)
        self.assertEqual(breakdown(health,board,ref),[dict(reason,league=1,reference=1)])
        for h in (dict(health,as_of="2026-12-29"),dict(health,blocked=["b","reference"])):
            with self.assertRaises(ValueError):
                breakdown(h,board,ref)

    def test_prior_session_threshold_and_exit_evidence(self):
        b=read(PAIR.with_name("sade-blocks-2026-12-30.json.gz"))
        self.assertEqual(b["counts"],totals(dict(accounts=103,blocked=list(range(96))+["reference"])))
        self.assertEqual(sum(e["league"]+e["reference"] for e in b["groups"]),97)
        self.assertEqual([x["matches"] for x in b["groups"]],[18,18,14])
        for g in b["groups"]:
            self.assertLess(g["decision"],g["day"])
            self.assertEqual(g["would_exclude"],g["matches"]<18)
            self.assertEqual(g["close_lots"] < g["order_lots"],g["reason_code"]=="AUCTION_CAPACITY")
            self.assertEqual(g["remaining_bid"]==0,g["reason_code"]=="EXIT_UNVERIFIED")


class Liquidity(TestCase):
    def test_five_before_outcomes(self):
        rows=[share("A",17,.10),share("B",18,None),share("C",19,-.10,["CAPACITY"]),
              share("D"),share("E"),share("F"),share("G",20,.40)]
        picks=select(rows)
        self.assertEqual(picks["control"],rows[:5])
        self.assertEqual(picks["strict"],rows[1:6])
        self.assertEqual(picks["removed"],rows[:1])
        self.assertEqual(picks["added"],rows[5:6])
        for value in (None,-1,True,21):
            with self.assertRaises(ValueError):
                select([share("X",value)])

    def test_forward_exclusions_must_reconcile_and_preserve_other_reasons(self):
        rows=[dict(symbol=s,gap=g,matches=m,failed=f) for s,g,m,f in
              [("A",1,19,[]),("B",3,17,["LIQUIDITY_18_20"]),("C",4,17,["NO_CROSS","LIQUIDITY_18_20"]),
               ("D",5,None,["LIQUIDITY_PENDING"]),("E",1,18,[])]]
        book=dict(rows=rows,picks={"SADE-1":["A","E"]})
        picks=forward_exclusions(book)
        self.assertEqual([x["symbol"] for x in picks["control"]],["B","A","E"])
        self.assertEqual(picks["removed"],[rows[1]])
        book["picks"]["SADE-1"].reverse()
        with self.assertRaises(ValueError):
            forward_exclusions(book)

    def test_compare_pairs_not_cash_and_no_future_refills(self):
        panel=dict(schedule=["a","b","c","d"],sharpe={},days=[
            dict(day="a",end="b",fold=1,rows=[share("A",17,.03)]),
            dict(day="b",end="c",fold=1,rows=[share("B",18,.02),share("C",16,-.06)]),
            dict(day="c",end="d",fold=1,rows=[share("A",17,None),share("X")]),
            dict(day="d",end="e",fold=1,rows=[share("B",17,-.02,["VBTS_PENDING","CAPACITY"])])])
        r=compare_days(panel,117)
        self.assertEqual(r["no_signal"],2)
        self.assertEqual(r["paired"]["strict"]["n"],1)
        self.assertAlmostEqual(r["paired_delta"],returns(.02)["net10"]-returns(-.02)["net10"])
        self.assertEqual(r["prices"]["strict"]["n"],2)
        self.assertEqual(r["prices"]["control"]["n"],3)
        self.assertEqual(r["test"]["removed"]["capacity"],1)
        self.assertEqual(r["test"]["removed"]["no_known_block"],2)
        self.assertIsNone(r["prices"]["control"]["dsr"])
        self.assertIsNone(r["interval"])
        for mutate in ("day","end","rows"):
            bad=deepcopy(panel)
            bad["days"][0][mutate]={"end":"c","day":"b","rows":[share("z"),share("z")]}[mutate]
            with self.assertRaises(ValueError):
                compare_days(bad,117)

    def test_interval_repeatable(self):
        self.assertEqual(uncertainty([0]*20),[0.,0.])
        self.assertEqual(uncertainty(list(range(29))),uncertainty(list(range(29))))

    def test_historical_proof(self):
        sample=read(PAIR)
        r=results(sample)
        self.assertEqual(r["trials"],117)
        self.assertEqual(r["rows"],42099)
        for h,prior,after,pairs in (("1",6,2,57),("2",7,1,30),("3",8,1,17)):
            x=r["results"][h]
            self.assertTrue(x["reproduced"])
            self.assertEqual(x["all"]["control"]["capacity"],prior)
            self.assertEqual(x["all"]["strict"]["capacity"],after)
            self.assertEqual(x["paired"]["strict"]["n"],pairs)
            self.assertEqual(x["paired"]["strict"]["n"],x["paired"]["control"]["n"])
            for group in ("all","test"):
                c=x[group]
                for key in ("n","prices","capacity","auction","gross","pending"):
                    self.assertEqual(c["control"][key]-c["removed"][key]+c["added"][key],c["strict"][key])
        with self.assertRaises(ValueError):
            results(dict(sample,live_days=1))
        sample["records"]["1"]["days"][0]["end"]="2026-12-31"
        with self.assertRaises(ValueError):
            results(sample)
