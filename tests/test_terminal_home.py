"""Presentation regressions for the terminal, independent of today's return."""
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from terminal_home import (dashboard, index_frame, overlap, result_card, stock_grid,
                           verified_report)

APP = str(Path(__file__).resolve().parents[1] / "app.py")


class SnapshotTests(unittest.TestCase):
    def test_same_day_different_report_is_not_verified(self):
        day = "2026-12-18"
        close = dict(session=day, status="CANDIDATES", generated_utc="a")
        health = dict(as_of=day, radar_generated="b",status="OK")
        self.assertFalse(verified_report(health, close, day))
        self.assertTrue(verified_report(dict(health,radar_generated="a"), close, day))
        self.assertFalse(verified_report(dict(health,radar_generated="a"), close,"2026-12-21"))
        self.assertFalse(verified_report({},dict(close,generated_utc=None), day))

    def test_closing_chart_rejects_mismatch_and_future_data(self):
        idx = pd.bdate_range(end="2026-12-18",periods=60).strftime("%Y-%m-%d")
        frame = pd.DataFrame(100.,index=idx,columns=["low","high","open","close","adj_close"])
        frame.loc[idx[-1],["high","close","adj_close"]] = 102.
        report = dict(session=idx[-1],market_return=.02)
        with patch("terminal_home.DB") as db, patch("terminal_home._read_index", return_value=frame):
            db.stat.return_value.st_mtime_ns = 1
            self.assertIs(index_frame(report),frame)
            self.assertIsNone(index_frame(dict(report,session=idx[-2])))
            self.assertIsNone(index_frame(dict(report,market_return=.012)))

    def test_stale_radar_never_surfaces_old_selections(self):
        latest = {"session":"2026-12-17","status":"CANDIDATES","candidates":[{"symbol":"OLD.IS"}]}
        with patch("terminal_home.st") as st, patch("terminal_home.index_frame") as fetch:
            dashboard("2026-12-18", {}, {}, latest, lambda f:{})
            st.warning.assert_called_once()
            fetch.assert_not_called()
            self.assertNotIn("OLD", str(st.html.call_args_list))

    def test_score_is_not_treated_as_probability_or_sorted_by_performance(self):
        html = stock_grid([dict(symbol="<A>.IS",score=71,daily_return=-.06),
                           dict(symbol="STK.IS",score=19,daily_return=.09)])
        self.assertNotIn("<A>",html)
        self.assertLess(html.index("&lt;A&gt;"),html.index("STK"))
        self.assertIn("71,0",html)
        self.assertNotIn("%71",html)
        self.assertNotIn("nan",html)

    def test_empty_basket_is_not_a_failed_trade(self):
        h = result_card(None)
        self.assertIn("bekleniyor",h)
        self.assertNotIn("%0,00",h)

    def test_net_basket_benchmark_and_paper_are_different_series(self):
        h = result_card(dict(signal="2026-12-17",execution="2026-12-18",net=.044,
                             benchmark=.009, paper=.002, joint=1,members=3))
        for v in ("17 Ara","18 Ara","+%4,40","+%0,90","+%0,20","1/3"):
            self.assertIn(v,h)

    def test_equal_selections_in_different_orders_count_once(self):
        result = overlap({"session":"d","strategies":{
            "A":["X","Y"], "B":["Y","X"], "C":["X"], "D":[]}})
        self.assertEqual((result["accounts"], result["active"], result["sets"]), (4,3,2))
        self.assertEqual(result["common"],("X","Y"))
        self.assertEqual(result["n"],2)
        self.assertEqual(overlap({"session":"d","strategies":{"A":[]}})["sets"],0)


class NavigationTests(unittest.TestCase):
    def test_portfolio_detail_to_actual_journal(self):
        a = AppTest.from_file(APP,default_timeout=25).run()
        a.radio(key="xt_navigation").set_value("Portföyler").run()
        self.assertFalse(a.exception)
        a.button(key="qh_book").click().run()
        self.assertFalse(a.exception)
        self.assertEqual(a.radio(key="xt_navigation").value,"Hisse Radar")
        self.assertEqual(a.radio(key="v982_radar").value,"Seçim günlüğü")

    def test_research_and_archived_panels_are_lazy(self):
        a = AppTest.from_file(APP,default_timeout=25).run()
        a.radio(key="xt_navigation").set_value("Araştırma").run()
        self.assertFalse(a.exception)
        self.assertFalse(any(x.key=="qh_version" for x in a.selectbox))
        self.assertFalse(any(x.key=="ledger982" for x in a.get("download_button")))
        for choice in a.selectbox(key="qh_research").options:
            a.selectbox(key="qh_research").set_value(choice).run()
            self.assertFalse(a.exception,choice)
        self.assertEqual(a.selectbox(key="qh_research").value, "Sürüm arşivi")
        for version in a.selectbox(key="qh_version").options:
            a.selectbox(key="qh_version").set_value(version).run()
            self.assertFalse(a.exception,version)

    def test_radar_shortcut_and_journal(self):
        a = AppTest.from_file(APP,default_timeout=25).run()
        forward = a.button(key="xt_radar_open").label == "Hisseleri incele"
        a.button(key="xt_radar_open").click().run()
        self.assertFalse(a.exception)
        self.assertEqual(a.radio(key="v982_radar").value,"Kapanış Radarı" if forward else "Öneri Arşivi")
        a.radio(key="v982_radar").set_value("Seçim günlüğü").run()
        self.assertFalse(a.exception)


class SelectionTests(unittest.TestCase):
    def test_rank_order_and_missing_third_cannot_be_repaired_by_fourth(self):
        from radar_research import rank_check
        dates = ["2026-12-15", "2026-12-16", "2026-12-17"]
        df = pd.DataFrame([dict(day=d, symbol=str(k), BASE=80-k, daily_excess=.01, benchmark=-.01,
                                net1=(.04 if k == 0 else -.001))
                           for d in dates for k in range(2 if d==dates[2] else 4)])
        df.loc[6,"net1"] = float("nan")
        df.loc[7,"net1"] = 1.0
        stats = rank_check(df, dates)
        self.assertEqual([stats[k] for k in ("measured","missing","fewer_than_three")], [1,1,1])
        self.assertEqual([x["joint"] for x in stats["slots"]],[1.,0.,0.])
        self.assertIsNone(stats["ci95"])

    def test_duplicate_publication_does_not_create_extra_day(self):
        from radar_review import measured_baskets, recent
        def sample(hour, net):
            return dict(session="2026-12-17", generated_utc=f"2026-12-17T{hour}:00:00+00:00", symbols=["AAA"],
                        horizons={"1": dict(entry="2026-12-18",end="2026-12-18",status="OBSERVED",
                                            net_proxy=net, benchmark=.01,
                                            member_returns=[dict(symbol="AAA",net_proxy=net)])})
        history = {"baskets":[sample(19,.05),sample(17,-.02)]}
        self.assertEqual(len(list(measured_baskets(history))),1)
        self.assertEqual([x["net"] for x in recent(history,{})],[-.02])

    def test_explanation_uses_only_observed_signals(self):
        from terminal_home import candidate_brief
        pick = dict(symbol="B.IS", score=72., daily_excess=.023, relative_20=.110,
                    down_hit_rate=.5, down_sessions=26, volume_ratio=.82)
        detail = candidate_brief(pick)
        for token in ("13 / 26", "0,82×", "2,30 puan", "Hacim ortalama altında"):
            self.assertIn(token, detail)
        self.assertEqual(detail,candidate_brief(dict(pick,net1=-.09,benchmark=.025)))
        self.assertFalse(candidate_brief(dict(pick,down_sessions=None)))
