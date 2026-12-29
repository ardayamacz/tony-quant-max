"""Presentation regressions for the terminal, independent of today's return."""
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from terminal_home import (dashboard, index_frame, overlap, result_card, stock_grid,
                           verified_report, visible_session)

APP = str(Path(__file__).resolve().parents[1] / "app.py")


class SnapshotTests(unittest.TestCase):
    def test_pending_decision_requires_matching_rank_date_and_run(self):
        from terminal_home import pending_note
        from decision_watch_view import account_card
        day="2026-12-29"
        rows=[dict(symbol=s,target="2026-12-30") for s in ("A","B")]
        watch=dict(day=day,latest=rows,run="1",seen="t")
        summary=dict(watch,evidence="TRUE_FORWARD",forward=dict(paired=0,pending=[day]))
        note=pending_note(watch,summary,rows)
        self.assertIn("30 Ara",note)
        self.assertIn("0/60",note)
        self.assertFalse(pending_note(watch,dict(summary,run="2"),rows))
        self.assertFalse(pending_note(watch,dict(summary,evidence="ARCHIVED_DECISION"),rows))
        self.assertFalse(pending_note(watch,summary,rows[::-1]))
        self.assertFalse(pending_note(watch,dict(summary,forward=dict(pending=[])),rows))
        cash=dict(start="2026-12-23",end=day,status="MISSING",balance=99999,
                  daily=[dict(day="2026-12-"+d) for d in ("23","24","25","28")])
        card=account_card(dict(watch,cash=cash))
        self.assertIn("4/5 seans",card)
        self.assertIn("29 Ara",card)
        self.assertNotIn("TL",card)
        self.assertNotIn("%",card)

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
            dashboard("2026-12-18", {}, latest, lambda f:{})
            st.warning.assert_called_once()
            fetch.assert_not_called()
            self.assertNotIn("OLD", str(st.html.call_args_list))

    def test_missing_close_keeps_dated_evidence_on_screen(self):
        from terminal_home import archived_home, pending_close
        from feedback_store import read as frozen
        root = Path(APP).parent / "output/xtony"
        pred = frozen(root / "feedback_v1/prediction-2026-12-25.json.gz")
        summary = dict(day=pred["day"], run=pred["run"], evidence=pred["evidence"], seen=pred["recorded"])
        def read(name):
            return summary if name == "feedback.json" else {}
        self.assertIsNone(archived_home(root, read, pred["day"]))
        self.assertIsNone(archived_home(root, lambda _: dict(summary, run="other"), "2026-12-28"))
        with patch("terminal_home.st") as ui, patch("terminal_home.index_frame", return_value=None):
            pending_close("2026-12-28", root, read, cards=True)
            self.assertIn("28 Ara 2026", ui.warning.call_args.args[0])
            grid = ui.html.call_args_list[0].args[0]
            self.assertIn("Arşiv · 25 Ara 2026", grid)
            for symbol in ("RTALB","MHRGY","EFOR","ENERY","USHOL"):
                self.assertIn(symbol, grid)
            self.assertNotIn("AHGAZ", grid)
            self.assertIn("BIST 100", ui.html.call_args_list[1].args[0])

    def test_score_is_not_treated_as_probability_or_sorted_by_performance(self):
        html = stock_grid([dict(symbol="<A>.IS",score=71,daily_return=-.06),
                           dict(symbol="STK.IS",score=19,daily_return=.09)])
        self.assertNotIn("<A>",html)
        self.assertLess(html.index("&lt;A&gt;"),html.index("STK"))
        self.assertIn("71,0",html)
        self.assertNotIn("%71",html)
        self.assertNotIn("nan",html)

    def test_placeholder_only_hides_future_empty_pending_sessions(self):
        row = dict(status="PENDING", execution="2026-12-28", paper=None, net=None, benchmark=None)
        self.assertFalse(visible_session(row, "2026-12-25"))
        self.assertTrue(visible_session(row, "2026-12-28"))
        self.assertTrue(visible_session(dict(row, status="INCOMPLETE"), "2026-12-25"))
        for column in ("net", "benchmark", "paper"):
            self.assertTrue(visible_session({**row, column: 0.0}, "2026-12-25"))
        self.assertIsNone(row["paper"])

    def test_volume_accent_follows_alert_and_is_not_tied_to_a_ticker(self):
        rows = [dict(symbol="X.IS", volume_ratio=.1), dict(symbol="Y.IS", volume_ratio=.1),
                dict(symbol="Z.IS", volume_ratio=None)]
        html = stock_grid(rows, warnings={"Y.IS","Z.IS"})
        self.assertEqual(html.count('class="qh-vol low"'), 1)
        self.assertIn('class="qh-vol low">0,10x', html)
        self.assertEqual(html.count("0,10x"), 2)

    def test_table_style_is_independent_of_the_data_and_downloads(self):
        from table_view import colour, dataframe, label

        df = pd.DataFrame({"Tarih": ["2026-12-25"], "Fark (yp)": [-1.23456789], "Oran": ["%99.1"]})
        original = df.to_csv(index=False)
        with patch("table_view.st.dataframe") as display:
            dataframe(df)
            pd.testing.assert_frame_equal(display.call_args.args[0].data, df)
        self.assertEqual(df.to_csv(index=False), original)
        self.assertEqual(label(df.at[0, "Tarih"]), "25 Ara 2026")
        self.assertEqual(label(df.at[0, "Oran"]), "%99,1")
        self.assertEqual(label("-0.25%"), "−%0,25")
        for value in ("−%0,20", "-0,20 yp", "-0.20%"):
            self.assertIn("#ff8e91", colour(value))
        self.assertIn("#65e4bb", colour("+%0,10"))
        self.assertIn("#65e4bb", colour(.001, signed=True))
        for value in ("—", "PENDING", "2026-12-25", "%0,00", "7", None, 0):
            self.assertFalse(colour(value))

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
    @patch("bist_daily.download", side_effect=OSError("offline"))
    def test_portfolio_detail_to_actual_journal(self, bulletin):
        a = AppTest.from_file(APP,default_timeout=25).run()
        a.radio(key="xt_navigation").set_value("Portföyler").run()
        self.assertFalse(a.exception)
        a.button(key="qh_book").click().run()
        self.assertFalse(a.exception)
        self.assertEqual(a.radio(key="xt_navigation").value,"Hisse Radar")
        self.assertEqual(a.selectbox(key="v982_radar").value,"Seçim günlüğü")

    def test_research_and_archived_panels_are_lazy(self):
        a = AppTest.from_file(APP,default_timeout=25).run()
        a.radio(key="xt_navigation").set_value("Diğer").run()
        a.selectbox(key="xt_more").set_value("Araştırma").run()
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

    def test_system_uses_turkish_labels_for_the_current_report(self):
        import json
        from ui_kit_xtony import number, short_date

        health = json.loads((Path(APP).parent / "output/xtony/health.json").read_bytes())
        a = AppTest.from_file(APP, default_timeout=25).run()
        a.radio(key="xt_navigation").set_value("Diğer").run()
        a.selectbox(key="xt_more").set_value("Sistem").run()
        self.assertFalse(a.exception)
        cards = "".join(x.value for x in a.markdown)
        self.assertIn(short_date(health["as_of"]), cards)
        self.assertIn("%" + number(health["fresh"] / max(1, health["requested"]) * 100, 1), cards)
        body = "".join(x.proto.body for x in a.get("html") if "<style>" not in x.proto.body)
        for symbol in health.get("unavailable", []):
            self.assertIn(f"<span>{symbol.removesuffix('.IS')}</span>", body)

    def test_radar_shortcut_and_journal(self):
        a = AppTest.from_file(APP,default_timeout=25).run()
        from datetime import datetime
        from market_rules import completed_session, TZ
        from terminal_home import current_close
        import json
        latest = json.loads((Path(APP).parent / "output/xtony/latest.json").read_bytes())
        archived = not current_close(latest, completed_session(datetime.now(TZ)))
        if archived and latest.get("session") == "2026-12-25":
            body = "".join(x.proto.body for x in a.get("html") if "<style>" not in x.proto.body)
            self.assertIn("Arşiv · 25 Ara 2026", body)
            self.assertIn("USHOL", body)
            self.assertIn("100.632,80", body)
        self.assertEqual([b.label for b in a.button],
                         ["Son listeyi arşivde aç" if archived else "Hisseleri incele"])
        self.assertEqual(len(a.toggle) + len(a.expander), 0)
        self.assertFalse(a.get("download_button"))
        a.button(key="xt_radar_open").click().run()
        self.assertFalse(a.exception)
        self.assertEqual(a.selectbox(key="v982_radar").value,
                         "Öneri Arşivi" if archived else "Kapanış Radarı")
        if any(x.key == "qh_stock" for x in a.selectbox):
            self.assertEqual([e.label for e in a.expander],
                             (["Arşiv takvimi"] if archived else []) + ["Detaylar ve CSV"])
            self.assertLessEqual(len(a.selectbox(key="qh_stock").options), 5)
            self.assertEqual(len(a.get("download_button")), 1)
            self.assertEqual(a.selectbox(key="qh_topic").value, "Seçim gerekçesi")
        a.selectbox(key="v982_radar").set_value("Seçim günlüğü").run()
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
