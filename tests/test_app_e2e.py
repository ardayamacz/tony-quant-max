import unittest
from unittest.mock import patch
from pathlib import Path
from streamlit.testing.v1 import AppTest

PAGES = [
    "Genel Bakış",
    "Hisse Radar",
    "Araştırma",
    "Portföyler",
    "Sistem",
]


class TestAppE2E(unittest.TestCase):
    @patch("bist_daily.download", side_effect=OSError("offline"))
    def test_all_terminal_sections_render_without_exception(self, bulletin):
        at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15)
        at.run()
        self.assertFalse(at.exception, f"Default page raised: {at.exception}")
        for page in PAGES:
            with self.subTest(page=page):
                if page in ("Araştırma", "Sistem"):
                    at.radio(key="xt_navigation").set_value("Diğer").run()
                    at.selectbox(key="xt_more").set_value(page).run()
                    self.assertEqual(at.selectbox(key="xt_more").value, page)
                else:
                    at.radio(key="xt_navigation").set_value(page).run()
                    self.assertEqual(at.radio(key="xt_navigation").value, page)
                self.assertFalse(at.exception, f"Page '{page}' raised: {at.exception}")


class TestTerminalOverview(unittest.TestCase):
    def test_pending_close_uses_only_the_last_actual_trading_day(self):
        from overview_xtony import previous_close

        friday, monday = "2026-12-11", "2026-12-14"
        valid = dict(status="CANDIDATES", session=friday)
        self.assertEqual(previous_close({"actual": {friday: valid}}, monday), valid)
        self.assertIsNone(previous_close({"replay": {friday: valid}}, monday))
        self.assertIsNone(previous_close({"actual": {friday: valid}}, "2026-12-15"))
        for record in (dict(valid, status="ERROR"), dict(valid, session=monday)):
            self.assertIsNone(previous_close({"actual": {friday: record}}, monday))

    def test_pending_close_never_exposes_archive_as_current_selection(self):
        from unittest.mock import patch
        import overview_xtony as overview

        record = dict(session="2026-12-15", status="CANDIDATES", candidates=[{"symbol":"OLD.IS"}])
        archive = {"actual": {record["session"]: record}}
        with patch.object(overview, "st") as ui, patch.object(overview, "render_index") as chart, \
                patch.object(overview, "radar_summary") as radar:
            ui.columns.return_value = [ui.container(), ui.container()]
            overview.render_overview("2026-12-16", {}, {}, record, archive)
            chart.assert_called_once_with(record, historical=True)
            radar.assert_not_called()
            self.assertEqual(ui.button.call_args.kwargs["args"], ("2026-12-15",))
            self.assertNotIn("OLD.IS", str(ui.html.call_args_list))
            today = dict(record, session="2026-12-16", candidates=[])
            overview.render_overview("2026-12-16", {}, {}, today, archive)
            chart.assert_called_with(today, historical=False)
            radar.assert_called_once_with(today, {})

    def test_close_requires_session_and_valid_status(self):
        from overview_xtony import current_close

        day = "2026-12-15"
        for status in ("CANDIDATES", "NO_QUALIFYING_CANDIDATES"):
            self.assertTrue(current_close(dict(status=status, session=day), day))
            self.assertFalse(current_close(dict(status=status, session=day), "2026-12-16"))
        self.assertFalse(current_close(dict(status="ERROR", session=day), day))

    def test_read_only_index_excludes_future_synthetic_and_other_tickers(self):
        import sqlite3
        from contextlib import closing
        from tempfile import TemporaryDirectory
        from overview_xtony import ledger_history

        with TemporaryDirectory() as folder:
            path = Path(folder) / "bars.sqlite"
            with closing(sqlite3.connect(path)) as db:
                db.execute("CREATE TABLE bars (symbol, day, source, open, high, low, close, adj_close, volume)")
                db.executemany("INSERT INTO bars VALUES (?, ?, ?, 1, 2, 1, 2, 2, 100)", [
                    ("XU100.IS", "2026-12-14", "SYNTHETIC"),
                    ("XU100.IS", "2026-12-15", "source"),
                    ("XU100.IS", "2026-12-16", "source"),
                    ("OTHER.IS", "2026-12-15", "source"),
                ])
                db.commit()
            self.assertEqual(ledger_history(path, "2026-12-15").index.tolist(), ["2026-12-15"])

    def test_pending_basket_hides_empty_comparisons(self):
        from unittest.mock import patch
        from overview_xtony import track

        with patch("overview_xtony.st") as ui:
            track({"performance": {"observed_sessions": 0, "cohorts": 1}})
            ui.dataframe.assert_not_called()
            ui.line_chart.assert_not_called()
            self.assertIn("1 sepet", ui.html.call_args.args[0])

    def test_turkish_format_and_missing_values(self):
        from ui_kit_xtony import number, pct, short_date

        self.assertEqual(number(12345.67), "12.345,67")
        self.assertEqual(pct(0.0008), "+%0,08")
        self.assertEqual(pct(float("nan")), "—")
        self.assertEqual(short_date("2026-12-15"), "15 Ara 2026")


if __name__ == "__main__":
    unittest.main()
