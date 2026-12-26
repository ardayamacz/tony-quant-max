"""The dashboard must show one UI release and preserve the original records."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import decision_watch_view
import feedback_view
import terminal_home
import ui_release

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")


class ReleaseTests(unittest.TestCase):
    def test_mixed_worker_is_updated_before_binding_dashboard(self):
        # Streamlit can retain previous Python modules when only app.py reruns.
        with (
            patch.object(terminal_home, "UI_VERSION", "previous"),
            patch.object(terminal_home, "dashboard", side_effect=AssertionError("stale view")),
            patch.object(feedback_view, "UI_VERSION", None),
            patch.object(feedback_view, "brief", side_effect=AssertionError("stale summary")),
        ):
            a = AppTest.from_file(APP, default_timeout=25).run()
            self.assertFalse(a.exception)
            self.assertTrue(a.radio(key="xt_navigation"))
            self.assertEqual(terminal_home.UI_VERSION, feedback_view.UI_VERSION)
            self.assertEqual(terminal_home.UI_VERSION, decision_watch_view.UI_VERSION)
            self.assertIn(f"XTONY {terminal_home.UI_VERSION}", a.caption[-1].value)
            self.assertTrue(any(terminal_home.UI_VERSION in h.proto.body for h in a.get("html")))

    def test_unresolved_version_skew_cannot_publish_a_new_label(self):
        stale = SimpleNamespace(UI_VERSION="previous")
        with patch("ui_release.import_module", return_value=stale), patch(
            "ui_release.reload", return_value=stale
        ) as reload:
            self.assertFalse(ui_release.ready("current"))
            reload.assert_called_once_with(stale)

    def test_consistent_worker_does_not_reload_modules(self):
        with patch("ui_release.reload") as reload:
            self.assertTrue(ui_release.ready(terminal_home.UI_VERSION))
            reload.assert_not_called()

    def test_downloads_keep_bytes_duplicates_and_signs(self):
        body = b'[ 1.123456789123, -4.75, null, 1.123456789123 ]\r\n'
        with TemporaryDirectory() as folder, patch("feedback_view.st") as st:
            path = Path(folder) / "league.json"
            path.write_bytes(body)
            feedback_view.original_files(folder)
            self.assertEqual(st.download_button.call_count, 1)
            self.assertEqual(st.download_button.call_args.args[1], body)
            self.assertEqual(st.download_button.call_args.kwargs["file_name"], path.name)
            self.assertEqual(st.warning.call_count, 5)
            self.assertEqual(path.read_bytes(), body)

    def test_originals_remain_accessible_on_an_unmatched_day(self):
        with patch("feedback_view.st") as st:
            st.radio.return_value = "Mutabakat"
            feedback_view.show(lambda name: {}, ROOT / "output" / "xtony", "2099-01-01")
            st.warning.assert_any_call("Son beş seansın mutabakatı tamamlanmadı.")
            st.metric.assert_not_called()
            self.assertEqual(st.download_button.call_count, 6)

    def test_records_and_comparison_show_the_full_archive(self):
        import json
        a = AppTest.from_file(APP, default_timeout=25).run()
        if any(b.key == "xt_records_open" for b in a.button):
            self.assertTrue(any("Tek seanslık sepet" in e.label for e in a.expander))
            a.button(key="xt_records_open").click().run()
        else:
            a.radio(key="xt_navigation").set_value("Araştırma").run()
            a.selectbox(key="qh_research").set_value("Karar denetimi").run()
            a.radio(key="feedback_part").set_value("Mutabakat").run()
        self.assertFalse(a.exception)
        self.assertEqual(a.radio(key="feedback_part").value, "Mutabakat")
        audit = json.loads((ROOT / "output/xtony/audit_dec2026.json").read_bytes())
        self.assertEqual(a.dataframe[-1].value.to_dict("records"), audit["orders"])
        self.assertEqual(a.dataframe[-2].value.to_dict("records"), audit["daily"])
        self.assertEqual(len(a.get("download_button")), 6)


if __name__ == "__main__":
    unittest.main()
