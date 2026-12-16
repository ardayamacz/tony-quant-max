import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

PAGES = [
    "Kapanış radarı", "Seans içi fırsat", "XTONY endeksi & başarı",
    "Öneri arşivi", "Sanal portföy", "Strateji ligi",
    "Deney laboratuvarı", "Kombinasyon keşfi", "Puan optimizasyonu",
]

class TestAppE2E(unittest.TestCase):
    def test_all_nine_terminal_screens_render_without_exception(self):
        at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15)
        at.run()
        self.assertFalse(at.exception, f"Default page raised: {at.exception}")
        for page in PAGES:
            with self.subTest(page=page):
                at.selectbox(key="xt_navigation").set_value(page).run()
                self.assertFalse(at.exception, f"Page '{page}' raised: {at.exception}")

if __name__ == "__main__":
    unittest.main()
