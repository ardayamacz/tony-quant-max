from unittest import TestCase
from streamlit.testing.v1 import AppTest


class SavedPrices(TestCase):
    def test_display_is_read_only(self):
        app=AppTest.from_string("""
from weighted_display import show
from minute_batch import ROOT
show(ROOT,"2026-12-31")
""",default_timeout=20).run()
        self.assertFalse(app.exception)
        rows=app.dataframe[0].value
        self.assertEqual(list(rows["Pay"]),["KPEKS","INDES","NUHCM","YEOTK","CRFSA","Portföy"])
        self.assertEqual(rows.iloc[-1]["Net"],"+2,40%")
        app.selectbox(key="weighted_session").set_value("2026-12-30").run()
        self.assertFalse(app.exception)
        self.assertEqual(list(app.dataframe[0].value["Pay"]),["RTALB","DMRGD","Portföy"])
        self.assertEqual(len(app.dataframe[1].value),12)
        app.selectbox(key="weighted_session").set_value("2026-12-18").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[0].value),4)
        self.assertIn("11:03 +6,5%",app.dataframe[0].value.iloc[1]["Saat · seviye"])
