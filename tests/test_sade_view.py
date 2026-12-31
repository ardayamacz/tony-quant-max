from unittest import TestCase

from streamlit.testing.v1 import AppTest


class SadeView(TestCase):
    def test_price_study_and_live_controls_are_separate(self):
        app=AppTest.from_string("""
from sade_view import summary, audit
from sade_shadow import ROOT
summary(ROOT,"2026-12-30")
audit()
""", default_timeout=20).run()
        self.assertFalse(app.exception)
        self.assertEqual(list(app.dataframe[0].value["Model"]),["BASE-3","BIRLESIK-1","SADE-1"])
        self.assertEqual(list(app.dataframe[0].value["Durum"]),["Bekliyor","Bekliyor","Başlamadı"])
        for h in (1,2,3):
            app.selectbox(key="sade_audit_h").set_value(h).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.dataframe[1].value),38)
            self.assertEqual(len(app.dataframe[2].value),4)
