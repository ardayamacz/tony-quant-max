from unittest import TestCase

from streamlit.testing.v1 import AppTest


class LiquidityView(TestCase):
    def test_paired_audit_and_reconciled_events(self):
        app=AppTest.from_string("""
import streamlit as st
from sade_view import audit
from sade_liquidity_view import show_liquidity, show_blocks
audit()
show_liquidity(st.session_state["sade_audit_h"])
event=dict(day="2026-12-30",reason="AUCTION_CAPACITY RTALB.IS")
show_blocks(dict(as_of="d",accounts=1,blocked=["league","reference"]),
            dict(as_of="d",scoreboard=[dict(strategy="league",blocked=event)]),
            dict(as_of="d",blocked=event))
""",default_timeout=20).run()
        for h,n,blocks in ((1,57,[6,2]),(2,30,[7,1]),(3,17,[8,1])):
            app.selectbox(key="sade_audit_h").set_value(h).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.warning)
            comparison=app.dataframe[-1].value
            self.assertEqual(list(comparison["Kapasite engeli"]),blocks)
            self.assertEqual(list(comparison["Ortak gün"]),[n,n])
            self.assertEqual(list(app.table[0].value["Toplam"]),[2])
