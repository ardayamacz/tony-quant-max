from pathlib import Path
import json
from unittest import TestCase
from streamlit.testing.v1 import AppTest
import learning_view
from feedback_store import read as frozen
from session_reference import compare

ROOT = Path("output/xtony")


def source(name):
    p = ROOT / name
    return json.loads(p.read_text()) if p.exists() else {}


class LearningScreen(TestCase):
    def test_no_substitution(self):
        p = source("research_v1/offline/desk-replay.json")
        latest = dict(
            session=p["day"],
            generated_utc=p["source"],
            candidates=[
                dict(symbol=r["symbol"], score=r["selection"]) for r in p["rows"]
            ],
        )

        def only(name):
            return p if name.endswith("desk-replay.json") else {}

        self.assertEqual(learning_view.paired(only, latest, p["day"])["kind"], "REPLAY")
        self.assertFalse(
            learning_view.paired(only, dict(latest, generated_utc="older"), p["day"])
        )
        self.assertFalse(
            learning_view.paired(only, dict(latest, candidates=[]), p["day"])
        )
        self.assertFalse(learning_view.paired(only, latest, "2026-12-28"))
        self.assertFalse(
            learning_view.paired(
                lambda name: {"bad": 1} if "desk_error" in name else only(name),
                latest,
                p["day"],
            )
        )

    def test_weekly_reconciliation(self):
        r = source("research_v1/offline/reference-2026-12-25.json")
        self.assertAlmostEqual(r["net"] - r["benchmark"], r["benchmark_gap"])
        self.assertAlmostEqual(r["net"] - r["tlref"], r["tlref_gap"])
        if source("decision_watch.json").get("day") == r["day"]:
            self.assertIsNone(compare(ROOT)["tlref"])
            self.assertEqual(compare(ROOT)["account"], r["account"])
        for i in r["sessions"]:
            self.assertEqual(
                frozen(ROOT / "feedback_v1" / ("market-" + i["day"] + ".json.gz"))[
                    "benchmark"
                ],
                [i["open"], i["close"]],
            )
            self.assertLess(i["quote_day"], i["day"])

    def test_areas(self):
        app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=35).run()
        if any(b.key == "desk_link" for b in app.button):
            app.button(key="desk_link").click().run()
        else:
            app.radio(key="xt_navigation").set_value("Araştırma").run()
            app.selectbox(key="qh_research").set_value("Öğrenme ve rejim").run()
        self.assertFalse(app.exception)
        for choice in app.selectbox(key="desk_section").options:
            app.selectbox(key="desk_section").set_value(choice).run()
            self.assertFalse(app.exception, choice)
            if choice == "Model yarışı":
                self.assertEqual(len(app.dataframe[0].value), 14)
            if choice == "Strateji ve gölge":
                self.assertEqual(len(app.dataframe[0].value), 28)

    def test_new_chart_key_and_same_input(self):
        code = """import json
from chart_xtony import chart_view
from pathlib import Path
snap=json.loads(Path('output/xtony/latest.json').read_text())
chart_view(snap['candidates'][0],snap['session'])
"""
        if not source("latest.json").get("candidates"):
            self.skipTest("No closing candidates")
        app = AppTest.from_string(code, default_timeout=25).run()
        self.assertFalse(app.exception)

        def spec():
            return json.loads(app.get("plotly_chart")[0].proto.spec)

        old = spec()
        app.run()
        self.assertEqual(old, spec())
        app.selectbox[1].set_value("Çizgi").run()
        self.assertFalse(app.exception)
        self.assertEqual(spec()["data"][0]["type"], "scatter")
        self.assertEqual(old["data"][0]["type"], "candlestick")
