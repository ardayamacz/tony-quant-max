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

    def test_portfolio_gap_rejects_mismatched_account_or_period(self):
        from decision_watch_view import benchmark_gap, account_card
        from feedback_store import digest

        reference = source("research_v1/offline/reference-2026-12-25.json")
        cash = dict(
            start=reference["start"],
            end=reference["day"],
            status="PROXY",
            balance=reference["balance"],
            net=reference["net"],
            orders=0,
            fees=0.0,
        )
        watch = dict(day=cash["end"], cash=cash)
        ref = dict(reference, account=digest(cash))
        gap = benchmark_gap(lambda _: ref, watch)
        self.assertEqual(gap, reference["benchmark_gap"])
        self.assertIn("+1,579 yüzde puan", account_card(watch, gap))
        self.assertNotIn("BIST 100 farkı", account_card(watch))
        for change in [
            dict(start="2026-12-18"),
            dict(day="2026-12-24"),
            dict(account="other"),
        ]:
            self.assertIsNone(benchmark_gap(lambda _: {**ref, **change}, watch))
        self.assertIsNone(benchmark_gap(lambda _: {}, watch))
        self.assertIsNone(benchmark_gap(lambda _: ref, dict(watch, day="2026-12-28")))

    def test_areas(self):
        app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=35).run()
        app.radio(key="xt_navigation").set_value("Diğer").run()
        app.selectbox(key="xt_more").set_value("Araştırma").run()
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

    def test_default_chart_matches_uncached_and_invalidates(self):
        import gzip
        from tempfile import TemporaryDirectory
        from chart_xtony import (
            CACHE,
            prepare_cache,
            chart_key,
            figure,
            calculate,
            DEFAULT_OVER,
            DEFAULT_SUB,
        )
        import pandas as pd
        from feedback_store import digest

        snap = source("latest.json")
        if not snap.get("candidates"):
            self.skipTest("No closing candidates")
        item = snap["candidates"][0]
        bars = item["ohlcv"]
        key = chart_key(item["symbol"], snap["session"], bars)
        cache = None
        if CACHE.exists():
            cache = json.loads(gzip.decompress(CACHE.read_bytes()))
            self.assertEqual(digest(cache["specs"]), cache["sha256"])
        if not cache or key not in cache["specs"]:
            # A change of view code invalidates its old cache. Exercise the real
            # writer and compare its output without touching the published file.
            with TemporaryDirectory() as tmp:
                target = Path(tmp) / CACHE.name
                prepare_cache(snap, target)
                cache = json.loads(gzip.decompress(target.read_bytes()))
            self.assertEqual(digest(cache["specs"]), cache["sha256"])
        self.assertIn(key, cache["specs"])
        self.assertNotEqual(key, chart_key(item["symbol"], snap["session"], bars[:-1]))
        frame = calculate(pd.DataFrame(bars).set_index("day")).tail(90)
        f = figure(frame, item["symbol"], "Mum", "Lineer", DEFAULT_OVER, DEFAULT_SUB)
        import numpy as np
        from base64 import b64decode

        def decode(value):
            if isinstance(value, dict) and "bdata" in value:
                return np.frombuffer(b64decode(value["bdata"]), dtype=value["dtype"])
            return np.array(value, dtype=float)

        for a, b in zip(
            json.loads(f.to_json())["data"], cache["specs"][key]["data"], strict=True
        ):
            self.assertEqual(
                (a["name"], a["type"], a["x"]), (b["name"], b["type"], b["x"])
            )
            for field in ("open", "high", "low", "close", "y"):
                if field in a:
                    np.testing.assert_allclose(
                        decode(a[field]), decode(b[field]), rtol=1e-12, atol=1e-12
                    )

    def test_dated_reference_missing_cannot_turn_into_zero(self):
        from io import BytesIO
        from zipfile import ZipFile
        from session_reference import dated_reference
        from tempfile import TemporaryDirectory
        import shutil

        # Use a private copy of the fixed audit window, not tomorrow's cash pointer.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = source("research_v1/offline/reference-2026-12-25.json")
            (root / "feedback_v1").mkdir()
            cash = dict(
                start=ref["start"],
                end=ref["day"],
                balance=ref["balance"],
                net=ref["net"],
                status="PROXY",
                daily=[dict(day=r["day"]) for r in ref["sessions"]],
            )
            (root / "decision_watch.json").write_text(json.dumps(dict(cash=cash)))
            for v in cash["daily"]:
                shutil.copy(
                    ROOT / "feedback_v1" / f"market-{v['day']}.json.gz", root / "feedback_v1"
                )

            def rates(*args, **kwargs):
                stream = BytesIO()
                with ZipFile(stream, "w") as z:
                    z.writestr("test.csv", "header\n18/12/2026;;;;;30.5".encode("utf-16"))
                stream.seek(0)
                return stream

            from contextlib import redirect_stdout
            from io import StringIO

            with redirect_stdout(StringIO()) as log:
                r = dated_reference(root, rates)
                invalid = dated_reference(root, lambda *a, **k: BytesIO(b"invalid"))
            self.assertIn("KAYIT YOK", log.getvalue())
            self.assertAlmostEqual(r["sessions"][0]["annual"], 0.305)
            self.assertIsNone(r["sessions"][1]["annual"])
            self.assertIsNone(r["tlref"])
            self.assertIsNone(r["tlref_gap"])
            self.assertIsNone(invalid["tlref"])
