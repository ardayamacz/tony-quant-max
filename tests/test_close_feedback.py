"""Offline regression for the full-universe close and the frozen forecast."""

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd

import tony
from closing_guard import crosscheck


class ClosingGapTests(TestCase):
    def test_only_linked_missed_decision_can_be_historical(self):
        from feedback_store import freeze
        from ops_xtony import closing_gaps
        from replay_xtony import latest, recheck_path

        old="2026-12-28 decision"
        current="2026-12-29"
        other=["2026-12-25 outcome 1","2026-12-28 THB/BIST100",current+" intent"]
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            source=Path(__file__).resolve().parents[1]/"output"/"xtony"
            shutil.copytree(source/"replay_v1",root/"replay_v1")
            (root/"archive.json").write_text('{"actual":{}}')
            (root/"history.json").write_text('{"baskets":[]}')
            missed="2026-12-28"
            replay=latest(root,missed)
            folder=root/"feedback_v1"
            freeze(folder/("market-"+missed+".json.gz"),dict(digest=replay["thb"]))
            gaps=[old,*other]
            self.assertEqual(closing_gaps(root,missed,gaps),(gaps,[]))
            self.assertEqual(closing_gaps(root,current,gaps),(gaps,[]))
            freeze(folder/("prediction-"+current+".json.gz"),dict(day=current))
            self.assertEqual(closing_gaps(root,current,gaps),(other,[old]))
            self.assertEqual(closing_gaps(root,current,[old]),([],[old]))
            self.assertEqual(closing_gaps(root,current,other),(other,[]))
            (root/"archive.json").write_text('{"actual":{"2026-12-28":{}}}')
            self.assertEqual(closing_gaps(root,current,gaps),(gaps,[]))
            (root/"archive.json").write_text('{"actual":{}}')
            recheck_path(root,missed).unlink()
            self.assertEqual(closing_gaps(root,current,gaps),(gaps,[]))
            freeze(recheck_path(root,missed),dict(replay,edited=True))
            self.assertEqual(closing_gaps(root,current,gaps),(gaps,[]))


class FreezeReached(Exception):
    """Stop at the handoff before writing a forecast or running research."""


class CloseFeedback(TestCase):
    def test_ordered_candidates(self):
        self.check_handoff("CANDIDATES", [{"symbol": "TEST.IS"}])

    def test_empty_selection_with_shadow_warning(self):
        self.check_handoff("NO_QUALIFYING_CANDIDATES", [], shadow_warning=True)

    def test_cached_quote_cannot_be_overwritten_to_match_reference(self):
        self.check_handoff("CANDIDATES", [], mismatch=True)

    def check_handoff(self, status, candidates, shadow_warning=False, mismatch=False):
        day = "2026-12-28"
        symbol = "TEST.IS"
        config = dict(tony.CFG, symbols=[symbol])
        radar = {"session": day, "status": status, "candidates": candidates}
        names = (
            "closing_guard quality_v22 xtony intraday_xtony performance_xtony "
            "archive_xtony diagnostics_xtony model_xtony sector_xtony lab_xtony "
            "paper_xtony league_xtony discovery_xtony score_xtony "
            "combo_replay_xtony feedback_xtony selection_watch"
        )
        modules = {name: Mock(name=name) for name in names.split()}
        market = dict(day=day, url="fixture", bars={symbol: {"c": 90 if mismatch else 100}})
        modules["closing_guard"].before_scan.return_value = ({day: market}, [], [], {})
        modules["closing_guard"].crosscheck.side_effect = crosscheck
        ref = dict(rows=[], matched=0, mismatched=0, missing=1)
        modules["quality_v22"].quality_audit.return_value = {"reference_check": ref}
        clock = datetime(2026, 12, 28, 20, tzinfo=tony.TZ)
        def ingest(conn, *args):
            conn.execute("INSERT INTO bars VALUES (?,?,?,?,?,?,?,?,?,?)",
                         (symbol, day, 99, 102, 98, 100, 500, 95, "Yahoo Finance", tony.utc()))
            conn.execute("INSERT INTO fetch_log VALUES (?,?,?,?)",
                         (tony.utc(), symbol, "ok", "cache 2 bars; last " + day))
            return 2
        modules["xtony"].radar.return_value = radar
        modules["xtony"].markdown.return_value = ""
        modules["model_xtony"].run.return_value = {}
        modules["sector_xtony"].collect.return_value = {}
        modules["intraday_xtony"].baseline.return_value = {}
        shadow = modules["selection_watch"].daily
        shadow.return_value = {"status": "OK", "forward": {"observed": 0, "incomplete": []}}
        if shadow_warning:
            shadow.side_effect = ValueError("partial settlement or source changed")
        league = {"cohorts": [{"session": day}]}
        modules["league_xtony"].update.return_value = league
        freeze = modules["feedback_xtony"].freeze_today
        freeze.side_effect = FreezeReached

        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "universe_all.json").write_text(json.dumps({"symbols": [symbol]}))
            argv = ["tony.py", "live", "--universe", "all", "--db", ":memory:",
                    "--out", str(root / "report")]
            with (
                patch.dict(sys.modules, modules),
                patch.object(sys, "argv", argv),
                patch.object(tony, "datetime", wraps=datetime) as mocked_time,
                patch.multiple(tony, ROOT=root, CFG=config,
                               completed_session=Mock(return_value=day),
                               ingest=ingest,
                               fresh_symbols=Mock(return_value={symbol, config["benchmark"]}),
                               load=Mock(return_value=pd.DataFrame({"close": [1.], "volume": [10]}, index=[day])),
                               scan=Mock(return_value=[])),
                patch("builtins.print"),
                self.assertRaises(SystemExit if mismatch else FreezeReached) as caught,
            ):
                mocked_time.now.side_effect = lambda tz: clock.astimezone(tz)
                tony.main()

            self.assertEqual(ref["rows"][0]["provider_close"], 100)
            self.assertEqual(ref["mismatched"], int(mismatch))
            if mismatch:
                self.assertIn("bad=1", str(caught.exception))
                freeze.assert_not_called()
                return
            modules["league_xtony"].update.assert_called_once()
            freeze.assert_called_once()
            folder, actual, report, raw, passed = freeze.call_args.args
            self.assertEqual(folder, root / "output" / "xtony")
            self.assertIs(actual, radar)
            self.assertIs(passed, league)
            self.assertIs(raw, modules["xtony"].radar.call_args.kwargs["decisions"])
            self.assertEqual(report["quality"]["benchmark_last_bar"], day)
            self.assertEqual((folder / "shadow_error.json").exists(), shadow_warning)


class DailySourceTests(TestCase):
    def setUp(self):
        self.prior, self.day, self.end = "2026-12-25", "2026-12-28", "2026-12-29"
        self.quotes = pd.DataFrame({
            "Open": [99., 100.], "High": [102., 103.], "Low": [98., 99.],
            "Close": [100., 102.], "Adj Close": [95., 96.9], "Volume": [200., 400.]
        }, index=pd.DatetimeIndex([self.prior, self.day], tz=tony.TZ))
        self.base = tony.normalize(self.quotes.iloc[:1])
        self.ticker = Mock()
        self.db = tony.connect(":memory:")
        self.addCleanup(self.db.close)

    def retry(self, quotes):
        self.ticker.history.return_value = quotes
        return tony.daily_retry(self.ticker, self.base, self.day, self.end)

    def test_final_bulletin_retry_uses_daily_window_and_drops_future_quotes(self):
        from closing_guard import retry_price
        fake=Mock()
        fake.Ticker.return_value=self.ticker
        quotes=pd.concat([self.quotes,self.quotes.iloc[-1:]])
        quotes.index=pd.DatetimeIndex([self.prior,self.day,self.end],tz=tony.TZ)
        self.ticker.history.return_value=quotes
        with patch.dict(sys.modules,{"yfinance":fake}),patch.dict(tony.CFG,start=self.prior):
            daily=retry_price(tony,"A",self.day)
            self.assertEqual(list(daily.index),[self.prior,self.day])
            options=self.ticker.history.call_args.kwargs
            self.assertEqual((options["interval"],options["period"]),("1d","2y"))
            self.assertFalse(options["auto_adjust"])
            self.ticker.history.return_value=pd.concat([quotes,quotes.iloc[-1:]])
            with self.assertRaisesRegex(ValueError,"ambiguous"):
                retry_price(tony,"A",self.day)

    def test_only_real_daily_extension_keeps_adjustment(self):
        actual = self.retry(self.quotes)
        pd.testing.assert_frame_equal(actual, tony.normalize(self.quotes))
        self.assertEqual(self.ticker.history.call_args.kwargs["interval"], "1d")

    def test_rejects_revised_incomplete_or_duplicate_daily_series(self):
        revision = self.quotes.copy()
        revision.iloc[0, 4] = 100.
        extra = pd.concat([self.quotes, self.quotes.iloc[-1:]])
        for values in (revision, self.quotes.iloc[:1], extra, self.quotes.iloc[1:]):
            self.assertIs(self.retry(values), self.base)

    def test_hourly_quotes_cannot_manufacture_fresh_benchmark_or_equity(self):
        hours = pd.concat([self.quotes.iloc[1:]] * 8)
        hours.index = pd.date_range(self.day + " 10:00", periods=8, freq="h", tz=tony.TZ)
        fake = Mock()
        fake.Ticker.return_value = self.ticker
        self.ticker.history.side_effect = lambda **kw: (
            hours if kw.get("interval") == "1h" else self.quotes.iloc[:1])
        with patch.dict(sys.modules, {"yfinance": fake}), patch.dict(tony.CFG, symbols=["TEST.IS"]), patch("builtins.print"):
            tony.ingest(self.db, self.day)
        logs = [dict(zip(["symbol", "status", "detail"], row)) for row in
                self.db.execute("SELECT symbol, status, detail FROM fetch_log")]
        self.assertEqual(len(logs), 2)
        self.assertTrue(all("1h diagnostic only (8 bars" in r["detail"] for r in logs))
        self.assertFalse(tony.fresh_symbols(logs, self.day))
        self.assertEqual(self.db.execute("SELECT MAX(day) FROM bars").fetchone()[0], self.prior)

    def test_old_hourly_cache_cannot_be_reused(self):
        sym = "TEST.IS"
        tony.store(self.db, sym, tony.normalize(self.quotes), "Yahoo Finance")
        for tag, ok in (("1h ", False), ("retry 1d ", True)):
            self.db.execute("INSERT INTO fetch_log VALUES (?,?,?,?)",
                            (tony.utc(), sym, "ok", tag + "2 bars; last " + self.day))
            frame = tony.reuse_prices(self.db, sym, self.day, "")
            self.assertEqual(frame is not None, ok)

    def test_no_late_first_forecast_but_preserve_rescans(self):
        close = datetime(2026, 12, 28, 19, 30, tzinfo=tony.TZ)
        late = datetime(2026, 12, 29, 0, 0, tzinfo=tony.TZ)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tony.require_publication_window(root, self.day, close)
            with self.assertRaisesRegex(SystemExit, "KAYIT YOK"):
                tony.require_publication_window(root, self.day, late)
            (root / "feedback_v1").mkdir()
            (root / "feedback_v1" / f"prediction-{self.day}.json.gz").touch()
            tony.require_publication_window(root, self.day, late)
