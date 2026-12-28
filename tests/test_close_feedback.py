"""Offline regression for the full-universe close and the frozen forecast."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd

import tony


class FreezeReached(Exception):
    """Stop at the handoff before writing a forecast or running research."""


class CloseFeedback(TestCase):
    def test_ordered_candidates(self):
        self.check_handoff("CANDIDATES", [{"symbol": "TEST.IS"}])

    def test_empty_selection_with_shadow_warning(self):
        self.check_handoff("NO_QUALIFYING_CANDIDATES", [], shadow_warning=True)

    def check_handoff(self, status, candidates, shadow_warning=False):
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
        modules["closing_guard"].before_scan.return_value = ({}, [], [], {})
        modules["quality_v22"].quality_audit.return_value = {"reference_check": {"rows": []}}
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
                patch.multiple(tony, ROOT=root, CFG=config,
                               completed_session=Mock(return_value=day),
                               ingest=Mock(return_value=2),
                               fresh_symbols=Mock(return_value={symbol, config["benchmark"]}),
                               load=Mock(return_value=pd.DataFrame({"close": [1.], "volume": [10]}, index=[day])),
                               scan=Mock(return_value=[])),
                patch("builtins.print"),
                self.assertRaises(FreezeReached),
            ):
                tony.main()

            modules["league_xtony"].update.assert_called_once()
            freeze.assert_called_once()
            folder, actual, report, raw, passed = freeze.call_args.args
            self.assertEqual(folder, root / "output" / "xtony")
            self.assertIs(actual, radar)
            self.assertIs(passed, league)
            self.assertIs(raw, modules["xtony"].radar.call_args.kwargs["decisions"])
            self.assertEqual(report["quality"]["benchmark_last_bar"], day)
            self.assertEqual((folder / "shadow_error.json").exists(), shadow_warning)
