"""Closing failures, immutable experiments and the audited cash report."""

from contextlib import closing
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import pandas as pd
from test_feedback import BAR, D, E, T, U, market, prediction

import boundary_study as study
import closing_guard as guard
import decision_watch as watch
import feedback_xtony
import tony
from bist_daily import order_gate
from decision_watch_view import account_card, alerts, verified
from feedback_research import groups
from feedback_store import collect, freeze, ledger, read, records, window
from selection_watch import load, write

ROOT = Path(__file__).resolve().parents[1] / "output" / "xtony"
END = "2026-12-25"
CUT = "2026-12-26T10:00:00+00:00"
NEXT = "2026-12-28"


def price_frame():
    data = pd.DataFrame(index=pd.bdate_range(end=E, periods=65).strftime("%Y-%m-%d"))
    for k in ("open", "high", "low", "close", "adj_close"):
        data[k] = 10.0
    data["volume"] = 50000.0
    data.loc[E, ["low", "high", "close", "adj_close"]] = [9.0, 12.0, 11.0, 11.0]
    return data


class Recovery(TestCase):
    def test_reject_unadjusted_quote_or_wrong_session(self):
        f = price_frame()
        self.assertTrue(guard.confirmed(f, E, BAR))
        for k in ("open", "high", "low", "close", "adj_close", "volume"):
            bad = f.copy()
            bad.loc[E, k] = 0.0 if k == "volume" else 11.5
            self.assertFalse(guard.confirmed(bad, E, BAR), k)
        self.assertFalse(guard.confirmed(f.iloc[:-1], E, BAR))
        self.assertFalse(guard.confirmed(f, E, dict(BAR, action="DIV")))
        self.assertFalse(guard.confirmed(f, E, dict(BAR, prev=8)))

    def test_bounded_intraday_priority_and_db(self):
        symbols = list("ABCDEFGHIJKL")
        m = dict(market()[E], bars={s: BAR for s in symbols})
        core = SimpleNamespace(CFG={"symbols": symbols}, store=tony.store, utc=lambda: U)
        before = [dict(symbol=s, status="ok", detail="65 bars; last " + D) for s in symbols]
        with closing(tony.connect(":memory:")) as db:
            a = guard.recover(
                db,
                core,
                E,
                m,
                before,
                {"L"},
                lambda core, s, d: price_frame() if s == "L" else price_frame().iloc[:-1],
            )
            self.assertEqual(len(a), 10)
            self.assertEqual(a[0]["symbol"], "L")
            self.assertEqual(a[0]["status"], "RECOVERED")
            self.assertEqual(db.execute("SELECT DISTINCT symbol FROM bars").fetchall(), [("L",)])
            self.assertEqual(len(db.execute("SELECT * FROM fetch_log").fetchall()), 1)
            self.assertEqual(before[-1]["detail"], "65 bars; last " + D)
            self.assertEqual(guard.recover(db, core, E, None, before, {}), [])

    def test_closing_reference_veto(self):
        m = dict(market()[E], url="https://example.org", bars={"A": BAR, "B": dict(BAR, c=12)})
        with closing(tony.connect(":memory:")) as db:
            for s in "AB":
                tony.store(db, s, price_frame(), "test")
            ref = dict(rows=[], matched=0, mismatched=0, missing=3)
            report = dict(
                audit=dict(reference_check=ref),
                fetch_log=[dict(symbol=s, status="ok", detail="65 bars; last " + E) for s in "AB"],
            )
            guard.crosscheck(db, E, m, report)
            self.assertEqual((ref["matched"], ref["mismatched"], ref["missing"]), (1, 1, 1))
            self.assertFalse(next(r for r in ref["rows"] if r["symbol"] == "B")["match"])
            m["bars"]["B"] = BAR
            guard.crosscheck(db, E, m, report)
            self.assertEqual(ref["mismatched"], 1)

    def test_clock_and_sector_membership(self):
        line = b"AAA.E;Alpha;XUHIZ;H;H;28/12/2026\n"
        self.assertEqual(guard.membership(line, END), {})
        self.assertEqual(guard.membership(line, NEXT), {"AAA.IS": "XUHIZ"})
        with self.assertRaises(ValueError):
            guard.membership(line + line.replace(b"XUHIZ", b"XUMAL"), NEXT)
        event = dict(
            session=D, symbol="A", first_seen_utc=D + "T12:00:00Z", bar_end=D + "T11:30:00Z"
        )
        seen = guard.events_before(
            [event, dict(event, symbol="B", first_seen_utc=U), dict(event, symbol="C", bar_end=T)],
            D,
            T,
        )
        self.assertEqual(list(seen), ["A"])

    def test_absent_and_wrong_day_bulletins_cannot_fill(self):
        self.assertEqual(order_gate(None, NEXT, "A"), "MISSING")
        self.assertEqual(order_gate({NEXT: market()[E]}, NEXT, "A"), "MISSING")
        self.assertEqual(order_gate({}, END, "A"), "MISSING")
        self.assertEqual(
            order_gate({END: dict(day=END, bars={"A": dict(BAR, bid=0)})}, END, "A"),
            "EXIT_UNVERIFIED",
        )
        with TemporaryDirectory() as folder:
            root = Path(folder)
            freeze(root / ("market-" + END + ".json.gz"), dict(day=END))

            def fail(_):
                raise TimeoutError

            available, issues = collect(root, NEXT, fetch=fail)
            self.assertIn(END, available)
            self.assertEqual(issues, [[NEXT, "TimeoutError"]])


class Research(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = groups(ledger(ROOT / "feedback_v1", END, CUT))
        cls.markets = {m["day"]: m for m in records(ROOT / "feedback_v1", "market", END)}
        cls.watch = load(ROOT / "decision_watch.json")

    def test_no_hindsight_and_still_not_top_three(self):
        rows = deepcopy(self.groups[D])
        plan = study.plan(rows)
        self.assertIn("MHRGY.IS", plan["band"])
        self.assertNotIn("MHRGY.IS", plan["RELAXED"])
        self.assertGreater(plan["positions"]["MHRGY.IS"]["rank"], 3)
        self.assertEqual(plan["BASE"], ["ENERY.IS", "HRKET.IS", "AHGAZ.IS"])
        for r in rows:
            r["outcomes"] = {}
        self.assertEqual(study.plan(rows), plan)
        next(r for r in rows if r["symbol"] == "MHRGY.IS")["failed"].append("liquidity")
        self.assertNotIn("MHRGY.IS", study.plan(rows)["band"])

    def test_partial_and_sector_matching(self):
        rows = deepcopy(self.groups[E])
        p = study.plan(rows)
        trial = study.evaluate(E, rows, p)
        self.assertEqual(study.paired([trial], "NEXT")["n"], 1)
        self.assertEqual(study.paired([trial], "NEXT", True)["n"], 0)
        for r in rows:
            r["sector"] = "XUHIZ"
        self.assertEqual(study.paired([study.evaluate(E, rows, p)], "NEXT", True)["n"], 1)
        next(r for r in rows if r["symbol"] == p["NEXT"][1])["outcomes"][1]["capacity"] = 0
        self.assertIsNone(study.evaluate(E, rows, p)["portfolios"]["NEXT"]["net"])
        self.assertEqual(study.pocket([], {}, D)["status"], "PARTIAL")

    def test_gross_exit_and_open_wait(self):
        r = next(r for r in self.groups["2026-12-23"] if r["symbol"] == "DMRGD.IS")
        self.assertNotIn("net", r["outcomes"][1])
        self.assertEqual(
            watch.delayed(dict(r, outcomes={1: r["outcomes"][1]}), self.markets, "2026-12-24")[
                "status"
            ],
            "PENDING",
        )
        self.assertEqual(watch.delayed(r, self.markets, END)["net"], r["outcomes"][2]["net"])
        r = next(r for r in self.groups["2026-12-24"] if r["symbol"] == "RTALB.IS")
        self.assertEqual(watch.delayed(r, self.markets, END)["status"], "PENDING")
        self.assertEqual(watch.delayed(r, self.markets, NEXT)["status"], "MISSING")
        self.assertEqual(
            watch.delayed(r, dict(self.markets, **{NEXT: dict(bars={"RTALB.IS": BAR})}), NEXT)[
                "status"
            ],
            "DISCONTINUITY",
        )

    def test_never_skip_bad_unlocked_open(self):
        locked = dict(BAR, h=10.0, l=10.0, c=10.0, cc=10.0)
        r = {
            "id": "a",
            "day": D,
            "symbol": "A",
            "outcomes": {1: dict(status="LOCKED", close=10.0, entry_day=E)},
        }
        dates = window(D, 4)
        bars = [locked, locked, dict(BAR, c=9.0, cc=9.0), dict(BAR, prev=9.0)]
        m = {d: dict(day=d, bars={"A": b}, benchmark=[11.0, 11.0]) for d, b in zip(dates, bars)}
        value = watch.delayed(r, m, END)
        self.assertEqual(value["entry"], dates[2])
        self.assertLess(value["net"], 0)
        m[dates[2]]["bars"]["A"] = dict(BAR, cv=0)
        self.assertEqual(watch.delayed(r, m, END)["status"], "EXIT_UNVERIFIED")
        for d in dates:
            m[d]["bars"]["A"] = locked
        self.assertEqual(watch.delayed(r, m, END)["status"], "EXPIRED")

    def test_cash_recovers_audit_without_mutating(self):
        account = load(ROOT / "paper_experimental.json")
        original = deepcopy(account)
        cohorts = load(ROOT / "league.json")["cohorts"]
        x = watch.cash_check(account, cohorts, self.markets, END)
        self.assertEqual(account, original)
        self.assertAlmostEqual(x["balance"], 100632.79771598, 6)
        self.assertEqual(x["orders"], 12)
        self.assertEqual([y["symbol"] for y in x["excluded"]], ["DMRGD.IS"] * 2)
        self.assertIsNone(watch.cash_check(account, cohorts, {}, END)["net"])
        # Future appends must be invisible to the 21–25 Dec control. Exercise a
        # measured (non-gross-settlement) exit inside that fixed window instead.
        order, = [o for o in account["orders"] if o["day"] == END and o["symbol"] == "MHRGY.IS"]
        account["orders"].append(dict(order, day=NEXT, exit=order["exit"] + 1))
        self.assertEqual(watch.cash_check(account, cohorts, self.markets, END), x)
        order["exit"] += 1
        self.assertEqual(
            watch.cash_check(account, cohorts, self.markets, END)["status"], "PRICE_CONFLICT"
        )

    def test_archived_diagnostic_does_not_advance_forward(self):
        rows = self.groups[D]
        p = study.plan(rows)
        r = dict(rows[0], boundary=p)
        self.assertEqual(study.origin(r), "HISTORICAL_REPLAY")
        self.assertEqual(
            study.origin(dict(r, source="TRUE_FORWARD", recorded=U)), "HISTORICAL_REPLAY"
        )
        self.assertEqual(study.origin(dict(r, source="TRUE_FORWARD", recorded=T)), "TRUE_FORWARD")
        hist = load(ROOT / "boundary_history.json")
        self.assertLess(hist["periods"]["test"]["last_exit"], D)
        self.assertLess(
            hist["periods"]["validation"]["last_exit"], hist["periods"]["test"]["first"]
        )
        self.assertFalse(hist["promoted"])

    def test_week_snapshot_remains_reproducible(self):
        with TemporaryDirectory() as folder:
            import shutil

            root = Path(folder)
            for file in ("intraday_events.json", "paper_experimental.json", "league.json"):
                shutil.copyfile(ROOT / file, root / file)
            write(
                root / "feedback.json",
                dict(day=END, seen=CUT, run=self.groups[END][0]["run"], days=list(self.groups)),
            )
            w = watch.report(
                root,
                load(root / "feedback.json"),
                self.markets,
                weekly=[r for g in self.groups.values() for r in g],
                history=[],
            )
            self.assertEqual(w["coverage"]["counts"]["intraday"], 36)
            self.assertEqual(
                [x["symbol"] for x in w["coverage"]["events"] if x["event"] == "LOST"], ["OZYSR.IS"]
            )
            self.assertTrue(
                any(
                    x["event"] == "EXIT_UNVERIFIED" and x["symbol"] == "BAHKM.IS"
                    for x in w["coverage"]["events"]
                )
            )
            self.assertEqual(w["forward"]["RELAXED"]["all"]["n"], 0)
            self.assertIn("RTALB", alerts(w))
            self.assertIn("100.632,80", account_card(w))
            self.assertEqual(len(w["band"]), 26)

    def test_real_time_freeze_once(self):
        p = prediction()
        r = p["rows"][0]
        radar = dict(
            session=D,
            generated_utc=T,
            market_return=0.01,
            requested=1,
            regime="UP",
            version="2.0",
            rules={},
            selection_audit={"weights": {}},
            candidates=[{"symbol": "A"}],
        )
        cohort = dict(session=D, published=T, strategies={"BASE": ["A"]}, items=[])
        data = dict(
            scan=[], intraday_seen={"A": T}, closing_retries=[dict(symbol="A", status="RECOVERED")]
        )
        with TemporaryDirectory() as folder:
            path = Path(folder)
            write(path / "archive.json", {"actual": {D: radar}})
            with (
                patch("feedback_xtony.utc", return_value=T),
                patch("closing_guard.get_sectors", return_value={"A": "XUHIZ"}),
            ):
                first = feedback_xtony.freeze_today(
                    path, radar, data, {"A": r}, {"cohorts": [cohort]}
                )
            self.assertEqual(first["boundary"]["BASE"], ["A"])
            self.assertEqual(first["rows"][0]["sector"], "XUHIZ")
            again = feedback_xtony.freeze_today(
                path,
                dict(radar, generated_utc=D + "T17:08:00Z"),
                data,
                {"A": dict(r, rank=None)},
                {"cohorts": [cohort]},
            )
            self.assertEqual(first, again)
            self.assertEqual(first["evidence"], "TRUE_FORWARD")
            self.assertEqual(read(path / "feedback_v1" / f"prediction-{D}.json.gz"), first)

    def test_stale_result_hidden(self):
        s = {"run": "x", "seen": CUT, "day": END}
        files = {
            "feedback.json": s,
            "decision_watch.json": dict(s, promoted=False, version="boundary-1"),
        }
        self.assertTrue(verified(files.get, END))
        self.assertFalse(verified(files.get, NEXT))
        s["issues"] = ["x"]
        self.assertFalse(verified(files.get, END))
        s.update(issues=[], run="y")
        self.assertFalse(verified(files.get, END))


class Screen(TestCase):
    def test_watch_controls(self):
        from datetime import datetime

        from streamlit.testing.v1 import AppTest

        from market_rules import TZ, completed_session

        a = AppTest.from_file(str(ROOT.parents[1] / "app.py"), default_timeout=20).run()
        self.assertFalse(a.exception)
        w = load(ROOT / "decision_watch.json")
        if w["day"] == completed_session(datetime.now(TZ)) and verified(
            lambda name: load(ROOT / name) if (ROOT / name).exists() else {}, w["day"]
        ):
            a.radio(key="xt_navigation").set_value("Diğer").run()
            a.selectbox(key="xt_more").set_value("Araştırma").run()
            a.selectbox(key="qh_research").set_value("Karar denetimi").run()
            a.radio(key="feedback_part").set_value("Sınır adayları").run()
            self.assertEqual(a.radio(key="feedback_part").value, "Sınır adayları")
            for k in a.selectbox(key="watch_section").options:
                a.selectbox(key="watch_section").set_value(k).run()
                self.assertFalse(a.exception, k)
