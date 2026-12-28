import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from test_lab_xtony import cohort, frame

from bist_daily import order_gate, parse, restriction
from feedback_research import (
    FEATURES,
    challenger,
    dataset,
    filter_cost,
    rank_metrics,
    simulate,
)
from feedback_store import (
    decision,
    digest,
    freeze,
    ledger,
    measure,
    read,
    revisions,
    settlement,
    window,
)
from market_rules import net_return, next_session
from paper_xtony import initial
from paper_xtony import simulate as paper

D = "2026-12-21"
E = "2026-12-22"
T = D + "T17:05:00+00:00"
U = E + "T17:09:00+00:00"
BAR = dict(
    o=10.0,
    c=11.0,
    h=12.0,
    l=9.0,
    v=50000,
    ao=10.0,
    cc=11.0,
    prev=10.0,
    av=20000,
    cv=20000,
    bid=11.0,
    ask=11.0,
    gross=False,
    action="",
    suspended=False,
)


def prediction():
    rad = dict(
        session=D,
        generated_utc=T,
        requested=1,
        candidates=[dict(symbol="A")],
        version="2.0",
        market_return=0.01,
        regime="UP",
        rules={},
        selection_audit=dict(weights={}),
    )
    c = dict(session=D, published=T, strategies={"BASE": ["A"]}, items=[])
    raw = {"A": dict(rank=1, score=99.0, features=dict.fromkeys(FEATURES, 0.04), failed=[])}
    return decision(rad, raw, {}, c, T)


def market():
    return {E: dict(day=E, seen=U, digest="bar", bars={"A": BAR}, benchmark=[10.0, 10.1])}


class DecisionTests(TestCase):
    def test_next_session_holidays(self):
        self.assertEqual(
            window("2026-12-25", 5),
            ["2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31", "2027-01-04"],
        )

    def test_reject_overwrite_and_tampering(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "record"
            a = prediction()
            freeze(p, a)
            freeze(p, a)
            with self.assertRaises(ValueError):
                freeze(p, dict(a, day=E))
            self.assertEqual(read(p), a)
            import gzip

            blob = json.loads(gzip.decompress(p.read_bytes()))
            blob["data"]["rows"][0]["selected"] = False
            p.write_bytes(gzip.compress(json.dumps(blob).encode()))
            with self.assertRaises(ValueError):
                read(p)

    def test_temporal_join_and_correction(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            p = prediction()
            freeze(folder / f"prediction-{D}.json.gz", p)
            m = market()
            with self.assertRaises(ValueError):
                settlement(p, 2, m, E, U)
            with self.assertRaises(ValueError):
                settlement(p, 1, m, E, T)
            with self.assertRaises(ValueError):
                settlement(p, 1, {}, E, U)
            b = settlement(p, 1, m, E, U)
            freeze(folder / f"outcome-{D}-01.json.gz", b)
            self.assertFalse(next(ledger(folder, E, T))["outcomes"])
            row = next(ledger(folder, E, U))
            self.assertEqual(len(list(dataset([row], U))), 0)
            self.assertEqual(len(list(dataset([row], "2026-12-23T17:00:00Z"))), 1)
            with self.assertRaises(ValueError):
                list(dataset([row, row], "2026-12-23T17:00:00Z"))
            after = "2026-12-23T18:00:00Z"
            correction = dict(b, reason="market revision", supersedes=digest(b), seen=after)
            freeze(folder / f"correction-{D}-01-001.json.gz", correction)
            self.assertEqual(next(ledger(folder, E, U))["outcomes"][1]["available"], U)
            self.assertEqual(next(ledger(folder, E, after))["outcomes"][1]["available"], after)
            freeze(folder / f"correction-{D}-01-002.json.gz", dict(correction, supersedes="bad"))
            with self.assertRaises(ValueError):
                revisions(folder, b, after)

    def test_path_costs_and_excursions(self):
        r = prediction()["rows"][0]
        v = measure(r, [E], market())
        self.assertAlmostEqual(v["net"], net_return(10.0, 11.0))
        self.assertAlmostEqual(v["mae"], -0.1)
        self.assertAlmostEqual(v["mfe"], 0.2)
        self.assertAlmostEqual(v["drawdown"], 0.0)
        self.assertAlmostEqual(v["excess"], v["net"] - 0.01)
        self.assertNotIn("net", measure(r, [E, "2026-12-23"], market()))

    def test_gross_does_not_block_a_later_session_sale(self):
        q = market()
        q[E]["bars"]["A"] = dict(BAR, gross=True)
        r = prediction()["rows"][0]
        self.assertNotIn("net", measure(r, [E], q))
        z = "2026-12-23"
        q[z] = dict(q[E], day=z, bars={"A": dict(BAR, prev=11.0)})
        self.assertEqual(measure(r, [E, z], q)["status"], "PROXY")
        q[z]["bars"]["A"]["prev"] = 9.0
        self.assertEqual(measure(r, [E, z], q)["status"], "DISCONTINUITY")

    def test_no_fill_on_invalid_evidence(self):
        for flag, expected in [
            (dict(gross=True), "GROSS_SETTLEMENT"),
            (dict(av=0), "OPEN_UNVERIFIED"),
            (dict(bid=0), "EXIT_UNVERIFIED"),
            (dict(l=10.0, h=10.0, c=10.0), "LOCKED"),
            (dict(action="06"), "CORPORATE_OR_HALT"),
            (dict(suspended=True), "CORPORATE_OR_HALT"),
            (dict(v=0), "MISSING"),
        ]:
            self.assertEqual(restriction(dict(BAR, **flag)), expected)
        self.assertEqual(order_gate({}, "2026-12-28", "A"), "MISSING")
        self.assertIsNone(order_gate({}, E, "A"))
        with self.assertRaises(ValueError):
            parse(b"x" * 4000001, E)
        with self.assertRaises(ValueError):
            parse(b"", "2026-12-26")

    def test_prospective_account_gates(self):
        f = frame()
        d = "2026-12-28"
        f.loc[d] = f.iloc[-1]
        c = cohort()
        a = c["strategies"]["BASE"][0]
        c["strategies"]["BASE"] = [a]
        result, error = paper(initial(), c, f, lambda s: f, d, bulletins={})
        self.assertIsNone(result)
        self.assertIn("MISSING", error)
        (session, orders), err = paper(
            initial(), c, f, lambda s: f, d, bulletins={d: {"bars": {a: dict(BAR, gross=True)}}}
        )
        self.assertIsNone(err)
        self.assertFalse(orders)
        self.assertEqual(session["skips"][0]["reason"], "GROSS_SETTLEMENT")

    def test_partial_top_k_and_capacity(self):
        r = prediction()["rows"][0]
        y = measure(r, [E], market())
        pool = [
            dict(r, rank=i, score=100 - i, outcomes={1: dict(y, net=0.05 - i * 0.01, hit=i < 4)})
            for i in range(1, 7)
        ]
        metrics = rank_metrics(pool)
        self.assertAlmostEqual(metrics["ic"], 1.0)
        self.assertAlmostEqual(metrics["ndcg3"], 1.0)
        self.assertEqual(metrics["precision5"], 0.6)
        pool[0]["outcomes"] = {}
        self.assertNotIn("precision3", rank_metrics(pool))
        self.assertIsNone(simulate(pool)["net"])
        self.assertEqual(simulate([dict(r, outcomes={1: dict(y, capacity=2)})])["status"], "CAPACITY")
        self.assertEqual(simulate([])["status"], "ABSTAIN")
        self.assertEqual(simulate([dict(r, outcomes={1: dict(status="LOCKED")})])["status"], "CASH")

    def test_sole_filter_only(self):
        both = dict(failed=["x", "y"], outcomes={})
        one = dict(failed=["x"], outcomes={1: dict(net=-0.02, hit=False, mae=-0.021)})
        f = filter_cost([both, one])[0]
        self.assertEqual((f["count"], f["sole"], f["valid"]), (2, 1, 1))
        self.assertAlmostEqual(f["contribution"], 0.02)

    def test_forward_model_and_no_replay_leak(self):
        data = []
        day = "2026-02-02"
        for i in range(110):
            end = next_session(date.fromisoformat(day))
            for k in range(5):
                hit = (k + i) % 3 == 0
                y = dict(
                    status="PROXY",
                    n=1,
                    end=end,
                    hit=hit,
                    net=(0.03 if hit else -0.01),
                    capacity=1e6,
                    open=10,
                    close=(10.3 if hit else 9.9),
                    available=end + "T16:45:00Z",
                )
                data.append(
                    dict(
                        source="TRUE_FORWARD",
                        day=day,
                        id=day + str(k),
                        symbol=str(k),
                        target=end,
                        rank=k + 1,
                        outcomes={1: y},
                        market=0.01,
                        cutoff=day + "T16:44:00Z",
                        recorded=day + "T16:50:00Z",
                        failed=[],
                        features=dict.fromkeys(FEATURES, k / 6),
                    )
                )
            day = end
        cutoff = "2026-12-20T17:00:00Z"
        self.assertFalse(list(dataset([dict(data[0], source="HISTORICAL_REPLAY")], cutoff)))
        self.assertEqual(challenger(data[:50], cutoff)["status"], "COLLECTING")
        a = challenger(data, cutoff)
        self.assertFalse(a["promoted"])
        self.assertLess(a["train_end"], a["validation"][0])
        self.assertLess(a["validation"][1], a["oos"][0])
        for r in data[-100:]:
            r["outcomes"][1]["hit"] = not r["outcomes"][1]["hit"]
        b = challenger(data, cutoff)
        self.assertEqual(a["model"], b["model"])
        self.assertEqual(a["validation"], b["validation"])


class Terminal(TestCase):
    def test_feedback_menu_and_all_sections(self):
        from streamlit.testing.v1 import AppTest

        a = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=25
        ).run()
        a.radio(key="xt_navigation").set_value("Diğer").run()
        a.selectbox(key="xt_more").set_value("Araştırma").run()
        a.selectbox(key="qh_research").set_value("Karar denetimi").run()
        self.assertEqual(a.selectbox(key="qh_research").value, "Karar denetimi")
        for section in a.radio(key="feedback_part").options:
            a.radio(key="feedback_part").set_value(section).run()
            self.assertFalse(a.exception, section)
        a.radio(key="feedback_part").set_value("Ana seçimler").run()
        a.selectbox(key="feedback_h").set_value(20).run()
        self.assertEqual(a.selectbox(key="feedback_h").value,20)
        self.assertFalse(a.exception)


class ProductionReplay(TestCase):
    def test_all_symbols_rejected_and_accepted_are_recorded(self):
        from types import SimpleNamespace

        import numpy as np
        import pandas as pd

        import xtony
        from market_rules import prior_session

        days = [D]
        while len(days) < 65:
            days.append(prior_session(date.fromisoformat(days[-1])))
        idx = days[::-1]
        bench = pd.DataFrame({"adj_close": np.where(np.arange(65) % 2, 101.0, 100.0)}, index=idx)
        stock = pd.DataFrame(index=idx)
        for k in ("open", "high", "low", "close", "adj_close"):
            stock[k] = 100 + np.arange(65) * 0.1
        stock["volume"] = 200000
        weak = stock.copy()
        weak.loc[D, "adj_close"] *= 0.95
        proxy = SimpleNamespace(
            CFG={"benchmark": "B", "symbols": ["A", "C", "E"]},
            load=lambda db, s: {"A": stock, "B": bench, "C": weak}[s],
        )
        report = {
            "quality": {"benchmark_fresh": True, "benchmark_last_bar": D, "fresh_fetch_equities": 2},
            "mode": "MARKET_DATA_UNVERIFIED",
            "generated_utc": T,
            "fetch_log": [{"symbol": x, "status": "ok"} for x in ["A", "C"]],
        }
        raw = {}
        radar = xtony.radar(None, proxy, report, decisions=raw)
        self.assertEqual(radar, xtony.radar(None, proxy, report))
        self.assertEqual(raw["A"]["rank"], 1)
        self.assertEqual(raw["E"]["failed"], ["not_fresh"])
        self.assertGreaterEqual(len(raw["C"]["failed"]), 2)
        self.assertIn("down_hit_rate", raw["C"]["features"])

    def test_committed_archive_and_settlements(self):
        from feedback_store import records

        folder = Path(__file__).resolve().parents[1] / "output" / "xtony" / "feedback_v1"
        day = "2026-12-25"
        market_data = {v["day"]: v for v in records(folder, "market", day)}
        decisions = records(folder, "prediction", day)
        ids = set()
        for p in decisions:
            self.assertEqual(len(p["rows"]), 575)
            ids.update(r["id"] for r in p["rows"])
            for n in (1, 2, 3):
                path = folder / f"outcome-{p['day']}-{n:02d}.json.gz"
                if window(p["day"], n)[-1] <= day:
                    original = read(path)
                    self.assertEqual(settlement(p, n, market_data, day, original["seen"]), original)
        self.assertEqual(len(ids), 5 * 575)
        latest = list(ledger(folder, day, "2026-12-26T23:59:59Z"))
        main = [r for r in latest if r["selected"]]
        self.assertEqual(len(main), 15)
        self.assertEqual(sum("net" in r["outcomes"].get(1, {}) for r in main), 9)
        self.assertFalse(any(5 in r["outcomes"] for r in latest))
