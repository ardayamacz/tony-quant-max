"""Frozen price comparisons, financing, no-imputation and post-close checks."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from feedback_store import digest, read
from shadow_follow.coverage import closing_check, compact_check, examine
from shadow_follow.history import liquidity
from shadow_follow.lot_review import exposure, fee_count, protection
from shadow_follow.monitor import opportunity, score
from shadow_follow.orders import (
    BUY,
    READY,
    affordable,
    cash_parts,
    comparison,
    order_result,
    replay_orders,
    screened_plans,
    split,
)
from weighted_book import verify_day
from weighted_sim import dec

from .capacity import ASOF, ROOT, close_time
from .exits import replay
from .forward import settle
from .test_coverage import synthetic
from .test_follow import D, T, sample


def quote(qty=10000):
    return {"av": qty, "cv": qty, "o": 100, "ao": 100, "c": 100, "cc": 100, "bid": 100}


def fill(events, remaining, volumes, *, budget=36000, official=None, **kw):
    return order_result(
        budget,
        100,
        100,
        {"events": events, "remaining": remaining},
        quote() if official is None else official,
        volumes,
        1080,
        **kw,
    )


def slot(symbol, amount, state="PASS"):
    return {
        "symbol": symbol,
        "invested": amount if state == "PASS" else 0,
        "budget": amount,
        "state": state,
    }


class Orders(TestCase):
    def test_fee_count_and_missing_history(self):
        day = {"A": quote(359)}
        short = {"A": dict(quote(359), cv=358)}
        self.assertEqual(fee_count([day] * 18 + [short] * 2, "A", 36000), 18)
        self.assertEqual(fee_count([day] * 17 + [short] * 3, "A", 36000), 17)
        self.assertIsNone(fee_count([day] * 19, "A", 36000))
        self.assertIsNone(fee_count([day] * 19 + [{}], "A", 36000))

    def test_stop_pairs_need_both_arms(self):
        a = {"state": READY, "net": -0.02}
        b = dict(a, net=-0.05)
        c = {"state": "UNKNOWN", "net": None}
        rows = [
            {"arms": {"standard": x, "tp_only": y}}
            for x, y in ((a, b), (b, a), (b, b), (c, a), (b, c))
        ]
        z = protection(rows, "standard")
        self.assertEqual((z["n"], z["missing"]), (3, 2))
        self.assertEqual((z["prevented"], z["worse"], z["same"]), (1, 1, 1))
        self.assertIsNone(protection([], "standard")["delta_mean"])

    def test_no_late_sector_or_imputed_window(self):
        row = {
            "day": T,
            "symbol": "A",
            "weight": 20,
            "revised": -0.01,
            "sector_source": "PREOPEN",
            "same_decision": True,
            "cuts": {"sector": ["SECTOR_CAP"], "correlation": ["NO_WINDOW"]},
        }
        self.assertIsNone(exposure([row], [row], "sector", True)["before"])
        z = exposure([row], [row], "sector", False)
        self.assertAlmostEqual(z["before"]["net"], -0.002)
        self.assertEqual(z["after"]["net"], 0)
        with self.assertRaises(ValueError):
            exposure([row], [row], "correlation", True)

    def test_affordable(self):
        self.assertEqual(affordable(36000, 49.52), 726)
        self.assertEqual(affordable(28000, 8.4), 3330)
        self.assertEqual(affordable(1001, 100), 10)
        self.assertEqual(affordable(1000, 100), 9)
        for price in [0, -1, float("nan")]:
            with self.assertRaises(ValueError):
                affordable(36000, price)

    def test_floor_conserves_every_lot(self):
        levels = [(610, -1, 1, 99), (615, 200, 1, 102), (621, 450, 1, 104.5)]
        for q in range(1, 500):
            for k in range(4):
                seq, left = split(levels[:k], q, 3 - k)
                self.assertEqual(sum(n for t, z, n, p in seq) + left, q)
                self.assertEqual(left, q - (q * k) // 3)
        with self.assertRaises(ValueError):
            split(levels, 10, 1)

    def test_costs_and_cash(self):
        a = fill([], 3, {})
        self.assertEqual(a["state"], READY)
        self.assertAlmostEqual(a["pnl"], -359 * 100 * 0.002)
        self.assertAlmostEqual(a["net"], -71.8 / 36000)
        self.assertEqual(a["closing_lots"], 359)
        self.assertEqual(fill([], 3, {}, budget=20)["state"], "UNKNOWN")

    def test_hktm_no_fictional_fill(self):
        trade = {
            "events": [(649, -1, 1, 12.92), (865, 200, 1, 13.3212)],
            "remaining": 1,
        }
        b = dict(quote(), ao=13.06, o=13.06, cc=13.06, c=13.06)
        a = order_result(
            5000, 13.06, 13.06, trade, b, {649: 81, 650: 999999, 865: 33355}, 1080
        )
        self.assertIsNone(a["net"])
        self.assertIsNone(a["pnl"])
        self.assertEqual(a["state"], "INSUFFICIENT")
        self.assertEqual(a["intraday"][0]["short"], 46)
        self.assertGreater(a["model_pnl"], 0)

    def test_minute_aggregated(self):
        ev = [(610, -1, 1, 99), (610, -2, 2, 98)]
        short = fill(ev, 0, {610: 358})
        self.assertEqual(short["intraday"][0]["required"], 359)
        self.assertEqual(short["state"], "INSUFFICIENT")
        self.assertEqual(fill(ev, 0, {610: 359})["state"], READY)
        self.assertIsNone(fill(ev, 0, {610: 3589}, participation=10)["pnl"])
        self.assertEqual(fill(ev, 0, {610: 3590}, participation=10)["state"], READY)
        with self.assertRaises(ValueError):
            fill(ev, 0, {610: 400}, participation=0)

    def test_uncertain_and_zero(self):
        ev = [(610, 200, 1, 102)]
        for v in [None, True, -1]:
            a = fill(ev, 2, {610: v})
            self.assertEqual(a["state"], "UNKNOWN")
        self.assertEqual(fill(ev, 2, {610: 0})["state"], "INSUFFICIENT")
        for t in (595, 1080):
            self.assertEqual(fill([(t, 200, 1, 102)], 2, {t: 999})["state"], "UNKNOWN")
        self.assertEqual(fill(ev, 2, {610: 900}, budget=250)["state"], "UNKNOWN")

    def test_auctions(self):
        ev = [(610, 200, 1, 102)]
        self.assertEqual(
            fill(ev, 2, {610: 120}, official=dict(quote(), cv=239))["state"],
            "INSUFFICIENT",
        )
        self.assertEqual(
            fill(ev, 2, {610: 120}, official=dict(quote(), cv=240))["state"], READY
        )
        self.assertIsNone(fill(ev, 2, {610: 120}, official=dict(quote(), bid=0))["pnl"])
        self.assertIsNone(
            fill(ev, 2, {610: 120}, official=dict(quote(), av=358))["net"]
        )
        self.assertIsNone(
            fill(ev, 2, {610: 120}, official=dict(quote(), cv=None))["net"]
        )

    def test_tie_uncertainty(self):
        bars = [
            [595, 100, 100, 100, 100, 1],
            [622, 100, 107, 98, 100, 10000],
            [1079, 100, 100, 100, 100, 200],
        ]
        tape, row, b = synthetic(bars)
        row.update(rank=1, symbol="A")
        info = examine(tape, row, b, None, bars)
        a = replay_orders(tape, row, b, None, info, bars)
        self.assertIn("INTRABAR_ORDER", a["arms"]["standard"]["reasons"])
        self.assertIsNone(a["arms"]["standard"]["net"])
        self.assertEqual(a["arms"]["tp_only"]["state"], READY)
        self.assertEqual(a["arms"]["atr"]["state"], "UNKNOWN")
        changed = deepcopy(bars)
        changed[1][-1] += 1
        with self.assertRaises(ValueError):
            replay_orders(tape, row, b, None, info, changed)

    def test_ambiguity_does_not_change_replay(self):
        trace = []
        path = [[595, 100, 100, 100, 100], [612, 100, 105, 98, 101]]
        z = replay(path, 100, 100, "standard", ambiguities=trace)
        self.assertEqual(z, replay(path, 100, 100, "standard"))
        self.assertEqual(trace, [612])

    def test_unknown_is_not_cash(self):
        for v in [
            slot("A", 36000, "MISSING"),
            slot("A", 36000, "UNVERIFIED"),
            dict(slot("A", 36000), limits=["NO_WINDOW"]),
            dict(slot("A", 36000), limits=["UNKNOWN_SECTOR"]),
        ]:
            self.assertIsNone(settle({"rows": [v], "cash": 100000}, {})["net"])
        for k in ("CAPACITY", "CASH", "BLOCKED"):
            self.assertEqual(
                settle({"rows": [slot("A", 36000, k)], "cash": 100000}, {})["net"], 0
            )

    def test_unused_budget_split(self):
        rows = [slot("A", 36000, "MISSING"), slot("B", 28000, "CAPACITY")]
        plan = {"rows": rows, "cash": 100000}
        self.assertEqual(cash_parts(plan), {"cash": 64000, "unknown_budget": 36000})
        self.assertEqual(settle(plan, {})["cash"], 64000)
        self.assertIsNone(settle(plan, {})["net"])
        self.assertEqual(plan["cash"], 100000)
        with self.assertRaises(ValueError):
            cash_parts(dict(plan, cash=35999))

    def test_risk_ref_and_funded(self):
        b, q = sample()
        b[D]["plans"]["weighted"] = {
            "rows": [slot("A", 36000), slot("B", 5000), slot("C", 20000, "CAPACITY")]
        }
        q[D]["A"]["capacity"] = 110
        q[D]["B"]["capacity"] = 55
        z = score(b, q, {}, ASOF)
        p = z["budget_risk"]["weighted"]
        self.assertEqual(z["loss"]["events"], 1)
        self.assertEqual(
            (p["funded"], p["unusable"], p["loss"]["n"], p["loss"]["events"]),
            (2, 1, 1, 0),
        )
        self.assertAlmostEqual(p["loss_brier_daily"], 0.03**2)
        self.assertIsNone(p["loss"]["auc"])
        self.assertEqual(z["budget_risk"]["calibrated"]["loss"]["n"], 0)

    def test_pending_risk_cannot_leak(self):
        b, q = sample()
        b[D]["plans"]["weighted"] = {"rows": [slot("A", 36000)]}
        r = score(b, q, {}, close_time(T))["budget_risk"]["weighted"]
        self.assertEqual((r["pending"], r["days"]), (1, 0))
        self.assertIsNone(r["loss"]["brier"])
        self.assertIsNone(r["loss_brier_daily"])
        b[D]["plans"]["weighted"]["rows"].append(slot("A", 20000))
        with self.assertRaises(ValueError):
            score(b, q, {}, ASOF)

    def test_closed_risk_quality(self):
        b, q = sample()
        b[D]["plans"]["weighted"] = {
            "rows": [slot("A", 36000), slot("B", 28000), slot("D", 11000, "MISSING")]
        }
        r = score(b, q, {}, ASOF)["budget_risk"]["weighted"]
        self.assertEqual(
            (r["missing_input"], r["loss"]["n"], r["ambiguous_stop"]), (1, 2, 1)
        )
        self.assertEqual(r["loss"]["auc"], 1)
        self.assertEqual(r["stop_touch"]["n"], 1)
        self.assertAlmostEqual(r["loss_brier_daily"], ((1 - 0.21) ** 2 + 0.03**2) / 2)

    def test_price_skips_stay_separate_from_lots(self):
        z = liquidity(None)[D]["base"]
        t = read(ROOT / "technical_v1" / f"picks-{D}.json.gz")
        prev = {
            "day": D,
            "issued": close_time(D),
            "at": close_time(D),
            "target": T,
            "technical": digest(t),
            "plans": {"birlesik5": z},
            "atr": dict.fromkeys(t["picks"], 0.04),
        }
        book = {D: prev}
        a = opportunity(ROOT, book, T, ASOF)
        with patch(
            "shadow_follow.coverage.verify_day",
            return_value=dict(verify_day(ROOT, T), series="NEW"),
        ):
            checks = closing_check(ROOT, T, close_time(T), book)
        u = comparison(a, checks)
        self.assertEqual(u["price_reference"]["measurable_skips"], 2)
        self.assertAlmostEqual(
            sum(v["pnl"] for v in u["integer_price_only"]), 1686.7754592
        )
        self.assertEqual(u["measurable_skips"], 0)
        self.assertIsNone(u["skipped_gains"])
        self.assertIsNone(u["atr_mean_edge"])
        self.assertIsNone(u["volume_screened"]["cash"]["5"]["net"])
        self.assertEqual(u["volume_screened"]["cash"]["0"]["net"], 0)
        self.assertEqual(compact_check(checks)["volume_screened"]["common"], 0)
        self.assertEqual(
            compact_check(checks)["volume_screened"]["counts"]["standard"]["UNKNOWN"], 4
        )
        self.assertTrue(
            all(
                r["order"]["lots"] * dec(q["entry"]) * BUY <= r["budget"]
                for r, q in zip(
                    checks["rows"], verify_day(ROOT, T)["rows"], strict=True
                )
            )
        )
        with self.assertRaises(ValueError):
            screened_plans(checks["rows"], dict(z, rows=list(reversed(z["rows"]))))

    def test_valid_confirmation(self):
        def filled(s, a, v):
            return {
                "symbol": s,
                "order": {
                    "symbol": s,
                    "rank": a,
                    "budget": 36000 if a == 1 else 28000,
                    "arms": {
                        k: {"state": READY, "pnl": v, "net": v / 100000}
                        for k in ("standard", "atr", "tp_only")
                    },
                },
                "conditions": {"state": "NO_FLAG"},
            }

        plan = {
            "rows": [
                dict(slot("A", 36000, "CAPACITY"), rank=1),
                dict(slot("B", 28000), rank=2),
            ]
        }
        rows = [filled("A", 1, 50), filled("B", 2, 60)]
        z = screened_plans(rows, plan)
        self.assertEqual(z["skipped_gains"], 50)
        self.assertEqual(z["avoided_losses"], 0)
        self.assertEqual(z["atr_pairs"], 1)
        self.assertAlmostEqual(z["cash"]["5"]["net"], 0.0006)
        self.assertEqual(z["cash"]["1"]["net"], 0)
        rows[1]["order"]["arms"]["atr"]["state"] = "UNKNOWN"
        self.assertEqual(screened_plans(rows, plan)["atr_pairs"], 0)
