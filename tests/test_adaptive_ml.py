"""Never use fixtures as performance evidence. Full CPU checks run in the ML workflow."""

from collections import Counter
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from adaptive_ml import AREA, engine, models
from adaptive_ml.inputs import COLUMNS, CORE, frame, lag_features, training
from adaptive_ml.report import aggregate, basket, compare
from feedback_research import vector
from feedback_store import digest, read, window
from market_rules import net_return

ROOT = Path(__file__).resolve().parents[1] / "output/xtony"
DAY = "2026-12-31"
NOW = DAY + "T17:10:01+00:00"
CPU = all(find_spec(name) for name in ("lightgbm", "xgboost"))


def artificial(size=102):
    """Deterministic synthetic panel with session-clustered outcomes, not financial evidence."""
    days = window("2026-01-02", size + 1)
    rows = []
    rng = np.random.default_rng(381)
    for i, d in enumerate(days[:-1]):
        for j in range(16):
            z = rng.normal(size=len(COLUMNS))
            excess = 0.01 * (z[0] + rng.normal())
            f = {
                "daily_return": 0.01 * z[0],
                "daily_excess": 0.02 * z[1],
                "relative_20": 0.05 * z[2],
                "down_hit_rate": 0.5 + 0.1 * z[3],
                "down_excess": 0.01 * z[4],
                "volume_ratio": np.exp(z[5]),
            }
            name = f"T{j:02}.IS"
            r = {
                "symbol": name,
                "day": d,
                "cutoff": d + "T17:00:00Z",
                "features": f,
                "market": 0.01 * (-1) ** i,
                "id": f"{d}/{name}",
                "selected": j < 3,
                "failed": [],
                "outcomes": {
                    1: {
                        "hit": bool(excess > 0),
                        "excess": float(excess),
                        "net": float(excess),
                        "available": days[i + 1] + "T17:02:00Z",
                    }
                },
            }
            r["x"] = vector(r) + z[len(CORE) :].tolist()
            rows.append(r)
    return rows


class Sources(TestCase):
    def test_actual_frozen_cutoff_and_archived_exclusion(self):
        rows, counts = training(ROOT, DAY, NOW, {})
        self.assertEqual(Counter(r["day"] for r in rows), {"2026-12-29": 331, "2026-12-30": 338})
        self.assertEqual(sum(r["selected"] for r in rows), 2)
        self.assertEqual(counts["PENDING"], 575)
        self.assertEqual(counts["CAPACITY"], 240)
        self.assertTrue(all(r["outcomes"][1]["status"] == "PROXY" for r in rows))
        # The later batch is unavailable at equality.
        cut = max(r["outcomes"][1]["available"] for r in rows)
        self.assertEqual(len(training(ROOT, DAY, cut, {})[0]), 331)

    def test_no_future_metrics_in_features(self):
        self.assertFalse(
            set(COLUMNS) & {"hit", "net", "error", "mae", "mfe", "cross_rank", "available", "capacity"}
        )
        x = {"daily_return": 0.1, "market": 0.01}
        self.assertFalse(lag_features(x, [None, x, x, x, x]))
        self.assertAlmostEqual(lag_features(x, [x, x])["excess3"], 1.1**3 - 1.01**3)
        data, eligible = frame(ROOT, DAY, NOW)
        self.assertEqual(len(data["features"]), 391)
        self.assertEqual(len(eligible), 198)
        self.assertTrue(all(r["x"][COLUMNS.index("auction_matches20")] >= 18 for r in eligible))
        self.assertNotIn("DMRGD.IS", data["eligible"])
        self.assertTrue(any(r["failed"] for r in eligible))
        self.assertTrue(all("outcomes" not in r for r in eligible))
        self.assertEqual(
            data["references"]["BIRLESIK-1"], read(ROOT / "technical_v1" / f"picks-{DAY}.json.gz")["picks"]
        )

    def test_first_close_and_idempotence_in_an_isolated_directory(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for p in ("feedback_v1", "technical_v1", "research_v1", "decision_watch.json", "feedback.json"):
                (root / p).symlink_to(ROOT / p)
            # Resolve the latest envelope separately so the fixed historical test stays reproducible.
            p = read(ROOT / "feedback_v1" / f"prediction-{DAY}.json.gz")
            with (
                patch("adaptive_ml.engine.latest", return_value=(p, {"issues": []}, digest(p))),
                patch("adaptive_ml.engine.utc", return_value=NOW),
                patch("adaptive_ml.engine.weekly") as fit,
            ):
                self.assertIsNone(engine.review(root, publish=True, run="unrelated"))
                self.assertIsNone(engine.review(root, "2027-01-01T12:00:00Z", publish=True))
                self.assertFalse((root / AREA).exists())
                record = engine.review(root, publish=True, run=p["run"])
                engine.save(root, record)
                self.assertEqual(engine.verify(root), record)
                self.assertEqual(record["picks"], {})
                self.assertEqual(record["history"]["days"], 2)
                path = root / AREA / f"day-{DAY}.json.gz"
                original = path.read_bytes()
                self.assertEqual(engine.review(root, publish=True), record)
                self.assertEqual(original, path.read_bytes())
                fit.assert_not_called()
                path.write_bytes(b"invalid")
                with self.assertRaises((ValueError, OSError)):
                    engine.verify(root)

    def test_blocked_and_unobserved_slots_cannot_be_replaced(self):
        q = {
            "status": "PROXY",
            "open": 100,
            "close": 102,
            "net": net_return(100, 102),
            "capacity": 100,
            "bm": 0.01,
        }
        a = basket(["A", "B"], 1, {"B": q}, set())
        self.assertEqual(a["state"], "PENDING")
        self.assertIsNone(a["net"])
        short = basket(["A"], 3, {"A": q}, set())
        self.assertEqual(short["state"], "PARTIAL")
        for status in ("GROSS_SETTLEMENT", "LOCKED", "INVALID_PATH", "MISSING"):
            self.assertIsNone(basket(["A"], 1, {"A": {"status": status}}, set())["net"])
        for block in (None, {"A"}):
            b = basket(["A"], 1, {"A": q}, block)
            self.assertIsNone(b["net"])
            self.assertAlmostEqual(b["price"], q["net"])
        self.assertEqual(basket(["A"], 1, {"A": dict(q, capacity=98)}, set())["codes"], ["CAPACITY"])
        self.assertAlmostEqual(
            basket(["A"], 1, {"A": q}, set())["net"], 99 * (102 * 0.999 - 100 * 1.001) / 10000
        )
        self.assertIsNone(aggregate([], 1)["net"])

    def test_paired_horizons_and_monthly_buckets(self):
        # Fixture portfolios deliberately use observable rows to exercise accounting only.
        d = "2026-12-30"
        rows, _ = training(ROOT, DAY, NOW, {})
        blocked = read(ROOT / "technical_v1" / f"picks-{d}.json.gz")["measures"]["blocked"]
        pool = [r["symbol"] for r in rows if r["day"] == d and r["symbol"] not in blocked]
        fake = {
            d: {
                "day": d,
                "target": DAY,
                "recorded": d + "T18:00:00Z",
                "references": {"BASE-3": pool[:3], "BIRLESIK-1": pool[:5]},
                "picks": {"Test": [{"symbol": s} for s in pool[5:10]]},
            }
        }
        report = compare(ROOT, fake, DAY, NOW)
        self.assertEqual(len(report["summary"]), 12)
        self.assertEqual(len(report["monthly"]), 2)
        for result in report["summary"]:
            self.assertEqual(result["n"], int(result["h"] == 1))
        self.assertTrue(all(x["month"] == "2026-12" for x in report["monthly"]))
        fake[d]["recorded"] = NOW
        with self.assertRaisesRegex(ValueError, "late ML outcome"):
            compare(ROOT, fake, DAY, NOW)

    def test_gap_and_leakage_rejected_before_fitting(self):
        data = artificial()
        self.assertIsNone(models.weekly(data[:-16], NOW, None))
        late = deepcopy(data)
        late[0]["outcomes"][1]["available"] = NOW
        with self.assertRaisesRegex(ValueError, "future label"):
            models.weekly(data, NOW, lambda _: late)
        with self.assertRaisesRegex(ValueError, "noncontiguous"):
            models.relevance([data[0], data[-1], data[1]])
        self.assertIsNone(models.weekly(data, NOW, lambda _: []))


@skipUnless(CPU, "CPU learners run in the separate Adaptive ML job")
class CpuModels(TestCase):
    def test_walk_forward_both_primary_learners_and_restore(self):
        data = artificial()
        cuts = []

        def history(cut):
            cuts.append(cut)
            return [r for r in data if r["outcomes"][1]["available"] < cut]

        result = models.weekly(data, NOW, history)
        self.assertEqual(len(cuts), 2)
        self.assertLess(cuts[0], cuts[1])
        self.assertEqual([len(x) for x in result["audit"]["split"].values()], [60, 20, 20])
        self.assertEqual(result["audit"]["validation"]["days"], 20)
        self.assertEqual(result["audit"]["oos"]["days"], 20)
        self.assertFalse(result["promoted"])
        bundle = result["bundle"]
        self.assertEqual(bundle["models"], list(models.PRIMARY))
        pool = data[-16:]
        a = models.choose(bundle, pool)
        for picks in a.values():
            self.assertEqual(len(picks), 5)
            self.assertTrue(all(len(p["drivers"]) == 3 for p in picks))
        from feedback_store import freeze

        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "model.json.gz"
            freeze(f, bundle)
            altered = [dict(r, outcomes={}) for r in reversed(pool)]
            self.assertEqual(a, models.choose(read(f), altered))
        self.assertEqual(models.choose(bundle, []), {m: [] for m in models.PRIMARY})

    def test_secondary_cpu_models_and_daily_ties(self):
        data = artificial(62)
        bundle = models.fit(data, extended=True)
        self.assertEqual(bundle["models"], [*models.PRIMARY, *models.EXTRA])
        group = data[-16:]
        tied = [dict(group[0], symbol=r["symbol"], id=r["id"]) for r in reversed(group)]
        for picks in models.choose(bundle, tied).values():
            self.assertEqual([x["symbol"] for x in picks], [x["symbol"] for x in group[:5]])
        with self.assertRaises(ValueError):
            models.choose(bundle, [data[0], data[-1]])
        with self.assertRaises(ValueError):
            models.choose(bundle, [data[0], data[0]])

    def test_isolated_full_cycle_forecast_replay_no_duplicate_training(self):
        # Simulate a ready history in a scratch directory. No real ledger writes.
        data = artificial()
        p = read(ROOT / "feedback_v1" / f"prediction-{DAY}.json.gz")

        def sample(_root, _day, at, _book):
            return [r for r in data if r["outcomes"][1]["available"] < at], {}

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("feedback_v1", "technical_v1"):
                (root / name).symlink_to(ROOT / name)
            with (
                patch("adaptive_ml.engine.latest", return_value=(p, {"issues": []}, digest(p))),
                patch("adaptive_ml.engine.utc", return_value=NOW),
                patch("adaptive_ml.engine.training", side_effect=sample),
            ):
                result = engine.review(root, publish=True)
                engine.save(root, result)
                self.assertEqual(result["status"], "SHADOW")
                self.assertEqual([len(v) for v in result["picks"].values()], [5, 5])
                self.assertTrue(all(x["n"] == 0 for x in result["comparison"]["summary"]))
                self.assertEqual(engine.verify(root), result)
                with patch("adaptive_ml.engine.weekly", side_effect=AssertionError("duplicate fit")):
                    self.assertEqual(engine.review(root, publish=True), result)
                self.assertEqual(len(list((root / AREA).glob("week-*.json.gz"))), 1)
                self.assertEqual(len(list((root / AREA).glob("day-*.json.gz"))), 1)
