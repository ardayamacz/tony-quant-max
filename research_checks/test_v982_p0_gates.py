"""XTONY QUANT MAX V9.8.2 — P0/P1 Remediation, Behavioral & Mutation Tests."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

import run_daily_forward as rdf
from v982_canonical_registry import canonical_experiment_hash
from v982_execution_engine import (
    ExecutionConfig,
    compute_uncipped_ppf_daily,
    independent_verify_orders_replay,
    run_integrated_execution,
)
from v982_prediction_api import predict_universe

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "output" / "xtony"
DATA_DIR = ROOT / "data"
FROZEN_DIR = ROOT / "models" / "v982_frozen"


def _simple_panel(T: int = 8, N: int = 3, base_px: float = 100.0):
    O = np.full((T, N), base_px, dtype=np.float64)
    H = np.full((T, N), base_px * 1.01, dtype=np.float64)
    L = np.full((T, N), base_px * 0.99, dtype=np.float64)
    C = np.full((T, N), base_px, dtype=np.float64)
    V = np.full((T, N), 1e8, dtype=np.float64)
    return O, H, L, C, V


class TestV982P0Gates(unittest.TestCase):
    def test_01_p01_outcome_free_prediction_api_and_mutation_proof(self) -> None:
        proof = json.loads((OUT_DIR / "v982_p01_mutation_proof.json").read_text(encoding="utf-8"))
        self.assertFalse(proof["accepts_labels_or_outcomes"])
        mp = proof["mutation_proof"]
        self.assertTrue(mp["passed"])
        self.assertEqual(mp["prediction_count_diff"], 0)
        self.assertEqual(mp["max_rank_diff"], 0.0)
        self.assertEqual(mp["topk_diff_days"], 0)

        # Direct unit check: predict_universe accepts only features & indices
        rng = np.random.default_rng(7)
        X = rng.normal(size=(20, 4))
        y = (X[:, 0] > 0).astype(int)
        clf = LogisticRegression().fit(X, y)
        t_idx = np.repeat(np.arange(4), 5)
        s_idx = np.tile(np.arange(5), 4)
        pf = predict_universe(clf, X, t_idx, s_idx, "2026-12-19T00:00:00Z", is_classifier=True)
        self.assertEqual(pf.prediction_count, 20)
        self.assertEqual(len(pf.score), 20)

    def test_02_p02_ppf_negative_returns_not_clipped(self) -> None:
        rf = np.array([0.001, -0.002, 0.0, 0.0015])
        ppf = compute_uncipped_ppf_daily(rf, fee_ann=0.0150)
        self.assertLess(ppf[1], -0.002)
        # Controlled mutation check: clipping to 0.0 would break negative return propagation
        clipped = np.maximum(ppf, 0.0)
        self.assertNotAlmostEqual(float(clipped[1]), float(ppf[1]), places=6)

    def test_03_p02_limit_down_blocks_riskoff_sell(self) -> None:
        O, H, L, C, V = _simple_panel(T=6, N=2, base_px=100.0)
        # Day 2 locked at floor (-10%, H==L==O)
        O[2, 0] = H[2, 0] = L[2, 0] = C[2, 0] = 90.0
        sig = np.array([[10.0, 1.0]] * 6)
        tw = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])  # risk-off triggered on day 2
        ppf = np.zeros(6)
        cfg = ExecutionConfig(top_k=1, rebal_step=1, n_tranches=1, limit_pct=0.095, use_ppf_sleeve=True)
        res = run_integrated_execution(sig, O, H, L, C, V, tw, ppf, 0, 5, cfg)
        self.assertGreaterEqual(res["blocked_sells"], 1)
        self.assertGreaterEqual(res["deferred_riskoff_sells"], 1)

    def test_04_p02_limit_up_blocks_buy(self) -> None:
        O, H, L, C, V = _simple_panel(T=5, N=2, base_px=100.0)
        O[1, 0] = H[1, 0] = L[1, 0] = C[1, 0] = 110.0  # locked at ceiling
        sig = np.array([[10.0, np.nan]] * 5)
        tw = np.ones(5)
        ppf = np.zeros(5)
        cfg = ExecutionConfig(top_k=1, rebal_step=1, n_tranches=1, limit_pct=0.095, use_ppf_sleeve=False)
        res = run_integrated_execution(sig, O, H, L, C, V, tw, ppf, 0, 4, cfg)
        self.assertGreaterEqual(res["blocked_buys"], 1)

    def test_05_p02_partial_fill_on_low_liquidity(self) -> None:
        O, H, L, C, V = _simple_panel(T=5, N=1, base_px=100.0)
        V[:, 0] = 50_000.0  # 10% participation cap = 5,000 TL << 100,000 TL capital
        sig = np.ones((5, 1))
        tw = np.ones(5)
        ppf = np.zeros(5)
        cfg = ExecutionConfig(initial_capital=100_000.0, top_k=1, rebal_step=1, n_tranches=1, max_part_rate=0.10, use_ppf_sleeve=False)
        res = run_integrated_execution(sig, O, H, L, C, V, tw, ppf, 0, 4, cfg)
        self.assertGreaterEqual(res["partial_fills"], 1)

    def test_06_p02_negative_ppf_zero_tax_and_conservation(self) -> None:
        O, H, L, C, V = _simple_panel(T=6, N=1, base_px=100.0)
        sig = np.full((6, 1), np.nan)
        tw = np.zeros(6)  # 100% PPF
        ppf = np.array([0.0, -0.005, -0.005, -0.005, 0.0, 0.0])
        cfg = ExecutionConfig(initial_capital=100_000.0, top_k=1, rebal_step=1, n_tranches=1, use_ppf_sleeve=True, ppf_stopaj_rate=0.175)
        res = run_integrated_execution(sig, O, H, L, C, V, tw, ppf, 0, 5, cfg)
        self.assertEqual(res["total_tax_tl"], 0.0)
        self.assertLess(res["final_nav_tl"], 100_000.0)

    def test_07_p02_independent_replay_check_real_data(self) -> None:
        rc = json.loads((OUT_DIR / "v982_ref_ledger_check.json").read_text(encoding="utf-8"))
        self.assertTrue(rc["passed"])
        self.assertLess(rc["abs_diff_tl"], 1.0)

    def test_08_p03_missing_feature_preserves_held_position_and_hysteresis(self) -> None:
        O, H, L, C, V = _simple_panel(T=6, N=3, base_px=100.0)
        # Stock 0 bought on day 0, then signal becomes NaN on day 1..5 -> must NOT silently drop
        sig = np.array([
            [10.0, 1.0, 0.0],
            [np.nan, 2.0, 1.0],
            [np.nan, 2.1, 1.0],
            [np.nan, 2.2, 1.0],
            [np.nan, 2.3, 1.0],
            [np.nan, 2.4, 1.0],
        ])
        tw = np.ones(6)
        ppf = np.zeros(6)
        cfg = ExecutionConfig(top_k=1, rebal_step=1, n_tranches=1, min_replacement_adv_rank=0.90, use_ppf_sleeve=False)
        res = run_integrated_execution(sig, O, H, L, C, V, tw, ppf, 0, 5, cfg)
        self.assertEqual(res["blocked_sells"], 0)
        self.assertEqual(res["n_orders"], 1)  # incumbent preserved, never silently sold on NaN
        # Now verify hysteresis blocks weak swap when incumbent has finite score
        sig2 = np.array([
            [10.0, 9.0, 1.0, 0.0],
            [9.0, 9.5, 1.0, 0.0],
            [9.0, 9.5, 1.0, 0.0],
            [9.0, 9.5, 1.0, 0.0],
        ])
        O2, H2, L2, C2, V2 = _simple_panel(T=4, N=4, base_px=100.0)
        cfg2 = ExecutionConfig(top_k=1, rebal_step=1, n_tranches=1, min_replacement_adv_rank=0.90, use_ppf_sleeve=False)
        res2 = run_integrated_execution(sig2, O2, H2, L2, C2, V2, np.ones(4), np.zeros(4), 0, 3, cfg2)
        self.assertGreaterEqual(res2["swaps_blocked_hyst"], 1)

    def test_09_p04_frozen_artifacts_and_tamper_detection(self) -> None:
        manifest = rdf.verify_frozen_manifest(FROZEN_DIR / "manifest.json")
        self.assertEqual(manifest["champion_promoted"], 0)
        self.assertGreaterEqual(manifest["frozen_artifacts_count"], 7)
        self.assertEqual(manifest["legacy_v979_registry_audit"]["total_records"], 12)
        self.assertEqual(manifest["legacy_v979_registry_audit"]["registry_only_count"], 12)
        for ent in manifest["artifacts"]:
            self.assertEqual(len(ent["sha256_64"]), 64)

        # Controlled mutation check: tampered hash MUST fail hard
        with tempfile.TemporaryDirectory() as td:
            bad = json.loads(json.dumps(manifest))
            bad["artifacts"][0]["sha256_64"] = "0" * 64
            mp = Path(td) / "manifest.json"
            mp.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                rdf.verify_frozen_manifest(mp)

    def test_10_p05_forward_db_schema_and_record_separation(self) -> None:
        db = DATA_DIR / "v982_forward_pipeline.sqlite"
        self.assertTrue(db.exists())
        con = sqlite3.connect(db)
        rows = con.execute("SELECT DISTINCT record_type, settlement_status FROM forward_predictions").fetchall()
        cnt = con.execute("SELECT COUNT(*) FROM forward_predictions").fetchone()[0]
        con.close()
        self.assertGreater(cnt, 0)
        for rtype, sstat in rows:
            self.assertIn(rtype, ("TRUE_FORWARD_PRE_OPEN", "BACKFILLED_HISTORICAL", "SYNTHETIC_TEST"))
            self.assertIn(sstat, ("PENDING_OUTCOME", "SETTLED"))

    def test_11_p1_canonical_hash_stability_and_sensitivity(self) -> None:
        a = {"family": "ET", "max_depth": 8, "batch_id": "B1", "row_idx": 1, "ret_pct": 12.3, "runtime": 1.1}
        b = {"family": "ET", "max_depth": 8, "batch_id": "B9", "row_idx": 99, "ret_pct": 99.9, "runtime": 4.5}
        c = {"family": "ET", "max_depth": 9, "batch_id": "B1", "row_idx": 1, "ret_pct": 12.3, "runtime": 1.1}
        ha, hb, hc = canonical_experiment_hash(a), canonical_experiment_hash(b), canonical_experiment_hash(c)
        self.assertEqual(len(ha), 64)
        self.assertEqual(ha, hb)
        self.assertNotEqual(ha, hc)

        audit = json.loads((OUT_DIR / "v982_canonical_registry_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(audit["total_legacy_rows"], 3355)
        self.assertEqual(audit["canonical_hash_len"], 64)

    def test_12_immutable_manifest_preserved(self) -> None:
        mp = DATA_DIR / "v970_immutable_task_manifest.json"
        h = hashlib.sha256(mp.read_bytes()).hexdigest()
        self.assertEqual(h, "c0582ca2865ad63968e223956aba6e6eecd0291c6aebab8cad973deec079c3a4")


if __name__ == "__main__":
    unittest.main()
