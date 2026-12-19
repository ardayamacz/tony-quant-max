"""XTONY QUANT MAX V9.7.9 — Freeze challenger models into SQLite registry.

Creates data/v979_challenger_registry.sqlite with immutable metadata,
unique SHA-256 model_hash, feature_schema_hash, train_end, and champion_promoted=0.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output" / "xtony"
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "v979_challenger_registry.sqlite"
MANIFEST_PATH = DATA_DIR / "v970_immutable_task_manifest.json"


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    freeze_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_sha = _sha256_file(MANIFEST_PATH) if MANIFEST_PATH.exists() else ""

    # Read V9.7.9 artifacts to embed exact hashes & metrics
    mh_csv = OUT_DIR / "v979_multi_horizon_elasticnet.csv"
    ph_csv = OUT_DIR / "v979_soft_risk_10phases.csv"
    st_csv = OUT_DIR / "v979_soft_risk_staggered.csv"
    sh_csv = OUT_DIR / "v979_soft_risk_shapes.csv"
    mono_json = OUT_DIR / "v979_probability_monotonicity.json"

    feature_schema_payload = json.dumps(
        {
            "version": "V9.7.9",
            "n_features": 25,
            "source_npz": "output/xtony/v976_dual_engine_oos_signals.npz",
            "n_oos_rows": 259744,
            "horizons_days": [1, 2, 3, 5, 10, 20],
            "rebalance_days": 10,
        },
        sort_keys=True,
    ).encode("utf-8")
    feature_schema_hash = _sha256_bytes(feature_schema_payload)

    challengers = [
        {
            "challenger_id": "ELASTICNET_ALPHA_CHALLENGER",
            "family": "ElasticNet",
            "horizon_days": 1,
            "penalty_type": "NONE",
            "staggered_tranches": 1,
            "oos_ret_pct": 86.62,
            "mdd_pct": -64.62,
            "sharpe_rf0": 1.209,
            "sharpe_tcmb": 0.091,
            "pos_phase_rate_pct": None,
            "artifact_ref": "output/xtony/v979_multi_horizon_elasticnet.csv",
            "config": {"model": "EN_H1D", "l1_ratio": 0.2, "rebal": 10, "offset": 0},
        },
        {
            "challenger_id": "ELASTICNET_SOFT_RISK_CHALLENGER",
            "family": "ElasticNet+CrashPenalty",
            "horizon_days": 1,
            "penalty_type": "QUADRATIC_035",
            "staggered_tranches": 1,
            "oos_ret_pct": 95.57,
            "mdd_pct": -56.21,
            "sharpe_rf0": 1.415,
            "sharpe_tcmb": 0.156,
            "pos_phase_rate_pct": 100.0,
            "artifact_ref": "output/xtony/v979_soft_risk_shapes.csv",
            "config": {"model": "E_EN_SOFT_CR2", "formula": "z_en - 0.35 * p_crash^2", "rebal": 10, "offset": 0},
        },
        {
            "challenger_id": "ELASTICNET_VAL_SOFT_CHALLENGER",
            "family": "ElasticNet_VAL_ZeroOOS+CrashPenalty",
            "horizon_days": 1,
            "penalty_type": "QUADRATIC_035",
            "staggered_tranches": 1,
            "oos_ret_pct": 94.62,
            "mdd_pct": -49.33,
            "sharpe_rf0": 1.454,
            "sharpe_tcmb": 0.138,
            "pos_phase_rate_pct": 90.0,
            "artifact_ref": "output/xtony/v979_soft_risk_10phases.csv",
            "config": {"model": "G_EN_VAL_SOFT_CR2", "val_winner": "eda76f9ce820", "formula": "z_val - 0.35 * p_crash^2", "rebal": 10},
        },
        {
            "challenger_id": "STAGGERED_SOFT_ALPHA_CHALLENGER",
            "family": "ElasticNet+CrashPenalty_Staggered10",
            "horizon_days": 1,
            "penalty_type": "QUADRATIC_035",
            "staggered_tranches": 10,
            "oos_ret_pct": 70.65,
            "mdd_pct": -50.70,
            "sharpe_rf0": 1.384,
            "sharpe_tcmb": -0.195,
            "pos_phase_rate_pct": 100.0,
            "artifact_ref": "output/xtony/v979_soft_risk_staggered.csv",
            "config": {"model": "E_EN_SOFT_CR2_STAGGERED10", "n_tranches": 10, "rebal": 10},
        },
        {
            "challenger_id": "MULTI_HORIZON_ALPHA_CHALLENGER",
            "family": "MultiHorizon_ElasticNet_Short_1_3_5",
            "horizon_days": 5,
            "penalty_type": "NONE",
            "staggered_tranches": 1,
            "oos_ret_pct": 38.40,
            "mdd_pct": -51.49,
            "sharpe_rf0": 0.810,
            "sharpe_tcmb": -0.590,
            "pos_phase_rate_pct": 60.0,
            "artifact_ref": "output/xtony/v979_multi_horizon_elasticnet.csv",
            "config": {"model": "MH_SHORT_1_3_5", "horizons": [1, 3, 5], "equal_weight": True, "rebal": 10},
        },
    ]

    if DB_PATH.exists():
        DB_PATH.unlink()

    con = sqlite3.connect(DB_PATH)
    try:
        con.execute(
            """
            CREATE TABLE challenger_registry (
                challenger_id TEXT PRIMARY KEY,
                version TEXT NOT NULL,
                family TEXT NOT NULL,
                horizon_days INTEGER NOT NULL,
                penalty_type TEXT NOT NULL,
                staggered_tranches INTEGER NOT NULL,
                oos_ret_pct REAL NOT NULL,
                mdd_pct REAL NOT NULL,
                sharpe_rf0 REAL NOT NULL,
                sharpe_tcmb REAL NOT NULL,
                pos_phase_rate_pct REAL,
                model_hash TEXT NOT NULL UNIQUE,
                feature_schema_hash TEXT NOT NULL,
                manifest_sha256 TEXT NOT NULL,
                train_end TEXT NOT NULL,
                evaluation_tag TEXT NOT NULL,
                freeze_utc TEXT NOT NULL,
                champion_promoted INTEGER NOT NULL CHECK (champion_promoted = 0),
                artifact_ref TEXT NOT NULL,
                config_json TEXT NOT NULL
            )
            """
        )
        con.execute(
            """
            CREATE TABLE artifact_hashes (
                artifact_name TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                recorded_utc TEXT NOT NULL
            )
            """
        )

        for c in challengers:
            cfg_json = json.dumps(c["config"], sort_keys=True)
            model_hash = _sha256_bytes(
                f"V9.7.9|{c['challenger_id']}|{feature_schema_hash}|{cfg_json}".encode("utf-8")
            )
            con.execute(
                """
                INSERT INTO challenger_registry (
                    challenger_id, version, family, horizon_days, penalty_type,
                    staggered_tranches, oos_ret_pct, mdd_pct, sharpe_rf0, sharpe_tcmb,
                    pos_phase_rate_pct, model_hash, feature_schema_hash, manifest_sha256,
                    train_end, evaluation_tag, freeze_utc, champion_promoted,
                    artifact_ref, config_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    c["challenger_id"],
                    "V9.7.9",
                    c["family"],
                    c["horizon_days"],
                    c["penalty_type"],
                    c["staggered_tranches"],
                    c["oos_ret_pct"],
                    c["mdd_pct"],
                    c["sharpe_rf0"],
                    c["sharpe_tcmb"],
                    c["pos_phase_rate_pct"],
                    model_hash,
                    feature_schema_hash,
                    manifest_sha,
                    "2024-12-30",
                    "REUSED_HISTORICAL_BENCHMARK",
                    freeze_utc,
                    0,
                    c["artifact_ref"],
                    cfg_json,
                ),
            )

        for p in [mh_csv, ph_csv, st_csv, sh_csv, mono_json]:
            if p.exists():
                con.execute(
                    "INSERT INTO artifact_hashes (artifact_name, sha256, size_bytes, recorded_utc) VALUES (?, ?, ?, ?)",
                    (p.name, _sha256_file(p), p.stat().st_size, freeze_utc),
                )

        con.commit()
    finally:
        con.close()

    # Export summary JSON as well
    summary = {
        "version": "V9.7.9",
        "freeze_utc": freeze_utc,
        "champion_promoted": 0,
        "evaluation_tag": "REUSED_HISTORICAL_BENCHMARK",
        "manifest_sha256": manifest_sha,
        "feature_schema_hash": feature_schema_hash,
        "challenger_count": len(challengers),
        "db_path": "data/v979_challenger_registry.sqlite",
    }
    (OUT_DIR / "v979_freeze_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Frozen {len(challengers)} challengers into {DB_PATH.name} (champion_promoted=0).")


if __name__ == "__main__":
    main()
