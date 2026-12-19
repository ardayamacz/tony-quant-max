"""XTONY QUANT MAX V9.8.2 — P1: Canonical 64-char SHA-256 Experiment Registry & Migration Audit.

Audits all 3,355 rows in `data/v981_experiment_registry.sqlite`, computing a canonical
64-char SHA-256 identity derived STRICTLY from immutable experiment inputs
(family, target, params/config, dataset/window spec) — EXCLUDING batch_id, row_idx,
runtime, timestamp, and output metrics!
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)

METRIC_KEYS = {
    "ret_pct", "mdd_pct", "sharpe", "sharpe_rf0", "sharpe_ppf", "calmar",
    "val_auc", "oos_auc", "oos_pr_auc", "oos_lift", "val_ic", "oos_ic",
    "top5_daily_net_pct", "turnover_ann_pct", "runtime", "elapsed_s",
    "timestamp", "batch_id", "row_idx", "item_hash", "created_at",
    "final_nav_tl", "total_costs_tl", "total_tax_tl", "win_rate",
}


def canonical_experiment_hash(payload: dict) -> str:
    """Computes canonical 64-char SHA-256 from immutable experiment input keys ONLY."""
    clean = {}
    for k in sorted(payload.keys()):
        if k.lower() in METRIC_KEYS:
            continue
        clean[k] = payload[k]
    canon = json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def main() -> None:
    src_db = DATA_DIR / "v981_experiment_registry.sqlite"
    dst_db = DATA_DIR / "v982_canonical_registry.sqlite"
    if dst_db.exists():
        dst_db.unlink()

    con = sqlite3.connect(src_db)
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    child_tbl = "experiment_items" if "experiment_items" in tables else tables[-1]
    cols = [r[1] for r in con.execute(f"PRAGMA table_info({child_tbl})").fetchall()]
    rows = con.execute(f"SELECT * FROM {child_tbl}").fetchall()
    con.close()

    dst = sqlite3.connect(dst_db)
    dst.execute(
        """CREATE TABLE canonical_experiments (
            canonical_sha256 TEXT NOT NULL,
            source_table TEXT NOT NULL,
            legacy_hash TEXT,
            batch_id TEXT,
            immutable_inputs_json TEXT NOT NULL,
            is_duplicate INTEGER NOT NULL,
            migrated_at_utc TEXT NOT NULL
        )"""
    )
    dst.execute("CREATE INDEX idx_canon_sha ON canonical_experiments(canonical_sha256)")

    ts_utc = datetime.now(timezone.utc).isoformat()
    seen: set[str] = set()
    n_dup = 0
    legacy_hash_lens: set[int] = set()
    to_insert = []

    for r in rows:
        rec = dict(zip(cols, r))
        legacy_h = str(rec.get("item_hash", rec.get("hash", "")))
        if legacy_h:
            legacy_hash_lens.add(len(legacy_h))
        # Parse nested JSON payload if present
        inputs: dict = {}
        for k in ("config_json", "params_json", "payload_json", "config", "params", "experiment_name", "name", "family", "target", "strategy"):
            v = rec.get(k)
            if v is None:
                continue
            if isinstance(v, str) and v.strip().startswith("{"):
                try:
                    inputs.update(json.loads(v))
                    continue
                except json.JSONDecodeError:
                    pass
            inputs[k] = v
        if not inputs:
            inputs = {k: v for k, v in rec.items() if k.lower() not in METRIC_KEYS}

        csha = canonical_experiment_hash(inputs)
        is_dup = 1 if csha in seen else 0
        if is_dup:
            n_dup += 1
        else:
            seen.add(csha)
        to_insert.append((
            csha,
            child_tbl,
            legacy_h,
            str(rec.get("batch_id", "")),
            json.dumps(inputs, sort_keys=True, ensure_ascii=False),
            is_dup,
            ts_utc,
        ))

    dst.executemany("INSERT INTO canonical_experiments VALUES (?,?,?,?,?,?,?)", to_insert)
    dst.commit()
    dst.close()

    audit = {
        "generated_at_utc": ts_utc,
        "source_db": "data/v981_experiment_registry.sqlite",
        "source_table": child_tbl,
        "source_columns": cols,
        "total_legacy_rows": len(rows),
        "legacy_hash_lengths": sorted(legacy_hash_lens),
        "canonical_unique_experiments": len(seen),
        "canonical_duplicates_detected": n_dup,
        "canonical_hash_len": 64,
        "excluded_non_input_keys": sorted(METRIC_KEYS),
    }
    (OUT_DIR / "v982_canonical_registry_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        f"Canonical registry audit: {len(rows)} legacy rows -> "
        f"{len(seen)} unique (64-char SHA-256), {n_dup} duplicates detected."
    )


if __name__ == "__main__":
    main()
