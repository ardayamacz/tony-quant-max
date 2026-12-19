"""XTONY V9.1 — ExperimentRegistry Statistical Integrity Audit & Non-Destructive Migration.

Fixes the V9.0 P0 inconsistency where 19,574 overlapping naive-t-test strategies were
saved as `STATISTICALLY_SUPPORTED` in `data/experiment_registry.sqlite`.

Preserves full audit history in `status_audit_log`, adds content-hash/version/run tracking,
and enforces strict non-destructive `INSERT OR IGNORE` persistence (never `INSERT OR REPLACE`).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_STATUSES = (
    "SCREENED",
    "PORTFOLIO_BACKTESTED",
    "NESTED_VALIDATED",
    "HOLDOUT_VALIDATED",
    "STATISTICALLY_SUPPORTED",
    "FORWARD_VALIDATED",
    "REJECTED",
    "INVALID_DATA",
)


def compute_content_data_hash(O, H, L, C, V) -> str:
    """Computes a deterministic SHA-256 fingerprint of actual OHLCV market data."""
    import numpy as np
    h = hashlib.sha256()
    for arr in (O, H, L, C, V):
        a = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=-999999.0)
        h.update(a.tobytes()[:250_000])
        h.update(str(a.shape).encode("utf-8"))
        h.update(f"{float(np.sum(a)):.6f}".encode("utf-8"))
    return h.hexdigest()[:20]


def make_experiment_id_v91(
    strategy_id: str,
    engine_version: str,
    data_hash: str,
    cost_bps: float,
    fold_def: str,
    cash_reuse_mode: str = "NEXT_OPEN_T1",
) -> str:
    payload = f"{strategy_id}|{engine_version}|{data_hash}|{float(cost_bps):.4f}|{fold_def}|{cash_reuse_mode}"
    return "EXP91_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def ensure_v91_schema(conn: sqlite3.Connection) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(experiments)").fetchall()}
    additions = [
        ("content_data_hash", "TEXT DEFAULT ''"),
        ("engine_version", "TEXT DEFAULT 'V9.0_LEGACY'"),
        ("run_id", "TEXT DEFAULT ''"),
        ("validation_stage", "TEXT DEFAULT 'FAST_SCREEN'"),
        ("cash_reuse_mode", "TEXT DEFAULT 'NEXT_OPEN_T1'"),
        ("hac_tstat", "REAL"),
        ("hac_pvalue", "REAL"),
        ("boot_ci_low", "REAL"),
        ("boot_ci_high", "REAL"),
        ("down_pos_rate", "REAL"),
        ("down_excess", "REAL"),
        ("downside_beta", "REAL"),
        ("audit_note", "TEXT DEFAULT ''"),
    ]
    for col, ctype in additions:
        if col not in cols:
            conn.execute(f"ALTER TABLE experiments ADD COLUMN {col} {ctype}")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS status_audit_log (
            audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
            experiment_id TEXT NOT NULL,
            old_status TEXT,
            new_status TEXT NOT NULL,
            reason TEXT NOT NULL,
            audit_version TEXT NOT NULL,
            audit_utc TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS run_ledger (
            run_id TEXT PRIMARY KEY,
            engine_version TEXT NOT NULL,
            started_utc TEXT NOT NULL,
            finished_utc TEXT,
            data_hash TEXT,
            new_strategies INTEGER DEFAULT 0,
            re_evaluations INTEGER DEFAULT 0,
            duplicates_skipped INTEGER DEFAULT 0,
            notes TEXT
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_exp ON status_audit_log(experiment_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_exp_status ON experiments(status)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_exp_strat ON experiments(strategy_id)")
    conn.commit()


def audit_and_migrate_registry(registry_path: Path) -> dict[str, Any]:
    """Audits all existing registry rows and downgrades invalid naive-t-test STATISTICALLY_SUPPORTED
    and legacy COMPLETED fast-screen rows to SCREENED while preserving full audit history."""
    now = datetime.now(timezone.utc).isoformat()
    with closing(sqlite3.connect(str(registry_path), timeout=60.0)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        ensure_v91_schema(conn)

        before_counts = dict(
            conn.execute("SELECT status, COUNT(*) FROM experiments GROUP BY status").fetchall()
        )

        # 1. Downgrade legacy STATISTICALLY_SUPPORTED (computed from overlapping naive IID t-tests)
        bad_rows = conn.execute(
            """
            SELECT experiment_id, status FROM experiments
            WHERE status = 'STATISTICALLY_SUPPORTED'
              AND validation_stage IN ('FAST_SCREEN', '', NULL)
            """
        ).fetchall()
        # Note: SQL `IN (..., NULL)` does not match NULL; handle explicitly
        bad_rows_null = conn.execute(
            """
            SELECT experiment_id, status FROM experiments
            WHERE status = 'STATISTICALLY_SUPPORTED'
              AND (validation_stage IS NULL OR validation_stage = '' OR validation_stage = 'FAST_SCREEN')
            """
        ).fetchall()
        to_downgrade_ss = {r[0]: r[1] for r in (bad_rows + bad_rows_null)}
        if to_downgrade_ss:
            conn.executemany(
                "INSERT INTO status_audit_log (experiment_id, old_status, new_status, reason, audit_version, audit_utc) VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (eid, old_st, "SCREENED", "V9.1_AUDIT: Downgraded naive overlapping IID t-test; not equity-curve validated", "V9.1", now)
                    for eid, old_st in to_downgrade_ss.items()
                ],
            )
            conn.executemany(
                """
                UPDATE experiments
                SET status = 'SCREENED',
                    bh_reject = 0,
                    by_reject = 0,
                    audit_note = 'V9.1_DOWNGRADED_FROM_NAIVE_IID_TTEST',
                    updated_utc = ?
                WHERE experiment_id = ?
                """,
                [(now, eid) for eid in to_downgrade_ss.keys()],
            )

        # 2. Downgrade legacy fast-scan 'COMPLETED' rows to 'SCREENED' for clean taxonomy
        comp_rows = conn.execute(
            """
            SELECT experiment_id, status FROM experiments
            WHERE status = 'COMPLETED'
            """
        ).fetchall()
        if comp_rows:
            conn.executemany(
                "INSERT INTO status_audit_log (experiment_id, old_status, new_status, reason, audit_version, audit_utc) VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (eid, old_st, "SCREENED", "V9.1_AUDIT: Normalized legacy fast-scan COMPLETED status to SCREENED", "V9.1", now)
                    for eid, old_st in comp_rows
                ],
            )
            conn.execute(
                """
                UPDATE experiments
                SET status = 'SCREENED',
                    validation_stage = COALESCE(NULLIF(validation_stage, ''), 'FAST_SCREEN'),
                    audit_note = CASE WHEN audit_note = '' THEN 'V9.1_NORMALIZED_TO_SCREENED' ELSE audit_note END,
                    updated_utc = ?
                WHERE status = 'COMPLETED'
                """,
                (now,),
            )

        conn.commit()
        after_counts = dict(
            conn.execute("SELECT status, COUNT(*) FROM experiments GROUP BY status").fetchall()
        )
        total_rows = int(conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0])
        unique_strategies = int(conn.execute("SELECT COUNT(DISTINCT strategy_id) FROM experiments").fetchone()[0])
        audit_log_rows = int(conn.execute("SELECT COUNT(*) FROM status_audit_log").fetchone()[0])

    return {
        "total_rows": total_rows,
        "unique_strategies": unique_strategies,
        "before_status_counts": before_counts,
        "after_status_counts": after_counts,
        "downgraded_statistically_supported": len(to_downgrade_ss),
        "normalized_completed_to_screened": len(comp_rows),
        "audit_log_rows": audit_log_rows,
        "audit_utc": now,
    }


def record_experiments_non_destructive(
    registry_path: Path,
    rows: list[dict[str, Any]],
    run_id: str,
    engine_version: str,
    data_hash: str,
) -> dict[str, int]:
    """Persists experiments using INSERT OR IGNORE (never INSERT OR REPLACE).
    Checks existing experiment_id and strategy_id to cleanly separate counters."""
    now = datetime.now(timezone.utc).isoformat()
    new_strats = 0
    re_evals = 0
    dups_skipped = 0
    with closing(sqlite3.connect(str(registry_path), timeout=60.0)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        ensure_v91_schema(conn)
        existing_exps = {r[0] for r in conn.execute("SELECT experiment_id FROM experiments").fetchall()}
        existing_strats = {r[0] for r in conn.execute("SELECT DISTINCT strategy_id FROM experiments").fetchall()}

        inserts = []
        for r in rows:
            eid = r["experiment_id"]
            sid = r["strategy_id"]
            if eid in existing_exps:
                dups_skipped += 1
                continue
            if sid in existing_strats:
                re_evals += 1
            else:
                new_strats += 1
                existing_strats.add(sid)
            existing_exps.add(eid)
            status = r.get("status", "PORTFOLIO_BACKTESTED")
            if status not in VALID_STATUSES:
                raise ValueError(f"Invalid status: {status}")
            inserts.append((
                eid, sid, r.get("parent_strategy_id", ""),
                json.dumps(r.get("indicators", [])),
                json.dumps(r.get("families", [])),
                json.dumps(r.get("periods", {})),
                json.dumps(r.get("thresholds", {})),
                json.dumps(r.get("weights", {})),
                r.get("decision_rule", "SCORE_TOPK"),
                int(r.get("holding_period", 1)),
                float(r.get("stop_loss", 0.0)),
                float(r.get("take_profit", 0.0)),
                float(r.get("cost_bps", 20.0)),
                float(r.get("liquidity_filter", 0.0)),
                json.dumps(r.get("train_dates", [])),
                json.dumps(r.get("oos_dates", [])),
                r.get("data_version", data_hash),
                r.get("generation_method", "V91_EVAL"),
                r.get("market_regime", "ALL"),
                r.get("net_return"),
                r.get("excess_return"),
                r.get("hit_rate"),
                r.get("sharpe"),
                r.get("sortino"),
                r.get("max_drawdown"),
                r.get("dsr"),
                r.get("p_value"),
                r.get("fdr_adjusted_p"),
                status,
                r.get("failure_reason", ""),
                "{}",
                now,
                int(r.get("priority", 1)),
                0,
                int(r.get("trades_count", 0)),
                "{}",
                r.get("fdr_family", "V91_PORTFOLIO"),
                r.get("bh_adjusted_p"),
                r.get("by_adjusted_p"),
                int(r.get("bh_reject", 0)),
                int(r.get("by_reject", 0)),
                r.get("dsr_variance_source", "per_period"),
                int(r.get("dsr_n_trials", 1)),
                int(r.get("train_trades", 0)),
                int(r.get("oos_trades", 0)),
                int(r.get("holdout_trades", 0)),
                int(r.get("unexecutable_oos_trades", 0)),
                r.get("fold_consistency"),
                r.get("score_v84"),
                data_hash,
                engine_version,
                run_id,
                r.get("validation_stage", "PORTFOLIO_BACKTESTED"),
                r.get("cash_reuse_mode", "NEXT_OPEN_T1"),
                r.get("hac_tstat"),
                r.get("hac_pvalue"),
                r.get("boot_ci_low"),
                r.get("boot_ci_high"),
                r.get("down_pos_rate"),
                r.get("down_excess"),
                r.get("downside_beta"),
                r.get("audit_note", ""),
            ))

        if inserts:
            conn.executemany(
                """
                INSERT OR IGNORE INTO experiments (
                    experiment_id, strategy_id, parent_strategy_id,
                    indicators_json, families_json, periods_json, thresholds_json, weights_json,
                    decision_rule, holding_period, stop_loss, take_profit, cost_bps, liquidity_filter,
                    train_dates_json, oos_dates_json, data_version, generation_method, market_regime,
                    net_return, excess_return, hit_rate, sharpe, sortino, max_drawdown,
                    dsr, p_value, fdr_adjusted_p, status, failure_reason, forward_perf_json,
                    updated_utc, priority, retry_count, trades_count, forward_performance_json,
                    fdr_family, bh_adjusted_p, by_adjusted_p, bh_reject, by_reject,
                    dsr_variance_source, dsr_n_trials, train_trades, oos_trades, holdout_trades,
                    unexecutable_oos_trades, fold_consistency, score_v84,
                    content_data_hash, engine_version, run_id, validation_stage, cash_reuse_mode,
                    hac_tstat, hac_pvalue, boot_ci_low, boot_ci_high,
                    down_pos_rate, down_excess, downside_beta, audit_note
                ) VALUES (""" + ",".join(["?"] * 62) + ")",
                inserts,
            )
        conn.execute(
            """
            INSERT OR IGNORE INTO run_ledger (
                run_id, engine_version, started_utc, finished_utc, data_hash,
                new_strategies, re_evaluations, duplicates_skipped, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, engine_version, now, now, data_hash, new_strats, re_evals, dups_skipped, "V9.1 non-destructive run"),
        )
        conn.commit()
    return {
        "new_strategies": new_strats,
        "re_evaluations": re_evals,
        "duplicates_skipped": dups_skipped,
        "inserted": len(inserts),
    }
