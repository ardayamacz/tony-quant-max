"""XTONY V8.6 — Persistent SQLite Experiment Registry & Queue.

Upgrades over V8.4/V8.5:
  - Uses contextlib.closing() everywhere -> ZERO unclosed SQLite ResourceWarnings.
  - Persistent queue with priority, retry_count, max_retries guard, and V8.6 status lifecycle:
      GENERATED, QUEUED, RUNNING, COMPLETED, FAILED, INSUFFICIENT_DATA,
      REJECTED, STATISTICALLY_SUPPORTED, FORWARD_VALIDATION, PROMOTED, ARCHIVED.
  - Separate strategy_id (indicator/rule/params) vs experiment_id (strategy + data_version).
  - Never counts QUEUED/PENDING as COMPLETED/tested_new.
"""
from __future__ import annotations

from contextlib import closing, contextmanager
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

VALID_STATUSES = {
    "GENERATED", "QUEUED", "RUNNING", "COMPLETED", "FAILED",
    "INSUFFICIENT_DATA", "INVALID_DATA", "REJECTED",
    "STATISTICALLY_SUPPORTED", "FORWARD_VALIDATION", "PROMOTED", "ARCHIVED",
    "EXPLORATORY", "PRELIMINARY", "FRAGILE", "BLOCKED", "PENDING",
}


def make_strategy_id(spec: dict[str, Any]) -> str:
    inds = sorted(str(x).strip().upper() for x in spec.get("indicators", []))
    canonical = {
        "indicators": inds,
        "periods": spec.get("periods", {}),
        "thresholds": spec.get("thresholds", {}),
        "weights": spec.get("weights", {}),
        "decision_rule": str(spec.get("decision_rule", "AND")).upper(),
        "holding_period": int(spec.get("holding_period", 1)),
        "stop_loss": spec.get("stop_loss"),
        "take_profit": spec.get("take_profit"),
    }
    raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def make_experiment_id(spec: dict[str, Any]) -> str:
    """Deterministic SHA-256 identity separating strategy from data/period version."""
    sid = make_strategy_id(spec)
    canonical = {
        "strategy_id": sid,
        "cost_bps": float(spec.get("cost_bps", 20.0)),
        "liquidity_filter": str(spec.get("liquidity_filter", "TURNOVER_10M")),
        "data_version": str(spec.get("data_version", "v1")),
        "market_regime": str(spec.get("market_regime", "ALL")),
    }
    raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class ExperimentRegistry:
    """Thread-safe, leak-free SQLite registry and persistent execution queue."""

    def __init__(self, db_path: str | Path = "data/experiment_registry.sqlite") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._migrate_v88()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    strategy_id TEXT NOT NULL,
                    parent_strategy_id TEXT,
                    indicators_json TEXT NOT NULL,
                    families_json TEXT NOT NULL,
                    periods_json TEXT NOT NULL,
                    thresholds_json TEXT NOT NULL,
                    weights_json TEXT NOT NULL,
                    decision_rule TEXT NOT NULL,
                    holding_period INTEGER NOT NULL,
                    stop_loss REAL,
                    take_profit REAL,
                    cost_bps REAL NOT NULL,
                    liquidity_filter TEXT NOT NULL,
                    train_dates_json TEXT,
                    oos_dates_json TEXT,
                    data_version TEXT NOT NULL,
                    generation_method TEXT NOT NULL,
                    market_regime TEXT NOT NULL,
                    net_return REAL,
                    excess_return REAL,
                    hit_rate REAL,
                    sharpe REAL,
                    sortino REAL,
                    max_drawdown REAL,
                    dsr REAL,
                    p_value REAL,
                    fdr_adjusted_p REAL,
                    status TEXT NOT NULL,
                    failure_reason TEXT,
                    forward_performance_json TEXT,
                    priority REAL DEFAULT 0.0,
                    retry_count INTEGER DEFAULT 0,
                    trades_count INTEGER DEFAULT 0,
                    updated_utc TEXT NOT NULL
                )
                """
            )
            # Safe schema migrations for existing V8.4/V8.5 DBs
            cols = {r[1] for r in conn.execute("PRAGMA table_info(experiments)").fetchall()}
            for col, ddl in (
                ("forward_performance_json", "TEXT"),
                ("priority", "REAL DEFAULT 0.0"),
                ("retry_count", "INTEGER DEFAULT 0"),
                ("trades_count", "INTEGER DEFAULT 0"),
            ):
                if col not in cols:
                    conn.execute(f"ALTER TABLE experiments ADD COLUMN {col} {ddl}")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_exp_status ON experiments(status)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_exp_strategy ON experiments(strategy_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_exp_priority ON experiments(status, priority DESC)")

    def exists(self, experiment_id: str) -> bool:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM experiments WHERE experiment_id = ?", (experiment_id,)
            ).fetchone()
            return row is not None

    def _migrate_v88(self) -> None:
        with self._conn() as conn:
            existing_cols = {r["name"] for r in conn.execute("PRAGMA table_info(experiments)").fetchall()}
            for col, col_type in [
                ("fdr_family", "TEXT"),
                ("bh_adjusted_p", "REAL"),
                ("by_adjusted_p", "REAL"),
                ("bh_reject", "INTEGER"),
                ("by_reject", "INTEGER"),
                ("dsr_variance_source", "TEXT"),
                ("dsr_n_trials", "INTEGER"),
                ("train_trades", "INTEGER"),
                ("oos_trades", "INTEGER"),
                ("holdout_trades", "INTEGER"),
                ("unexecutable_oos_trades", "INTEGER"),
                ("fold_consistency", "REAL"),
                ("score_v84", "REAL"),
            ]:
                if col not in existing_cols:
                    conn.execute(f"ALTER TABLE experiments ADD COLUMN {col} {col_type}")

    def enqueue(self, spec: dict[str, Any], priority: float = 1.0) -> tuple[str, bool]:
        """Adds candidate to persistent queue if not already present. Returns (exp_id, is_new)."""
        exp_id = spec.get("experiment_id") or make_experiment_id(spec)
        if self.exists(exp_id):
            return exp_id, False
        rec = dict(spec)
        rec["experiment_id"] = exp_id
        rec["status"] = "QUEUED"
        rec["priority"] = float(priority)
        self.record(rec)
        return exp_id, True

    def fetch_pending_queue(self, limit: int = 20, max_retries: int = 3) -> list[dict[str, Any]]:
        """Fetches QUEUED or retryable FAILED experiments ordered by priority DESC."""
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM experiments
                WHERE status IN ('QUEUED', 'PENDING', 'GENERATED')
                   OR (status = 'FAILED' AND COALESCE(retry_count, 0) < ?)
                ORDER BY COALESCE(priority, 0.0) DESC, updated_utc ASC
                LIMIT ?
                """,
                (int(max_retries), int(limit)),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["indicators"] = json.loads(d["indicators_json"])
            d["families"] = json.loads(d["families_json"])
            out.append(d)
        return out

    def mark_running(self, experiment_id: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute(
                "UPDATE experiments SET status = 'RUNNING', updated_utc = ? WHERE experiment_id = ?",
                (now, experiment_id),
            )

    def mark_failed(self, experiment_id: str, reason: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE experiments
                SET status = 'FAILED', failure_reason = ?, retry_count = COALESCE(retry_count, 0) + 1, updated_utc = ?
                WHERE experiment_id = ?
                """,
                (str(reason)[:300], now, experiment_id),
            )

    def record(self, rec: dict[str, Any]) -> str:
        exp_id = rec.get("experiment_id") or make_experiment_id(rec)
        strat_id = rec.get("strategy_id") or make_strategy_id(rec)
        now = datetime.now(timezone.utc).isoformat()
        status = str(rec.get("status", "GENERATED")).upper()
        if status not in VALID_STATUSES:
            status = "COMPLETED"
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiments (
                    experiment_id, strategy_id, parent_strategy_id,
                    indicators_json, families_json, periods_json, thresholds_json, weights_json,
                    decision_rule, holding_period, stop_loss, take_profit,
                    cost_bps, liquidity_filter, train_dates_json, oos_dates_json,
                    data_version, generation_method, market_regime,
                    net_return, excess_return, hit_rate, sharpe, sortino, max_drawdown,
                    dsr, p_value, fdr_adjusted_p, status, failure_reason,
                    forward_performance_json, priority, retry_count, trades_count, updated_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp_id,
                    strat_id,
                    rec.get("parent_strategy_id"),
                    json.dumps(sorted(str(x) for x in rec.get("indicators", [])), ensure_ascii=False),
                    json.dumps(sorted(str(x) for x in rec.get("families", [])), ensure_ascii=False),
                    json.dumps(rec.get("periods", {}), ensure_ascii=False),
                    json.dumps(rec.get("thresholds", {}), ensure_ascii=False),
                    json.dumps(rec.get("weights", {}), ensure_ascii=False),
                    str(rec.get("decision_rule", "AND")).upper(),
                    int(rec.get("holding_period", 1)),
                    rec.get("stop_loss"),
                    rec.get("take_profit"),
                    float(rec.get("cost_bps", 20.0)),
                    str(rec.get("liquidity_filter", "TURNOVER_10M")),
                    json.dumps(rec.get("train_dates", []), ensure_ascii=False),
                    json.dumps(rec.get("oos_dates", []), ensure_ascii=False),
                    str(rec.get("data_version", "v1")),
                    str(rec.get("generation_method", "EXHAUSTIVE")),
                    str(rec.get("market_regime", "ALL")),
                    rec.get("net_return"),
                    rec.get("excess_return"),
                    rec.get("hit_rate"),
                    rec.get("sharpe"),
                    rec.get("sortino"),
                    rec.get("max_drawdown"),
                    rec.get("dsr"),
                    rec.get("p_value"),
                    rec.get("fdr_adjusted_p"),
                    status,
                    rec.get("failure_reason"),
                    json.dumps(rec.get("forward_performance"), ensure_ascii=False)
                    if rec.get("forward_performance") is not None
                    else None,
                    float(rec.get("priority", 0.0)),
                    int(rec.get("retry_count", 0)),
                    int(rec.get("trades_count", 0)),
                    now,
                ),
            )
        return exp_id

    def get_summary_counts(self) -> dict[str, int]:
        with self._conn() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0])
            uniq_strat = int(conn.execute("SELECT COUNT(DISTINCT strategy_id) FROM experiments").fetchone()[0])
            rows = conn.execute(
                "SELECT status, COUNT(*) FROM experiments GROUP BY status"
            ).fetchall()
        by_status = {str(k): int(v) for k, v in rows}
        queued = by_status.get("QUEUED", 0) + by_status.get("PENDING", 0) + by_status.get("GENERATED", 0)
        completed = (
            by_status.get("COMPLETED", 0)
            + by_status.get("STATISTICALLY_SUPPORTED", 0)
            + by_status.get("FORWARD_VALIDATION", 0)
            + by_status.get("FORWARD_VALIDATED", 0)
            + by_status.get("PROMOTED", 0)
            + by_status.get("REJECTED", 0)
            + by_status.get("EXPLORATORY", 0)
            + by_status.get("PRELIMINARY", 0)
            + by_status.get("FRAGILE", 0)
        )
        return {
            "total_created": total,
            "unique_strategies": uniq_strat,
            "queued_pending": queued,
            "running": by_status.get("RUNNING", 0),
            "tested": completed,
            "completed": completed,
            "failed": by_status.get("FAILED", 0),
            "invalid": by_status.get("INVALID_DATA", 0) + by_status.get("INSUFFICIENT_DATA", 0),
            "supported": by_status.get("STATISTICALLY_SUPPORTED", 0),
            "forward_validated": by_status.get("FORWARD_VALIDATION", 0) + by_status.get("FORWARD_VALIDATED", 0),
            "rejected": by_status.get("REJECTED", 0) + by_status.get("FRAGILE", 0) + by_status.get("BLOCKED", 0),
            "exploratory": by_status.get("EXPLORATORY", 0) + by_status.get("PRELIMINARY", 0),
        }

    def fetch_top(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM experiments
                WHERE status IN ('COMPLETED', 'STATISTICALLY_SUPPORTED', 'FORWARD_VALIDATION', 'EXPLORATORY', 'PRELIMINARY')
                ORDER BY COALESCE(excess_return, -999) DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def fetch_all_completed_pvalues(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT experiment_id, strategy_id, indicators_json, decision_rule,
                       sharpe, net_return, excess_return, hit_rate, max_drawdown,
                       p_value, dsr, status, trades_count
                FROM experiments
                WHERE p_value IS NOT NULL AND p_value >= 0.0 AND p_value <= 1.0
                  AND status NOT IN ('QUEUED', 'PENDING', 'GENERATED', 'RUNNING', 'FAILED', 'INSUFFICIENT_DATA', 'INVALID_DATA')
                ORDER BY updated_utc DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def bulk_record_completed(self, records: list[dict[str, Any]]) -> int:
        """Fast single-transaction batch upsert for large-scale research runs."""
        if not records:
            return 0
        now = datetime.now(timezone.utc).isoformat()
        rows = []
        for rec in records:
            exp_id = rec.get("experiment_id") or make_experiment_id(rec)
            strat_id = rec.get("strategy_id") or make_strategy_id(rec)
            status = str(rec.get("status", "COMPLETED")).upper()
            if status not in VALID_STATUSES:
                status = "COMPLETED"
            rows.append((
                exp_id, strat_id, rec.get("parent_strategy_id"),
                json.dumps(sorted(str(x) for x in rec.get("indicators", [])), ensure_ascii=False),
                json.dumps(sorted(str(x) for x in rec.get("families", [])), ensure_ascii=False),
                json.dumps(rec.get("periods", {}), ensure_ascii=False),
                json.dumps(rec.get("thresholds", {}), ensure_ascii=False),
                json.dumps(rec.get("weights", {}), ensure_ascii=False),
                str(rec.get("decision_rule", "AND")).upper(),
                int(rec.get("holding_period", 1)),
                rec.get("stop_loss"), rec.get("take_profit"),
                float(rec.get("cost_bps", 20.0)),
                str(rec.get("liquidity_filter", "TURNOVER_10M")),
                json.dumps(rec.get("train_dates", []), ensure_ascii=False),
                json.dumps(rec.get("oos_dates", []), ensure_ascii=False),
                str(rec.get("data_version", "bist-v8.8")),
                str(rec.get("generation_method", "ADAPTIVE_V88")),
                str(rec.get("market_regime", "ALL")),
                rec.get("net_return"), rec.get("excess_return"), rec.get("hit_rate"),
                rec.get("sharpe"), rec.get("sortino"), rec.get("max_drawdown"),
                rec.get("dsr"), rec.get("p_value"), rec.get("fdr_adjusted_p"),
                status, rec.get("failure_reason"),
                json.dumps(rec.get("forward_performance"), ensure_ascii=False) if rec.get("forward_performance") is not None else None,
                float(rec.get("priority", 0.0)), int(rec.get("retry_count", 0)),
                int(rec.get("trades_count", 0)), now,
                rec.get("fdr_family", "GLOBAL_V88"),
                rec.get("bh_adjusted_p"), rec.get("by_adjusted_p"),
                int(rec["bh_reject"]) if rec.get("bh_reject") is not None else None,
                int(rec["by_reject"]) if rec.get("by_reject") is not None else None,
                rec.get("dsr_variance_source"), rec.get("dsr_n_trials"),
                rec.get("train_trades"), rec.get("oos_trades"), rec.get("holdout_trades"),
                rec.get("unexecutable_oos_trades"), rec.get("fold_consistency"), rec.get("score_v84"),
            ))
        with self._conn() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO experiments (
                    experiment_id, strategy_id, parent_strategy_id,
                    indicators_json, families_json, periods_json, thresholds_json, weights_json,
                    decision_rule, holding_period, stop_loss, take_profit,
                    cost_bps, liquidity_filter, train_dates_json, oos_dates_json,
                    data_version, generation_method, market_regime,
                    net_return, excess_return, hit_rate, sharpe, sortino, max_drawdown,
                    dsr, p_value, fdr_adjusted_p, status, failure_reason,
                    forward_performance_json, priority, retry_count, trades_count, updated_utc,
                    fdr_family, bh_adjusted_p, by_adjusted_p, bh_reject, by_reject,
                    dsr_variance_source, dsr_n_trials, train_trades, oos_trades, holdout_trades,
                    unexecutable_oos_trades, fold_consistency, score_v84
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                rows,
            )
        return len(rows)

    def bulk_update_stats(self, updates: list[dict[str, Any]]) -> int:
        """Persists updated DSR, BH/BY FDR, and status flags back into the registry."""
        if not updates:
            return 0
        now = datetime.now(timezone.utc).isoformat()
        params = [
            (
                u.get("dsr"),
                u.get("dsr_variance_source"),
                u.get("dsr_n_trials"),
                u.get("fdr_family"),
                u.get("bh_adjusted_p"),
                u.get("by_adjusted_p"),
                int(u["bh_reject"]) if u.get("bh_reject") is not None else None,
                int(u["by_reject"]) if u.get("by_reject") is not None else None,
                u.get("by_adjusted_p") if u.get("by_adjusted_p") is not None else u.get("bh_adjusted_p"),
                u.get("score_v84"),
                u.get("status", "COMPLETED"),
                now,
                u["experiment_id"],
            )
            for u in updates
        ]
        with self._conn() as conn:
            conn.executemany(
                """
                UPDATE experiments SET
                    dsr = COALESCE(?, dsr),
                    dsr_variance_source = COALESCE(?, dsr_variance_source),
                    dsr_n_trials = COALESCE(?, dsr_n_trials),
                    fdr_family = COALESCE(?, fdr_family),
                    bh_adjusted_p = ?,
                    by_adjusted_p = ?,
                    bh_reject = ?,
                    by_reject = ?,
                    fdr_adjusted_p = ?,
                    score_v84 = COALESCE(?, score_v84),
                    status = ?,
                    updated_utc = ?
                WHERE experiment_id = ?
                """,
                params,
            )
        return len(params)

    def analyze_history_for_learning(self) -> dict[str, Any]:
        """Summarizes completed experiments to steer adaptive hypothesis generation."""
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT indicators_json, decision_rule, generation_method, net_return,
                       excess_return, sharpe, hit_rate, score_v84, status
                FROM experiments
                WHERE status NOT IN ('QUEUED','PENDING','GENERATED','RUNNING','FAILED','INSUFFICIENT_DATA','INVALID_DATA')
                  AND net_return IS NOT NULL
                """
            ).fetchall()
        if not rows:
            return {"status": "EMPTY", "n_completed": 0, "top_indicators": [], "weak_indicators": [], "rule_stats": {}}
        ind_scores: dict[str, list[float]] = {}
        rule_scores: dict[str, list[float]] = {}
        method_scores: dict[str, list[float]] = {}
        for r in rows:
            val = float(r["excess_return"]) if r["excess_return"] is not None else float(r["net_return"])
            for ind in json.loads(r["indicators_json"] or "[]"):
                ind_scores.setdefault(str(ind), []).append(val)
            rule_scores.setdefault(str(r["decision_rule"]), []).append(val)
            method_scores.setdefault(str(r["generation_method"]), []).append(val)
        ind_means = [(k, sum(v) / len(v), len(v)) for k, v in ind_scores.items() if len(v) >= 2]
        ind_means.sort(key=lambda x: x[1], reverse=True)
        return {
            "status": "OK",
            "n_completed": len(rows),
            "top_indicators": [{"indicator": k, "mean_excess": round(m, 6), "n": n} for k, m, n in ind_means[:20]],
            "weak_indicators": [{"indicator": k, "mean_excess": round(m, 6), "n": n} for k, m, n in ind_means[-15:]],
            "rule_stats": {k: {"n": len(v), "mean_excess": round(sum(v) / len(v), 6)} for k, v in sorted(rule_scores.items())},
            "method_stats": {k: {"n": len(v), "mean_excess": round(sum(v) / len(v), 6)} for k, v in sorted(method_scores.items())},
        }
