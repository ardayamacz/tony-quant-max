"""XTONY V8.8 — Immutable Forward Signal Archive (SHA-256 hash-chained SQLite).

Strictly separates historical backtests from real forward-published signals.
Past recommendations AND realized outcomes are strictly append-only (no INSERT OR REPLACE).
If price data is missing on the exact planned entry/exit session, it logs UNEXECUTABLE_MISSING_PRICE
instead of silently substituting another trading date.
Duplicate signal submissions are tracked explicitly and never counted as new signals.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np


def _canon_hash(payload: dict[str, Any], prev_hash: str) -> str:
    raw = json.dumps({"prev": prev_hash, "payload": payload}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ForwardArchive:
    """Append-only, hash-chained SQLite archive for real forward stock signals."""

    def __init__(self, db_path: str | Path = "data/forward_archive.sqlite") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signals (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    signal_id TEXT UNIQUE NOT NULL,
                    signal_ts TEXT NOT NULL,
                    data_date TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    indicators_json TEXT NOT NULL,
                    score REAL,
                    predicted_direction TEXT NOT NULL,
                    holding_period INTEGER NOT NULL,
                    entry_assumption TEXT NOT NULL,
                    exit_assumption TEXT NOT NULL,
                    cost_bps REAL NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS outcomes (
                    signal_id TEXT PRIMARY KEY,
                    resolved_ts TEXT NOT NULL,
                    planned_entry_date TEXT,
                    planned_exit_date TEXT,
                    exit_date TEXT NOT NULL,
                    realized_return REAL NOT NULL,
                    benchmark_return REAL NOT NULL,
                    excess_return REAL NOT NULL,
                    mfe REAL,
                    mae REAL,
                    hit INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'RESOLVED',
                    FOREIGN KEY(signal_id) REFERENCES signals(signal_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS unexecutable_outcomes (
                    signal_id TEXT PRIMARY KEY,
                    logged_ts TEXT NOT NULL,
                    planned_entry_date TEXT,
                    planned_exit_date TEXT,
                    reason TEXT NOT NULL,
                    FOREIGN KEY(signal_id) REFERENCES signals(signal_id)
                )
                """
            )
            # Safe additive migrations for older V8.4/V8.7 archives
            existing_cols = {r["name"] for r in conn.execute("PRAGMA table_info(outcomes)").fetchall()}
            for col, col_type in [
                ("planned_entry_date", "TEXT"),
                ("planned_exit_date", "TEXT"),
                ("status", "TEXT NOT NULL DEFAULT 'RESOLVED'"),
            ]:
                if col not in existing_cols:
                    conn.execute(f"ALTER TABLE outcomes ADD COLUMN {col} {col_type}")

    def append_signal_checked(self, rec: dict[str, Any]) -> tuple[str, bool]:
        """Appends a signal if new. Returns (signal_id, is_new). Duplicates NEVER create a new row."""
        signal_ts = str(rec.get("signal_ts") or datetime.now(timezone.utc).isoformat())
        data_date = str(rec["data_date"])
        symbol = str(rec["symbol"]).upper()
        strategy_id = str(rec["strategy_id"])
        indicators = sorted(str(x) for x in rec.get("indicators", []))
        indicators_json = json.dumps(indicators, ensure_ascii=False, separators=(",", ":"))
        score = None if rec.get("score") is None else float(rec["score"])
        direction = str(rec.get("predicted_direction", "LONG")).upper()
        holding = int(rec.get("holding_period", 1))
        entry_a = str(rec.get("entry_assumption", "NEXT_OPEN"))
        exit_a = str(rec.get("exit_assumption", "HOLDING_CLOSE"))
        cost_bps = float(rec.get("cost_bps", 20.0))

        sig_key = f"{data_date}|{symbol}|{strategy_id}|{holding}|{indicators_json}"
        signal_id = hashlib.sha256(sig_key.encode("utf-8")).hexdigest()[:24]

        with self._connect() as conn:
            existing = conn.execute("SELECT signal_id FROM signals WHERE signal_id = ?", (signal_id,)).fetchone()
            if existing is not None:
                return signal_id, False
            last = conn.execute("SELECT record_hash FROM signals ORDER BY seq DESC LIMIT 1").fetchone()
            prev_hash = str(last["record_hash"]) if last is not None else "GENESIS"
            payload = {
                "signal_id": signal_id,
                "signal_ts": signal_ts,
                "data_date": data_date,
                "symbol": symbol,
                "strategy_id": strategy_id,
                "indicators": indicators,
                "score": score,
                "predicted_direction": direction,
                "holding_period": holding,
                "entry_assumption": entry_a,
                "exit_assumption": exit_a,
                "cost_bps": cost_bps,
            }
            record_hash = _canon_hash(payload, prev_hash)
            conn.execute(
                """
                INSERT INTO signals (
                    signal_id, signal_ts, data_date, symbol, strategy_id, indicators_json,
                    score, predicted_direction, holding_period, entry_assumption, exit_assumption,
                    cost_bps, prev_hash, record_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    signal_id, signal_ts, data_date, symbol, strategy_id, indicators_json,
                    score, direction, holding, entry_a, exit_a, cost_bps, prev_hash, record_hash,
                ),
            )
        return signal_id, True

    def append_signal(self, rec: dict[str, Any]) -> str:
        """Backwards-compatible wrapper returning signal_id."""
        sig_id, _ = self.append_signal_checked(rec)
        return sig_id

    def resolve_outcome(
        self,
        signal_id: str,
        exit_date: str,
        realized_return: float,
        benchmark_return: float,
        mfe: float | None = None,
        mae: float | None = None,
        planned_entry_date: str | None = None,
        planned_exit_date: str | None = None,
        allow_duplicate_noop: bool = True,
    ) -> str:
        """Strictly immutable outcome insertion. NEVER uses INSERT OR REPLACE."""
        r_ret = float(realized_return)
        b_ret = float(benchmark_return)
        if not (np.isfinite(r_ret) and np.isfinite(b_ret)):
            raise ValueError("realized_return and benchmark_return must be finite")
        # Enforce strict planned exit date match if supplied
        if planned_exit_date is not None and str(exit_date) != str(planned_exit_date):
            self.record_unexecutable_outcome(
                signal_id=signal_id,
                planned_entry_date=planned_entry_date,
                planned_exit_date=planned_exit_date,
                reason=f"EXIT_DATE_MISMATCH:{exit_date}!={planned_exit_date}",
            )
            return "UNEXECUTABLE_DATE_MISMATCH"

        excess = r_ret - b_ret
        hit = 1 if r_ret > 0.0 else 0
        with self._connect() as conn:
            sig = conn.execute("SELECT signal_id FROM signals WHERE signal_id = ?", (signal_id,)).fetchone()
            if sig is None:
                raise KeyError(f"Unknown signal_id: {signal_id}")
            existing = conn.execute("SELECT signal_id FROM outcomes WHERE signal_id = ?", (signal_id,)).fetchone()
            if existing is not None:
                if allow_duplicate_noop:
                    return "ALREADY_RESOLVED"
                raise ValueError(f"Immutable outcome already exists for signal_id={signal_id}")
            conn.execute(
                """
                INSERT INTO outcomes (
                    signal_id, resolved_ts, planned_entry_date, planned_exit_date,
                    exit_date, realized_return, benchmark_return,
                    excess_return, mfe, mae, hit, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    signal_id,
                    datetime.now(timezone.utc).isoformat(),
                    planned_entry_date,
                    planned_exit_date,
                    str(exit_date),
                    r_ret,
                    b_ret,
                    excess,
                    None if mfe is None else float(mfe),
                    None if mae is None else float(mae),
                    hit,
                    "RESOLVED",
                ),
            )
        return "RESOLVED"

    def record_unexecutable_outcome(
        self,
        signal_id: str,
        planned_entry_date: str | None = None,
        planned_exit_date: str | None = None,
        reason: str = "MISSING_PRICE_ON_PLANNED_DATE",
    ) -> str:
        """Logs an unexecutable forward outcome without mutating signals or substituting dates."""
        with self._connect() as conn:
            sig = conn.execute("SELECT signal_id FROM signals WHERE signal_id = ?", (signal_id,)).fetchone()
            if sig is None:
                raise KeyError(f"Unknown signal_id: {signal_id}")
            existing_out = conn.execute("SELECT signal_id FROM outcomes WHERE signal_id = ?", (signal_id,)).fetchone()
            if existing_out is not None:
                return "ALREADY_RESOLVED"
            existing_u = conn.execute("SELECT signal_id FROM unexecutable_outcomes WHERE signal_id = ?", (signal_id,)).fetchone()
            if existing_u is not None:
                return "ALREADY_LOGGED_UNEXECUTABLE"
            conn.execute(
                """
                INSERT INTO unexecutable_outcomes (
                    signal_id, logged_ts, planned_entry_date, planned_exit_date, reason
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    signal_id,
                    datetime.now(timezone.utc).isoformat(),
                    planned_entry_date,
                    planned_exit_date,
                    str(reason),
                ),
            )
        return "UNEXECUTABLE_LOGGED"

    def resolve_pending_strict(self, bars_conn: sqlite3.Connection, benchmark_symbol: str = "XU100.IS") -> dict[str, Any]:
        """Resolves pending signals strictly on exact planned benchmark trading sessions.
        If stock price is missing on planned entry or exit date, logs UNEXECUTABLE_MISSING_PRICE
        instead of silently substituting another date."""
        bm_rows = bars_conn.execute(
            "SELECT day, open, close FROM bars WHERE symbol = ? ORDER BY day ASC",
            (benchmark_symbol,),
        ).fetchall()
        bm_dates = [r[0] for r in bm_rows]
        bm_idx = {d: i for i, d in enumerate(bm_dates)}
        bm_map = {r[0]: (float(r[1]), float(r[2])) for r in bm_rows}

        with self._connect() as conn:
            pending = conn.execute(
                """
                SELECT s.* FROM signals s
                LEFT JOIN outcomes o ON s.signal_id = o.signal_id
                LEFT JOIN unexecutable_outcomes u ON s.signal_id = u.signal_id
                WHERE o.signal_id IS NULL AND u.signal_id IS NULL
                ORDER BY s.data_date ASC
                """
            ).fetchall()

        resolved = 0
        unexecutable = 0
        awaiting_future_bars = 0
        for row in pending:
            d0 = str(row["data_date"])
            if d0 not in bm_idx:
                awaiting_future_bars += 1
                continue
            i0 = bm_idx[d0]
            h = max(1, int(row["holding_period"]))
            entry_i = i0 + 1
            exit_i = entry_i + h - 1
            if exit_i >= len(bm_dates):
                awaiting_future_bars += 1
                continue
            entry_d = bm_dates[entry_i]
            exit_d = bm_dates[exit_i]
            sym = str(row["symbol"])
            s_entry = bars_conn.execute("SELECT open, high, low, close FROM bars WHERE symbol=? AND day=?", (sym, entry_d)).fetchone()
            s_exit = bars_conn.execute("SELECT open, high, low, close FROM bars WHERE symbol=? AND day=?", (sym, exit_d)).fetchone()
            if s_entry is None or s_exit is None or s_entry[0] is None or s_exit[3] is None or float(s_entry[0]) <= 0:
                self.record_unexecutable_outcome(
                    signal_id=row["signal_id"],
                    planned_entry_date=entry_d,
                    planned_exit_date=exit_d,
                    reason="MISSING_PRICE_ON_PLANNED_DATE",
                )
                unexecutable += 1
                continue
            b_o, _ = bm_map[entry_d]
            _, b_c = bm_map[exit_d]
            if b_o <= 0 or not np.isfinite(b_o) or not np.isfinite(b_c):
                self.record_unexecutable_outcome(
                    signal_id=row["signal_id"],
                    planned_entry_date=entry_d,
                    planned_exit_date=exit_d,
                    reason="MISSING_BENCHMARK_PRICE_ON_PLANNED_DATE",
                )
                unexecutable += 1
                continue
            gross = (float(s_exit[3]) / float(s_entry[0])) - 1.0
            cost = float(row["cost_bps"]) / 10000.0
            net = gross - cost
            b_ret = (b_c / b_o) - 1.0
            st = self.resolve_outcome(
                signal_id=row["signal_id"],
                exit_date=exit_d,
                realized_return=net,
                benchmark_return=b_ret,
                planned_entry_date=entry_d,
                planned_exit_date=exit_d,
            )
            if st == "RESOLVED":
                resolved += 1
        return {
            "resolved_this_run": resolved,
            "unexecutable_this_run": unexecutable,
            "awaiting_future_bars": awaiting_future_bars,
            "pending_checked": len(pending),
        }

    def verify_integrity(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM signals ORDER BY seq ASC").fetchall()
        prev_hash = "GENESIS"
        for row in rows:
            if row["prev_hash"] != prev_hash:
                return {"status": "TAMPERED", "broken_seq": int(row["seq"]), "reason": "prev_hash_mismatch"}
            payload = {
                "signal_id": row["signal_id"],
                "signal_ts": row["signal_ts"],
                "data_date": row["data_date"],
                "symbol": row["symbol"],
                "strategy_id": row["strategy_id"],
                "indicators": json.loads(row["indicators_json"]),
                "score": row["score"],
                "predicted_direction": row["predicted_direction"],
                "holding_period": int(row["holding_period"]),
                "entry_assumption": row["entry_assumption"],
                "exit_assumption": row["exit_assumption"],
                "cost_bps": float(row["cost_bps"]),
            }
            expected = _canon_hash(payload, prev_hash)
            if row["record_hash"] != expected:
                return {"status": "TAMPERED", "broken_seq": int(row["seq"]), "reason": "record_hash_mismatch"}
            prev_hash = expected
        return {"status": "VERIFIED", "total_signals": len(rows)}

    def fetch_by_date(self, data_date: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.*, o.exit_date, o.realized_return, o.benchmark_return,
                       o.excess_return, o.mfe, o.mae, o.hit, o.status AS outcome_status
                FROM signals s
                LEFT JOIN outcomes o ON s.signal_id = o.signal_id
                WHERE s.data_date = ?
                ORDER BY s.score DESC, s.symbol ASC
                """,
                (str(data_date),),
            ).fetchall()
        return [dict(r) for r in rows]

    def summarize_forward_performance(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.data_date, s.strategy_id, o.realized_return, o.benchmark_return,
                       o.excess_return, o.mfe, o.mae, o.hit
                FROM signals s
                JOIN outcomes o ON s.signal_id = o.signal_id
                ORDER BY s.data_date ASC
                """
            ).fetchall()
            total_signals = conn.execute("SELECT COUNT(*) FROM signals").fetchone()[0]
            unexec_count = conn.execute("SELECT COUNT(*) FROM unexecutable_outcomes").fetchone()[0]

        if not rows:
            return {
                "status": "INSUFFICIENT_DATA",
                "total_signals": int(total_signals),
                "resolved_signals": 0,
                "unexecutable_signals": int(unexec_count),
                "pending_signals": int(total_signals) - int(unexec_count),
                "daily": {},
                "total": {},
            }

        rets = np.array([float(r["realized_return"]) for r in rows], dtype=float)
        excs = np.array([float(r["excess_return"]) for r in rows], dtype=float)
        hits = np.array([int(r["hit"]) for r in rows], dtype=float)

        by_day: dict[str, list[float]] = {}
        for r in rows:
            by_day.setdefault(str(r["data_date"]), []).append(float(r["realized_return"]))

        daily_summary = {
            d: {
                "n": len(vs),
                "mean_return": round(float(np.mean(vs)), 6),
                "hit_rate": round(float(np.mean([v > 0.0 for v in vs])), 4),
            }
            for d, vs in sorted(by_day.items())
        }
        return {
            "status": "OK",
            "total_signals": int(total_signals),
            "resolved_signals": len(rows),
            "unexecutable_signals": int(unexec_count),
            "pending_signals": int(total_signals) - len(rows) - int(unexec_count),
            "daily": daily_summary,
            "total": {
                "mean_return": round(float(np.mean(rets)), 6),
                "mean_excess": round(float(np.mean(excs)), 6),
                "hit_rate": round(float(np.mean(hits)), 4),
            },
        }
