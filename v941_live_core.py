"""XTONY V9.4.1 — Live Production Hotfix Core.

Strictly enforces:
1. Complete database & portfolio isolation between `--mode live` and `--mode replay`.
2. Orders built STRICTLY from pre-existing immutable ForwardArchive rows (never from live score matrices).
3. Single canonical `CANONICAL_TOP_K = 5` across archiving, orders, portfolio, and terminal.
4. Up-to-date, strictly causal live model training (expanding or rolling) with purge & embargo
   using ALL 9 existing models (zero new models).
5. Every connection closed via `contextlib.closing` (0 SQLite ResourceWarnings).
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
except Exception:
    lgb = None

try:
    import xgboost as xgb
except Exception:
    xgb = None

from v91_canonical_portfolio import CanonicalPortfolioV91
from v94_production_core import select_topk_causal, _zscore

CANONICAL_TOP_K = 5
HORIZONS_V941 = (1, 3, 5, 7, 10, 15, 20)
EXISTING_MODELS_V941 = (
    "CURRENT_V89",
    "EQUAL_WEIGHT_20",
    "IC_WEIGHTED",
    "RIDGE_H10",
    "ELASTICNET_H10",
    "LGBM_RANKER_H10",
    "XGBOOST_H10",
    "REGIME_DYNAMIC",
    "ENSEMBLE_V93",
)


def mode_paths(repo: Path, mode: str) -> dict[str, Path]:
    if mode not in ("live", "replay"):
        raise ValueError(f"Unsupported mode: {mode} (expected 'live' or 'replay')")
    data_dir = repo / "data"
    out_dir = repo / "output" / "xtony"
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = "live" if mode == "live" else "replay"
    return {
        "forward_archive_db": data_dir / f"{prefix}_forward_archive_v941.sqlite",
        "portfolio_db": data_dir / f"{prefix}_champion_challenger_v941.sqlite",
        "model_registry_db": data_dir / f"{prefix}_model_registry_v941.sqlite",
        "output_json": out_dir / (f"daily_live_v941.json" if mode == "live" else "replay_v941.json"),
    }


def next_trading_day_str(day_str: str) -> str:
    """Return strictly the next weekday/trading session after `day_str`."""
    d = date.fromisoformat(day_str) + timedelta(days=1)
    try:
        from market_rules import trading_end
        for _ in range(15):
            if trading_end(d):
                return d.isoformat()
            d += timedelta(days=1)
    except Exception:
        while d.weekday() >= 5:
            d += timedelta(days=1)
    return d.isoformat()


def make_model_id_v941(
    model_name: str,
    train_start_day: str,
    train_end_day: str,
    window_mode: str,
    data_hash: str,
) -> str:
    raw = f"{model_name}|{train_start_day}|{train_end_day}|{window_mode}|{data_hash}"
    return f"MDL941_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


class ModelRegistryV941:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS models (
                    model_id TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    window_mode TEXT NOT NULL,
                    train_start_day TEXT NOT NULL,
                    train_end_day TEXT NOT NULL,
                    embargo_sessions INTEGER NOT NULL,
                    train_samples INTEGER NOT NULL,
                    data_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    validation_status TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def record(self, meta: dict[str, dict[str, Any]], mode: str) -> int:
        now = datetime.now(timezone.utc).isoformat()
        ins = 0
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            for name, m in meta.items():
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO models
                    (model_id, model_name, mode, window_mode, train_start_day, train_end_day,
                     embargo_sessions, train_samples, data_hash, status, validation_status,
                     params_json, created_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        m["model_id"], name, mode, m.get("window_mode", "expanding"),
                        m.get("train_start_day", ""), m.get("train_end_day", ""),
                        int(m.get("embargo_sessions", 5)), int(m.get("train_samples", 0)),
                        m.get("data_hash", ""), m.get("status", "UNKNOWN"),
                        m.get("validation_status", "EXPERIMENTAL_SHADOW_ONLY"),
                        json.dumps(m.get("params", {}), ensure_ascii=False, sort_keys=True),
                        now,
                    ),
                )
                ins += cur.rowcount
            conn.commit()
        return ins


class ForwardArchiveV941:
    """Immutable append-only ForwardArchive binding every prediction to model_id, strategy_id,
    data_as_of, first_executable_day, and canonical Top-K."""
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    archive_date TEXT NOT NULL,
                    first_executable_day TEXT NOT NULL,
                    created_utc TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    rank_pos INTEGER NOT NULL,
                    score REAL NOT NULL,
                    top_k INTEGER NOT NULL,
                    mode TEXT NOT NULL,
                    is_historical_sim INTEGER NOT NULL,
                    validation_status TEXT NOT NULL,
                    data_hash TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    row_hash TEXT NOT NULL,
                    UNIQUE(archive_date, model_name, symbol, mode)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS forecast_outcomes (
                    outcome_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_id INTEGER NOT NULL,
                    horizon INTEGER NOT NULL,
                    outcome_date TEXT NOT NULL,
                    entry_open REAL,
                    exit_close REAL,
                    raw_return REAL,
                    bm_return REAL,
                    excess_return REAL,
                    outcome_status TEXT NOT NULL,
                    recorded_utc TEXT NOT NULL,
                    UNIQUE(prediction_id, horizon),
                    FOREIGN KEY(prediction_id) REFERENCES predictions(prediction_id)
                )
                """
            )
            conn.commit()

    def archive_batch(
        self,
        archive_date: str,
        first_executable_day: str,
        model_name: str,
        model_id: str,
        strategy_id: str,
        candidates: list[dict[str, Any]],
        data_hash: str,
        mode: str,
        top_k: int = CANONICAL_TOP_K,
        validation_status: str = "EXPERIMENTAL_SHADOW_ONLY",
    ) -> int:
        if first_executable_day <= archive_date:
            raise ValueError(
                f"Causality violation: first_executable_day ({first_executable_day}) must be > archive_date ({archive_date})"
            )
        is_hist = 0 if mode == "live" else 1
        now = datetime.now(timezone.utc).isoformat()
        clipped = candidates[: int(top_k)]
        ins = 0
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            row = conn.execute("SELECT row_hash FROM predictions ORDER BY prediction_id DESC LIMIT 1").fetchone()
            prev_hash = row[0] if row else "GENESIS"
            for r_i, c in enumerate(clipped, start=1):
                sym = str(c["symbol"])
                score = float(c["score"])
                payload = (
                    f"{prev_hash}|{archive_date}|{first_executable_day}|{model_name}|{model_id}|"
                    f"{strategy_id}|{sym}|{r_i}|{score:.6f}|{mode}|{data_hash}"
                )
                row_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO predictions
                    (archive_date, first_executable_day, created_utc, model_name, model_id,
                     strategy_id, symbol, rank_pos, score, top_k, mode, is_historical_sim,
                     validation_status, data_hash, prev_hash, row_hash)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        archive_date, first_executable_day, now, model_name, model_id,
                        strategy_id, sym, r_i, score, int(top_k), mode, is_hist,
                        validation_status, data_hash, prev_hash, row_hash,
                    ),
                )
                if cur.rowcount > 0:
                    prev_hash = row_hash
                    ins += 1
            conn.commit()
        return ins

    def get_executable_predictions(
        self,
        target_day: str,
        model_name: str,
        mode: str,
        top_k: int = CANONICAL_TOP_K,
    ) -> list[dict[str, Any]]:
        """Return ONLY pre-existing immutable predictions whose `first_executable_day == target_day`."""
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            rows = conn.execute(
                """
                SELECT prediction_id, archive_date, first_executable_day, model_id, strategy_id, symbol, rank_pos, score
                FROM predictions
                WHERE first_executable_day=? AND model_name=? AND mode=?
                ORDER BY rank_pos ASC
                LIMIT ?
                """,
                (target_day, model_name, mode, int(top_k)),
            ).fetchall()
        return [
            {
                "prediction_id": int(r[0]),
                "archive_date": str(r[1]),
                "first_executable_day": str(r[2]),
                "model_id": str(r[3]),
                "strategy_id": str(r[4]),
                "symbol": str(r[5]),
                "rank_pos": int(r[6]),
                "score": float(r[7]),
            }
            for r in rows
        ]

    def resolve_matured_outcomes(
        self,
        panel: dict[str, Any],
        as_of_idx: int,
        horizons: tuple[int, ...] = HORIZONS_V941,
    ) -> int:
        date_to_idx = {d: i for i, d in enumerate(panel["dates"])}
        sym_to_idx = {s: i for i, s in enumerate(panel["syms"])}
        now = datetime.now(timezone.utc).isoformat()
        ins = 0
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            preds = conn.execute(
                "SELECT prediction_id, archive_date, first_executable_day, symbol FROM predictions ORDER BY prediction_id"
            ).fetchall()
            for pid, adate, fday, sym in preds:
                t_sig = date_to_idx.get(adate)
                t_ent = date_to_idx.get(fday)
                j = sym_to_idx.get(sym)
                if t_sig is None or t_ent is None or j is None or t_ent > as_of_idx:
                    continue
                o_ent = float(panel["O"][t_ent, j])
                bm_o = float(panel["bm_O"][t_ent])
                for h in horizons:
                    t_ex = t_ent + h - 1
                    if t_ex > as_of_idx:
                        continue
                    c_ex = float(panel["C"][t_ex, j])
                    bm_c = float(panel["bm_C"][t_ex])
                    if math.isfinite(o_ent) and o_ent > 0 and math.isfinite(c_ex) and c_ex > 0:
                        raw_r = c_ex / o_ent - 1.0
                        bm_r = (bm_c / bm_o - 1.0) if (math.isfinite(bm_o) and bm_o > 0 and math.isfinite(bm_c)) else None
                        exc_r = (raw_r - bm_r) if bm_r is not None else None
                        st = "MATURED_OK"
                    else:
                        raw_r = bm_r = exc_r = None
                        st = "UNEXECUTABLE_OR_MISSING_BAR"
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO forecast_outcomes
                        (prediction_id, horizon, outcome_date, entry_open, exit_close,
                         raw_return, bm_return, excess_return, outcome_status, recorded_utc)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            int(pid), int(h), panel["dates"][t_ex],
                            round(o_ent, 4) if math.isfinite(o_ent) else None,
                            round(c_ex, 4) if math.isfinite(c_ex) else None,
                            round(raw_r, 6) if raw_r is not None else None,
                            round(bm_r, 6) if bm_r is not None else None,
                            round(exc_r, 6) if exc_r is not None else None,
                            st, now,
                        ),
                    )
                    ins += cur.rowcount
            conn.commit()
        return ins

    def summary(self, mode: str) -> dict[str, Any]:
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            total_p = int(conn.execute("SELECT COUNT(*) FROM predictions WHERE mode=?", (mode,)).fetchone()[0])
            total_o = int(
                conn.execute(
                    "SELECT COUNT(*) FROM forecast_outcomes fo JOIN predictions p ON fo.prediction_id=p.prediction_id WHERE p.mode=?",
                    (mode,),
                ).fetchone()[0]
            )
            by_h = {}
            for h in HORIZONS_V941:
                rows = conn.execute(
                    """
                    SELECT fo.raw_return, fo.excess_return
                    FROM forecast_outcomes fo
                    JOIN predictions p ON fo.prediction_id = p.prediction_id
                    WHERE p.mode=? AND fo.horizon=? AND fo.outcome_status='MATURED_OK' AND fo.raw_return IS NOT NULL
                    """,
                    (mode, h),
                ).fetchall()
                if rows:
                    r_arr = np.array([r[0] for r in rows], dtype=float)
                    e_arr = np.array([r[1] for r in rows if r[1] is not None], dtype=float)
                    by_h[f"H{h}"] = {
                        "count": len(rows),
                        "mean_return": round(float(np.mean(r_arr)), 5),
                        "hit_rate_pos": round(float(np.mean(r_arr > 0)), 4),
                        "mean_excess": round(float(np.mean(e_arr)), 5) if len(e_arr) else None,
                    }
                else:
                    by_h[f"H{h}"] = {"count": 0, "mean_return": None, "hit_rate_pos": None, "mean_excess": None}
        return {
            "mode": mode,
            "total_predictions": total_p,
            "total_outcomes": total_o,
            "horizons": by_h,
        }


class LivePortfolioLedgerV941:
    """Canonical stateful portfolio ledger bound strictly to immutable ForwardArchive prediction_ids."""
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS portfolios (
                    portfolio_id TEXT PRIMARY KEY,
                    role TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    holding_days INTEGER NOT NULL,
                    top_k INTEGER NOT NULL,
                    initial_capital REAL NOT NULL,
                    cost_bps REAL NOT NULL,
                    max_weight_per_symbol REAL NOT NULL,
                    cash_reuse_mode TEXT NOT NULL,
                    last_processed_day TEXT NOT NULL DEFAULT '',
                    engine_state_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    updated_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS virtual_orders (
                    order_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    portfolio_id TEXT NOT NULL,
                    order_day TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    prediction_id INTEGER NOT NULL,
                    model_id TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    recorded_utc TEXT NOT NULL,
                    UNIQUE(portfolio_id, order_day, symbol, prediction_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    trade_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    portfolio_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    prediction_id INTEGER,
                    model_id TEXT,
                    strategy_id TEXT,
                    entry_day TEXT NOT NULL,
                    exit_day TEXT NOT NULL,
                    entry_px REAL NOT NULL,
                    exit_px REAL NOT NULL,
                    pnl REAL NOT NULL,
                    ret REAL NOT NULL,
                    reason TEXT NOT NULL,
                    UNIQUE(portfolio_id, symbol, entry_day, exit_day, reason)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_equity (
                    portfolio_id TEXT NOT NULL,
                    day TEXT NOT NULL,
                    equity REAL NOT NULL,
                    cash REAL NOT NULL,
                    unsettled REAL NOT NULL,
                    market_value REAL NOT NULL,
                    positions_count INTEGER NOT NULL,
                    benchmark_close REAL,
                    mode TEXT NOT NULL,
                    PRIMARY KEY(portfolio_id, day)
                )
                """
            )
            conn.commit()

    def register_portfolio(
        self,
        portfolio_id: str,
        role: str,
        model_name: str,
        strategy_id: str,
        mode: str,
        holding_days: int = 10,
        top_k: int = CANONICAL_TOP_K,
        initial_capital: float = 1_000_000.0,
        cost_bps: float = 20.0,
        cash_reuse_mode: str = "NEXT_OPEN_T1",
        status: str = "EXPERIMENTAL_SHADOW_ONLY",
    ) -> None:
        max_w = round(1.0 / max(int(top_k), 1), 6)
        eng = CanonicalPortfolioV91(
            initial_capital=initial_capital,
            cost_bps=cost_bps,
            max_positions=int(top_k),
            max_weight_per_symbol=max_w,
            cash_reuse_mode=cash_reuse_mode,
        )
        now = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO portfolios
                (portfolio_id, role, model_name, strategy_id, mode, holding_days, top_k,
                 initial_capital, cost_bps, max_weight_per_symbol, cash_reuse_mode,
                 last_processed_day, engine_state_json, status, updated_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?, ?)
                """,
                (
                    portfolio_id, role, model_name, strategy_id, mode, int(holding_days),
                    int(top_k), float(initial_capital), float(cost_bps), max_w,
                    cash_reuse_mode, json.dumps(eng.to_state_dict()), status, now,
                ),
            )
            conn.commit()

    def step_from_archive(
        self,
        portfolio_id: str,
        t: int,
        dates: list[str],
        syms: list[str],
        O: np.ndarray,
        H: np.ndarray,
        L: np.ndarray,
        C: np.ndarray,
        archive_orders: list[dict[str, Any]],
        benchmark_close: float | None = None,
    ) -> dict[str, Any]:
        """Execute ONE session strictly from immutable ForwardArchive prediction rows."""
        for ao in archive_orders:
            if "prediction_id" not in ao or "model_id" not in ao:
                raise ValueError("Unarchived order blocked: prediction_id and model_id are required")
        day = dates[t]
        sym_to_idx = {s: i for i, s in enumerate(syms)}
        now = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            row = conn.execute(
                "SELECT holding_days, mode, last_processed_day, engine_state_json FROM portfolios WHERE portfolio_id=?",
                (portfolio_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown portfolio_id: {portfolio_id}")
            h_days, mode, last_day, state_json = row
            if last_day and day <= last_day:
                return {"status": "ALREADY_PROCESSED", "portfolio_id": portfolio_id, "day": day}

            eng = CanonicalPortfolioV91.from_state_dict(json.loads(state_json))
            held_before = {p.symbol for p in eng.positions}
            cand_indices: list[int] = []
            pred_map_for_sym: dict[str, dict[str, Any]] = {}
            for ao in archive_orders:
                if "prediction_id" not in ao or "model_id" not in ao:
                    raise ValueError("Unarchived order blocked: prediction_id and model_id are required")
                s = ao["symbol"]
                j = sym_to_idx.get(s)
                if j is None:
                    continue
                cand_indices.append(int(j))
                pred_map_for_sym[s] = ao

            step_res = eng.step_day(
                t=t, dates=dates, syms=syms, O=O, H=H, L=L, C=C,
                cand_syms=cand_indices, holding_days=int(h_days),
            )
            held_after = {p.symbol for p in eng.positions}
            opened_today = held_after - held_before

            for ao in archive_orders:
                s = ao["symbol"]
                if s in held_before:
                    ost = "ALREADY_HELD"
                elif s in opened_today:
                    ost = "FILLED"
                elif s not in sym_to_idx:
                    ost = "UNKNOWN_SYMBOL"
                else:
                    ost = "UNEXECUTED_LIMIT_CASH_OR_SLOT"
                conn.execute(
                    """
                    INSERT OR IGNORE INTO virtual_orders
                    (portfolio_id, order_day, symbol, prediction_id, model_id, strategy_id, status, recorded_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (portfolio_id, day, s, int(ao["prediction_id"]), str(ao["model_id"]), str(ao["strategy_id"]), ost, now),
                )

            for tr in step_res["new_trades"]:
                meta = conn.execute(
                    """
                    SELECT prediction_id, model_id, strategy_id
                    FROM virtual_orders
                    WHERE portfolio_id=? AND order_day=? AND symbol=? AND status='FILLED'
                    LIMIT 1
                    """,
                    (portfolio_id, tr["entry_day"], tr["symbol"]),
                ).fetchone()
                pid_val = int(meta[0]) if meta else None
                mid_val = str(meta[1]) if meta else None
                sid_val = str(meta[2]) if meta else None
                conn.execute(
                    """
                    INSERT OR IGNORE INTO trades
                    (portfolio_id, symbol, prediction_id, model_id, strategy_id, entry_day, exit_day, entry_px, exit_px, pnl, ret, reason)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        portfolio_id, tr["symbol"], pid_val, mid_val, sid_val,
                        tr["entry_day"], tr["exit_day"], tr["entry_px"], tr["exit_px"],
                        tr["pnl"], tr["ret"], tr["reason"],
                    ),
                )

            conn.execute(
                """
                INSERT OR REPLACE INTO daily_equity
                (portfolio_id, day, equity, cash, unsettled, market_value, positions_count, benchmark_close, mode)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    portfolio_id, day, round(step_res["equity"], 2), round(step_res["cash"], 2),
                    round(step_res["unsettled"], 2), round(step_res["market_value"], 2),
                    int(step_res["positions_count"]), benchmark_close, mode,
                ),
            )
            conn.execute(
                "UPDATE portfolios SET last_processed_day=?, engine_state_json=?, updated_utc=? WHERE portfolio_id=?",
                (day, json.dumps(eng.to_state_dict()), now, portfolio_id),
            )
            conn.commit()
        return {"status": "UPDATED", "portfolio_id": portfolio_id, "day": day, "equity": round(step_res["equity"], 2), "orders_received": len(archive_orders)}

    def snapshot_summary(self) -> dict[str, Any]:
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            ports = conn.execute(
                "SELECT portfolio_id, role, model_name, strategy_id, mode, holding_days, top_k, initial_capital, last_processed_day, status FROM portfolios ORDER BY role, portfolio_id"
            ).fetchall()
            out = []
            total_orders = int(conn.execute("SELECT COUNT(*) FROM virtual_orders").fetchone()[0])
            linked_trades = int(conn.execute("SELECT COUNT(*) FROM trades WHERE prediction_id IS NOT NULL").fetchone()[0])
            for pid, role, mn, sid, mode, hp, tk, init_c, lday, st in ports:
                eq_rows = conn.execute("SELECT day, equity, cash, positions_count FROM daily_equity WHERE portfolio_id=? ORDER BY day", (pid,)).fetchall()
                tr_c = int(conn.execute("SELECT COUNT(*) FROM trades WHERE portfolio_id=?", (pid,)).fetchone()[0])
                ord_c = int(conn.execute("SELECT COUNT(*) FROM virtual_orders WHERE portfolio_id=?", (pid,)).fetchone()[0])
                last_eq = float(eq_rows[-1][1]) if eq_rows else float(init_c)
                out.append({
                    "portfolio_id": pid,
                    "role": role,
                    "model_name": mn,
                    "strategy_id": sid,
                    "mode": mode,
                    "holding_days": int(hp),
                    "top_k": int(tk),
                    "latest_day": lday,
                    "latest_equity": round(last_eq, 2),
                    "total_return_pct": round((last_eq / float(init_c) - 1.0) * 100.0, 2),
                    "open_positions": int(eq_rows[-1][3]) if eq_rows else 0,
                    "orders_count": ord_c,
                    "trades_count": tr_c,
                    "equity_days": len(eq_rows),
                    "status": st,
                })
        return {
            "portfolios_count": len(out),
            "total_virtual_orders": total_orders,
            "trades_linked_to_prediction_id": linked_trades,
            "portfolios": out,
        }


def train_and_predict_causal_v941(
    panel: dict[str, Any],
    sigs: dict[str, np.ndarray],
    sig_names: list[str],
    base_score: np.ndarray,
    as_of_idx: int,
    full_data_hash: str,
    window_mode: str = "expanding",
    rolling_window: int = 504,
    embargo_sessions: int = 5,
    h_tgt: int = 10,
    top_k: int = CANONICAL_TOP_K,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Train ALL 9 existing models strictly on matured, purged, causal history up to `as_of_idx`.
    NEVER peeks at returns maturing after `as_of_idx`."""
    if window_mode not in ("expanding", "rolling"):
        raise ValueError(f"Invalid window_mode: {window_mode}")
    n_days, n_syms = panel["C"].shape
    train_end_excl = as_of_idx - h_tgt - embargo_sessions
    if train_end_excl < 100:
        raise ValueError(f"Insufficient causal training history at as_of_idx={as_of_idx}")
    train_start = 60 if window_mode == "expanding" else max(60, train_end_excl - int(rolling_window))

    # Build target matrix strictly up to `as_of_idx` (NEVER reading prices beyond as_of_idx!)
    y_mat = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    last_t = min(train_end_excl, n_days - h_tgt)
    for t in range(train_start, last_t):
        t_ent = t + 1
        t_ex = t + h_tgt
        if t_ex > as_of_idx:
            break
        o_ent = panel["O"][t_ent]
        c_ex = panel["C"][t_ex]
        bm_o = panel["bm_O"][t_ent]
        bm_c = panel["bm_C"][t_ex]
        if math.isfinite(bm_o) and bm_o > 0 and math.isfinite(bm_c):
            bm_f = bm_c / bm_o - 1.0
            ok = (o_ent > 0) & np.isfinite(o_ent) & np.isfinite(c_ex)
            y_mat[t] = np.where(ok, (c_ex / o_ent - 1.0) - bm_f, np.nan)

    feat_names = sig_names[:20]
    F = np.nan_to_num(np.stack([sigs[k] for k in feat_names], axis=-1).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    X_list, y_list, g_tr = [], [], []
    for t in range(train_start, last_t, 3):
        yt = y_mat[t]
        ok_t = np.isfinite(yt)
        if int(ok_t.sum()) >= 20:
            X_list.append(F[t, ok_t])
            y_list.append(yt[ok_t])
            g_tr.append(int(ok_t.sum()))
    X_tr = np.vstack(X_list)
    y_tr = np.concatenate(y_list)
    tr_s_day = panel["dates"][train_start]
    tr_e_day = panel["dates"][max(train_start, last_t - 1)]

    scaler = StandardScaler().fit(X_tr)
    Xs = scaler.transform(X_tr)
    X_live = F[as_of_idx]
    X_live_s = scaler.transform(X_live)

    ridge = Ridge(alpha=300.0).fit(Xs, y_tr)
    enet = ElasticNet(alpha=0.002, l1_ratio=0.5, max_iter=1500).fit(Xs, y_tr)
    ic_w = np.nan_to_num(
        np.array([stats.spearmanr(X_tr[:, j], y_tr)[0] if np.std(X_tr[:, j]) > 1e-8 else 0.0 for j in range(len(feat_names))]),
        nan=0.0,
    )

    vecs: dict[str, np.ndarray | None] = {
        "CURRENT_V89": base_score[as_of_idx].astype(np.float32),
        "EQUAL_WEIGHT_20": np.mean(X_live, axis=-1).astype(np.float32),
        "IC_WEIGHTED": (X_live @ ic_w).astype(np.float32),
        "RIDGE_H10": ridge.predict(X_live_s).astype(np.float32),
        "ELASTICNET_H10": enet.predict(X_live_s).astype(np.float32),
        "LGBM_RANKER_H10": None,
        "XGBOOST_H10": None,
    }
    errors: dict[str, str] = {}

    if lgb is not None:
        try:
            y_rel = np.zeros_like(y_tr, dtype=int)
            for q_i, q in enumerate((20, 40, 60, 80)):
                y_rel[y_tr > np.percentile(y_tr, q)] = q_i + 1
            ranker = lgb.LGBMRanker(n_estimators=60, max_depth=4, learning_rate=0.05, num_leaves=15, random_state=93, verbose=-1)
            ranker.fit(X_tr, y_rel, group=g_tr)
            vecs["LGBM_RANKER_H10"] = ranker.predict(X_live).astype(np.float32)
        except Exception as exc:
            errors["LGBM_RANKER_H10"] = str(exc)
    else:
        errors["LGBM_RANKER_H10"] = "lightgbm_not_installed"

    if xgb is not None:
        try:
            xreg = xgb.XGBRegressor(n_estimators=60, max_depth=4, learning_rate=0.05, random_state=93, verbosity=0, n_jobs=2)
            xreg.fit(X_tr, y_tr)
            vecs["XGBOOST_H10"] = xreg.predict(X_live).astype(np.float32)
        except Exception as exc:
            errors["XGBOOST_H10"] = str(exc)
    else:
        errors["XGBOOST_H10"] = "xgboost_not_installed"

    bm_r20 = float(panel["bm_C"][as_of_idx] / panel["bm_C"][as_of_idx - 20] - 1.0) if as_of_idx >= 20 and panel["bm_C"][as_of_idx - 20] > 0 else 0.0
    if bm_r20 < -0.02:
        vecs["REGIME_DYNAMIC"] = (0.6 * _zscore(vecs["CURRENT_V89"]) + 0.4 * _zscore(vecs["IC_WEIGHTED"])).astype(np.float32)
    else:
        vecs["REGIME_DYNAMIC"] = (0.5 * _zscore(vecs["RIDGE_H10"]) + 0.5 * _zscore(vecs["IC_WEIGHTED"])).astype(np.float32)

    ekeys = [k for k in ("RIDGE_H10", "IC_WEIGHTED", "CURRENT_V89", "LGBM_RANKER_H10") if vecs.get(k) is not None]
    if len(ekeys) >= 2:
        vecs["ENSEMBLE_V93"] = np.mean([_zscore(vecs[k]) for k in ekeys], axis=0).astype(np.float32)
    else:
        vecs["ENSEMBLE_V93"] = None
        errors["ENSEMBLE_V93"] = f"insufficient_components:{ekeys}"

    model_meta: dict[str, dict[str, Any]] = {}
    preds_out: dict[str, dict[str, Any]] = {}
    as_of_day = panel["dates"][as_of_idx]
    for name in EXISTING_MODELS_V941:
        mid = make_model_id_v941(name, tr_s_day, tr_e_day, window_mode, full_data_hash)
        v = vecs.get(name)
        status = "OK" if (v is not None and np.isfinite(v).any()) else "FAILED"
        err = None if status == "OK" else errors.get(name, "nonfinite_predictions")
        model_meta[name] = {
            "model_id": mid,
            "window_mode": window_mode,
            "train_start_day": tr_s_day,
            "train_end_day": tr_e_day,
            "embargo_sessions": int(embargo_sessions),
            "train_samples": int(len(y_tr)),
            "data_hash": full_data_hash,
            "status": status,
            "validation_status": "EXPERIMENTAL_SHADOW_ONLY",
            "params": {"horizon": h_tgt, "top_k": int(top_k), "window_mode": window_mode, "components": ekeys if name == "ENSEMBLE_V93" else None},
        }
        cands = []
        if status == "OK" and v is not None:
            top_idx = select_topk_causal(v, k=top_k)
            cands = [
                {
                    "rank": r + 1,
                    "symbol": panel["syms"][int(j)],
                    "score": round(float(v[int(j)]), 5),
                    "model_name": name,
                    "model_id": mid,
                }
                for r, j in enumerate(top_idx)
            ]
        preds_out[name] = {
            "model_name": name,
            "model_id": mid,
            "as_of_day": as_of_day,
            "status": status,
            "error_reason": err,
            "top_k": int(top_k),
            "train_start_day": tr_s_day,
            "train_end_day": tr_e_day,
            "validation_status": "EXPERIMENTAL_SHADOW_ONLY",
            "top_candidates": cands,
        }
    return model_meta, preds_out
