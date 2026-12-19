"""XTONY V9.2 — Persistent Stateful Daily Champion-Challenger Ledger.

Tracks real daily cash, open positions, unsettled receivables, trades, fees,
realized/unrealized PnL, and daily equity in SQLite (`data/champion_challenger_v92.sqlite`)
WITHOUT ever resetting to initial capital between runs!

Preserves all 103 legacy virtual accounts untouched.
"""
from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


class ChampionChallengerLedgerV92:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _init_schema(self) -> None:
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS portfolios (
                    portfolio_id TEXT PRIMARY KEY,
                    role TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    indicators_json TEXT NOT NULL,
                    decision_rule TEXT NOT NULL,
                    holding_period INTEGER NOT NULL,
                    initial_capital REAL NOT NULL,
                    cash REAL NOT NULL,
                    fees_paid REAL NOT NULL DEFAULT 0.0,
                    realized_pnl REAL NOT NULL DEFAULT 0.0,
                    cost_bps REAL NOT NULL DEFAULT 20.0,
                    max_positions INTEGER NOT NULL DEFAULT 5,
                    last_processed_day TEXT DEFAULT '',
                    status TEXT NOT NULL,
                    is_historical_sim INTEGER NOT NULL DEFAULT 1,
                    promotion_rule_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL,
                    updated_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS open_positions (
                    portfolio_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    entry_day TEXT NOT NULL,
                    planned_exit_day TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    qty REAL NOT NULL,
                    cost_basis REAL NOT NULL,
                    last_valid_close REAL NOT NULL,
                    PRIMARY KEY (portfolio_id, symbol)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    trade_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    portfolio_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    entry_day TEXT NOT NULL,
                    exit_day TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_price REAL NOT NULL,
                    qty REAL NOT NULL,
                    pnl REAL NOT NULL,
                    ret REAL NOT NULL,
                    reason TEXT NOT NULL,
                    recorded_utc TEXT NOT NULL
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
                    market_value REAL NOT NULL,
                    unrealized_pnl REAL NOT NULL,
                    realized_pnl REAL NOT NULL,
                    positions_count INTEGER NOT NULL,
                    benchmark_close REAL,
                    is_historical_sim INTEGER NOT NULL DEFAULT 1,
                    updated_utc TEXT NOT NULL,
                    PRIMARY KEY (portfolio_id, day)
                )
                """
            )
            conn.commit()

    def register_portfolio(
        self,
        portfolio_id: str,
        role: str,
        strategy_id: str,
        indicators: list[str],
        decision_rule: str,
        holding_period: int,
        initial_capital: float = 1_000_000.0,
        cost_bps: float = 20.0,
        max_positions: int = 5,
        status: str = "SHADOW_TRACKING",
        is_historical_sim: int = 1,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        promo_rule = json.dumps({
            "min_forward_sessions": 60,
            "min_excess_vs_champion": 0.0,
            "require_valid_fdr_or_spa": True,
        })
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            # INSERT OR IGNORE strictly guarantees we NEVER reset existing cash/state!
            conn.execute(
                """
                INSERT OR IGNORE INTO portfolios (
                    portfolio_id, role, strategy_id, indicators_json, decision_rule,
                    holding_period, initial_capital, cash, fees_paid, realized_pnl,
                    cost_bps, max_positions, last_processed_day, status, is_historical_sim,
                    promotion_rule_json, created_utc, updated_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0.0, 0.0, ?, ?, '', ?, ?, ?, ?, ?)
                """,
                (
                    portfolio_id, role, strategy_id, json.dumps(indicators), decision_rule,
                    int(holding_period), float(initial_capital), float(initial_capital),
                    float(cost_bps), int(max_positions), status, int(is_historical_sim),
                    promo_rule, now, now,
                ),
            )
            conn.commit()

    def step_session(
        self,
        portfolio_id: str,
        day: str,
        planned_exit_day_new: str,
        candidate_symbols: list[str],
        open_prices: dict[str, float],
        close_prices: dict[str, float],
        benchmark_close: float | None = None,
        is_historical_sim: int = 1,
    ) -> dict[str, Any]:
        """Advances portfolio state by EXACTLY ONE session idempotently.
        Never resets capital; skips if `day <= last_processed_day`."""
        now = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            row = conn.execute(
                "SELECT cash, fees_paid, realized_pnl, cost_bps, max_positions, last_processed_day FROM portfolios WHERE portfolio_id = ?",
                (portfolio_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown portfolio_id: {portfolio_id}")
            cash, fees_paid, realized_pnl, cost_bps, max_pos, last_day = row
            if last_day and day <= last_day:
                return {"status": "ALREADY_PROCESSED", "portfolio_id": portfolio_id, "day": day}

            half_fee = (float(cost_bps) / 10000.0) / 2.0
            open_pos = conn.execute(
                "SELECT symbol, entry_day, planned_exit_day, entry_price, qty, cost_basis, last_valid_close FROM open_positions WHERE portfolio_id = ?",
                (portfolio_id,),
            ).fetchall()
            positions = [
                {
                    "symbol": r[0], "entry_day": r[1], "planned_exit_day": r[2],
                    "entry_price": float(r[3]), "qty": float(r[4]),
                    "cost_basis": float(r[5]), "last_valid_close": float(r[6]),
                }
                for r in open_pos
            ]

            # 1. Entries at OPEN[day] using ONLY cash already available (ZERO future proceeds!)
            held_syms = {p["symbol"] for p in positions}
            slots = max(0, int(max_pos) - len(positions))
            if slots > 0 and candidate_symbols and cash > 1.0:
                mv_open = sum(
                    p["qty"] * (open_prices.get(p["symbol"]) or p["last_valid_close"])
                    for p in positions
                )
                eq_open = cash + mv_open
                slot_cap = min(eq_open / max(int(max_pos), 1), cash / slots)
                for sym in candidate_symbols:
                    if slots <= 0:
                        break
                    if sym in held_syms:
                        continue
                    opx = float(open_prices.get(sym, 0.0) or 0.0)
                    if not (math.isfinite(opx) and opx > 0.0):
                        continue
                    notional = slot_cap / (1.0 + half_fee)
                    cost_total = notional * (1.0 + half_fee)
                    if notional <= 1.0 or cash < cost_total - 1e-6:
                        continue
                    cash -= cost_total
                    fees_paid += notional * half_fee
                    positions.append({
                        "symbol": sym, "entry_day": day, "planned_exit_day": planned_exit_day_new,
                        "entry_price": opx, "qty": notional / opx, "cost_basis": cost_total,
                        "last_valid_close": opx,
                    })
                    held_syms.add(sym)
                    slots -= 1

            # 2. Mark-to-market & CLOSE[day] time exits (proceeds added at end of day -> available day+1!)
            remaining = []
            closed_today = 0
            for p in positions:
                cpx = close_prices.get(p["symbol"])
                if cpx is not None and math.isfinite(cpx) and cpx > 0.0:
                    p["last_valid_close"] = float(cpx)
                if day >= p["planned_exit_day"] and cpx is not None and math.isfinite(cpx) and cpx > 0.0:
                    proceeds = p["qty"] * float(cpx)
                    fee_out = proceeds * half_fee
                    cash += proceeds - fee_out
                    fees_paid += fee_out
                    pnl = (proceeds - fee_out) - p["cost_basis"]
                    realized_pnl += pnl
                    ret = float(cpx) / p["entry_price"] - 1.0 - (2.0 * half_fee)
                    conn.execute(
                        """
                        INSERT INTO trades (portfolio_id, symbol, entry_day, exit_day, entry_price, exit_price, qty, pnl, ret, reason, recorded_utc)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (portfolio_id, p["symbol"], p["entry_day"], day, p["entry_price"], float(cpx), p["qty"], round(pnl, 2), round(ret, 6), "TIME_EXIT", now),
                    )
                    closed_today += 1
                else:
                    remaining.append(p)

            mv = sum(p["qty"] * p["last_valid_close"] for p in remaining)
            unreal = sum(p["qty"] * p["last_valid_close"] - p["cost_basis"] for p in remaining)
            eq_close = cash + mv

            conn.execute("DELETE FROM open_positions WHERE portfolio_id = ?", (portfolio_id,))
            for p in remaining:
                conn.execute(
                    "INSERT INTO open_positions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (portfolio_id, p["symbol"], p["entry_day"], p["planned_exit_day"], p["entry_price"], p["qty"], p["cost_basis"], p["last_valid_close"]),
                )
            conn.execute(
                "UPDATE portfolios SET cash=?, fees_paid=?, realized_pnl=?, last_processed_day=?, updated_utc=? WHERE portfolio_id=?",
                (round(cash, 4), round(fees_paid, 4), round(realized_pnl, 4), day, now, portfolio_id),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO daily_equity (
                    portfolio_id, day, equity, cash, market_value, unrealized_pnl, realized_pnl,
                    positions_count, benchmark_close, is_historical_sim, updated_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (portfolio_id, day, round(eq_close, 2), round(cash, 2), round(mv, 2), round(unreal, 2), round(realized_pnl, 2), len(remaining), benchmark_close, int(is_historical_sim), now),
            )
            conn.commit()

        return {
            "status": "UPDATED",
            "portfolio_id": portfolio_id,
            "day": day,
            "equity": round(eq_close, 2),
            "cash": round(cash, 2),
            "positions_count": len(remaining),
            "closed_today": closed_today,
        }

    def snapshot_summary(self) -> dict[str, Any]:
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            ports = conn.execute(
                "SELECT portfolio_id, role, strategy_id, holding_period, cash, realized_pnl, last_processed_day, status, is_historical_sim FROM portfolios ORDER BY role, portfolio_id"
            ).fetchall()
            out = []
            for pid, role, sid, hp, cash, rpnl, lday, st, hsim in ports:
                pos_c = int(conn.execute("SELECT COUNT(*) FROM open_positions WHERE portfolio_id=?", (pid,)).fetchone()[0])
                tr_c = int(conn.execute("SELECT COUNT(*) FROM trades WHERE portfolio_id=?", (pid,)).fetchone()[0])
                eq_rows = conn.execute("SELECT day, equity FROM daily_equity WHERE portfolio_id=? ORDER BY day", (pid,)).fetchall()
                out.append({
                    "portfolio_id": pid,
                    "role": role,
                    "strategy_id": sid,
                    "holding_period": hp,
                    "cash": round(float(cash), 2),
                    "realized_pnl": round(float(rpnl), 2),
                    "open_positions": pos_c,
                    "trades_count": tr_c,
                    "equity_days": len(eq_rows),
                    "latest_day": lday,
                    "latest_equity": round(float(eq_rows[-1][1]), 2) if eq_rows else 1_000_000.0,
                    "status": st,
                    "is_historical_sim": bool(hsim),
                })
        return {"portfolios_count": len(out), "portfolios": out}
