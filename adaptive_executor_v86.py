"""XTONY V8.7 — Leak-Free Real Dynamic Combination Backtest Executor.

Fixes every P0 backtest integrity bug found in the V8.6 independent audit:
  1. ZERO future-return leakage: candidate selection uses ONLY signal-date data
     (NEVER `np.isfinite(ret_mat[i])`). Unexecutable next-session trades are logged
     as UNEXECUTABLE_TRADE and NEVER backfilled with another stock.
  2. TRUE cross-sectional Top-K ranking: selects highest-scoring stocks using causal
     relative strength, momentum, and liquidity (deterministic tie-break by symbol),
     NEVER matrix-order `sel[:max_positions]`. Symbol permutation invariant!
  3. EXACT indicator ID matching: removes fuzzy substring guessing and fails closed
     (`INVALID_INDICATOR_SPEC`) if ANY requested indicator is unrecognized.
  4. MATCHED benchmark timing: compares stock open-to-close return against benchmark
     open-to-close return (keeps close-to-close separately for reference).
  5. REAL causal liquidity score: computed from lagged 20-day median turnover, zero-vol
     penalty, and Amihud illiquidity proxy — ZERO hardcoded `0.8`.
  6. Cost-sensitivity breakdown: reports gross return + net returns at
     (0, 5, 10, 15, 20, 30, 50, 100 bps) round-trip.
  7. Full-universe expansion: defaults to max_symbols=100, lookback_days=500.
  8. Real multi-fold purged walk-forward OOS + two-stage empirical DSR calculation.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd

from combo_search_v2 import build_purged_folds, score_strategy_v84
from experiment_registry_v84 import ExperimentRegistry
from indicators_xtony import calculate
from portfolio_analytics_xtony import compute_portfolio_metrics
from research_features import indicator_votes
from stats_reliability_xtony import (
    benjamini_hochberg_fdr,
    benjamini_yekutieli_fdr,
    deflated_sharpe_ratio,
    hac_newey_west_tstat,
)

COST_SCENARIOS_BPS = (0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0)


@contextmanager
def _open_sqlite(db_path: Path) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        yield conn
    finally:
        conn.close()


def _detect_date_col(conn: sqlite3.Connection) -> str:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(bars)").fetchall()}
    if "day" in cols:
        return "day"
    if "date" in cols:
        return "date"
    raise KeyError(f"bars table missing date/day column; found {sorted(cols)}")


def _compute_causal_liquidity_score(
    turnover_20d: float | None,
    zero_vol_ratio: float | None,
    amihud_20d: float | None,
) -> float | None:
    """Computes real liquidity score in [0, 1] strictly from causal lagged stats.
    Returns None (never a fake constant like 0.8) when inputs are missing."""
    if turnover_20d is None or not math.isfinite(turnover_20d) or turnover_20d <= 0.0:
        return None
    # Log-turnover scaling: 1M TRY -> ~0.0, 10M -> ~0.33, 100M -> ~0.67, 1B -> ~1.0
    t_score = min(max((math.log10(turnover_20d) - 6.0) / 3.0, 0.0), 1.0)
    zv_pen = 0.0 if (zero_vol_ratio is None or not math.isfinite(zero_vol_ratio)) else min(max(zero_vol_ratio, 0.0), 1.0)
    am_pen = 0.0
    if amihud_20d is not None and math.isfinite(amihud_20d) and amihud_20d > 0.0:
        am_pen = min(max(amihud_20d * 1e7, 0.0), 0.35)
    return round(min(max(t_score * (1.0 - 0.5 * zv_pen) - am_pen, 0.0), 1.0), 4)


class RealBacktestCache:
    """Loads real market.sqlite OHLCV and caches strictly causal features & votes per symbol."""

    def __init__(
        self,
        db_path: Path | str,
        benchmark: str = "XU100.IS",
        max_symbols: int = 100,
        lookback_days: int = 500,
    ) -> None:
        self.db_path = Path(db_path)
        self.benchmark = benchmark
        self.max_symbols = int(max_symbols)
        self.lookback_days = int(lookback_days)
        self.dates: list[str] = []
        self.mkt_open_to_close: np.ndarray = np.array([], dtype=float)
        self.mkt_close_to_close: np.ndarray = np.array([], dtype=float)
        self.sym_votes: dict[str, pd.DataFrame] = {}
        self.sym_next_ret_o2c: dict[str, np.ndarray] = {}
        self.sym_signal_score: dict[str, np.ndarray] = {}
        self.sym_liquidity: dict[str, np.ndarray] = {}
        self.vote_columns: list[str] = []
        self._loaded = False

    def load(self) -> dict[str, Any]:
        if self._loaded:
            return {"status": "OK", "symbols": len(self.sym_votes), "days": len(self.dates)}
        if not self.db_path.exists():
            return {"status": "INSUFFICIENT_DATA", "reason": "db_missing"}

        t0 = time.perf_counter()
        with _open_sqlite(self.db_path) as conn:
            dcol = _detect_date_col(conn)
            bm = pd.read_sql_query(
                f"SELECT {dcol} AS day, open, high, low, close, adj_close, volume "
                "FROM bars WHERE symbol = ? ORDER BY 1",
                conn,
                params=(self.benchmark,),
            )
            if bm.empty or len(bm) < 60:
                return {"status": "INSUFFICIENT_DATA", "reason": "benchmark_too_short"}
            bm = bm.tail(self.lookback_days + 30).reset_index(drop=True)
            bm_idx = pd.Index(bm["day"].astype(str), name="day")
            bm_adj = pd.Series(bm["adj_close"].to_numpy(dtype=float), index=bm_idx)
            bm_open = pd.Series(bm["open"].to_numpy(dtype=float), index=bm_idx)
            bm_close = pd.Series(bm["close"].to_numpy(dtype=float), index=bm_idx)
            bm_c2c = bm_adj.pct_change(fill_method=None)
            bm_20d = bm_adj.pct_change(20, fill_method=None)

            min_day = str(bm_idx[0])
            sym_rows = conn.execute(
                f"SELECT symbol, COUNT(*) AS cnt FROM bars "
                f"WHERE symbol != ? AND {dcol} >= ? GROUP BY symbol ORDER BY cnt DESC LIMIT ?",
                (self.benchmark, min_day, self.max_symbols),
            ).fetchall()
            syms = [str(r[0]) for r in sym_rows if int(r[1]) >= 40]

            raw_dfs: dict[str, pd.DataFrame] = {}
            for sym in syms:
                df = pd.read_sql_query(
                    f"SELECT {dcol} AS day, open, high, low, close, adj_close, volume "
                    f"FROM bars WHERE symbol = ? AND {dcol} >= ? ORDER BY 1",
                    conn,
                    params=(sym, min_day),
                )
                if len(df) >= 40:
                    raw_dfs[sym] = df.set_index(df["day"].astype(str)).reindex(bm_idx)

        eval_dates = list(bm_idx[-min(self.lookback_days, len(bm_idx) - 25) - 1 : -1])
        self.dates = eval_dates

        mkt_o2c = np.full(len(eval_dates), np.nan, dtype=float)
        mkt_c2c = np.full(len(eval_dates), np.nan, dtype=float)
        for i, dt in enumerate(eval_dates):
            pos = bm_idx.get_loc(dt)
            if pos + 1 >= len(bm_idx):
                continue
            o1 = float(bm_open.iloc[pos + 1])
            c1 = float(bm_close.iloc[pos + 1])
            if math.isfinite(o1) and math.isfinite(c1) and o1 > 0:
                mkt_o2c[i] = (c1 / o1) - 1.0
            c2c_val = float(bm_c2c.iloc[pos + 1])
            if math.isfinite(c2c_val):
                mkt_c2c[i] = c2c_val
        self.mkt_open_to_close = mkt_o2c
        self.mkt_close_to_close = mkt_c2c

        loaded_syms = 0
        for sym, f in raw_dfs.items():
            try:
                avail = f["adj_close"].notna()
                if int(avail.sum()) < 40:
                    continue
                parts = [
                    calculate(t)
                    for _, t in f[avail].groupby((~avail).cumsum()[avail])
                    if len(t) >= 2
                ]
                if not parts:
                    continue
                ind_df = pd.concat(parts).reindex(bm_idx)
                vf = indicator_votes(ind_df)
                if not self.vote_columns:
                    self.vote_columns = list(vf.columns)

                adj = f["adj_close"].astype(float)
                cl = f["close"].astype(float)
                op = f["open"].astype(float)
                hi = f["high"].astype(float)
                lo = f["low"].astype(float)
                vol = f["volume"].astype(float)

                # STRICTLY CAUSAL signal-date features (use ONLY data <= dt)
                ret1 = adj.pct_change(fill_method=None)
                ret20 = adj.pct_change(20, fill_method=None)
                rel20 = ret20 - bm_20d
                daily_turn = cl * vol
                med_turn20 = daily_turn.rolling(20, min_periods=10).median()
                zv_ratio20 = (vol <= 0).astype(float).rolling(20, min_periods=10).mean()
                amihud20 = (ret1.abs() / daily_turn.replace(0.0, np.nan)).rolling(20, min_periods=10).mean()

                nxt_rets = np.full(len(eval_dates), np.nan, dtype=float)
                sig_scores = np.full(len(eval_dates), np.nan, dtype=float)
                liq_scores = np.full(len(eval_dates), np.nan, dtype=float)

                for i, dt in enumerate(eval_dates):
                    pos = bm_idx.get_loc(dt)
                    # Causal signal-date score
                    r1_t = float(ret1.iloc[pos])
                    r20_t = float(rel20.iloc[pos])
                    liq_t = _compute_causal_liquidity_score(
                        float(med_turn20.iloc[pos]) if pd.notna(med_turn20.iloc[pos]) else None,
                        float(zv_ratio20.iloc[pos]) if pd.notna(zv_ratio20.iloc[pos]) else None,
                        float(amihud20.iloc[pos]) if pd.notna(amihud20.iloc[pos]) else None,
                    )
                    if liq_t is not None:
                        liq_scores[i] = liq_t
                    if math.isfinite(r1_t) and math.isfinite(r20_t):
                        # Higher relative strength + positive signal-day momentum + real liquidity
                        sig_scores[i] = r20_t * 100.0 + r1_t * 50.0 + ((liq_t or 0.0) * 10.0)

                    # Realized next-session open->close return (NOT used during selection!)
                    if pos + 1 < len(bm_idx):
                        o1, c1, h1, l1 = float(op.iloc[pos + 1]), float(cl.iloc[pos + 1]), float(hi.iloc[pos + 1]), float(lo.iloc[pos + 1])
                        if (
                            math.isfinite(o1) and math.isfinite(c1) and o1 > 0
                            and math.isfinite(h1) and math.isfinite(l1) and h1 != l1
                        ):
                            nxt_rets[i] = (c1 / o1) - 1.0

                self.sym_votes[sym] = vf.reindex(eval_dates).fillna(False)
                self.sym_next_ret_o2c[sym] = nxt_rets
                self.sym_signal_score[sym] = sig_scores
                self.sym_liquidity[sym] = liq_scores
                loaded_syms += 1
            except Exception:
                continue

        self._loaded = True
        return {
            "status": "OK" if loaded_syms > 0 else "INSUFFICIENT_DATA",
            "symbols": loaded_syms,
            "days": len(self.dates),
            "vote_columns": len(self.vote_columns),
            "load_seconds": round(time.perf_counter() - t0, 3),
        }

    def resolve_indicators_exact(self, names: Sequence[str]) -> tuple[list[str], list[str]]:
        """EXACT deterministic matching only (zero fuzzy guessing, zero silent dropping).
        Returns (resolved_columns, missing_names)."""
        if not self.vote_columns:
            return [], list(names)
        upper_map = {c.strip().upper(): c for c in self.vote_columns}
        resolved: list[str] = []
        missing: list[str] = []
        for raw in names:
            key = str(raw).strip().upper()
            if key in upper_map:
                col = upper_map[key]
                if col not in resolved:
                    resolved.append(col)
            else:
                missing.append(str(raw))
        return resolved, missing

    def select_candidates_causal(
        self,
        day_idx: int,
        trig_row: np.ndarray,
        score_row: np.ndarray,
        symbols: Sequence[str],
        max_positions: int = 5,
    ) -> list[int]:
        """Strictly causal cross-sectional Top-K selector.
        NEVER accesses next-session returns or validity.
        Deterministic tie-breaking: (-score, symbol). Permutation-invariant!"""
        cands = []
        for j in range(len(symbols)):
            if not bool(trig_row[j]):
                continue
            sc = float(score_row[j])
            if not math.isfinite(sc):
                continue
            cands.append((j, -sc, symbols[j]))
        cands.sort(key=lambda x: (x[1], x[2]))
        return [x[0] for x in cands[:max_positions]]

    def backtest_combination(
        self,
        indicators: Sequence[str],
        decision_rule: str = "AND",
        cost_bps: float = 20.0,
        max_positions: int = 5,
        symbols_override: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Runs a STRICTLY CAUSAL historical backtest for ANY exact indicator combination."""
        if not self._loaded:
            info = self.load()
            if info.get("status") != "OK":
                return {"status": "INSUFFICIENT_DATA", "reason": info.get("reason", "cache_load_failed")}

        cols, missing = self.resolve_indicators_exact(indicators)
        if missing:
            return {
                "status": "INVALID_INDICATOR_SPEC",
                "reason": f"unrecognized_indicators:{missing}",
                "resolved_indicator_ids": cols,
                "missing_indicators": missing,
            }
        if not cols:
            return {"status": "INVALID_INDICATOR_SPEC", "reason": "empty_indicators"}

        syms = list(symbols_override) if symbols_override is not None else sorted(self.sym_votes.keys())
        n_days = len(self.dates)
        n_syms = len(syms)
        if n_syms == 0 or n_days < 60:
            return {"status": "INSUFFICIENT_DATA", "reason": "empty_universe_or_short_history"}

        rule = str(decision_rule).upper()
        need = len(cols) if rule == "AND" else (1 if rule == "OR" else (len(cols) // 2 + 1))

        trig = np.zeros((n_days, n_syms), dtype=bool)
        score_mat = np.full((n_days, n_syms), np.nan, dtype=float)
        ret_mat = np.full((n_days, n_syms), np.nan, dtype=float)
        liq_mat = np.full((n_days, n_syms), np.nan, dtype=float)

        for j, sym in enumerate(syms):
            vf = self.sym_votes[sym]
            votes = vf[cols].to_numpy(dtype=np.int8).sum(axis=1)
            trig[:, j] = votes >= need
            score_mat[:, j] = self.sym_signal_score[sym]
            ret_mat[:, j] = self.sym_next_ret_o2c[sym]
            liq_mat[:, j] = self.sym_liquidity[sym]

        fee = float(cost_bps) / 10000.0
        daily_gross = np.zeros(n_days, dtype=float)
        daily_net = np.zeros(n_days, dtype=float)
        daily_state: list[str] = []
        selected_symbols_by_day: dict[str, list[str]] = {}
        liq_vals_used: list[float] = []
        trades_count = 0
        unexecutable_count = 0
        cash_days = 0
        daily_exec_count = np.zeros(n_days, dtype=int)
        daily_sel_count = np.zeros(n_days, dtype=int)
        daily_unexec_count = np.zeros(n_days, dtype=int)

        for i in range(n_days):
            # STRICTLY CAUSAL selection — ZERO lookahead into ret_mat[i]
            sel = self.select_candidates_causal(i, trig[i], score_mat[i], syms, max_positions=max_positions)
            selected_symbols_by_day[self.dates[i]] = [syms[j] for j in sel]
            if not sel:
                daily_state.append("CASH_NO_SIGNAL")
                cash_days += 1
                continue

            n_sel = len(sel)
            daily_sel_count[i] = n_sel
            exec_gross = []
            day_unexec = 0
            for j in sel:
                if math.isfinite(liq_mat[i, j]):
                    liq_vals_used.append(float(liq_mat[i, j]))
                rv = float(ret_mat[i, j])
                if math.isfinite(rv):
                    exec_gross.append(rv)
                    trades_count += 1
                else:
                    unexecutable_count += 1
                    day_unexec += 1

            daily_exec_count[i] = len(exec_gross)
            daily_unexec_count[i] = day_unexec

            if not exec_gross:
                daily_state.append("UNEXECUTABLE_TRADE")
                continue

            # V8.8 CASH ACCOUNTING: unexecuted slots remain in cash (0.0 return, 0.0 fee).
            # Never redistribute unexecuted capital into executed trades via np.mean(exec_gross).
            g_port = float(sum(exec_gross)) / float(n_sel)
            n_port = (float(sum(exec_gross)) - fee * float(len(exec_gross))) / float(n_sel)
            daily_gross[i] = g_port
            daily_net[i] = n_port
            daily_state.append("VALID_RETURN" if day_unexec == 0 else "PARTIAL_CASH")

        if trades_count < 15:
            return {
                "status": "INSUFFICIENT_DATA",
                "reason": f"too_few_trades:{trades_count}",
                "trades_count": trades_count,
                "unexecutable_count": unexecutable_count,
                "resolved_indicator_ids": cols,
            }

        # Multi-fold purged walk-forward OOS (non-overlapping outer folds)
        folds = build_purged_folds(n_days, train_size=min(120, n_days // 3), test_size=min(40, n_days // 6), purge=1)
        if not folds:
            split = int(n_days * 0.6)
            oos_idx = list(range(split + 1, n_days))
        else:
            oos_idx = []
            for f in folds:
                oos_idx.extend(range(f["test_start"], f["test_end"]))
            oos_idx = sorted(set(oos_idx))

        oos_g = daily_gross[oos_idx]
        oos_r = daily_net[oos_idx]
        oos_m = self.mkt_open_to_close[oos_idx]  # MATCHED open-to-close benchmark!
        oos_dates = [self.dates[k] for k in oos_idx]
        oos_states = [daily_state[k] for k in oos_idx]

        # V8.8 separate trade counters (never conflate total trades with OOS sessions!)
        oos_set = set(oos_idx)
        train_idx = [k for k in range(oos_idx[0]) if k not in oos_set]
        train_trades = int(daily_exec_count[train_idx].sum()) if train_idx else 0
        oos_trades = int(daily_exec_count[oos_idx].sum())
        unexecutable_oos_trades = int(daily_unexec_count[oos_idx].sum())

        # Cost sensitivity table using actual executed weight fraction per day
        oos_sel_c = daily_sel_count[oos_idx]
        oos_exec_c = daily_exec_count[oos_idx]
        exec_frac = np.where(oos_sel_c > 0, oos_exec_c / np.maximum(oos_sel_c, 1), 0.0)
        active_mask = np.array([s in ("VALID_RETURN", "PARTIAL_CASH") for s in oos_states], dtype=bool)
        cost_sensitivity = {}
        for bps in COST_SCENARIOS_BPS:
            c_arr = oos_g - exec_frac * (bps / 10000.0)
            cost_sensitivity[f"{int(bps)}bps"] = round(float(np.mean(c_arr)), 6)

        port = compute_portfolio_metrics(oos_r)
        hac = hac_newey_west_tstat(oos_r)
        p_val = hac.get("p_value_hac") if hac.get("status") == "OK" else None
        sr_ann = port.get("sharpe")

        # Real fold-by-fold consistency (fraction of outer folds with positive mean net return)
        fold_means = []
        for f in folds:
            fr = daily_net[f["test_start"]:f["test_end"]]
            if len(fr) > 0:
                fold_means.append(float(np.mean(fr)))
        fold_consistency = float(np.mean([m > 0.0 for m in fold_means])) if fold_means else (1.0 if float(np.mean(oos_r)) > 0.0 else 0.0)

        valid_bm = np.isfinite(oos_m)
        down_mask = valid_bm & (oos_m <= -0.0025)
        if int(down_mask.sum()) >= 5:
            down_pos = float(np.mean(oos_r[down_mask] > 0.0))
            down_exc = float(np.mean(oos_r[down_mask] - oos_m[down_mask]))
        else:
            down_pos = 0.0
            down_exc = 0.0

        active_oos = oos_r[active_mask]
        hit_rate = float(np.mean(active_oos > 0.0)) if len(active_oos) > 0 else 0.0
        real_liq = float(np.mean(liq_vals_used)) if liq_vals_used else None

        score = score_strategy_v84({
            "down_positive_rate": down_pos,
            "down_excess": down_exc,
            "oos_hit_rate": hit_rate,
            "oos_mean_net": float(np.mean(oos_r)),
            "dsr": 0.0,  # Two-stage DSR updated after family variance is computed
            "fold_consistency": fold_consistency,
            "max_drawdown": float(port.get("max_drawdown") or 0.0),
            "liquidity_score": real_liq if real_liq is not None else 0.0,
        })

        return {
            "status": "COMPLETED",
            "resolved_indicator_ids": cols,
            "resolved_indicators": cols,
            "decision_rule": rule,
            "cost_bps": float(cost_bps),
            "benchmark_timing": "MATCHED_OPEN_TO_CLOSE",
            "trades_count": trades_count,
            "total_trades": trades_count,
            "train_trades": train_trades,
            "oos_trades": oos_trades,
            "holdout_trades": 0,
            "unexecutable_count": unexecutable_count,
            "unexecutable_oos_trades": unexecutable_oos_trades,
            "cash_days": cash_days,
            "oos_folds": len(folds),
            "oos_fold_means": [round(m, 6) for m in fold_means],
            "fold_consistency": round(fold_consistency, 4),
            "oos_sessions": len(oos_r),
            "train_dates": [self.dates[0], self.dates[oos_idx[0] - 1]],
            "oos_dates": [oos_dates[0], oos_dates[-1]],
            "oos_mean_gross": round(float(np.mean(oos_g)), 6),
            "oos_mean_net": round(float(np.mean(oos_r)), 6),
            "cost_sensitivity": cost_sensitivity,
            "down_positive_rate": round(down_pos, 4),
            "down_excess": round(down_exc, 6),
            "oos_hit_rate": round(hit_rate, 4),
            "real_liquidity_score": round(real_liq, 4) if real_liq is not None else None,
            "sharpe": float(sr_ann) if isinstance(sr_ann, (int, float)) else None,
            "sortino": float(port["sortino"]) if isinstance(port.get("sortino"), (int, float)) else None,
            "oos_max_drawdown": float(port.get("max_drawdown") or 0.0),
            "p_value": float(p_val) if isinstance(p_val, (int, float)) and 0.0 <= float(p_val) <= 1.0 else None,
            "p_value_method": "HAC_NEWEY_WEST_OOS_ONLY",
            "dsr": None,
            "dsr_variance_source": "PENDING_FAMILY_STAGE2",
            "score_v84": float(score),
            "daily_dates": oos_dates,
            "daily_returns": [round(float(x), 6) for x in oos_r],
            "selected_symbols_sample": {d: selected_symbols_by_day[d] for d in oos_dates[-3:]},
        }


def run_adaptive_execution_batch(
    registry: ExperimentRegistry,
    cache: RealBacktestCache,
    candidate_specs: Sequence[dict[str, Any]] | None = None,
    max_execute: int = 12,
    data_version: str = "bist-v8.7",
) -> dict[str, Any]:
    """V8.7 two-stage adaptive execution:
    Stage 1: Drain persistent queue + execute leak-free exact-ID backtests on real data.
    Stage 2: Compute empirical Sharpe variance across completed family -> REAL DSR + BH/BY FDR."""
    t0 = time.perf_counter()
    load_info = cache.load()
    if load_info.get("status") != "OK":
        return {"status": "INSUFFICIENT_DATA", "reason": load_info.get("reason", "cache_failed"), "completed_new": 0}

    generated_new = 0
    queued_new = 0
    skipped_duplicates = 0

    for spec in (candidate_specs or []):
        full_spec = dict(spec)
        full_spec.setdefault("data_version", data_version)
        full_spec.setdefault("decision_rule", "MAJORITY")
        full_spec.setdefault("generation_method", "ADAPTIVE_V87")
        _, is_new = registry.enqueue(full_spec, priority=float(full_spec.get("priority", 1.0)))
        if is_new:
            generated_new += 1
            queued_new += 1
        else:
            skipped_duplicates += 1

    queue = registry.fetch_pending_queue(limit=max_execute, max_retries=3)
    started_new = 0
    completed_new = 0
    failed_new = 0
    insufficient_data = 0
    executed_records: list[dict[str, Any]] = []

    for item in queue:
        exp_id = item["experiment_id"]
        registry.mark_running(exp_id)
        started_new += 1
        try:
            res = cache.backtest_combination(
                indicators=item["indicators"],
                decision_rule=item.get("decision_rule", "MAJORITY"),
                cost_bps=float(item.get("cost_bps", 20.0)),
            )
            st = res.get("status")
            if st == "COMPLETED":
                registry.record({
                    **item,
                    "experiment_id": exp_id,
                    "indicators": res["resolved_indicator_ids"],
                    "net_return": res["oos_mean_net"],
                    "excess_return": res["down_excess"],
                    "hit_rate": res["oos_hit_rate"],
                    "sharpe": res["sharpe"],
                    "sortino": res["sortino"],
                    "max_drawdown": res["oos_max_drawdown"],
                    "dsr": None,
                    "p_value": res["p_value"],
                    "train_dates": res["train_dates"],
                    "oos_dates": res["oos_dates"],
                    "trades_count": res["trades_count"],
                    "status": "COMPLETED",
                    "failure_reason": None,
                })
                completed_new += 1
                executed_records.append({"experiment_id": exp_id, **res})
            elif st == "INVALID_INDICATOR_SPEC":
                registry.record({
                    **item,
                    "experiment_id": exp_id,
                    "status": "INVALID_DATA",
                    "failure_reason": res.get("reason", "invalid_indicator_spec"),
                })
                insufficient_data += 1
            else:
                registry.record({
                    **item,
                    "experiment_id": exp_id,
                    "status": "INSUFFICIENT_DATA",
                    "failure_reason": res.get("reason", "insufficient_data"),
                })
                insufficient_data += 1
        except Exception as exc:
            registry.mark_failed(exp_id, f"{type(exc).__name__}: {exc}")
            failed_new += 1

    # Stage 2: Empirical Sharpe variance + real DSR + dynamic BH/BY FDR across ALL completed hypotheses
    completed_rows = registry.fetch_all_completed_pvalues()
    sharpes = [
        float(r["sharpe"])
        for r in completed_rows
        if isinstance(r.get("sharpe"), (int, float)) and math.isfinite(float(r["sharpe"]))
    ]
    n_fam = len(completed_rows)
    emp_var = float(np.var(sharpes, ddof=1)) if len(sharpes) >= 5 else None
    var_source = (
        "EMPIRICAL" if len(sharpes) >= 10
        else ("EMPIRICAL_UNCERTAIN" if len(sharpes) >= 5 else "APPROXIMATE_1_OVER_N")
    )

    # V8.8: Convert annualized Sharpe variance -> per-period scale (divide by 252) inside DSR
    # AND persist updated DSR/BH/BY/score back into ExperimentRegistry.
    emp_var_per_period = (emp_var / 252.0) if emp_var is not None else None
    for rec in executed_records:
        dsr_res = deflated_sharpe_ratio(
            rec["daily_returns"],
            n_trials=max(1, n_fam),
            variance_of_trials=emp_var,
            periods_per_year=252,
            variance_scale="annualized",
        )
        rec["dsr"] = dsr_res.get("dsr") if isinstance(dsr_res, dict) else None
        rec["dsr_variance_source"] = dsr_res.get("variance_source", var_source) if isinstance(dsr_res, dict) else var_source
        rec["dsr_n_trials"] = max(1, n_fam)
        rec["score_v84"] = float(score_strategy_v84({
            "down_positive_rate": rec.get("down_positive_rate", 0.0),
            "down_excess": rec.get("down_excess", 0.0),
            "oos_hit_rate": rec.get("oos_hit_rate", 0.0),
            "oos_mean_net": rec.get("oos_mean_net", 0.0),
            "dsr": rec["dsr"] if rec["dsr"] is not None else 0.0,
            "fold_consistency": rec.get("fold_consistency", 0.0),
            "max_drawdown": rec.get("oos_max_drawdown", 0.0),
            "liquidity_score": rec.get("real_liquidity_score") or 0.0,
        }))

    fdr_summary: dict[str, Any] = {
        "valid_p_count": n_fam,
        "bh_survivors": 0,
        "by_survivors": 0,
        "consensus_survivors": 0,
        "empirical_sharpe_variance": round(emp_var, 6) if emp_var is not None else None,
        "dsr_variance_source": var_source,
    }
    if completed_rows:
        pvals = [float(r["p_value"]) for r in completed_rows]
        bh = benjamini_hochberg_fdr(pvals, alpha=0.05, total_hypotheses=n_fam)
        by = benjamini_yekutieli_fdr(pvals, alpha=0.05, total_hypotheses=n_fam)
        if bh.get("status") == "OK" and by.get("status") == "OK":
            fdr_summary["bh_survivors"] = int(sum(1 for x in bh["rejected"] if x))
            fdr_summary["by_survivors"] = int(sum(1 for x in by["rejected"] if x))
            fdr_summary["consensus_survivors"] = int(
                sum(1 for a, b in zip(bh["rejected"], by["rejected"]) if a and b)
            )
            fdr_summary["bh_adjusted_sample"] = [round(float(x), 6) for x in bh["adjusted_p"][:5]]
            fdr_summary["by_adjusted_sample"] = [round(float(x), 6) for x in by["adjusted_p"][:5]]
            fdr_summary["empirical_sharpe_variance_per_period"] = round(emp_var_per_period, 8) if emp_var_per_period is not None else None
            exec_by_id = {r["experiment_id"]: r for r in executed_records}
            updates = []
            for row, bh_p, by_p, bh_r, by_r in zip(
                completed_rows, bh["adjusted_p"], by["adjusted_p"], bh["rejected"], by["rejected"]
            ):
                eid = row["experiment_id"]
                ex = exec_by_id.get(eid)
                updates.append({
                    "experiment_id": eid,
                    "dsr": ex.get("dsr") if ex else row.get("dsr"),
                    "dsr_variance_source": ex.get("dsr_variance_source") if ex else None,
                    "dsr_n_trials": max(1, n_fam),
                    "fdr_family": "ADAPTIVE_GLOBAL_V88",
                    "bh_adjusted_p": float(bh_p),
                    "by_adjusted_p": float(by_p),
                    "bh_reject": bool(bh_r),
                    "by_reject": bool(by_r),
                    "score_v84": ex.get("score_v84") if ex else None,
                    "status": "STATISTICALLY_SUPPORTED" if (bh_r and by_r) else "COMPLETED",
                })
            registry.bulk_update_stats(updates)

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "status": "OK",
        "version": "adaptive-executor-v8.7",
        "elapsed_seconds": elapsed,
        "completed_per_second": round(completed_new / elapsed, 3) if elapsed > 0 else 0.0,
        "cache_info": load_info,
        "generated_new": generated_new,
        "queued_new": queued_new,
        "started_new": started_new,
        "completed_new": completed_new,
        "tested_new": completed_new,
        "failed_new": failed_new,
        "insufficient_data": insufficient_data,
        "skipped_duplicates": skipped_duplicates,
        "statistically_supported": fdr_summary["consensus_survivors"],
        "forward_validated": 0,
        "dynamic_fdr": fdr_summary,
        "executed_sample": executed_records[:5],
        "registry_summary": registry.get_summary_counts(),
    }
