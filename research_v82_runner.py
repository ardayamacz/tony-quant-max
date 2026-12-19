"""XTONY V8.5 Automated Research Pipeline Runner.

Major V8.5 fixes:
  - P0 SQL FIX: Supports real market.sqlite schema (`day` column) without silent empty-DataFrame swallowing.
  - Connects ExperimentRegistry + run_adaptive_research_cycle() directly into the daily runner.
  - Reads dynamic total hypothesis count from ExperimentRegistry + market.sqlite `trials` table (no hardcoded 83253).
  - Analyzes ALL virtual portfolios (no [:40] cap) with empirical Sharpe variance tracking.
  - Enforces assert_json_finite() and allow_nan=False on every atomic JSON write.
  - Writes:
      - output/xtony/index_intel.json
      - output/xtony/portfolio_analytics.json
      - output/xtony/combo_leaderboard_v82.json  (backward-compatible filename, V8.5 schema)
      - output/xtony/adaptive_research_v85.json
Safe and non-destructive (production_changed: False).
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from combo_search_v2 import (
    build_combo_leaderboard_v84,
    evaluate_combo_walk_forward_v83,
    run_adaptive_research_cycle,
)
from experiment_registry_v84 import ExperimentRegistry
from index_intel_xtony import analyze_index_intelligence
from portfolio_analytics_xtony import (
    analyze_portfolio_correlations,
    compute_portfolio_metrics,
    pareto_frontier,
    stress_test_portfolio,
)
from stats_reliability_xtony import (
    assert_json_finite,
    audit_leakage_and_survivorship,
)

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "output" / "xtony"
DB_PATH = BASE_DIR / "data" / "market.sqlite"
REGISTRY_PATH = BASE_DIR / "data" / "experiment_registry.sqlite"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    if not assert_json_finite(payload):
        raise ValueError(f"Non-finite float (NaN/Inf) detected in {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _bars_date_column(conn: sqlite3.Connection) -> str:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(bars)").fetchall()}
    if "day" in cols:
        return "day"
    if "date" in cols:
        return "date"
    raise KeyError(f"bars table missing date/day column; found: {sorted(cols)}")


def _count_db_trials(db_path: Path) -> int:
    if not db_path.exists():
        return 0
    conn = sqlite3.connect(str(db_path))
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "trials" not in tables:
            return 0
        return int(conn.execute("SELECT COUNT(*) FROM trials").fetchone()[0])
    finally:
        conn.close()


def _load_symbol_ohlcv(db_path: Path, symbol: str) -> pd.DataFrame:
    if not db_path.exists():
        return pd.DataFrame()
    conn = sqlite3.connect(str(db_path))
    try:
        dcol = _bars_date_column(conn)
        df = pd.read_sql_query(
            f"SELECT {dcol} AS date, open, high, low, close, adj_close, volume "
            "FROM bars WHERE symbol = ? ORDER BY 1",
            conn,
            params=(symbol,),
        )
    finally:
        conn.close()
    if df.empty:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df.set_index("date").rename(
        columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
    )


def _load_universe_closes(db_path: Path, limit_days: int = 260) -> pd.DataFrame:
    if not db_path.exists():
        return pd.DataFrame()
    conn = sqlite3.connect(str(db_path))
    try:
        dcol = _bars_date_column(conn)
        df = pd.read_sql_query(
            f"SELECT {dcol} AS date, symbol, adj_close FROM bars WHERE symbol != 'XU100.IS' ORDER BY 1",
            conn,
        )
    finally:
        conn.close()
    if df.empty:
        return pd.DataFrame()
    piv = df.pivot_table(index="date", columns="symbol", values="adj_close", aggfunc="last")
    piv.index = pd.to_datetime(piv.index).strftime("%Y-%m-%d")
    return piv.sort_index().tail(limit_days)


def run_index_intel(db_path: Path = DB_PATH, out_dir: Path = OUT_DIR) -> dict[str, Any]:
    bench = _load_symbol_ohlcv(db_path, "XU100.IS")
    closes = _load_universe_closes(db_path)
    result = analyze_index_intelligence(bench, closes_df=closes if not closes.empty else None)
    payload = {
        "version": "index-intel-v8.5",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "production_changed": False,
        "bars_loaded": int(len(bench)),
        "universe_symbols_loaded": int(closes.shape[1]) if not closes.empty else 0,
        **result,
    }
    _write_json(out_dir / "index_intel.json", payload)
    return payload


def run_portfolio_analytics(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    league = _read_json(out_dir / "league.json")
    health = _read_json(out_dir / "health.json")
    accounts = league.get("accounts", {}) if isinstance(league, dict) else {}
    scoreboard = league.get("scoreboard", []) if isinstance(league, dict) else []

    cov = None
    if health and health.get("requested"):
        cov = float(health.get("fresh", 0)) / max(int(health["requested"]), 1) * 100.0

    audit = audit_leakage_and_survivorship(has_delisted=False, universe_coverage_pct=cov)

    if not accounts:
        payload = {
            "version": "portfolio-analytics-v8.5",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "status": "INSUFFICIENT_DATA",
            "production_changed": False,
            "audit": audit,
            "n_accounts": 0,
            "n_analyzed": 0,
            "pareto": [],
            "correlations": {"status": "INSUFFICIENT_DATA"},
            "top_metrics": {},
            "stress_sample": {},
            "empirical_sharpe_variance": None,
            "dsr_variance_source": "INSUFFICIENT_DATA",
        }
        _write_json(out_dir / "portfolio_analytics.json", payload)
        return payload

    pareto = pareto_frontier(scoreboard, return_key="total_net", dd_key="max_drawdown")

    ret_dict: dict[str, pd.Series] = {}
    top_metrics: dict[str, Any] = {}
    stress_sample: dict[str, Any] = {}
    sharpes: list[float] = []

    # Analyze ALL virtual portfolios (no [:40] cap)
    for name, acc in accounts.items():
        sess = acc.get("sessions", [])
        if len(sess) >= 10:
            eq_s = pd.Series({s["day"]: float(s["equity"]) for s in sess}).sort_index()
            ret_s = eq_s.pct_change().dropna()
            if len(ret_s) >= 10:
                ret_dict[name] = ret_s
                m = compute_portfolio_metrics(ret_s.to_numpy())
                top_metrics[name] = m
                if isinstance(m.get("sharpe"), (int, float)) and math.isfinite(float(m["sharpe"])):
                    sharpes.append(float(m["sharpe"]))
                if name == "BASE" or (not stress_sample and len(ret_s) >= 20):
                    stress_sample[name] = stress_test_portfolio(ret_s.to_numpy())

    emp_var = float(np.var(sharpes, ddof=1)) if len(sharpes) >= 5 else None
    var_source = "EMPIRICAL" if emp_var is not None else "APPROXIMATE_1_OVER_N"

    # Date-aligned pairwise correlation (no zero-fill!)
    corr_res = (
        analyze_portfolio_correlations(pd.DataFrame(ret_dict).dropna(how="all"))
        if len(ret_dict) >= 2
        else {"status": "INSUFFICIENT_DATA"}
    )

    payload = {
        "version": "portfolio-analytics-v8.5",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "OK" if top_metrics else "INSUFFICIENT_DATA",
        "production_changed": False,
        "audit": audit,
        "n_accounts": len(accounts),
        "n_analyzed": len(top_metrics),
        "empirical_sharpe_variance": round(emp_var, 6) if emp_var is not None else None,
        "dsr_variance_source": var_source,
        "pareto": [
            {
                "strategy": p.get("strategy"),
                "total_net": p.get("total_net"),
                "max_drawdown": p.get("max_drawdown"),
                "days": p.get("days"),
            }
            for p in pareto
        ],
        "correlations": corr_res,
        "top_metrics": top_metrics,
        "stress_sample": stress_sample,
    }
    _write_json(out_dir / "portfolio_analytics.json", payload)
    return payload


def _dynamic_total_trials(replay: dict[str, Any], registry: ExperimentRegistry, db_path: Path) -> dict[str, Any]:
    replay_rules = int(replay.get("rules_count", 0) or 0) if isinstance(replay, dict) else 0
    reg_total = int(registry.get_summary_counts().get("total_created", 0))
    db_trials = _count_db_trials(db_path)
    total = max(replay_rules + reg_total, db_trials + reg_total, reg_total, 1)
    return {
        "replay_rules_count": replay_rules,
        "registry_experiments": reg_total,
        "market_db_trials": db_trials,
        "effective_total_trials": total,
        "source": "DYNAMIC_REGISTRY_PLUS_REPLAY_PLUS_DB",
    }


def run_combo_leaderboard(
    out_dir: Path = OUT_DIR,
    registry: ExperimentRegistry | None = None,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    replay = _read_json(out_dir / "combo_replay.json")
    reg = registry or ExperimentRegistry(REGISTRY_PATH)
    trials_info = _dynamic_total_trials(replay, reg, db_path)
    total_trials = trials_info["effective_total_trials"]

    if isinstance(replay, dict) and isinstance(replay.get("leaderboard_v84"), dict):
        lb = dict(replay["leaderboard_v84"])
        lb["version"] = "combo-leaderboard-v8.5"
        lb["generated_utc"] = datetime.now(timezone.utc).isoformat()
        lb["as_of"] = replay.get("as_of")
        lb["data_scope"] = replay.get("data_scope", "CURRENT_UNIVERSE_BACKTEST")
        lb["dynamic_trials"] = trials_info
        if isinstance(replay.get("nested_walk_forward"), dict):
            lb["nested_walk_forward"] = replay["nested_walk_forward"]
        _write_json(out_dir / "combo_leaderboard_v82.json", lb)
        return lb

    finalists = replay.get("finalists", []) if isinstance(replay, dict) else []
    records: list[dict[str, Any]] = []
    for f in finalists:
        if isinstance(f.get("walk_forward_v84"), dict):
            records.append(f["walk_forward_v84"])
            continue
        if isinstance(f.get("walk_forward_v83"), dict):
            records.append(f["walk_forward_v83"])
            continue
        daily_r = f.get("daily_returns")
        daily_m = f.get("daily_market_returns")
        inds = f.get("test", {}).get("indicators") or f.get("train", {}).get("indicators") or []
        if isinstance(daily_r, list) and isinstance(daily_m, list) and len(daily_r) >= 25:
            clean_r = [float("nan") if x is None else float(x) for x in daily_r]
            clean_m = [float("nan") if x is None else float(x) for x in daily_m]
            records.append(
                evaluate_combo_walk_forward_v83(
                    inds, clean_r, clean_m, total_trials=total_trials, already_net=True
                )
            )

    lb = build_combo_leaderboard_v84(records, total_trials=total_trials)
    lb["version"] = "combo-leaderboard-v8.5"
    lb["generated_utc"] = datetime.now(timezone.utc).isoformat()
    lb["as_of"] = replay.get("as_of") if isinstance(replay, dict) else None
    lb["data_scope"] = replay.get("data_scope", "UNKNOWN") if isinstance(replay, dict) else "UNKNOWN"
    lb["dynamic_trials"] = trials_info
    if not records:
        lb["reason"] = "DAILY_RETURN_VECTORS_MISSING_NO_FAKE_PVALUES"
    _write_json(out_dir / "combo_leaderboard_v82.json", lb)
    return lb


def run_adaptive_engine_step(
    out_dir: Path = OUT_DIR,
    registry_path: Path = REGISTRY_PATH,
    db_path: Path = DB_PATH,
    max_new_experiments: int = 8,
) -> dict[str, Any]:
    """V8.6: Connects ExperimentRegistry + persistent queue + REAL dynamic backtest executor.
    Drains previously queued PENDING/QUEUED experiments FIRST, then executes new cross-family
    combinations (including combinations NOT in fixed RULES) against real market.sqlite bars.
    NEVER counts QUEUED/PENDING experiments as tested_new/completed_new."""
    from adaptive_executor_v86 import RealBacktestCache, run_adaptive_execution_batch

    reg = ExperimentRegistry(registry_path)
    replay = _read_json(out_dir / "combo_replay.json")
    as_of = str(replay.get("as_of") or "latest")

    # Seed cross-family dynamic combinations (including 2, 3, 4-indicator combos)
    candidate_specs = [
        {"indicators": ["RSI 14", "ADX 14"], "decision_rule": "AND", "priority": 2.0, "generation_method": "V86_CROSS_FAMILY_2"},
        {"indicators": ["MACD", "OBV"], "decision_rule": "AND", "priority": 1.9, "generation_method": "V86_CROSS_FAMILY_2"},
        {"indicators": ["RSI 14", "Supertrend 10/3", "OBV"], "decision_rule": "MAJORITY", "priority": 1.8, "generation_method": "V87_CROSS_FAMILY_3"},
        {"indicators": ["ADX 14", "ICHIMOKU", "CMF 20"], "decision_rule": "MAJORITY", "priority": 1.7, "generation_method": "V86_CROSS_FAMILY_3"},
        {"indicators": ["EMA 20", "RSI 14", "ATR 14", "OBV"], "decision_rule": "MAJORITY", "priority": 1.6, "generation_method": "V86_CROSS_FAMILY_4"},
        {"indicators": ["STOCH", "ADX 14", "CMF 20"], "decision_rule": "MAJORITY", "priority": 1.5, "generation_method": "V86_CROSS_FAMILY_3"},
        {"indicators": ["CCI 20", "SMA 50", "MFI 14"], "decision_rule": "MAJORITY", "priority": 1.4, "generation_method": "V86_CROSS_FAMILY_3"},
        {"indicators": ["WILLR", "EMA 50", "OBV"], "decision_rule": "OR", "priority": 1.2, "generation_method": "V86_CROSS_FAMILY_3"},
    ]

    cache = RealBacktestCache(db_path=db_path, max_symbols=100, lookback_days=500)
    batch = run_adaptive_execution_batch(
        registry=reg,
        cache=cache,
        candidate_specs=candidate_specs,
        max_execute=max(int(max_new_experiments), 8),
        data_version=f"bist-{as_of}",
    )
    payload = {
        "version": "adaptive-research-v8.6",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "as_of": as_of,
        "production_changed": False,
        "market_db_trials": _count_db_trials(db_path),
        **batch,
    }
    payload["version"] = "adaptive-research-v8.7"
    _write_json(out_dir / "adaptive_research_v87.json", payload)
    _write_json(out_dir / "adaptive_research_v86.json", payload)
    _write_json(out_dir / "adaptive_research_v85.json", payload)
    return payload


def run_forward_archive_sync(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    """V8.6: Connects ForwardArchive directly into the daily runner (append-only, hash-chained)."""
    from forward_archive_v84 import ForwardArchive

    fa_path = BASE_DIR / "data" / "forward_archive.sqlite"
    fa = ForwardArchive(fa_path)
    latest = _read_json(out_dir / "latest.json")
    as_of = str(latest.get("session") or latest.get("as_of") or "")
    picks = latest.get("picks") or latest.get("candidates") or latest.get("rows") or []

    appended = 0
    if isinstance(picks, list) and as_of:
        for row in picks[:20]:
            if not isinstance(row, dict) or not row.get("symbol"):
                continue
            fa.append_signal({
                "data_date": as_of,
                "symbol": str(row["symbol"]),
                "strategy_id": str(row.get("strategy") or "CHAMPION_BASE"),
                "indicators": row.get("indicators") if isinstance(row.get("indicators"), list) else [],
                "score": row.get("score"),
                "predicted_direction": "LONG",
                "holding_period": int(row.get("holding_period") or 1),
                "entry_assumption": "NEXT_OPEN",
                "exit_assumption": "HOLDING_CLOSE",
                "cost_bps": 20.0,
            })
            appended += 1

    # V8.7: Auto-resolve pending signals whose exit date exists in data/market.sqlite
    resolved_this_run = 0
    if DB_PATH.exists():
        import sqlite3 as _sq
        with _sq.connect(str(DB_PATH)) as _conn:
            _dcol = _bars_date_column(_conn)
            bm_days = [r[0] for r in _conn.execute(f"SELECT {_dcol} FROM bars WHERE symbol = 'XU100.IS' ORDER BY 1").fetchall()]
            bm_pos = {d: idx for idx, d in enumerate(bm_days)}
            with fa._connect() as fconn:
                pend = fconn.execute(
                    "SELECT s.signal_id, s.data_date, s.symbol, s.holding_period, s.cost_bps "
                    "FROM signals s LEFT JOIN outcomes o ON s.signal_id = o.signal_id "
                    "WHERE o.signal_id IS NULL"
                ).fetchall()
            for pr in pend:
                dd = str(pr["data_date"])
                if dd not in bm_pos:
                    continue
                exit_pos = bm_pos[dd] + int(pr["holding_period"])
                if exit_pos >= len(bm_days):
                    continue
                entry_day = bm_days[bm_pos[dd] + 1]
                exit_day = bm_days[exit_pos]
                sym_rows = _conn.execute(
                    f"SELECT {_dcol}, open, high, low, close FROM bars WHERE symbol = ? AND {_dcol} BETWEEN ? AND ? ORDER BY 1",
                    (str(pr["symbol"]), entry_day, exit_day),
                ).fetchall()
                bm_rows = _conn.execute(
                    f"SELECT {_dcol}, open, close FROM bars WHERE symbol = 'XU100.IS' AND {_dcol} BETWEEN ? AND ? ORDER BY 1",
                    (entry_day, exit_day),
                ).fetchall()
                if sym_rows and bm_rows and sym_rows[0][1] and bm_rows[0][1]:
                    entry_px = float(sym_rows[0][1])
                    exit_px = float(sym_rows[-1][4])
                    bm_en = float(bm_rows[0][1])
                    bm_ex = float(bm_rows[-1][2])
                    if entry_px > 0 and bm_en > 0:
                        fee = float(pr["cost_bps"]) / 10000.0
                        net_r = (exit_px / entry_px - 1.0) - fee
                        bm_r = (bm_ex / bm_en - 1.0)
                        mfe = max(float(x[2]) / entry_px - 1.0 for x in sym_rows if x[2] is not None)
                        mae = min(float(x[3]) / entry_px - 1.0 for x in sym_rows if x[3] is not None)
                        fa.resolve_outcome(str(pr["signal_id"]), exit_day, net_r, bm_r, mfe=mfe, mae=mae)
                        resolved_this_run += 1

    integrity = fa.verify_integrity()
    summary = fa.summarize_forward_performance()
    payload = {
        "version": "forward-archive-status-v8.6",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "as_of": as_of or None,
        "appended_this_run": appended,
        "resolved_this_run": resolved_this_run,
        "integrity": integrity,
        "summary": summary,
    }
    _write_json(out_dir / "forward_archive_status.json", payload)
    return payload


def main() -> None:
    t0 = time.perf_counter()
    reg = ExperimentRegistry(REGISTRY_PATH)
    idx = run_index_intel()
    pa = run_portfolio_analytics()
    ar = run_adaptive_engine_step(registry_path=REGISTRY_PATH)
    cl = run_combo_leaderboard(registry=reg)
    fa = run_forward_archive_sync()
    elapsed = round(time.perf_counter() - t0, 3)
    print(
        f"V8.6 runner complete in {elapsed}s | index_intel={idx.get('status')} "
        f"(bars={idx.get('bars_loaded', 0)}, syms={idx.get('universe_symbols_loaded', 0)}) "
        f"| portfolio_analytics={pa.get('status')} (analyzed={pa.get('n_analyzed', 0)}/{pa.get('n_accounts', 0)}) "
        f"| adaptive={ar.get('status')} (generated={ar.get('generated_new', 0)}, completed={ar.get('completed_new', 0)}, "
        f"failed={ar.get('failed_new', 0)}, insufficient={ar.get('insufficient_data', 0)}, "
        f"skipped={ar.get('skipped_duplicates', 0)}, supported={ar.get('statistically_supported', 0)}, "
        f"dsr_var={ar.get('dynamic_fdr', {}).get('dsr_variance_source')}) "
        f"| forward_archive={fa.get('integrity', {}).get('status')} (appended={fa.get('appended_this_run', 0)}) "
        f"| combo_leaderboard={cl.get('status')} (trials={cl.get('dynamic_trials', {}).get('effective_total_trials', 0)})"
    )


if __name__ == "__main__":
    main()
