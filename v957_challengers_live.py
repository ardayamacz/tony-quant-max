"""XTONY V9.5.7 / V9.5.9 — Experimental Challenger Forward Tracker & Unified Multi-Horizon Settler.

P0 Safety Guarantees:
1. Timeliness guard: compares `created_utc` (in Europe/Istanbul) against target session open
   (`10:00:00 TRT`). Post-open forecasts are NEVER labeled `LIVE_VALID` or `PENDING_FUTURE_SESSION`
   — they are stamped `LATE_AFTER_OPEN`.
2. Immutability: SQLite triggers block `DELETE` and `UPDATE` of historical core fields
   (`signal_day`, `first_executable_day`, `model_name`, `symbol`, `score`).
3. Strict NaN preservation: missing indicator values are NEVER converted to `0.0`.
   Symbols with NaN in any required factor are excluded from selection.
4. Unified performance accounting: `challenger_horizon_outcomes` separates GROSS prediction
   return from realizable NET return (`20 bps + 5 bps` slippage per side), applies conservative
   `±9%` opening limit-up/down flags, flags DB `UNVERIFIED_*` corporate actions, and uses the
   EXACT same-interval benchmark `[bm_O[entry] -> bm_C[entry+h-1]]` across all 7 horizons
   `(1, 3, 5, 10, 15, 20, 30)`.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import warnings
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from market_rules import TZ, next_session
from v89_research_engine import compute_signals_v89
from v90_research_engine import load_panel_v90
from v954_pit_alpha_reset import _compute_clean_extra_factors, _cs_zscore_nan_safe
from v955_clean_research import _compute_ewma_vol, _compute_vol_n, _pit_eligible_mask_v955
from v956_rsi_and_forensic_research import _compute_rsi_period
from v958_execution_engine import load_corporate_actions_from_db
from v959_learning_alternatives import _mean_ic_window

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="An input array is constant")

SETTLEMENT_HORIZONS = (1, 3, 5, 10, 15, 20, 30)
ROUND_TRIP_COST_RATE = 2.0 * (20.0 + 5.0) / 10_000.0  # 50 bps (20 bps fee + 5 bps slippage per side)


def next_bist_trading_day(sig_day: str) -> str:
    """Return the first BIST trading day strictly after `sig_day` (skips weekends & official holidays)."""
    return next_session(date.fromisoformat(sig_day))


def classify_forecast_timeliness(created_utc_iso: str, sig_day: str, first_exec_day: str) -> str:
    """Classify a forecast against BIST session open (10:00 TRT) and data cutoff.

    Never allows a post-open forecast to be tagged `LIVE_VALID` or `PENDING_FUTURE_SESSION`.
    """
    if str(sig_day) >= str(first_exec_day):
        return "INVALID_CUTOFF_ORDER"
    created_dt = datetime.fromisoformat(created_utc_iso.replace("Z", "+00:00"))
    if created_dt.tzinfo is None:
        created_dt = created_dt.replace(tzinfo=timezone.utc)
    created_trt = created_dt.astimezone(TZ)
    exec_d = date.fromisoformat(first_exec_day)
    target_open_trt = datetime(exec_d.year, exec_d.month, exec_d.day, 10, 0, 0, tzinfo=TZ)
    if created_trt >= target_open_trt:
        return "LATE_AFTER_OPEN"
    return "PENDING_FUTURE_SESSION"


def _strict_nan_avg(rows: list[np.ndarray]) -> np.ndarray:
    """Element-wise average preserving NaN: if ANY input is NaN for a symbol, output is NaN."""
    stacked = np.vstack(rows).astype(np.float64)
    all_ok = np.all(np.isfinite(stacked), axis=0)
    out = np.full(stacked.shape[1], np.nan, dtype=np.float32)
    if np.any(all_ok):
        out[all_ok] = np.mean(stacked[:, all_ok], axis=0).astype(np.float32)
    return out


def _ensure_challenger_schema(con: sqlite3.Connection) -> None:
    con.execute("""
        CREATE TABLE IF NOT EXISTS challenger_forecasts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_utc TEXT,
            signal_day TEXT,
            first_executable_day TEXT,
            model_name TEXT,
            model_version TEXT,
            model_hash TEXT,
            rank_pos INTEGER,
            symbol TEXT,
            score REAL,
            status TEXT,
            UNIQUE(signal_day, model_name, symbol)
        )
    """)
    existing = {r[1] for r in con.execute("PRAGMA table_info(challenger_forecasts)")}
    migrations = [
        ("settled_utc", "TEXT"),
        ("exit_day", "TEXT"),
        ("sessions_elapsed", "INTEGER"),
        ("entry_open_raw", "REAL"),
        ("exit_close_raw", "REAL"),
        ("cum_ret_pct", "REAL"),
        ("net_est_ret_pct", "REAL"),
        ("bm_ret_pct", "REAL"),
        ("excess_ret_pct", "REAL"),
        ("net_excess_pct", "REAL"),
        ("execution_flag", "TEXT"),
        ("outcome_label", "TEXT"),
    ]
    for col, ctype in migrations:
        if col not in existing:
            con.execute(f"ALTER TABLE challenger_forecasts ADD COLUMN {col} {ctype}")

    # Immutability triggers: block deletion & core-field tampering on historical forecasts
    con.execute("""
        CREATE TRIGGER IF NOT EXISTS trg_challenger_no_delete
        BEFORE DELETE ON challenger_forecasts
        BEGIN
            SELECT RAISE(ABORT, 'IMMUTABLE_FORECAST_HISTORY: deletion prohibited');
        END;
    """)
    con.execute("""
        CREATE TRIGGER IF NOT EXISTS trg_challenger_no_core_update
        BEFORE UPDATE OF signal_day, first_executable_day, model_name, symbol, score
        ON challenger_forecasts
        BEGIN
            SELECT RAISE(ABORT, 'IMMUTABLE_FORECAST_HISTORY: core forecast fields cannot be modified');
        END;
    """)

    con.execute("""
        CREATE TABLE IF NOT EXISTS challenger_horizon_outcomes (
            forecast_id INTEGER,
            horizon_days INTEGER,
            settled_utc TEXT,
            exit_day TEXT,
            entry_open_raw REAL,
            exit_close_raw REAL,
            cum_ret_pct REAL,
            net_est_ret_pct REAL,
            bm_ret_pct REAL,
            excess_ret_pct REAL,
            net_excess_pct REAL,
            execution_flag TEXT,
            outcome_label TEXT,
            PRIMARY KEY (forecast_id, horizon_days)
        )
    """)
    hz_existing = {r[1] for r in con.execute("PRAGMA table_info(challenger_horizon_outcomes)")}
    for col, ctype in (("net_est_ret_pct", "REAL"), ("net_excess_pct", "REAL"), ("execution_flag", "TEXT")):
        if col not in hz_existing:
            con.execute(f"ALTER TABLE challenger_horizon_outcomes ADD COLUMN {col} {ctype}")


def settle_challenger_forecasts(
    db_path: Path,
    dates: list[str],
    syms: list[str],
    O_raw: np.ndarray,
    C_raw: np.ndarray,
    bm_O: np.ndarray | None,
    bm_C: np.ndarray,
    horizon_days: int = 20,
    horizons: tuple[int, ...] = SETTLEMENT_HORIZONS,
    unverified_ca_flags: set[tuple[int, int]] | None = None,
) -> dict[str, int]:
    """Automatically settle all challenger_forecasts across 1/3/5/10/15/20/30 trading days.

    Separates GROSS forecast return from NET realizable return (50 bps round-trip + limit/CA flags).
    """
    counts = {
        "checked": 0, "settled_final": 0, "open_in_progress": 0,
        "still_pending": 0, "missing_symbol": 0, "horizon_rows_written": 0,
        "blocked_limit_up": 0, "carried_limit_down": 0, "unverified_ca_hits": 0,
    }
    if not Path(db_path).exists():
        return counts
    sym_to_idx = {s: i for i, s in enumerate(syms)}
    now_utc = datetime.now(timezone.utc).isoformat()
    con = sqlite3.connect(str(db_path))
    try:
        _ensure_challenger_schema(con)
        rows = con.execute(
            "SELECT id, first_executable_day, symbol, status FROM challenger_forecasts"
        ).fetchall()
        for rid, exec_day, sym, cur_status in rows:
            counts["checked"] += 1
            si = sym_to_idx.get(sym)
            if si is None:
                counts["missing_symbol"] += 1
                continue
            entry_idx = next((i for i, d in enumerate(dates) if d >= str(exec_day)), None)
            if entry_idx is None:
                counts["still_pending"] += 1
                continue

            o_px = float(O_raw[entry_idx, si])
            prev_c = float(C_raw[entry_idx - 1, si]) if entry_idx > 0 else float("nan")
            entry_limit_up = bool(math.isfinite(prev_c) and prev_c > 0 and math.isfinite(o_px) and (o_px / prev_c - 1.0) >= 0.09)
            bm_entry = (
                float(bm_O[entry_idx])
                if (bm_O is not None and math.isfinite(float(bm_O[entry_idx])) and float(bm_O[entry_idx]) > 0)
                else float(bm_C[entry_idx])
            )
            sessions_elapsed = len(dates) - entry_idx

            for h in horizons:
                if sessions_elapsed < h:
                    continue
                h_exit_idx = entry_idx + h - 1
                c_h = float(C_raw[h_exit_idx, si])
                if not (math.isfinite(o_px) and o_px > 0 and math.isfinite(c_h) and c_h > 0):
                    continue
                prev_exit_c = float(C_raw[h_exit_idx - 1, si]) if h_exit_idx > 0 else float("nan")
                exit_limit_down = bool(math.isfinite(prev_exit_c) and prev_exit_c > 0 and (c_h / prev_exit_c - 1.0) <= -0.09)
                ca_hit = bool(unverified_ca_flags and any((si, di) in unverified_ca_flags for di in range(entry_idx, h_exit_idx + 1)))

                exec_flag = "OK"
                if entry_limit_up:
                    exec_flag = "BLOCKED_LIMIT_UP"
                    counts["blocked_limit_up"] += 1
                elif exit_limit_down:
                    exec_flag = "CARRIED_LIMIT_DOWN"
                    counts["carried_limit_down"] += 1
                elif ca_hit:
                    exec_flag = "UNVERIFIED_CA_FLAG"
                    counts["unverified_ca_hits"] += 1

                gross_ret_h = (c_h / o_px - 1.0) * 100.0
                net_ret_h = ((1.0 + gross_ret_h / 100.0) * (1.0 - ROUND_TRIP_COST_RATE) - 1.0) * 100.0
                bm_h = float(bm_C[h_exit_idx])
                if math.isfinite(bm_entry) and bm_entry > 0 and math.isfinite(bm_h) and bm_h > 0:
                    bm_ret_h = (bm_h / bm_entry - 1.0) * 100.0
                    gross_exc_h = gross_ret_h - bm_ret_h
                    net_exc_h = net_ret_h - bm_ret_h
                    lbl_h = "OUTPERFORM" if net_exc_h > 0 else "UNDERPERFORM"
                else:
                    bm_ret_h, gross_exc_h, net_exc_h, lbl_h = None, None, None, "NO_BM"
                cur = con.execute(
                    """INSERT OR IGNORE INTO challenger_horizon_outcomes
                       (forecast_id, horizon_days, settled_utc, exit_day, entry_open_raw, exit_close_raw,
                        cum_ret_pct, net_est_ret_pct, bm_ret_pct, excess_ret_pct, net_excess_pct,
                        execution_flag, outcome_label)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        rid, h, now_utc, dates[h_exit_idx], round(o_px, 4), round(c_h, 4),
                        round(gross_ret_h, 3), round(net_ret_h, 3),
                        round(bm_ret_h, 3) if bm_ret_h is not None else None,
                        round(gross_exc_h, 3) if gross_exc_h is not None else None,
                        round(net_exc_h, 3) if net_exc_h is not None else None,
                        exec_flag, lbl_h,
                    ),
                )
                counts["horizon_rows_written"] += cur.rowcount

            if cur_status in (None, "PENDING_FUTURE_SESSION", "OPEN_IN_PROGRESS", "PENDING_INCOMPLETE_SESSION"):
                if sessions_elapsed >= horizon_days:
                    exit_idx = entry_idx + horizon_days - 1
                    new_status = f"SETTLED_D{horizon_days}"
                    counts["settled_final"] += 1
                else:
                    exit_idx = len(dates) - 1
                    new_status = "OPEN_IN_PROGRESS"
                    counts["open_in_progress"] += 1
                c_px = float(C_raw[exit_idx, si])
                if not (math.isfinite(o_px) and o_px > 0 and math.isfinite(c_px) and c_px > 0):
                    con.execute(
                        "UPDATE challenger_forecasts SET status=?, settled_utc=?, sessions_elapsed=?, execution_flag=?, outcome_label=? WHERE id=?",
                        ("DATA_UNAVAILABLE", now_utc, sessions_elapsed, "MISSING_OHLC", "MISSING_OHLC", rid),
                    )
                    continue
                ca_hit_p = bool(unverified_ca_flags and any((si, di) in unverified_ca_flags for di in range(entry_idx, exit_idx + 1)))
                exec_flag_p = "BLOCKED_LIMIT_UP" if entry_limit_up else ("UNVERIFIED_CA_FLAG" if ca_hit_p else "OK")
                cum_ret = (c_px / o_px - 1.0) * 100.0
                net_ret = ((1.0 + cum_ret / 100.0) * (1.0 - ROUND_TRIP_COST_RATE) - 1.0) * 100.0
                bm_exit = float(bm_C[exit_idx])
                if math.isfinite(bm_entry) and bm_entry > 0 and math.isfinite(bm_exit) and bm_exit > 0:
                    bm_ret = (bm_exit / bm_entry - 1.0) * 100.0
                    exc_ret = cum_ret - bm_ret
                    net_exc = net_ret - bm_ret
                    label = "OUTPERFORM" if net_exc > 0 else "UNDERPERFORM"
                else:
                    bm_ret, exc_ret, net_exc, label = None, None, None, "NO_BM"
                con.execute(
                    """UPDATE challenger_forecasts
                       SET status=?, settled_utc=?, exit_day=?, sessions_elapsed=?,
                           entry_open_raw=?, exit_close_raw=?, cum_ret_pct=?, net_est_ret_pct=?,
                           bm_ret_pct=?, excess_ret_pct=?, net_excess_pct=?, execution_flag=?, outcome_label=?
                       WHERE id=?""",
                    (
                        new_status, now_utc, dates[exit_idx], sessions_elapsed,
                        round(o_px, 4), round(c_px, 4), round(cum_ret, 3), round(net_ret, 3),
                        round(bm_ret, 3) if bm_ret is not None else None,
                        round(exc_ret, 3) if exc_ret is not None else None,
                        round(net_exc, 3) if net_exc is not None else None,
                        exec_flag_p, label, rid,
                    ),
                )
        con.commit()
    finally:
        con.close()
    return counts


def main() -> None:
    repo = Path(__file__).resolve().parent
    db_mkt = repo / "data" / "market.sqlite"
    now_utc = datetime.now(timezone.utc).isoformat()
    panel = load_panel_v90(db_mkt)
    O_raw = np.asarray(panel["O_raw"], dtype=np.float64)
    C_raw = np.asarray(panel["C_raw"], dtype=np.float64)
    C_adj = np.asarray(panel["C"], dtype=np.float64)
    raw_tv = np.asarray(panel["raw_turnover"], dtype=np.float64)
    q_ok = np.asarray(panel["quality_ok"], dtype=bool)
    bm_O = np.asarray(panel["bm_O"], dtype=np.float64) if "bm_O" in panel else None
    bm_C = np.asarray(panel["bm_C"], dtype=np.float64)
    dates, syms = panel["dates"], panel["syms"]
    t_sig = len(dates) - 1
    sig_day = dates[t_sig]
    next_exec_day = next_bist_trading_day(sig_day)
    timeliness_status = classify_forecast_timeliness(now_utc, sig_day, next_exec_day)

    _, unverified_flags, _ = load_corporate_actions_from_db(db_mkt, dates, syms)
    out_db = repo / "data" / "v957_challengers_forward.sqlite"
    settle_stats = settle_challenger_forecasts(
        out_db, dates, syms, O_raw, C_raw, bm_O, bm_C,
        horizon_days=20, unverified_ca_flags=unverified_flags,
    )

    _, base_mats, _, _ = compute_signals_v89(panel)
    extra = _compute_clean_extra_factors(panel)
    rsi14 = _compute_rsi_period(C_raw, 14)

    z_lv20 = _cs_zscore_nan_safe(extra["LOW_VOL_20"])
    z_lv15 = _cs_zscore_nan_safe(_compute_vol_n(C_adj, 15))
    z_lv25 = _cs_zscore_nan_safe(_compute_vol_n(C_adj, 25))
    z_lv30 = _cs_zscore_nan_safe(_compute_vol_n(C_adj, 30))
    z_lv10 = _cs_zscore_nan_safe(_compute_vol_n(C_adj, 10))
    z_ewma = _cs_zscore_nan_safe(_compute_ewma_vol(C_adj, 0.94))
    z_rs20 = _cs_zscore_nan_safe(extra["RS_20"])
    z_mom20 = _cs_zscore_nan_safe(extra["MOM_20"])
    z_overext = _cs_zscore_nan_safe(base_mats["OVEREXT_FILTER"])
    z_lowatr = _cs_zscore_nan_safe(base_mats["LOW_ATR_PCT"])
    z_ema = _cs_zscore_nan_safe(base_mats["EMA20_GT_EMA50"])
    z_macd = _cs_zscore_nan_safe(base_mats["MACD_POS"])
    z_vpdiv = _cs_zscore_nan_safe(base_mats["VOL_PRICE_DIV"])
    z_cmf = _cs_zscore_nan_safe(base_mats["CMF_POS"])

    combo = ((z_overext + z_lowatr + z_ema + z_lv20) / 4.0).astype(np.float32)
    eq_w6 = ((z_lv20 + z_overext + z_lowatr + z_ema + z_macd + z_rs20) / 6.0).astype(np.float32)
    corr_pruned = (0.45 * z_lv20 + 0.30 * z_overext + 0.25 * z_ema).astype(np.float32)
    new_h20_r3 = (0.38 * z_lv25 + 0.32 * z_lv15 + 0.30 * z_ema).astype(np.float32)
    m_rsi80 = np.isfinite(rsi14) & (rsi14 < 80.0)

    ma60 = float(np.nanmean(bm_C[t_sig - 59 : t_sig + 1]))
    d_reg = bm_C[t_sig] / ma60 - 1.0 if ma60 > 0 else 0.0
    if d_reg <= -0.03:
        reg_row = (0.50 * z_lv20[t_sig] + 0.30 * z_lowatr[t_sig] + 0.20 * z_overext[t_sig]).astype(np.float32)
    elif d_reg >= 0.03:
        reg_row = (0.35 * z_lv20[t_sig] + 0.25 * z_overext[t_sig] + 0.20 * z_ema[t_sig] + 0.20 * z_rs20[t_sig]).astype(np.float32)
    else:
        reg_row = combo[t_sig]

    pool = {
        "LOW_EWMA_VOL_94": z_ewma, "LOW_VOL_30": z_lv30, "LOW_VOL_20": z_lv20, "LOW_VOL_10": z_lv10,
        "OVEREXT_FILTER": z_overext, "LOW_ATR_PCT": z_lowatr, "EMA20_GT_EMA50": z_ema, "MACD_POS": z_macd,
        "RS_20": z_rs20, "MOM_20": z_mom20, "VOL_PRICE_DIV": z_vpdiv, "CMF_POS": z_cmf,
    }
    bm_r1 = np.full(len(bm_C), np.nan)
    bm_r1[1:] = bm_C[1:] / np.where(bm_C[:-1] > 0, bm_C[:-1], np.nan) - 1.0

    def _adaptive_row(down_only: bool) -> tuple[np.ndarray, list[str]]:
        sc = [(_mean_ic_window(mat, O_raw, C_raw, raw_tv, q_ok, bm_r1, t_sig, 252, down_only), nm) for nm, mat in pool.items()]
        sc.sort(key=lambda x: -x[0])
        top3 = [nm for _, nm in sc[:3]]
        # STRICT NaN preservation (ZERO np.nan_to_num -> 0.0!)
        row = _strict_nan_avg([pool[nm][t_sig] for nm in top3])
        return row, top3

    ad_long_row, ad_long_top3 = _adaptive_row(False)
    ad_down_row, ad_down_top3 = _adaptive_row(True)
    # STRICT NaN preservation for shrinkage row
    ad_shrink_row = _strict_nan_avg([ad_long_row, corr_pruned[t_sig]])

    challengers = [
        ("EQUAL_WEIGHT_6", eq_w6[t_sig], None, "v9.5.7-eqw6"),
        ("REGIME_ADAPTIVE_V956", reg_row, None, "v9.5.7-reg"),
        ("COMBO_TOP3_PLUS_LOWVOL_RSI80", combo[t_sig], m_rsi80[t_sig], "v9.5.7-rsi80"),
        ("CORR_PRUNED_3", corr_pruned[t_sig], None, "v9.5.7-cp3"),
        ("ADAPTIVE_LONG_252D", ad_long_row, None, f"v9.5.9-ad252:{'+'.join(ad_long_top3)}"),
        ("ADAPTIVE_DOWN_ONLY_252D", ad_down_row, None, f"v9.5.9-addn252:{'+'.join(ad_down_top3)}"),
        ("ADAPTIVE_SHRINK_50", ad_shrink_row, None, "v9.5.9-adsh50"),
        ("NEW_H20_R3", new_h20_r3[t_sig], None, "v9.5.9-nh20r3"),
    ]

    con = sqlite3.connect(str(out_db))
    try:
        _ensure_challenger_schema(con)
        total_inserted = 0
        out_summary: dict[str, Any] = {}
        for mname, row, emask, mver in challengers:
            ok = _pit_eligible_mask_v955(C_raw, raw_tv, q_ok, t_sig, min_adv=5_000_000.0, min_hist=60) & np.isfinite(row)
            if emask is not None:
                ok &= emask
            idx_ok = np.where(ok)[0]
            ord_i = np.argsort(-row[idx_ok], kind="mergesort")[:5]
            picks = [(syms[int(idx_ok[i])], round(float(row[int(idx_ok[i])]), 5)) for i in ord_i]
            mhash = hashlib.sha256(f"{mname}|{mver}|{sig_day}|{picks}".encode()).hexdigest()[:16]
            for rpos, (sym, sc) in enumerate(picks, 1):
                cur = con.execute(
                    "INSERT OR IGNORE INTO challenger_forecasts (created_utc, signal_day, first_executable_day, model_name, model_version, model_hash, rank_pos, symbol, score, status) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (now_utc, sig_day, next_exec_day, mname, mver, mhash, rpos, sym, sc, timeliness_status),
                )
                total_inserted += cur.rowcount
            out_summary[mname] = [s for s, _ in picks]
        total_rows = con.execute("SELECT COUNT(*) FROM challenger_forecasts").fetchone()[0]
        con.commit()
    finally:
        con.close()

    print(f"[V9.5.9 CHALLENGERS] signal_day={sig_day} next_exec={next_exec_day} timeliness={timeliness_status} inserted={total_inserted} total_tracked={total_rows} settle={settle_stats}")
    print(json.dumps(out_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
