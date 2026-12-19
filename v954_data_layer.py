"""XTONY V9.5.4 — Point-in-Time Data Layer & 960,683-Bar Anomaly Audit.

Preserves raw `bars` untouched in `data/market.sqlite` and adds:
  - `corporate_actions` table (detected extreme jumps classified strictly from observable data)
  - `data_quality` table (record-level quality flags, NEVER global future symbol blacklists)
  - `data_provenance` table (source, version, access timestamp)

Exports:
  - `CORPORATE_ACTIONS_AUDIT.csv`
  - `DATA_QUALITY_REPORT.csv`
"""
from __future__ import annotations

import csv
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def _classify_jump(ret: float, open_px: float, prev_close: float, close_px: float, vol: float, adj_close: float | None) -> tuple[str, str, float | None, str]:
    """Classify an extreme daily move (>25%) strictly from observable record fields.
    Returns (corp_action_type, verification_status, adj_factor, action_applied).
    NEVER fabricates verified corporate actions or synthetic prices!"""
    gap = (open_px / prev_close - 1.0) if prev_close > 0 else 0.0
    if vol <= 10.0:
        return ("ILLIQUID_EXTREME_TICK", "UNVERIFIED_LOW_VOLUME", None, "FLAGGED_RECORD_ONLY")
    if ret <= -0.45 and gap <= -0.40:
        return ("SUSPECTED_UNADJUSTED_BONUS_OR_SPLIT", "UNVERIFIED_NEEDS_KAP_CHECK", None, "FLAGGED_RECORD_ONLY")
    if ret >= 0.45 and gap >= 0.40:
        return ("SUSPECTED_UNADJUSTED_REVERSE_SPLIT_OR_CORP_ACTION", "UNVERIFIED_NEEDS_KAP_CHECK", None, "FLAGGED_RECORD_ONLY")
    if abs(ret) >= 0.25 and abs(gap) < 0.15:
        return ("EXTREME_INTRADAY_OR_DATA_SPIKE", "UNVERIFIED_NEEDS_KAP_CHECK", None, "FLAGGED_RECORD_ONLY")
    return ("EXTREME_GAP_OR_REGIME_MOVE", "UNVERIFIED_NEEDS_KAP_CHECK", None, "FLAGGED_RECORD_ONLY")


def build_data_layer(repo: Path) -> dict[str, Any]:
    db_path = repo / "data" / "market.sqlite"
    con = sqlite3.connect(str(db_path))
    now_utc = datetime.now(timezone.utc).isoformat()
    try:
        # Ensure new PIT data layer tables exist WITHOUT touching raw `bars`
        con.execute("""
            CREATE TABLE IF NOT EXISTS data_provenance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                version TEXT,
                source TEXT,
                ingested_utc TEXT,
                total_symbols INTEGER,
                total_bars INTEGER,
                date_min TEXT,
                date_max TEXT,
                notes TEXT
            )
        """)
        con.execute("DROP TABLE IF EXISTS corporate_actions")
        con.execute("""
            CREATE TABLE corporate_actions (
                symbol TEXT,
                day TEXT,
                prev_close REAL,
                open_px REAL,
                close_px REAL,
                adj_close REAL,
                volume REAL,
                daily_ret_pct REAL,
                corp_action_type TEXT,
                adj_factor REAL,
                source TEXT,
                verification_status TEXT,
                action_applied TEXT,
                PRIMARY KEY (symbol, day)
            )
        """)
        con.execute("DROP TABLE IF EXISTS data_quality")
        con.execute("""
            CREATE TABLE data_quality (
                symbol TEXT,
                day TEXT,
                is_ohlc_valid INTEGER,
                is_volume_positive INTEGER,
                has_extreme_move_25pct INTEGER,
                is_unverified_anomaly INTEGER,
                quality_status TEXT,
                PRIMARY KEY (symbol, day)
            )
        """)

        meta = con.execute("SELECT COUNT(DISTINCT symbol), COUNT(*), MIN(day), MAX(day) FROM bars").fetchone()
        n_syms, n_bars, d_min, d_max = int(meta[0]), int(meta[1]), str(meta[2]), str(meta[3])
        dup_cnt = int(con.execute("SELECT COUNT(*) FROM (SELECT symbol, day, COUNT(*) c FROM bars GROUP BY symbol, day HAVING c > 1)").fetchone()[0])

        rows = con.execute(
            "SELECT symbol, day, open, high, low, close, volume, adj_close, source FROM bars ORDER BY symbol, day"
        ).fetchall()

        ca_records: list[tuple[Any, ...]] = []
        ca_csv_rows: list[dict[str, Any]] = []
        dq_records: list[tuple[Any, ...]] = []
        sym_stats: dict[str, dict[str, Any]] = {}

        prev_sym = None
        prev_c = None
        invalid_ohlc_cnt = 0
        zero_vol_cnt = 0
        extreme_cnt = 0
        adj_diff_cnt = 0
        ext_syms: set[str] = set()

        for sym, day, o, h, l, c, v, adj_c, src in rows:
            ohlc_ok = (
                o is not None and h is not None and l is not None and c is not None
                and math.isfinite(o) and math.isfinite(h) and math.isfinite(l) and math.isfinite(c)
                and o > 0 and h > 0 and l > 0 and c > 0 and h >= l
            )
            vol_ok = v is not None and math.isfinite(v) and v > 0
            if not ohlc_ok:
                invalid_ohlc_cnt += 1
            if not vol_ok:
                zero_vol_cnt += 1
            if adj_c is not None and c is not None and c > 0 and abs(adj_c - c) / c > 0.05:
                adj_diff_cnt += 1

            st = sym_stats.setdefault(sym, {
                "symbol": sym,
                "first_day": day,
                "last_day": day,
                "bars": 0,
                "invalid_ohlc": 0,
                "zero_vol_bars": 0,
                "extreme_moves_25pct": 0,
                "max_abs_daily_ret_pct": 0.0,
            })
            st["last_day"] = day
            st["bars"] += 1
            if not ohlc_ok:
                st["invalid_ohlc"] += 1
            if not vol_ok:
                st["zero_vol_bars"] += 1

            is_ext = 0
            q_status = "OK" if (ohlc_ok and vol_ok) else ("ZERO_VOLUME" if ohlc_ok else "INVALID_OHLC")
            if sym == prev_sym and prev_c is not None and prev_c > 0 and ohlc_ok:
                ret = float(c) / float(prev_c) - 1.0
                if abs(ret) * 100.0 > st["max_abs_daily_ret_pct"]:
                    st["max_abs_daily_ret_pct"] = round(abs(ret) * 100.0, 2)
                if abs(ret) > 0.25 and sym != "XU100.IS":
                    is_ext = 1
                    extreme_cnt += 1
                    st["extreme_moves_25pct"] += 1
                    ext_syms.add(sym)
                    q_status = "UNVERIFIED_EXTREME_MOVE"
                    ca_type, ver_status, adj_f, action = _classify_jump(ret, float(o), float(prev_c), float(c), float(v or 0.0), adj_c)
                    ca_records.append((sym, day, float(prev_c), float(o), float(c), adj_c, float(v or 0.0), round(ret * 100.0, 2), ca_type, adj_f, str(src), ver_status, action))
                    ca_csv_rows.append({
                        "symbol": sym,
                        "day": day,
                        "prev_close": round(float(prev_c), 6),
                        "open_px": round(float(o), 6),
                        "close_px": round(float(c), 6),
                        "adj_close": round(float(adj_c), 6) if adj_c is not None else "",
                        "volume": round(float(v or 0.0), 2),
                        "daily_ret_pct": round(ret * 100.0, 2),
                        "corp_action_type": ca_type,
                        "adj_factor": "" if adj_f is None else adj_f,
                        "source": str(src),
                        "verification_status": ver_status,
                        "action_applied": action,
                    })

            dq_records.append((sym, day, 1 if ohlc_ok else 0, 1 if vol_ok else 0, is_ext, is_ext, q_status))
            prev_sym = sym
            prev_c = c if ohlc_ok else None

        con.executemany(
            "INSERT INTO corporate_actions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", ca_records
        )
        con.executemany(
            "INSERT INTO data_quality VALUES (?,?,?,?,?,?,?)", dq_records
        )
        con.execute(
            "INSERT INTO data_provenance (version, source, ingested_utc, total_symbols, total_bars, date_min, date_max, notes) VALUES (?,?,?,?,?,?,?,?)",
            (
                "XTONY-V9.5.4-PIT-LAYER",
                "yahoo_finance_v8_existing_archive",
                now_utc,
                n_syms,
                n_bars,
                d_min,
                d_max,
                "Raw bars preserved unchanged; record-level data_quality & unverified corporate_actions flagged; no fabricated adjustments.",
            ),
        )
        con.commit()
    finally:
        con.close()

    # Export CSVs to repo root (requested deliverables) AND output/xtony/v954_audit/
    out_dir = repo / "output" / "xtony" / "v954_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    ca_csv_rows.sort(key=lambda r: abs(r["daily_ret_pct"]), reverse=True)
    for target in (repo / "CORPORATE_ACTIONS_AUDIT.csv", out_dir / "CORPORATE_ACTIONS_AUDIT.csv"):
        with target.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ca_csv_rows[0].keys()))
            w.writeheader()
            w.writerows(ca_csv_rows)

    dq_rows = sorted(sym_stats.values(), key=lambda x: (x["extreme_moves_25pct"], x["max_abs_daily_ret_pct"]), reverse=True)
    for target in (repo / "DATA_QUALITY_REPORT.csv", out_dir / "DATA_QUALITY_REPORT.csv"):
        with target.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(dq_rows[0].keys()))
            w.writeheader()
            w.writerows(dq_rows)

    # Breakdown by classification
    by_type: dict[str, int] = {}
    for r in ca_csv_rows:
        by_type[r["corp_action_type"]] = by_type.get(r["corp_action_type"], 0) + 1

    summary = {
        "version": "XTONY-V9.5.4-DATA-LAYER",
        "generated_utc": now_utc,
        "total_symbols_in_db": n_syms,
        "total_bars_audited": n_bars,
        "date_range": [d_min, d_max],
        "duplicate_symbol_day_rows": dup_cnt,
        "invalid_ohlc_bars": invalid_ohlc_cnt,
        "zero_volume_bars": zero_vol_cnt,
        "adj_close_diff_gt_5pct_bars": adj_diff_cnt,
        "extreme_move_bars_gt_25pct": extreme_cnt,
        "extreme_move_symbols_count": len(ext_syms),
        "verified_external_kap_adjustments": 0,
        "unverified_flagged_records": extreme_cnt,
        "classification_breakdown": by_type,
        "survivorship_bias_status": "PRESENT_PARTIAL_UNIVERSE (current 575 active symbols; delisted BIST history unavailable from free local archive)",
    }
    (out_dir / "data_layer_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = build_data_layer(Path(__file__).resolve().parent)
    print(json.dumps(s, indent=2, ensure_ascii=False))
