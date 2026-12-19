"""XTONY QUANT MAX V9.7.4 — Idempotent Daily Production Workflow Runner.
NOTE: This environment does not provide external cron/scheduler access.
This script is runnable on demand and idempotent across repeated invocations.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import Any

from v972_packet3_ml_and_packet4_prod import resolve_last_completed_bist_session

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


def run_daily_check(dry_run: bool = True) -> dict[str, Any]:
    session_day = resolve_last_completed_bist_session()
    con_m = sqlite3.connect(f"file:{DATA_DIR / 'market.sqlite'}?mode=ro", uri=True)
    b_cnt = con_m.execute("SELECT COUNT(*) FROM bars").fetchone()[0]
    dq_cnt = con_m.execute("SELECT COUNT(*) FROM data_quality").fetchone()[0]
    max_day = con_m.execute("SELECT MAX(day) FROM bars").fetchone()[0]
    con_m.close()

    con_957 = sqlite3.connect(f"file:{DATA_DIR / 'v957_challengers_forward.sqlite'}?mode=ro", uri=True)
    tf_counts = dict(con_957.execute("SELECT provenance, COUNT(*) FROM v971_true_forward_h1_settlements GROUP BY provenance").fetchall())
    con_957.close()

    con_l = sqlite3.connect(f"file:{DATA_DIR / 'v974_learning.sqlite'}?mode=ro", uri=True)
    n_cats = con_l.execute("SELECT COUNT(*) FROM error_categories").fetchone()[0]
    n_hyps = con_l.execute("SELECT COUNT(*) FROM learning_hypotheses").fetchone()[0]
    con_l.close()

    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dry_run": dry_run,
        "resolved_last_bist_session": session_day,
        "market_max_day": max_day,
        "bars_count": int(b_cnt),
        "data_quality_count": int(dq_cnt),
        "db_parity_ok": bool(b_cnt == dq_cnt),
        "true_forward_pre_open_settled": int(tf_counts.get("TRUE_FORWARD_PRE_OPEN", 0)),
        "post_open_archived_separately": int(tf_counts.get("POST_OPEN_NOT_TRUE_FORWARD", 0)),
        "learning_error_categories": int(n_cats),
        "learning_hypotheses": int(n_hyps),
        "external_scheduler_active": False,
        "champion_promoted": 0,
    }


if __name__ == "__main__":
    print(json.dumps(run_daily_check(dry_run=True), ensure_ascii=False, indent=2))
