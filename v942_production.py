"""XTONY V9.4.2 — Temporal Integrity & Final Production Runner (`--mode live` vs `--mode replay`).

Closes ALL V9.4.1 P0 temporal & immutability gaps:
1. Preserves legacy V9.4.1 45 backdated rows WITHOUT deletion as `BACKDATED_BOOTSTRAP`.
2. Automatically checks BIST session calendar (`Europe/Istanbul` + `UTC`) via `market_rules`.
   If `data_as_of < expected_completed_session`, refuses to emit fresh predictions and reports `STALE_DATA_SKIPPED`.
3. Chronological catch-up across missed sessions with explicit `DELAYED_CATCHUP` tagging.
4. Atomic immutable Top-K `prediction_groups` with SHA-256 hash chain + SQLite triggers.
5. Database-verified Order <-> ForwardArchive execution with `rejected_orders_audit`.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from stats_reliability_xtony import assert_json_finite
from v89_research_engine import compute_signals_v89
from v90_research_engine import load_panel_v90
from v92_strategy_executor import compute_full_content_data_hash
from v93_research_and_launch import _check_universe_gap, _compute_bist100_technical, _peak_rss_mb
from v94_production_pipeline import _get_daily_scan_coverage
from v941_live_core import (
    CANONICAL_TOP_K,
    EXISTING_MODELS_V941,
    ModelRegistryV941,
    next_trading_day_str,
    train_and_predict_causal_v941,
)
from v942_temporal_core import (
    ForwardArchiveV942,
    LivePortfolioLedgerV942,
    expected_completed_bist_session,
    mode_paths_v942,
    next_executable_bist_day,
    session_open_utc_iso,
)

PORTFOLIO_MODELS = (
    ("CHAMP_CURRENT_V89", "CHAMPION", "CURRENT_V89", "STR_V942_CURR_K5_H10", 10),
    ("CHAL_ENSEMBLE_V93", "CHALLENGER", "ENSEMBLE_V93", "STR_V942_ENS_K5_H10", 10),
    ("CHAL_IC_WEIGHTED", "CHALLENGER", "IC_WEIGHTED", "STR_V942_ICW_K5_H10", 10),
    ("CHAL_RIDGE_H10", "CHALLENGER", "RIDGE_H10", "STR_V942_RDG_K5_H10", 10),
    ("CHAL_LGBM_RANKER_H10", "CHALLENGER", "LGBM_RANKER_H10", "STR_V942_LGB_K5_H10", 10),
)


def _model_prediction_coverage(preds: dict[str, dict[str, Any]], n_syms_db: int, target_univ: int) -> dict[str, Any]:
    ok_models = sum(1 for v in preds.values() if v.get("status") == "OK")
    return {
        "models_ok": ok_models,
        "models_total": len(EXISTING_MODELS_V941),
        "symbols_scored": int(n_syms_db),
        "target_universe_count": int(target_univ),
        "coverage_pct": round(100.0 * n_syms_db / max(target_univ, 1), 2),
    }


def _register_portfolios(ledger: LivePortfolioLedgerV942, mode: str) -> None:
    for pid, role, mname, sid, hp in PORTFOLIO_MODELS:
        ledger.register_portfolio(
            portfolio_id=f"{mode.upper()}_{pid}",
            role=role,
            model_name=mname,
            strategy_id=sid,
            mode=mode,
            holding_days=hp,
            top_k=CANONICAL_TOP_K,
            status="EXPERIMENTAL_SHADOW_ONLY",
        )


def _strategy_id_for_model(mname: str) -> str:
    for _pid, _role, mn, sid, _hp in PORTFOLIO_MODELS:
        if mn == mname:
            return sid
    return f"STR_V942_{mname}_K{CANONICAL_TOP_K}_H10"


def run_live(
    repo: Path,
    window_mode: str = "expanding",
    rolling_window: int = 504,
    embargo_sessions: int = 5,
    expected_session_override: str | None = None,
    now_utc_override: datetime | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    paths = mode_paths_v942(repo, "live")
    now_utc = (now_utc_override or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_iso = now_utc.isoformat()

    farch = ForwardArchiveV942(paths["forward_archive_db"])
    ledger = LivePortfolioLedgerV942(paths["portfolio_db"])
    mreg = ModelRegistryV941(paths["model_registry_db"])
    _register_portfolios(ledger, "live")

    # Preserve legacy V9.4.1 45 backdated rows WITHOUT deletion
    legacy_v941_db = repo / "data" / "live_forward_archive_v941.sqlite"
    legacy_imported = farch.import_legacy_v941_backdated(legacy_v941_db)

    panel = load_panel_v90(repo / "data" / "market.sqlite")
    n_days, n_syms = panel["C"].shape
    t_last = n_days - 1
    data_as_of = panel["dates"][t_last]

    # Automatic BIST session calendar freshness guard
    if expected_session_override:
        exp_session, cal_err = expected_session_override, None
    else:
        exp_session, cal_err = expected_completed_bist_session(now_utc)

    if cal_err is not None or not exp_session:
        fa_sum = farch.summary("live")
        cc_sum = ledger.snapshot_summary()
        payload = {
            "version": "XTONY-V9.4.3-LIVE",
            "mode": "live",
            "status": "CALENDAR_ERROR_SKIPPED",
            "generated_utc": now_iso,
            "data_as_of": data_as_of,
            "expected_session": None,
            "calendar_error": cal_err,
            "legacy_v941_backdated_imported": legacy_imported,
            "forward_archive_live": fa_sum,
            "champion_challenger_live": cc_sum,
            "reason": f"Calendar verification failed ({cal_err}); failing closed with 0 new live predictions.",
        }
        assert_json_finite(payload)
        paths["output_json"].write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[V9.4.2 LIVE] CALENDAR_ERROR_SKIPPED: {cal_err}")
        return payload

    if data_as_of != exp_session:
        mismatch_status = "STALE_DATA_SKIPPED" if data_as_of < exp_session else "INCOMPLETE_OR_FUTURE_SESSION_SKIPPED"
        fa_sum = farch.summary("live")
        cc_sum = ledger.snapshot_summary()
        hist_cov = _check_universe_gap(repo, panel)
        daily_cov = _get_daily_scan_coverage(repo)
        payload = {
            "version": "XTONY-V9.4.3-LIVE",
            "mode": "live",
            "status": mismatch_status,
            "generated_utc": now_iso,
            "data_as_of": data_as_of,
            "expected_session": exp_session,
            "calendar_timezone": "Europe/Istanbul",
            "legacy_v941_backdated_imported": legacy_imported,
            "new_live_predictions_created": 0,
            "verified_recommendations": [],
            "verified_notice": (
                "İstatistiksel olarak doğrulanmış (BY FDR + DSR) aktif öneri bulunmamaktadır (0). "
                "Eski 45 V9.4.1 tahmini silinmeden BACKDATED_BOOTSTRAP olarak sınıflandırılmıştır."
            ),
            "forward_archive_live": fa_sum,
            "champion_challenger_live": cc_sum,
            "coverage": {
                "daily_scan_coverage": daily_cov,
                "historical_research_coverage": hist_cov,
            },
            "reason": (
                f"data_as_of ({data_as_of}) != expected_completed_bist_session ({exp_session}); "
                "refusing to accept stale or incomplete session data for live predictions."
            ),
        }
        assert_json_finite(payload)
        paths["output_json"].write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[V9.4.3 LIVE] {mismatch_status}: {data_as_of} != {exp_session} | "
              f"legacy_backdated_imported={legacy_imported} | integrity_ok={fa_sum['integrity']['ok']}")
        return payload

    full_hash = compute_full_content_data_hash(panel["O"], panel["H"], panel["L"], panel["C"], panel["V"])
    names, mats, base_score, _ = compute_signals_v89(panel)
    sigs = {k: np.nan_to_num(np.asarray(mats[k], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0) for k in names}
    base_score = np.nan_to_num(np.asarray(base_score, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    bist_tech = _compute_bist100_technical(panel)
    hist_cov = _check_universe_gap(repo, panel)
    daily_cov = _get_daily_scan_coverage(repo)

    # Chronological catch-up for any missed sessions
    date_to_idx = {d: i for i, d in enumerate(panel["dates"])}
    steps_updated = 0
    steps_skipped = 0
    orders_matched = 0
    orders_rejected = 0
    catchup_sessions_run = 0

    for pid, _role, mname, _sid, _hp in PORTFOLIO_MODELS:
        full_pid = f"LIVE_{pid}"
        last_day = ledger.get_last_processed_day(full_pid)
        if not last_day:
            idx_list = [t_last]
        else:
            last_idx = date_to_idx.get(last_day, t_last - 1)
            idx_list = list(range(last_idx + 1, t_last + 1))
        for t_i in idx_list:
            d_i = panel["dates"][t_i]
            timing_tag = "REALTIME" if t_i == t_last else "DELAYED_CATCHUP"
            if timing_tag == "DELAYED_CATCHUP":
                catchup_sessions_run += 1
            exec_orders = farch.get_executable_orders_verified(target_day=d_i, model_name=mname, mode="live", allow_replay=False)
            orders_matched += len(exec_orders)
            bm_c = float(panel["bm_C"][t_i]) if math.isfinite(panel["bm_C"][t_i]) else None
            res = ledger.step_verified_from_archive(
                portfolio_id=full_pid,
                archive=farch,
                t=t_i,
                dates=panel["dates"],
                syms=panel["syms"],
                O=panel["O"], H=panel["H"], L=panel["L"], C=panel["C"],
                candidate_orders=exec_orders,
                execution_timing=timing_tag,
                benchmark_close=bm_c,
            )
            orders_rejected += int(res.get("rejected", 0))
            if res["status"] == "UPDATED":
                steps_updated += 1
            else:
                steps_skipped += 1

    # Resolve matured forecast outcomes (LIVE_VALID only)
    outcomes_ins = farch.resolve_matured_outcomes(panel, as_of_idx=t_last)

    # Train causal models up to t_last (zero 55% cap, zero leakage)
    model_meta, preds = train_and_predict_causal_v941(
        panel=panel,
        sigs=sigs,
        sig_names=list(names),
        base_score=base_score,
        as_of_idx=t_last,
        full_data_hash=full_hash,
        window_mode=window_mode,
        rolling_window=rolling_window,
        embargo_sessions=embargo_sessions,
        h_tgt=10,
        top_k=CANONICAL_TOP_K,
    )
    models_ins = mreg.record(model_meta, mode="live")

    # Record created_utc STRICTLY AFTER model training and prediction generation complete
    post_train_utc = (now_utc_override or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
    first_exec_day = next_executable_bist_day(data_as_of, post_train_utc)
    first_exec_open_utc = session_open_utc_iso(first_exec_day)
    data_version = f"MARKET_SQLITE_{data_as_of}_{n_syms}SYMS"
    preds_ins = 0
    groups_ins = 0
    backdated_blocked = 0
    for mname, mp in preds.items():
        if mp["status"] == "OK" and mp["top_candidates"]:
            sid = _strategy_id_for_model(mname)
            train_end_day = panel["dates"][int(mp.get("train_end_idx", t_last))] if "train_end_idx" in mp else data_as_of
            try:
                gres = farch.archive_group_atomic(
                    archive_date=data_as_of,
                    first_executable_day=first_exec_day,
                    model_name=mname,
                    model_id=mp["model_id"],
                    model_train_end_day=train_end_day,
                    strategy_id=sid,
                    candidates=mp["top_candidates"],
                    data_hash=full_hash,
                    mode="live",
                    horizon=10,
                    top_k=CANONICAL_TOP_K,
                    created_utc=post_train_utc,
                    live_status="LIVE_VALID",
                    model_version="V9.4.3",
                    data_version=data_version,
                )
                if gres["status"] == "INSERTED":
                    groups_ins += 1
                    preds_ins += int(gres["inserted"])
            except ValueError as exc:
                if "BACKDATED_LIVE_BLOCKED" in str(exc):
                    backdated_blocked += 1
                else:
                    raise

    fa_sum = farch.summary("live")
    cc_sum = ledger.snapshot_summary()
    pred_cov = _model_prediction_coverage(preds, n_syms, hist_cov["target_universe_count"])
    elapsed = round(time.time() - t0, 2)

    payload = {
        "version": "XTONY-V9.4.3-LIVE",
        "mode": "live",
        "status": "OK" if backdated_blocked == 0 else "BACKDATED_LIVE_BLOCKED",
        "generated_utc": now_iso,
        "data_as_of": data_as_of,
        "expected_session": exp_session,
        "first_executable_day_next": first_exec_day,
        "first_executable_open_utc": first_exec_open_utc,
        "calendar_timezone": "Europe/Istanbul",
        "canonical_top_k": CANONICAL_TOP_K,
        "window_mode": window_mode,
        "embargo_sessions": embargo_sessions,
        "full_content_data_hash": full_hash,
        "legacy_v941_backdated_imported": legacy_imported,
        "bist100_technical": bist_tech,
        "verified_recommendations": [],
        "verified_notice": (
            "İstatistiksel olarak doğrulanmış (BY FDR + DSR) aktif öneri bulunmamaktadır (0). "
            "Tüm canlı tahminler deneysel gölge portföylerde takip edilmektedir."
        ),
        "model_predictions_live": preds,
        "forward_archive_live": fa_sum,
        "champion_challenger_live": cc_sum,
        "coverage": {
            "daily_scan_coverage": daily_cov,
            "historical_research_coverage": hist_cov,
            "model_prediction_coverage": pred_cov,
        },
        "run_stats": {
            "models_inserted": models_ins,
            "groups_inserted": groups_ins,
            "predictions_inserted": preds_ins,
            "backdated_blocked": backdated_blocked,
            "outcomes_inserted": outcomes_ins,
            "executable_orders_matched": orders_matched,
            "orders_rejected_audit": orders_rejected,
            "catchup_sessions_run": catchup_sessions_run,
            "portfolio_steps_updated": steps_updated,
            "portfolio_steps_skipped_idempotent": steps_skipped,
            "elapsed_seconds": elapsed,
            "peak_rss_mb": _peak_rss_mb(),
        },
    }
    assert_json_finite(payload)
    paths["output_json"].write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[V9.4.2 LIVE] DONE in {elapsed}s | status={payload['status']} | as_of={data_as_of} | "
          f"groups_ins={groups_ins} | preds_ins={preds_ins} | blocked={backdated_blocked} | "
          f"integrity_ok={fa_sum['integrity']['ok']}")
    return payload


def run_replay(
    repo: Path,
    replay_sessions: int = 20,
    window_mode: str = "expanding",
    rolling_window: int = 504,
    embargo_sessions: int = 5,
) -> dict[str, Any]:
    t0 = time.time()
    paths = mode_paths_v942(repo, "replay")
    panel = load_panel_v90(repo / "data" / "market.sqlite")
    n_days, _n_syms = panel["C"].shape
    full_hash = compute_full_content_data_hash(panel["O"], panel["H"], panel["L"], panel["C"], panel["V"])
    names, mats, base_score, _ = compute_signals_v89(panel)
    sigs = {k: np.nan_to_num(np.asarray(mats[k], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0) for k in names}
    base_score = np.nan_to_num(np.asarray(base_score, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    farch = ForwardArchiveV942(paths["forward_archive_db"])
    ledger = LivePortfolioLedgerV942(paths["portfolio_db"])
    mreg = ModelRegistryV941(paths["model_registry_db"])
    _register_portfolios(ledger, "replay")

    start_t = max(250, n_days - max(5, int(replay_sessions)))
    total_groups = 0
    total_preds_ins = 0
    total_out_ins = 0
    total_orders = 0
    total_rejected = 0
    steps_upd = 0
    steps_skip = 0

    for t in range(start_t, n_days):
        t_sig = t - 1
        d_sig = panel["dates"][t_sig]
        d_exec = panel["dates"][t]

        model_meta, preds = train_and_predict_causal_v941(
            panel=panel, sigs=sigs, sig_names=list(names), base_score=base_score,
            as_of_idx=t_sig, full_data_hash=full_hash, window_mode=window_mode,
            rolling_window=rolling_window, embargo_sessions=embargo_sessions,
            h_tgt=10, top_k=CANONICAL_TOP_K,
        )
        mreg.record(model_meta, mode="replay")

        for mname, mp in preds.items():
            if mp["status"] == "OK" and mp["top_candidates"]:
                sid = _strategy_id_for_model(mname)
                train_end_day = panel["dates"][int(mp.get("train_end_idx", t_sig))] if "train_end_idx" in mp else d_sig
                gres = farch.archive_group_atomic(
                    archive_date=d_sig,
                    first_executable_day=d_exec,
                    model_name=mname,
                    model_id=mp["model_id"],
                    model_train_end_day=train_end_day,
                    strategy_id=sid,
                    candidates=mp["top_candidates"],
                    data_hash=full_hash,
                    mode="replay",
                    horizon=10,
                    top_k=CANONICAL_TOP_K,
                    created_utc=datetime.now(timezone.utc).isoformat(),
                    live_status="REPLAY_SIM",
                    model_version="V9.4.3",
                    data_version=f"MARKET_SQLITE_{d_sig}_{panel['C'].shape[1]}SYMS",
                )
                if gres["status"] == "INSERTED":
                    total_groups += 1
                    total_preds_ins += int(gres["inserted"])

        bm_c = float(panel["bm_C"][t]) if math.isfinite(panel["bm_C"][t]) else None
        for pid, _role, mname, _sid, _hp in PORTFOLIO_MODELS:
            exec_orders = farch.get_executable_orders_verified(target_day=d_exec, model_name=mname, mode="replay", allow_replay=True)
            total_orders += len(exec_orders)
            res = ledger.step_verified_from_archive(
                portfolio_id=f"REPLAY_{pid}",
                archive=farch,
                t=t,
                dates=panel["dates"],
                syms=panel["syms"],
                O=panel["O"], H=panel["H"], L=panel["L"], C=panel["C"],
                candidate_orders=exec_orders,
                execution_timing="REPLAY_SIM",
                benchmark_close=bm_c,
            )
            total_rejected += int(res.get("rejected", 0))
            if res["status"] == "UPDATED":
                steps_upd += 1
            else:
                steps_skip += 1

        total_out_ins += farch.resolve_matured_outcomes(panel, as_of_idx=t)

    fa_sum = farch.summary("replay")
    cc_sum = ledger.snapshot_summary()
    elapsed = round(time.time() - t0, 2)
    payload = {
        "version": "XTONY-V9.4.3-REPLAY",
        "mode": "replay",
        "is_historical_sim": True,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "replay_start_day": panel["dates"][start_t],
        "replay_end_day": panel["dates"][n_days - 1],
        "replay_sessions": n_days - start_t,
        "canonical_top_k": CANONICAL_TOP_K,
        "window_mode": window_mode,
        "embargo_sessions": embargo_sessions,
        "forward_archive_replay": fa_sum,
        "champion_challenger_replay": cc_sum,
        "run_stats": {
            "groups_inserted": total_groups,
            "predictions_inserted": total_preds_ins,
            "outcomes_inserted": total_out_ins,
            "orders_matched": total_orders,
            "orders_rejected_audit": total_rejected,
            "portfolio_steps_updated": steps_upd,
            "portfolio_steps_skipped_idempotent": steps_skip,
            "elapsed_seconds": elapsed,
            "peak_rss_mb": _peak_rss_mb(),
        },
    }
    assert_json_finite(payload)
    paths["output_json"].write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[V9.4.2 REPLAY] DONE in {elapsed}s | sessions={n_days - start_t} | "
          f"groups_ins={total_groups} | preds_ins={total_preds_ins} | out_ins={total_out_ins} | "
          f"orders={total_orders} | rejected={total_rejected} | integrity_ok={fa_sum['integrity']['ok']}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="XTONY V9.4.2 Temporal Integrity Production Runner")
    parser.add_argument("--mode", choices=["live", "replay"], required=True)
    parser.add_argument("--window-mode", choices=["expanding", "rolling"], default="expanding")
    parser.add_argument("--rolling-window", type=int, default=504)
    parser.add_argument("--embargo-sessions", type=int, default=5)
    parser.add_argument("--expected-session", type=str, default=None)
    parser.add_argument("--replay-sessions", type=int, default=20)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parent
    if args.mode == "live":
        run_live(
            repo=repo,
            window_mode=args.window_mode,
            rolling_window=args.rolling_window,
            embargo_sessions=args.embargo_sessions,
            expected_session_override=args.expected_session,
        )
    else:
        run_replay(
            repo=repo,
            replay_sessions=args.replay_sessions,
            window_mode=args.window_mode,
            rolling_window=args.rolling_window,
            embargo_sessions=args.embargo_sessions,
        )


if __name__ == "__main__":
    main()
