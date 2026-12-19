"""XTONY V9.4.1 — Single Canonical Production Entrypoint (`--mode live` vs `--mode replay`).

Complete isolation between live production and historical replay:
- Separate SQLite databases (ForwardArchive, Champion-Challenger, ModelRegistry).
- Separate output JSON (`daily_live_v941.json` vs `replay_v941.json`).
- GitHub Actions runs ONLY `--mode live`.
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
    ForwardArchiveV941,
    LivePortfolioLedgerV941,
    ModelRegistryV941,
    mode_paths,
    next_trading_day_str,
    train_and_predict_causal_v941,
)

PORTFOLIO_MODELS = (
    ("CHAMP_CURRENT_V89", "CHAMPION", "CURRENT_V89", "STR_V941_CURR_K5_H10", 10),
    ("CHAL_ENSEMBLE_V93", "CHALLENGER", "ENSEMBLE_V93", "STR_V941_ENS_K5_H10", 10),
    ("CHAL_IC_WEIGHTED", "CHALLENGER", "IC_WEIGHTED", "STR_V941_ICW_K5_H10", 10),
    ("CHAL_RIDGE_H10", "CHALLENGER", "RIDGE_H10", "STR_V941_RDG_K5_H10", 10),
    ("CHAL_LGBM_RANKER_H10", "CHALLENGER", "LGBM_RANKER_H10", "STR_V941_LGB_K5_H10", 10),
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


def _register_portfolios(ledger: LivePortfolioLedgerV941, mode: str) -> None:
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


def run_live(
    repo: Path,
    window_mode: str = "expanding",
    rolling_window: int = 504,
    embargo_sessions: int = 5,
    expected_session: str | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    paths = mode_paths(repo, "live")
    panel = load_panel_v90(repo / "data" / "market.sqlite")
    n_days, n_syms = panel["C"].shape
    t_last = n_days - 1
    data_as_of = panel["dates"][t_last]

    # Guard against stale or incomplete session — NEVER fabricate fresh predictions!
    if expected_session and data_as_of < expected_session:
        payload = {
            "version": "XTONY-V9.4.1-LIVE",
            "mode": "live",
            "status": "STALE_DATA_SKIPPED",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "data_as_of": data_as_of,
            "expected_session": expected_session,
            "reason": f"data_as_of ({data_as_of}) < expected_session ({expected_session}); no prediction generated.",
        }
        paths["output_json"].write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[V9.4.1 LIVE] STALE_DATA_SKIPPED: {data_as_of} < {expected_session}")
        return payload

    full_hash = compute_full_content_data_hash(panel["O"], panel["H"], panel["L"], panel["C"], panel["V"])
    names, mats, base_score, _ = compute_signals_v89(panel)
    sigs = {k: np.nan_to_num(np.asarray(mats[k], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0) for k in names}
    base_score = np.nan_to_num(np.asarray(base_score, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    bist_tech = _compute_bist100_technical(panel)
    hist_cov = _check_universe_gap(repo, panel)
    daily_cov = _get_daily_scan_coverage(repo)

    farch = ForwardArchiveV941(paths["forward_archive_db"])
    ledger = LivePortfolioLedgerV941(paths["portfolio_db"])
    mreg = ModelRegistryV941(paths["model_registry_db"])
    _register_portfolios(ledger, "live")

    # Step 3: Execute virtual orders strictly from PRE-EXISTING immutable ForwardArchive rows
    bm_c = float(panel["bm_C"][t_last]) if math.isfinite(panel["bm_C"][t_last]) else None
    steps_updated = 0
    steps_skipped = 0
    orders_matched = 0
    for pid, _role, mname, _sid, _hp in PORTFOLIO_MODELS:
        exec_orders = farch.get_executable_predictions(target_day=data_as_of, model_name=mname, mode="live", top_k=CANONICAL_TOP_K)
        orders_matched += len(exec_orders)
        res = ledger.step_from_archive(
            portfolio_id=f"LIVE_{pid}", t=t_last, dates=panel["dates"], syms=panel["syms"],
            O=panel["O"], H=panel["H"], L=panel["L"], C=panel["C"],
            archive_orders=exec_orders, benchmark_close=bm_c,
        )
        if res["status"] == "UPDATED":
            steps_updated += 1
        else:
            steps_skipped += 1

    # Step 4: Resolve matured forecast outcomes separately
    outcomes_ins = farch.resolve_matured_outcomes(panel, as_of_idx=t_last)

    # Step 6: Train UP-TO-DATE causal models (NO 55% cap!) & generate fresh predictions for `data_as_of`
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

    # Step 7: Archive predictions immutably with first_executable_day = next trading session
    first_exec_day = next_trading_day_str(data_as_of)
    preds_ins = 0
    for mname, mp in preds.items():
        if mp["status"] == "OK" and mp["top_candidates"]:
            sid = f"STR_V941_{mname}_K{CANONICAL_TOP_K}_H10"
            preds_ins += farch.archive_batch(
                archive_date=data_as_of,
                first_executable_day=first_exec_day,
                model_name=mname,
                model_id=mp["model_id"],
                strategy_id=sid,
                candidates=mp["top_candidates"],
                data_hash=full_hash,
                mode="live",
                top_k=CANONICAL_TOP_K,
            )

    fa_sum = farch.summary("live")
    cc_sum = ledger.snapshot_summary()
    pred_cov = _model_prediction_coverage(preds, n_syms, hist_cov["target_universe_count"])
    elapsed = round(time.time() - t0, 2)

    payload = {
        "version": "XTONY-V9.4.1-LIVE",
        "mode": "live",
        "status": "OK",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "data_as_of": data_as_of,
        "first_executable_day_next": first_exec_day,
        "canonical_top_k": CANONICAL_TOP_K,
        "window_mode": window_mode,
        "embargo_sessions": embargo_sessions,
        "full_content_data_hash": full_hash,
        "bist100_technical": bist_tech,
        "verified_recommendations": [],
        "verified_notice": "İstatistiksel olarak doğrulanmış (BY FDR + DSR) aktif öneri bulunmamaktadır (0). Tüm canlı tahminler deneysel gölge portföylerde takip edilmektedir.",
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
            "predictions_inserted": preds_ins,
            "outcomes_inserted": outcomes_ins,
            "executable_orders_matched": orders_matched,
            "portfolio_steps_updated": steps_updated,
            "portfolio_steps_skipped_idempotent": steps_skipped,
            "elapsed_seconds": elapsed,
            "peak_rss_mb": _peak_rss_mb(),
        },
    }
    assert_json_finite(payload)
    paths["output_json"].write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[V9.4.1 LIVE] DONE in {elapsed}s | as_of={data_as_of} -> next_exec={first_exec_day} | "
          f"preds_ins={preds_ins} | out_ins={outcomes_ins} | orders={orders_matched} | "
          f"cc_upd={steps_updated} | cc_skip={steps_skipped}")
    return payload


def run_replay(
    repo: Path,
    replay_sessions: int = 20,
    window_mode: str = "expanding",
    rolling_window: int = 504,
    embargo_sessions: int = 5,
) -> dict[str, Any]:
    t0 = time.time()
    paths = mode_paths(repo, "replay")
    panel = load_panel_v90(repo / "data" / "market.sqlite")
    n_days, n_syms = panel["C"].shape
    full_hash = compute_full_content_data_hash(panel["O"], panel["H"], panel["L"], panel["C"], panel["V"])
    names, mats, base_score, _ = compute_signals_v89(panel)
    sigs = {k: np.nan_to_num(np.asarray(mats[k], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0) for k in names}
    base_score = np.nan_to_num(np.asarray(base_score, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    farch = ForwardArchiveV941(paths["forward_archive_db"])
    ledger = LivePortfolioLedgerV941(paths["portfolio_db"])
    mreg = ModelRegistryV941(paths["model_registry_db"])
    _register_portfolios(ledger, "replay")

    start_t = max(250, n_days - max(5, int(replay_sessions)))
    total_preds_ins = 0
    total_out_ins = 0
    total_orders = 0
    steps_upd = 0
    steps_skip = 0

    # Train ONCE strictly before start_t-1? No — step causally day by day (retrain cadence weekly every 5 days for speed & realism)
    cached_meta = None
    for t in range(start_t, n_days):
        t_sig = t - 1
        d_sig = panel["dates"][t_sig]
        d_exec = panel["dates"][t]

        # 1. Produce causal prediction at t_sig (retrain every 5 sessions, strictly causal!)
        if cached_meta is None or (t - start_t) % 5 == 0:
            model_meta, preds = train_and_predict_causal_v941(
                panel=panel, sigs=sigs, sig_names=list(names), base_score=base_score,
                as_of_idx=t_sig, full_data_hash=full_hash, window_mode=window_mode,
                rolling_window=rolling_window, embargo_sessions=embargo_sessions,
                h_tgt=10, top_k=CANONICAL_TOP_K,
            )
            mreg.record(model_meta, mode="replay")
            cached_meta = model_meta
        else:
            # Refresh current day's causal score vector using strictly matured history up to t_sig
            model_meta, preds = train_and_predict_causal_v941(
                panel=panel, sigs=sigs, sig_names=list(names), base_score=base_score,
                as_of_idx=t_sig, full_data_hash=full_hash, window_mode=window_mode,
                rolling_window=rolling_window, embargo_sessions=embargo_sessions,
                h_tgt=10, top_k=CANONICAL_TOP_K,
            )

        for mname, mp in preds.items():
            if mp["status"] == "OK" and mp["top_candidates"]:
                sid = f"STR_V941_{mname}_K{CANONICAL_TOP_K}_H10"
                total_preds_ins += farch.archive_batch(
                    archive_date=d_sig, first_executable_day=d_exec, model_name=mname,
                    model_id=mp["model_id"], strategy_id=sid, candidates=mp["top_candidates"],
                    data_hash=full_hash, mode="replay", top_k=CANONICAL_TOP_K,
                )

        # 2. Execute orders strictly from archived predictions with first_executable_day == d_exec
        bm_c = float(panel["bm_C"][t]) if math.isfinite(panel["bm_C"][t]) else None
        for pid, _role, mname, _sid, _hp in PORTFOLIO_MODELS:
            exec_orders = farch.get_executable_predictions(target_day=d_exec, model_name=mname, mode="replay", top_k=CANONICAL_TOP_K)
            total_orders += len(exec_orders)
            res = ledger.step_from_archive(
                portfolio_id=f"REPLAY_{pid}", t=t, dates=panel["dates"], syms=panel["syms"],
                O=panel["O"], H=panel["H"], L=panel["L"], C=panel["C"],
                archive_orders=exec_orders, benchmark_close=bm_c,
            )
            if res["status"] == "UPDATED":
                steps_upd += 1
            else:
                steps_skip += 1

        # 3. Resolve matured outcomes as of day t
        total_out_ins += farch.resolve_matured_outcomes(panel, as_of_idx=t)

    elapsed = round(time.time() - t0, 2)
    payload = {
        "version": "XTONY-V9.4.1-REPLAY",
        "mode": "replay",
        "is_historical_sim": True,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "replay_start_day": panel["dates"][start_t],
        "replay_end_day": panel["dates"][n_days - 1],
        "replay_sessions": n_days - start_t,
        "canonical_top_k": CANONICAL_TOP_K,
        "window_mode": window_mode,
        "embargo_sessions": embargo_sessions,
        "forward_archive_replay": farch.summary("replay"),
        "champion_challenger_replay": ledger.snapshot_summary(),
        "run_stats": {
            "predictions_inserted": total_preds_ins,
            "outcomes_inserted": total_out_ins,
            "orders_matched": total_orders,
            "portfolio_steps_updated": steps_upd,
            "portfolio_steps_skipped_idempotent": steps_skip,
            "elapsed_seconds": elapsed,
            "peak_rss_mb": _peak_rss_mb(),
        },
    }
    assert_json_finite(payload)
    paths["output_json"].write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[V9.4.1 REPLAY] DONE in {elapsed}s | sessions={n_days - start_t} | "
          f"preds_ins={total_preds_ins} | out_ins={total_out_ins} | orders={total_orders} | "
          f"cc_upd={steps_upd} | cc_skip={steps_skip}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="XTONY V9.4.1 Live vs Replay Production Runner")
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
            expected_session=args.expected_session,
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
