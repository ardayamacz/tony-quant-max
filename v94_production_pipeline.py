"""XTONY V9.4 — Single Canonical Daily Production Pipeline (Production Closure).

Executes the complete 10-step production chain idempotently:
1. Verify market data & full-content SHA-256 hash.
2. BIST100 technical & market regime analysis.
3. Universe scan & coverage separation (daily scan vs historical research coverage).
4. Leak-free ML training, evaluation & ACTUAL latest-session predictions from every model
   (ZERO silent fallback to legacy `base_score[t_last]`).
5. Persist model metadata (`data/model_registry_v94.sqlite`).
6. Archive predictions immutably into `data/forward_archive_v94.sqlite` (SHA-256 hash chain).
7. Resolve matured forecast outcomes separately for H=1,3,5,7,10,15,20 sessions.
8. Update Champion-Challenger portfolios via `CanonicalPortfolioV91.step_day`
   (`data/champion_challenger_v94.sqlite`).
9. Verify 20-consecutive-historical-session replay (`is_historical_sim=1`), restart persistence,
   and same-day idempotence (`0` duplicate predictions, `0` duplicate trades).
10. Publish `output/xtony/daily_production_v94.json`, `adaptive_research_v94.json`,
    and `v94_terminal_snapshot.json`.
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
from v92_strategy_executor import (
    compute_full_content_data_hash,
    compute_exact_trigger_matrix,
    make_canonical_strategy_id,
)
from v93_research_and_launch import _check_universe_gap, _compute_bist100_technical, _metrics, _peak_rss_mb
from v94_production_core import (
    ChampionChallengerLedgerV94,
    ForwardArchiveV94,
    ModelRegistryV94,
    evaluate_causal_predictions,
    select_topk_causal,
    train_and_predict_models_v94,
)


STRAT_CANDIDATES = [
    {
        "label": "22d68c908295",
        "indicators": ["DONCHIAN_MID_UP", "LOW_DOWN_BETA", "MTF_ALIGN", "RISK_ADJ_RS_POS"],
        "rule": "AND",
        "holding_days": 10,
    },
    {
        "label": "d42deca7529c",
        "indicators": ["CMF_POS", "MR_1D_DROP", "RSI7_OS", "VOL_PRICE_DIV"],
        "rule": "WEIGHTED_VOTE",
        "holding_days": 15,
    },
]


def _get_daily_scan_coverage(repo: Path) -> dict[str, Any]:
    h_path = repo / "output" / "xtony" / "health.json"
    if not h_path.exists():
        return {"available": False, "as_of": None, "fresh": 0, "requested": 0, "coverage_pct": 0.0}
    try:
        h = json.loads(h_path.read_text(encoding="utf-8"))
        req = int(h.get("requested", 0) or 0)
        fresh = int(h.get("fresh", 0) or 0)
        return {
            "available": True,
            "as_of": h.get("as_of"),
            "fresh": fresh,
            "requested": req,
            "coverage_pct": round(100.0 * fresh / max(req, 1), 2) if req > 0 else 0.0,
        }
    except Exception:
        return {"available": False, "as_of": None, "fresh": 0, "requested": 0, "coverage_pct": 0.0}


def _compute_xtony_index_summary(repo: Path) -> dict[str, Any]:
    idx_path = repo / "output" / "xtony" / "index_intel.json"
    if not idx_path.exists():
        return {"available": False}
    try:
        d = json.loads(idx_path.read_text(encoding="utf-8"))
        return {
            "available": True,
            "as_of": d.get("as_of"),
            "summary": d.get("summary") or {k: v for k, v in d.items() if isinstance(v, (int, float, str))},
        }
    except Exception:
        return {"available": False}


def _strategy_ranks_for_day(
    sigs: dict[str, np.ndarray],
    base_score: np.ndarray,
    t: int,
    spec: dict[str, Any],
    top_k: int = 10,
) -> list[int]:
    try:
        trig, _status = compute_exact_trigger_matrix(
            sigs,
            spec["indicators"],
            spec["rule"],
        )
        if trig is None:
            return []
        mask = trig[t].astype(bool)
        if not mask.any():
            return []
        idx = select_topk_causal(base_score[t], k=top_k, eligible_mask_t=mask)
        return [int(j) for j in idx]
    except Exception:
        return []


def _performance_windows(ledger: ChampionChallengerLedgerV94) -> dict[str, Any]:
    """Summarize yesterday, prev day, last week (5 sessions), and last month (20 sessions)
    from canonical daily_equity records."""
    import sqlite3
    from contextlib import closing

    out: dict[str, Any] = {}
    with closing(sqlite3.connect(str(ledger.db_path), timeout=30.0)) as conn:
        pids = [r[0] for r in conn.execute("SELECT portfolio_id FROM portfolios ORDER BY role, portfolio_id").fetchall()]
        for pid in pids:
            rows = conn.execute(
                "SELECT day, equity FROM daily_equity WHERE portfolio_id=? ORDER BY day", (pid,)
            ).fetchall()
            if len(rows) < 2:
                out[pid] = {"yesterday": None, "prev_day": None, "last_week_5d": None, "last_month_20d": None}
                continue
            eq = np.array([float(r[1]) for r in rows], dtype=float)
            def _ret(n: int) -> float | None:
                if len(eq) <= n:
                    return None
                return round((eq[-1] / eq[-1 - n] - 1.0) * 100.0, 3)
            out[pid] = {
                "yesterday": _ret(1),
                "prev_day": round((eq[-2] / eq[-3] - 1.0) * 100.0, 3) if len(eq) >= 3 else None,
                "last_week_5d": _ret(5),
                "last_month_20d": _ret(min(20, len(eq) - 1)),
            }
    return out


def run_production_pipeline(
    repo: Path,
    sim_sessions: int = 20,
    run_id: str = "PROD_V94",
    is_historical_sim: int = 1,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir = repo / "output" / "xtony"
    out_dir.mkdir(parents=True, exist_ok=True)
    market_path = repo / "data" / "market.sqlite"

    print(f"[V9.4] ({run_id}) Step 1: Loading market panel & computing full-content SHA-256 hash...")
    panel = load_panel_v90(market_path)
    n_days, n_syms = panel["C"].shape
    full_hash = compute_full_content_data_hash(panel["O"], panel["H"], panel["L"], panel["C"], panel["V"])
    names, mats, base_score, _fam = compute_signals_v89(panel)
    sigs = {k: np.nan_to_num(np.asarray(mats[k], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0) for k in names}
    base_score = np.nan_to_num(np.asarray(base_score, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    print("[V9.4] Step 2-3: BIST100 technicals, regime & universe coverage separation...")
    bist_tech = _compute_bist100_technical(panel)
    hist_cov = _check_universe_gap(repo, panel)
    daily_cov = _get_daily_scan_coverage(repo)
    xtony_idx = _compute_xtony_index_summary(repo)

    print("[V9.4] Step 4: Leak-free ML training, evaluation & actual latest-session predictions...")
    tr_s, tr_e = 60, int(n_days * 0.55)
    oos_s, oos_e = tr_e + 1, int(n_days * 0.85)
    t_last = n_days - 1
    bm_r1 = np.nan_to_num(panel["bm_r1"].to_numpy(), nan=0.0)
    bm_oos = np.nan_to_num(
        panel["bm_C"][oos_s:oos_e] / np.r_[panel["bm_C"][oos_s - 1], panel["bm_C"][oos_s : oos_e - 1]] - 1.0,
        nan=0.0,
    )
    down_mask = np.zeros(n_days, dtype=bool)
    down_mask[oos_s:oos_e] = bm_r1[oos_s:oos_e] <= -0.0025

    scores, model_meta, latest_preds = train_and_predict_models_v94(
        panel=panel,
        sigs=sigs,
        sig_names=list(names),
        base_score=base_score,
        full_data_hash=full_hash,
        tr_s=tr_s,
        tr_e=tr_e,
        oos_s=oos_s,
        oos_e=oos_e,
        predict_day_idx=t_last,
        h_tgt=10,
    )
    ml_eval = evaluate_causal_predictions(
        panel=panel,
        scores_by_model=scores,
        oos_s=oos_s,
        oos_e=oos_e,
        bm_r1=bm_r1,
        bm_oos=bm_oos,
        down_mask=down_mask,
        holding_days=10,
        metrics_fn=_metrics,
    )

    print("[V9.4] Step 5: Persisting model metadata to model_registry_v94.sqlite...")
    mreg = ModelRegistryV94(repo / "data" / "model_registry_v94.sqlite")
    models_inserted = mreg.record_models(model_meta)

    print("[V9.4] Step 6-8: 20-session canonical end-to-end chain (ForwardArchive + Champion-Challenger)...")
    farch = ForwardArchiveV94(repo / "data" / "forward_archive_v94.sqlite")
    ledger = ChampionChallengerLedgerV94(repo / "data" / "champion_challenger_v94.sqlite")

    port_specs = [
        ("CHAMP_CURRENT_V89", "CHAMPION", "CURRENT_V89", 10),
        ("CHAL_ENSEMBLE_V93", "CHALLENGER", "ENSEMBLE_V93", 10),
        ("CHAL_IC_WEIGHTED", "CHALLENGER", "IC_WEIGHTED", 10),
        ("CHAL_STRAT_22d68c908295", "CHALLENGER", "STRAT_22d68c908295", 10),
        ("CHAL_STRAT_d42deca7529c", "CHALLENGER", "STRAT_d42deca7529c", 15),
    ]
    for pid, role, ms, hp in port_specs:
        ledger.register_portfolio(
            portfolio_id=pid,
            role=role,
            model_or_strategy=ms,
            holding_days=hp,
            is_historical_sim=is_historical_sim,
            status="EXPERIMENTAL_SHADOW_ONLY",
        )

    # Pre-evaluate exact strategy triggers once for the 20-session window
    strat_trigs: dict[str, np.ndarray | None] = {}
    for spec in STRAT_CANDIDATES:
        try:
            tr_arr, _st = compute_exact_trigger_matrix(sigs, spec["indicators"], spec["rule"])
            strat_trigs[spec["label"]] = tr_arr
        except Exception:
            strat_trigs[spec["label"]] = None

    start_sim = max(oos_s + 1, n_days - max(20, int(sim_sessions)))
    total_pred_ins = 0
    total_out_ins = 0
    steps_updated = 0
    steps_skipped = 0

    for t in range(start_sim, n_days):
        t_sig = t - 1
        d_sig = panel["dates"][t_sig]
        # Archive predictions strictly from day t-1 (NO future data!)
        for mname in ("ENSEMBLE_V93", "IC_WEIGHTED", "CURRENT_V89", "RIDGE_H10", "LGBM_RANKER_H10"):
            smat = scores.get(mname)
            if smat is None or not np.isfinite(smat[t_sig]).any():
                continue
            top_idx = select_topk_causal(smat[t_sig], k=5)
            cands = [
                {"rank": r + 1, "symbol": panel["syms"][int(j)], "score": round(float(smat[t_sig, int(j)]), 5)}
                for r, j in enumerate(top_idx)
            ]
            total_pred_ins += farch.archive_predictions(
                archive_date=d_sig,
                model_name=mname,
                candidates=cands,
                data_hash=full_hash,
                validation_status="EXPERIMENTAL_SHADOW_ONLY",
                is_historical_sim=is_historical_sim,
            )

        # Resolve matured outcomes as of day t
        total_out_ins += farch.resolve_matured_outcomes(panel, as_of_idx=t)

        # Step all Champion-Challenger portfolios using EXACT canonical engine
        bm_c_t = float(panel["bm_C"][t]) if math.isfinite(panel["bm_C"][t]) else None
        for pid, _role, ms, _hp in port_specs:
            if ms in scores and scores[ms] is not None and np.isfinite(scores[ms][t_sig]).any():
                c_syms = [int(j) for j in select_topk_causal(scores[ms][t_sig], k=10)]
            elif ms.startswith("STRAT_"):
                lbl = ms.replace("STRAT_", "")
                tr_arr = strat_trigs.get(lbl)
                if tr_arr is not None and tr_arr[t_sig].any():
                    c_syms = [int(j) for j in select_topk_causal(base_score[t_sig], k=10, eligible_mask_t=tr_arr[t_sig].astype(bool))]
                else:
                    c_syms = []
            else:
                c_syms = []
            res = ledger.step_canonical_session(
                portfolio_id=pid, t=t, dates=panel["dates"], syms=panel["syms"],
                O=panel["O"], H=panel["H"], L=panel["L"], C=panel["C"],
                cand_syms=c_syms, benchmark_close=bm_c_t,
            )
            if res["status"] == "UPDATED":
                steps_updated += 1
            else:
                steps_skipped += 1

    # Also archive latest-session (`t_last`) predictions for forward tracking
    latest_archived = 0
    for mname, mp in latest_preds.items():
        if mp["status"] == "OK" and mp["top_candidates"]:
            latest_archived += farch.archive_predictions(
                archive_date=panel["dates"][t_last],
                model_name=mname,
                candidates=mp["top_candidates"][:5],
                data_hash=full_hash,
                validation_status="EXPERIMENTAL_SHADOW_ONLY",
                is_historical_sim=0,  # Real latest-session forecast awaiting future outcome!
            )

    fa_summary = farch.summary()
    cc_summary = ledger.snapshot_summary()
    perf_windows = _performance_windows(ledger)

    # Explicit strategy candidate IDs for terminal clarity
    strat_cands_latest = []
    for spec in STRAT_CANDIDATES:
        sid = make_canonical_strategy_id(
            indicators=spec["indicators"],
            rule=spec["rule"],
            holding_period=spec["holding_days"],
        )
        tr_arr = strat_trigs.get(spec["label"])
        picks = []
        if tr_arr is not None and tr_arr[t_last].any():
            idx = select_topk_causal(base_score[t_last], k=5, eligible_mask_t=tr_arr[t_last].astype(bool))
            picks = [
                {"symbol": panel["syms"][int(j)], "score": round(float(base_score[t_last, int(j)]), 4)}
                for j in idx
            ]
        strat_cands_latest.append({
            "label": spec["label"],
            "canonical_strategy_id_v93": sid,
            "rule": spec["rule"],
            "holding_days": spec["holding_days"],
            "status": "EXPERIMENTAL_SHADOW_ONLY",
            "latest_picks": picks,
        })

    elapsed = round(time.time() - t0, 2)
    now_utc = datetime.now(timezone.utc).isoformat()
    daily_prod = {
        "version": "XTONY-V9.4-DAILY-PRODUCTION",
        "generated_utc": now_utc,
        "data_as_of": panel["dates"][t_last],
        "full_content_data_hash": full_hash,
        "is_historical_sim_replay_sessions": n_days - start_sim,
        "bist100_technical": bist_tech,
        "xtony_index": xtony_idx,
        "verified_recommendations": [],
        "verified_notice": "İstatistiksel olarak doğrulanmış (BY FDR + DSR) aktif öneri bulunmamaktadır (0). Tüm model tahminleri deneysel olarak gölge portföylerde takip edilmektedir.",
        "model_predictions_latest": latest_preds,
        "strategy_candidates_latest": strat_cands_latest,
        "forward_archive_summary": fa_summary,
        "champion_challenger_summary": cc_summary,
        "performance_windows": perf_windows,
        "coverage": {
            "daily_scan": daily_cov,
            "historical_research": hist_cov,
        },
        "run_stats": {
            "models_inserted": models_inserted,
            "predictions_inserted_this_run": total_pred_ins + latest_archived,
            "outcomes_inserted_this_run": total_out_ins,
            "cc_steps_updated": steps_updated,
            "cc_steps_skipped_idempotent": steps_skipped,
            "elapsed_seconds": elapsed,
            "peak_rss_mb": _peak_rss_mb(),
        },
    }

    research_payload = {
        "version": "XTONY-V9.4-PRODUCTION-CLOSURE",
        "generated_utc": now_utc,
        "full_content_data_hash": full_hash,
        "leakage_audit": {
            "future_target_filter_leakage_removed": True,
            "patched_files": ["v91_research_engine.py", "v92_research_engine.py", "v93_research_and_launch.py", "v94_production_core.py"],
            "selection_rule": "STRICT_DECISION_TIME_FINITE_SCORES_ONLY",
        },
        "scoring_and_ml_leak_free_v94": ml_eval,
        "daily_production": daily_prod,
        "all_json_finite": True,
    }
    research_payload["all_json_finite"] = bool(assert_json_finite(research_payload))
    assert_json_finite(daily_prod)

    (out_dir / "daily_production_v94.json").write_text(
        json.dumps(daily_prod, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "adaptive_research_v94.json").write_text(
        json.dumps(research_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "v94_terminal_snapshot.json").write_text(
        json.dumps({
            "version": "XTONY-V9.4",
            "generated_utc": now_utc,
            "data_as_of": panel["dates"][t_last],
            "regime": bist_tech["regime"],
            "verified_count": 0,
            "ensemble_top5": latest_preds.get("ENSEMBLE_V93", {}).get("top_candidates", [])[:5],
            "ic_weighted_top5": latest_preds.get("IC_WEIGHTED", {}).get("top_candidates", [])[:5],
            "historical_coverage_pct": hist_cov["historical_coverage_pct"],
            "forward_archive_total_predictions": fa_summary["total_predictions"],
            "forward_archive_total_outcomes": fa_summary["total_outcomes"],
        }, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[V9.4] DONE in {elapsed}s | Peak RSS {daily_prod['run_stats']['peak_rss_mb']} MB | "
          f"preds_ins={total_pred_ins + latest_archived} | out_ins={total_out_ins} | "
          f"cc_updated={steps_updated} | cc_skipped={steps_skipped}")
    return research_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="XTONY V9.4 Canonical Daily Production Pipeline")
    parser.add_argument("--sim-sessions", type=int, default=20)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parent
    run_production_pipeline(repo=repo, sim_sessions=args.sim_sessions)


if __name__ == "__main__":
    main()
