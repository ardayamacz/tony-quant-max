"""XTONY V9.5.9 — Dynamic Multi-Horizon Hypothesis Generator (SQLite-Driven).

Replaces static hardcoded hypotheses with dynamically generated, evidence-backed
hypotheses computed directly from live SQLite tables:
- `prediction_feedback_v955.sqlite`: `recommendation_audit`, `missed_opportunities`, `learning_replay_v958`
- `v957_challengers_forward.sqlite`: `challenger_forecasts`, `challenger_horizon_outcomes`
Zero hardcoded static placeholder strings; every hypothesis carries measured SQLite counts/stats.
"""
from __future__ import annotations

import csv
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def generate_dynamic_hypotheses(repo: Path) -> list[dict[str, Any]]:
    now_utc = datetime.now(timezone.utc).isoformat()
    hyps: list[dict[str, Any]] = []
    fb_db = repo / "data" / "prediction_feedback_v955.sqlite"
    ch_db = repo / "data" / "v957_challengers_forward.sqlite"

    # 1. Dynamic hypotheses from recommendation_audit (failure categories + RSI/Vol stats)
    if fb_db.exists():
        con = sqlite3.connect(str(fb_db))
        try:
            audit_rows = con.execute(
                "SELECT symbol, outcome_status, failure_category, cum_ret_pct, excess_ret_pct, rsi14, vol20_pct, ema20_gt_ema50, adv20_m_tl "
                "FROM recommendation_audit WHERE cum_ret_pct IS NOT NULL"
            ).fetchall()
            if audit_rows:
                fail_counts = Counter(str(r[2] or "UNCLASSIFIED") for r in audit_rows if (r[4] or 0) <= 0)
                for cat, cnt in fail_counts.most_common(3):
                    sub = [r for r in audit_rows if (r[4] or 0) <= 0 and str(r[2] or "UNCLASSIFIED") == cat]
                    avg_exc = sum(float(r[4] or 0) for r in sub) / max(len(sub), 1)
                    rsi_vals = [float(r[5]) for r in sub if r[5] is not None]
                    vol_vals = [float(r[6]) for r in sub if r[6] is not None]
                    hyps.append({
                        "hypothesis_id": f"DYN_FAIL_{cat[:20].upper()}",
                        "created_utc": now_utc,
                        "source": f"recommendation_audit (n_cat={cnt}/{len(audit_rows)})",
                        "evidence": f"avg_excess={avg_exc:+.2f}%, mean_rsi14={sum(rsi_vals)/len(rsi_vals):.1f}" if rsi_vals else f"avg_excess={avg_exc:+.2f}%",
                        "target_horizons": "1,3,5,10,20",
                        "proposed_test": f"Filter/penalize {cat} conditions (mean_vol20={sum(vol_vals)/len(vol_vals):.2f}%) on forward outcomes" if vol_vals else f"Inspect {cat} driver features on forward outcomes",
                        "status": "QUEUED_FROM_REAL_AUDIT",
                    })

            # 2. Dynamic hypotheses from missed_opportunities feature prevalence
            missed_rows = con.execute(
                "SELECT symbol, excess_ret_pct, rsi14, vol20_pct, ema20_gt_ema50, adv20_m_tl "
                "FROM missed_opportunities"
            ).fetchall()
            if missed_rows:
                n_m = len(missed_rows)
                ema_pct = 100.0 * sum(1 for r in missed_rows if r[4] == 1) / n_m
                hi_vol_pct = 100.0 * sum(1 for r in missed_rows if (r[3] or 0) > 3.5) / n_m
                avg_m_exc = sum(float(r[1] or 0) for r in missed_rows) / n_m
                top_missed = ",".join(str(r[0]) for r in sorted(missed_rows, key=lambda x: -(x[1] or 0))[:3])
                hyps.append({
                    "hypothesis_id": "DYN_MISSED_FACTOR_PROFILE",
                    "created_utc": now_utc,
                    "source": f"missed_opportunities (n={n_m})",
                    "evidence": f"avg_exc={avg_m_exc:+.2f}%, ema20>50={ema_pct:.1f}%, vol20>3.5%={hi_vol_pct:.1f}%, leaders={top_missed}",
                    "target_horizons": "3,5,10,20",
                    "proposed_test": "Increase trend/EMA weight vs pure low-vol cap if ema20>50 dominance persists over 30 sessions",
                    "status": "ACTIVE_TRACKING",
                })

            # 3. Dynamic hypothesis from learning_replay_v958 pass/fail ratio
            rep_rows = con.execute(
                "SELECT status, oos_excess_pct FROM learning_replay_v958"
            ).fetchall()
            if rep_rows:
                valid_rep = [r for r in rep_rows if r[1] is not None]
                beats = sum(1 for r in valid_rep if float(r[1]) > 0)
                avg_ex = sum(float(r[1]) for r in valid_rep) / max(len(valid_rep), 1)
                hyps.append({
                    "hypothesis_id": "DYN_REPLAY_EXCESS_CHECK",
                    "created_utc": now_utc,
                    "source": f"learning_replay_v958 (n_valid={len(valid_rep)})",
                    "evidence": f"beats_bm={beats}/{len(valid_rep)}, mean_excess={avg_ex:+.2f}%",
                    "target_horizons": "20,30",
                    "proposed_test": "Require >=252d rolling IC window or shrinkage before promoting any adaptive learner",
                    "status": "ACTIVE_TRACKING",
                })
        finally:
            con.close()

    # 4. Dynamic hypotheses from live Challenger consensus/divergence & settled horizon outcomes
    if ch_db.exists():
        con = sqlite3.connect(str(ch_db))
        try:
            tbls = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "challenger_forecasts" in tbls:
                ch_rows = con.execute(
                    "SELECT model_name, symbol, status FROM challenger_forecasts"
                ).fetchall()
                if ch_rows:
                    sym_cnt = Counter(r[1] for r in ch_rows)
                    models_n = len({r[0] for r in ch_rows})
                    consensus = [f"{s}({c}/{models_n})" for s, c in sym_cnt.most_common(3)]
                    pending_n = sum(1 for r in ch_rows if str(r[2]).startswith("PENDING"))
                    hyps.append({
                        "hypothesis_id": "DYN_CHALLENGER_CONSENSUS_DIVERGENCE",
                        "created_utc": now_utc,
                        "source": f"challenger_forecasts (models={models_n}, rows={len(ch_rows)}, pending={pending_n})",
                        "evidence": f"top_overlap={','.join(consensus)}",
                        "target_horizons": "1,3,5,10,15,20,30",
                        "proposed_test": "Compare consensus-overlap picks vs unique single-model picks once D1..D30 bars settle",
                        "status": "PENDING_FORWARD_SETTLEMENT" if pending_n == len(ch_rows) else "ACTIVE_TRACKING",
                    })
            if "challenger_horizon_outcomes" in tbls:
                hz_rows = con.execute(
                    "SELECT horizon_days, excess_ret_pct FROM challenger_horizon_outcomes WHERE excess_ret_pct IS NOT NULL"
                ).fetchall()
                if hz_rows:
                    by_h: dict[int, list[float]] = {}
                    for h, ex in hz_rows:
                        by_h.setdefault(int(h), []).append(float(ex))
                    for h in sorted(by_h):
                        vals = by_h[h]
                        win_r = 100.0 * sum(1 for v in vals if v > 0) / len(vals)
                        hyps.append({
                            "hypothesis_id": f"DYN_CHALLENGER_HORIZON_D{h}",
                            "created_utc": now_utc,
                            "source": f"challenger_horizon_outcomes (n={len(vals)})",
                            "evidence": f"mean_excess={sum(vals)/len(vals):+.2f}%, outperform_rate={win_r:.1f}%",
                            "target_horizons": str(h),
                            "proposed_test": f"Re-weight models showing persistent D{h} positive excess after >=30 sessions",
                            "status": "MEASURED_LIVE",
                        })
        finally:
            con.close()

    return hyps


def main() -> None:
    repo = Path(__file__).resolve().parent
    hyps = generate_dynamic_hypotheses(repo)
    out = repo / "V959_MULTI_HORIZON_HYPOTHESES.csv"
    if hyps:
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(hyps[0].keys()))
            w.writeheader()
            w.writerows(hyps)
    print(f"[DYNAMIC_HYPOTHESES] generated={len(hyps)} rows -> {out.name}")
    for h in hyps:
        print(f"  {h['hypothesis_id']}: {h['evidence']}")


if __name__ == "__main__":
    main()
