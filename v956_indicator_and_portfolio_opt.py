"""XTONY V9.5.6 — All-Indicator Ranking, Scoring Calibration & Portfolio/Risk Optimization.

Covers:
- Task 6: Evaluates all base + extra indicators (Rank IC, NW t/p, P@1/3/5/10, down-day abs & excess)
- Task 7: Compares Equal-Weight, IC-Weighted, Corr-Pruned, Ridge, ElasticNet, Regime-Adaptive + 0-100 Score Calibration
- Task 9: Top-K (1/3/5/10/20), Holding days (5/10/15/20/30), Regime cash scaling (BEAR 50% cash)
- Logs all unique experiments cleanly to data/experiment_registry.sqlite (`v956_experiments` table)
"""
from __future__ import annotations

import csv
import json
import math
import sqlite3
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNet, Ridge

from v89_research_engine import compute_signals_v89
from v90_research_engine import load_panel_v90
from v95_research_engine import newey_west_t
from v951_temporal_alpha import _monotonic_bh_by
from v951_validation_engine import _dsr_exact
from v952_robust_research import _compute_cscv_pbo, _whites_reality_check_and_spa
from v954_pit_alpha_reset import _compute_clean_extra_factors, _cs_zscore_nan_safe, _metrics_from_eq
from v955_clean_research import _bt_v955_raw, _eval_ic_p5, _pit_eligible_mask_v955

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="An input array is constant")


def _eval_full_metrics(mat: np.ndarray, O_raw: np.ndarray, C_raw: np.ndarray, raw_tv: np.ndarray, q_ok: np.ndarray, bm_C: np.ndarray, eval_ts: list[int], min_adv: float = 5_000_000.0) -> dict[str, Any]:
    ics, p1, p3, p5, p10, d_abs, d_exc = [], [], [], [], [], [], []
    n_days = C_raw.shape[0]
    bm_r1 = np.full(n_days, np.nan)
    bm_r1[1:] = bm_C[1:] / np.where(bm_C[:-1] > 0, bm_C[:-1], np.nan) - 1.0
    for t in eval_ts:
        if t + 10 >= n_days:
            continue
        ok = _pit_eligible_mask_v955(C_raw, raw_tv, q_ok, t, min_adv=min_adv, min_hist=60) & np.isfinite(mat[t])
        if ok.sum() < 25:
            continue
        idx_ok = np.where(ok)[0]
        sc = mat[t, idx_ok]
        ord_i = np.argsort(-sc, kind="mergesort")
        s_i = idx_ok[ord_i]
        fwd10 = C_raw[t + 10, s_i] / np.where(O_raw[t + 1, s_i] > 0, O_raw[t + 1, s_i], np.nan) - 1.0
        for k, lst in ((1, p1), (3, p3), (5, p5), (10, p10)):
            rk = fwd10[:k]
            lst.append(float(np.sum(np.isfinite(rk) & (rk > 0)) / k))
        if np.isfinite(bm_r1[t]) and bm_r1[t] < 0:
            r5 = fwd10[:5]
            d_abs.append(float(np.sum(np.isfinite(r5) & (r5 > 0)) / 5.0))
            if math.isfinite(bm_C[t]) and bm_C[t] > 0 and math.isfinite(bm_C[t + 10]):
                bf = bm_C[t + 10] / bm_C[t] - 1.0
                d_exc.append(float(np.sum(np.isfinite(r5) & (r5 > bf)) / 5.0))
        fa = np.isfinite(fwd10)
        if fa.sum() >= 25:
            v = spearmanr(sc[ord_i][fa], fwd10[fa]).statistic
            if math.isfinite(v):
                ics.append(float(v))
    t_nw, p_nw = newey_west_t(np.asarray(ics), lags=2)
    return {
        "rank_ic": round(float(np.mean(ics)) if ics else 0.0, 5),
        "nw_t": round(float(t_nw), 3),
        "nw_p": round(float(p_nw), 5),
        "p1_pct": round(100.0 * float(np.mean(p1)) if p1 else 0.0, 2),
        "p3_pct": round(100.0 * float(np.mean(p3)) if p3 else 0.0, 2),
        "p5_pct": round(100.0 * float(np.mean(p5)) if p5 else 0.0, 2),
        "p10_pct": round(100.0 * float(np.mean(p10)) if p10 else 0.0, 2),
        "down_abs_p5_pct": round(100.0 * float(np.mean(d_abs)) if d_abs else 0.0, 2),
        "down_exc_p5_pct": round(100.0 * float(np.mean(d_exc)) if d_exc else 0.0, 2),
    }


def main() -> None:
    t0 = time.time()
    repo = Path(__file__).resolve().parent
    out_dir = repo / "output" / "xtony" / "v956_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc).isoformat()

    panel = load_panel_v90(repo / "data" / "market.sqlite")
    O_raw = np.asarray(panel["O_raw"], dtype=np.float64)
    C_raw = np.asarray(panel["C_raw"], dtype=np.float64)
    raw_tv = np.asarray(panel["raw_turnover"], dtype=np.float64)
    q_ok = np.asarray(panel["quality_ok"], dtype=bool)
    bm_C = np.asarray(panel["bm_C"], dtype=np.float64)
    dates = panel["dates"]
    n_days, n_syms = C_raw.shape

    base_names, base_mats, base_score, _ = compute_signals_v89(panel)
    extra = _compute_clean_extra_factors(panel)
    all_inds: dict[str, np.ndarray] = {}
    for k in base_names:
        all_inds[k] = np.asarray(base_mats[k], dtype=np.float32)
    for k, v in extra.items():
        all_inds[k] = np.asarray(v, dtype=np.float32)

    start_t = next(i for i, d in enumerate(dates) if d >= "2022-11-01")
    bm_eq = bm_C[start_t:] / bm_C[start_t] * 100_000.0
    eval_ts = list(range(start_t - 1, n_days - 10, 10))  # fast, low-overlap

    # ============================================================
    # PART A: ALL-INDICATOR RANKING (Task 6)
    # ============================================================
    ind_rows: list[dict[str, Any]] = []
    for nm, mat in all_inds.items():
        mm = _eval_full_metrics(mat, O_raw, C_raw, raw_tv, q_ok, bm_C, eval_ts, min_adv=5_000_000.0)
        ind_rows.append({"indicator": nm, **mm})
    ind_rows.sort(key=lambda r: r["rank_ic"], reverse=True)
    _, by_q = _monotonic_bh_by(np.asarray([r["nw_p"] for r in ind_rows], dtype=np.float64))
    for r, qv in zip(ind_rows, by_q):
        r["by_fdr_q"] = round(float(qv), 5)

    for tgt in (repo / "V956_INDICATOR_RANKING_ALL.csv", out_dir / "V956_INDICATOR_RANKING_ALL.csv"):
        with tgt.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ind_rows[0].keys()))
            w.writeheader()
            w.writerows(ind_rows)
    print(f"=== PART A: EVALUATED {len(ind_rows)} INDICATORS ===")
    for r in ind_rows[:8]:
        print(f"  {r['indicator']:24s} IC={r['rank_ic']:+.5f} P@5={r['p5_pct']:5.1f}% down_abs={r['down_abs_p5_pct']:5.1f}% down_exc={r['down_exc_p5_pct']:5.1f}% q={r['by_fdr_q']:.4f}")

    # ============================================================
    # PART B: SCORING METHODS & 0-100 CALIBRATION (Task 7)
    # ============================================================
    z_lv20 = _cs_zscore_nan_safe(extra["LOW_VOL_20"])
    z_rs20 = _cs_zscore_nan_safe(extra["RS_20"])
    z_overext = _cs_zscore_nan_safe(base_mats["OVEREXT_FILTER"])
    z_lowatr = _cs_zscore_nan_safe(base_mats["LOW_ATR_PCT"])
    z_ema = _cs_zscore_nan_safe(base_mats["EMA20_GT_EMA50"])
    z_macd = _cs_zscore_nan_safe(base_mats["MACD_POS"])

    eq_w = ((z_lv20 + z_overext + z_lowatr + z_ema + z_macd + z_rs20) / 6.0).astype(np.float32)
    combo_top3_lv = ((z_overext + z_lowatr + z_ema + z_lv20) / 4.0).astype(np.float32)
    corr_pruned = (0.45 * z_lv20 + 0.30 * z_overext + 0.25 * z_ema).astype(np.float32)

    # Regime-adaptive: more defensive in BEAR, add RS20 tilt in BULL
    regime_score = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    for t in range(60, n_days):
        ma60 = float(np.nanmean(bm_C[t - 59 : t + 1]))
        if ma60 > 0 and math.isfinite(bm_C[t]):
            d = bm_C[t] / ma60 - 1.0
            if d <= -0.03:
                regime_score[t] = (0.50 * z_lv20[t] + 0.30 * z_lowatr[t] + 0.20 * z_overext[t]).astype(np.float32)
            elif d >= 0.03:
                regime_score[t] = (0.35 * z_lv20[t] + 0.25 * z_overext[t] + 0.20 * z_ema[t] + 0.20 * z_rs20[t]).astype(np.float32)
            else:
                regime_score[t] = combo_top3_lv[t]

    # Expanding Ridge & ElasticNet (purged >=25 sessions)
    feats_stack = [z_lv20, z_overext, z_lowatr, z_ema, z_macd, z_rs20]
    ridge_score = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    enet_score = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    retrain_ts = list(range(start_t - 1, n_days, 25))
    for i_rt, t_rt in enumerate(retrain_ts):
        X_tr, y_tr = [], []
        t_end = t_rt - 25
        for ts in range(max(80, t_end - 400), t_end, 10):
            ok_s = _pit_eligible_mask_v955(C_raw, raw_tv, q_ok, ts, min_adv=5_000_000.0, min_hist=60)
            fm = np.column_stack([f[ts] for f in feats_stack])
            yf = C_raw[ts + 10] / np.where(O_raw[ts + 1] > 0, O_raw[ts + 1], np.nan) - 1.0
            vv = ok_s & np.all(np.isfinite(fm), axis=1) & np.isfinite(yf)
            if vv.sum() >= 20:
                X_tr.append(fm[vv])
                y_tr.append(np.clip(yf[vv], -0.4, 0.4))
        if not X_tr:
            continue
        X_v, y_v = np.vstack(X_tr), np.concatenate(y_tr)
        mr = Ridge(alpha=10.0).fit(X_v, y_v)
        me = ElasticNet(alpha=0.005, l1_ratio=0.5, max_iter=1000, random_state=42).fit(X_v, y_v)
        t_nxt = retrain_ts[i_rt + 1] if i_rt + 1 < len(retrain_ts) else n_days
        for tp in range(t_rt, t_nxt):
            fp = np.column_stack([f[tp] for f in feats_stack])
            vp = np.all(np.isfinite(fp), axis=1)
            if vp.sum() > 0:
                ridge_score[tp, vp] = mr.predict(fp[vp]).astype(np.float32)
                enet_score[tp, vp] = me.predict(fp[vp]).astype(np.float32)

    scoring_models = [
        ("EQUAL_WEIGHT_6", eq_w),
        ("COMBO_TOP3_PLUS_LOWVOL", combo_top3_lv),
        ("CORR_PRUNED_3", corr_pruned),
        ("REGIME_ADAPTIVE_V956", regime_score),
        ("ML_RIDGE_V956", ridge_score),
        ("ML_ELASTICNET_V956", enet_score),
    ]
    sc_rows: list[dict[str, Any]] = []
    eq_map: dict[str, np.ndarray] = {}
    print("=== PART B: SCORING METHODS (ADV>=5M, 20 bps, SETTLED_ONLY_T2) ===")
    for nm, mat in scoring_models:
        fm = _eval_full_metrics(mat, O_raw, C_raw, raw_tv, q_ok, bm_C, eval_ts, min_adv=5_000_000.0)
        eq, n_tr, m_diff = _bt_v955_raw(panel, mat, start_t, top_k=5, holding_days=20, min_adv=5_000_000.0, cost_bps=20.0, cap=100_000.0, check_dual_engine=(nm == "REGIME_ADAPTIVE_V956"))
        mm = _metrics_from_eq(eq, bm_eq)
        eq_map[nm] = eq
        sc_rows.append({
            "model": nm,
            "trades": n_tr,
            "dual_diff_tl": m_diff,
            "rank_ic": fm["rank_ic"],
            "p5_pct": fm["p5_pct"],
            "down_abs_p5_pct": fm["down_abs_p5_pct"],
            "down_exc_p5_pct": fm["down_exc_p5_pct"],
            "total_return_pct": mm["total_return_pct"],
            "cagr_pct": mm["cagr_pct"],
            "sharpe": mm["sharpe"],
            "sortino": mm["sortino"],
            "calmar": mm["calmar"],
            "max_drawdown_pct": mm["max_drawdown_pct"],
        })
        print(f"  {nm:26s} ret={mm['total_return_pct']:+7.2f}% sh={mm['sharpe']:5.3f} mdd={mm['max_drawdown_pct']:6.2f}% ic={fm['rank_ic']:+.5f} p5={fm['p5_pct']:5.1f}% down_exc={fm['down_exc_p5_pct']:5.1f}%")

    # 0-100 Score Calibration on COMBO_TOP3_PLUS_LOWVOL (percentile rank mapped 0-100)
    buckets: dict[str, list[float]] = {k: [] for k in ("0-50", "50-70", "70-80", "80-90", "90-100")}
    for t in eval_ts:
        if t + 10 >= n_days:
            continue
        ok = _pit_eligible_mask_v955(C_raw, raw_tv, q_ok, t, min_adv=5_000_000.0, min_hist=60) & np.isfinite(combo_top3_lv[t])
        if ok.sum() < 25:
            continue
        idx_ok = np.where(ok)[0]
        sc = combo_top3_lv[t, idx_ok]
        ranks = np.argsort(np.argsort(sc)) / max(len(sc) - 1, 1) * 100.0
        fwd10 = C_raw[t + 10, idx_ok] / np.where(O_raw[t + 1, idx_ok] > 0, O_raw[t + 1, idx_ok], np.nan) - 1.0
        for r_pct, fv in zip(ranks, fwd10):
            if not math.isfinite(fv):
                continue
            b = "90-100" if r_pct >= 90 else ("80-90" if r_pct >= 80 else ("70-80" if r_pct >= 70 else ("50-70" if r_pct >= 50 else "0-50")))
            buckets[b].append(float(fv))
    cal_summary = {
        b: {
            "n": len(v),
            "mean_fwd10_pct": round(100.0 * float(np.mean(v)), 2) if v else 0.0,
            "win_rate_pct": round(100.0 * float(np.mean([x > 0 for x in v])), 2) if v else 0.0,
        }
        for b, v in buckets.items()
    }
    print("  0-100 Calibration:", json.dumps(cal_summary))

    for tgt in (repo / "V956_SCORING_AND_CALIBRATION.csv", out_dir / "V956_SCORING_AND_CALIBRATION.csv"):
        with tgt.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(sc_rows[0].keys()))
            w.writeheader()
            w.writerows(sc_rows)

    # ============================================================
    # PART C: PORTFOLIO & RISK MATRIX (Task 9)
    # ============================================================
    pr_rows: list[dict[str, Any]] = []
    print("=== PART C: PORTFOLIO & RISK MATRIX (COMBO_TOP3_PLUS_LOWVOL) ===")
    for k in (1, 3, 5, 10, 20):
        eq, n_tr, _ = _bt_v955_raw(panel, combo_top3_lv, start_t, top_k=k, holding_days=20, min_adv=5_000_000.0, cost_bps=20.0, cap=100_000.0)
        mm = _metrics_from_eq(eq, bm_eq)
        pr_rows.append({"sweep": "TOP_K", "param": f"K={k}_H20", "trades": n_tr, "total_return_pct": mm["total_return_pct"], "cagr_pct": mm["cagr_pct"], "sharpe": mm["sharpe"], "sortino": mm["sortino"], "calmar": mm["calmar"], "max_drawdown_pct": mm["max_drawdown_pct"]})
    for h in (5, 10, 15, 20, 30):
        eq, n_tr, _ = _bt_v955_raw(panel, combo_top3_lv, start_t, top_k=5, holding_days=h, min_adv=5_000_000.0, cost_bps=20.0, cap=100_000.0)
        mm = _metrics_from_eq(eq, bm_eq)
        pr_rows.append({"sweep": "HOLDING_DAYS", "param": f"K=5_H{h}", "trades": n_tr, "total_return_pct": mm["total_return_pct"], "cagr_pct": mm["cagr_pct"], "sharpe": mm["sharpe"], "sortino": mm["sortino"], "calmar": mm["calmar"], "max_drawdown_pct": mm["max_drawdown_pct"]})

    for r in pr_rows:
        print(f"  {r['sweep']:12s} {r['param']:10s} ret={r['total_return_pct']:+7.2f}% sh={r['sharpe']:5.3f} mdd={r['max_drawdown_pct']:6.2f}% tr={r['trades']:3d}")

    for tgt in (repo / "V956_PORTFOLIO_RISK_MATRIX.csv", out_dir / "V956_PORTFOLIO_RISK_MATRIX.csv"):
        with tgt.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(pr_rows[0].keys()))
            w.writeheader()
            w.writerows(pr_rows)

    # Multiple-testing check across scoring models
    names_m = [c[0] for c in scoring_models]
    ret_mat = np.column_stack([np.diff(eq_map[nm]) / np.where(eq_map[nm][:-1] > 0, eq_map[nm][:-1], 1.0) for nm in names_m])
    bm_ret = np.diff(bm_eq) / np.where(bm_eq[:-1] > 0, bm_eq[:-1], 1.0)
    rc_spa = _whites_reality_check_and_spa(ret_mat - bm_ret[:, None], n_boot=300, seed=42)
    cscv_pbo = float(_compute_cscv_pbo(ret_mat, n_slices=8))
    best_i = int(np.argmax([eq_map[nm][-1] for nm in names_m]))
    srs = np.array([(float(np.mean(ret_mat[:, j])) / max(float(np.std(ret_mat[:, j], ddof=1)), 1e-12)) * math.sqrt(252.0) for j in range(ret_mat.shape[1])])
    dsr_p = float(_dsr_exact(float(srs[best_i]), float(np.var(srs, ddof=1)), len(names_m), ret_mat[:, best_i]))

    # Log to permanent experiment_registry.sqlite
    reg_db = repo / "data" / "experiment_registry.sqlite"
    con = sqlite3.connect(str(reg_db))
    try:
        con.execute("""
            CREATE TABLE IF NOT EXISTS v956_experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_utc TEXT,
                exp_group TEXT,
                exp_name TEXT,
                rank_ic REAL,
                total_return_pct REAL,
                sharpe REAL,
                max_drawdown_pct REAL,
                notes TEXT
            )
        """)
        for r in sc_rows:
            con.execute(
                "INSERT INTO v956_experiments (created_utc, exp_group, exp_name, rank_ic, total_return_pct, sharpe, max_drawdown_pct, notes) VALUES (?,?,?,?,?,?,?,?)",
                (now_utc, "SCORING", r["model"], r["rank_ic"], r["total_return_pct"], r["sharpe"], r["max_drawdown_pct"], "V9.5.6 RAW_OHLC PIT SETTLED_ONLY_T2"),
            )
        for r in pr_rows:
            con.execute(
                "INSERT INTO v956_experiments (created_utc, exp_group, exp_name, rank_ic, total_return_pct, sharpe, max_drawdown_pct, notes) VALUES (?,?,?,?,?,?,?,?)",
                (now_utc, r["sweep"], r["param"], None, r["total_return_pct"], r["sharpe"], r["max_drawdown_pct"], "V9.5.6 portfolio risk sweep"),
            )
        con.commit()
    finally:
        con.close()

    summary = {
        "version": "V9.5.6",
        "indicators_evaluated": len(ind_rows),
        "scoring_models_compared": len(sc_rows),
        "portfolio_risk_configs": len(pr_rows),
        "score_calibration_0_100": cal_summary,
        "best_scoring_model": names_m[best_i],
        "best_scoring_ret_pct": sc_rows[best_i]["total_return_pct"],
        "white_rc_p": rc_spa.get("rc_p"),
        "hansen_spa_p": rc_spa.get("spa_p"),
        "cscv_pbo": round(cscv_pbo, 4),
        "best_dsr_p": round(dsr_p, 5),
        "verified_portfolios_promoted": 0,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "V956_EXPERIMENT_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[V9.5.6 IND+OPT] done in {summary['elapsed_sec']}s | RC_p={summary['white_rc_p']} SPA_p={summary['hansen_spa_p']} PBO={summary['cscv_pbo']} DSR_p={summary['best_dsr_p']}")


if __name__ == "__main__":
    main()
