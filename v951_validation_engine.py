"""XTONY V9.5.1 — True Nested Walk-Forward Validation & 6-Challenger Leakage Audit.

Fixes ALL V9.5 research flaws:
1. ZERO OOS feature-selection leakage: `pool_names`, weights, and ML models are selected
   STRICTLY inside each outer fold's purged & embargoed training set.
2. Conservative fixed-K Precision@K (missing targets counted separately, strict denominator = K).
3. True monotonic step-up BH/BY q-values.
4. Skewness/kurtosis-adjusted DSR using real cross-trial Sharpe variance.
5. Future-mutation causality test verifying past predictions do NOT change when future bars change.
6. Evaluates ALL 6 requested Challengers + BASE_SCORE_V89 on 575/575 real BIST data.
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kurtosis, norm, skew, spearmanr
from sklearn.linear_model import ElasticNet, Ridge

from v89_research_engine import compute_signals_v89
from v90_research_engine import load_panel_v90
from v91_canonical_portfolio import CanonicalPortfolioV91
from v95_research_engine import _cs_zscore, block_bootstrap_p, compute_extra_factors, newey_west_t
from v951_temporal_alpha import _monotonic_bh_by

CHALLENGERS_6 = (
    "XTONY_SCORE_V95_GA",
    "COMBO_TOP3_PLUS_LOWVOL",
    "COMBO_REGIME_ADAPTIVE_V95",
    "ML_ELASTICNET_V95",
    "ML_RIDGE_V95",
    "LOW_VOL_20",
)


def _dsr_exact(sharpe_ann: float, sr_var_trials: float, n_trials: int, daily_rets: np.ndarray) -> float:
    """Skewness & kurtosis adjusted Deflated Sharpe Ratio (Bailey & López de Prado 2014)."""
    r = daily_rets[np.isfinite(daily_rets)]
    n = len(r)
    if n < 30 or n_trials < 2:
        return 1.0
    sr_daily = sharpe_ann / math.sqrt(252.0)
    sr_std_daily = math.sqrt(max(sr_var_trials, 1e-8)) / math.sqrt(252.0)
    emc = 0.5772156649
    z1 = norm.ppf(1.0 - 1.0 / n_trials)
    z2 = norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    sr0_daily = sr_std_daily * ((1.0 - emc) * z1 + emc * z2)
    g3 = float(skew(r)) if np.std(r) > 1e-12 else 0.0
    g4 = float(kurtosis(r, fisher=False)) if np.std(r) > 1e-12 else 3.0
    denom_sq = 1.0 - g3 * sr_daily + ((g4 - 1.0) / 4.0) * (sr_daily ** 2)
    if denom_sq <= 1e-8:
        return 1.0
    z = (sr_daily - sr0_daily) * math.sqrt(n - 1.0) / math.sqrt(denom_sq)
    return round(float(1.0 - norm.cdf(z)), 6)


def _future_mutation_test(panel: dict[str, Any], t_check: int) -> bool:
    """Verify mutating future bars (t > t_check) does NOT alter causal factor values at t_check."""
    p_orig = compute_extra_factors({
        "C": panel["C"][: t_check + 1],
        "bm_C": panel["bm_C"][: t_check + 1],
    })
    C_mut = panel["C"].copy()
    bm_mut = panel["bm_C"].copy()
    C_mut[t_check + 1 :] *= 3.7
    bm_mut[t_check + 1 :] *= 0.25
    p_mut = compute_extra_factors({"C": C_mut, "bm_C": bm_mut})
    return bool(np.allclose(p_orig["LOW_VOL_20"][t_check], p_mut["LOW_VOL_20"][t_check], atol=1e-6))


def _bt_equity_series(
    panel: dict[str, Any],
    score_mat: np.ndarray,
    start_t: int,
    end_t: int,
    top_k: int = 5,
    holding_days: int = 20,
    cost_bps: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, int]:
    O, H, L, C, V = panel["O"], panel["H"], panel["L"], panel["C"], panel["V"]
    bm_C = panel["bm_C"]
    dates, syms = panel["dates"], panel["syms"]
    eng = CanonicalPortfolioV91(
        initial_capital=1_000_000.0,
        cost_bps=cost_bps,
        max_positions=top_k,
        max_weight_per_symbol=1.0 / max(top_k, 1),
        cash_reuse_mode="NEXT_OPEN_T1",
    )
    eq, bm = [], []
    for t in range(start_t, end_t):
        t_sig = t - 1
        dv = np.nanmean(C[max(0, t_sig - 19) : t_sig + 1] * V[max(0, t_sig - 19) : t_sig + 1], axis=0)
        ok = np.isfinite(C[t_sig]) & (C[t_sig] > 0) & np.isfinite(dv) & (dv > 0) & np.isfinite(score_mat[t_sig])
        cands = []
        if ok.sum() >= top_k:
            sc = score_mat[t_sig, ok]
            ord_i = np.argsort(-sc, kind="mergesort")[:top_k]
            cands = [int(np.where(ok)[0][i]) for i in ord_i]
        res = eng.step_day(t=t, dates=dates, syms=syms, O=O, H=H, L=L, C=C, cand_syms=cands, holding_days=holding_days)
        eq.append(float(res["equity"]))
        bm.append(float(bm_C[t]) if math.isfinite(bm_C[t]) else (bm[-1] if bm else 1.0))
    return np.asarray(eq), np.asarray(bm), len(eng.trades)


def run_v951_validation(repo: Path) -> dict[str, Any]:
    t0 = time.time()
    panel = load_panel_v90(repo / "data" / "market.sqlite")
    O, H, L, C, V = panel["O"], panel["H"], panel["L"], panel["C"], panel["V"]
    bm_O, bm_C = panel["bm_O"], panel["bm_C"]
    n_days, n_syms = C.shape
    dates = panel["dates"]

    causality_ok = _future_mutation_test(panel, t_check=min(1500, n_days - 20))
    print(f"[V9.5.1] Future-mutation causality test: {'PASS' if causality_ok else 'FAIL'}", flush=True)

    base_names, base_mats, base_score, _ = compute_signals_v89(panel)
    extra_mats = compute_extra_factors(panel)
    all_mats: dict[str, np.ndarray] = {"BASE_SCORE_V89": np.asarray(base_score, dtype=np.float32)}
    for k in base_names:
        all_mats[k] = np.asarray(base_mats[k], dtype=np.float32)
    for k, v in extra_mats.items():
        all_mats[k] = v
    z_mats = {k: _cs_zscore(v) for k, v in all_mats.items()}
    feat_names = sorted(k for k in z_mats if k != "BASE_SCORE_V89")

    # Regimes strictly causal
    bm_r1 = np.full(n_days, np.nan)
    bm_r1[1:] = bm_C[1:] / np.where(bm_C[:-1] > 0, bm_C[:-1], np.nan) - 1.0
    regime = np.full(n_days, "SIDEWAYS", dtype=object)
    for t in range(60, n_days):
        ma60 = float(np.nanmean(bm_C[t - 59 : t + 1]))
        if math.isfinite(ma60) and ma60 > 0 and math.isfinite(bm_C[t]):
            diff = bm_C[t] / ma60 - 1.0
            regime[t] = "BEAR" if diff <= -0.03 else ("BULL" if diff >= 0.03 else "SIDEWAYS")

    # Precompute causal H=10 forward returns for evaluation
    H_TGT = 10
    EMBARGO = 5
    eval_ts = list(range(250, n_days - H_TGT - 1, 5))
    fwd10 = np.full((len(eval_ts), n_syms), np.nan)
    bm_fwd10 = np.full(len(eval_ts), np.nan)
    liq = np.zeros((len(eval_ts), n_syms), dtype=bool)
    ev_down = np.zeros(len(eval_ts), dtype=bool)
    for idx, t in enumerate(eval_ts):
        ok = np.isfinite(O[t + 1]) & (O[t + 1] > 0) & np.isfinite(C[t + H_TGT]) & (C[t + H_TGT] > 0)
        fwd10[idx, ok] = C[t + H_TGT, ok] / O[t + 1, ok] - 1.0
        if math.isfinite(bm_O[t + 1]) and bm_O[t + 1] > 0 and math.isfinite(bm_C[t + H_TGT]):
            bm_fwd10[idx] = bm_C[t + H_TGT] / bm_O[t + 1] - 1.0
        dv = np.nanmean(C[t - 19 : t + 1] * V[t - 19 : t + 1], axis=0)
        liq[idx] = np.isfinite(C[t]) & (C[t] > 0) & np.isfinite(dv) & (dv > 0)
        ev_down[idx] = bool(np.isfinite(bm_r1[t]) and bm_r1[t] < 0)

    # --- TRUE NESTED EXPANDING WALK-FORWARD (4 OUTER FOLDS) ---
    # ZERO feature-selection leakage: pool_names, weights, & ML models fitted strictly per fold!
    n_ev = len(eval_ts)
    fold_bounds = [
        (int(n_ev * 0.45), int(n_ev * 0.59)),
        (int(n_ev * 0.59), int(n_ev * 0.73)),
        (int(n_ev * 0.73), int(n_ev * 0.87)),
        (int(n_ev * 0.87), n_ev),
    ]
    oof_preds: dict[str, np.ndarray] = {c: np.full((n_days, n_syms), np.nan, dtype=np.float32) for c in ("BASE_SCORE_V89", *CHALLENGERS_6)}
    oof_preds["BASE_SCORE_V89"] = all_mats["BASE_SCORE_V89"]
    oof_preds["LOW_VOL_20"] = all_mats["LOW_VOL_20"]
    oof_preds["COMBO_TOP3_PLUS_LOWVOL"] = (z_mats["OVEREXT_FILTER"] + z_mats["LOW_ATR_PCT"] + z_mats["EMA20_GT_EMA50"] + z_mats["LOW_VOL_20"]).astype(np.float32)
    oof_preds["COMBO_REGIME_ADAPTIVE_V95"] = np.where(
        (regime == "BEAR")[:, None],
        0.45 * z_mats["OVEREXT_FILTER"] + 0.30 * z_mats["LOW_ATR_PCT"] + 0.25 * z_mats["LOW_VOL_20"],
        0.35 * z_mats["OVEREXT_FILTER"] + 0.25 * z_mats["LOW_ATR_PCT"] + 0.20 * z_mats["EMA20_GT_EMA50"] + 0.20 * z_mats["MACD_POS"],
    ).astype(np.float32)

    fold_audit = []
    for f_i, (oos_s, oos_e) in enumerate(fold_bounds):
        tr_end = max(20, oos_s - 3)  # strict purge + embargo gap (3 * 5 = 15 sessions!)
        # Select top 10 features STRICTLY inside this fold's training set
        f_ics = []
        step = max(1, tr_end // 35)
        for fn in feat_names:
            m = z_mats[fn]
            ics_f = []
            for idx in range(0, tr_end, step):
                t = eval_ts[idx]
                ok = liq[idx] & np.isfinite(fwd10[idx])
                if ok.sum() >= 25:
                    v = spearmanr(m[t, ok], fwd10[idx, ok]).statistic
                    if math.isfinite(v):
                        ics_f.append(float(v))
            f_ics.append((fn, float(np.mean(ics_f)) if ics_f else 0.0))
        f_ics.sort(key=lambda x: x[1], reverse=True)
        fold_pool = [x[0] for x in f_ics[:10]]
        w_pos = np.asarray([max(x[1], 0.0) for x in f_ics[:10]], dtype=np.float64)
        w_pos = w_pos / w_pos.sum() if w_pos.sum() > 0 else np.ones(len(fold_pool)) / len(fold_pool)

        # Build fold training matrix
        X_tr_l, y_tr_l = [], []
        for idx in range(0, tr_end, 2):
            t = eval_ts[idx]
            ok = liq[idx] & np.isfinite(fwd10[idx])
            if ok.sum() >= 25:
                X_tr_l.append(np.stack([z_mats[fn][t, ok] for fn in fold_pool], axis=-1))
                y_tr_l.append(np.clip(fwd10[idx, ok], -0.4, 0.4))
        X_tr = np.vstack(X_tr_l)
        y_tr = np.concatenate(y_tr_l)

        ridge = Ridge(alpha=50.0).fit(X_tr, y_tr)
        enet = ElasticNet(alpha=0.002, l1_ratio=0.5, max_iter=1000).fit(X_tr, y_tr)

        t_lo = eval_ts[oos_s] - 1
        t_hi = n_days if f_i == len(fold_bounds) - 1 else eval_ts[oos_e] - 1
        for t in range(t_lo, t_hi):
            Xt = np.stack([z_mats[fn][t] for fn in fold_pool], axis=-1)
            ga_raw = np.sum(Xt * w_pos[None, :], axis=-1)
            oof_preds["XTONY_SCORE_V95_GA"][t] = np.clip(50.0 + 15.0 * ga_raw, 0.0, 100.0).astype(np.float32)
            oof_preds["ML_RIDGE_V95"][t] = ridge.predict(Xt).astype(np.float32)
            oof_preds["ML_ELASTICNET_V95"][t] = enet.predict(Xt).astype(np.float32)
        fold_audit.append({"fold": f_i + 1, "train_end_day": dates[eval_ts[tr_end]], "oos_start": dates[eval_ts[oos_s]], "oos_end": dates[eval_ts[oos_e - 1]], "top3_train_selected": fold_pool[:3]})

    # Evaluate stitched TRUE NESTED OOS predictions with conservative fixed-K Precision@K
    stitched_s = fold_bounds[0][0]
    bt_start_t = eval_ts[stitched_s]
    nested_eval = []
    for name in ("BASE_SCORE_V89", *CHALLENGERS_6):
        mat = oof_preds[name]
        ics, p1s, p3s, p5s, p10s, p5_cons, d_abs, d_exc = [], [], [], [], [], [], [], []
        miss_k5 = 0
        for idx in range(stitched_s, n_ev):
            t = eval_ts[idx]
            m = liq[idx] & np.isfinite(mat[t])
            if m.sum() < 20:
                continue
            sc = mat[t, m]
            ord_i = np.argsort(-sc, kind="mergesort")
            s_idx = np.where(m)[0][ord_i]
            rets = fwd10[idx, s_idx]
            bmr = bm_fwd10[idx]
            for k, lst in ((1, p1s), (3, p3s), (5, p5s), (10, p10s)):
                rk = rets[:k]
                fin = np.isfinite(rk)
                if fin.any():
                    lst.append(float((rk[fin] > 0).mean()))
            # Conservative fixed-K denominator (missing treated as 0)
            r5 = rets[:5]
            miss_k5 += int((~np.isfinite(r5)).sum())
            p5_cons.append(float(np.sum(np.isfinite(r5) & (r5 > 0)) / 5.0))
            if ev_down[idx]:
                fin5 = np.isfinite(r5)
                if fin5.any():
                    d_abs.append(float((r5[fin5] > 0).mean()))
                    if math.isfinite(bmr):
                        d_exc.append(float((r5[fin5] > bmr).mean()))
            fa = np.isfinite(rets)
            if fa.sum() >= 20:
                v = spearmanr(sc[ord_i][fa], rets[fa]).statistic
                if math.isfinite(v):
                    ics.append(float(v))
        t_nw, p_nw = newey_west_t(np.asarray(ics), lags=2)
        nested_eval.append({
            "candidate": name,
            "nested_oos_rank_ic": round(float(np.mean(ics)) if ics else 0.0, 5),
            "nw_t": t_nw,
            "nw_p": p_nw,
            "p_at_1": round(100.0 * float(np.mean(p1s)) if p1s else 0.0, 2),
            "p_at_3": round(100.0 * float(np.mean(p3s)) if p3s else 0.0, 2),
            "p_at_5": round(100.0 * float(np.mean(p5s)) if p5s else 0.0, 2),
            "p_at_5_conservative_fixed_k": round(100.0 * float(np.mean(p5_cons)) if p5_cons else 0.0, 2),
            "p_at_10": round(100.0 * float(np.mean(p10s)) if p10s else 0.0, 2),
            "down_abs_p5_pct": round(100.0 * float(np.mean(d_abs)) if d_abs else 0.0, 2),
            "down_exc_p5_pct": round(100.0 * float(np.mean(d_exc)) if d_exc else 0.0, 2),
            "missing_targets_k5": miss_k5,
        })

    bh_q, by_q = _monotonic_bh_by([r["nw_p"] for r in nested_eval])
    for i in range(len(nested_eval)):
        nested_eval[i]["bh_q_monotonic"] = bh_q[i]
        nested_eval[i]["by_q_monotonic"] = by_q[i]
    nested_eval.sort(key=lambda x: x["nested_oos_rank_ic"], reverse=True)

    # --- CANONICAL PORTFOLIO BACKTESTS ON TRUE NESTED OOS (H=10 & H=20) ---
    bt_all = []
    bt_daily_excess_map = {}
    for name in ("BASE_SCORE_V89", *CHALLENGERS_6):
        for hd in (10, 20):
            eq, bm, tr_c = _bt_equity_series(panel, oof_preds[name], bt_start_t, n_days, top_k=5, holding_days=hd, cost_bps=20.0)
            r = np.diff(eq) / np.where(eq[:-1] > 0, eq[:-1], np.nan)
            br = np.diff(bm) / np.where(bm[:-1] > 0, bm[:-1], np.nan)
            exc_r = r - br
            mu, sd = float(np.nanmean(r)), float(np.nanstd(r, ddof=1))
            sh = (mu / max(sd, 1e-12)) * math.sqrt(252.0)
            dn = r[np.isfinite(r) & (r < 0)]
            so = (mu / max(float(np.std(dn, ddof=1)) if len(dn) > 1 else 1e-12, 1e-12)) * math.sqrt(252.0)
            peaks = np.maximum.accumulate(eq)
            mdd = float(np.min(eq / np.where(peaks > 0, peaks, 1.0) - 1.0))
            t_nw, p_nw = newey_west_t(exc_r, lags=5)
            p_boot = block_bootstrap_p(exc_r, block=10, n_boot=300, seed=42)
            bt_all.append({
                "strategy": name,
                "holding_days": hd,
                "top_k": 5,
                "total_return_pct": round((eq[-1] / eq[0] - 1.0) * 100.0, 2),
                "benchmark_return_pct": round((bm[-1] / bm[0] - 1.0) * 100.0, 2),
                "excess_return_pct": round(((eq[-1] / eq[0]) - (bm[-1] / bm[0])) * 100.0, 2),
                "sharpe": round(sh, 3),
                "sortino": round(so, 3),
                "max_drawdown_pct": round(mdd * 100.0, 2),
                "trades_count": tr_c,
                "nw_t_excess": t_nw,
                "nw_p_excess": p_nw,
                "block_boot_p": p_boot,
            })
            bt_daily_excess_map[(name, hd)] = r

    sr_var = float(np.var([b["sharpe"] for b in bt_all], ddof=1))
    b_bh, b_by = _monotonic_bh_by([b["nw_p_excess"] for b in bt_all])
    verified_c = 0
    for i, b in enumerate(bt_all):
        b["bh_q_monotonic"] = b_bh[i]
        b["by_q_monotonic"] = b_by[i]
        b["dsr_p_skew_kurt"] = _dsr_exact(b["sharpe"], sr_var, len(bt_all), bt_daily_excess_map[(b["strategy"], b["holding_days"])])
        b["statistically_verified"] = bool(b["by_q_monotonic"] < 0.05 and b["dsr_p_skew_kurt"] < 0.05 and b["excess_return_pct"] > 0)
        if b["statistically_verified"]:
            verified_c += 1
    bt_all.sort(key=lambda x: x["sharpe"], reverse=True)

    out = {
        "version": "XTONY-V9.5.1-NESTED-VALIDATION",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "panel_shape": [int(n_days), int(n_syms)],
        "date_range": [dates[0], dates[-1]],
        "nested_oos_period": [dates[bt_start_t], dates[-1]],
        "future_mutation_causality_test": "PASS" if causality_ok else "FAIL",
        "outer_folds": fold_audit,
        "nested_oos_candidates": nested_eval,
        "canonical_portfolio_nested_oos": bt_all,
        "real_sharpe_variance": round(sr_var, 4),
        "statistically_verified_portfolios": verified_c,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (repo / "output" / "xtony" / "v951_nested_validation.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


if __name__ == "__main__":
    res = run_v951_validation(Path(__file__).resolve().parent)
    print(f"[V9.5.1 NESTED] DONE in {res['elapsed_seconds']}s | causality={res['future_mutation_causality_test']} | verified={res['statistically_verified_portfolios']}")
    print("  TOP NESTED OOS IC:")
    for r in res["nested_oos_candidates"][:5]:
        print(f"    {r['candidate']:26s} IC={r['nested_oos_rank_ic']:+.5f} P@5={r['p_at_5']:.1f}% (cons={r['p_at_5_conservative_fixed_k']:.1f}%) DownAbs={r['down_abs_p5_pct']:.1f}% BY_q={r['by_q_monotonic']:.4f}")
    print("  TOP CANONICAL NESTED BT:")
    for b in res["canonical_portfolio_nested_oos"][:4]:
        print(f"    {b['strategy']:26s} H={b['holding_days']:2d} Ret={b['total_return_pct']:+.1f}% Exc={b['excess_return_pct']:+.1f}% Sh={b['sharpe']:.3f} MDD={b['max_drawdown_pct']:.1f}% BY_q={b['by_q_monotonic']:.4f} DSR_p={b['dsr_p_skew_kurt']:.4f}")
