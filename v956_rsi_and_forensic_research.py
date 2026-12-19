"""XTONY V9.5.6 — RSI Overbought Research & Deep Forensic Liquidity/Cost Audit.

Covers:
- Task 5: RSI thresholds (60..85), periods (5..28), dynamic penalty, combo gates (volume, EMA, trend, RS), regime-adaptive RSI
- Task 8: Forensic audit of HYP_V955_03_RS20_PLUS_LOWVOL20 (+1,909% -> +60%) & independent re-check of COMBO_TOP3_PLUS_LOWVOL (+406%)
          Top-20 trades, participation rate, limit-up days, drop-best-1/5/10/20 sensitivity, and 5×3 ADV×Cost matrix.
"""
from __future__ import annotations

import csv
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import ElasticNet

from v89_research_engine import compute_signals_v89
from v90_research_engine import load_panel_v90
from v91_canonical_portfolio import CanonicalPortfolioV91
from v954_pit_alpha_reset import _compute_clean_extra_factors, _cs_zscore_nan_safe, _metrics_from_eq
from v955_clean_research import _bt_v955_raw, _eval_ic_p5, _pit_eligible_mask_v955

warnings.filterwarnings("ignore", category=RuntimeWarning)


def _compute_rsi_period(C_raw: np.ndarray, period: int) -> np.ndarray:
    n_days, n_syms = C_raw.shape
    out = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    diff = np.full((n_days, n_syms), np.nan, dtype=np.float64)
    diff[1:] = C_raw[1:] - C_raw[:-1]
    gain = np.where(np.isfinite(diff), np.maximum(diff, 0.0), np.nan)
    loss = np.where(np.isfinite(diff), np.maximum(-diff, 0.0), np.nan)
    for t in range(period, n_days):
        gw = gain[t - period + 1 : t + 1]
        lw = loss[t - period + 1 : t + 1]
        cnt = np.sum(np.isfinite(gw), axis=0)
        ag = np.nanmean(gw, axis=0)
        al = np.nanmean(lw, axis=0)
        ok = (cnt >= max(4, period - 2)) & np.isfinite(ag) & np.isfinite(al)
        rs = np.where(al > 1e-12, ag / np.where(al > 1e-12, al, 1.0), np.inf)
        val = np.where(al <= 1e-12, np.where(ag > 1e-12, 100.0, 50.0), 100.0 - 100.0 / (1.0 + rs))
        out[t, ok] = val[ok].astype(np.float32)
    return out


def _compute_vol_ratio(V_raw: np.ndarray, win: int = 20) -> np.ndarray:
    n_days, n_syms = V_raw.shape
    out = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    for t in range(win, n_days):
        vp = V_raw[t - win : t]
        cnt = np.sum(np.isfinite(vp) & (vp > 0), axis=0)
        mu = np.nanmean(vp, axis=0)
        ok = (cnt >= int(win * 0.75)) & np.isfinite(V_raw[t]) & (V_raw[t] > 0) & np.isfinite(mu) & (mu > 0)
        out[t, ok] = (V_raw[t, ok] / mu[ok]).astype(np.float32)
    return out


def _compute_ema_dist(C_raw: np.ndarray, span: int = 20) -> np.ndarray:
    n_days, n_syms = C_raw.shape
    alpha = 2.0 / (span + 1.0)
    ema = np.full(n_syms, np.nan, dtype=np.float64)
    out = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    for t in range(n_days):
        x = C_raw[t]
        ok = np.isfinite(x) & (x > 0)
        init = ok & ~np.isfinite(ema)
        upd = ok & np.isfinite(ema)
        ema[init] = x[init]
        ema[upd] = alpha * x[upd] + (1.0 - alpha) * ema[upd]
        if t >= span:
            valid = ok & np.isfinite(ema) & (ema > 0)
            out[t, valid] = (x[valid] / ema[valid] - 1.0).astype(np.float32)
    return out


def main() -> None:
    t0 = time.time()
    repo = Path(__file__).resolve().parent
    out_dir = repo / "output" / "xtony" / "v956_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = load_panel_v90(repo / "data" / "market.sqlite")
    O_raw = np.asarray(panel["O_raw"], dtype=np.float64)
    H_raw = np.asarray(panel["H_raw"], dtype=np.float64)
    L_raw = np.asarray(panel["L_raw"], dtype=np.float64)
    C_raw = np.asarray(panel["C_raw"], dtype=np.float64)
    V_raw = np.asarray(panel["V_raw"], dtype=np.float64)
    raw_tv = np.asarray(panel["raw_turnover"], dtype=np.float64)
    q_ok = np.asarray(panel["quality_ok"], dtype=bool)
    C_adj = np.asarray(panel["C"], dtype=np.float64)
    bm_C = np.asarray(panel["bm_C"], dtype=np.float64)
    dates, syms = panel["dates"], panel["syms"]
    date_to_i = {d: i for i, d in enumerate(dates)}
    sym_to_i = {s: i for i, s in enumerate(syms)}
    n_days, n_syms = C_raw.shape

    _, base_mats, _, _ = compute_signals_v89(panel)
    extra = _compute_clean_extra_factors(panel)
    lv20 = extra["LOW_VOL_20"]
    rs20 = extra["RS_20"]

    z_lv20 = _cs_zscore_nan_safe(lv20)
    z_rs20 = _cs_zscore_nan_safe(rs20)
    z_overext = _cs_zscore_nan_safe(base_mats["OVEREXT_FILTER"])
    z_lowatr = _cs_zscore_nan_safe(base_mats["LOW_ATR_PCT"])
    z_ema = _cs_zscore_nan_safe(base_mats["EMA20_GT_EMA50"])
    z_macd = _cs_zscore_nan_safe(base_mats["MACD_POS"])

    # Compute EWMA94
    r1_adj = np.full((n_days, n_syms), np.nan)
    r1_adj[1:] = C_adj[1:] / np.where(C_adj[:-1] > 0, C_adj[:-1], np.nan) - 1.0
    ewma94 = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    var = np.full(n_syms, np.nan, dtype=np.float64)
    for t in range(1, n_days):
        r = r1_adj[t]
        ok = np.isfinite(r)
        var[ok & ~np.isfinite(var)] = r[ok & ~np.isfinite(var)] ** 2
        upd = ok & np.isfinite(var)
        var[upd] = 0.94 * var[upd] + 0.06 * (r[upd] ** 2)
        if t >= 20:
            vo = np.isfinite(var) & (var > 1e-12)
            ewma94[t, vo] = (-np.sqrt(var[vo])).astype(np.float32)
    z_ewma94 = _cs_zscore_nan_safe(ewma94)

    combo_top3_lv = ((z_overext + z_lowatr + z_ema + z_lv20) / 4.0).astype(np.float32)
    ic_weighted = (0.35 * z_lv20 + 0.25 * z_ewma94 + 0.20 * z_overext + 0.20 * z_lowatr).astype(np.float32)
    rs20_lv20 = (0.50 * z_rs20 + 0.50 * z_lv20).astype(np.float32)

    start_t = next(i for i, d in enumerate(dates) if d >= "2022-11-01")
    bm_eq = bm_C[start_t:] / bm_C[start_t] * 100_000.0
    eval_ts = list(range(start_t - 1, n_days - 10, 5))

    # ============================================================
    # PART A: RSI OVERBOUGHT / LATE-ENTRY RESEARCH (Task 5)
    # ============================================================
    rsi_cache = {p: _compute_rsi_period(C_raw, p) for p in (5, 7, 9, 14, 21, 28)}
    rsi14 = rsi_cache[14]
    vol_ratio = _compute_vol_ratio(V_raw, 20)
    ema20_dist = _compute_ema_dist(C_raw, 20)

    # Strictly causal regime (XU100 vs MA60)
    is_bear = np.zeros(n_days, dtype=bool)
    is_bull = np.zeros(n_days, dtype=bool)
    for t in range(60, n_days):
        ma60 = float(np.nanmean(bm_C[t - 59 : t + 1]))
        if ma60 > 0 and math.isfinite(bm_C[t]):
            d = bm_C[t] / ma60 - 1.0
            is_bear[t] = d <= -0.03
            is_bull[t] = d >= 0.03

    rsi_tests: list[tuple[str, str, np.ndarray, np.ndarray | None]] = [
        ("BASE_COMBO_NO_RSI_FILTER", "BASELINE", combo_top3_lv, None),
    ]
    # Threshold sweep on RSI14
    for thr in (60, 65, 70, 73, 75, 80, 85):
        m = np.isfinite(rsi14) & (rsi14 < float(thr))
        rsi_tests.append((f"RSI14_LT_{thr}", "THRESHOLD_SWEEP", combo_top3_lv, m))
    # Period sweep at threshold 70
    for per in (5, 7, 9, 21, 28):
        m = np.isfinite(rsi_cache[per]) & (rsi_cache[per] < 70.0)
        rsi_tests.append((f"RSI{per}_LT_70", "PERIOD_SWEEP", combo_top3_lv, m))
    # Dynamic soft penalty for RSI14 > 70
    pen = np.where(np.isfinite(rsi14) & (rsi14 > 70.0), (rsi14 - 70.0) / 30.0 * 0.5, 0.0).astype(np.float32)
    rsi_tests.append(("RSI14_SOFT_PENALTY_GT70", "DYNAMIC_PENALTY", (combo_top3_lv - pen).astype(np.float32), None))
    # Regime-adaptive RSI14 (BEAR <65, SIDEWAYS <73, BULL <82)
    reg_thr = np.where(is_bear, 65.0, np.where(is_bull, 82.0, 73.0))[:, None]
    m_reg = np.isfinite(rsi14) & (rsi14 < reg_thr)
    rsi_tests.append(("RSI14_REGIME_ADAPTIVE", "REGIME_ADAPTIVE", combo_top3_lv, m_reg))
    # Trend continuation vs overbought combos
    m_ema_ok = np.isfinite(rsi14) & ((rsi14 < 73.0) | (ema20_dist < 0.08))
    rsi_tests.append(("RSI14_LT73_OR_EMA20DIST_LT8PCT", "COMBO_GATE", combo_top3_lv, m_ema_ok))
    m_rs_ok = np.isfinite(rsi14) & ((rsi14 < 73.0) | (rs20 > 0.05))
    rsi_tests.append(("RSI14_LT73_OR_RS20_GT5PCT", "COMBO_GATE", combo_top3_lv, m_rs_ok))
    m_vol_ok = np.isfinite(rsi14) & ((rsi14 < 73.0) | (vol_ratio > 1.2))
    rsi_tests.append(("RSI14_LT73_OR_VOLR_GT1.2", "COMBO_GATE", combo_top3_lv, m_vol_ok))
    m_tr_ok = np.isfinite(rsi14) & ((rsi14 < 73.0) | (base_mats["EMA20_GT_EMA50"] > 0))
    rsi_tests.append(("RSI14_LT73_OR_TREND_UP", "COMBO_GATE", combo_top3_lv, m_tr_ok))
    # Inverse diagnostic: high RSI (>73) ONLY!
    m_hi = np.isfinite(rsi14) & (rsi14 >= 73.0)
    rsi_tests.append(("DIAG_ONLY_RSI14_GE_73", "DIAGNOSTIC_HIGH_RSI", combo_top3_lv, m_hi))

    rsi_rows: list[dict[str, Any]] = []
    print("=== PART A: RSI OVERBOUGHT RESEARCH (ADV>=5M, 20 bps, SETTLED_ONLY_T2) ===")
    for nm, grp, smat, emask in rsi_tests:
        ic_m = _eval_ic_p5(smat, C_raw, O_raw, raw_tv, q_ok, eval_ts, extra_mask=emask, min_adv=5_000_000.0)
        eq, n_tr, _ = _bt_v955_raw(panel, smat, start_t, top_k=5, holding_days=20, min_adv=5_000_000.0, cost_bps=20.0, cap=100_000.0, extra_mask=emask)
        mm = _metrics_from_eq(eq, bm_eq)
        rsi_rows.append({
            "experiment": nm,
            "group": grp,
            "trades": n_tr,
            "rank_ic": ic_m["rank_ic"],
            "p5_pct": ic_m["p5_pct"],
            "total_return_pct": mm["total_return_pct"],
            "cagr_pct": mm["cagr_pct"],
            "sharpe": mm["sharpe"],
            "sortino": mm["sortino"],
            "calmar": mm["calmar"],
            "max_drawdown_pct": mm["max_drawdown_pct"],
        })
        print(f"  {nm:32s} ret={mm['total_return_pct']:+7.2f}% sh={mm['sharpe']:5.3f} mdd={mm['max_drawdown_pct']:6.2f}% ic={ic_m['rank_ic']:+.5f} p5={ic_m['p5_pct']:5.1f}%")

    with (repo / "V956_RSI_OVERBOUGHT_RESEARCH.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rsi_rows[0].keys()))
        w.writeheader()
        w.writerows(rsi_rows)
    with (out_dir / "V956_RSI_OVERBOUGHT_RESEARCH.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rsi_rows[0].keys()))
        w.writeheader()
        w.writerows(rsi_rows)

    # ============================================================
    # PART B: FORENSIC AUDIT OF RS20+LV20 (+1909%) & COMBO (+406%)
    # ============================================================
    print("=== PART B: FORENSIC TOP-20 TRADES (HYP_V955_03_RS20_PLUS_LOWVOL20) ===")
    can = CanonicalPortfolioV91(initial_capital=100_000.0, cost_bps=20.0, max_positions=5, max_weight_per_symbol=0.2, cash_reuse_mode="SETTLED_ONLY_T2")
    for t in range(start_t, n_days):
        t_sig = t - 1
        ok = _pit_eligible_mask_v955(C_raw, raw_tv, q_ok, t_sig, min_adv=5_000_000.0, min_hist=60) & np.isfinite(rs20_lv20[t_sig])
        cands = []
        if ok.sum() >= 5:
            idx_ok = np.where(ok)[0]
            ord_i = np.argsort(-rs20_lv20[t_sig, idx_ok], kind="mergesort")[:5]
            cands = [int(idx_ok[i]) for i in ord_i]
        can.step_day(t, dates, syms, O_raw, H_raw, L_raw, C_raw, cands, holding_days=20)

    all_trades = sorted(can.trades, key=lambda x: x["pnl"], reverse=True)
    total_pnl = sum(float(x["pnl"]) for x in all_trades)
    top20_rows: list[dict[str, Any]] = []
    for rank, tr in enumerate(all_trades[:20], 1):
        si = sym_to_i[tr["symbol"]]
        ei = date_to_i[tr["entry_day"]]
        xi = date_to_i[tr["exit_day"]]
        adv_entry = float(np.nanmean(raw_tv[max(0, ei - 20) : ei, si])) if ei > 0 else 0.0
        # Approximate order notional ~20% of equity at entry
        est_notional = abs(float(tr["pnl"]) / max(abs(float(tr["ret"])), 1e-4))
        part_pct = (est_notional / adv_entry * 100.0) if adv_entry > 0 else 999.0
        # Count limit-up-like days (>= +9.0%) inside holding period
        r_hold = C_raw[ei : xi + 1, si] / np.where(C_raw[ei - 1 : xi, si] > 0, C_raw[ei - 1 : xi, si], np.nan) - 1.0
        lu_days = int(np.sum(np.isfinite(r_hold) & (r_hold >= 0.09)))
        ld_days = int(np.sum(np.isfinite(r_hold) & (r_hold <= -0.09)))
        top20_rows.append({
            "rank": rank,
            "symbol": tr["symbol"],
            "entry_day": tr["entry_day"],
            "exit_day": tr["exit_day"],
            "entry_px": round(float(tr["entry_px"]), 2),
            "exit_px": round(float(tr["exit_px"]), 2),
            "ret_pct": round(float(tr["ret"]) * 100.0, 2),
            "pnl_tl": round(float(tr["pnl"]), 2),
            "adv20_entry_m_tl": round(adv_entry / 1e6, 2),
            "est_order_part_adv_pct": round(part_pct, 2),
            "limit_up_days_ge9pct": lu_days,
            "limit_down_days_le_m9pct": ld_days,
        })
        if rank <= 10:
            print(f"  #{rank:2d} {tr['symbol']:10s} {tr['entry_day']}->{tr['exit_day']} ret={tr['ret']*100:+6.1f}% pnl={tr['pnl']:+10,.0f} adv={adv_entry/1e6:6.1f}M part={part_pct:4.2f}% LU={lu_days}")

    with (repo / "V956_FORENSIC_TOP20_TRADES.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(top20_rows[0].keys()))
        w.writeheader()
        w.writerows(top20_rows)
    with (out_dir / "V956_FORENSIC_TOP20_TRADES.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(top20_rows[0].keys()))
        w.writeheader()
        w.writerows(top20_rows)

    drop_sens = {}
    for k in (1, 5, 10, 20):
        rem_pnl = sum(float(x["pnl"]) for x in all_trades[k:])
        drop_sens[f"drop_top_{k}_pnl_tl"] = round(rem_pnl, 2)
        drop_sens[f"drop_top_{k}_ret_pct"] = round(rem_pnl / 100_000.0 * 100.0, 2)
    drop_sens["total_realized_pnl_tl"] = round(total_pnl, 2)
    drop_sens["top20_pnl_share_pct"] = round(sum(float(x["pnl"]) for x in all_trades[:20]) / max(total_pnl, 1.0) * 100.0, 2)
    print("  Drop sensitivity:", json.dumps(drop_sens))

    # ============================================================
    # PART C: FULL 5×3 LIQUIDITY × COST MATRIX (ADV 5/10/25/50/100M × 20/50/100 bps)
    # ============================================================
    # Quick expanding ElasticNet
    enet_score = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    feats_stack = [z_lv20, z_overext, z_lowatr, z_ema, z_macd, z_rs20]
    retrain_ts = list(range(start_t - 1, n_days, 25))
    for i_rt, t_rt in enumerate(retrain_ts):
        X_tr, y_tr = [], []
        t_end = t_rt - 25
        for ts in range(max(80, t_end - 400), t_end, 10):
            ok_s = _pit_eligible_mask_v955(C_raw, raw_tv, q_ok, ts, min_adv=5_000_000.0, min_hist=60)
            fm = np.column_stack([f[ts] for f in feats_stack])
            yf = C_raw[ts + 10] / np.where(C_raw[ts] > 0, C_raw[ts], np.nan) - 1.0
            vv = ok_s & np.all(np.isfinite(fm), axis=1) & np.isfinite(yf)
            if vv.sum() >= 20:
                X_tr.append(fm[vv])
                y_tr.append(np.clip(yf[vv], -0.4, 0.4))
        if not X_tr:
            continue
        mdl = ElasticNet(alpha=0.005, l1_ratio=0.5, max_iter=1000, random_state=42)
        mdl.fit(np.vstack(X_tr), np.concatenate(y_tr))
        t_nxt = retrain_ts[i_rt + 1] if i_rt + 1 < len(retrain_ts) else n_days
        for tp in range(t_rt, t_nxt):
            fp = np.column_stack([f[tp] for f in feats_stack])
            vp = np.all(np.isfinite(fp), axis=1)
            if vp.sum() > 0:
                enet_score[tp, vp] = mdl.predict(fp[vp]).astype(np.float32)

    finalists = [
        ("COMBO_TOP3_PLUS_LOWVOL", combo_top3_lv),
        ("HYP_V955_03_RS20_PLUS_LOWVOL20", rs20_lv20),
        ("IC_WEIGHTED", ic_weighted),
        ("LOW_VOL_20", lv20),
        ("ML_ELASTICNET", enet_score),
    ]
    mat_rows: list[dict[str, Any]] = []
    print("=== PART C: 5x3 ADV x COST MATRIX ===")
    for nm, smat in finalists:
        for adv_m in (5, 10, 25, 50, 100):
            for bps in (20, 50, 100):
                eq, n_tr, _ = _bt_v955_raw(
                    panel, smat, start_t, top_k=5, holding_days=20,
                    min_adv=float(adv_m * 1_000_000), cost_bps=float(bps), cap=100_000.0
                )
                mm = _metrics_from_eq(eq, bm_eq)
                mat_rows.append({
                    "model": nm,
                    "min_adv_m_tl": adv_m,
                    "cost_bps": bps,
                    "trades": n_tr,
                    "total_return_pct": mm["total_return_pct"],
                    "cagr_pct": mm["cagr_pct"],
                    "sharpe": mm["sharpe"],
                    "sortino": mm["sortino"],
                    "calmar": mm["calmar"],
                    "max_drawdown_pct": mm["max_drawdown_pct"],
                })
        sub = [r for r in mat_rows if r["model"] == nm and r["cost_bps"] == 50]
        print(f"  {nm:32s} @50bps: " + " | ".join(f"ADV{r['min_adv_m_tl']}M={r['total_return_pct']:+.1f}%" for r in sub))

    with (repo / "V956_LIQUIDITY_COST_MATRIX.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mat_rows[0].keys()))
        w.writeheader()
        w.writerows(mat_rows)
    with (out_dir / "V956_LIQUIDITY_COST_MATRIX.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mat_rows[0].keys()))
        w.writeheader()
        w.writerows(mat_rows)

    summary = {
        "drop_sensitivity_rs20_lv20": drop_sens,
        "rsi_experiments": len(rsi_rows),
        "liquidity_cost_scenarios": len(mat_rows),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "v956_rsi_and_forensic_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[V9.5.6 RSI+FORENSIC] done in {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
