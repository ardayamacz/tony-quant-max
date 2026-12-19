"""XTONY V9.6.2 — P0 Forensic Audit: LTR Seed/Group/Accounting Verification, Raw SMA63/Limit-Lock Audit,
3-Scenario Stop-Loss Execution Simulator, and Earlier-Period Crash Validation.

Zero look-ahead leakage. Strictly read-only against market.sqlite. Zero Champion promotion.
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import lightgbm as lgb
import xgboost as xgb

from v960_alpha_ml_and_perf import (
    load_panel,
    compute_features,
    FACTOR_COLS,
    TRAIN_END,
    OOS_START,
    PURGE_SESSIONS,
)
from v961_risk_intelligence import compute_risk_components, compute_future_max_dd, CRASH_NAMES

REPO = Path(__file__).resolve().parent
OUT_DIR = REPO / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_rank_data(feats, y_exc, liq_mask, indices, stride=3):
    Xs, ys_rel, groups = [], [], []
    for t in indices[::stride]:
        ok = liq_mask[t] & np.isfinite(y_exc[t])
        if ok.sum() < 40:
            continue
        mat = np.column_stack([feats[c][t, ok] for c in FACTOR_COLS])
        keep = np.isfinite(mat).sum(axis=1) >= 12
        if keep.sum() < 30:
            continue
        yv = y_exc[t, ok][keep]
        rel = pd.qcut(pd.Series(yv).rank(method="first"), 5, labels=False).to_numpy(dtype=int)
        Xs.append(np.where(np.isfinite(mat[keep]), mat[keep], 0.0))
        ys_rel.append(rel)
        groups.append(int(keep.sum()))
    assert sum(groups) == sum(len(y) for y in ys_rel), "Ranking group size mismatch"
    return np.vstack(Xs), np.concatenate(ys_rel), groups


def predict_matrix(model, feats, liq_mask, t_indices):
    T, N = liq_mask.shape
    preds = np.full((T, N), np.nan)
    for t in t_indices:
        idx = np.where(liq_mask[t])[0]
        if len(idx) < 10:
            continue
        mat = np.column_stack([feats[c][t, idx] for c in FACTOR_COLS])
        keep = np.isfinite(mat).sum(axis=1) >= 12
        if keep.sum() < 5:
            continue
        preds[t, idx[keep]] = model.predict(np.where(np.isfinite(mat[keep]), mat[keep], 0.0))
    return preds


def independent_ledger_sim(
    preds: np.ndarray,
    dates: pd.DatetimeIndex,
    syms: list[str],
    arr: dict[str, np.ndarray],
    oos_idx: list[int],
    top_k: int = 10,
    rebal_step: int = 20,
    initial_capital: float = 100_000.0,
    cost_one_way: float = 0.00125,
    stop_loss: float | None = None,
    exec_mode: str = "BASE_GAP_OPEN",
) -> dict:
    """Independent cash-and-share ledger simulator (no negative cash, no double capital).

    exec_mode:
      - OPTIMISTIC_INTRADAY: fills stop exactly at stop_px if L <= stop_px
      - BASE_GAP_OPEN: if O <= stop_px fills at O, else if L <= stop_px fills at stop_px
      - CONSERVATIVE_LIMIT_LOCK_DEFER: if day is limit-down proxy (ret <= -9.2% and H == L == C),
        defers exit to next tradable session open!
    """
    O, H, L, C = arr["O"], arr["H"], arr["L"], arr["C"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    cash = float(initial_capital)
    bm_eq = float(initial_capital)
    eq_curve = [cash]
    trades = []
    min_cash = cash

    rebal_points = list(range(oos_idx[0], oos_idx[-1] - rebal_step, rebal_step))
    for t in rebal_points:
        sc = preds[t]
        gap = (O[t + 1] / np.where(C[t] > 0, C[t], np.nan)) - 1.0
        ok = np.isfinite(sc) & np.isfinite(O[t + 1]) & (O[t + 1] > 0) & np.isfinite(C[t + rebal_step]) & (gap < 0.095)
        if ok.sum() < top_k:
            continue
        cand = np.where(ok)[0]
        sel = cand[np.argsort(sc[cand])[::-1][:top_k]]

        alloc = cash / top_k
        assert alloc > 0 and cash >= 0.0, "Negative cash invariant violated"
        proceeds_total = 0.0
        cost_total = 0.0
        for si in sel:
            entry_px = float(O[t + 1, si])
            buy_cost = alloc * cost_one_way
            net_alloc = alloc - buy_cost
            shares = net_alloc / entry_px
            exit_px = float(C[t + rebal_step, si])
            exit_day_i = t + rebal_step
            exit_reason = "REBAL_CLOSE"

            if stop_loss is not None:
                stop_px = entry_px * (1.0 - stop_loss)
                for d in range(t + 1, t + rebal_step + 1):
                    od, hd, ld, cd = O[d, si], H[d, si], L[d, si], C[d, si]
                    prev_c = C[d - 1, si] if d > 0 else np.nan
                    lim_dn_lock = (
                        np.isfinite(prev_c) and prev_c > 0 and np.isfinite(cd)
                        and (cd / prev_c - 1.0) <= -0.092
                        and np.isfinite(hd) and np.isfinite(ld) and abs(hd - ld) <= 1e-6 * max(cd, 1.0)
                    )
                    hit = False
                    fill = None
                    if exec_mode == "OPTIMISTIC_INTRADAY":
                        if np.isfinite(ld) and ld <= stop_px:
                            hit, fill = True, stop_px
                    elif exec_mode == "BASE_GAP_OPEN":
                        if np.isfinite(od) and od <= stop_px:
                            hit, fill = True, float(od)
                        elif np.isfinite(ld) and ld <= stop_px:
                            hit, fill = True, stop_px
                    elif exec_mode == "CONSERVATIVE_LIMIT_LOCK_DEFER":
                        if np.isfinite(od) and od <= stop_px:
                            hit = True
                            if lim_dn_lock:
                                # Defer until next non-locked session open or final close
                                fill = None
                                for d2 in range(d + 1, min(len(dates), t + rebal_step + 5)):
                                    p2 = C[d2 - 1, si]
                                    l2 = (
                                        np.isfinite(p2) and p2 > 0 and np.isfinite(C[d2, si])
                                        and (C[d2, si] / p2 - 1.0) <= -0.092
                                        and abs(H[d2, si] - L[d2, si]) <= 1e-6 * max(C[d2, si], 1.0)
                                    )
                                    if not l2 and np.isfinite(O[d2, si]) and O[d2, si] > 0:
                                        fill = float(O[d2, si])
                                        d = d2
                                        break
                                if fill is None:
                                    fill = float(C[t + rebal_step, si])
                                    d = t + rebal_step
                            else:
                                fill = float(od)
                        elif np.isfinite(ld) and ld <= stop_px:
                            hit = True
                            fill = stop_px if not lim_dn_lock else float(C[min(d + 1, t + rebal_step), si])
                    if hit and fill is not None:
                        exit_px = fill
                        exit_day_i = d
                        exit_reason = f"STOP_{exec_mode}"
                        break

            gross_proceeds = shares * exit_px
            sell_cost = gross_proceeds * cost_one_way
            net_proceeds = gross_proceeds - sell_cost
            proceeds_total += net_proceeds
            cost_total += buy_cost + sell_cost
            trades.append({
                "signal_day": dates[t].strftime("%Y-%m-%d"),
                "entry_day": dates[t + 1].strftime("%Y-%m-%d"),
                "exit_day": dates[exit_day_i].strftime("%Y-%m-%d"),
                "symbol": syms[si],
                "entry_px": round(entry_px, 4),
                "exit_px": round(exit_px, 4),
                "net_ret_pct": round((net_proceeds / alloc - 1.0) * 100.0, 2),
                "pnl_tl": round(net_proceeds - alloc, 2),
                "exit_reason": exit_reason,
            })

        cash = proceeds_total
        min_cash = min(min_cash, cash)
        eq_curve.append(cash)
        bm_r = float(bm_C[t + rebal_step] / bm_O[t + 1] - 1.0)
        bm_eq *= (1.0 + bm_r)

    eq_a = np.array(eq_curve)
    pr = eq_a[1:] / eq_a[:-1] - 1.0
    ann_fac = 252.0 / rebal_step
    tot_ret = (eq_a[-1] / initial_capital - 1.0) * 100.0
    bm_ret = (bm_eq / initial_capital - 1.0) * 100.0
    sharpe = (float(np.mean(pr)) / max(float(np.std(pr, ddof=1)), 1e-9)) * math.sqrt(ann_fac)
    mdd = float(np.min(eq_a / np.maximum.accumulate(eq_a) - 1.0)) * 100.0
    return {
        "final_equity_tl": round(float(eq_a[-1]), 2),
        "ret_pct": round(tot_ret, 2),
        "bm_ret_pct": round(bm_ret, 2),
        "excess_pct": round(tot_ret - bm_ret, 2),
        "sharpe": round(sharpe, 3),
        "mdd_pct": round(mdd, 2),
        "min_cash_tl": round(float(min_cash), 2),
        "n_trades": len(trades),
        "n_periods": len(pr),
        "trades": trades,
    }


def main() -> None:
    t0 = time.perf_counter()
    dates, syms, arr, ca_set = load_panel()
    feats, y_exc_20, y_exc_5, liq_mask = compute_features(dates, syms, arr, ca_set)
    risk = compute_risk_components(dates, syms, arr, ca_set)
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    sym_idx = {s: i for i, s in enumerate(syms)}
    train_idx = [i for i, d in enumerate(date_strs) if d <= TRAIN_END][:-PURGE_SESSIONS]
    oos_idx = [i for i, d in enumerate(date_strs) if d >= OOS_START]

    # 1. P0 RAW SMA63 & LIMIT-LOCK PROXY AUDIT (explaining the -60.0% clip!)
    sig_i = date_strs.index("2026-10-06")
    sma63_raw_rows = []
    for s in CRASH_NAMES:
        j = sym_idx[s]
        c_win = arr["C"][sig_i - 62 : sig_i + 1, j]
        sma63_val = float(np.nanmean(c_win))
        raw_ext = (float(arr["C"][sig_i, j]) / sma63_val - 1.0) * 100.0
        # Compute RAW 20d |ret| >= 9.2% proxy count AND strict H==L==C lock count
        c21 = arr["C"][sig_i - 20 : sig_i + 1, j]
        h20 = arr["H"][sig_i - 19 : sig_i + 1, j]
        l20 = arr["L"][sig_i - 19 : sig_i + 1, j]
        c20 = arr["C"][sig_i - 19 : sig_i + 1, j]
        r20 = c20 / c21[:-1] - 1.0
        proxy_hits = int(np.sum(np.abs(r20) >= 0.092))
        strict_lock_hits = int(np.sum((np.abs(r20) >= 0.092) & (np.abs(h20 - l20) <= 1e-6 * np.maximum(c20, 1.0))))
        sma63_raw_rows.append({
            "symbol": s,
            "close_2026_10_06": round(float(arr["C"][sig_i, j]), 4),
            "sma63": round(sma63_val, 4),
            "ext_sma63_RAW_pct": round(raw_ext, 2),
            "ext_sma63_CLIPPED_pct": round(max(-60.0, min(300.0, raw_ext)), 2),
            "was_clipped_at_minus60": int(raw_ext <= -60.0),
            "abs_ret_ge_9_2_days_of_20": proxy_hits,
            "strict_hl_lock_days_of_20": strict_lock_hits,
            "metric_label": "LIMIT_LOCK_PROXY",
        })
    pd.DataFrame(sma63_raw_rows).to_csv(REPO / "V962_RAW_SMA63_AND_LIMIT_AUDIT.csv", index=False)
    print("=== P0 AUDIT: RAW SMA63 DISTANCE & LIMIT_LOCK_PROXY (2026-10-06) ===")
    print(pd.DataFrame(sma63_raw_rows)[["symbol", "ext_sma63_RAW_pct", "was_clipped_at_minus60", "abs_ret_ge_9_2_days_of_20", "strict_hl_lock_days_of_20"]].to_string(index=False))

    # 2. P0 INDEPENDENT LEDGER AUDIT + MULTI-SEED SENSITIVITY FOR XGBRANKER
    X_rk, y_rk, g_rk = build_rank_data(feats, y_exc_20, liq_mask, train_idx)
    seed_rows = []
    audit_trades = []
    p_xgb_42 = None
    for seed in (42, 7, 13, 99, 2025):
        mdl = xgb.XGBRanker(
            objective="rank:ndcg",
            n_estimators=120,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=2,
            verbosity=0,
        )
        mdl.fit(X_rk, y_rk, group=g_rk)
        pm = predict_matrix(mdl, feats, liq_mask, oos_idx)
        if seed == 42:
            p_xgb_42 = pm
        for tag, sc_use in (("UNCAPPED", pm), ("RISK_LE_50", np.where(risk["risk_score"] <= 50.0, pm, np.nan))):
            res = independent_ledger_sim(sc_use, dates, syms, arr, oos_idx, stop_loss=None)
            seed_rows.append({
                "model": f"XGB_RANKER_{tag}",
                "seed": seed,
                "final_equity_tl": res["final_equity_tl"],
                "ret_pct": res["ret_pct"],
                "bm_ret_pct": res["bm_ret_pct"],
                "excess_pct": res["excess_pct"],
                "sharpe": res["sharpe"],
                "mdd_pct": res["mdd_pct"],
                "min_cash_tl": res["min_cash_tl"],
                "n_trades": res["n_trades"],
            })
            if seed == 42 and tag == "RISK_LE_50":
                audit_trades = res["trades"]

    df_seeds = pd.DataFrame(seed_rows)
    df_seeds.to_csv(REPO / "V962_LTR_SEED_SENSITIVITY.csv", index=False)
    print("\n=== P0 INDEPENDENT LEDGER: XGBRANKER MULTI-SEED SENSITIVITY ===")
    print(df_seeds[["model", "seed", "ret_pct", "excess_pct", "sharpe", "mdd_pct", "min_cash_tl"]].to_string(index=False))

    # Save top 10 winners & top 10 losers audit trail for XGB_RANKER_RISK_LE_50 (seed=42)
    df_tr = pd.DataFrame(audit_trades)
    top_w = df_tr.sort_values("net_ret_pct", ascending=False).head(10).assign(bucket="TOP_WINNER")
    top_l = df_tr.sort_values("net_ret_pct", ascending=True).head(10).assign(bucket="TOP_LOSER")
    pd.concat([top_w, top_l]).to_csv(REPO / "V962_LTR_AUDIT_TRAIL_20TRADES.csv", index=False)

    # 3. P0 THREE-SCENARIO STOP-LOSS EXECUTION SIMULATOR (on XTONY_V961_BALANCED & XGB_RANKER_RISK_LE_50)
    def prk(m):
        return pd.DataFrame(m).rank(axis=1, pct=True).to_numpy()
    p_lv = prk(np.where(liq_mask, -risk["vol_20"], np.nan))
    p_rm = prk(np.where(liq_mask, feats["residual_mom_63d"], np.nan))
    p_rq = prk(np.where(liq_mask, 100.0 - risk["risk_score"], np.nan))
    p_db = prk(np.where(liq_mask, -risk["down_beta_63"], np.nan))
    p_te = prk(np.where(liq_mask, feats["trend_efficiency_21d"], np.nan))
    xtony_bal = 0.25 * p_lv + 0.30 * p_rm + 0.20 * p_rq + 0.15 * p_db + 0.10 * p_te

    stop_rows = []
    for strat_nm, sc_m in (("XTONY_V961_BALANCED", xtony_bal), ("XGB_RANKER_RISK50", np.where(risk["risk_score"] <= 50.0, p_xgb_42, np.nan))):
        for sl in (None, 0.08, 0.12):
            modes = ("BASE_GAP_OPEN",) if sl is None else ("OPTIMISTIC_INTRADAY", "BASE_GAP_OPEN", "CONSERVATIVE_LIMIT_LOCK_DEFER")
            for mode in modes:
                r = independent_ledger_sim(sc_m, dates, syms, arr, oos_idx, stop_loss=sl, exec_mode=mode)
                stop_rows.append({
                    "strategy": strat_nm,
                    "stop_loss": "NONE" if sl is None else f"{int(sl*100)}%",
                    "exec_mode": mode,
                    "ret_pct": r["ret_pct"],
                    "sharpe": r["sharpe"],
                    "mdd_pct": r["mdd_pct"],
                    "n_trades": r["n_trades"],
                })
    pd.DataFrame(stop_rows).to_csv(REPO / "V962_STOP_LOSS_3SCENARIO_AUDIT.csv", index=False)
    print("\n=== P0 3-SCENARIO STOP-LOSS EXECUTION SIMULATOR ===")
    print(pd.DataFrame(stop_rows).to_string(index=False))

    # 4. P0 HINDSIGHT BIAS CHECK: EARLIER-PERIOD (2023, 2024, 2025, 2026) CRASH SEPARATION
    fut_mdd20 = compute_future_max_dd(arr["O"], arr["L"], arr["C"], horizon=20)
    year_rows = []
    for yr in ("2023", "2024", "2025", "2026"):
        y_idx = [i for i, d in enumerate(date_strs) if d.startswith(yr)]
        lo_vals, ex_vals = [], []
        for t in y_idx[::5]:
            ok = liq_mask[t] & np.isfinite(fut_mdd20[t]) & np.isfinite(risk["risk_score"][t])
            if ok.sum() < 20:
                continue
            rs_t = risk["risk_score"][t, ok]
            md_t = fut_mdd20[t, ok]
            lo_vals.append(md_t[rs_t < 40.0])
            ex_vals.append(md_t[rs_t >= 80.0])
        if lo_vals and ex_vals:
            lo_c = np.concatenate(lo_vals)
            ex_c = np.concatenate(ex_vals)
            p_lo = float(np.mean(lo_c <= -0.20)) * 100.0
            p_ex = float(np.mean(ex_c <= -0.20)) * 100.0
            year_rows.append({
                "year": yr,
                "n_low_mod_obs": int(len(lo_c)),
                "n_extreme_obs": int(len(ex_c)),
                "low_mod_prob_dd20_pct": round(p_lo, 2),
                "extreme_prob_dd20_pct": round(p_ex, 2),
                "risk_ratio_extreme_vs_low": round(p_ex / max(p_lo, 0.01), 2),
                "is_oct2026_crash_year": int(yr == "2026"),
            })
    pd.DataFrame(year_rows).to_csv(REPO / "V962_RISK_HINDSIGHT_YEARLY_CHECK.csv", index=False)
    print("\n=== P0 HINDSIGHT BIAS CHECK: RISK TIER SEPARATION BY YEAR (2023-2026) ===")
    print(pd.DataFrame(year_rows).to_string(index=False))

    # 5. Summary JSON
    summary = {
        "version": "V9.6.2",
        "champion_promoted": 0,
        "benchmark_label": "REUSED_HISTORICAL_BENCHMARK",
        "xgb_uncapped_seed_median_ret_pct": round(float(df_seeds[df_seeds["model"] == "XGB_RANKER_UNCAPPED"]["ret_pct"].median()), 2),
        "xgb_uncapped_seed_min_ret_pct": round(float(df_seeds[df_seeds["model"] == "XGB_RANKER_UNCAPPED"]["ret_pct"].min()), 2),
        "xgb_risk50_seed_median_ret_pct": round(float(df_seeds[df_seeds["model"] == "XGB_RANKER_RISK_LE_50"]["ret_pct"].median()), 2),
        "xgb_risk50_seed_min_ret_pct": round(float(df_seeds[df_seeds["model"] == "XGB_RANKER_RISK_LE_50"]["ret_pct"].min()), 2),
        "xgb_risk50_seed_median_sharpe": round(float(df_seeds[df_seeds["model"] == "XGB_RANKER_RISK_LE_50"]["sharpe"].median()), 3),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "v962_forensic_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved V9.6.2 P0 forensic audit artifacts in {summary['elapsed_sec']:.2f}s")


if __name__ == "__main__":
    main()
