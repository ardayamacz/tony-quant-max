"""XTONY QUANT MAX V9.7.1 — Real 2026-12-18 Live Bar Fetch, Real Settlement (v957 TRUE_FORWARD + v968),
and Forensic Drawdown Brake A/B Audit (92.11 pp Swing Explanation)."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import time
import urllib.request
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import v960_alpha_ml_and_perf as v60
from v965_core_engines import build_tr_rf_daily, run_v965_backtest
from v967_aligned_lab import compute_aligned_labels
from v969_full_coverage_and_exec import compute_dynamic_weighted_score
from v970_daily_divergence_and_indicators import compute_extra_indicators

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)
UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"


def fetch_yahoo_bar(symbol: str, target_day: str = "2026-12-18") -> dict[str, Any] | None:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=10d&interval=1d"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read().decode("utf-8"))
        res = data["chart"]["result"][0]
        ts = res.get("timestamp") or []
        q = res["indicators"]["quote"][0]
        adj = (res["indicators"].get("adjclose") or [{}])[0].get("adjclose") or []
        for i, t in enumerate(ts):
            d_str = dt.datetime.utcfromtimestamp(t).strftime("%Y-%m-%d")
            if d_str == target_day:
                o, h, l, c, v = q["open"][i], q["high"][i], q["low"][i], q["close"][i], q["volume"][i]
                if o is None or c is None or o <= 0 or c <= 0:
                    return None
                ac = adj[i] if i < len(adj) and adj[i] is not None else c
                return {
                    "symbol": symbol, "day": d_str,
                    "open": float(o), "high": float(h if h is not None else max(o, c)),
                    "low": float(l if l is not None else min(o, c)),
                    "close": float(c), "volume": float(v if v is not None else 0.0),
                    "adj_close": float(ac),
                }
        return None
    except Exception:
        return None


def fetch_and_settle_real_2026_12_18() -> dict[str, Any]:
    target_day = "2026-12-18"
    con957 = sqlite3.connect(str(DATA_DIR / "v957_challengers_forward.sqlite"))
    con968 = sqlite3.connect(str(DATA_DIR / "v968_production_live.sqlite"))
    con965 = sqlite3.connect(f"file:{DATA_DIR / 'v965_production_registry.sqlite'}?mode=ro", uri=True)

    syms_957 = [r[0] for r in con957.execute("SELECT DISTINCT symbol FROM challenger_forecasts").fetchall()]
    syms_968 = [r[0] for r in con968.execute("SELECT DISTINCT symbol FROM live_predictions").fetchall()]
    syms_965 = [r[0] for r in con965.execute("SELECT DISTINCT symbol FROM forward_predictions").fetchall()]
    con965.close()

    all_syms = sorted(set(["XU100.IS"] + syms_957 + syms_968 + syms_965))
    bars: dict[str, dict[str, Any]] = {}
    failed: list[str] = []
    for s in all_syms:
        b = fetch_yahoo_bar(s, target_day)
        if b:
            bars[s] = b
        else:
            failed.append(s)

    # Save fetched real bars to market.sqlite (idempotent)
    now_utc = dt.datetime.utcnow().isoformat() + "Z"
    con_m = sqlite3.connect(str(DATA_DIR / "market.sqlite"))
    for b in bars.values():
        con_m.execute(
            "INSERT OR REPLACE INTO bars (symbol, day, open, high, low, close, volume, adj_close, source, fetched) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (b["symbol"], b["day"], b["open"], b["high"], b["low"], b["close"], b["volume"], b["adj_close"], "yahoo_v971_live", now_utc),
        )
    con_m.commit()
    con_m.close()

    bm = bars.get("XU100.IS")
    bm_ret = (bm["close"] / bm["open"] - 1.0) if bm else None
    cost_rt = 0.0025

    # Settle v968 live_predictions (tagged honestly as BACKFILLED_EOD_SETTLED since created_utc was 2026-12-18T21:55Z)
    v968_settled = 0
    v968_rows = []
    if bm_ret is not None:
        cols_s = [r[1] for r in con968.execute("PRAGMA table_info('live_settlements')").fetchall()]
        if not cols_s:
            con968.execute("""CREATE TABLE IF NOT EXISTS live_settlements (
                pred_id TEXT PRIMARY KEY, settlement_day TEXT, entry_open REAL, exit_close REAL,
                bm_ret REAL, gross_ret REAL, net_ret REAL, excess_ret REAL, abs_pos INTEGER,
                beat_bm INTEGER, joint_ok INTEGER, provenance TEXT, settled_utc TEXT
            )""")
        for pid, sym, rank_pos, prob, status, created_utc in con968.execute(
            "SELECT pred_id, symbol, rank_pos, prob_pos_beat, status, created_utc FROM live_predictions"
        ).fetchall():
            b = bars.get(sym)
            if not b:
                continue
            gr = b["close"] / b["open"] - 1.0
            nr = gr - cost_rt
            ex = gr - bm_ret
            v968_rows.append({
                "pred_id": pid, "symbol": sym, "rank_pos": rank_pos, "gross_ret_pct": round(100 * gr, 3),
                "net_ret_pct": round(100 * nr, 3), "excess_pct": round(100 * ex, 3),
                "abs_pos": int(gr > 0), "beat_bm": int(gr > bm_ret), "joint_ok": int(gr > 0 and gr > bm_ret),
                "provenance": "BACKFILLED_EOD_SNAPSHOT_SETTLED",
            })
            if not con968.execute("SELECT 1 FROM live_settlements WHERE pred_id=?", (pid,)).fetchone():
                try:
                    con968.execute(
                        "INSERT INTO live_settlements (pred_id, settlement_day, entry_open, exit_close, bm_ret, gross_ret, net_ret, excess_ret, abs_pos, beat_bm, joint_ok, provenance, settled_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (pid, target_day, b["open"], b["close"], bm_ret, gr, nr, ex, int(gr > 0), int(gr > bm_ret), int(gr > 0 and gr > bm_ret), "BACKFILLED_EOD_SNAPSHOT_SETTLED", now_utc),
                    )
                    v968_settled += 1
                except sqlite3.OperationalError:
                    pass
        con968.commit()
    con968.close()

    # Settle v957 TRUE_FORWARD challenger_forecasts (created 2026-12-18T05:44Z < 07:00Z BIST open!) -> h=1 outcome
    v957_settled = 0
    v957_rows = []
    if bm_ret is not None:
        con957.execute("""CREATE TABLE IF NOT EXISTS v971_true_forward_h1_settlements (
            forecast_id INTEGER PRIMARY KEY, model_name TEXT, symbol TEXT, signal_day TEXT,
            exec_day TEXT, created_utc TEXT, entry_open REAL, exit_close REAL,
            bm_open REAL, bm_close REAL, gross_ret REAL, net_ret REAL, excess_ret REAL,
            abs_pos INTEGER, beat_bm INTEGER, joint_ok INTEGER, provenance TEXT, settled_utc TEXT
        )""")
        for fid, mname, sym, sday, fday, cutc, rpos in con957.execute(
            "SELECT id, model_name, symbol, signal_day, first_executable_day, created_utc, rank_pos FROM challenger_forecasts"
        ).fetchall():
            b = bars.get(sym)
            if not b or fday != target_day:
                continue
            gr = b["close"] / b["open"] - 1.0
            nr = gr - cost_rt
            ex = gr - bm_ret
            v957_rows.append({
                "forecast_id": fid, "model_name": mname, "symbol": sym, "rank_pos": rpos,
                "created_utc": cutc, "gross_ret_pct": round(100 * gr, 3),
                "net_ret_pct": round(100 * nr, 3), "excess_pct": round(100 * ex, 3),
                "abs_pos": int(gr > 0), "beat_bm": int(gr > bm_ret), "joint_ok": int(gr > 0 and gr > bm_ret),
            })
            if not con957.execute("SELECT 1 FROM v971_true_forward_h1_settlements WHERE forecast_id=?", (fid,)).fetchone():
                con957.execute(
                    "INSERT INTO v971_true_forward_h1_settlements VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (fid, mname, sym, sday, fday, cutc, b["open"], b["close"], bm["open"], bm["close"],
                     gr, nr, ex, int(gr > 0), int(gr > bm_ret), int(gr > 0 and gr > bm_ret), "TRUE_FORWARD_PRE_OPEN", now_utc),
                )
                v957_settled += 1
        con957.commit()
    con957.close()

    # Summary stats
    df957 = pd.DataFrame(v957_rows)
    v957_stats = {}
    if len(df957):
        v957_stats = {
            "n_settled": int(len(df957)),
            "mean_gross_ret_pct": round(float(df957["gross_ret_pct"].mean()), 3),
            "mean_net_ret_pct": round(float(df957["net_ret_pct"].mean()), 3),
            "mean_excess_pct": round(float(df957["excess_pct"].mean()), 3),
            "abs_pos_rate": round(float(df957["abs_pos"].mean()), 4),
            "beat_bm_rate": round(float(df957["beat_bm"].mean()), 4),
            "joint_rate": round(float(df957["joint_ok"].mean()), 4),
            "by_model": df957.groupby("model_name")[["gross_ret_pct", "excess_pct", "abs_pos", "beat_bm", "joint_ok"]].mean().round(4).to_dict("index"),
        }
        df957.to_csv(OUT_DIR / "v971_true_forward_2026_12_18_settlements.csv", index=False)

    df968 = pd.DataFrame(v968_rows)
    if len(df968):
        df968.to_csv(OUT_DIR / "v971_v968_eod_2026_12_18_settlements.csv", index=False)

    return {
        "target_day": target_day,
        "symbols_requested": len(all_syms),
        "symbols_fetched": len(bars),
        "symbols_failed": failed,
        "xu100_open": bm["open"] if bm else None,
        "xu100_close": bm["close"] if bm else None,
        "xu100_intraday_ret_pct": round(100.0 * bm_ret, 3) if bm_ret is not None else None,
        "v957_true_forward_new_inserted": v957_settled,
        "v957_true_forward_stats": v957_stats,
        "v968_eod_snapshot_new_inserted": v968_settled,
        "v968_eod_snapshot_count": len(v968_rows),
        "champion_promoted": 0,
    }


def forensic_drawdown_brake_audit() -> dict[str, Any]:
    """Forensic A/B audit of V9.7.0 92.11 pp Drawdown Brake swing + full soft/hard sensitivity grid."""
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    T, N = C.shape
    V_tl = np.where(np.isfinite(V) & np.isfinite(C), V * C, np.nan)
    dates_str = [str(d.date()) for d in dates_idx]
    rf_daily, _ = build_tr_rf_daily(dates_str)

    base_feats, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    extra_feats = compute_extra_indicators(O, H, L, C, V)
    all_feats = {**base_feats, **extra_feats}

    start_idx = int(np.searchsorted(dates_idx, pd.Timestamp("2025-01-02")))
    val_days_5 = [int(t) for t in np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2024-12-01")))[0] if t + 5 < T]
    lbl5 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=5)

    enhanced_9 = ["vol_20d", "down_day_vol_accum_21d", "vol_compression", "mom_5d",
                  "amihud_liq_20d", "trend_efficiency_21d", "rev_5d_vs_63d", "vol_z_20d", "cmf_20d"]
    signs = {}
    for fn in enhanced_9:
        ics = []
        for t in val_days_5:
            m = liq_mask[t] & np.isfinite(all_feats[fn][t]) & np.isfinite(lbl5["excess"][t])
            if np.sum(m) >= 30:
                c = spearmanr(all_feats[fn][t, m], lbl5["excess"][t, m]).statistic
                if np.isfinite(c):
                    ics.append(float(c))
        signs[fn] = 1.0 if (np.mean(ics) if ics else 0.0) >= 0 else -1.0

    preds = np.full((T, N), np.nan, dtype=np.float64)
    w = {fn: 1.0 / len(enhanced_9) for fn in enhanced_9}
    for t in range(start_idx, T):
        s_ok, sc, _ = compute_dynamic_weighted_score(all_feats, enhanced_9, signs, w, liq_mask, t, min_factors=3)
        preds[t, s_ok] = sc

    # Controlled A/B: EXACT same preds, dates, capital, costs
    r_off = run_v965_backtest(preds, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
                              start_idx=start_idx, top_k=10, rebal_step=5, initial_capital=100_000.0,
                              cost_one_way=0.00125, vol_target_ann=None, dd_brake_soft=None, dd_brake_hard=None)
    r_on = run_v965_backtest(preds, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
                             start_idx=start_idx, top_k=10, rebal_step=5, initial_capital=100_000.0,
                             cost_one_way=0.00125, vol_target_ann=0.18, dd_brake_soft=0.10, dd_brake_hard=0.18)

    # Top-20 divergence days (daily return diff r_on - r_off)
    eq_off = np.asarray(r_off["daily_eq"], dtype=np.float64)
    eq_on = np.asarray(r_on["daily_eq"], dtype=np.float64)
    dr_off = np.zeros_like(eq_off)
    dr_on = np.zeros_like(eq_on)
    dr_off[1:] = eq_off[1:] / eq_off[:-1] - 1.0
    dr_on[1:] = eq_on[1:] / eq_on[:-1] - 1.0
    d_dates = dates_str[start_idx:]
    df_div = pd.DataFrame({
        "date": d_dates, "eq_off": np.round(eq_off, 2), "eq_on": np.round(eq_on, 2),
        "ret_off_pct": np.round(100 * dr_off, 3), "ret_on_pct": np.round(100 * dr_on, 3),
        "diff_pp": np.round(100 * (dr_on - dr_off), 3),
    }).sort_values("diff_pp", ascending=False)
    df_div.head(20).to_csv(OUT_DIR / "v971_ddbrake_top20_days.csv", index=False)

    # Soft / Hard threshold sensitivity grid (SAME vol_target_ann=0.18!)
    grid_rows = []
    for soft in [0.03, 0.05, 0.075, 0.10, 0.125, 0.15]:
        for hard in [0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25]:
            if hard <= soft:
                continue
            rg = run_v965_backtest(preds, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_daily,
                                   start_idx=start_idx, top_k=10, rebal_step=5, initial_capital=100_000.0,
                                   cost_one_way=0.00125, vol_target_ann=0.18, dd_brake_soft=soft, dd_brake_hard=hard)
            grid_rows.append({
                "soft_pct": round(100 * soft, 1), "hard_pct": round(100 * hard, 1),
                "ret_pct": rg["ret_pct"], "sharpe_rf0": rg["sharpe_rf0"],
                "sharpe_rf_tcmb": rg["sharpe_rf_tcmb"], "mdd_pct": rg["mdd_pct"],
                "avg_exp_pct": rg["actual_exp_pct"], "n_trades": len(rg["trade_log"]),
            })
    df_grid = pd.DataFrame(grid_rows)
    df_grid.to_csv(OUT_DIR / "v971_ddbrake_sensitivity_grid.csv", index=False)

    pos_frac = float(np.mean(df_grid["ret_pct"] > 0.0))
    ret_med = float(df_grid["ret_pct"].median())
    ret_10_18 = float(df_grid[(df_grid["soft_pct"] == 10.0) & (df_grid["hard_pct"] == 18.0)]["ret_pct"].iloc[0])
    # Classify robustness honestly!
    robustness = "ROBUST" if (pos_frac >= 0.70 and ret_med > 10.0) else "FRAGILE"
    return {
        "ab_no_brake_ret_pct": r_off["ret_pct"],
        "ab_no_brake_mdd_pct": r_off["mdd_pct"],
        "ab_no_brake_reconcile_max_diff": r_off["max_reconcile_diff_tl"],
        "ab_10_18_ret_pct": r_on["ret_pct"],
        "ab_10_18_mdd_pct": r_on["mdd_pct"],
        "ab_10_18_reconcile_max_diff": r_on["max_reconcile_diff_tl"],
        "swing_pp": round(r_on["ret_pct"] - r_off["ret_pct"], 2),
        "grid_configs_tested": len(df_grid),
        "grid_positive_pct": round(100.0 * pos_frac, 1),
        "grid_median_ret_pct": round(ret_med, 2),
        "grid_min_ret_pct": round(float(df_grid["ret_pct"].min()), 2),
        "grid_max_ret_pct": round(float(df_grid["ret_pct"].max()), 2),
        "ret_10_18_pct": ret_10_18,
        "classification": robustness,
        "top5_diff_days": df_div.head(5).to_dict("records"),
    }


def main() -> None:
    t0 = time.time()
    print("=== 1. REAL 2026-12-18 LIVE FETCH & SETTLEMENT ===")
    set_res = fetch_and_settle_real_2026_12_18()
    print(json.dumps({k: v for k, v in set_res.items() if k != "symbols_failed"}, indent=2))
    if set_res["symbols_failed"]:
        print("FAILED SYMBOLS:", set_res["symbols_failed"])

    print("\n=== 2. FORENSIC DRAWDOWN BRAKE A/B AUDIT (92.11 pp SWING) ===")
    dd_res = forensic_drawdown_brake_audit()
    print(json.dumps(dd_res, indent=2))

    out = {"version": "V9.7.1", "elapsed_sec": round(time.time() - t0, 2), "live_settlement": set_res, "ddbrake_forensic": dd_res}
    (OUT_DIR / "v971_live_and_forensics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
