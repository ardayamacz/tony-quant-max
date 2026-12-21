"""XTONY V9.6.0 — Leak-Free Alpha Discovery, ML Comparison & Down-Market Validation.

Strict rules:
- Point-in-time causal features only (shift(0) uses day t close; entry is day t+1 OPEN).
- Chronological split with 20-session purge gap before OOS start (2025-01-02).
- Historical OOS (2025-01-02..2026-12-17) explicitly tagged REUSED_HISTORICAL_BENCHMARK.
- Zero Champion promotion; read-only against market.sqlite.
- Reports both raw/cost-adjusted portfolio metrics and Down-Market Positive Divergence metrics.
"""
from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, norm
from sklearn.linear_model import Ridge, ElasticNet, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

REPO = Path(__file__).resolve().parent
MARKET_DB = REPO / "data" / "market.sqlite"
OUT_DIR = REPO / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2022-11-01"
TRAIN_END = "2024-12-31"
OOS_START = "2025-01-02"
PURGE_SESSIONS = 20
COST_ROUND_TRIP = 0.0025  # 25 bps round-trip (commission + slippage)
TOP_K = 10
REBAL_STEP = 20
MIN_LIQ_TL = 5_000_000.0  # 5M TL daily turnover floor

FACTOR_COLS = [
    "mom_5d",
    "mom_20d",
    "mom_63d",
    "rev_5d_vs_63d",
    "vol_20d",
    "vol_63d",
    "vol_compression",
    "downside_vol_63d",
    "downside_beta_63d",
    "asymmetric_beta_63d",
    "residual_mom_63d",
    "dd_resilience_63d",
    "trend_efficiency_21d",
    "down_day_vol_accum_21d",
    "rs_vs_bm_20d",
    "rs_vs_bm_63d",
    "amihud_liq_20d",
    "dist_high_63d",
]


def load_panel(panel_path=None) -> tuple[pd.DatetimeIndex, list[str], dict[str, np.ndarray], set[tuple[str, str]]]:
    with closing(sqlite3.connect(f"file:{panel_path or MARKET_DB}?mode=ro", uri=True)) as con, con:
        con.execute("BEGIN")
        df = pd.read_sql_query(
            "SELECT symbol, day, open, high, low, close, volume FROM bars WHERE day >= ? ORDER BY day, symbol",
            con,
            params=(START_DATE,),
        )
        ca = con.execute("SELECT symbol, day FROM corporate_actions").fetchall()
    ca_set = {(str(s), str(d)) for s, d in ca}

    dates = pd.DatetimeIndex(sorted(df["day"].unique()))
    syms = sorted(s for s in df["symbol"].unique() if s != "XU100.IS")
    sym_idx = {s: i for i, s in enumerate(syms)}
    date_idx = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(dates)}

    T, N = len(dates), len(syms)
    arr = {k: np.full((T, N), np.nan, dtype=np.float64) for k in ("O", "H", "L", "C", "V")}
    bm_O = np.full(T, np.nan, dtype=np.float64)
    bm_C = np.full(T, np.nan, dtype=np.float64)

    df_bm = df[df["symbol"] == "XU100.IS"]
    for row in df_bm.itertuples(index=False):
        di = date_idx[row.day]
        bm_O[di] = row.open
        bm_C[di] = row.close

    df_s = df[df["symbol"] != "XU100.IS"]
    di_arr = df_s["day"].map(date_idx).to_numpy()
    si_arr = df_s["symbol"].map(sym_idx).to_numpy()
    for col, key in (("open", "O"), ("high", "H"), ("low", "L"), ("close", "C"), ("volume", "V")):
        arr[key][di_arr, si_arr] = df_s[col].to_numpy(dtype=np.float64)

    arr["bm_O"] = bm_O
    arr["bm_C"] = bm_C
    return dates, syms, arr, ca_set


def _rolling_mean(a: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(a).rolling(w, min_periods=max(3, w // 2)).mean().to_numpy()


def _rolling_std(a: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(a).rolling(w, min_periods=max(5, w // 2)).std().to_numpy()


def compute_features(dates: pd.DatetimeIndex, syms: list[str], arr: dict[str, np.ndarray], ca_set: set[tuple[str, str]]) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    T, N = C.shape

    ret1 = np.full((T, N), np.nan)
    ret1[1:] = C[1:] / np.where(C[:-1] > 0, C[:-1], np.nan) - 1.0
    bm_ret1 = np.full(T, np.nan)
    bm_ret1[1:] = bm_C[1:] / np.where(bm_C[:-1] > 0, bm_C[:-1], np.nan) - 1.0

    # Clip extreme single-day CA jumps solely inside feature matrix (targets & execution use RAW!)
    ret1_clean = np.where(np.abs(ret1) > 0.25, np.nan, ret1)
    dollar_vol = C * V

    # Helper for k-day returns
    def kret(px, k):
        out = np.full_like(px, np.nan, dtype=np.float64)
        out[k:] = px[k:] / np.where(px[:-k] > 0, px[:-k], np.nan) - 1.0
        return out

    mom_5d = np.where(np.abs(kret(C, 5)) < 0.8, kret(C, 5), np.nan)
    mom_20d = np.where(np.abs(kret(C, 20)) < 1.5, kret(C, 20), np.nan)
    mom_63d = np.where(np.abs(kret(C, 63)) < 3.0, kret(C, 63), np.nan)
    bm_20 = kret(bm_C, 20)[:, None]
    bm_63 = kret(bm_C, 63)[:, None]

    vol_10d = _rolling_std(ret1_clean, 10)
    vol_20d = _rolling_std(ret1_clean, 20)
    vol_63d = _rolling_std(ret1_clean, 63)
    vol_compression = vol_10d / np.where(vol_63d > 1e-6, vol_63d, np.nan)

    # Downside volatility (63d)
    neg_ret = np.where(ret1_clean < 0, ret1_clean, 0.0)
    neg_ret = np.where(np.isnan(ret1_clean), np.nan, neg_ret)
    downside_vol_63d = np.sqrt(_rolling_mean(neg_ret ** 2, 63))

    # Downside & Upside Beta (63d) — vectorized via masked rolling covariance/variance
    bm_col = bm_ret1[:, None]
    down_mask = (bm_col < 0).astype(np.float64)
    up_mask = (bm_col > 0).astype(np.float64)

    def masked_beta(mask):
        bm_m = np.where(mask > 0, bm_col, np.nan)
        r_m = np.where(mask > 0, ret1_clean, np.nan)
        num = _rolling_mean(r_m * bm_m, 63) - _rolling_mean(r_m, 63) * _rolling_mean(bm_m, 63)
        den = _rolling_mean(bm_m ** 2, 63) - (_rolling_mean(bm_m, 63) ** 2)
        return np.clip(num / np.where(den > 1e-8, den, np.nan), -3.0, 4.0)

    downside_beta_63d = masked_beta(down_mask)
    upside_beta_63d = masked_beta(up_mask)
    asymmetric_beta_63d = upside_beta_63d - downside_beta_63d

    # Full beta & Residual Momentum (63d)
    all_mask = np.ones_like(bm_col)
    beta_63d = masked_beta(all_mask)
    resid1 = ret1_clean - beta_63d * bm_col
    resid_mean = _rolling_mean(resid1, 63)
    resid_std = _rolling_std(resid1, 63)
    residual_mom_63d = np.clip(resid_mean / np.where(resid_std > 1e-6, resid_std, np.nan), -5.0, 5.0)

    # Drawdown resilience (63d)
    roll_max_63 = pd.DataFrame(C).rolling(63, min_periods=20).max().to_numpy()
    dist_high_63d = C / np.where(roll_max_63 > 0, roll_max_63, np.nan) - 1.0
    dd_resilience_63d = _rolling_mean(np.where(bm_col < 0, ret1_clean - bm_col, np.nan), 63)

    # Trend efficiency (21d): |close[t]-close[t-21]| / sum(|delta close|)
    abs_diff = np.abs(np.vstack([np.full((1, N), np.nan), np.diff(C, axis=0)]))
    abs_diff = np.where(np.abs(ret1) > 0.25, np.nan, abs_diff)
    path_len = pd.DataFrame(abs_diff).rolling(21, min_periods=10).sum().to_numpy()
    net_move = np.full((T, N), np.nan)
    net_move[21:] = np.abs(C[21:] - C[:-21])
    trend_efficiency_21d = np.clip(net_move / np.where(path_len > 1e-8, path_len, np.nan), 0.0, 1.0)

    # Down-day volume accumulation (21d): mean vol on BM-down days where stock >= BM / mean vol 21d
    v_ma21 = _rolling_mean(V, 21)
    accum_sig = np.where((bm_col < 0) & (ret1_clean > bm_col), V / np.where(v_ma21 > 0, v_ma21, np.nan), np.nan)
    down_day_vol_accum_21d = pd.DataFrame(accum_sig).rolling(21, min_periods=3).mean().to_numpy()

    # Liquidity (log median turnover 20d) & Amihud illiquidity proxy
    liq_20d = _rolling_mean(dollar_vol, 20)
    amihud_raw = np.abs(ret1_clean) / np.where(dollar_vol > 1.0, dollar_vol / 1e6, np.nan)
    amihud_liq_20d = -np.log1p(np.clip(_rolling_mean(amihud_raw, 20), 0.0, 100.0))

    feats = {
        "mom_5d": mom_5d,
        "mom_20d": mom_20d,
        "mom_63d": mom_63d,
        "rev_5d_vs_63d": mom_63d - mom_5d,
        "vol_20d": vol_20d,
        "vol_63d": vol_63d,
        "vol_compression": vol_compression,
        "downside_vol_63d": downside_vol_63d,
        "downside_beta_63d": downside_beta_63d,
        "asymmetric_beta_63d": asymmetric_beta_63d,
        "residual_mom_63d": residual_mom_63d,
        "dd_resilience_63d": dd_resilience_63d,
        "trend_efficiency_21d": trend_efficiency_21d,
        "down_day_vol_accum_21d": down_day_vol_accum_21d,
        "rs_vs_bm_20d": mom_20d - bm_20,
        "rs_vs_bm_63d": mom_63d - bm_63,
        "amihud_liq_20d": amihud_liq_20d,
        "dist_high_63d": dist_high_63d,
    }

    # Cross-sectional z-score per day (strictly causal: uses only day t!)
    for k, m in feats.items():
        m = np.where(np.isfinite(m), m, np.nan)
        mu = np.nanmean(m, axis=1, keepdims=True)
        sd = np.nanstd(m, axis=1, keepdims=True)
        z = (m - mu) / np.where(sd > 1e-8, sd, np.nan)
        feats[k] = np.clip(z, -4.0, 4.0)

    # Forward executable 20-day excess return: enter O[t+1], exit C[t+20] (causal!)
    y_exc_20 = np.full((T, N), np.nan)
    y_raw_20 = np.full((T, N), np.nan)
    bm_fwd_20 = np.full(T, np.nan)
    for t in range(T - 21):
        entry = O[t + 1]
        exit_p = C[t + 20]
        r = exit_p / np.where(entry > 0, entry, np.nan) - 1.0
        bm_r = bm_C[t + 20] / bm_O[t + 1] - 1.0 if (bm_O[t + 1] > 0 and np.isfinite(bm_C[t + 20])) else np.nan
        y_raw_20[t] = r
        y_exc_20[t] = r - bm_r
        bm_fwd_20[t] = bm_r

    # Also 5-day excess return
    y_exc_5 = np.full((T, N), np.nan)
    for t in range(T - 6):
        entry = O[t + 1]
        exit_p = C[t + 5]
        r = exit_p / np.where(entry > 0, entry, np.nan) - 1.0
        bm_r = bm_C[t + 5] / bm_O[t + 1] - 1.0 if (bm_O[t + 1] > 0 and np.isfinite(bm_C[t + 5])) else np.nan
        y_exc_5[t] = r - bm_r

    # Mark liquid valid rows
    liq_mask = np.isfinite(liq_20d) & (liq_20d >= MIN_LIQ_TL) & np.isfinite(C) & (C > 0)
    return feats, y_exc_20, y_exc_5, liq_mask


def build_matrix(feats, y, liq_mask, t_indices, clip_y=0.80):
    Xs, ys, ts = [], [], []
    for t in t_indices:
        ok = liq_mask[t] & np.isfinite(y[t])
        if ok.sum() < 20:
            continue
        mat = np.column_stack([feats[c][t, ok] for c in FACTOR_COLS])
        valid_row = np.isfinite(mat).sum(axis=1) >= 12
        if valid_row.sum() < 10:
            continue
        mat = np.where(np.isfinite(mat[valid_row]), mat[valid_row], 0.0)
        yv = np.clip(y[t, ok][valid_row], -clip_y, clip_y)
        Xs.append(mat)
        ys.append(yv)
        ts.append(np.full(len(yv), t))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(ts)


def predict_matrix(model, feats, liq_mask, t_indices, is_clf=False):
    T, N = liq_mask.shape
    preds = np.full((T, N), np.nan)
    for t in t_indices:
        ok = liq_mask[t]
        idx = np.where(ok)[0]
        if len(idx) < 10:
            continue
        mat = np.column_stack([feats[c][t, idx] for c in FACTOR_COLS])
        valid_row = np.isfinite(mat).sum(axis=1) >= 12
        if valid_row.sum() < 5:
            continue
        mat_in = np.where(np.isfinite(mat[valid_row]), mat[valid_row], 0.0)
        if is_clf:
            pr = model.predict_proba(mat_in)[:, 1]
        else:
            pr = model.predict(mat_in)
        preds[t, idx[valid_row]] = pr
    return preds


def eval_portfolio(preds, dates, syms, arr, ca_set, oos_idx, weighting="EQUAL_WEIGHT"):
    O, C = arr["O"], arr["C"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    T = len(dates)

    eq = [1.0]
    bm_eq = [1.0]
    period_rets = []
    bm_rets = []
    ics = []
    prec10 = []
    unverified_ca_hits = 0

    down_day_pos_hits = 0
    down_day_beat_bm = 0
    down_day_total = 0
    down_day_excess_list = []

    rebal_points = list(range(oos_idx[0], oos_idx[-1] - REBAL_STEP, REBAL_STEP))
    for t in rebal_points:
        sc = preds[t]
        ok = np.isfinite(sc) & np.isfinite(O[t + 1]) & (O[t + 1] > 0) & np.isfinite(C[t + REBAL_STEP])
        # Exclude limit-up locked open (>= +9.8% gap) proxy
        gap = (O[t + 1] / np.where(C[t] > 0, C[t], np.nan)) - 1.0
        ok = ok & (gap < 0.095)
        if ok.sum() < TOP_K:
            continue
        cand_idx = np.where(ok)[0]
        # Period returns for IC
        fwd_r = C[t + REBAL_STEP, cand_idx] / O[t + 1, cand_idx] - 1.0
        if np.sum(np.isfinite(fwd_r)) >= 20:
            rho, _ = spearmanr(sc[cand_idx], fwd_r, nan_policy="omit")
            if np.isfinite(rho):
                ics.append(float(rho))

        top_order = np.argsort(sc[cand_idx])[::-1][:TOP_K]
        sel = cand_idx[top_order]

        # Track unverified CA hits inside holding period
        hold_days = {dates[d].strftime("%Y-%m-%d") for d in range(t + 1, t + REBAL_STEP + 1)}
        for s_i in sel:
            if any((syms[s_i], hd) in ca_set for hd in hold_days):
                unverified_ca_hits += 1

        sel_r = C[t + REBAL_STEP, sel] / O[t + 1, sel] - 1.0
        bm_r = bm_C[t + REBAL_STEP] / bm_O[t + 1] - 1.0

        # Weights
        if weighting == "EQUAL_WEIGHT":
            w = np.full(TOP_K, 1.0 / TOP_K)
        elif weighting == "SCORE_WEIGHTED":
            ss = sc[sel] - np.min(sc[sel]) + 1e-6
            w = ss / ss.sum()
        elif weighting == "INVERSE_VOL":
            # Past 20d realized vol strictly <= t
            vols = []
            for s_i in sel:
                sub = C[max(0, t - 20):t + 1, s_i]
                rr = np.diff(sub) / np.where(sub[:-1] > 0, sub[:-1], np.nan)
                v = np.nanstd(rr)
                vols.append(v if (np.isfinite(v) and v > 1e-4) else 0.03)
            iv = 1.0 / np.array(vols)
            w = iv / iv.sum()
        else:
            w = np.full(TOP_K, 1.0 / TOP_K)

        port_r = float(np.sum(w * sel_r) - COST_ROUND_TRIP)
        eq.append(eq[-1] * (1.0 + port_r))
        bm_eq.append(bm_eq[-1] * (1.0 + float(bm_r)))
        period_rets.append(port_r)
        bm_rets.append(float(bm_r))
        prec10.append(float(np.mean(sel_r > bm_r)))

        # Daily down-market positive divergence stats during holding window
        for d in range(t + 1, t + REBAL_STEP):
            if np.isfinite(bm_C[d + 1]) and np.isfinite(bm_C[d]) and bm_C[d] > 0:
                bm_d = bm_C[d + 1] / bm_C[d] - 1.0
                if bm_d < 0:
                    s_d = C[d + 1, sel] / np.where(C[d, sel] > 0, C[d, sel], np.nan) - 1.0
                    valid_d = np.isfinite(s_d)
                    down_day_total += int(valid_d.sum())
                    down_day_pos_hits += int(np.sum(s_d[valid_d] > 0))
                    down_day_beat_bm += int(np.sum(s_d[valid_d] > bm_d))
                    if valid_d.any():
                        down_day_excess_list.append(float(np.nanmean(s_d[valid_d] - bm_d)))

    pr = np.array(period_rets)
    br = np.array(bm_rets)
    eq_a = np.array(eq)
    tot = (eq_a[-1] - 1.0) * 100.0
    bm_tot = (bm_eq[-1] - 1.0) * 100.0
    ann_fac = 252.0 / REBAL_STEP
    years = max(len(pr) / ann_fac, 1e-6)
    cagr = (eq_a[-1] ** (1.0 / years) - 1.0) * 100.0 if eq_a[-1] > 0 else -100.0
    mu, sd = float(np.mean(pr)), float(np.std(pr, ddof=1)) if len(pr) > 1 else 1e-9
    sharpe = (mu / max(sd, 1e-9)) * math.sqrt(ann_fac)
    neg_sd = float(np.std(pr[pr < 0], ddof=1)) if np.sum(pr < 0) > 1 else sd
    sortino = (mu / max(neg_sd, 1e-9)) * math.sqrt(ann_fac)
    peaks = np.maximum.accumulate(eq_a)
    mdd = float(np.min(eq_a / peaks - 1.0)) * 100.0
    calmar = cagr / abs(mdd) if abs(mdd) > 1e-6 else 0.0

    # Deflated Sharpe approximation (n_trials=9)
    n_obs = max(len(pr), 2)
    sr_unann = mu / max(sd, 1e-9)
    sr_bench = math.sqrt(2 * math.log(9) / n_obs)
    dsr = float(norm.cdf((sr_unann - sr_bench) * math.sqrt(n_obs - 1)))

    return {
        "ret_pct": round(tot, 2),
        "bm_same_interval_pct": round(bm_tot, 2),
        "excess_pct": round(tot - bm_tot, 2),
        "cagr_pct": round(cagr, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "calmar": round(calmar, 3),
        "mdd_pct": round(mdd, 2),
        "dsr_approx": round(dsr, 3),
        "n_periods": len(pr),
        "rank_ic_mean": round(float(np.mean(ics)), 4) if ics else 0.0,
        "precision_at_10": round(float(np.mean(prec10)) * 100.0, 2) if prec10 else 0.0,
        "unverified_ca_hits": unverified_ca_hits,
        "down_day_pos_hit_pct": round(100.0 * down_day_pos_hits / max(down_day_total, 1), 2),
        "down_day_beat_bm_pct": round(100.0 * down_day_beat_bm / max(down_day_total, 1), 2),
        "down_day_avg_excess_bps": round(float(np.mean(down_day_excess_list)) * 10000, 1) if down_day_excess_list else 0.0,
        "down_day_obs": down_day_total,
    }


def main():
    import lightgbm as lgb
    import xgboost as xgb
    t_start = time.perf_counter()
    dates, syms, arr, ca_set = load_panel()
    t_load = time.perf_counter() - t_start
    print(f"Loaded panel: T={len(dates)} days, N={len(syms)} stocks in {t_load:.2f}s (CA flagged={len(ca_set)})")

    t_f0 = time.perf_counter()
    feats, y_exc_20, y_exc_5, liq_mask = compute_features(dates, syms, arr, ca_set)
    t_feat = time.perf_counter() - t_f0
    print(f"Computed {len(FACTOR_COLS)} causal features in {t_feat:.2f}s")

    train_idx = [i for i, d in enumerate(dates) if d.strftime("%Y-%m-%d") <= TRAIN_END]
    # Purge last PURGE_SESSIONS of train so 20d targets don't cross into OOS
    train_idx = train_idx[:-PURGE_SESSIONS]
    oos_idx = [i for i, d in enumerate(dates) if d.strftime("%Y-%m-%d") >= OOS_START]
    print(f"Split: TRAIN={len(train_idx)} days (purged {PURGE_SESSIONS}d), OOS_REUSED={len(oos_idx)} days")

    # 1. Single-factor IC analysis (TRAIN vs OOS)
    ic_rows = []
    for c in FACTOR_COLS:
        tr_ics, oo_ics = [], []
        for idx_list, bucket in ((train_idx[::5], tr_ics), (oos_idx[::5], oo_ics)):
            for t in idx_list:
                ok = liq_mask[t] & np.isfinite(feats[c][t]) & np.isfinite(y_exc_20[t])
                if ok.sum() >= 30:
                    rho, _ = spearmanr(feats[c][t, ok], y_exc_20[t, ok])
                    if np.isfinite(rho):
                        bucket.append(float(rho))
        ic_rows.append({
            "factor": c,
            "train_ic_20d": round(float(np.mean(tr_ics)), 4) if tr_ics else 0.0,
            "oos_ic_20d": round(float(np.mean(oo_ics)), 4) if oo_ics else 0.0,
            "train_icir": round(float(np.mean(tr_ics) / max(np.std(tr_ics), 1e-6)), 3) if tr_ics else 0.0,
            "sign_consistent": int((np.mean(tr_ics) * np.mean(oo_ics)) > 0) if (tr_ics and oo_ics) else 0,
        })
    ic_df = pd.DataFrame(ic_rows).sort_values("train_ic_20d", key=abs, ascending=False)
    ic_df.to_csv(REPO / "V960_NEW_ALPHA_FACTORS_IC.csv", index=False)
    print("\nTop 8 factors by |TRAIN IC|:")
    print(ic_df.head(8).to_string(index=False))

    # 2. Build TRAIN matrix (subsample every 2nd day for speed while keeping ~45k+ rows)
    X_tr, y_tr, _ = build_matrix(feats, y_exc_20, liq_mask, train_idx[::2])
    y_tr_bin = (y_tr > 0.0).astype(int)
    print(f"\nTRAIN matrix: {X_tr.shape[0]} rows x {X_tr.shape[1]} features")

    models = {
        "RIDGE_18F": (Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=500.0))]), False),
        "ELASTICNET_18F": (Pipeline([("sc", StandardScaler()), ("m", ElasticNet(alpha=0.005, l1_ratio=0.5, max_iter=3000))]), False),
        "LOGISTIC_18F": (Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=0.1, max_iter=500))]), True),
        "HIST_GBM_18F": (HistGradientBoostingRegressor(max_depth=3, max_iter=120, learning_rate=0.03, min_samples_leaf=80, l2_regularization=5.0, random_state=42), False),
        "LIGHTGBM_18F": (lgb.LGBMRegressor(n_estimators=120, max_depth=3, num_leaves=7, learning_rate=0.03, min_child_samples=100, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=42, verbose=-1), False),
        "XGBOOST_18F": (xgb.XGBRegressor(n_estimators=120, max_depth=3, learning_rate=0.03, min_child_weight=50, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=42, n_jobs=2, verbosity=0), False),
    }

    t_ml0 = time.perf_counter()
    pred_maps = {}
    results = []
    down_rows = []

    # Benchmarks (non-ML)
    pred_maps["BENCH_MOM_20D"] = feats["mom_20d"]
    pred_maps["BENCH_LOW_VOL_20D"] = -feats["vol_20d"]
    pred_maps["BENCH_RESID_MOM_63D"] = feats["residual_mom_63d"]

    for name, (mdl, is_clf) in models.items():
        mt0 = time.perf_counter()
        mdl.fit(X_tr, y_tr_bin if is_clf else y_tr)
        pm = predict_matrix(mdl, feats, liq_mask, oos_idx, is_clf=is_clf)
        pred_maps[name] = pm
        print(f"  Trained & predicted {name} in {time.perf_counter()-mt0:.2f}s")

    # Ensemble rank average (Ridge + LightGBM + XGBoost)
    def cs_rank(m):
        return pd.DataFrame(m).rank(axis=1, pct=True).to_numpy()
    pred_maps["ENSEMBLE_RIDGE_LGBM_XGB"] = (cs_rank(pred_maps["RIDGE_18F"]) + cs_rank(pred_maps["LIGHTGBM_18F"]) + cs_rank(pred_maps["XGBOOST_18F"])) / 3.0

    for name, pm in pred_maps.items():
        m = eval_portfolio(pm, dates, syms, arr, ca_set, oos_idx, weighting="EQUAL_WEIGHT")
        row = {"model": name, "benchmark_label": "REUSED_HISTORICAL_BENCHMARK", **m}
        results.append(row)
        down_rows.append({
            "model": name,
            "down_day_obs": m["down_day_obs"],
            "down_day_pos_hit_pct": m["down_day_pos_hit_pct"],
            "down_day_beat_bm_pct": m["down_day_beat_bm_pct"],
            "down_day_avg_excess_bps": m["down_day_avg_excess_bps"],
            "excess_pct": m["excess_pct"],
        })

    t_ml = time.perf_counter() - t_ml0
    res_df = pd.DataFrame(results).sort_values("sharpe", ascending=False)
    res_df.to_csv(REPO / "V960_ML_MODEL_COMPARISON.csv", index=False)
    pd.DataFrame(down_rows).sort_values("down_day_beat_bm_pct", ascending=False).to_csv(REPO / "V960_DOWN_MARKET_ANALYSIS.csv", index=False)

    print("\n=== V9.6.0 ML & BENCHMARK COMPARISON (REUSED_HISTORICAL_BENCHMARK) ===")
    print(res_df[["model", "ret_pct", "bm_same_interval_pct", "excess_pct", "sharpe", "mdd_pct", "rank_ic_mean", "down_day_pos_hit_pct", "down_day_beat_bm_pct", "unverified_ca_hits"]].to_string(index=False))

    # 3. Portfolio weighting comparison on best ML model
    best_ml = next(r["model"] for r in res_df.to_dict("records") if not r["model"].startswith("BENCH_"))
    wt_rows = []
    for wt in ("EQUAL_WEIGHT", "SCORE_WEIGHTED", "INVERSE_VOL"):
        m = eval_portfolio(pred_maps[best_ml], dates, syms, arr, ca_set, oos_idx, weighting=wt)
        wt_rows.append({"model": best_ml, "weighting": wt, "ret_pct": m["ret_pct"], "excess_pct": m["excess_pct"], "sharpe": m["sharpe"], "sortino": m["sortino"], "mdd_pct": m["mdd_pct"], "calmar": m["calmar"], "down_day_beat_bm_pct": m["down_day_beat_bm_pct"]})
    pd.DataFrame(wt_rows).to_csv(REPO / "V960_PORTFOLIO_WEIGHTING_COMPARISON.csv", index=False)

    total_time = time.perf_counter() - t_start
    meta = {
        "version": "V9.6.0",
        "benchmark_label": "REUSED_HISTORICAL_BENCHMARK",
        "train_period": f"{START_DATE}..{TRAIN_END}",
        "purge_sessions": PURGE_SESSIONS,
        "oos_period": f"{OOS_START}..{dates[-1].strftime('%Y-%m-%d')}",
        "n_features": len(FACTOR_COLS),
        "n_train_rows": int(X_tr.shape[0]),
        "best_ml_model": best_ml,
        "champion_promoted": 0,
        "timings_sec": {
            "load_panel": round(t_load, 2),
            "feature_engineering": round(t_feat, 2),
            "ml_train_eval": round(t_ml, 2),
            "total": round(total_time, 2),
        },
        "top_result": res_df.iloc[0].to_dict(),
    }
    (OUT_DIR / "v960_research_metrics.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved all V9.6.0 research artifacts in {total_time:.2f}s (best ML={best_ml}, champion_promoted=0)")


if __name__ == "__main__":
    main()
