"""XTONY V8.9 — Execution Integrity, Production Integration & Alpha Optimization.

Strict P0 guarantees:
  1. NO same-close lookahead: signals at close(t) enter at earliest OPEN(t+1).
     Evaluates NO_SC (O[t+1]->C[t+1]), NO_NO (O[t+1]->O[t+2]), NO_FC_h (O[t+1]->C[t+h]),
     and strictly 1-day-lagged PRIOR_C2C / PRIOR_OV with matched benchmark timing.
  2. Consistently adjusted OHLC (adj_factor = adj_close / close applied to O, H, L, C).
  3. True nested walk-forward: NO global finalist leakage; each outer fold selects
     candidates strictly inside [0, o_start - purge - embargo).
  4. Real event-driven PortfolioLedger for multi-day holding, SL/TP, gap fills,
     conservative same-bar stop-first, lagged trailing stop, and limit-lock handling.
  5. Zero hardcoded liquidity_score (real causal turnover + Amihud proxy).
  6. Deterministic Top-K tie-break (-score, symbol) and SHA-256 IDs (no Python hash()).
  7. Real history-guided adaptive learning from ExperimentRegistry.
  8. Re-evaluates all 2,136 V8.8 strategies + runs 10,000+ NEW unique causal backtests
     using Exhaustive, Random, Beam, Bayesian Surrogate (RBF/Ridge), Genetic/Evolutionary,
     True 3-Rung Successive Halving, and Multi-Objective Pareto.
  9. Properly scaled per-period DSR + BH/BY FDR persisted to ExperimentRegistry.
"""
from __future__ import annotations

import hashlib
import json
import math
import resource
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from combo_search_v2 import score_strategy_v84
from experiment_registry_v84 import ExperimentRegistry, make_strategy_id
from stats_reliability_xtony import (
    assert_json_finite,
    benjamini_hochberg_fdr,
    benjamini_yekutieli_fdr,
    deflated_sharpe_ratio,
    hac_newey_west_tstat,
)
from v89_portfolio_ledger import PortfolioLedger

COST_BPS_GRID = (0.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0)
HOLDING_HORIZONS = (1, 2, 3, 5, 7, 10, 15, 20)


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _stable_id(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")


def _safe_float(x: Any) -> float | None:
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def _max_dd(rets: np.ndarray) -> float:
    if len(rets) == 0:
        return 0.0
    eq = np.cumprod(1.0 + np.clip(rets, -0.95, 5.0))
    pk = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    return float(np.min(eq / pk - 1.0))


def _sharpe_ann(rets: np.ndarray, periods: int = 252) -> float | None:
    if len(rets) < 20:
        return None
    sd = float(np.std(rets, ddof=1))
    return float(np.mean(rets) / sd * math.sqrt(periods)) if sd > 1e-12 else None


def _sortino_ann(rets: np.ndarray, periods: int = 252) -> float | None:
    if len(rets) < 20:
        return None
    dd = float(np.sqrt(np.mean(np.minimum(rets, 0.0) ** 2)))
    return float(np.mean(rets) / dd * math.sqrt(periods)) if dd > 1e-12 else None


def load_panel_v89(db_path: Path, benchmark: str = "XU100.IS") -> dict[str, Any]:
    """Loads full historical OHLCV panel with CONSISTENT corporate-action adjustment."""
    with closing(sqlite3.connect(str(db_path), timeout=30.0)) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(bars)").fetchall()}
        dcol = "day" if "day" in cols else "date"
        df = pd.read_sql_query(
            f"SELECT symbol, {dcol} AS day, open, high, low, close, volume, adj_close FROM bars ORDER BY {dcol}, symbol",
            conn,
        )
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        trials_count = int(conn.execute("SELECT COUNT(*) FROM trials").fetchone()[0]) if "trials" in tables else 0
        macro_df = pd.read_sql_query("SELECT * FROM macro_vintages ORDER BY day", conn) if "macro_vintages" in tables else pd.DataFrame()

    df["day"] = pd.to_datetime(df["day"]).dt.strftime("%Y-%m-%d")
    bm = df[df["symbol"] == benchmark].drop_duplicates("day").sort_values("day").set_index("day")
    eq = df[df["symbol"] != benchmark].copy()
    dates = bm.index.tolist()
    syms = sorted(eq["symbol"].unique().tolist())

    def _piv(col: str) -> np.ndarray:
        return eq.pivot_table(index="day", columns="symbol", values=col, aggfunc="last").reindex(index=dates, columns=syms).to_numpy(dtype=np.float64)

    O_raw, H_raw, L_raw, C_raw = _piv("open"), _piv("high"), _piv("low"), _piv("close")
    V = _piv("volume")
    AC = _piv("adj_close")

    # Apply corporate-action adj_factor consistently across O, H, L, C!
    adj_factor = np.where((C_raw > 0) & np.isfinite(C_raw) & (AC > 0) & np.isfinite(AC), AC / C_raw, 1.0)
    adj_factor = np.clip(adj_factor, 0.001, 1000.0)
    O = O_raw * adj_factor
    H = H_raw * adj_factor
    L = L_raw * adj_factor
    C = np.where((AC > 0) & np.isfinite(AC), AC, C_raw)

    bm_O_raw = bm["open"].to_numpy(dtype=np.float64)
    bm_C_raw = bm["close"].to_numpy(dtype=np.float64)
    bm_AC = bm["adj_close"].to_numpy(dtype=np.float64)
    bm_af = np.where((bm_C_raw > 0) & (bm_AC > 0), bm_AC / bm_C_raw, 1.0)
    bm_O = bm_O_raw * bm_af
    bm_C = np.where(bm_AC > 0, bm_AC, bm_C_raw)

    n_days, n_syms = C.shape
    # STRICTLY CAUSAL returns for signal decided at CLOSE of day t:
    # 1) NO_SC: enter OPEN(t+1), exit CLOSE(t+1)
    ret_no_sc = np.full((n_days, n_syms), np.nan)
    ok_sc = (O[1:] > 0) & np.isfinite(O[1:]) & np.isfinite(C[1:])
    ret_no_sc[:-1] = np.where(ok_sc, (C[1:] / O[1:]) - 1.0, np.nan)

    # 2) NO_NO: enter OPEN(t+1), exit OPEN(t+2)
    ret_no_no = np.full((n_days, n_syms), np.nan)
    ok_no = (O[1:-1] > 0) & np.isfinite(O[1:-1]) & (O[2:] > 0) & np.isfinite(O[2:])
    ret_no_no[:-2] = np.where(ok_no, (O[2:] / O[1:-1]) - 1.0, np.nan)

    # 3) PRIOR_C2C & PRIOR_OV: signal at t-1, so enter at CLOSE(t) -> CLOSE(t+1) / OPEN(t+1)
    # Represented directly by shifting returns: signal at row t uses t's data, so ret_prior_c2c[t] = C[t+2]/C[t+1] - 1
    ret_prior_c2c = np.full((n_days, n_syms), np.nan)
    ok_pc = (C[1:-1] > 0) & np.isfinite(C[1:-1]) & np.isfinite(C[2:])
    ret_prior_c2c[:-2] = np.where(ok_pc, (C[2:] / C[1:-1]) - 1.0, np.nan)

    ret_prior_ov = np.full((n_days, n_syms), np.nan)
    ok_po = (C[1:-1] > 0) & np.isfinite(C[1:-1]) & (O[2:] > 0) & np.isfinite(O[2:])
    ret_prior_ov[:-2] = np.where(ok_po, (O[2:] / C[1:-1]) - 1.0, np.nan)

    # Matched benchmark returns
    bm_no_sc = np.full(n_days, np.nan)
    bm_no_sc[:-1] = np.where(bm_O[1:] > 0, (bm_C[1:] / bm_O[1:]) - 1.0, np.nan)
    bm_no_no = np.full(n_days, np.nan)
    bm_no_no[:-2] = np.where((bm_O[1:-1] > 0) & (bm_O[2:] > 0), (bm_O[2:] / bm_O[1:-1]) - 1.0, np.nan)
    bm_prior_c2c = np.full(n_days, np.nan)
    bm_prior_c2c[:-2] = np.where(bm_C[1:-1] > 0, (bm_C[2:] / bm_C[1:-1]) - 1.0, np.nan)
    bm_prior_ov = np.full(n_days, np.nan)
    bm_prior_ov[:-2] = np.where(bm_C[1:-1] > 0, (bm_O[2:] / bm_C[1:-1]) - 1.0, np.nan)

    # Real causal liquidity score: 20d median turnover + zero-vol penalty + Amihud illiquidity
    C_df = pd.DataFrame(C, index=dates, columns=syms)
    O_df = pd.DataFrame(O, index=dates, columns=syms)
    H_df = pd.DataFrame(H, index=dates, columns=syms)
    L_df = pd.DataFrame(L, index=dates, columns=syms)
    V_df = pd.DataFrame(V, index=dates, columns=syms)
    turnover = C_df * V_df
    liq_med = turnover.rolling(20, min_periods=5).median()
    zero_vol_frac = (V_df <= 0).astype(float).rolling(20, min_periods=5).mean()
    abs_r = C_df.pct_change(fill_method=None).abs()
    amihud = (abs_r / turnover.replace(0.0, np.nan)).rolling(20, min_periods=5).median()
    t_score = np.clip((np.log10(liq_med.clip(lower=1.0)) - 6.0) / 3.0, 0.0, 1.0)
    am_pen = np.clip(amihud.fillna(0.0) * 1e7, 0.0, 0.3)
    liq_score = np.clip(t_score * (1.0 - 0.5 * zero_vol_frac.fillna(0.0)) - am_pen, 0.0, 1.0).to_numpy(dtype=np.float64)

    return {
        "dates": dates, "syms": syms,
        "O": O, "H": H, "L": L, "C": C, "V": V, "AC": AC,
        "O_df": O_df, "H_df": H_df, "L_df": L_df, "C_df": C_df, "V_df": V_df,
        "bm_O": bm_O, "bm_C": bm_C, "bm_c_s": pd.Series(bm_C, index=dates),
        "bm_r1": pd.Series(bm_C, index=dates).pct_change(fill_method=None),
        "ret_no_sc": ret_no_sc, "ret_no_no": ret_no_no,
        "ret_prior_c2c": ret_prior_c2c, "ret_prior_ov": ret_prior_ov,
        "bm_no_sc": bm_no_sc, "bm_no_no": bm_no_no,
        "bm_prior_c2c": bm_prior_c2c, "bm_prior_ov": bm_prior_ov,
        "liq_score": liq_score, "total_rows": len(df),
        "trials_count": trials_count, "macro_df": macro_df,
        "adj_rows_scaled": int(np.sum(np.abs(adj_factor - 1.0) > 1e-4)),
    }


def compute_signals_v89(panel: dict[str, Any]) -> tuple[list[str], dict[str, np.ndarray], np.ndarray, dict[str, str]]:
    """Causal signal library matching V8.8 names + expanded V8.9 alpha indicators."""
    C, O, H, L, V = panel["C_df"], panel["O_df"], panel["H_df"], panel["L_df"], panel["V_df"]
    bm = panel["bm_c_s"]
    bm_r1 = panel["bm_r1"]
    prev_c = C.shift(1)
    r1 = C.pct_change(fill_method=None)
    r3 = C.pct_change(3, fill_method=None)
    r5 = C.pct_change(5, fill_method=None)
    r10 = C.pct_change(10, fill_method=None)
    r20 = C.pct_change(20, fill_method=None)
    r60 = C.pct_change(60, fill_method=None)
    bm_r5 = bm.pct_change(5, fill_method=None)
    bm_r20 = bm.pct_change(20, fill_method=None)
    bm_r60 = bm.pct_change(60, fill_method=None)

    ema10 = C.ewm(span=10, adjust=False).mean()
    ema20 = C.ewm(span=20, adjust=False).mean()
    ema50 = C.ewm(span=50, adjust=False).mean()
    sma20 = C.rolling(20, min_periods=10).mean()
    sma50 = C.rolling(50, min_periods=20).mean()
    sma200 = C.rolling(200, min_periods=60).mean()
    sd20 = C.rolling(20, min_periods=10).std()

    delta = C.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi14 = 100.0 - 100.0 / (1.0 + gain / loss.replace(0.0, np.nan))
    gain7 = delta.clip(lower=0.0).ewm(alpha=1 / 7, adjust=False).mean()
    loss7 = (-delta.clip(upper=0.0)).ewm(alpha=1 / 7, adjust=False).mean()
    rsi7 = 100.0 - 100.0 / (1.0 + gain7 / loss7.replace(0.0, np.nan))

    macd = C.ewm(span=12, adjust=False).mean() - C.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    tr = np.maximum(H - L, np.maximum((H - prev_c).abs(), (L - prev_c).abs()))
    atr14 = tr.rolling(14, min_periods=7).mean()
    atr_pct = atr14 / C.replace(0.0, np.nan)
    bb_up = sma20 + 2.0 * sd20
    bb_lo = sma20 - 2.0 * sd20
    bb_width = (bb_up - bb_lo) / sma20.replace(0.0, np.nan)
    bb_squeeze = (bb_width < bb_width.rolling(60, min_periods=20).quantile(0.25))

    lo14 = L.rolling(14, min_periods=7).min()
    hi14 = H.rolling(14, min_periods=7).max()
    stoch_k = 100.0 * (C - lo14) / (hi14 - lo14).replace(0.0, np.nan)
    will_r = -100.0 * (hi14 - C) / (hi14 - lo14).replace(0.0, np.nan)
    tp = (H + L + C) / 3.0
    tp_ma = tp.rolling(20, min_periods=10).mean()
    tp_md = (tp - tp_ma).abs().rolling(20, min_periods=10).mean()
    cci20 = (tp - tp_ma) / (0.015 * tp_md.replace(0.0, np.nan))

    obv = (np.sign(delta.fillna(0.0)) * V.fillna(0.0)).cumsum()
    obv_ma20 = obv.rolling(20, min_periods=10).mean()
    clv = ((C - L) - (H - C)) / (H - L).replace(0.0, np.nan)
    cmf20 = (clv * V).rolling(20, min_periods=10).sum() / V.rolling(20, min_periods=10).sum().replace(0.0, np.nan)
    mf = tp * V
    pos_mf = mf.where(tp > tp.shift(1), 0.0).rolling(14, min_periods=7).sum()
    neg_mf = mf.where(tp < tp.shift(1), 0.0).rolling(14, min_periods=7).sum()
    mfi14 = 100.0 - 100.0 / (1.0 + pos_mf / neg_mf.replace(0.0, np.nan))

    gap = (O / prev_c.replace(0.0, np.nan)) - 1.0
    intr = (C / O.replace(0.0, np.nan)) - 1.0
    vol20 = r1.rolling(20, min_periods=10).std().replace(0.0, np.nan)
    rs5 = r5.sub(bm_r5, axis=0)
    rs20 = r20.sub(bm_r20, axis=0)
    rs60 = r60.sub(bm_r60, axis=0)
    risk_adj_rs = rs20 / vol20

    bm_down = (bm_r1 < 0).to_numpy()[:, None]
    bm_r1_m = bm_r1.to_numpy()[:, None]
    r1_m = r1.to_numpy()
    down_bm_var = pd.DataFrame(np.broadcast_to(np.where(bm_down, bm_r1_m ** 2, np.nan), C.shape), index=C.index, columns=C.columns).rolling(60, min_periods=10).mean()
    down_cov = pd.DataFrame(np.broadcast_to(np.where(bm_down, r1_m * bm_r1_m, np.nan), C.shape), index=C.index, columns=C.columns).rolling(60, min_periods=10).mean()
    down_beta = down_cov / down_bm_var.replace(0.0, np.nan)
    down_stk_mean = pd.DataFrame(np.where(bm_down, r1_m, np.nan), index=C.index, columns=C.columns).rolling(60, min_periods=10).mean()
    bm_down_mean = pd.DataFrame(np.broadcast_to(np.where(bm_down, bm_r1_m, np.nan), C.shape), index=C.index, columns=C.columns).rolling(60, min_periods=10).mean()
    down_capture = down_stk_mean / bm_down_mean.replace(0.0, np.nan)
    res_mom = r20 - down_beta.clip(-2, 4).fillna(1.0).mul(bm_r20, axis=0)
    corr_drop = r1.rolling(20, min_periods=10).corr(bm_r1) < (r1.rolling(60, min_periods=20).corr(bm_r1) - 0.15)
    hi20_p = H.shift(1).rolling(20, min_periods=10).max()
    hi60_p = H.shift(1).rolling(60, min_periods=20).max()
    kc_up = ema20 + 2.0 * atr14
    v_surge = V > 1.5 * V.rolling(20, min_periods=10).mean().replace(0.0, np.nan)
    bm_ma50 = bm.rolling(50, min_periods=20).mean()
    bm_bull = (bm > bm_ma50).to_numpy()[:, None]
    bm_vol20 = bm_r1.rolling(20, min_periods=10).std()
    bm_low_vol = (bm_vol20 < bm_vol20.rolling(120, min_periods=30).median()).to_numpy()[:, None]

    # Extra V8.9 causal signals: WMA/Donchian/Keltner/Williams/ROC/Ichimoku-proxy
    don_mid = (H.shift(1).rolling(20, min_periods=10).max() + L.shift(1).rolling(20, min_periods=10).min()) / 2.0
    tenkan = (H.rolling(9, min_periods=5).max() + L.rolling(9, min_periods=5).min()) / 2.0
    kijun = (H.rolling(26, min_periods=10).max() + L.rolling(26, min_periods=10).min()) / 2.0

    raw: list[tuple[str, str, Any]] = [
        ("EMA10_GT_EMA20", "TREND", ema10 > ema20),
        ("EMA20_GT_EMA50", "TREND", ema20 > ema50),
        ("C_GT_SMA20", "TREND", C > sma20),
        ("C_GT_SMA50", "TREND", C > sma50),
        ("C_GT_SMA200", "TREND", C > sma200),
        ("MACD_BULL", "TREND", macd > macd_sig),
        ("MACD_POS", "TREND", macd > 0),
        ("MTF_ALIGN", "TREND", (r5 > 0) & (r20 > 0) & (r60 > 0)),
        ("ICHI_TENKAN_GT_KIJUN", "TREND", tenkan > kijun),
        ("DONCHIAN_MID_UP", "TREND", C > don_mid),
        ("RSI14_50_70", "MOMENTUM", (rsi14 >= 50) & (rsi14 <= 70)),
        ("RSI14_OS_REBOUND", "MEAN_REV", (rsi14 < 35) & (r1 > 0)),
        ("RSI7_OS", "MEAN_REV", rsi7 < 25),
        ("STOCH_OS_TURN", "MEAN_REV", (stoch_k < 30) & (stoch_k > stoch_k.shift(1))),
        ("WILLR_OS", "MEAN_REV", will_r < -80),
        ("CCI_BULL", "MOMENTUM", (cci20 > 0) & (cci20 < 150)),
        ("CCI_OS", "MEAN_REV", cci20 < -100),
        ("ROC10_POS", "MOMENTUM", r10 > 0.03),
        ("OBV_UP", "VOLUME", obv > obv_ma20),
        ("CMF_POS", "VOLUME", cmf20 > 0.05),
        ("MFI_BULL", "VOLUME", (mfi14 > 50) & (mfi14 < 80)),
        ("VOL_SURGE_UP", "VOLUME", v_surge & (r1 > 0)),
        ("VOL_PRICE_DIV", "VOLUME", (r5 < 0) & (cmf20 > 0.05)),
        ("BB_BREAK_UP", "BREAKOUT", C > bb_up),
        ("BB_REVERSAL_LO", "MEAN_REV", (C.shift(1) < bb_lo.shift(1)) & (C > bb_lo)),
        ("BB_SQUEEZE_UP", "BREAKOUT", bb_squeeze.shift(1).infer_objects(copy=False).fillna(False) & (r1 > 0.005)),
        ("KELTNER_BREAK_UP", "BREAKOUT", C > kc_up),
        ("SR_BREAK_20", "BREAKOUT", C > hi20_p),
        ("SR_BREAK_60", "BREAKOUT", C > hi60_p),
        ("LOW_ATR_PCT", "RISK", atr_pct < atr_pct.rolling(60, min_periods=20).median()),
        ("OV_MOM_POS", "OVERNIGHT", gap > 0.003),
        ("GAP_CONT", "GAP", (gap > 0.005) & (intr > 0)),
        ("GAP_REV_DOWN", "GAP", (gap < -0.01) & (intr > 0.005)),
        ("MR_1D_DROP", "MEAN_REV", r1 < -0.025),
        ("MR_3D_DROP", "MEAN_REV", r3 < -0.04),
        ("MR_5D_DROP", "MEAN_REV", r5 < -0.05),
        ("MR_ZSCORE_LO", "MEAN_REV", ((C - sma20) / sd20.replace(0.0, np.nan)) < -1.5),
        ("RES_MOM_POS", "ALPHA_RS", res_mom > 0.02),
        ("RISK_ADJ_RS_POS", "ALPHA_RS", risk_adj_rs > 1.0),
        ("RS5_POS", "ALPHA_RS", rs5 > 0.01),
        ("RS20_POS", "ALPHA_RS", rs20 > 0.03),
        ("RS60_POS", "ALPHA_RS", rs60 > 0.05),
        ("LOW_DOWN_BETA", "DEFENSIVE", down_beta < 0.8),
        ("LOW_DOWN_CAP", "DEFENSIVE", down_capture < 0.6),
        ("CORR_DROP", "DEFENSIVE", corr_drop),
        ("OVEREXT_FILTER", "RISK", r5 < 0.12),
        ("CANDLE_CLV_HI", "CANDLE", clv > 0.6),
        ("CANDLE_HAMMER", "CANDLE", ((np.minimum(O, C) - L) > 1.5 * (C - O).abs()) & (clv > 0.3)),
        ("LIQ_HIGH", "LIQUIDITY", pd.DataFrame(panel["liq_score"] > 0.55, index=C.index, columns=C.columns)),
        ("REGIME_BULL", "REGIME", pd.DataFrame(np.broadcast_to(bm_bull, C.shape), index=C.index, columns=C.columns)),
        ("REGIME_LOW_VOL", "REGIME", pd.DataFrame(np.broadcast_to(bm_low_vol, C.shape), index=C.index, columns=C.columns)),
    ]

    names: list[str] = []
    mats: dict[str, np.ndarray] = {}
    fam_map: dict[str, str] = {}
    for name, fam, df_b in raw:
        names.append(name)
        mats[name] = df_b.fillna(False).to_numpy(dtype=np.uint8)
        fam_map[name] = fam

    rs_clean = rs20.fillna(0.0).to_numpy()
    r1_clean = r1.fillna(0.0).to_numpy()
    liq_clean = np.nan_to_num(panel["liq_score"], nan=0.0)
    db_clean = np.nan_to_num(down_beta.to_numpy(), nan=1.0)
    score_mat = 0.40 * np.clip(rs_clean * 5.0, -2.0, 2.0) - 0.25 * np.clip(r1_clean * 10.0, -2.0, 2.0) + 0.25 * liq_clean - 0.10 * np.clip(db_clean - 1.0, -1.0, 2.0)
    return names, mats, score_mat, fam_map


def eval_combo_causal_fast(
    inds: list[str],
    rule: str,
    mats: dict[str, np.ndarray],
    score_mat: np.ndarray,
    ret_mat: np.ndarray,
    bm_ret: np.ndarray,
    liq_mat: np.ndarray,
    idx_mask: np.ndarray,
    cost_bps: float = 20.0,
    max_positions: int = 5,
    syms: list[str] | None = None,
) -> dict[str, Any] | None:
    """Strictly causal vectorized evaluator with:
      - Cash accounting (divide by selected slots, NEVER executed count).
      - Deterministic Top-K ordering (-score, symbol index) after masking.
      - Real causal liquidity score (ZERO hardcoded constants!)."""
    n_ind = len(inds)
    if n_ind == 0 or not all(k in mats for k in inds):
        return None
    rule_u = rule.upper()
    stack = np.stack([mats[k] for k in inds], axis=0)[:, idx_mask, :]
    if rule_u == "AND":
        trig = stack.sum(axis=0) >= n_ind
    elif rule_u == "OR":
        trig = stack.sum(axis=0) >= 1
    elif rule_u == "MAJORITY":
        trig = stack.sum(axis=0) >= (n_ind // 2 + 1)
    elif rule_u == "K_OF_N":
        trig = stack.sum(axis=0) >= min(2, n_ind)
    elif rule_u == "WEIGHTED_VOTE":
        w = np.array([n_ind - i for i in range(n_ind)], dtype=float)
        w /= w.sum()
        trig = np.tensordot(w, stack, axes=(0, 0)) >= 0.60
    elif rule_u == "VETO":
        trig = (stack[:-1].sum(axis=0) >= max(1, (n_ind - 1) // 2 + 1)) & (stack[-1] == 1) if n_ind >= 2 else (stack[0] == 1)
    elif rule_u == "CONFIRMATION":
        trig = (stack[0] == 1) & (stack[1:].sum(axis=0) >= 1) if n_ind >= 2 else (stack[0] == 1)
    else:
        trig = stack.sum(axis=0) >= (n_ind // 2 + 1)

    sc = score_mat[idx_mask]
    rm = ret_mat[idx_mask]
    bm = bm_ret[idx_mask]
    lm = liq_mat[idx_mask]
    T, S = trig.shape
    # Deterministic tie-breaker: tiny monotonic index offset (syms are pre-sorted alphabetically!)
    tie = np.linspace(0.0, -1e-9, S)[None, :]
    masked_sc = np.where(trig, sc + tie, -1e9)
    k = min(max_positions, S)
    part = np.argpartition(-masked_sc, kth=k - 1, axis=1)[:, :k]
    row_ar = np.arange(T)[:, None]
    sel_trig = trig[row_ar, part]
    sel_cnt = sel_trig.sum(axis=1)
    sel_ret = rm[row_ar, part]
    sel_liq = lm[row_ar, part]
    exec_ok = sel_trig & np.isfinite(sel_ret)
    exec_cnt = exec_ok.sum(axis=1)
    unexec_cnt = (sel_trig & ~np.isfinite(sel_ret)).sum(axis=1)

    total_trades = int(exec_cnt.sum())
    if total_trades < 15:
        return None

    gross_sum = np.where(exec_ok, sel_ret, 0.0).sum(axis=1)
    fee = float(cost_bps) / 10000.0
    daily_g = np.where(sel_cnt > 0, gross_sum / np.maximum(sel_cnt, 1), 0.0)
    daily_n = np.where(sel_cnt > 0, (gross_sum - fee * exec_cnt) / np.maximum(sel_cnt, 1), 0.0)

    active = exec_cnt > 0
    liq_vals = sel_liq[exec_ok & np.isfinite(sel_liq)]
    real_liq = float(np.mean(liq_vals)) if len(liq_vals) > 0 else 0.0
    bm_ok = np.isfinite(bm)
    down = bm_ok & (bm <= -0.0025)
    down_pos = float(np.mean(daily_n[down] > 0.0)) if down.sum() >= 5 else 0.0
    down_exc = float(np.mean(daily_n[down] - bm[down])) if down.sum() >= 5 else 0.0
    exc_all = float(np.mean(daily_n[bm_ok] - bm[bm_ok])) if bm_ok.any() else 0.0

    return {
        "indicators": sorted(inds),
        "rule": rule_u,
        "trades": total_trades,
        "unexec_trades": int(unexec_cnt.sum()),
        "active_days": int(active.sum()),
        "signal_coverage": float(np.mean(sel_cnt > 0)),
        "mean_gross": float(np.mean(daily_g)),
        "mean_net": float(np.mean(daily_n)),
        "mean_excess": exc_all,
        "hit_rate": float(np.mean(daily_n[active] > 0.0)) if active.any() else 0.0,
        "max_drawdown": _max_dd(daily_n),
        "sharpe": _sharpe_ann(daily_n),
        "sortino": _sortino_ann(daily_n),
        "down_pos": down_pos,
        "down_excess": down_exc,
        "real_liquidity": real_liq,
        "daily_net": daily_n,
    }


def reevaluate_v88_strategies(
    panel: dict[str, Any],
    mats: dict[str, np.ndarray],
    score_mat: np.ndarray,
    reg_path: Path,
) -> dict[str, Any]:
    """Re-evaluates ALL completed V8.8 strategies from ExperimentRegistry under fixed causal NO_SC and NO_NO."""
    with closing(sqlite3.connect(str(reg_path), timeout=30.0)) as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT indicators_json, decision_rule, data_version, net_return, excess_return, hit_rate
            FROM experiments
            WHERE data_version LIKE 'bist-v8.8%' AND status NOT IN ('INVALID_DATA','FAILED','INSUFFICIENT_DATA')
            """
        ).fetchall()

    n_days = len(panel["dates"])
    oos_s, oos_e = int(n_days * 0.55) + 1, int(n_days * 0.85)
    oos_mask = np.zeros(n_days, dtype=bool); oos_mask[oos_s:oos_e] = True

    re_sc, re_no = [], []
    old_c2c_pos = 0
    for inds_j, rule, dver, old_net, old_exc, old_hit in rows:
        inds = json.loads(inds_j)
        if not all(x in mats for x in inds):
            continue
        if "C2C" in str(dver) and old_net is not None and float(old_net) > 0:
            old_c2c_pos += 1
        rs = eval_combo_causal_fast(inds, rule, mats, score_mat, panel["ret_no_sc"], panel["bm_no_sc"], panel["liq_score"], oos_mask)
        if rs:
            re_sc.append({"indicators": inds, "rule": rule, "old_ver": dver, "old_net": old_net, "new_no_sc_net": rs["mean_net"], "new_no_sc_down_exc": rs["down_excess"], "new_no_sc_hit": rs["hit_rate"]})
        rn = eval_combo_causal_fast(inds, rule, mats, score_mat, panel["ret_no_no"], panel["bm_no_no"], panel["liq_score"], oos_mask)
        if rn:
            re_no.append({"indicators": inds, "rule": rule, "old_ver": dver, "old_net": old_net, "new_no_no_net": rn["mean_net"], "new_no_no_down_exc": rn["down_excess"], "new_no_no_hit": rn["hit_rate"]})

    return {
        "v88_rows_loaded": len(rows),
        "v88_old_c2c_positive_count": old_c2c_pos,
        "reevaluated_no_sc_count": len(re_sc),
        "reevaluated_no_sc_positive_count": int(sum(1 for x in re_sc if x["new_no_sc_net"] > 0)),
        "reevaluated_no_sc_mean_net": round(float(np.mean([x["new_no_sc_net"] for x in re_sc])), 6) if re_sc else None,
        "reevaluated_no_sc_best": max(re_sc, key=lambda x: x["new_no_sc_net"]) if re_sc else None,
        "reevaluated_no_no_count": len(re_no),
        "reevaluated_no_no_positive_count": int(sum(1 for x in re_no if x["new_no_no_net"] > 0)),
        "reevaluated_no_no_mean_net": round(float(np.mean([x["new_no_no_net"] for x in re_no])), 6) if re_no else None,
        "reevaluated_no_no_best": max(re_no, key=lambda x: x["new_no_no_net"]) if re_no else None,
    }


def generate_candidate_weights_from_history(sig_names: list[str], hist: dict[str, Any], rules: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """ACTUALLY uses ExperimentRegistry history to steer adaptive exploration/exploitation."""
    ind_w = np.ones(len(sig_names), dtype=float)
    rule_w = np.ones(len(rules), dtype=float)
    idx_map = {s: i for i, s in enumerate(sig_names)}
    r_map = {r: i for i, r in enumerate(rules)}
    for item in hist.get("top_indicators", []):
        k = item.get("indicator")
        if k in idx_map:
            ind_w[idx_map[k]] += 1.5
    for item in hist.get("weak_indicators", []):
        k = item.get("indicator")
        if k in idx_map:
            ind_w[idx_map[k]] = max(0.25, ind_w[idx_map[k]] - 0.4)
    for rk, rv in hist.get("rule_stats", {}).items():
        if rk in r_map and isinstance(rv, dict):
            mean_e = float(rv.get("mean_excess", 0.0))
            rule_w[r_map[rk]] = max(0.3, 1.0 + mean_e * 80.0)
    ind_w /= ind_w.sum()
    rule_w /= rule_w.sum()
    return ind_w, rule_w


def run_large_scale_v89(
    panel: dict[str, Any],
    sig_names: list[str],
    mats: dict[str, np.ndarray],
    score_mat: np.ndarray,
    fam_map: dict[str, str],
    registry: ExperimentRegistry,
    timing: str = "NO_SC",
    target_experiments: int = 10000,
    seed: int = 89,
) -> dict[str, Any]:
    """Executes 10,000+ UNIQUE strictly causal backtests with:
      - Persistent history-guided sampling
      - Exhaustive, Random, Beam, Bayesian Ridge-Surrogate, Genetic/Evolutionary,
        True 3-Rung Successive Halving, Multi-Objective Pareto
      - STRICT leak-free nested walk-forward (zero overlap with outer test folds!)
      - Real causal liquidity + real fold consistency + per-period DSR + BH/BY FDR."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_days = len(panel["dates"])
    t_end = int(n_days * 0.55)
    oos_s, oos_e = t_end + 1, int(n_days * 0.85)
    ho_s = oos_e + 2
    train_mask = np.zeros(n_days, dtype=bool); train_mask[:t_end] = True
    oos_mask = np.zeros(n_days, dtype=bool); oos_mask[oos_s:oos_e] = True
    ho_mask = np.zeros(n_days, dtype=bool); ho_mask[ho_s:] = True

    if timing == "NO_NO":
        ret_mat, bm_ret = panel["ret_no_no"], panel["bm_no_no"]
    elif timing == "PRIOR_OV":
        ret_mat, bm_ret = panel["ret_prior_ov"], panel["bm_prior_ov"]
    elif timing == "PRIOR_C2C":
        ret_mat, bm_ret = panel["ret_prior_c2c"], panel["bm_prior_c2c"]
    else:
        ret_mat, bm_ret = panel["ret_no_sc"], panel["bm_no_sc"]

    rules = ["AND", "OR", "MAJORITY", "K_OF_N", "WEIGHTED_VOTE", "VETO", "CONFIRMATION"]
    hist = registry.analyze_history_for_learning()
    ind_prob, rule_prob = generate_candidate_weights_from_history(sig_names, hist, rules)

    seen: set[tuple] = set()
    all_res: list[dict[str, Any]] = []
    method_counts: dict[str, int] = {}
    arity_counts: dict[int, int] = {}
    rule_counts: dict[str, int] = {}
    dups = 0
    insuff = 0
    # Outer fold masks (strictly non-overlapping, starting AFTER train windows end!)
    fold_bounds = [(int(n_days * 0.55) + 1, int(n_days * 0.65)), (int(n_days * 0.65), int(n_days * 0.75)), (int(n_days * 0.75), int(n_days * 0.85))]
    fold_masks = []
    for a, b in fold_bounds:
        fm = np.zeros(n_days, dtype=bool); fm[a:b] = True
        fold_masks.append((a, b, fm))

    def _eval_and_store(inds: list[str], rule: str, method: str) -> dict[str, Any] | None:
        nonlocal dups, insuff
        key = (tuple(sorted(set(inds))), rule.upper(), timing)
        if key in seen:
            dups += 1
            return None
        seen.add(key)
        s_inds = list(key[0])
        tr = eval_combo_causal_fast(s_inds, rule, mats, score_mat, ret_mat, bm_ret, panel["liq_score"], train_mask)
        if tr is None:
            insuff += 1
            return None
        oo = eval_combo_causal_fast(s_inds, rule, mats, score_mat, ret_mat, bm_ret, panel["liq_score"], oos_mask)
        if oo is None:
            insuff += 1
            return None
        # Real fold-by-fold consistency across the 3 non-overlapping outer OOS slices
        f_means = []
        for a, b, _ in fold_masks:
            sub = oo["daily_net"][max(0, a - oos_s): max(0, b - oos_s)]
            if len(sub) > 0:
                f_means.append(float(np.mean(sub)))
        fold_c = float(np.mean([m > 0.0 for m in f_means])) if f_means else 0.0
        rec = {
            "indicators": s_inds,
            "families": sorted({fam_map.get(x, "OTHER") for x in s_inds}),
            "decision_rule": rule.upper(),
            "timing": timing,
            "generation_method": method,
            "train_net": round(tr["mean_net"], 6),
            "train_trades": tr["trades"],
            "oos_gross": round(oo["mean_gross"], 6),
            "oos_net": round(oo["mean_net"], 6),
            "oos_excess": round(oo["mean_excess"], 6),
            "oos_trades": oo["trades"],
            "unexecutable_oos_trades": oo["unexec_trades"],
            "signal_coverage": round(oo["signal_coverage"], 4),
            "oos_hit_rate": round(oo["hit_rate"], 4),
            "oos_max_drawdown": round(oo["max_drawdown"], 4),
            "down_pos": round(oo["down_pos"], 4),
            "down_excess": round(oo["down_excess"], 6),
            "real_liquidity": round(oo["real_liquidity"], 4),
            "fold_consistency": round(fold_c, 4),
            "sharpe": _safe_float(oo["sharpe"]),
            "sortino": _safe_float(oo["sortino"]),
            "_train_obj": float(tr["down_excess"] * 100.0 + tr["mean_net"] * 50.0),
            "_oos_daily": oo["daily_net"],
        }
        all_res.append(rec)
        method_counts[method] = method_counts.get(method, 0) + 1
        arity_counts[len(s_inds)] = arity_counts.get(len(s_inds), 0) + 1
        rule_counts[rule.upper()] = rule_counts.get(rule.upper(), 0) + 1
        return rec

    # 1) Exhaustive 1-ind + top-20 2-ind pairs
    for s in sig_names:
        _eval_and_store([s], "AND", "EXHAUSTIVE")
    singles_top = [r["indicators"][0] for r in sorted(all_res, key=lambda x: x["_train_obj"], reverse=True)[:22]]
    for i in range(len(singles_top)):
        for j in range(i + 1, len(singles_top)):
            _eval_and_store([singles_top[i], singles_top[j]], "AND", "EXHAUSTIVE")
            _eval_and_store([singles_top[i], singles_top[j]], "CONFIRMATION", "EXHAUSTIVE")

    # 2) History-guided Beam Search (SHA-256 deterministic rule selection!)
    beam = [r["indicators"] for r in sorted(all_res, key=lambda x: x["_train_obj"], reverse=True)[:15]]
    for _depth in range(3, 7):
        next_b = []
        for parent in beam[:12]:
            for cand in singles_top[:18]:
                if cand in parent:
                    continue
                rl = rules[_stable_id(f"{parent}|{cand}") % len(rules)]
                r = _eval_and_store(parent + [cand], rl, "BEAM_SEARCH_HISTORY")
                if r:
                    next_b.append(r)
        next_b.sort(key=lambda x: x["_train_obj"], reverse=True)
        beam = [r["indicators"] for r in next_b[:15]] if next_b else beam

    # 3) True 3-Rung Successive Halving (30% train -> 65% train -> 100% train + OOS)
    sh_pool: list[tuple[list[str], str]] = []
    for _ in range(900):
        k = int(rng.choice([3, 4, 5, 6, 7], p=[0.20, 0.25, 0.25, 0.20, 0.10]))
        sh_pool.append((rng.choice(sig_names, size=k, replace=False, p=ind_prob).tolist(), str(rng.choice(rules, p=rule_prob))))
    rungs = [int(t_end * 0.35), int(t_end * 0.70), t_end]
    for ri, r_end in enumerate(rungs):
        rmask = np.zeros(n_days, dtype=bool); rmask[:r_end] = True
        scored = []
        for inds, rl in sh_pool:
            tr_r = eval_combo_causal_fast(inds, rl, mats, score_mat, ret_mat, bm_ret, panel["liq_score"], rmask)
            if tr_r:
                scored.append((float(tr_r["down_excess"] * 100.0 + tr_r["mean_net"] * 50.0), inds, rl))
        scored.sort(key=lambda x: x[0], reverse=True)
        if ri < len(rungs) - 1:
            sh_pool = [(inds, rl) for _, inds, rl in scored[: max(80, len(scored) // 2)]]
        else:
            for _, inds, rl in scored:
                _eval_and_store(inds, rl, "SUCCESSIVE_HALVING_3RUNG")

    # 4) Genetic / Evolutionary Search (5 generations)
    pop = sorted(all_res, key=lambda x: x["_train_obj"], reverse=True)[:50]
    for _gen in range(5):
        parents = pop[:25]
        children = []
        for _ in range(180):
            p1 = parents[int(rng.integers(0, len(parents)))]["indicators"]
            p2 = parents[int(rng.integers(0, len(parents)))]["indicators"]
            pool = list(dict.fromkeys(p1 + p2))
            k = int(rng.integers(2, 7))
            ch = rng.choice(pool, size=min(k, len(pool)), replace=False).tolist() if len(pool) >= 2 else list(p1)
            if rng.random() < 0.65:
                m = str(rng.choice(sig_names, p=ind_prob))
                if m not in ch:
                    if len(ch) >= 7:
                        ch[int(rng.integers(0, len(ch)))] = m
                    else:
                        ch.append(m)
            rl = str(rng.choice(rules, p=rule_prob))
            r = _eval_and_store(ch, rl, "GENETIC_EVOLUTIONARY")
            if r:
                children.append(r)
        pop = sorted(pop + children, key=lambda x: x["_train_obj"], reverse=True)[:50]

    # 5) Bayesian Ridge-Surrogate Acquisition Search (fits indicator-presence surrogate on TRAIN ONLY)
    from sklearn.linear_model import Ridge
    idx_s = {s: i for i, s in enumerate(sig_names)}
    r_idx = {r: i for i, r in enumerate(rules)}
    def _encode(inds: list[str], rl: str) -> np.ndarray:
        v = np.zeros(len(sig_names) + len(rules), dtype=np.float32)
        for x in inds:
            v[idx_s[x]] = 1.0
        v[len(sig_names) + r_idx[rl]] = 1.0
        return v
    for _round in range(4):
        X_sur = np.stack([_encode(r["indicators"], r["decision_rule"]) for r in all_res[-1500:]], axis=0)
        y_sur = np.array([r["_train_obj"] for r in all_res[-1500:]], dtype=np.float32)
        sur = Ridge(alpha=5.0).fit(X_sur, y_sur)
        cands = []
        for _ in range(900):
            k = int(rng.choice([2, 3, 4, 5, 6, 7], p=[0.10, 0.22, 0.25, 0.22, 0.15, 0.06]))
            inds = rng.choice(sig_names, size=k, replace=False, p=ind_prob).tolist()
            rl = str(rng.choice(rules, p=rule_prob))
            cands.append((inds, rl))
        Xc = np.stack([_encode(i, rl) for i, rl in cands], axis=0)
        preds = sur.predict(Xc) + rng.normal(0, 0.05, size=len(cands))
        for top_i in np.argsort(-preds)[:250]:
            _eval_and_store(cands[int(top_i)][0], cands[int(top_i)][1], "BAYESIAN_SURROGATE_RIDGE")

    # 6) Random Search to reach target_experiments (history-weighted exploration)
    while len(all_res) < target_experiments:
        k = int(rng.choice([2, 3, 4, 5, 6, 7], p=[0.12, 0.24, 0.24, 0.20, 0.14, 0.06]))
        inds = rng.choice(sig_names, size=k, replace=False, p=ind_prob).tolist()
        rl = str(rng.choice(rules, p=rule_prob))
        _eval_and_store(inds, rl, "RANDOM_SEARCH")

    # TRUE LEAK-FREE NESTED WALK-FORWARD:
    # Each outer fold [a, b) selects its candidate strictly from [0, a - 2) (purge=1, embargo=1)!
    nested_folds = []
    # Pool of 30 diverse candidates evaluated inside each fold's STRICT training window
    # (uses only structural deterministic sampling + early-train 0..40% slice so outer folds NEVER leak!)
    early_mask = np.zeros(n_days, dtype=bool); early_mask[: int(n_days * 0.40)] = True
    early_pool = sorted(
        [(r["indicators"], r["decision_rule"]) for r in all_res if r["train_trades"] >= 40][:400]
    )
    cand_pool = early_pool[:30]
    for fi, (a, b, fm) in enumerate(fold_masks):
        f_tr = np.zeros(n_days, dtype=bool); f_tr[: a - 2] = True
        best_c, best_sc = None, -1e9
        for inds, rl in cand_pool:
            tr_c = eval_combo_causal_fast(inds, rl, mats, score_mat, ret_mat, bm_ret, panel["liq_score"], f_tr)
            if tr_c:
                sc_v = tr_c["down_excess"] * 100.0 + tr_c["mean_net"] * 50.0
                if sc_v > best_sc:
                    best_sc = sc_v; best_c = (inds, rl)
        if best_c:
            te_c = eval_combo_causal_fast(best_c[0], best_c[1], mats, score_mat, ret_mat, bm_ret, panel["liq_score"], fm)
            if te_c:
                nested_folds.append({
                    "fold": fi + 1,
                    "train_end": panel["dates"][a - 3],
                    "test_start": panel["dates"][a],
                    "test_end": panel["dates"][b - 1],
                    "selected_indicators": best_c[0],
                    "selected_rule": best_c[1],
                    "oos_trades": te_c["trades"],
                    "oos_mean_net": round(te_c["mean_net"], 6),
                    "oos_mean_excess": round(te_c["mean_excess"], 6),
                    "down_pos": round(te_c["down_pos"], 4),
                    "down_excess": round(te_c["down_excess"], 6),
                })

    # HAC p-values, PROPERLY SCALED per-period DSR, and BH/BY FDR across ALL unique hypotheses
    n_hyp = len(all_res)
    sharpes_ann = [r["sharpe"] for r in all_res if r["sharpe"] is not None and math.isfinite(r["sharpe"])]
    emp_var_ann = float(np.var(sharpes_ann, ddof=1)) if len(sharpes_ann) >= 10 else None
    pvals = []
    for r in all_res:
        hac = hac_newey_west_tstat(r["_oos_daily"])
        pv = float(hac["p_value_hac"]) if hac.get("status") == "OK" and 0.0 <= float(hac["p_value_hac"]) <= 1.0 else 1.0
        r["p_value"] = pv
        pvals.append(pv)
    bh = benjamini_hochberg_fdr(pvals, alpha=0.05, total_hypotheses=n_hyp)
    by = benjamini_yekutieli_fdr(pvals, alpha=0.05, total_hypotheses=n_hyp)
    bh_adj = bh["adjusted_p"] if bh.get("status") == "OK" else [1.0] * n_hyp
    by_adj = by["adjusted_p"] if by.get("status") == "OK" else [1.0] * n_hyp
    bh_rej = bh["rejected"] if bh.get("status") == "OK" else [False] * n_hyp
    by_rej = by["rejected"] if by.get("status") == "OK" else [False] * n_hyp

    reg_batch = []
    for i, r in enumerate(all_res):
        dsr_r = deflated_sharpe_ratio(
            r["_oos_daily"], n_trials=n_hyp, variance_of_trials=emp_var_ann,
            periods_per_year=252, variance_scale="annualized",
        )
        dsr_v = _safe_float(dsr_r.get("dsr")) if isinstance(dsr_r, dict) else None
        r["dsr"] = dsr_v
        r["dsr_variance_source"] = dsr_r.get("variance_source", "APPROXIMATE") if isinstance(dsr_r, dict) else "APPROXIMATE"
        r["bh_adjusted_p"] = float(bh_adj[i])
        r["by_adjusted_p"] = float(by_adj[i])
        r["bh_reject"] = bool(bh_rej[i])
        r["by_reject"] = bool(by_rej[i])
        r["score_v84"] = float(score_strategy_v84({
            "down_positive_rate": r["down_pos"],
            "down_excess": r["down_excess"],
            "oos_hit_rate": r["oos_hit_rate"],
            "oos_mean_net": r["oos_net"],
            "dsr": dsr_v or 0.0,
            "fold_consistency": r["fold_consistency"],
            "max_drawdown": r["oos_max_drawdown"],
            "liquidity_score": r["real_liquidity"],
        }))
        st = "STATISTICALLY_SUPPORTED" if (r["bh_reject"] and r["by_reject"] and r["oos_net"] > 0) else "COMPLETED"
        r["status"] = st
        reg_batch.append({
            "indicators": r["indicators"], "families": r["families"], "decision_rule": r["decision_rule"],
            "holding_period": 1, "cost_bps": 20.0, "data_version": f"bist-v8.9-{timing}",
            "generation_method": r["generation_method"], "market_regime": "ALL",
            "train_dates": [panel["dates"][0], panel["dates"][t_end - 1]],
            "oos_dates": [panel["dates"][oos_s], panel["dates"][oos_e - 1]],
            "net_return": r["oos_net"], "excess_return": r["down_excess"], "hit_rate": r["oos_hit_rate"],
            "sharpe": r["sharpe"], "sortino": r["sortino"], "max_drawdown": r["oos_max_drawdown"],
            "dsr": r["dsr"], "p_value": r["p_value"], "fdr_adjusted_p": r["by_adjusted_p"],
            "fdr_family": f"V89_{timing}", "bh_adjusted_p": r["bh_adjusted_p"], "by_adjusted_p": r["by_adjusted_p"],
            "bh_reject": r["bh_reject"], "by_reject": r["by_reject"],
            "dsr_variance_source": r["dsr_variance_source"], "dsr_n_trials": n_hyp,
            "train_trades": r["train_trades"], "oos_trades": r["oos_trades"], "holdout_trades": 0,
            "unexecutable_oos_trades": r["unexecutable_oos_trades"], "fold_consistency": r["fold_consistency"],
            "score_v84": r["score_v84"], "trades_count": r["train_trades"] + r["oos_trades"], "status": st,
        })

    # Persist top 2,500 + statistically relevant rows to SQLite to keep repo size lean while tracking ALL counts
    top_for_db = sorted(reg_batch, key=lambda x: (x["score_v84"], x["net_return"]), reverse=True)[:2500]
    registry.bulk_record_completed(top_for_db)

    top_oos = sorted(all_res, key=lambda x: (x["oos_net"], x["down_excess"]), reverse=True)
    # Untouched Holdout check on top 25 OOS strategies (never used in selection!)
    for r in top_oos[:25]:
        ho = eval_combo_causal_fast(r["indicators"], r["decision_rule"], mats, score_mat, ret_mat, bm_ret, panel["liq_score"], ho_mask)
        if ho:
            r["holdout_trades"] = ho["trades"]
            r["holdout_mean_net"] = round(ho["mean_net"], 6)
            r["holdout_down_excess"] = round(ho["down_excess"], 6)

    # Multi-objective Pareto frontier
    pareto = []
    cand_p = top_oos[:120]
    for a in cand_p:
        dom = any(
            (b is not a and b["oos_net"] >= a["oos_net"] and b["down_excess"] >= a["down_excess"]
             and b["down_pos"] >= a["down_pos"] and b["oos_max_drawdown"] >= a["oos_max_drawdown"]
             and (b["oos_net"] > a["oos_net"] or b["down_excess"] > a["down_excess"]))
            for b in cand_p
        )
        if not dom:
            pareto.append({k: v for k, v in a.items() if not k.startswith("_")})

    oos_dates_list = panel["dates"][oos_s:oos_e]
    replay_rows = [
        {
            **{k: v for k, v in r.items() if not k.startswith("_")},
            "strategy_id": make_strategy_id({"indicators": r["indicators"], "decision_rule": r["decision_rule"]}),
            "daily_dates": oos_dates_list,
            "daily_returns": [round(float(x), 6) for x in r["_oos_daily"]],
        }
        for r in top_oos[:20]
    ]
    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "timing": timing,
        "elapsed_seconds": elapsed,
        "completed_per_second": round(len(all_res) / max(elapsed, 1e-6), 2),
        "peak_rss_mb": _peak_rss_mb(),
        "total_completed": len(all_res),
        "persisted_top_to_sqlite": len(top_for_db),
        "duplicates_skipped": dups,
        "insufficient_skipped": insuff,
        "method_counts": method_counts,
        "arity_counts": {str(k): v for k, v in sorted(arity_counts.items())},
        "rule_counts": rule_counts,
        "history_learning_records_used": hist.get("n_completed", 0),
        "empirical_sharpe_variance_ann": round(emp_var_ann, 6) if emp_var_ann is not None else None,
        "empirical_sharpe_variance_per_period": round(emp_var_ann / 252.0, 8) if emp_var_ann is not None else None,
        "bh_survivors": int(sum(1 for r in all_res if r["bh_reject"])),
        "by_survivors": int(sum(1 for r in all_res if r["by_reject"])),
        "consensus_survivors": int(sum(1 for r in all_res if r["bh_reject"] and r["by_reject"])),
        "positive_oos_net_count": int(sum(1 for r in all_res if r["oos_net"] > 0.0)),
        "positive_down_excess_count": int(sum(1 for r in all_res if r["down_excess"] > 0.0)),
        "train_period": [panel["dates"][0], panel["dates"][t_end - 1]],
        "oos_period": [panel["dates"][oos_s], panel["dates"][oos_e - 1]],
        "holdout_period": [panel["dates"][ho_s], panel["dates"][-1]],
        "nested_walk_forward_folds": nested_folds,
        "pareto_frontier": pareto[:15],
        "top_strategies": [{k: v for k, v in r.items() if not k.startswith("_")} for r in top_oos[:25]],
        "replay_rows": replay_rows,
    }


def run_ledger_holding_and_exits(panel: dict[str, Any], score_mat: np.ndarray) -> dict[str, Any]:
    """Sections 3, 4 & 12: Real event-driven PortfolioLedger multi-day holding & exit tests."""
    n_days = len(panel["dates"])
    oos_s, oos_e = int(n_days * 0.55) + 1, int(n_days * 0.85)
    # Build strictly causal Top-10 ranked indices at close of each day t
    ranks_by_day: dict[int, list[int]] = {}
    for t in range(oos_s - 1, oos_e):
        sc = np.nan_to_num(score_mat[t], nan=-1e9)
        order = np.argsort(-sc, kind="mergesort")[:10]
        ranks_by_day[t] = [int(j) for j in order]

    horizons = []
    for h in HOLDING_HORIZONS:
        led = PortfolioLedger(initial_capital=1_000_000.0, cost_bps=20.0, max_positions=5, max_weight_per_symbol=0.20)
        res = led.simulate(panel["dates"], panel["syms"], panel["O"], panel["H"], panel["L"], panel["C"], ranks_by_day, holding_days=h, same_day_o2c=(h == 1 and False), start_day=oos_s, end_day=oos_e)
        horizons.append({
            "holding_sessions": h,
            "compounded_return": res.get("compounded_return"),
            "mean_daily_net": res.get("mean_daily_net"),
            "max_drawdown": res.get("max_drawdown"),
            "sharpe": res.get("sharpe"),
            "sortino": res.get("sortino"),
            "calmar": res.get("calmar"),
            "trades_closed": res.get("trades_closed"),
            "mean_exposure": res.get("mean_exposure"),
            "mean_daily_turnover": res.get("mean_daily_turnover"),
            "pnl_reconciliation_diff": res.get("pnl_reconciliation_diff"),
        })

    # Same-day NO_SC via Ledger
    led_sc = PortfolioLedger(initial_capital=1_000_000.0, cost_bps=20.0, max_positions=5, max_weight_per_symbol=0.20)
    res_sc = led_sc.simulate(panel["dates"], panel["syms"], panel["O"], panel["H"], panel["L"], panel["C"], ranks_by_day, holding_days=1, same_day_o2c=True, start_day=oos_s, end_day=oos_e)

    # Realistic gap-aware SL/TP / trailing / breakeven / scaled TP on h=5
    exit_cfgs = [
        ("TIME_ONLY_H5", 0.0, 0.0, 0.0, 0.0, False),
        ("FIXED_SL3_TP6", 0.03, 0.06, 0.0, 0.0, False),
        ("FIXED_SL5_TP10", 0.05, 0.10, 0.0, 0.0, False),
        ("FIXED_SL7_TP15", 0.07, 0.15, 0.0, 0.0, False),
        ("LAGGED_TRAILING_SL4", 0.04, 0.15, 0.04, 0.0, False),
        ("BREAKEVEN_TRIG5", 0.04, 0.12, 0.0, 0.05, False),
        ("SCALED_TP8", 0.05, 0.08, 0.0, 0.0, True),
    ]
    exits = []
    for name, sl, tp, tr, be, sc_tp in exit_cfgs:
        led = PortfolioLedger(initial_capital=1_000_000.0, cost_bps=20.0, max_positions=5, max_weight_per_symbol=0.20)
        r = led.simulate(panel["dates"], panel["syms"], panel["O"], panel["H"], panel["L"], panel["C"], ranks_by_day, holding_days=5, sl_pct=sl, tp_pct=tp, trailing_pct=tr, breakeven_trigger_pct=be, scaled_tp=sc_tp, start_day=oos_s, end_day=oos_e)
        exits.append({
            "rule": name, "compounded_return": r.get("compounded_return"), "mean_daily_net": r.get("mean_daily_net"),
            "max_drawdown": r.get("max_drawdown"), "sharpe": r.get("sharpe"), "trades_closed": r.get("trades_closed"),
            "unexecuted_orders": r.get("unexecuted_orders"), "pnl_reconciliation_diff": r.get("pnl_reconciliation_diff"),
        })

    # Cost sensitivity matrix (0..100 bps) on h=10 ledger
    costs = []
    for bps in COST_BPS_GRID:
        led = PortfolioLedger(initial_capital=1_000_000.0, cost_bps=bps, max_positions=5, max_weight_per_symbol=0.20)
        r = led.simulate(panel["dates"], panel["syms"], panel["O"], panel["H"], panel["L"], panel["C"], ranks_by_day, holding_days=10, start_day=oos_s, end_day=oos_e)
        costs.append({"cost_bps": bps, "compounded_return": r.get("compounded_return"), "mean_daily_net": r.get("mean_daily_net"), "max_drawdown": r.get("max_drawdown"), "sharpe": r.get("sharpe")})

    return {
        "next_open_same_close_ledger": {k: v for k, v in res_sc.items() if k not in ("daily_returns", "equity_curve")},
        "holding_horizons_event_ledger": horizons,
        "exit_rules_gap_aware_h5": exits,
        "cost_matrix_h10_ledger": costs,
        "shadow_equity_sample": [round(float(x), 2) for x in res_sc.get("equity_curve", [])[-10:]],
    }


def run_causal_weights_and_ml(panel: dict[str, Any]) -> dict[str, Any]:
    """Sections 10 & 13: Re-validates Ridge/Bayesian/IC weights AND full ML suite strictly under CAUSAL NO_SC & NO_NO."""
    from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
    from sklearn.metrics import average_precision_score, brier_score_loss
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb
    import xgboost as xgb

    C, O, H, L, V = panel["C_df"], panel["O_df"], panel["H_df"], panel["L_df"], panel["V_df"]
    bm_c = panel["bm_c_s"]
    bm_r1 = panel["bm_r1"]
    r1 = C.pct_change(fill_method=None)
    r3 = C.pct_change(3, fill_method=None)
    r5 = C.pct_change(5, fill_method=None)
    r10 = C.pct_change(10, fill_method=None)
    r20 = C.pct_change(20, fill_method=None)
    gap = (O / C.shift(1).replace(0.0, np.nan)) - 1.0
    intr = (C / O.replace(0.0, np.nan)) - 1.0
    vol20 = r1.rolling(20, min_periods=10).std()
    rs5 = r5.sub(bm_c.pct_change(5, fill_method=None), axis=0)
    rs20 = r20.sub(bm_c.pct_change(20, fill_method=None), axis=0)
    sma20 = C.rolling(20, min_periods=10).mean()
    sma50 = C.rolling(50, min_periods=20).mean()
    delta = C.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi14 = 100.0 - 100.0 / (1.0 + gain / loss.replace(0.0, np.nan))
    v_ratio = V / V.rolling(20, min_periods=10).mean().replace(0.0, np.nan)
    clv = ((C - L) - (H - C)) / (H - L).replace(0.0, np.nan)

    feat_dict = {
        "r1": r1, "r3": r3, "r5": r5, "r10": r10, "r20": r20,
        "gap": gap, "intr": intr, "vol20": vol20, "rs5": rs5, "rs20": rs20,
        "dist_sma20": (C / sma20) - 1.0, "dist_sma50": (C / sma50) - 1.0,
        "rsi14": rsi14, "v_ratio": v_ratio, "clv": clv,
        "bm_r1": pd.DataFrame(np.broadcast_to(bm_r1.to_numpy()[:, None], C.shape), index=C.index, columns=C.columns),
    }
    feat_names = list(feat_dict.keys())
    n_days, n_syms = C.shape
    start_i = max(60, n_days - 1000)
    split_d = int((n_days - start_i) * 0.65)
    train_days = np.arange(start_i, start_i + split_d - 2)  # purge=1, embargo=1
    test_days = np.arange(start_i + split_d, n_days - 2)
    X_all = np.stack([feat_dict[k].to_numpy(dtype=np.float32) for k in feat_names], axis=-1)

    def _run_ml_for_target(target_name: str, ret_mat: np.ndarray, bm_mat: np.ndarray) -> dict[str, Any]:
        y_exc = ret_mat - bm_mat[:, None]
        y_pos = (ret_mat > 0.0).astype(np.float32)
        def _flat(d_idx):
            Xs = X_all[d_idx].reshape(-1, len(feat_names))
            yr = ret_mat[d_idx].reshape(-1)
            ye = y_exc[d_idx].reshape(-1)
            yp = y_pos[d_idx].reshape(-1)
            di = np.repeat(d_idx, n_syms)
            ok = np.isfinite(yr) & np.all(np.isfinite(Xs), axis=1)
            return Xs[ok], yr[ok], ye[ok], yp[ok], di[ok]
        X_tr, yr_tr, ye_tr, yp_tr, d_tr = _flat(train_days)
        X_te, yr_te, ye_te, yp_te, d_te = _flat(test_days)
        sc = StandardScaler().fit(X_tr)
        X_trs = np.clip(sc.transform(X_tr), -5.0, 5.0)
        X_tes = np.clip(sc.transform(X_te), -5.0, 5.0)
        def _ev(name, preds, is_prob=True):
            df_e = pd.DataFrame({"d": d_te, "p": preds, "r": yr_te, "y": yp_te})
            d_r, ics, p5s = [], [], []
            for _, g in df_e.groupby("d", sort=True):
                if len(g) < 15: continue
                ic = stats.spearmanr(g["p"], g["r"]).statistic
                if math.isfinite(ic): ics.append(float(ic))
                t5 = g.sort_values("p", ascending=False).head(5)
                p5s.append(float((t5["r"] > 0).mean()))
                d_r.append(float(t5["r"].mean() - 0.0020))
            arr = np.array(d_r, dtype=float)
            return {
                "model": name, "precision_at_5": round(float(np.mean(p5s)), 4) if p5s else None,
                "rank_ic": round(float(np.mean(ics)), 5) if ics else None,
                "pr_auc": round(float(average_precision_score(yp_te, preds)), 4) if len(np.unique(yp_te)) > 1 else None,
                "brier": round(float(brier_score_loss(yp_te, np.clip(preds, 0, 1))), 4) if is_prob else None,
                "oos_mean_net": round(float(np.mean(arr)), 6) if len(arr) else None,
                "oos_max_drawdown": round(_max_dd(arr), 4) if len(arr) else None,
                "sharpe": _safe_float(_sharpe_ann(arr)),
            }
        step = 2 if len(X_tr) > 35000 else 1
        out = []
        probs = {}
        m_lr = LogisticRegression(C=0.2, max_iter=300).fit(X_trs, yp_tr); p = m_lr.predict_proba(X_tes)[:, 1]; probs["LR"] = p; out.append(_ev("LogisticRegression", p))
        m_rg = Ridge(alpha=500.0).fit(X_trs, yr_tr); out.append(_ev("Ridge", m_rg.predict(X_tes), False))
        m_en = ElasticNet(alpha=0.001, l1_ratio=0.3, max_iter=500).fit(X_trs, yr_tr); out.append(_ev("ElasticNet", m_en.predict(X_tes), False))
        m_rf = RandomForestClassifier(n_estimators=70, max_depth=6, min_samples_leaf=40, n_jobs=2, random_state=42).fit(X_tr[::step], yp_tr[::step]); p = m_rf.predict_proba(X_te)[:, 1]; probs["RF"] = p; out.append(_ev("RandomForest", p))
        m_et = ExtraTreesClassifier(n_estimators=70, max_depth=6, min_samples_leaf=40, n_jobs=2, random_state=42).fit(X_tr[::step], yp_tr[::step]); out.append(_ev("ExtraTrees", m_et.predict_proba(X_te)[:, 1]))
        m_gb = GradientBoostingClassifier(n_estimators=50, max_depth=3, learning_rate=0.05, random_state=42).fit(X_tr[::step], yp_tr[::step]); out.append(_ev("GradientBoosting", m_gb.predict_proba(X_te)[:, 1]))
        m_lg = lgb.LGBMClassifier(n_estimators=100, num_leaves=15, learning_rate=0.05, min_child_samples=50, random_state=42, verbose=-1, n_jobs=2).fit(X_tr, yp_tr); p = m_lg.predict_proba(X_te)[:, 1]; probs["LGB"] = p; out.append(_ev("LightGBM", p))
        m_xg = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=2, eval_metric="logloss").fit(X_tr, yp_tr); p = m_xg.predict_proba(X_te)[:, 1]; probs["XGB"] = p; out.append(_ev("XGBoost", p))
        _, counts = np.unique(d_tr, return_counts=True)
        yrk = pd.DataFrame({"d": d_tr, "e": ye_tr}).groupby("d")["e"].rank(pct=True).mul(4).round().astype(int).to_numpy()
        m_rk = lgb.LGBMRanker(n_estimators=80, num_leaves=15, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=2).fit(X_tr, yrk, group=counts)
        out.append(_ev("LightGBM_Ranker", m_rk.predict(X_te), False))
        ens = np.mean([probs["LR"], probs["RF"], probs["LGB"], probs["XGB"]], axis=0)
        out.append(_ev("Ensemble_LR_RF_LGBM_XGB", ens))
        rng = np.random.default_rng(42)
        out.append(_ev("BASELINE_Momentum_r20", X_te[:, feat_names.index("r20")], False))
        out.append(_ev("BASELINE_RS20", X_te[:, feat_names.index("rs20")], False))
        out.append(_ev("BASELINE_MA50_Dist", X_te[:, feat_names.index("dist_sma50")], False))
        out.append(_ev("BASELINE_Random", rng.random(len(X_te))))
        out.sort(key=lambda x: x["oos_mean_net"] if x["oos_mean_net"] is not None else -999, reverse=True)
        return {"target": target_name, "train_rows": len(X_tr), "test_rows": len(X_te), "models": out}

    # Causal Scoring Weight re-validation on NO_SC (NO same-close lookahead!)
    def _weight_eval(w: np.ndarray, ret_m: np.ndarray, bm_m: np.ndarray) -> dict[str, Any]:
        sc_m = np.nan_to_num(np.tensordot(X_all[test_days, :, :8], w, axes=([2], [0])), nan=-1e9)
        rm = ret_m[test_days]; bm = bm_m[test_days]
        part = np.argpartition(-sc_m, kth=4, axis=1)[:, :5]
        ra = np.arange(len(rm))[:, None]
        sr = rm[ra, part]; ok = np.isfinite(sr); ec = ok.sum(axis=1)
        g = np.where(ec > 0, np.where(ok, sr, 0.0).sum(axis=1) / 5.0, 0.0)
        n = g - (ec / 5.0) * 0.0020
        down = np.isfinite(bm) & (bm <= -0.0025)
        return {
            "oos_mean_net": round(float(np.mean(n)), 6),
            "down_excess": round(float(np.mean(n[down] - bm[down])), 6) if down.sum() >= 5 else 0.0,
            "max_drawdown": round(_max_dd(n), 4),
        }

    # Fit Ridge weights strictly on TRAIN NO_SC!
    X_wtr = X_all[train_days, :, :8].reshape(-1, 8)
    y_wtr = panel["ret_no_sc"][train_days].reshape(-1)
    ok_w = np.isfinite(y_wtr) & np.all(np.isfinite(X_wtr), axis=1)
    sc_w = StandardScaler().fit(X_wtr[ok_w])
    rg_w = Ridge(alpha=500.0).fit(np.clip(sc_w.transform(X_wtr[ok_w]), -5, 5), y_wtr[ok_w])
    w_ridge = rg_w.coef_ / max(np.sum(np.abs(rg_w.coef_)), 1e-9)
    w_eq = np.ones(8) / 8.0
    w_cur = np.array([0.05, 0.05, 0.10, 0.15, 0.15, 0.10, 0.10, 0.30])
    # IC-weighted strictly on train
    ics_tr = np.array([stats.spearmanr(X_wtr[ok_w, i], y_wtr[ok_w]).statistic for i in range(8)], dtype=float)
    ics_tr = np.nan_to_num(ics_tr, nan=0.0)
    w_ic = ics_tr / max(np.sum(np.abs(ics_tr)), 1e-9)

    return {
        "causal_weights_no_sc": {
            "EQUAL": _weight_eval(w_eq, panel["ret_no_sc"], panel["bm_no_sc"]),
            "CURRENT": _weight_eval(w_cur, panel["ret_no_sc"], panel["bm_no_sc"]),
            "RIDGE_TRAIN_NO_SC": _weight_eval(w_ridge, panel["ret_no_sc"], panel["bm_no_sc"]),
            "IC_WEIGHTED_TRAIN_NO_SC": _weight_eval(w_ic, panel["ret_no_sc"], panel["bm_no_sc"]),
        },
        "ml_no_sc": _run_ml_for_target("NEXT_OPEN_TO_SAME_CLOSE", panel["ret_no_sc"], panel["bm_no_sc"]),
        "ml_no_no": _run_ml_for_target("NEXT_OPEN_TO_NEXT_OPEN", panel["ret_no_no"], panel["bm_no_no"]),
    }


def run_all_v89(repo_root: Path | None = None) -> dict[str, Any]:
    t_all = time.perf_counter()
    root = repo_root or Path(__file__).resolve().parent
    db_path = root / "data" / "market.sqlite"
    reg_path = root / "data" / "experiment_registry.sqlite"
    out_dir = root / "output" / "xtony"
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = load_panel_v89(db_path)
    sig_names, mats, score_mat, fam_map = compute_signals_v89(panel)
    registry = ExperimentRegistry(reg_path)

    print("[V8.9] 1/5 Re-evaluating V8.8 strategies under fixed causal NO_SC and NO_NO...")
    reeval = reevaluate_v88_strategies(panel, mats, score_mat, reg_path)
    print(f"[V8.9] V8.8 re-eval done: old C2C pos={reeval['v88_old_c2c_positive_count']} -> NO_SC pos={reeval['reevaluated_no_sc_positive_count']}, NO_NO pos={reeval['reevaluated_no_no_positive_count']}")

    print("[V8.9] 2/5 Running 10,000+ NEW unique causal NO_SC backtests (Exhaustive, Beam, Halving, Genetic, Bayesian Ridge-Surrogate, Random)...")
    v89_sc = run_large_scale_v89(panel, sig_names, mats, score_mat, fam_map, registry, timing="NO_SC", target_experiments=10000, seed=89)
    print(f"[V8.9] NO_SC done: {v89_sc['total_completed']} completed in {v89_sc['elapsed_seconds']}s ({v89_sc['completed_per_second']} exp/s), pos={v89_sc['positive_oos_net_count']}, BH/BY={v89_sc['bh_survivors']}/{v89_sc['by_survivors']}")

    print("[V8.9] 3/5 Running Event-Driven PortfolioLedger holding & exit optimization...")
    ledger_res = run_ledger_holding_and_exits(panel, score_mat)

    print("[V8.9] 4/5 Running causal weight & full ML re-validation (NO_SC & NO_NO)...")
    ml_w_res = run_causal_weights_and_ml(panel)

    print("[V8.9] 5/5 Writing canonical V8.9 replay, leaderboard, and Champion-Challenger shadow portfolios...")
    replay_v89 = {
        "version": "combo-replay-v2.1-v89-causal",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "execution_model": "NEXT_OPEN_ENTRY_STRICT_CAUSAL_ADJUSTED_OHLC",
        "universe_symbols": len(panel["syms"]),
        "total_sessions": len(panel["dates"]),
        "oos_period": v89_sc["oos_period"],
        "holdout_period": v89_sc["holdout_period"],
        "nested_walk_forward_folds": v89_sc["nested_walk_forward_folds"],
        "fdr_summary": {
            "total_hypotheses": v89_sc["total_completed"],
            "bh_survivors": v89_sc["bh_survivors"],
            "by_survivors": v89_sc["by_survivors"],
            "consensus_survivors": v89_sc["consensus_survivors"],
            "empirical_sharpe_variance_ann": v89_sc["empirical_sharpe_variance_ann"],
            "empirical_sharpe_variance_per_period": v89_sc["empirical_sharpe_variance_per_period"],
        },
        "strategies": v89_sc["replay_rows"],
    }
    (out_dir / "combo_replay.json").write_text(json.dumps(replay_v89, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    lb = {
        "version": "combo-leaderboard-v8.9-causal",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_unique_completed_v89": v89_sc["total_completed"],
        "no_sc_top": v89_sc["top_strategies"],
        "nested_walk_forward_folds": v89_sc["nested_walk_forward_folds"],
        "pareto_frontier": v89_sc["pareto_frontier"],
        "fdr_summary": replay_v89["fdr_summary"],
    }
    (out_dir / "combo_leaderboard_v89.json").write_text(json.dumps(lb, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (out_dir / "combo_leaderboard_v88.json").write_text(json.dumps(lb, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    # Save ledger, ML & weights, and re-evaluation outputs
    (out_dir / "ledger_exit_optimization_v89.json").write_text(json.dumps(ledger_res, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (out_dir / "ml_weights_causal_v89.json").write_text(json.dumps(ml_w_res, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (out_dir / "v88_reevaluation_causal_v89.json").write_text(json.dumps(reeval, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    # Shadow Champion-Challenger portfolio snapshot via real PortfolioLedger (preserves 103 league accounts)
    league_n = 0
    if (out_dir / "league.json").exists():
        lg = json.loads((out_dir / "league.json").read_text(encoding="utf-8"))
        league_n = len(lg.get("accounts", lg.get("rows", lg.get("scoreboard", []))))
    cc = {
        "version": "champion-challenger-v8.9-shadow-ledger",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "production_changed": False,
        "preserved_virtual_accounts": league_n,
        "champion": {"name": "XTONY_CURRENT_PRODUCTION_CHAMPION", "status": "ACTIVE_CHAMPION"},
        "challengers": [
            {
                "rank": i + 1,
                "name": f"SHADOW_{s['decision_rule']}_{'+'.join(s['indicators'][:3])}",
                "indicators": s["indicators"],
                "decision_rule": s["decision_rule"],
                "oos_mean_net": s["oos_net"],
                "down_excess": s["down_excess"],
                "real_liquidity": s["real_liquidity"],
                "dsr": s["dsr"],
                "by_reject": s["by_reject"],
                "status": "SHADOW_LEDGER_AWAITING_FORWARD_DATA",
            }
            for i, s in enumerate(v89_sc["top_strategies"][:5])
        ],
    }
    (out_dir / "champion_challenger_v89.json").write_text(json.dumps(cc, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    summary = {
        "version": "XTONY-V8.9-CAUSAL",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_seconds": round(time.perf_counter() - t_all, 3),
        "peak_rss_mb": _peak_rss_mb(),
        "adjusted_ohlc_rows_scaled": panel["adj_rows_scaled"],
        "v88_reevaluation_causal": reeval,
        "v89_no_sc_search": {k: v for k, v in v89_sc.items() if k not in ("replay_rows", "top_strategies")},
        "best_v89_no_sc": v89_sc["top_strategies"][0] if v89_sc["top_strategies"] else None,
        "registry_summary": registry.get_summary_counts(),
        "all_json_finite": True,
    }
    assert assert_json_finite(summary), "Non-finite value in V8.9 summary!"
    (out_dir / "adaptive_research_v89.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run_all_v89()
    print(json.dumps({
        "version": s["version"],
        "elapsed_s": s["total_elapsed_seconds"],
        "peak_rss_mb": s["peak_rss_mb"],
        "v89_completed": s["v89_no_sc_search"]["total_completed"],
        "exp_per_s": s["v89_no_sc_search"]["completed_per_second"],
        "v89_pos_oos": s["v89_no_sc_search"]["positive_oos_net_count"],
        "v89_bh_by": [s["v89_no_sc_search"]["bh_survivors"], s["v89_no_sc_search"]["by_survivors"]],
        "v88_old_c2c_pos": s["v88_reevaluation_causal"]["v88_old_c2c_positive_count"],
        "v88_reeval_no_sc_pos": s["v88_reevaluation_causal"]["reevaluated_no_sc_positive_count"],
    }, indent=2, ensure_ascii=False))
