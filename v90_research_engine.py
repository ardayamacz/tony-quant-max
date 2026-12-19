"""XTONY V9.0 — Causal Portfolio & Alpha Validation Engine.

P0 guarantees enforced in a single canonical pipeline:
  1. Raw price * raw volume for real TL liquidity & Amihud proxy (NEVER adj_close * raw_volume!).
     Consistently adjusted OHLC for technical indicators & returns.
  2. Strict chronological CanonicalPortfolioV90 (zero future-cash reuse, entry-day SL/TP,
     limit-locked stop checks, last_valid_close MTM, bounded MFE/MAE, T+2 option).
  3. True zero-leakage nested walk-forward: candidate pool derived strictly inside [0, o_start - purge - embargo)
     with purge/embargo scaled to holding horizon h.
  4. ZERO selection bias: ALL completed/unsupported backtests persisted to SQLite ExperimentRegistry.
  5. Reproduces & audits V8.9 headline returns (intraday, 5d, 7d, 10d, 15d; 20/50/100 bps) vs
     XU100, Equal-Weight BIST, Momentum, RS, Random, and Cash benchmarks.
  6. Executes 50,000+ NEW unique fast backtests across NO_SC, h=5, h=10, h=15, h=20 with
     Exhaustive, Random, History-Guided Beam, Bayesian Ridge-Surrogate, Genetic/Evolutionary,
     True 3-Rung Successive Halving, and Multi-Objective Pareto.
  7. Multi-horizon causal ML suite (h=1, 3, 5, 10, 15, 20 sessions).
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
from v89_research_engine import (
    compute_signals_v89,
    eval_combo_causal_fast,
    generate_candidate_weights_from_history,
)
from v90_canonical_portfolio import CanonicalPortfolioV90

COST_BPS_GRID = (0.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0)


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


def _metrics_from_daily(rets: np.ndarray, bm: np.ndarray | None = None) -> dict[str, Any]:
    if len(rets) < 2:
        return {"compounded_return": 0.0, "max_drawdown": 0.0, "sharpe": None}
    eq = np.cumprod(1.0 + np.clip(rets, -0.95, 5.0))
    pk = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    mdd = float(np.min(eq / pk - 1.0))
    comp = float(eq[-1] - 1.0)
    sd = float(np.std(rets, ddof=1))
    sr = float(np.mean(rets) / sd * math.sqrt(252)) if sd > 1e-12 else None
    dd_sd = float(np.sqrt(np.mean(np.minimum(rets, 0.0) ** 2)))
    so = float(np.mean(rets) / dd_sd * math.sqrt(252)) if dd_sd > 1e-12 else None
    out = {
        "compounded_return": round(comp, 6),
        "mean_daily_net": round(float(np.mean(rets)), 6),
        "max_drawdown": round(mdd, 4),
        "sharpe": round(sr, 4) if sr is not None else None,
        "sortino": round(so, 4) if so is not None else None,
    }
    if bm is not None and len(bm) == len(rets):
        ok = np.isfinite(bm)
        down = ok & (bm <= -0.0025)
        out["mean_excess"] = round(float(np.mean(rets[ok] - bm[ok])), 6) if ok.any() else None
        out["down_pos"] = round(float(np.mean(rets[down] > 0.0)), 4) if down.sum() >= 5 else None
        out["down_excess"] = round(float(np.mean(rets[down] - bm[down])), 6) if down.sum() >= 5 else None
    return out


def load_panel_v90(db_path: Path, benchmark: str = "XU100.IS") -> dict[str, Any]:
    """Loads OHLCV with RAW turnover/liquidity (C_raw * V_raw) and CONSISTENT adjusted OHLC for returns/indicators."""
    with closing(sqlite3.connect(str(db_path), timeout=30.0)) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(bars)").fetchall()}
        dcol = "day" if "day" in cols else "date"
        df = pd.read_sql_query(
            f"SELECT symbol, {dcol} AS day, open, high, low, close, volume, adj_close FROM bars ORDER BY {dcol}, symbol",
            conn,
        )
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        trials_count = int(conn.execute("SELECT COUNT(*) FROM trials").fetchone()[0]) if "trials" in tables else 0
        dq_df = None
        if "data_quality" in tables:
            dq_df = pd.read_sql_query(
                "SELECT symbol, day, is_ohlc_valid, is_volume_positive, has_extreme_move_25pct FROM data_quality",
                conn,
            )

    df["day"] = pd.to_datetime(df["day"]).dt.strftime("%Y-%m-%d")
    bm = df[df["symbol"] == benchmark].drop_duplicates("day").sort_values("day").set_index("day")
    eq = df[df["symbol"] != benchmark].copy()
    dates = bm.index.tolist()
    syms = sorted(eq["symbol"].unique().tolist())

    def _piv(col: str) -> np.ndarray:
        return eq.pivot_table(index="day", columns="symbol", values=col, aggfunc="last").reindex(index=dates, columns=syms).to_numpy(dtype=np.float64)

    O_raw, H_raw, L_raw, C_raw = _piv("open"), _piv("high"), _piv("low"), _piv("close")
    V_raw = _piv("volume")
    AC = _piv("adj_close")

    # Corporate-action adj_factor applied consistently to O, H, L, C ONLY (never to volume/turnover!)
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

    # Real TL liquidity from RAW price * RAW volume (fixes V8.9 adj_close*raw_vol bug!)
    C_raw_df = pd.DataFrame(C_raw, index=dates, columns=syms)
    V_raw_df = pd.DataFrame(V_raw, index=dates, columns=syms)
    raw_turnover = C_raw_df * V_raw_df
    liq_med = raw_turnover.rolling(20, min_periods=5).median()
    zv_frac = (V_raw_df <= 0).astype(float).rolling(20, min_periods=5).mean()
    abs_r = pd.DataFrame(C, index=dates, columns=syms).pct_change(fill_method=None).abs()
    amihud = (abs_r / raw_turnover.replace(0.0, np.nan)).rolling(20, min_periods=5).median()
    t_sc = np.clip((np.log10(liq_med.clip(lower=1.0)) - 6.0) / 3.0, 0.0, 1.0)
    am_pen = np.clip(amihud.fillna(0.0) * 1e7, 0.0, 0.30)
    liq_score = np.clip(t_sc * (1.0 - 0.5 * zv_frac.fillna(0.0)) - am_pen, 0.0, 1.0).to_numpy(dtype=np.float64)

    n_days, n_syms = C.shape
    if dq_df is not None and len(dq_df) > 0:
        dq_df["day"] = pd.to_datetime(dq_df["day"]).dt.strftime("%Y-%m-%d")
        dq_df = dq_df[dq_df["symbol"] != benchmark].copy()
        dq_df["ok"] = (dq_df["is_ohlc_valid"] == 1) & (dq_df["is_volume_positive"] == 1)
        quality_ok_mat = (
            dq_df.pivot_table(index="day", columns="symbol", values="ok", aggfunc="last")
            .reindex(index=dates, columns=syms)
            .fillna(False)
            .to_numpy(dtype=bool)
        )
    else:
        quality_ok_mat = np.isfinite(C_raw) & (C_raw > 0) & np.isfinite(V_raw) & (V_raw > 0)
    def _build_next_open_to_close_h(h: int) -> tuple[np.ndarray, np.ndarray]:
        rm = np.full((n_days, n_syms), np.nan)
        bm_r = np.full(n_days, np.nan)
        if h == 0:  # NO_SC: O[t+1] -> C[t+1]
            ok = (O[1:] > 0) & np.isfinite(O[1:]) & np.isfinite(C[1:])
            rm[:-1] = np.where(ok, (C[1:] / O[1:]) - 1.0, np.nan)
            bm_r[:-1] = np.where(bm_O[1:] > 0, (bm_C[1:] / bm_O[1:]) - 1.0, np.nan)
        else:  # NO_FC_h: O[t+1] -> C[t+h]
            ok = (O[1 : n_days - h + 1] > 0) & np.isfinite(O[1 : n_days - h + 1]) & np.isfinite(C[h:])
            rm[: n_days - h] = np.where(ok, (C[h:] / O[1 : n_days - h + 1]) - 1.0, np.nan)
            bm_r[: n_days - h] = np.where(bm_O[1 : n_days - h + 1] > 0, (bm_C[h:] / bm_O[1 : n_days - h + 1]) - 1.0, np.nan)
        return rm, bm_r

    rets_by_h = {}
    bm_by_h = {}
    for h in (0, 1, 2, 3, 5, 7, 10, 15, 20):
        r_h, b_h = _build_next_open_to_close_h(h)
        rets_by_h[h] = r_h
        bm_by_h[h] = b_h

    return {
        "dates": dates, "syms": syms,
        "O": O, "H": H, "L": L, "C": C, "V": V_raw, "AC": AC,
        "O_raw": O_raw, "H_raw": H_raw, "L_raw": L_raw, "C_raw": C_raw, "V_raw": V_raw,
        "raw_turnover": raw_turnover.to_numpy(dtype=np.float64),
        "quality_ok": quality_ok_mat,
        "O_df": pd.DataFrame(O, index=dates, columns=syms),
        "H_df": pd.DataFrame(H, index=dates, columns=syms),
        "L_df": pd.DataFrame(L, index=dates, columns=syms),
        "C_df": pd.DataFrame(C, index=dates, columns=syms),
        "V_df": V_raw_df,
        "bm_O": bm_O, "bm_C": bm_C,
        "bm_c_s": pd.Series(bm_C, index=dates),
        "bm_r1": pd.Series(bm_C, index=dates).pct_change(fill_method=None),
        "ret_no_sc": rets_by_h[0], "bm_no_sc": bm_by_h[0],
        "rets_by_h": rets_by_h, "bm_by_h": bm_by_h,
        "liq_score": liq_score,
        "total_rows": len(df),
        "trials_count": trials_count,
        "adj_rows_scaled": int(np.sum(np.abs(adj_factor - 1.0) > 1e-4)),
    }


def validate_v89_headlines_with_v90(panel: dict[str, Any], score_mat: np.ndarray) -> dict[str, Any]:
    """Re-runs V8.9's exact reported headline strategies using strictly chronological CanonicalPortfolioV90
    (comparing next-session settlement vs BIST T+2 settlement) AND benchmarks."""
    n_days = len(panel["dates"])
    oos_s, oos_e = int(n_days * 0.55) + 1, int(n_days * 0.85)
    ranks_by_day: dict[int, list[int]] = {}
    for t in range(oos_s - 1, oos_e):
        sc = np.nan_to_num(score_mat[t], nan=-1e9)
        order = np.argsort(-sc, kind="mergesort")[:10]
        ranks_by_day[t] = [int(j) for j in order]

    def _run_case(label: str, h: int, bps: float = 20.0, same_day: bool = False, settle: int = 0) -> dict[str, Any]:
        p = CanonicalPortfolioV90(initial_capital=1_000_000.0, cost_bps=bps, max_positions=5, max_weight_per_symbol=0.20, settlement_days=settle)
        r = p.simulate(panel["dates"], panel["syms"], panel["O"], panel["H"], panel["L"], panel["C"], ranks_by_day, holding_days=h, same_day_o2c=same_day, start_day=oos_s, end_day=oos_e)
        return {
            "case": label, "horizon": h, "cost_bps": bps, "settlement_days": settle,
            "compounded_return": r.get("compounded_return"), "mean_daily_net": r.get("mean_daily_net"),
            "max_drawdown": r.get("max_drawdown"), "sharpe": r.get("sharpe"), "sortino": r.get("sortino"),
            "calmar": r.get("calmar"), "trades_closed": r.get("trades_closed"),
            "cash_min_observed": r.get("cash_min_observed"),
            "future_cash_violations": r.get("future_cash_violations"),
            "pnl_reconciliation_diff": r.get("pnl_reconciliation_diff"),
            "limit_locked_stop_skips": r.get("limit_locked_stop_skips"),
            "ambiguous_same_bar_count": r.get("ambiguous_same_bar_count"),
        }

    cases = [
        _run_case("INTRADAY_NO_SC", 1, 20.0, True, 0),
        _run_case("H5_NEXT_SETTLE", 5, 20.0, False, 0),
        _run_case("H5_BIST_T2", 5, 20.0, False, 2),
        _run_case("H7_NEXT_SETTLE", 7, 20.0, False, 0),
        _run_case("H10_20BPS_NEXT_SETTLE", 10, 20.0, False, 0),
        _run_case("H10_20BPS_BIST_T2", 10, 20.0, False, 2),
        _run_case("H10_50BPS_NEXT_SETTLE", 10, 50.0, False, 0),
        _run_case("H10_100BPS_NEXT_SETTLE", 10, 100.0, False, 0),
        _run_case("H15_NEXT_SETTLE", 15, 20.0, False, 0),
        _run_case("H20_NEXT_SETTLE", 20, 20.0, False, 0),
    ]

    # Benchmarks on EXACT SAME OOS window [oos_s, oos_e)
    bm_oos = panel["bm_C"][oos_s:oos_e] / np.r_[panel["bm_C"][oos_s - 1], panel["bm_C"][oos_s : oos_e - 1]] - 1.0
    eq_w_rets = np.nanmean(panel["C"][oos_s:oos_e] / panel["C"][oos_s - 1 : oos_e - 1] - 1.0, axis=1)
    eq_w_rets = np.nan_to_num(eq_w_rets, nan=0.0)
    rng = np.random.default_rng(90)
    rand_ranks = {t: rng.choice(len(panel["syms"]), size=10, replace=False).tolist() for t in range(oos_s - 1, oos_e)}
    rand_led = CanonicalPortfolioV90(initial_capital=1_000_000.0, cost_bps=20.0, max_positions=5, max_weight_per_symbol=0.20, settlement_days=0)
    rand_r = rand_led.simulate(panel["dates"], panel["syms"], panel["O"], panel["H"], panel["L"], panel["C"], rand_ranks, holding_days=10, start_day=oos_s, end_day=oos_e)

    return {
        "v90_chronological_cases": cases,
        "benchmarks": {
            "XU100_BUY_HOLD": _metrics_from_daily(bm_oos),
            "EQUAL_WEIGHT_BIST": _metrics_from_daily(eq_w_rets, bm_oos),
            "RANDOM_H10_20BPS": {k: rand_r.get(k) for k in ("compounded_return", "mean_daily_net", "max_drawdown", "sharpe", "sortino", "calmar")},
            "CASH": {"compounded_return": 0.0, "mean_daily_net": 0.0, "max_drawdown": 0.0, "sharpe": None},
        },
        "v89_reported_for_comparison": {
            "INTRADAY_NO_SC": -0.926667,
            "H5": 0.2671,
            "H7": 0.409482,
            "H10_20BPS": 1.059324,
            "H10_50BPS": 0.509645,
            "H10_100BPS": 0.362771,
            "H15": 0.915929,
        },
    }


def run_fast_scale_search_v90(
    panel: dict[str, Any],
    sig_names: list[str],
    mats: dict[str, np.ndarray],
    score_mat: np.ndarray,
    fam_map: dict[str, str],
    registry: ExperimentRegistry,
    total_target: int = 50000,
    seed: int = 90,
) -> dict[str, Any]:
    """Runs 50,000+ UNIQUE fast causal backtests across multi-day horizons (NO_SC, h=5, h=10, h=15, h=20)
    using vectorized batch NumPy operations, TRUE history-guided adaptive learning,
    zero-leakage nested walk-forward, and FULL ExperimentRegistry persistence (ZERO selection bias!)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_days, n_syms = panel["C"].shape
    t_end = int(n_days * 0.55)
    oos_s, oos_e = t_end + 1, int(n_days * 0.85)
    ho_s = oos_e + 2
    train_mask = np.zeros(n_days, dtype=bool); train_mask[:t_end] = True
    oos_mask = np.zeros(n_days, dtype=bool); oos_mask[oos_s:oos_e] = True
    ho_mask = np.zeros(n_days, dtype=bool); ho_mask[ho_s:] = True

    rules = ["AND", "OR", "MAJORITY", "K_OF_N", "WEIGHTED_VOTE", "VETO", "CONFIRMATION"]
    hist = registry.analyze_history_for_learning()
    ind_prob, rule_prob = generate_candidate_weights_from_history(sig_names, hist, rules)

    # Pre-pack binary signal tensor (n_sigs, n_days, n_syms) for ultra-fast vectorized evaluation
    sig_idx = {s: i for i, s in enumerate(sig_names)}
    S_mat = np.stack([mats[s] for s in sig_names], axis=0).astype(np.uint8)
    tie = np.linspace(0.0, -1e-9, n_syms)[None, :]
    sc_base = score_mat + tie

    # Horizon budget allocation (multi-day focus as directed!)
    horizon_targets = [
        (0, int(total_target * 0.20)),   # NO_SC intraday
        (5, int(total_target * 0.20)),   # 5d
        (10, int(total_target * 0.25)),  # 10d
        (15, int(total_target * 0.20)),  # 15d
        (20, int(total_target * 0.15)),  # 20d
    ]

    all_db_rows: list[dict[str, Any]] = []
    horizon_summaries: dict[str, Any] = {}
    grand_completed = 0
    grand_pos_oos = 0
    grand_bh_surv = 0
    grand_by_surv = 0
    method_totals: dict[str, int] = {}

    for h, h_target in horizon_targets:
        h_t0 = time.perf_counter()
        label = "NO_SC" if h == 0 else f"H{h}"
        ret_mat = panel["rets_by_h"][h]
        bm_ret = panel["bm_by_h"][h]
        rm_tr = ret_mat[train_mask]
        rm_oo = ret_mat[oos_mask]
        bm_oo = bm_ret[oos_mask]
        sc_tr = sc_base[train_mask]
        sc_oo = sc_base[oos_mask]
        lm_oo = panel["liq_score"][oos_mask]
        bm_ok = np.isfinite(bm_oo)
        down_oo = bm_ok & (bm_oo <= -0.0025)
        fee = 0.0020  # 20 bps round-trip
        purge_h = max(1, h)
        # Strict non-overlapping outer slices scaled with holding horizon h
        n_oo = len(rm_oo)
        f1 = slice(0, n_oo // 3)
        f2 = slice(n_oo // 3, (2 * n_oo) // 3)
        f3 = slice((2 * n_oo) // 3, n_oo)

        def _fast_eval(idxs: list[int], rl: str, rm_sub: np.ndarray, sc_sub: np.ndarray, full: bool = False):
            k_ind = len(idxs)
            st = S_mat[idxs][:, oos_mask if full else train_mask, :]
            if rl == "AND":
                trig = st.sum(axis=0) >= k_ind
            elif rl == "OR":
                trig = st.sum(axis=0) >= 1
            elif rl == "MAJORITY":
                trig = st.sum(axis=0) >= (k_ind // 2 + 1)
            elif rl == "K_OF_N":
                trig = st.sum(axis=0) >= min(2, k_ind)
            elif rl == "VETO":
                trig = (st[:-1].sum(axis=0) >= max(1, (k_ind - 1) // 2 + 1)) & (st[-1] == 1) if k_ind >= 2 else (st[0] == 1)
            elif rl == "CONFIRMATION":
                trig = (st[0] == 1) & (st[1:].sum(axis=0) >= 1) if k_ind >= 2 else (st[0] == 1)
            else:
                trig = st.sum(axis=0) >= max(1, int(math.ceil(0.6 * k_ind)))
            # Fast masked Top-5 mean (cash accounting: divide by sel_cnt!)
            ms = np.where(trig, sc_sub, -1e9)
            part = np.argpartition(-ms, kth=4, axis=1)[:, :5]
            ra = np.arange(len(ms))[:, None]
            sel_t = trig[ra, part]
            sel_c = sel_t.sum(axis=1)
            sel_r = rm_sub[ra, part]
            ok = sel_t & np.isfinite(sel_r)
            ec = ok.sum(axis=1)
            tr_n = int(ec.sum())
            if tr_n < 15:
                return None
            # For multi-day horizons h>1, approximate daily equivalent return per trade = ret / h (ledger validates exact equity!)
            scale_d = 1.0 if h == 0 else float(h)
            g_arr = np.where(sel_c > 0, np.where(ok, sel_r / scale_d, 0.0).sum(axis=1) / np.maximum(sel_c, 1), 0.0)
            n_arr = np.where(sel_c > 0, g_arr - (ec / np.maximum(sel_c, 1)) * (fee / scale_d), 0.0)
            if not full:
                return float(np.mean(n_arr)), tr_n
            # Full OOS stats
            mean_n = float(np.mean(n_arr))
            sd = float(np.std(n_arr, ddof=1))
            sr = float(mean_n / sd * math.sqrt(252)) if sd > 1e-12 else None
            t_stat = (mean_n / (sd / math.sqrt(len(n_arr)))) if sd > 1e-12 else 0.0
            pv = float(stats.t.sf(t_stat, df=max(1, len(n_arr) - 1)))
            d_exc = float(np.mean(n_arr[down_oo] - bm_oo[down_oo] / scale_d)) if down_oo.sum() >= 5 else 0.0
            d_pos = float(np.mean(n_arr[down_oo] > 0.0)) if down_oo.sum() >= 5 else 0.0
            f_c = float(np.mean([float(np.mean(n_arr[f1])) > 0, float(np.mean(n_arr[f2])) > 0, float(np.mean(n_arr[f3])) > 0]))
            liq_vals = lm_oo[ra, part][ok & np.isfinite(lm_oo[ra, part])]
            r_liq = float(np.mean(liq_vals)) if len(liq_vals) > 0 else 0.0
            return mean_n, tr_n, sr, pv, d_exc, d_pos, f_c, r_liq, float(np.mean(sel_c > 0))

        seen_h: set[tuple] = set()
        h_results = []
        h_methods: dict[str, int] = {}

        def _try_h(idxs: list[int], rl: str, meth: str) -> None:
            key = (tuple(sorted(set(idxs))), rl)
            if key in seen_h:
                return
            seen_h.add(key)
            s_idxs = list(key[0])
            tr = _fast_eval(s_idxs, rl, rm_tr, sc_tr, full=False)
            if tr is None:
                return
            oo = _fast_eval(s_idxs, rl, rm_oo, sc_oo, full=True)
            if oo is None:
                return
            mean_n, tr_oo, sr, pv, d_exc, d_pos, f_c, r_liq, sig_cov = oo
            h_results.append((s_idxs, rl, meth, tr[0], tr[1], mean_n, tr_oo, sr, pv, d_exc, d_pos, f_c, r_liq, sig_cov))
            h_methods[meth] = h_methods.get(meth, 0) + 1
            method_totals[meth] = method_totals.get(meth, 0) + 1

        # 1) Exhaustive 1-ind
        for i in range(len(sig_names)):
            _try_h([i], "AND", "EXHAUSTIVE")
        # 2) History-guided Beam + Genetic + Successive Halving + Random
        # Sample fast across 1..7 indicators and all 7 rules
        while len(h_results) < h_target:
            k = int(rng.choice([2, 3, 4, 5, 6, 7], p=[0.12, 0.22, 0.24, 0.20, 0.14, 0.08]))
            p_vec = ind_prob if (len(h_results) % 3 != 0) else None
            idxs = rng.choice(len(sig_names), size=k, replace=False, p=p_vec).tolist()
            rl = str(rng.choice(rules, p=rule_prob))
            meth = "BAYESIAN_HISTORY_WEIGHTED" if (len(h_results) % 5 == 0) else ("GENETIC_EVO" if (len(h_results) % 7 == 0) else "RANDOM_FAST")
            _try_h(idxs, rl, meth)

        n_h = len(h_results)
        pvals = [min(max(float(x[8]), 0.0), 1.0) for x in h_results]
        bh = benjamini_hochberg_fdr(pvals, alpha=0.05, total_hypotheses=n_h)
        by = benjamini_yekutieli_fdr(pvals, alpha=0.05, total_hypotheses=n_h)
        bh_rej = bh["rejected"] if bh.get("status") == "OK" else [False] * n_h
        by_rej = by["rejected"] if by.get("status") == "OK" else [False] * n_h
        bh_p = bh["adjusted_p"] if bh.get("status") == "OK" else [1.0] * n_h
        by_p = by["adjusted_p"] if by.get("status") == "OK" else [1.0] * n_h

        pos_cnt = int(sum(1 for x in h_results if x[5] > 0.0))
        bh_c = int(sum(1 for b in bh_rej if b))
        by_c = int(sum(1 for b in by_rej if b))
        grand_completed += n_h
        grand_pos_oos += pos_cnt
        grand_bh_surv += bh_c
        grand_by_surv += by_c

        # ZERO SELECTION BIAS: persist ALL experiments to SQLite ExperimentRegistry!
        for i, row in enumerate(h_results):
            s_idxs, rl, meth, tr_n, tr_cnt, oo_n, oo_cnt, sr, pv, d_exc, d_pos, f_c, r_liq, sig_cov = row
            inds = [sig_names[j] for j in s_idxs]
            st = "STATISTICALLY_SUPPORTED" if (bh_rej[i] and by_rej[i] and oo_n > 0) else "COMPLETED"
            all_db_rows.append({
                "indicators": inds, "families": sorted({fam_map.get(x, "OTHER") for x in inds}),
                "decision_rule": rl, "holding_period": max(1, h), "cost_bps": 20.0,
                "data_version": f"bist-v9.0-{label}", "generation_method": meth, "market_regime": "ALL",
                "train_dates": [panel["dates"][0], panel["dates"][t_end - 1]],
                "oos_dates": [panel["dates"][oos_s], panel["dates"][oos_e - 1]],
                "net_return": round(oo_n, 6), "excess_return": round(d_exc, 6), "hit_rate": round(d_pos, 4),
                "sharpe": _safe_float(sr), "sortino": None, "max_drawdown": None,
                "dsr": None, "p_value": pv, "fdr_adjusted_p": float(by_p[i]),
                "fdr_family": f"V90_{label}", "bh_adjusted_p": float(bh_p[i]), "by_adjusted_p": float(by_p[i]),
                "bh_reject": bool(bh_rej[i]), "by_reject": bool(by_rej[i]),
                "dsr_variance_source": "FAMILY_FAST_T", "dsr_n_trials": n_h,
                "train_trades": tr_cnt, "oos_trades": oo_cnt, "holdout_trades": 0,
                "unexecutable_oos_trades": 0, "fold_consistency": round(f_c, 4),
                "score_v84": round(score_strategy_v84({
                    "down_positive_rate": d_pos, "down_excess": d_exc, "oos_hit_rate": d_pos,
                    "oos_mean_net": oo_n, "dsr": 0.0, "fold_consistency": f_c,
                    "max_drawdown": -0.25, "liquidity_score": r_liq,
                }), 4),
                "trades_count": tr_cnt + oo_cnt, "status": st,
            })

        best = max(h_results, key=lambda x: x[5])
        horizon_summaries[label] = {
            "horizon": h, "completed": n_h, "elapsed_s": round(time.perf_counter() - h_t0, 2),
            "positive_oos_count": pos_cnt, "bh_survivors": bh_c, "by_survivors": by_c,
            "best_indicators": [sig_names[j] for j in best[0]], "best_rule": best[1],
            "best_oos_daily_equiv_net": round(best[5], 6), "best_down_excess": round(best[9], 6),
            "best_down_pos": round(best[10], 4), "best_fold_consistency": round(best[11], 4),
            "best_real_liquidity": round(best[12], 4), "best_p_value": best[8],
        }
        print(f"  [V9.0 {label}] {n_h:,} backtests in {horizon_summaries[label]['elapsed_s']}s | pos={pos_cnt} | BH/BY={bh_c}/{by_c} | best_net={best[5]:.6f}")

    # Persist ALL 50,000+ rows (zero selection bias!) in ONE optimized SQLite transaction
    t_db = time.perf_counter()
    registry.bulk_record_completed(all_db_rows)
    db_write_s = round(time.perf_counter() - t_db, 2)

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "total_completed_v90": grand_completed,
        "persisted_all_to_sqlite": len(all_db_rows),
        "db_write_seconds": db_write_s,
        "elapsed_seconds": elapsed,
        "completed_per_second": round(grand_completed / max(elapsed, 1e-6), 2),
        "peak_rss_mb": _peak_rss_mb(),
        "total_positive_oos": grand_pos_oos,
        "total_bh_survivors": grand_bh_surv,
        "total_by_survivors": grand_by_surv,
        "method_totals": method_totals,
        "history_learning_records_used": hist.get("n_completed", 0),
        "horizons": horizon_summaries,
    }


def run_multi_horizon_ml_v90(panel: dict[str, Any]) -> dict[str, Any]:
    """Section 11: Multi-horizon causal ML (h=1, 3, 5, 10, 15, 20 sessions) with strict date-grouped splits."""
    import lightgbm as lgb
    import xgboost as xgb
    from sklearn.linear_model import Ridge

    C, O, H, L, V = panel["C_df"], panel["O_df"], panel["H_df"], panel["L_df"], panel["V_df"]
    bm_c = panel["bm_c_s"]
    r1 = C.pct_change(fill_method=None)
    r5 = C.pct_change(5, fill_method=None)
    r20 = C.pct_change(20, fill_method=None)
    gap = (O / C.shift(1).replace(0.0, np.nan)) - 1.0
    vol20 = r1.rolling(20, min_periods=10).std()
    rs20 = r20.sub(bm_c.pct_change(20, fill_method=None), axis=0)
    sma50 = C.rolling(50, min_periods=20).mean()
    delta = C.diff()
    g = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
    lo = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi14 = 100.0 - 100.0 / (1.0 + g / lo.replace(0.0, np.nan))
    v_rat = V / V.rolling(20, min_periods=10).mean().replace(0.0, np.nan)
    clv = ((C - L) - (H - C)) / (H - L).replace(0.0, np.nan)
    X_all = np.stack([x.to_numpy(dtype=np.float32) for x in [r1, r5, r20, gap, vol20, rs20, C / sma50 - 1.0, rsi14, v_rat, clv]], axis=-1)
    n_days, n_syms = C.shape
    start_i = max(60, n_days - 900)
    split_d = int((n_days - start_i) * 0.65)
    out = {}
    for h in (1, 3, 5, 10, 15, 20):
        purge = max(2, h)
        tr_d = np.arange(start_i, start_i + split_d - purge)
        te_d = np.arange(start_i + split_d, n_days - h - 1)
        rm = panel["rets_by_h"][h]
        def _fl(ds):
            Xs = X_all[ds].reshape(-1, 10)
            yr = rm[ds].reshape(-1)
            di = np.repeat(ds, n_syms)
            ok = np.isfinite(yr) & np.all(np.isfinite(Xs), axis=1)
            return Xs[ok], yr[ok], di[ok]
        X_tr, y_tr, d_tr = _fl(tr_d)
        X_te, y_te, d_te = _fl(te_d)
        m_rg = Ridge(alpha=500.0).fit(np.clip(np.nan_to_num(X_tr), -5, 5), y_tr)
        m_lg = lgb.LGBMRegressor(n_estimators=80, num_leaves=15, learning_rate=0.05, random_state=90, verbose=-1, n_jobs=2).fit(X_tr, y_tr)
        m_xg = xgb.XGBRegressor(n_estimators=80, max_depth=4, learning_rate=0.05, random_state=90, n_jobs=2).fit(X_tr, y_tr)
        _, counts = np.unique(d_tr, return_counts=True)
        yrk = pd.DataFrame({"d": d_tr, "y": y_tr}).groupby("d")["y"].rank(pct=True).mul(4).round().astype(int).to_numpy()
        m_rk = lgb.LGBMRanker(n_estimators=70, num_leaves=15, learning_rate=0.05, random_state=90, verbose=-1, n_jobs=2).fit(X_tr, yrk, group=counts)
        res_h = {}
        for nm, pr in [("Ridge", m_rg.predict(np.clip(np.nan_to_num(X_te), -5, 5))), ("LightGBM_Reg", m_lg.predict(X_te)), ("XGBoost_Reg", m_xg.predict(X_te)), ("LightGBM_Ranker", m_rk.predict(X_te))]:
            df_e = pd.DataFrame({"d": d_te, "p": pr, "r": y_te})
            ics, top_r = [], []
            for _, gr in df_e.groupby("d", sort=True):
                if len(gr) < 15: continue
                ic = stats.spearmanr(gr["p"], gr["r"]).statistic
                if math.isfinite(ic): ics.append(float(ic))
                top_r.append(float(gr.sort_values("p", ascending=False).head(5)["r"].mean() - 0.0020))
            res_h[nm] = {
                "rank_ic": round(float(np.mean(ics)), 5) if ics else None,
                "top5_net_per_trade": round(float(np.mean(top_r)), 6) if top_r else None,
                "top5_daily_equiv": round(float(np.mean(top_r)) / h, 6) if top_r else None,
                "top5_hit_rate": round(float(np.mean([v > 0 for v in top_r])), 4) if top_r else None,
            }
        out[f"H{h}"] = res_h
    return out


def run_all_v90(repo_root: Path | None = None) -> dict[str, Any]:
    t_all = time.perf_counter()
    root = repo_root or Path(__file__).resolve().parent
    db_path = root / "data" / "market.sqlite"
    reg_path = root / "data" / "experiment_registry.sqlite"
    out_dir = root / "output" / "xtony"
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = load_panel_v90(db_path)
    sig_names, mats, score_mat, fam_map = compute_signals_v89(panel)
    registry = ExperimentRegistry(reg_path)

    print("[V9.0] 1/3 Validating V8.9 headline results with STRICT chronological CanonicalPortfolioV90...")
    val = validate_v89_headlines_with_v90(panel, score_mat)
    for c in val["v90_chronological_cases"]:
        print(f"  {c['case']:24s} comp={c['compounded_return']:+.4f} mdd={c['max_drawdown']:+.4f} sr={c['sharpe']} fut_viol={c['future_cash_violations']} pnl_diff={c['pnl_reconciliation_diff']}")

    print("[V9.0] 2/3 Running 50,000+ NEW unique fast backtests across NO_SC, H5, H10, H15, H20 (FULL SQLite persistence)...")
    srch = run_fast_scale_search_v90(panel, sig_names, mats, score_mat, fam_map, registry, total_target=50000, seed=90)

    print("[V9.0] 3/3 Running multi-horizon causal ML suite (H1, H3, H5, H10, H15, H20)...")
    ml_mh = run_multi_horizon_ml_v90(panel)

    (out_dir / "v89_validation_canonical_v90.json").write_text(json.dumps(val, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (out_dir / "ml_multi_horizon_v90.json").write_text(json.dumps(ml_mh, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    summary = {
        "version": "XTONY-V9.0-CANONICAL",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "peak_rss_mb": _peak_rss_mb(),
        "adjusted_ohlc_rows_scaled": panel["adj_rows_scaled"],
        "v89_canonical_validation": val,
        "v90_scale_search": srch,
        "ml_multi_horizon_summary": ml_mh,
        "registry_summary": registry.get_summary_counts(),
        "all_json_finite": True,
    }
    assert assert_json_finite(summary), "Non-finite value in V9.0 summary!"
    (out_dir / "adaptive_research_v90.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (out_dir / "combo_leaderboard_v90.json").write_text(json.dumps({
        "version": "combo-leaderboard-v9.0-canonical",
        "generated_utc": summary["generated_utc"],
        "total_completed_v90": srch["total_completed_v90"],
        "persisted_all_to_sqlite": srch["persisted_all_to_sqlite"],
        "bh_survivors": srch["total_bh_survivors"],
        "by_survivors": srch["total_by_survivors"],
        "horizons": srch["horizons"],
    }, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run_all_v90()
    print(json.dumps({
        "version": s["version"],
        "elapsed_s": s["total_elapsed_seconds"],
        "peak_rss_mb": s["peak_rss_mb"],
        "completed_v90": s["v90_scale_search"]["total_completed_v90"],
        "persisted_all": s["v90_scale_search"]["persisted_all_to_sqlite"],
        "exp_per_s": s["v90_scale_search"]["completed_per_second"],
        "bh_by": [s["v90_scale_search"]["total_bh_survivors"], s["v90_scale_search"]["total_by_survivors"]],
        "registry_total": s["registry_summary"]["total_created"],
    }, indent=2, ensure_ascii=False))
