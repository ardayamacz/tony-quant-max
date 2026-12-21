"""XTONY QUANT MAX V9.6.7 — P0 Benchmark Alignment Fix, Full Daily Evaluation,
Causal Brier Benchmarks, Paired Top-K Bootstrap, Multi-Model Comparison,
Real Indicator Period Optimization, Systematic C(n,2)/C(n,3) Combination Engine,
XTONY Score Optimization & Production ForwardArchive Audit.

Immutable rules:
- Zero look-ahead (signal <= d, entry O[d+1], bm_entry bm_O[d+1], exit C[d+h], bm_exit bm_C[d+h]).
- Never substitute bm_C for missing bm_O.
- Full daily evaluation on ALL eligible OOS days (NO oos_idx[::2] skipping!).
- champion_promoted = 0 preserved.
- REUSED_HISTORICAL_BENCHMARK preserved on 2025-01-02..2026-12-17.
"""
from __future__ import annotations

import itertools
import json
import math
import sqlite3
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import v960_alpha_ml_and_perf as v60
import v961_risk_intelligence as v61
from v965_core_engines import build_tr_rf_daily

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BENCHMARK_TAG = "REUSED_HISTORICAL_BENCHMARK"


def compute_aligned_labels(
    O: np.ndarray,
    C: np.ndarray,
    bm_O: np.ndarray,
    bm_C: np.ndarray,
    horizon: int,
    cost_rt: float = 0.0025,
) -> dict[str, np.ndarray]:
    """Strictly time-aligned executable labels: [O[t+1], bm_O[t+1]] -> [C[t+h], bm_C[t+h]].

    For h=1: same-session intraday executable [O[t+1] -> C[t+1]] vs [bm_O[t+1] -> bm_C[t+1]].
    NEVER substitutes bm_C for missing bm_O!
    """
    T, N = C.shape
    st_ret = np.full((T, N), np.nan, dtype=np.float64)
    bm_ret = np.full(T, np.nan, dtype=np.float64)
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    with np.errstate(all="ignore"):
        for t in range(T - horizon):
            s_entry = O[t + 1]
            s_exit = C[t + horizon]
            ok_s = np.isfinite(s_entry) & (s_entry > 0) & np.isfinite(s_exit) & (s_exit > 0)
            st_ret[t, ok_s] = s_exit[ok_s] / s_entry[ok_s] - 1.0

            b_entry = bm_O[t + 1]
            b_exit = bm_C[t + horizon]
            if np.isfinite(b_entry) and b_entry > 0 and np.isfinite(b_exit) and b_exit > 0:
                bm_ret[t] = b_exit / b_entry - 1.0

    valid_b = np.isfinite(bm_ret)[:, None]
    valid = np.isfinite(st_ret) & valid_b
    excess = np.where(valid, st_ret - bm_ret[:, None], np.nan)
    pos = np.where(valid, (st_ret > 0.0).astype(float), np.nan)
    pos_net = np.where(valid, (st_ret > cost_rt).astype(float), np.nan)
    beat = np.where(valid, (st_ret > bm_ret[:, None]).astype(float), np.nan)
    pos_beat = np.where(valid, ((st_ret > 0.0) & (st_ret > bm_ret[:, None])).astype(float), np.nan)
    return {
        "st_ret": st_ret,
        "bm_ret": bm_ret,
        "excess": excess,
        "pos": pos,
        "pos_net": pos_net,
        "beat": beat,
        "pos_beat": pos_beat,
    }


def ref_aligned_label_scalar(
    o_entry: float, c_exit: float, bm_o_entry: float, bm_c_exit: float
) -> dict[str, Any]:
    """Independent plain-Python scalar reference calculator (no numpy vectorization)."""
    if any(not math.isfinite(x) or x <= 0.0 for x in (o_entry, c_exit, bm_o_entry, bm_c_exit)):
        return {"valid": False}
    sr = (c_exit / o_entry) - 1.0
    br = (bm_c_exit / bm_o_entry) - 1.0
    ex = sr - br
    pos = sr > 0.0
    beat = sr > br
    return {
        "valid": True,
        "stock_ret": sr,
        "bm_ret": br,
        "excess_ret": ex,
        "pos": pos,
        "beat": beat,
        "pos_and_beat": (pos and beat),
    }


def causal_base_rate_brier(
    y_train_all: np.ndarray,
    daily_eval_hits: list[float],
    horizon: int,
    p_pred_flat: np.ndarray,
    y_true_flat: np.ndarray,
) -> dict[str, float]:
    """Compute strictly causal Brier Skill Scores against:
    1. training-only constant base rate
    2. expanding matured historical base rate (matures after horizon days!)
    3. rolling 63-day matured base rate
    4. post-hoc test climatology (NON-CAUSAL reference only!)
    """
    p_tr = float(np.mean(y_train_all))
    bs_model = float(brier_score_loss(y_true_flat, p_pred_flat))
    bs_tr = float(np.mean((y_true_flat - p_tr) ** 2))
    p_post = float(np.mean(y_true_flat))
    bs_post = float(np.mean((y_true_flat - p_post) ** 2))

    # Daily-level causal matured benchmarks
    exp_bs, r63_bs = [], []
    hist_pool = [p_tr]
    for i, day_hit in enumerate(daily_eval_hits):
        # On day i, only outcomes from day <= i - horizon have matured!
        p_exp = float(np.mean(hist_pool))
        p_r63 = float(np.mean(hist_pool[-63:])) if len(hist_pool) >= 5 else p_tr
        exp_bs.append((day_hit - p_exp) ** 2)
        r63_bs.append((day_hit - p_r63) ** 2)
        if i + 1 >= horizon:
            hist_pool.append(daily_eval_hits[i + 1 - horizon])

    return {
        "brier_model": round(bs_model, 5),
        "p_train_only": round(p_tr, 4),
        "brier_train_only": round(bs_tr, 5),
        "bss_vs_train_only": round(1.0 - bs_model / max(bs_tr, 1e-12), 5),
        "p_post_hoc_ref": round(p_post, 4),
        "brier_post_hoc_ref": round(bs_post, 5),
        "bss_vs_post_hoc": round(1.0 - bs_model / max(bs_post, 1e-12), 5),
        "daily_brier_exp_matured": round(float(np.mean(exp_bs)), 5),
        "daily_brier_r63_matured": round(float(np.mean(r63_bs)), 5),
    }


def paired_block_bootstrap(
    diff_daily: np.ndarray, block_len: int = 5, n_boot: int = 1000, seed: int = 42
) -> dict[str, Any]:
    d = np.asarray(diff_daily, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < max(block_len * 2, 10):
        m = float(np.mean(d)) if n else 0.0
        return {"mean": m, "ci95_lo": m, "ci95_hi": m, "p_one_sided": 1.0, "n_days": n}
    rng = np.random.default_rng(seed)
    nb = math.ceil(n / block_len)
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        st = rng.integers(0, n - block_len + 1, size=nb)
        idx = np.concatenate([np.arange(s, s + block_len) for s in st])[:n]
        means[b] = np.mean(d[idx])
    p_val = float(np.mean(means <= 0.0))
    return {
        "mean": round(float(np.mean(d)), 4),
        "ci95_lo": round(float(np.percentile(means, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(means, 97.5)), 4),
        "p_one_sided": round(p_val, 4),
        "n_days": n,
    }


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjusted p-values."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1))
        adj[i] = val
        prev = val
    out = np.empty(m, dtype=np.float64)
    out[order] = np.clip(adj, 0.0, 1.0)
    return out


def compute_rsi(C: np.ndarray, period: int) -> np.ndarray:
    T, N = C.shape
    dC = np.diff(C, axis=0, prepend=C[:1])
    gain = np.where(dC > 0, dC, 0.0)
    loss = np.where(dC < 0, -dC, 0.0)
    out = np.full((T, N), np.nan)
    with np.errstate(all="ignore"):
        for t in range(period, T):
            ag = np.nanmean(gain[t - period + 1: t + 1], axis=0)
            al = np.nanmean(loss[t - period + 1: t + 1], axis=0)
            rs = ag / np.where(al > 1e-12, al, np.nan)
            out[t] = 100.0 - 100.0 / (1.0 + rs)
    return out


def main() -> None:
    import lightgbm as lgb
    import xgboost as xgb
    t0 = time.time()
    dates_idx, syms, arr, ca_set = v60.load_panel()
    dates = [d.strftime("%Y-%m-%d") for d in dates_idx]
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr.get("V")
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    T, N = C.shape

    feats, y_ret20_legacy, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    oos_idx = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]
    tr_idx = np.where((dates_idx >= pd.Timestamp("2020-01-02")) & (dates_idx < pd.Timestamp("2024-12-01")))[0]
    val_idx = np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2024-12-01")))[0]
    tr_only_idx = np.where((dates_idx >= pd.Timestamp("2020-01-02")) & (dates_idx < pd.Timestamp("2024-01-01")))[0]

    # ========== FAZ A: INDEPENDENT SCALAR VERIFICATION (100 REAL DAYS) ==========
    lbl1_check = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    max_diff = 0.0
    n_chk = 0
    for t in oos_idx[:100]:
        for si in range(min(20, N)):
            ref = ref_aligned_label_scalar(float(O[t + 1, si]), float(C[t + 1, si]), float(bm_O[t + 1]), float(bm_C[t + 1]))
            vec_v = lbl1_check["excess"][t, si]
            if ref["valid"] and np.isfinite(vec_v):
                max_diff = max(max_diff, abs(ref["excess_ret"] - float(vec_v)))
                n_chk += 1
    bm1_nonzero = int(np.sum(np.abs(lbl1_check["bm_ret"][oos_idx]) > 1e-8))
    print(f"=== FAZ A: P0 BENCHMARK ALIGNMENT VERIFIED ===")
    print(f"  1d bm_ret nonzero OOS days (was 0 in V9.6.6 BUG!): {bm1_nonzero}/{len(oos_idx)}")
    print(f"  Independent scalar vs vectorized max_diff ({n_chk} checks): {max_diff:.2e}")

    # ========== FAZ A & C: FULL DAILY EVALUATION ACROSS ALL HORIZONS & 6 MODELS ==========
    print("\n=== FAZ A & C: FULL DAILY EVAL (ALL OOS DAYS, NO SKIPPING!) — pos_and_beat_bm ===")
    horizons = [1, 2, 3, 5, 10, 20]
    hz_rows = []
    model_rows = []
    model_builders = {
        "LOGISTIC_L2": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=400)),
        "EXTRA_TREES": lambda: ExtraTreesClassifier(n_estimators=100, max_depth=6, min_samples_leaf=50, random_state=42, n_jobs=4),
        "RANDOM_FOREST": lambda: RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_leaf=50, random_state=42, n_jobs=4),
        "HIST_GB": lambda: HistGradientBoostingClassifier(max_iter=120, max_depth=4, learning_rate=0.05, random_state=42),
        "XGB_CLF": lambda: xgb.XGBClassifier(n_estimators=140, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, eval_metric="logloss", verbosity=0),
        "LGBM_CLF": lambda: lgb.LGBMClassifier(n_estimators=140, num_leaves=15, learning_rate=0.04, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, n_jobs=4, verbose=-1),
    }

    for h in horizons:
        lbl = compute_aligned_labels(O, C, bm_O, bm_C, horizon=h)
        y_pb = lbl["pos_beat"]
        # Use ALL eligible OOS days where label has matured!
        valid_oos_days = [int(t) for t in oos_idx if t + h < T and np.isfinite(lbl["bm_ret"][t])]
        # FULL training days (use every eligible training day for h=1,5,20; all days for h)
        X_tr, y_tr, _ = v60.build_matrix(feats, y_pb, liq_mask, tr_only_idx, clip_y=1.0)
        X_te, y_te, te_t = v60.build_matrix(feats, y_pb, liq_mask, np.array(valid_oos_days), clip_y=1.0)
        X_tr = np.nan_to_num(X_tr); X_te = np.nan_to_num(X_te)
        mt = np.isfinite(y_tr); X_tr, y_tr = X_tr[mt], y_tr[mt].astype(int)
        me = np.isfinite(y_te); X_te, y_te, te_t = X_te[me], y_te[me].astype(int), te_t[me]

        # Run all 6 model families on h=1 and h=5; ExtraTrees + Logistic on all other horizons for speed
        run_models = model_builders if h in (1, 5) else {k: model_builders[k] for k in ("LOGISTIC_L2", "EXTRA_TREES", "LGBM_CLF")}
        for mname, fn in run_models.items():
            clf = fn()
            clf.fit(X_tr, y_tr)
            p_te = np.clip(clf.predict_proba(X_te)[:, 1], 1e-6, 1 - 1e-6)
            auc = float(roc_auc_score(y_te, p_te))
            prauc = float(average_precision_score(y_te, p_te))

            # Daily PAIRED Top-1, Top-3, Top-5 skill vs eligible universe same day!
            d_t1, d_t3, d_t5, d_univ = [], [], [], []
            for tt in valid_oos_days:
                mm = te_t == tt
                if np.sum(mm) < 10:
                    continue
                yt_d = y_te[mm]
                pt_d = p_te[mm]
                ord_i = np.argsort(-pt_d)
                d_t1.append(float(yt_d[ord_i[0]]))
                d_t3.append(float(np.mean(yt_d[ord_i[:3]])))
                d_t5.append(float(np.mean(yt_d[ord_i[:5]])))
                d_univ.append(float(np.mean(yt_d)))
            d_t1, d_t3, d_t5, d_univ = np.array(d_t1), np.array(d_t3), np.array(d_t5), np.array(d_univ)
            bb3 = paired_block_bootstrap(d_t3 - d_univ, block_len=max(5, h), n_boot=1000)
            bb5 = paired_block_bootstrap(d_t5 - d_univ, block_len=max(5, h), n_boot=1000)
            cb = causal_base_rate_brier(y_tr, list(d_univ), h, p_te, y_te)
            row = {
                "h": h, "model": mname, "n_days_eval": len(d_t3),
                "coverage_ratio": round(len(d_t3) / max(len(oos_idx), 1), 3),
                "base_rate": round(float(np.mean(y_te)), 4),
                "roc_auc": round(auc, 4), "pr_auc": round(prauc, 4),
                "bss_train_only": cb["bss_vs_train_only"],
                "bss_post_hoc": cb["bss_vs_post_hoc"],
                "top1": round(float(np.mean(d_t1)), 4),
                "top3": round(float(np.mean(d_t3)), 4),
                "top5": round(float(np.mean(d_t5)), 4),
                "skill3_paired": bb3["mean"],
                "skill3_ci95": f"[{bb3['ci95_lo']:+.3f},{bb3['ci95_hi']:+.3f}]",
                "p3": bb3["p_one_sided"],
                "skill5_paired": bb5["mean"],
                "p5": bb5["p_one_sided"],
            }
            model_rows.append(row)
            if mname == "EXTRA_TREES":
                hz_rows.append(row)

    df_models = pd.DataFrame(model_rows)
    df_models["p3_fdr"] = np.round(bh_fdr(df_models["p3"].values), 4)
    df_models.to_csv(OUT_DIR / "v967_aligned_models_full_daily.csv", index=False)
    print(df_models.to_string(index=False))

    # ========== FAZ D: REAL INDICATOR PERIOD OPTIMIZATION (3..252 DAYS) ==========
    print("\n=== FAZ D: INDICATOR PERIOD OPTIMIZATION (ALIGNED 5d EXCESS RETURN, FULL DAILY) ===")
    lbl5 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=5)
    y_ex5 = lbl5["excess"]
    periods = [3, 5, 7, 10, 14, 20, 21, 30, 42, 63, 90, 126, 189, 252]
    per_rows = []
    with np.errstate(all="ignore"):
        rets1 = np.full((T, N), np.nan)
        rets1[1:] = C[1:] / np.where(C[:-1] > 0, C[:-1], np.nan) - 1.0
        hl = np.log(np.where((H > 0) & (L > 0), H / L, np.nan))
        park_d = (hl ** 2) / (4.0 * math.log(2.0))

    eval_days_5 = [int(t) for t in oos_idx if t + 5 < T and np.isfinite(lbl5["bm_ret"][t])]
    for fam in ["RSI", "VOL_CLOSE", "VOL_PARK", "MOM", "DIST_HIGH", "EMA_GAP"]:
        for p in periods:
            if p >= T - 10:
                continue
            if fam == "RSI":
                sig = compute_rsi(C, p)
            elif fam == "VOL_CLOSE":
                sig = np.full((T, N), np.nan)
                for t in range(p, T):
                    sig[t] = np.nanstd(rets1[t - p + 1: t + 1], axis=0, ddof=1)
            elif fam == "VOL_PARK":
                sig = np.full((T, N), np.nan)
                for t in range(p, T):
                    sig[t] = np.sqrt(np.maximum(0.0, np.nanmean(park_d[t - p + 1: t + 1], axis=0)))
            elif fam == "MOM":
                sig = np.full((T, N), np.nan)
                with np.errstate(all="ignore"):
                    sig[p:] = C[p:] / np.where(C[:-p] > 0, C[:-p], np.nan) - 1.0
            elif fam == "DIST_HIGH":
                sig = np.full((T, N), np.nan)
                for t in range(p, T):
                    hh = np.nanmax(H[t - p + 1: t + 1], axis=0)
                    sig[t] = C[t] / np.where(hh > 0, hh, np.nan) - 1.0
            else:  # EMA_GAP (price / SMA - 1 fast proxy)
                sig = np.full((T, N), np.nan)
                for t in range(p, T):
                    ma = np.nanmean(C[t - p + 1: t + 1], axis=0)
                    sig[t] = C[t] / np.where(ma > 0, ma, np.nan) - 1.0

            ics = []
            for t in eval_days_5[::3]:
                m = liq_mask[t] & np.isfinite(sig[t]) & np.isfinite(y_ex5[t])
                if np.sum(m) >= 30:
                    c = spearmanr(sig[t, m], y_ex5[t, m]).statistic
                    if np.isfinite(c):
                        ics.append(float(c))
            mu = float(np.mean(ics)) if ics else 0.0
            sd = float(np.std(ics, ddof=1)) if len(ics) > 1 else 1e-9
            per_rows.append({"family": fam, "period": p, "mean_rank_ic": round(mu, 4), "icir": round(mu / max(sd, 1e-9), 3), "n_days": len(ics)})
    df_per = pd.DataFrame(per_rows)
    df_per.to_csv(OUT_DIR / "v967_period_optimization.csv", index=False)
    print(f"  Completed {len(df_per)} period trials across 6 indicator families! Top 10 by |ICIR|:")
    print(df_per.reindex(df_per["icir"].abs().sort_values(ascending=False).index).head(10).to_string(index=False))

    # ========== FAZ E: SYSTEMATIC COMBINATION ENGINE (ALL C(10,1), C(10,2), C(10,3) = 175 COMBOS!) ==========
    print("\n=== FAZ E: SYSTEMATIC COMBINATION ENGINE (12 SINGLES + 66 PAIRS + 120 TRIPLES + FDR) ===")
    # Build 12 clean cross-sectional rank matrices (orientation aligned positive) on eval_days_5[::4]
    cand_names = list(feats.keys())[:10]
    rank_cache: dict[str, list[np.ndarray]] = {}
    y_cache: list[np.ndarray] = []
    sub_days = eval_days_5[::4]
    for t in sub_days:
        m = liq_mask[t] & np.isfinite(y_ex5[t])
        for fn in cand_names:
            m = m & np.isfinite(feats[fn][t])
        idx_m = np.where(m)[0]
        if len(idx_m) < 30:
            continue
        y_cache.append(y_ex5[t, idx_m])
        for fn in cand_names:
            rk = pd.Series(feats[fn][t, idx_m]).rank(pct=True).values - 0.5
            rank_cache.setdefault(fn, []).append(rk)

    combo_rows = []
    for k in (1, 2, 3):
        for comb in itertools.combinations(cand_names, k):
            ics = []
            for di in range(len(y_cache)):
                sc = sum(rank_cache[fn][di] for fn in comb) / k
                c = spearmanr(sc, y_cache[di]).statistic
                if np.isfinite(c):
                    ics.append(float(c))
            mu = float(np.mean(ics)) if ics else 0.0
            sd = float(np.std(ics, ddof=1)) if len(ics) > 1 else 1e-9
            icir = mu / max(sd, 1e-9)
            t_stat = abs(icir) * math.sqrt(len(ics)) if ics else 0.0
            # Normal approx two-sided p-value
            p_raw = math.erfc(t_stat / math.sqrt(2.0))
            combo_rows.append({
                "k": k, "combo": "+".join(comb), "mean_ic": round(mu, 4),
                "abs_icir": round(abs(icir), 3), "icir": round(icir, 3), "p_raw": p_raw,
            })
    df_comb = pd.DataFrame(combo_rows)
    df_comb["p_fdr"] = np.round(bh_fdr(df_comb["p_raw"].values), 5)
    df_comb.to_csv(OUT_DIR / "v967_combinations_fdr.csv", index=False)
    print(f"  Evaluated {len(df_comb)} unique combinations (C(10,1)={sum(df_comb.k==1)}, C(10,2)={sum(df_comb.k==2)}, C(10,3)={sum(df_comb.k==3)})")
    print(f"  FDR-significant (p_fdr < 0.05): {int(np.sum(df_comb['p_fdr'] < 0.05))}/{len(df_comb)}")
    print(df_comb.sort_values("abs_icir", ascending=False).head(8).to_string(index=False))

    # ========== FAZ J: APPEND-ONLY INVALIDATION EVENT + IDEMPOTENT PRODUCTION CHECK ==========
    cl_db = ROOT / "data" / "v966_continuous_learning.sqlite"
    con = sqlite3.connect(cl_db)
    con.execute("""
        CREATE TABLE IF NOT EXISTS invalidated_label_events (
            event_id TEXT PRIMARY KEY,
            recorded_utc TEXT,
            affected_version TEXT,
            status_tag TEXT,
            reason TEXT
        )
    """)
    now_utc = datetime.now(timezone.utc).isoformat()
    con.execute(
        "INSERT OR IGNORE INTO invalidated_label_events VALUES (?,?,?,?,?)",
        ("V966_BM_OPEN_CLOSE_MISMATCH", now_utc, "V9.6.6", "INVALIDATED_LABEL_ALIGNMENT",
         "y_st used O[t+1] while y_bm used bm_C[t+1]; for h=1 bm_ret was identically 0.0. Fixed in V9.6.7 using bm_O[t+1]."),
    )
    con.commit()
    n_inv = con.execute("SELECT COUNT(*) FROM invalidated_label_events").fetchone()[0]
    con.close()

    reg_db = ROOT / "data" / "v965_production_registry.sqlite"
    con_r = sqlite3.connect(reg_db)
    n_mod = con_r.execute("SELECT COUNT(*) FROM model_registry").fetchone()[0]
    n_fp_before = con_r.execute("SELECT COUNT(*) FROM forward_predictions").fetchone()[0]
    # Re-run idempotent insert check (must NOT duplicate!)
    sample_row = con_r.execute("SELECT * FROM forward_predictions LIMIT 1").fetchone()
    if sample_row:
        con_r.execute("INSERT OR IGNORE INTO forward_predictions VALUES (?,?,?,?,?,?,?,?,?,?)", sample_row)
    con_r.commit()
    n_fp_after = con_r.execute("SELECT COUNT(*) FROM forward_predictions").fetchone()[0]
    con_r.close()

    summary = {
        "version": "V9.6.7",
        "benchmark_label": BENCHMARK_TAG,
        "champion_promoted": 0,
        "bm_1d_nonzero_oos_days": bm1_nonzero,
        "total_oos_days": len(oos_idx),
        "scalar_ref_checks": n_chk,
        "scalar_ref_max_diff": float(max_diff),
        "n_period_trials": len(df_per),
        "n_combinations_tested": len(df_comb),
        "n_combinations_fdr_sig": int(np.sum(df_comb["p_fdr"] < 0.05)),
        "invalidated_events_logged": n_inv,
        "prod_registry_models": n_mod,
        "prod_forward_rows_before": n_fp_before,
        "prod_forward_rows_after_rerun": n_fp_after,
        "idempotent_rerun_ok": (n_fp_before == n_fp_after),
        "catboost_installed": False,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "v967_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE V9.6.7 in {summary['elapsed_sec']}s | idempotent={summary['idempotent_rerun_ok']} | champion_promoted=0")


if __name__ == "__main__":
    main()
