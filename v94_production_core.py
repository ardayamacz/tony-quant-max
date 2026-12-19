"""XTONY V9.4 — Leak-Free Production Core: Causal Evaluation, Live Model Training,
Immutable ForwardArchive (H1/3/5/7/10/15/20), and Canonical Champion-Challenger Ledger.

Guarantees:
1. ZERO future-target filtering leakage: Top-K selection uses ONLY decision-time finite scores
   and decision-time eligibility masks. Missing future targets are counted, NEVER substituted.
2. ZERO silent fallback to legacy scoring: every model emits explicit predictions or FAILED status.
3. Single canonical portfolio engine (`CanonicalPortfolioV91.step_day`) used identically by both
   backtest and daily stateful Champion-Challenger portfolios.
4. Immutable append-only ForwardArchive with SHA-256 hash chain and idempotent reruns.
5. Zero SQLite ResourceWarnings (every connection closed via `contextlib.closing`).
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
except Exception:
    lgb = None

try:
    import xgboost as xgb
except Exception:
    xgb = None

from v91_canonical_portfolio import CanonicalPortfolioV91
from v92_strategy_executor import build_exact_ranks_by_day


HORIZONS_V94 = (1, 3, 5, 7, 10, 15, 20)


def _zscore(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    fin = np.isfinite(arr)
    if fin.sum() < 2:
        return np.zeros_like(arr, dtype=np.float32)
    mu = float(np.mean(arr[fin]))
    sd = float(np.std(arr[fin]))
    if sd <= 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    out = np.zeros_like(arr, dtype=np.float32)
    out[fin] = ((arr[fin] - mu) / sd).astype(np.float32)
    return out


def select_topk_causal(
    scores_t: np.ndarray,
    k: int,
    eligible_mask_t: np.ndarray | None = None,
) -> np.ndarray:
    """Select Top-K symbol indices strictly from decision-time data.
    NEVER inspects future returns or target availability."""
    pr = np.asarray(scores_t, dtype=np.float64)
    ok_pred = np.isfinite(pr)
    if eligible_mask_t is not None:
        ok_pred = ok_pred & np.asarray(eligible_mask_t, dtype=bool)
    cand_idx = np.where(ok_pred)[0]
    if len(cand_idx) == 0:
        return np.array([], dtype=int)
    ord_local = np.argsort(-pr[cand_idx], kind="mergesort")
    return cand_idx[ord_local[:k]]


def evaluate_causal_predictions(
    panel: dict[str, Any],
    scores_by_model: dict[str, np.ndarray],
    oos_s: int,
    oos_e: int,
    bm_r1: np.ndarray,
    bm_oos: np.ndarray,
    down_mask: np.ndarray,
    eligible_mask: np.ndarray | None = None,
    holding_days: int = 10,
    metrics_fn: Any = None,
) -> dict[str, Any]:
    """Leak-free evaluation:
    - Top-K picks are frozen at day t strictly from `scores[t]` (and optional `eligible_mask[t]`).
    - Missing future targets on those fixed picks are counted as `missing_target_picks` and
      NEVER replaced by rank K+1.
    - Cross-sectional Rank IC uses paired finite values strictly for correlation reporting
      (never to alter Top-K selection).
    """
    n_days, n_syms = panel["C"].shape
    fwd1 = np.full((n_days, n_syms), np.nan, dtype=np.float64)
    ok1 = (panel["O"][1:] > 0) & np.isfinite(panel["O"][1:]) & np.isfinite(panel["C"][1:])
    fwd1[:-1] = np.where(ok1, panel["C"][1:] / panel["O"][1:] - 1.0, np.nan)

    fwd_h = np.full((n_days, n_syms), np.nan, dtype=np.float64)
    if n_days > holding_days + 1:
        o_entry = panel["O"][1 : n_days - holding_days + 1]
        c_exit = panel["C"][holding_days:]
        okh = (o_entry > 0) & np.isfinite(o_entry) & np.isfinite(c_exit)
        fwd_h[: n_days - holding_days] = np.where(okh, c_exit / o_entry - 1.0, np.nan)

    out: dict[str, Any] = {}
    for name, smat in scores_by_model.items():
        if smat is None:
            out[name] = {"status": "FAILED", "error": "score_matrix_missing"}
            continue
        ics: list[float] = []
        p1: list[float] = []
        p3: list[float] = []
        p5: list[float] = []
        p10: list[float] = []
        dpos: list[float] = []
        dbeat: list[float] = []
        cont10: list[float] = []
        missing_p1 = 0
        missing_p5 = 0
        missing_p10 = 0
        missing_cont10 = 0
        days_evaluated = 0

        for t in range(oos_s - 1, min(oos_e - 12, n_days - holding_days - 1)):
            pr = smat[t]
            elig_t = eligible_mask[t] if eligible_mask is not None else None
            idx10 = select_topk_causal(pr, k=10, eligible_mask_t=elig_t)
            if len(idx10) < 1:
                continue
            days_evaluated += 1
            yt = fwd1[t]

            # Cross-sectional Rank IC (correlation only, does NOT change Top-K)
            ok_ic = np.isfinite(pr) & np.isfinite(yt)
            if elig_t is not None:
                ok_ic = ok_ic & elig_t
            if ok_ic.sum() >= 20:
                ic, _ = stats.spearmanr(pr[ok_ic], yt[ok_ic])
                if np.isfinite(ic):
                    ics.append(float(ic))

            # Evaluate FIXED causal Top-K picks (no substitution when target is missing!)
            for k_val, bucket in ((1, p1), (3, p3), (5, p5), (10, p10)):
                picks = idx10[:k_val]
                rets = yt[picks]
                fin_r = np.isfinite(rets)
                n_miss = int((~fin_r).sum())
                if k_val == 1:
                    missing_p1 += n_miss
                elif k_val == 5:
                    missing_p5 += n_miss
                elif k_val == 10:
                    missing_p10 += n_miss
                if fin_r.any():
                    bucket.append(float(np.mean(rets[fin_r] > 0)))

            picks5 = idx10[:5]
            rets5 = yt[picks5]
            fin5 = np.isfinite(rets5)
            if down_mask[t + 1] and fin5.any():
                dpos.append(float(np.mean(rets5[fin5] > 0)))
                dbeat.append(float(np.mean(rets5[fin5] > bm_r1[t + 1])))

            c10 = fwd_h[t, picks5]
            fin_c10 = np.isfinite(c10)
            missing_cont10 += int((~fin_c10).sum())
            if fin_c10.any():
                cont10.append(float(np.mean(c10[fin_c10] > 0)))

        ranks, _ = build_exact_ranks_by_day(
            np.ones_like(smat, dtype=np.uint8) if eligible_mask is None else eligible_mask.astype(np.uint8),
            smat,
            oos_s,
            oos_e,
            top_n=10,
        )
        eng = CanonicalPortfolioV91(
            initial_capital=1_000_000.0,
            cost_bps=20.0,
            max_positions=5,
            max_weight_per_symbol=0.20,
        )
        pr_res = eng.simulate(
            panel["dates"], panel["syms"], panel["O"], panel["H"], panel["L"], panel["C"],
            ranks, holding_days=holding_days, start_day=oos_s, end_day=oos_e,
        )
        pm = metrics_fn(pr_res["daily_returns"], bm_oos, lag=holding_days) if metrics_fn else {
            "compounded_return": pr_res["compounded_return"],
            "sharpe": pr_res["sharpe"],
            "max_drawdown": pr_res["max_drawdown"],
        }

        out[name] = {
            "status": "OK",
            "days_evaluated": days_evaluated,
            "rank_ic": round(float(np.mean(ics)), 5) if ics else None,
            "precision_at_1": round(float(np.mean(p1)), 4) if p1 else None,
            "precision_at_3": round(float(np.mean(p3)), 4) if p3 else None,
            "precision_at_5": round(float(np.mean(p5)), 4) if p5 else None,
            "precision_at_10": round(float(np.mean(p10)), 4) if p10 else None,
            "down_day_abs_pos_at_5": round(float(np.mean(dpos)), 4) if dpos else None,
            "down_day_beat_bm_at_5": round(float(np.mean(dbeat)), 4) if dbeat else None,
            "continuation_H10": round(float(np.mean(cont10)), 4) if cont10 else None,
            "missing_target_picks": {
                "p1": missing_p1,
                "p5": missing_p5,
                "p10": missing_p10,
                "cont10": missing_cont10,
            },
            "leakage_guard": "STRICT_DECISION_TIME_SELECTION_NO_TARGET_FILTER",
            "portfolio_H10": pm,
        }
    return out


def train_and_predict_models_v94(
    panel: dict[str, Any],
    sigs: dict[str, np.ndarray],
    sig_names: list[str],
    base_score: np.ndarray,
    full_data_hash: str,
    tr_s: int = 60,
    tr_e: int | None = None,
    oos_s: int | None = None,
    oos_e: int | None = None,
    predict_day_idx: int | None = None,
    h_tgt: int = 10,
) -> tuple[dict[str, np.ndarray | None], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Train all scoring/ML models strictly on purged historical training window and produce:
    - OOS score matrices (for leak-free evaluation)
    - Model metadata (params, train range, data hash, experimental status)
    - Actual predictions for `predict_day_idx` (last completed session) with ZERO silent fallback!
    """
    n_days, n_syms = panel["C"].shape
    tr_e = int(n_days * 0.55) if tr_e is None else int(tr_e)
    oos_s = tr_e + 1 if oos_s is None else int(oos_s)
    oos_e = int(n_days * 0.85) if oos_e is None else int(oos_e)
    predict_day_idx = (n_days - 1) if predict_day_idx is None else int(predict_day_idx)

    # Target matrix for training ONLY (strictly purged at tr_e - h_tgt - 5)
    y_mat = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    ok = (
        (panel["O"][1 : n_days - h_tgt + 1] > 0)
        & np.isfinite(panel["O"][1 : n_days - h_tgt + 1])
        & np.isfinite(panel["C"][h_tgt:])
    )
    bm_fwd = np.where(
        panel["bm_O"][1 : n_days - h_tgt + 1] > 0,
        panel["bm_C"][h_tgt:] / panel["bm_O"][1 : n_days - h_tgt + 1] - 1.0,
        np.nan,
    )
    y_mat[: n_days - h_tgt] = np.where(
        ok,
        (panel["C"][h_tgt:] / panel["O"][1 : n_days - h_tgt + 1] - 1.0) - bm_fwd[:, None],
        np.nan,
    )

    feat_names = sig_names[:20]
    F = np.stack([sigs[k] for k in feat_names], axis=-1).astype(np.float32)
    F_clean = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)

    X_tr_list, y_tr_list, g_tr = [], [], []
    train_cutoff = tr_e - h_tgt - 5
    for t in range(tr_s, train_cutoff, 3):
        yt = y_mat[t]
        ok_t = np.isfinite(yt)
        if int(ok_t.sum()) >= 20:
            X_tr_list.append(F_clean[t, ok_t])
            y_tr_list.append(yt[ok_t])
            g_tr.append(int(ok_t.sum()))
    X_tr = np.vstack(X_tr_list)
    y_tr = np.concatenate(y_tr_list)

    scaler = StandardScaler().fit(X_tr)
    Xs = scaler.transform(X_tr)

    ridge = Ridge(alpha=300.0).fit(Xs, y_tr)
    enet = ElasticNet(alpha=0.002, l1_ratio=0.5, max_iter=1500).fit(Xs, y_tr)
    ic_w = np.nan_to_num(
        np.array([
            stats.spearmanr(X_tr[:, j], y_tr)[0] if np.std(X_tr[:, j]) > 1e-8 else 0.0
            for j in range(len(feat_names))
        ]),
        nan=0.0,
    )

    train_meta_base = {
        "train_start_day": panel["dates"][tr_s],
        "train_end_day": panel["dates"][max(tr_s, train_cutoff - 1)],
        "purge_gap_sessions": h_tgt + 5,
        "train_samples": int(len(y_tr)),
        "feature_count": len(feat_names),
        "feature_names": feat_names,
        "data_hash": full_data_hash,
        "target_horizon": h_tgt,
        "validation_status": "EXPERIMENTAL_SHADOW_ONLY",
    }

    scores: dict[str, np.ndarray | None] = {
        "CURRENT_V89": base_score.astype(np.float32),
        "EQUAL_WEIGHT_20": np.mean(F_clean, axis=-1).astype(np.float32),
        "IC_WEIGHTED": np.tensordot(F_clean, ic_w, axes=([-1], [0])).astype(np.float32),
        "RIDGE_H10": np.full((n_days, n_syms), np.nan, dtype=np.float32),
        "ELASTICNET_H10": np.full((n_days, n_syms), np.nan, dtype=np.float32),
    }
    model_meta: dict[str, dict[str, Any]] = {
        "CURRENT_V89": {**train_meta_base, "params": {"type": "base_rule_score"}, "status": "OK"},
        "EQUAL_WEIGHT_20": {**train_meta_base, "params": {"type": "equal_weight_20"}, "status": "OK"},
        "IC_WEIGHTED": {**train_meta_base, "params": {"type": "spearman_ic_weighted", "ic_norm": round(float(np.linalg.norm(ic_w)), 5)}, "status": "OK"},
        "RIDGE_H10": {**train_meta_base, "params": {"alpha": 300.0, "scaler": "StandardScaler"}, "status": "OK"},
        "ELASTICNET_H10": {**train_meta_base, "params": {"alpha": 0.002, "l1_ratio": 0.5, "scaler": "StandardScaler"}, "status": "OK"},
    }

    eval_days = sorted(set(range(max(0, oos_s - 1), n_days)))
    for t in eval_days:
        Xts = scaler.transform(F_clean[t])
        scores["RIDGE_H10"][t] = ridge.predict(Xts).astype(np.float32)
        scores["ELASTICNET_H10"][t] = enet.predict(Xts).astype(np.float32)

    if lgb is not None:
        try:
            y_rel = np.zeros_like(y_tr, dtype=int)
            for q_i, q in enumerate((20, 40, 60, 80)):
                y_rel[y_tr > np.percentile(y_tr, q)] = q_i + 1
            ranker = lgb.LGBMRanker(
                n_estimators=60, max_depth=4, learning_rate=0.05, num_leaves=15, random_state=93, verbose=-1
            )
            ranker.fit(X_tr, y_rel, group=g_tr)
            m = np.full((n_days, n_syms), np.nan, dtype=np.float32)
            for t in eval_days:
                m[t] = ranker.predict(F_clean[t]).astype(np.float32)
            scores["LGBM_RANKER_H10"] = m
            model_meta["LGBM_RANKER_H10"] = {
                **train_meta_base,
                "params": {"n_estimators": 60, "max_depth": 4, "learning_rate": 0.05, "num_leaves": 15},
                "status": "OK",
            }
        except Exception as exc:
            scores["LGBM_RANKER_H10"] = None
            model_meta["LGBM_RANKER_H10"] = {**train_meta_base, "status": "FAILED", "error": str(exc)}
    else:
        scores["LGBM_RANKER_H10"] = None
        model_meta["LGBM_RANKER_H10"] = {**train_meta_base, "status": "FAILED", "error": "lightgbm_not_installed"}

    if xgb is not None:
        try:
            xreg = xgb.XGBRegressor(
                n_estimators=60, max_depth=4, learning_rate=0.05, random_state=93, verbosity=0, n_jobs=2
            )
            xreg.fit(X_tr, y_tr)
            m = np.full((n_days, n_syms), np.nan, dtype=np.float32)
            for t in eval_days:
                m[t] = xreg.predict(F_clean[t]).astype(np.float32)
            scores["XGBOOST_H10"] = m
            model_meta["XGBOOST_H10"] = {
                **train_meta_base,
                "params": {"n_estimators": 60, "max_depth": 4, "learning_rate": 0.05},
                "status": "OK",
            }
        except Exception as exc:
            scores["XGBOOST_H10"] = None
            model_meta["XGBOOST_H10"] = {**train_meta_base, "status": "FAILED", "error": str(exc)}
    else:
        scores["XGBOOST_H10"] = None
        model_meta["XGBOOST_H10"] = {**train_meta_base, "status": "FAILED", "error": "xgboost_not_installed"}

    # REGIME_DYNAMIC: strictly causal 20d benchmark return at day t
    bm_r20 = pd.Series(panel["bm_C"]).pct_change(20, fill_method=None).to_numpy()
    reg_mat = np.full((n_days, n_syms), np.nan, dtype=np.float32)
    for t in eval_days:
        r20 = float(bm_r20[t]) if np.isfinite(bm_r20[t]) else 0.0
        if r20 < -0.02:
            reg_mat[t] = 0.6 * _zscore(scores["CURRENT_V89"][t]) + 0.4 * _zscore(scores["IC_WEIGHTED"][t])
        else:
            reg_mat[t] = 0.5 * _zscore(scores["RIDGE_H10"][t]) + 0.5 * _zscore(scores["IC_WEIGHTED"][t])
    scores["REGIME_DYNAMIC"] = reg_mat
    model_meta["REGIME_DYNAMIC"] = {
        **train_meta_base,
        "params": {"bear_threshold_20d": -0.02, "bear_weights": "0.6*CURRENT_V89+0.4*IC_WEIGHTED", "else_weights": "0.5*RIDGE_H10+0.5*IC_WEIGHTED"},
        "status": "OK",
    }

    # ENSEMBLE_V93: strictly from available orthogonal components (NO silent fallback!)
    ekeys = [k for k in ("RIDGE_H10", "IC_WEIGHTED", "CURRENT_V89", "LGBM_RANKER_H10") if scores.get(k) is not None]
    if len(ekeys) >= 2:
        ens_mat = np.full((n_days, n_syms), np.nan, dtype=np.float32)
        for t in eval_days:
            ens_mat[t] = np.mean([_zscore(scores[k][t]) for k in ekeys], axis=0).astype(np.float32)
        scores["ENSEMBLE_V93"] = ens_mat
        model_meta["ENSEMBLE_V93"] = {
            **train_meta_base,
            "params": {"components": ekeys, "weighting": "equal_zscore"},
            "status": "OK",
        }
    else:
        scores["ENSEMBLE_V93"] = None
        model_meta["ENSEMBLE_V93"] = {
            **train_meta_base,
            "status": "FAILED",
            "error": f"insufficient_components:{ekeys}",
        }

    # Produce explicit latest-session predictions for `predict_day_idx`
    latest_preds: dict[str, dict[str, Any]] = {}
    pred_date = panel["dates"][predict_day_idx]
    for name, smat in scores.items():
        if smat is None:
            latest_preds[name] = {
                "model_name": name,
                "as_of_day": pred_date,
                "status": "FAILED",
                "error_reason": model_meta[name].get("error", "unavailable"),
                "validation_status": "EXPERIMENTAL_SHADOW_ONLY",
                "top_candidates": [],
            }
            continue
        vec = smat[predict_day_idx]
        if not np.isfinite(vec).any():
            latest_preds[name] = {
                "model_name": name,
                "as_of_day": pred_date,
                "status": "FAILED",
                "error_reason": f"all_predictions_nonfinite_at_{pred_date}",
                "validation_status": "EXPERIMENTAL_SHADOW_ONLY",
                "top_candidates": [],
            }
            continue
        top_idx = select_topk_causal(vec, k=10)
        cands = [
            {
                "rank": r + 1,
                "symbol": panel["syms"][int(j)],
                "score": round(float(vec[int(j)]), 5),
                "model_name": name,
                "status": "EXPERIMENTAL_SHADOW_ONLY",
                "rationale": f"{name} z/ham skor sıralaması (eğitim sonu: {model_meta[name]['train_end_day']})",
            }
            for r, j in enumerate(top_idx)
        ]
        latest_preds[name] = {
            "model_name": name,
            "as_of_day": pred_date,
            "status": "OK",
            "error_reason": None,
            "validation_status": "EXPERIMENTAL_SHADOW_ONLY",
            "train_end_day": model_meta[name]["train_end_day"],
            "data_hash": full_data_hash,
            "top_candidates": cands,
        }

    return scores, model_meta, latest_preds


class ModelRegistryV94:
    """Persists model metadata, feature transforms, training date, and data hash."""
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS models (
                    model_id TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    data_hash TEXT NOT NULL,
                    train_start_day TEXT,
                    train_end_day TEXT,
                    status TEXT NOT NULL,
                    validation_status TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    recorded_utc TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def record_models(self, model_meta: dict[str, dict[str, Any]]) -> int:
        now = datetime.now(timezone.utc).isoformat()
        inserted = 0
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            for name, meta in model_meta.items():
                mid = hashlib.sha256(
                    f"{name}|{meta.get('data_hash','')}|{meta.get('train_end_day','')}".encode("utf-8")
                ).hexdigest()[:20]
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO models
                    (model_id, model_name, data_hash, train_start_day, train_end_day, status, validation_status, params_json, recorded_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        mid, name, meta.get("data_hash", ""), meta.get("train_start_day", ""),
                        meta.get("train_end_day", ""), meta.get("status", "UNKNOWN"),
                        meta.get("validation_status", "EXPERIMENTAL_SHADOW_ONLY"),
                        json.dumps(meta.get("params", {}), ensure_ascii=False, sort_keys=True),
                        now,
                    ),
                )
                inserted += cur.rowcount
            conn.commit()
        return inserted


class ForwardArchiveV94:
    """Immutable append-only ForwardArchive with SHA-256 hash chain and separate outcome resolution."""
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    archive_date TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    rank_pos INTEGER NOT NULL,
                    score REAL NOT NULL,
                    validation_status TEXT NOT NULL,
                    is_historical_sim INTEGER NOT NULL,
                    data_hash TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    row_hash TEXT NOT NULL,
                    recorded_utc TEXT NOT NULL,
                    UNIQUE(archive_date, model_name, symbol, is_historical_sim)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS forecast_outcomes (
                    outcome_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_id INTEGER NOT NULL,
                    horizon INTEGER NOT NULL,
                    outcome_date TEXT NOT NULL,
                    entry_open REAL,
                    exit_close REAL,
                    raw_return REAL,
                    bm_return REAL,
                    excess_return REAL,
                    outcome_status TEXT NOT NULL,
                    recorded_utc TEXT NOT NULL,
                    UNIQUE(prediction_id, horizon),
                    FOREIGN KEY(prediction_id) REFERENCES predictions(prediction_id)
                )
                """
            )
            conn.commit()

    def archive_predictions(
        self,
        archive_date: str,
        model_name: str,
        candidates: list[dict[str, Any]],
        data_hash: str,
        validation_status: str = "EXPERIMENTAL_SHADOW_ONLY",
        is_historical_sim: int = 0,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        inserted = 0
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            row = conn.execute("SELECT row_hash FROM predictions ORDER BY prediction_id DESC LIMIT 1").fetchone()
            prev_hash = row[0] if row else "GENESIS"
            for c in candidates:
                sym = str(c["symbol"])
                rank_pos = int(c.get("rank", 0))
                score = float(c["score"])
                payload = f"{prev_hash}|{archive_date}|{model_name}|{sym}|{rank_pos}|{score:.6f}|{is_historical_sim}|{data_hash}"
                row_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO predictions
                    (archive_date, model_name, symbol, rank_pos, score, validation_status,
                     is_historical_sim, data_hash, prev_hash, row_hash, recorded_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        archive_date, model_name, sym, rank_pos, score,
                        validation_status, int(is_historical_sim), data_hash,
                        prev_hash, row_hash, now,
                    ),
                )
                if cur.rowcount > 0:
                    prev_hash = row_hash
                    inserted += 1
            conn.commit()
        return inserted

    def resolve_matured_outcomes(
        self,
        panel: dict[str, Any],
        as_of_idx: int,
        horizons: tuple[int, ...] = HORIZONS_V94,
    ) -> int:
        """Append-only outcome resolver. Original predictions are NEVER modified."""
        date_to_idx = {d: i for i, d in enumerate(panel["dates"])}
        sym_to_idx = {s: i for i, s in enumerate(panel["syms"])}
        now = datetime.now(timezone.utc).isoformat()
        inserted = 0
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            preds = conn.execute(
                "SELECT prediction_id, archive_date, symbol FROM predictions ORDER BY prediction_id"
            ).fetchall()
            for pid, adate, sym in preds:
                t = date_to_idx.get(adate)
                j = sym_to_idx.get(sym)
                if t is None or j is None:
                    continue
                t_entry = t + 1
                if t_entry > as_of_idx:
                    continue
                o_ent = float(panel["O"][t_entry, j])
                bm_o = float(panel["bm_O"][t_entry])
                for h in horizons:
                    t_exit = t + h
                    if t_exit > as_of_idx:
                        continue
                    c_ex = float(panel["C"][t_exit, j])
                    bm_c = float(panel["bm_C"][t_exit])
                    if math.isfinite(o_ent) and o_ent > 0 and math.isfinite(c_ex) and c_ex > 0:
                        raw_r = c_ex / o_ent - 1.0
                        bm_r = (bm_c / bm_o - 1.0) if (math.isfinite(bm_o) and bm_o > 0 and math.isfinite(bm_c)) else None
                        exc_r = (raw_r - bm_r) if bm_r is not None else None
                        st = "MATURED_OK"
                    else:
                        raw_r = None
                        bm_r = None
                        exc_r = None
                        st = "UNEXECUTABLE_OR_MISSING_BAR"
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO forecast_outcomes
                        (prediction_id, horizon, outcome_date, entry_open, exit_close,
                         raw_return, bm_return, excess_return, outcome_status, recorded_utc)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            pid, int(h), panel["dates"][t_exit],
                            round(o_ent, 4) if math.isfinite(o_ent) else None,
                            round(c_ex, 4) if math.isfinite(c_ex) else None,
                            round(raw_r, 6) if raw_r is not None else None,
                            round(bm_r, 6) if bm_r is not None else None,
                            round(exc_r, 6) if exc_r is not None else None,
                            st, now,
                        ),
                    )
                    inserted += cur.rowcount
            conn.commit()
        return inserted

    def summary(self) -> dict[str, Any]:
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            total_p = int(conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])
            live_p = int(conn.execute("SELECT COUNT(*) FROM predictions WHERE is_historical_sim=0").fetchone()[0])
            sim_p = int(conn.execute("SELECT COUNT(*) FROM predictions WHERE is_historical_sim=1").fetchone()[0])
            total_o = int(conn.execute("SELECT COUNT(*) FROM forecast_outcomes").fetchone()[0])
            by_h = {}
            for h in HORIZONS_V94:
                rows = conn.execute(
                    "SELECT raw_return, excess_return FROM forecast_outcomes WHERE horizon=? AND outcome_status='MATURED_OK' AND raw_return IS NOT NULL",
                    (h,),
                ).fetchall()
                if rows:
                    r_arr = np.array([r[0] for r in rows], dtype=float)
                    e_arr = np.array([r[1] for r in rows if r[1] is not None], dtype=float)
                    by_h[f"H{h}"] = {
                        "count": len(rows),
                        "mean_return": round(float(np.mean(r_arr)), 5),
                        "hit_rate_pos": round(float(np.mean(r_arr > 0)), 4),
                        "mean_excess": round(float(np.mean(e_arr)), 5) if len(e_arr) else None,
                    }
                else:
                    by_h[f"H{h}"] = {"count": 0, "mean_return": None, "hit_rate_pos": None, "mean_excess": None}
        return {
            "total_predictions": total_p,
            "live_predictions": live_p,
            "historical_sim_predictions": sim_p,
            "total_outcomes": total_o,
            "horizons": by_h,
        }


class ChampionChallengerLedgerV94:
    """Persistent stateful daily Champion-Challenger ledger powered 100% by `CanonicalPortfolioV91.step_day`.
    Zero separate execution/accounting logic."""
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS portfolios (
                    portfolio_id TEXT PRIMARY KEY,
                    role TEXT NOT NULL,
                    model_or_strategy TEXT NOT NULL,
                    holding_days INTEGER NOT NULL,
                    sl_pct REAL NOT NULL DEFAULT 0.0,
                    tp_pct REAL NOT NULL DEFAULT 0.0,
                    trailing_pct REAL NOT NULL DEFAULT 0.0,
                    initial_capital REAL NOT NULL,
                    cost_bps REAL NOT NULL,
                    max_positions INTEGER NOT NULL,
                    max_weight_per_symbol REAL NOT NULL,
                    cash_reuse_mode TEXT NOT NULL,
                    last_processed_day TEXT NOT NULL DEFAULT '',
                    engine_state_json TEXT NOT NULL,
                    is_historical_sim INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL,
                    updated_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_equity (
                    portfolio_id TEXT NOT NULL,
                    day TEXT NOT NULL,
                    equity REAL NOT NULL,
                    cash REAL NOT NULL,
                    unsettled REAL NOT NULL,
                    market_value REAL NOT NULL,
                    positions_count INTEGER NOT NULL,
                    benchmark_close REAL,
                    is_historical_sim INTEGER NOT NULL,
                    PRIMARY KEY(portfolio_id, day)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    trade_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    portfolio_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    entry_day TEXT NOT NULL,
                    exit_day TEXT NOT NULL,
                    entry_px REAL NOT NULL,
                    exit_px REAL NOT NULL,
                    pnl REAL NOT NULL,
                    ret REAL NOT NULL,
                    reason TEXT NOT NULL,
                    UNIQUE(portfolio_id, symbol, entry_day, exit_day, reason)
                )
                """
            )
            conn.commit()

    def register_portfolio(
        self,
        portfolio_id: str,
        role: str,
        model_or_strategy: str,
        holding_days: int = 10,
        sl_pct: float = 0.0,
        tp_pct: float = 0.0,
        trailing_pct: float = 0.0,
        initial_capital: float = 1_000_000.0,
        cost_bps: float = 20.0,
        max_positions: int = 5,
        max_weight_per_symbol: float = 0.20,
        cash_reuse_mode: str = "NEXT_OPEN_T1",
        is_historical_sim: int = 1,
        status: str = "SHADOW_TRACKING",
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        eng = CanonicalPortfolioV91(
            initial_capital=initial_capital,
            cost_bps=cost_bps,
            max_positions=max_positions,
            max_weight_per_symbol=max_weight_per_symbol,
            cash_reuse_mode=cash_reuse_mode,
        )
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO portfolios
                (portfolio_id, role, model_or_strategy, holding_days, sl_pct, tp_pct, trailing_pct,
                 initial_capital, cost_bps, max_positions, max_weight_per_symbol, cash_reuse_mode,
                 last_processed_day, engine_state_json, is_historical_sim, status, updated_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?, ?, ?)
                """,
                (
                    portfolio_id, role, model_or_strategy, int(holding_days),
                    float(sl_pct), float(tp_pct), float(trailing_pct),
                    float(initial_capital), float(cost_bps), int(max_positions),
                    float(max_weight_per_symbol), cash_reuse_mode,
                    json.dumps(eng.to_state_dict()), int(is_historical_sim), status, now,
                ),
            )
            conn.commit()

    def step_canonical_session(
        self,
        portfolio_id: str,
        t: int,
        dates: list[str],
        syms: list[str],
        O: np.ndarray,
        H: np.ndarray,
        L: np.ndarray,
        C: np.ndarray,
        cand_syms: list[int],
        benchmark_close: float | None = None,
    ) -> dict[str, Any]:
        day = dates[t]
        now = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            row = conn.execute(
                """
                SELECT holding_days, sl_pct, tp_pct, trailing_pct, last_processed_day,
                       engine_state_json, is_historical_sim
                FROM portfolios WHERE portfolio_id=?
                """,
                (portfolio_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown portfolio_id: {portfolio_id}")
            h_days, sl_p, tp_p, tr_p, last_day, state_json, hsim = row
            if last_day and day <= last_day:
                return {"status": "ALREADY_PROCESSED", "portfolio_id": portfolio_id, "day": day}

            eng = CanonicalPortfolioV91.from_state_dict(json.loads(state_json))
            step_res = eng.step_day(
                t=t, dates=dates, syms=syms, O=O, H=H, L=L, C=C,
                cand_syms=cand_syms,
                holding_days=int(h_days),
                sl_pct=float(sl_p),
                tp_pct=float(tp_p),
                trailing_pct=float(tr_p),
            )
            for tr in step_res["new_trades"]:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO trades
                    (portfolio_id, symbol, entry_day, exit_day, entry_px, exit_px, pnl, ret, reason)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        portfolio_id, tr["symbol"], tr["entry_day"], tr["exit_day"],
                        tr["entry_px"], tr["exit_px"], tr["pnl"], tr["ret"], tr["reason"],
                    ),
                )
            conn.execute(
                """
                INSERT OR REPLACE INTO daily_equity
                (portfolio_id, day, equity, cash, unsettled, market_value, positions_count, benchmark_close, is_historical_sim)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    portfolio_id, day, round(step_res["equity"], 2), round(step_res["cash"], 2),
                    round(step_res["unsettled"], 2), round(step_res["market_value"], 2),
                    int(step_res["positions_count"]), benchmark_close, int(hsim),
                ),
            )
            conn.execute(
                "UPDATE portfolios SET last_processed_day=?, engine_state_json=?, updated_utc=? WHERE portfolio_id=?",
                (day, json.dumps(eng.to_state_dict()), now, portfolio_id),
            )
            conn.commit()
        return {"status": "UPDATED", "portfolio_id": portfolio_id, "day": day, "equity": round(step_res["equity"], 2)}

    def snapshot_summary(self) -> dict[str, Any]:
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn:
            ports = conn.execute(
                "SELECT portfolio_id, role, model_or_strategy, holding_days, initial_capital, last_processed_day, status, is_historical_sim FROM portfolios ORDER BY role, portfolio_id"
            ).fetchall()
            out = []
            for pid, role, ms, hp, init_c, lday, st, hsim in ports:
                eq_rows = conn.execute("SELECT day, equity, cash, market_value, positions_count FROM daily_equity WHERE portfolio_id=? ORDER BY day", (pid,)).fetchall()
                tr_c = int(conn.execute("SELECT COUNT(*) FROM trades WHERE portfolio_id=?", (pid,)).fetchone()[0])
                last_eq = float(eq_rows[-1][1]) if eq_rows else float(init_c)
                out.append({
                    "portfolio_id": pid,
                    "role": role,
                    "model_or_strategy": ms,
                    "holding_days": int(hp),
                    "latest_day": lday,
                    "latest_equity": round(last_eq, 2),
                    "total_return_pct": round((last_eq / float(init_c) - 1.0) * 100.0, 2),
                    "latest_cash": round(float(eq_rows[-1][2]), 2) if eq_rows else float(init_c),
                    "open_positions": int(eq_rows[-1][4]) if eq_rows else 0,
                    "trades_count": tr_c,
                    "equity_days": len(eq_rows),
                    "status": st,
                    "is_historical_sim": bool(hsim),
                })
        return {"portfolios_count": len(out), "portfolios": out}
