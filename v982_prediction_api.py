"""XTONY QUANT MAX V9.8.2 — P0-01: Outcome-Free Centralized Prediction API.

Guarantees by construction that prediction universe, row count, probabilities,
rankings, and Top-K decisions NEVER depend on future outcome arrays.
Outcome masking happens strictly downstream inside `evaluate_predictions()`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PredictionFrame:
    t_idx: np.ndarray
    s_idx: np.ndarray
    score: np.ndarray
    rank_pct: np.ndarray
    prediction_count: int
    timestamp_utc: str
    mode: str


def predict_universe(
    model: Any,
    X_features: np.ndarray,
    t_idx: np.ndarray,
    s_idx: np.ndarray,
    timestamp_utc: str,
    mode: str = "INFERENCE",
    is_classifier: bool = False,
) -> PredictionFrame:
    """Generates predictions on 100% of the provided eligible universe.

    Accepts NO labels, NO future returns, and NO outcome masks.
    """
    n_rows = int(X_features.shape[0])
    if n_rows != len(t_idx) or n_rows != len(s_idx):
        raise ValueError("X_features, t_idx, and s_idx lengths must match.")
    X_clean = np.nan_to_num(X_features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    if is_classifier:
        raw = model.predict_proba(X_clean)[:, 1].astype(np.float64)
    else:
        raw = np.asarray(model.predict(X_clean), dtype=np.float64)
    if len(raw) != n_rows:
        raise RuntimeError("Model returned mismatched prediction count.")
    rank_pct = pd.Series(raw).groupby(t_idx).rank(pct=True).values - 0.5
    return PredictionFrame(
        t_idx=t_idx.copy(),
        s_idx=s_idx.copy(),
        score=raw,
        rank_pct=rank_pct.astype(np.float64),
        prediction_count=n_rows,
        timestamp_utc=timestamp_utc,
        mode=mode,
    )


def select_topk(pred: PredictionFrame, k: int = 10) -> dict[int, list[int]]:
    """Selects Top-K symbol indices per day strictly from outcome-free predictions."""
    df = pd.DataFrame({"t": pred.t_idx, "s": pred.s_idx, "sc": pred.score})
    out: dict[int, list[int]] = {}
    for t_val, g in df.groupby("t", sort=True):
        top = g.sort_values("sc", ascending=False).iloc[:k]["s"].astype(int).tolist()
        out[int(t_val)] = top
    return out


def evaluate_predictions(
    pred: PredictionFrame,
    outcome_gross_mat: np.ndarray,
    bm_ret_vec: np.ndarray,
    cost_rt: float = 0.0025,
) -> dict[str, Any]:
    """Attaches future outcomes strictly AFTER prediction & ranking are frozen."""
    y_g = outcome_gross_mat[pred.t_idx, pred.s_idx]
    bm = bm_ret_vec[pred.t_idx]
    valid_mask = np.isfinite(y_g) & np.isfinite(bm)
    n_total = pred.prediction_count
    n_valid = int(np.sum(valid_mask))
    n_missing = n_total - n_valid
    coverage = n_valid / max(1, n_total)

    df = pd.DataFrame({
        "t": pred.t_idx[valid_mask],
        "s": pred.s_idx[valid_mask],
        "sc": pred.score[valid_mask],
        "yg": y_g[valid_mask],
        "yn": y_g[valid_mask] - cost_rt,
        "bm": bm[valid_mask],
    })
    top1_np, top3_np, top5_np, top10_np = [], [], [], []
    dn_top5_np = []
    daily_ic = []
    for _, g in df.groupby("t", sort=True):
        if len(g) < 10:
            continue
        if g["sc"].std() > 1e-12 and g["yn"].std() > 1e-12:
            daily_ic.append(float(g["sc"].corr(g["yn"], method="spearman")))
        gs = g.sort_values("sc", ascending=False)
        bm_v = float(gs["bm"].iloc[0])
        top1_np.append(float((gs.iloc[:1]["yn"] > 0).mean()))
        top3_np.append(float((gs.iloc[:3]["yn"] > 0).mean()))
        top5_np.append(float((gs.iloc[:5]["yn"] > 0).mean()))
        top10_np.append(float((gs.iloc[:10]["yn"] > 0).mean()))
        if bm_v < 0:
            dn_top5_np.append(float((gs.iloc[:5]["yn"] > 0).mean()))
    return {
        "prediction_count": n_total,
        "settled_count": n_valid,
        "missing_outcome_count": n_missing,
        "outcome_coverage_pct": round(coverage * 100.0, 2),
        "mean_spearman_ic": round(float(np.mean(daily_ic)) if daily_ic else 0.0, 4),
        "top1_net_pos_pct": round(float(np.mean(top1_np) * 100.0) if top1_np else 0.0, 2),
        "top3_net_pos_pct": round(float(np.mean(top3_np) * 100.0) if top3_np else 0.0, 2),
        "top5_net_pos_pct": round(float(np.mean(top5_np) * 100.0) if top5_np else 0.0, 2),
        "top10_net_pos_pct": round(float(np.mean(top10_np) * 100.0) if top10_np else 0.0, 2),
        "down_top5_net_pos_pct": round(float(np.mean(dn_top5_np) * 100.0) if dn_top5_np else 0.0, 2),
    }
