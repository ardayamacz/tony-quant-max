"""XTONY V9.5.1 — Live Integration for the 6 New Experimental Challenger Shadow Portfolios.

Connects all 6 requested candidates into the SAME immutable ForwardArchiveV942 +
LivePortfolioLedgerV942 SQLite databases (preserving all existing 9 models, 103 legacy
portfolios, 45 BACKDATED_BOOTSTRAP rows, and 45 V9.4.3 LIVE_VALID rows):
  - XTONY_SCORE_V95_GA
  - COMBO_TOP3_PLUS_LOWVOL
  - COMBO_REGIME_ADAPTIVE_V95
  - ML_ELASTICNET_V95
  - ML_RIDGE_V95
  - LOW_VOL_20

NO candidate is promoted to Champion without statistical verification (BY FDR + DSR).
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNet, Ridge

from v89_research_engine import compute_signals_v89
from v90_research_engine import load_panel_v90
from v92_strategy_executor import compute_full_content_data_hash
from v941_live_core import CANONICAL_TOP_K
from v942_temporal_core import (
    ForwardArchiveV942,
    LivePortfolioLedgerV942,
    expected_completed_bist_session,
    mode_paths_v942,
    next_executable_bist_day,
    session_open_utc_iso,
)
from v95_research_engine import _cs_zscore, compute_extra_factors

CHALLENGER_CONFIGS = (
    ("CHAL_V951_SCORE_GA", "XTONY_SCORE_V95_GA", "STR_V951_GA_K5_H20", 20),
    ("CHAL_V951_TOP3_LOWVOL", "COMBO_TOP3_PLUS_LOWVOL", "STR_V951_T3LV_K5_H20", 20),
    ("CHAL_V951_REGIME_ADAPT", "COMBO_REGIME_ADAPTIVE_V95", "STR_V951_REG_K5_H20", 20),
    ("CHAL_V951_ML_ELASTICNET", "ML_ELASTICNET_V95", "STR_V951_ENET_K5_H20", 20),
    ("CHAL_V951_ML_RIDGE", "ML_RIDGE_V95", "STR_V951_RDG_K5_H20", 20),
    ("CHAL_V951_LOW_VOL_20", "LOW_VOL_20", "STR_V951_LV20_K5_H20", 20),
)


def run_v951_challengers_live(repo: Path) -> dict[str, Any]:
    t0 = time.time()
    paths = mode_paths_v942(repo, "live")
    panel = load_panel_v90(repo / "data" / "market.sqlite")
    O, H, L, C, V = panel["O"], panel["H"], panel["L"], panel["C"], panel["V"]
    bm_C = panel["bm_C"]
    n_days, n_syms = C.shape
    t_last = n_days - 1
    data_as_of = panel["dates"][t_last]

    exp_sess, cal_err = expected_completed_bist_session()
    if cal_err or not exp_sess or data_as_of != exp_sess:
        status = f"CALENDAR_ERROR:{cal_err}" if cal_err else ("STALE_DATA_SKIPPED" if data_as_of < str(exp_sess) else "INCOMPLETE_OR_FUTURE_SESSION_SKIPPED")
        out = {
            "version": "XTONY-V9.5.1-CHALLENGERS-LIVE",
            "status": status,
            "data_as_of": data_as_of,
            "expected_session": exp_sess,
            "groups_inserted": 0,
            "predictions_inserted": 0,
        }
        (repo / "output" / "xtony" / "v951_challengers_live.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return out

    full_hash = compute_full_content_data_hash(O, H, L, C, V)
    base_names, base_mats, _bs, _ = compute_signals_v89(panel)
    extra_mats = compute_extra_factors(panel)
    all_mats: dict[str, np.ndarray] = {}
    for k in base_names:
        all_mats[k] = np.asarray(base_mats[k], dtype=np.float32)
    for k, v in extra_mats.items():
        all_mats[k] = v
    z_mats = {k: _cs_zscore(v) for k, v in all_mats.items()}
    feat_names = sorted(z_mats.keys())

    # Strictly causal feature selection & model training ending at t_last - 10 - 5 (purge+embargo)
    tr_end = t_last - 15
    eval_ts = list(range(250, tr_end, 10))
    f_ics = []
    for fn in feat_names:
        m = z_mats[fn]
        ics_f = []
        for t in eval_ts[-60:]:
            ok = np.isfinite(O[t + 1]) & (O[t + 1] > 0) & np.isfinite(C[t + 10]) & (C[t + 10] > 0)
            if ok.sum() >= 25:
                y = C[t + 10, ok] / O[t + 1, ok] - 1.0
                v = spearmanr(m[t, ok], y).statistic
                if math.isfinite(v):
                    ics_f.append(float(v))
        f_ics.append((fn, float(np.mean(ics_f)) if ics_f else 0.0))
    f_ics.sort(key=lambda x: x[1], reverse=True)
    pool = [x[0] for x in f_ics[:10]]
    w_pos = np.asarray([max(x[1], 0.0) for x in f_ics[:10]], dtype=np.float64)
    w_pos = w_pos / w_pos.sum() if w_pos.sum() > 0 else np.ones(len(pool)) / len(pool)

    X_tr_l, y_tr_l = [], []
    for t in eval_ts[-80:]:
        ok = np.isfinite(O[t + 1]) & (O[t + 1] > 0) & np.isfinite(C[t + 10]) & (C[t + 10] > 0)
        if ok.sum() >= 25:
            X_tr_l.append(np.stack([z_mats[fn][t, ok] for fn in pool], axis=-1))
            y_tr_l.append(np.clip(C[t + 10, ok] / O[t + 1, ok] - 1.0, -0.4, 0.4))
    X_tr = np.vstack(X_tr_l)
    y_tr = np.concatenate(y_tr_l)

    ridge = Ridge(alpha=50.0).fit(X_tr, y_tr)
    enet = ElasticNet(alpha=0.002, l1_ratio=0.5, max_iter=1000).fit(X_tr, y_tr)

    # Current regime strictly from <= t_last
    ma60 = float(np.nanmean(bm_C[t_last - 59 : t_last + 1]))
    diff = (float(bm_C[t_last]) / ma60 - 1.0) if (math.isfinite(ma60) and ma60 > 0) else 0.0
    cur_regime = "BEAR" if diff <= -0.03 else ("BULL" if diff >= 0.03 else "SIDEWAYS")

    # Compute current score vector at t_last
    Xt = np.stack([z_mats[fn][t_last] for fn in pool], axis=-1)
    scores_now = {
        "XTONY_SCORE_V95_GA": np.clip(50.0 + 15.0 * np.sum(Xt * w_pos[None, :], axis=-1), 0.0, 100.0),
        "COMBO_TOP3_PLUS_LOWVOL": z_mats["OVEREXT_FILTER"][t_last] + z_mats["LOW_ATR_PCT"][t_last] + z_mats["EMA20_GT_EMA50"][t_last] + z_mats["LOW_VOL_20"][t_last],
        "COMBO_REGIME_ADAPTIVE_V95": (
            0.45 * z_mats["OVEREXT_FILTER"][t_last] + 0.30 * z_mats["LOW_ATR_PCT"][t_last] + 0.25 * z_mats["LOW_VOL_20"][t_last]
            if cur_regime == "BEAR"
            else 0.35 * z_mats["OVEREXT_FILTER"][t_last] + 0.25 * z_mats["LOW_ATR_PCT"][t_last] + 0.20 * z_mats["EMA20_GT_EMA50"][t_last] + 0.20 * z_mats["MACD_POS"][t_last]
        ),
        "ML_ELASTICNET_V95": enet.predict(Xt),
        "ML_RIDGE_V95": ridge.predict(Xt),
        "LOW_VOL_20": z_mats["LOW_VOL_20"][t_last],
    }

    # Strictly causal liquidity mask at t_last
    dv = np.nanmean(C[t_last - 19 : t_last + 1] * V[t_last - 19 : t_last + 1], axis=0)
    liq_ok = np.isfinite(C[t_last]) & (C[t_last] > 0) & np.isfinite(dv) & (dv > 0)

    # Record created_utc STRICTLY AFTER training & prediction generation finish
    post_train_utc = datetime.now(timezone.utc).isoformat()
    first_exec_day = next_executable_bist_day(data_as_of, post_train_utc)
    first_exec_open_utc = session_open_utc_iso(first_exec_day)
    train_end_day = panel["dates"][tr_end]
    data_version = f"MARKET_SQLITE_{data_as_of}_{n_syms}SYMS"

    farch = ForwardArchiveV942(paths["forward_archive_db"])
    ledger = LivePortfolioLedgerV942(paths["portfolio_db"])

    groups_ins = 0
    preds_ins = 0
    picks_summary = {}
    for pid, mname, sid, hp in CHALLENGER_CONFIGS:
        full_pid = f"LIVE_{pid}"
        ledger.register_portfolio(
            portfolio_id=full_pid,
            role="CHALLENGER",
            model_name=mname,
            strategy_id=sid,
            mode="live",
            holding_days=hp,
            top_k=CANONICAL_TOP_K,
            status="EXPERIMENTAL_SHADOW_ONLY",
        )
        sc = np.asarray(scores_now[mname], dtype=np.float64)
        ok = liq_ok & np.isfinite(sc)
        idxs = np.where(ok)[0]
        ord_i = np.argsort(-sc[idxs], kind="mergesort")[:CANONICAL_TOP_K]
        cands = [{"symbol": panel["syms"][int(idxs[i])], "score": round(float(sc[idxs[i]]), 6), "rank": r + 1} for r, i in enumerate(ord_i)]
        gres = farch.archive_group_atomic(
            archive_date=data_as_of,
            first_executable_day=first_exec_day,
            model_name=mname,
            model_id=f"{mname}_{train_end_day}",
            model_train_end_day=train_end_day,
            strategy_id=sid,
            candidates=cands,
            data_hash=full_hash,
            mode="live",
            horizon=hp,
            top_k=CANONICAL_TOP_K,
            created_utc=post_train_utc,
            live_status="LIVE_VALID",
            model_version="V9.5.1",
            data_version=data_version,
        )
        if gres["status"] == "INSERTED":
            groups_ins += 1
            preds_ins += int(gres["inserted"])
        picks_summary[mname] = {"portfolio_id": full_pid, "horizon": hp, "status": gres["status"], "top_5": cands}

    fa_sum = farch.summary("live")
    cc_sum = ledger.snapshot_summary()
    out = {
        "version": "XTONY-V9.5.1-CHALLENGERS-LIVE",
        "status": "OK",
        "generated_utc": post_train_utc,
        "data_as_of": data_as_of,
        "expected_session": exp_sess,
        "train_end_day": train_end_day,
        "first_executable_day": first_exec_day,
        "first_executable_open_utc": first_exec_open_utc,
        "current_regime": cur_regime,
        "train_selected_pool": pool,
        "groups_inserted": groups_ins,
        "predictions_inserted": preds_ins,
        "challengers": picks_summary,
        "forward_archive_live": fa_sum,
        "total_live_portfolios": cc_sum["portfolios_count"],
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (repo / "output" / "xtony" / "v951_challengers_live.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_v951_challengers_live(Path(__file__).resolve().parent)
    print(f"[V9.5.1 CHALLENGERS LIVE] DONE in {res.get('elapsed_seconds', 0)}s | status={res['status']} | "
          f"as_of={res['data_as_of']} -> exec={res.get('first_executable_day')} | "
          f"groups_ins={res['groups_inserted']} | preds_ins={res['predictions_inserted']} | "
          f"total_LIVE_VALID={res.get('forward_archive_live', {}).get('live_valid_predictions')} | "
          f"integrity_ok={res.get('forward_archive_live', {}).get('integrity', {}).get('ok')}")
