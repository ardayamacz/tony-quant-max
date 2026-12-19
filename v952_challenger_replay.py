"""XTONY V9.5.2 — 30-Session Isolated End-to-End Replay for ALL 6 Challengers.

Proves the complete production chain in isolated `data/replay_v952_*.sqlite` DBs:
Data -> Causal Model Train -> Predict -> ForwardArchiveV942 -> DB-Verified Order ->
CanonicalPortfolioV91 -> Position -> Exit -> Matured Outcome -> SHA-256 Hash Chain.
NEVER touches `live_*` databases.
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import ElasticNet, Ridge

from v89_research_engine import compute_signals_v89
from v90_research_engine import load_panel_v90
from v92_strategy_executor import compute_full_content_data_hash
from v941_live_core import CANONICAL_TOP_K
from v942_temporal_core import ForwardArchiveV942, LivePortfolioLedgerV942
from v95_research_engine import _cs_zscore, compute_extra_factors

REPLAY_CHALLENGERS = (
    ("REPLAY_V952_LOW_VOL_20", "LOW_VOL_20", "STR_V952_LV20_K5_H20", 20),
    ("REPLAY_V952_TOP3_LOWVOL", "COMBO_TOP3_PLUS_LOWVOL", "STR_V952_T3LV_K5_H20", 20),
    ("REPLAY_V952_REGIME_ADAPT", "COMBO_REGIME_ADAPTIVE_V95", "STR_V952_REG_K5_H20", 20),
    ("REPLAY_V952_IC_WEIGHTED", "IC_WEIGHTED_V952", "STR_V952_ICW_K5_H20", 20),
    ("REPLAY_V952_ML_ELASTICNET", "ML_ELASTICNET_V95", "STR_V952_ENET_K5_H20", 20),
    ("REPLAY_V952_ML_RIDGE", "ML_RIDGE_V95", "STR_V952_RDG_K5_H20", 20),
)


def run_replay_30(repo: Path, n_sessions: int = 30) -> dict[str, Any]:
    t0 = time.time()
    fa_db = repo / "data" / "replay_v952_forward_archive.sqlite"
    cc_db = repo / "data" / "replay_v952_champion_challenger.sqlite"
    for p in (fa_db, cc_db):
        if p.exists():
            p.unlink()

    panel = load_panel_v90(repo / "data" / "market.sqlite")
    O, H, L, C, V = panel["O"], panel["H"], panel["L"], panel["C"], panel["V"]
    bm_C = panel["bm_C"]
    dates, syms = panel["dates"], panel["syms"]
    n_days, n_syms = C.shape
    full_hash = compute_full_content_data_hash(O, H, L, C, V)

    base_names, base_mats, _bs, _ = compute_signals_v89(panel)
    extra_mats = compute_extra_factors(panel)
    all_mats: dict[str, np.ndarray] = {}
    for k in base_names:
        all_mats[k] = np.asarray(base_mats[k], dtype=np.float32)
    for k, v in extra_mats.items():
        all_mats[k] = v
    z_mats = {k: _cs_zscore(v) for k, v in all_mats.items()}
    pool = ["LOW_VOL_20", "OVEREXT_FILTER", "LOW_ATR_PCT", "EMA20_GT_EMA50", "MACD_POS", "VOL_PRICE_DIV", "CMF_POS"]

    regime = np.full(n_days, "SIDEWAYS", dtype=object)
    for t in range(60, n_days):
        ma60 = float(np.nanmean(bm_C[t - 59 : t + 1]))
        if math.isfinite(ma60) and ma60 > 0 and math.isfinite(bm_C[t]):
            diff = bm_C[t] / ma60 - 1.0
            regime[t] = "BEAR" if diff <= -0.03 else ("BULL" if diff >= 0.03 else "SIDEWAYS")

    farch = ForwardArchiveV942(fa_db)
    ledger = LivePortfolioLedgerV942(cc_db)
    for pid, mname, sid, hp in REPLAY_CHALLENGERS:
        ledger.register_portfolio(pid, "CHALLENGER", mname, sid, "replay", holding_days=hp, top_k=CANONICAL_TOP_K, status="EXPERIMENTAL_SHADOW_ONLY")

    start_t = n_days - n_sessions
    ridge = enet = None
    w_ic = np.ones(len(pool)) / len(pool)
    groups_ins = preds_ins = orders_tot = outcomes_ins = rejected_tot = 0

    for t in range(start_t, n_days):
        t_sig = t - 1
        d_sig, d_exec = dates[t_sig], dates[t]

        # Retrain causally every 10 sessions with strict purge+embargo (15 sessions before t_sig)
        if ridge is None or (t - start_t) % 10 == 0:
            tr_end = t_sig - 15
            X_l, y_l = [], []
            for ts in range(max(250, tr_end - 400), tr_end, 10):
                ok = np.isfinite(O[ts + 1]) & (O[ts + 1] > 0) & np.isfinite(C[ts + 10]) & (C[ts + 10] > 0)
                if ok.sum() >= 25:
                    X_l.append(np.stack([z_mats[fn][ts, ok] for fn in pool], axis=-1))
                    y_l.append(np.clip(C[ts + 10, ok] / O[ts + 1, ok] - 1.0, -0.4, 0.4))
            X_tr, y_tr = np.vstack(X_l), np.concatenate(y_l)
            ridge = Ridge(alpha=100.0).fit(X_tr, y_tr)
            enet = ElasticNet(alpha=0.002, l1_ratio=0.5, max_iter=1000).fit(X_tr, y_tr)
            train_end_day = dates[tr_end]

        Xt = np.stack([z_mats[fn][t_sig] for fn in pool], axis=-1)
        scores = {
            "LOW_VOL_20": z_mats["LOW_VOL_20"][t_sig],
            "COMBO_TOP3_PLUS_LOWVOL": z_mats["OVEREXT_FILTER"][t_sig] + z_mats["LOW_ATR_PCT"][t_sig] + z_mats["EMA20_GT_EMA50"][t_sig] + z_mats["LOW_VOL_20"][t_sig],
            "COMBO_REGIME_ADAPTIVE_V95": (
                0.45 * z_mats["OVEREXT_FILTER"][t_sig] + 0.30 * z_mats["LOW_ATR_PCT"][t_sig] + 0.25 * z_mats["LOW_VOL_20"][t_sig]
                if regime[t_sig] == "BEAR"
                else 0.35 * z_mats["OVEREXT_FILTER"][t_sig] + 0.25 * z_mats["LOW_ATR_PCT"][t_sig] + 0.20 * z_mats["EMA20_GT_EMA50"][t_sig] + 0.20 * z_mats["MACD_POS"][t_sig]
            ),
            "IC_WEIGHTED_V952": np.clip(50.0 + 15.0 * (Xt @ w_ic), 0.0, 100.0),
            "ML_ELASTICNET_V95": enet.predict(Xt),
            "ML_RIDGE_V95": ridge.predict(Xt),
        }
        dv = np.nanmean(C[t_sig - 19 : t_sig + 1] * V[t_sig - 19 : t_sig + 1], axis=0)
        liq_ok = np.isfinite(C[t_sig]) & (C[t_sig] > 0) & np.isfinite(dv) & (dv > 0)

        for pid, mname, sid, hp in REPLAY_CHALLENGERS:
            sc = np.asarray(scores[mname], dtype=np.float64)
            ok = liq_ok & np.isfinite(sc)
            idxs = np.where(ok)[0]
            ord_i = np.argsort(-sc[idxs], kind="mergesort")[:CANONICAL_TOP_K]
            cands = [{"symbol": syms[int(idxs[i])], "score": round(float(sc[idxs[i]]), 6), "rank": r + 1} for r, i in enumerate(ord_i)]
            gres = farch.archive_group_atomic(
                archive_date=d_sig, first_executable_day=d_exec, model_name=mname,
                model_id=f"{mname}_{train_end_day}", model_train_end_day=train_end_day,
                strategy_id=sid, candidates=cands, data_hash=full_hash,
                mode="replay", horizon=hp, top_k=CANONICAL_TOP_K,
                created_utc=datetime.now(timezone.utc).isoformat(),
                live_status="REPLAY_SIM", model_version="V9.5.2",
                data_version=f"MARKET_SQLITE_{d_sig}_{n_syms}SYMS",
            )
            if gres["status"] == "INSERTED":
                groups_ins += 1
                preds_ins += int(gres["inserted"])

            orders = farch.get_executable_orders_verified(d_exec, mname, "replay", allow_replay=True)
            orders_tot += len(orders)
            bm_c = float(bm_C[t]) if math.isfinite(bm_C[t]) else None
            res = ledger.step_verified_from_archive(
                portfolio_id=pid, archive=farch, t=t, dates=dates, syms=syms,
                O=O, H=H, L=L, C=C, candidate_orders=orders,
                execution_timing="REPLAY_SIM", benchmark_close=bm_c,
            )
            rejected_tot += int(res.get("rejected", 0))

        outcomes_ins += farch.resolve_matured_outcomes(panel, as_of_idx=t)

    fa_sum = farch.summary("replay")
    cc_sum = ledger.snapshot_summary()
    out = {
        "version": "XTONY-V9.5.2-REPLAY-30",
        "is_historical_sim": True,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "sessions": n_sessions,
        "replay_start": dates[start_t],
        "replay_end": dates[-1],
        "groups_inserted": groups_ins,
        "predictions_inserted": preds_ins,
        "orders_matched": orders_tot,
        "orders_rejected_audit": rejected_tot,
        "outcomes_inserted": outcomes_ins,
        "forward_archive_replay": fa_sum,
        "champion_challenger_replay": cc_sum,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (repo / "output" / "xtony" / "v952_replay_30.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_replay_30(Path(__file__).resolve().parent, n_sessions=30)
    print(f"[V9.5.2 REPLAY 30] DONE in {res['elapsed_seconds']}s | groups={res['groups_inserted']} | preds={res['predictions_inserted']} | orders={res['orders_matched']} | outcomes={res['outcomes_inserted']} | rej={res['orders_rejected_audit']} | integrity_ok={res['forward_archive_replay']['integrity']['ok']}")
    for p in res["champion_challenger_replay"]["portfolios"]:
        print(f"  {p['portfolio_id']:28s}: {p['latest_equity']:,.2f} ({p['total_return_pct']:+.2f}%) trades={p['trades_count']} open={p['open_positions']}")
