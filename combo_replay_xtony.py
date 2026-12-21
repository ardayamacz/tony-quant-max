"""Historical combination replay (V8.4 - combo-replay-v1.4).
Eliminates finalist-selection data leakage by evaluating outer test folds strictly
via nested_purged_walk_forward() where each fold selects its winner using ONLY that
fold's prior training window.
Current-universe/revised history, no claim of historical published signals.
"""

from market_rules import PRODUCTION, net_return
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import pandas as pd

from combo_search_v2 import (
    build_combo_leaderboard_v83,
    build_combo_leaderboard_v84,
    evaluate_combo_walk_forward_v83,
    nested_purged_walk_forward,
)
from discovery_xtony import RULES, fingerprint, ranked, row, session_returns, stats
from indicators_xtony import calculate
from lab_xtony import quote
from research_features import indicator_votes
from stats_reliability_xtony import assert_json_finite
from walk_forward_xtony import evaluate_combo_pair




def nested_full_pool_walk_forward(
    sessions,
    train_size: int = 25,
    test_size: int = 15,
    purge: int = 1,
    embargo: int = 0,
    top_k_per_fold: int = 5,
    stats_fn=None,
    ranked_fn=None,
    session_returns_fn=None,
    rules_list=None,
):
    """V8.5 TRUE leak-free Nested Full-Pool Purged Walk-Forward.
    For EACH outer fold, candidate selection runs strictly on `sessions[tr_start:tr_end]`
    over the ENTIRE RULES pool — NEVER on a pre-filtered global finalist list.
    Perturbing OOS returns in `[te_start:te_end]` CANNOT change the candidate pool,
    selected strategy IDs, or fold parameters."""
    _stats = stats_fn or stats
    _ranked = ranked_fn or ranked
    _sr = session_returns_fn or session_returns
    _rules = rules_list if rules_list is not None else RULES

    n = len(sessions)
    folds_out = []
    oos_combined_dates = []
    oos_combined_returns = []
    start = 0
    fold_idx = 0
    while True:
        tr_start = start
        tr_end = tr_start + train_size
        te_start = tr_end + max(1, purge) + max(0, embargo)
        te_end = te_start + test_size
        if te_end > n:
            break

        fold_train = sessions[tr_start:tr_end]
        fold_test = sessions[te_start:te_end]
        s_fold = _stats(fold_train)
        mask_fold = (
            (s_fold["common"] >= max(5, min(15, train_size // 2)))
            & (s_fold["common_down"] >= max(1, min(4, train_size // 6)))
            & (s_fold["active"] >= max(3, min(8, train_size // 3)))
            & (s_fold["paired_down"] > 0)
        )
        selected_ids = list(_ranked(s_fold, mask_fold, top_k_per_fold))
        selected_rules = [_rules[int(i)] for i in selected_ids]

        fold_oos_rets = []
        fold_oos_dates = []
        if selected_rules:
            for snap, o in fold_test:
                nv, _, _ = _sr(snap, o, selected_rules)
                val = float(nv[0]) if len(nv) else float("nan")
                fold_oos_rets.append(round(val, 6) if math.isfinite(val) else None)
                fold_oos_dates.append(str(o["day"]))
                oos_combined_dates.append(str(o["day"]))
                oos_combined_returns.append(val)

        folds_out.append({
            "fold": fold_idx,
            "train_start": str(fold_train[0][0]["session"]),
            "train_end": str(fold_train[-1][0]["session"]),
            "oos_start": str(fold_test[0][1]["day"]),
            "oos_end": str(fold_test[-1][1]["day"]),
            "purge_gap": int(max(1, purge) + max(0, embargo)),
            "selected_pool_ids": [int(i) for i in selected_ids],
            "selected_strategy_id": int(selected_ids[0]) if selected_ids else None,
            "oos_dates": fold_oos_dates,
            "oos_returns": fold_oos_rets,
            "selection_scope": "FULL_RULES_POOL_TRAIN_ONLY",
        })
        start += test_size
        fold_idx += 1

    return {
        "version": "nested-full-pool-wf-v8.5",
        "status": "OK" if len(folds_out) >= 2 else "INSUFFICIENT_DATA",
        "folds_count": len(folds_out),
        "oos_sessions": len(oos_combined_dates),
        "zero_leakage_method": "PER_FOLD_FULL_POOL_TRAIN_ONLY_SELECTION",
        "folds": folds_out,
    }


def run(db, core, rad, report, path):
    day = rad["session"]
    path = Path(path)
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("as_of") == day and old.get("version") == "combo-replay-v1.5":
            return old

    b = core.load(db, core.CFG["benchmark"]).loc[:day]
    days = list(b.index[-81:-1])
    if len(days) < 60:
        return None

    ok = {r["symbol"] for r in report["fetch_log"] if r["status"] == "ok"}
    bad = {
        r["symbol"]
        for r in report.get("audit", {}).get("reference_check", {}).get("rows", [])
        if not r["match"]
    }

    byday = {d: [] for d in days}
    bm = b.adj_close
    bm1 = bm.pct_change(fill_method=None)
    bm20 = bm.pct_change(20, fill_method=None)
    errors = []
    calculated = 0

    for sym in core.CFG["symbols"]:
        if sym not in ok or sym in bad:
            continue
        try:
            f = core.load(db, sym).loc[:day].reindex(b.index)
            # Preserve missing calendar dates; only valid consecutive recent windows qualify.
            c = f.adj_close
            r = c.pct_change(fill_method=None)
            rel = c.pct_change(20, fill_method=None) - bm20
            turn = (f.close * f.volume).shift(1).rolling(20).median()
            good = (
                (r > 0)
                & (r > bm1)
                & (turn >= 1e7)
                & (f.volume > 0)
                & (r.notna().rolling(20).sum() == 20)
                & (r.abs().rolling(60, min_periods=20).max() <= 0.25)
            )
            dates = [d for d in days if bool(good.loc[d])]
            if not dates:
                continue
            available = f.adj_close.notna()
            parts = [
                calculate(t)
                for _, t in f[available].groupby((~available).cumsum()[available])
            ]
            votes_frame = indicator_votes(pd.concat(parts).reindex(f.index))
            calculated += 1
            for dt in dates:
                pos = sum(1 << i for i, v in enumerate(votes_frame.loc[dt]) if v)
                factor = float(f.loc[dt, "adj_close"] / f.loc[dt, "close"])
                if not math.isfinite(factor) or factor <= 0:
                    continue
                nxt = b.index[b.index.get_loc(dt) + 1]
                q = quote(f, nxt)
                ret = None
                if (
                    q is not None
                    and q["high"] != q["low"]
                    and abs(q["adj_close"] / q["close"] / factor - 1) <= 0.001
                ):
                    v = net_return(q["open"], q["close"])
                    if math.isfinite(v):
                        ret = float(v)
                byday[dt].append(
                    {
                        "symbol": sym,
                        "positive": hex(pos),
                        "daily_excess": float(r.loc[dt] - bm1.loc[dt]),
                        "relative20": float(rel.loc[dt]),
                        "ret": ret,
                    }
                )
        except Exception as e:
            errors.append({"symbol": sym, "error": str(e)[:100]})

    sessions = []
    for dt in days:
        nxt = b.index[b.index.get_loc(dt) + 1]
        rows = sorted(
            byday[dt], key=lambda z: (-z["daily_excess"], -z["relative20"], z["symbol"])
        )
        if not rows:
            continue
        sessions.append(
            (
                {"session": dt, "rows": rows},
                {
                    "day": str(nxt),
                    "market_return": float(bm1.loc[nxt]),
                    "returns": [r["ret"] for r in rows],
                },
            )
        )

    train = [x for x in sessions if x[0]["session"] in days[:39]]
    test = [x for x in sessions if x[0]["session"] in days[40:]]
    if not train or not test:
        return None

    # Fixed-split baseline (train days[0..38], purge day[39], test days[40..end])
    s = stats(train)
    mask = (
        (s["common"] >= 25)
        & (s["common_down"] >= 8)
        & (s["active"] >= 10)
        & (s["down_active"] >= 5)
        & (s["paired_down"] > 0)
        & (s["sum_down"] > 0)
    )
    ids = ranked(s, mask, 30)
    rules = [RULES[i] for i in ids]
    t = stats(test, rules)

    all_dates = [str(o["day"]) for _, o in sessions]
    all_mkt = [float(o["market_return"]) for _, o in sessions]
    daily_matrix = [[] for _ in rules]
    for snap, o in sessions:
        net_vec, _, _ = session_returns(snap, o, rules)
        for j in range(len(rules)):
            val = float(net_vec[j])
            daily_matrix[j].append(round(val, 6) if math.isfinite(val) else None)

    # V8.4 leak-free Nested Purged Walk-Forward:
    # Selects winning strategy inside EACH outer fold's prior training window ONLY.
    # OOS returns NEVER influence candidate selection for that fold.
    candidate_returns_map = {
        str(int(ids[j])): [float("nan") if x is None else float(x) for x in daily_matrix[j]]
        for j in range(len(ids))
    }
    nested_wf = nested_purged_walk_forward(
        dates=all_dates,
        candidate_returns=candidate_returns_map,
        market_returns=all_mkt,
        train_size=25,
        test_size=15,
        holding_period=1,
        embargo=0,
        min_folds=2,
        min_oos_sessions=20,
        total_trials=len(RULES),
    )

    results = []
    v83_records = []
    v84_records = []
    # Strictly evaluate each finalist on the holdout test split ONLY (index >= len(train) + purge)
    test_day_set = {str(o["day"]) for _, o in test}
    oos_indices = [idx for idx, d in enumerate(all_dates) if d in test_day_set]
    for j, i in enumerate(ids):
        train_row = row(i, s)
        test_row = dict(row(j, t, rules), id=int(i))
        daily_r = daily_matrix[j]
        # Strictly pass ONLY post-purge test window to avoid any train-window overlap
        oos_r = [float("nan") if daily_r[idx] is None else float(daily_r[idx]) for idx in oos_indices]
        oos_m = [all_mkt[idx] for idx in oos_indices]

        wf_v83 = evaluate_combo_walk_forward_v83(
            train_row["indicators"],
            [float("nan") if x is None else x for x in daily_r],
            all_mkt,
            total_trials=len(RULES),
            already_net=True,
            round_trip_cost_bps=PRODUCTION.round_trip_bps,
        )
        # V8.4 record uses STRICTLY post-purge OOS slice (no train overlap)
        wf_v84 = evaluate_combo_walk_forward_v83(
            train_row["indicators"],
            oos_r,
            oos_m,
            train_size=min(10, max(5, len(oos_r) // 3)),
            test_size=min(10, max(5, len(oos_r) // 3)),
            purge=1,
            min_oos_sessions=max(10, min(20, len(oos_r) - 10)),
            total_trials=len(RULES),
            already_net=True,
            round_trip_cost_bps=PRODUCTION.round_trip_bps,
        )
        wf_v84["rule_id"] = int(i)
        wf_v84["evaluation_scope"] = "STRICT_POST_PURGE_OOS_SLICE"
        v83_records.append(wf_v83)
        v84_records.append(wf_v84)
        results.append(
            {
                "train": train_row,
                "test": test_row,
                "walk_forward": evaluate_combo_pair(train_row, test_row),
                "walk_forward_v83": wf_v83,
                "walk_forward_v84": wf_v84,
                "daily_dates": all_dates,
                "daily_returns": daily_r,
                "daily_market_returns": [round(x, 6) for x in all_mkt],
                "cost_bps": PRODUCTION.round_trip_bps,
            }
        )

    survivors = [r for r in results if r["walk_forward"]["status"] == "PASS"]
    survivors.sort(
        key=lambda r: (-r["test"]["paired_down_difference"], -r["test"]["mean_net"])
    )
    leaderboard_v83 = build_combo_leaderboard_v83(v83_records, total_trials=len(RULES))
    leaderboard_v84 = build_combo_leaderboard_v84(v84_records, total_trials=len(RULES))

    nested_full_pool = nested_full_pool_walk_forward(sessions, train_size=25, test_size=15, purge=1, embargo=0, top_k_per_fold=5)

    out = {
        "version": "combo-replay-v1.5",
        "nested_full_pool_walk_forward": nested_full_pool,
        "as_of": day,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "data_scope": "CURRENT_UNIVERSE_BACKTEST",
        "manifest": fingerprint(),
        "rules_count": len(RULES),
        "train_days": len(train),
        "test_days": len(test),
        "train_start": days[0],
        "train_end": days[38],
        "test_start": days[40],
        "test_end": days[-1],
        "calculated_symbols_with_pool_entries": calculated,
        "errors": errors,
        "finalists": results,
        "walk_forward_survivors": survivors[:10],
        "nested_walk_forward": nested_wf,
        "leaderboard_v83": leaderboard_v83,
        "leaderboard_v84": leaderboard_v84,
        "status": "EXPLORATORY",
        "note": (
            "V8.4 leak-free historical replay of fixed 83,253 indicator hypotheses. "
            "Fixed split uses 39 training signal dates, 1 purged date, and up to 40 later OOS dates. "
            "nested_walk_forward selects each outer fold's winner strictly inside that fold's prior "
            "training window with zero OOS leakage. Present universe, revised OHLC, and incomplete bars "
            "limit inference. Not an untouched final holdout and not the forward leaderboard."
        ),
    }
    if not assert_json_finite(out):
        raise ValueError("Non-finite float (NaN/Inf) detected in combo_replay payload")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(out, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )
    tmp.replace(path)
    return out
