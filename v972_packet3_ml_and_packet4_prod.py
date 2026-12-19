"""XTONY QUANT MAX V9.7.2 — PAKET 3 (120-Config Real ML Hyperparameter Search, Zero OOS Skipping)
& PAKET 4 (Dynamic Live Session Resolver — NO Hardcoded Date — + 40-Row v957 Timestamp Audit)."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

import lightgbm as lgb
import xgboost as xgb

import v960_alpha_ml_and_perf as v60
from v967_aligned_lab import compute_aligned_labels
from v968_core_and_research import build_prediction_matrix
from v970_daily_divergence_and_indicators import compute_extra_indicators

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def resolve_last_completed_bist_session(now_utc: dt.datetime | None = None) -> str:
    """Dynamically resolves the most recent completed BIST weekday session (NO hardcoded date!)."""
    if now_utc is None:
        now_utc = dt.datetime.now(dt.timezone.utc)
    # BIST closes ~15:10 UTC (18:10 TRT)
    d = now_utc.date()
    if now_utc.hour < 16:
        d = d - dt.timedelta(days=1)
    while d.weekday() >= 5:  # Skip Saturday (5) and Sunday (6)
        d = d - dt.timedelta(days=1)
    return d.strftime("%Y-%m-%d")


def audit_v957_40_timestamps() -> dict[str, Any]:
    """Independently audits all 40 v957_challengers_forward rows for TRUE_FORWARD timestamp validity."""
    con = sqlite3.connect(f"file:{DATA_DIR / 'v957_challengers_forward.sqlite'}?mode=ro", uri=True)
    rows = con.execute("SELECT id, model_name, symbol, signal_day, first_executable_day, created_utc, status FROM challenger_forecasts").fetchall()
    con.close()
    valid_pre_open = 0
    invalid_post_open = 0
    for fid, mname, sym, sday, fday, cutc, status in rows:
        # BIST opens 07:00 UTC (10:00 TRT) on first_executable_day
        open_dt = dt.datetime.fromisoformat(f"{fday}T07:00:00+00:00")
        c_dt = dt.datetime.fromisoformat(cutc.replace("Z", "+00:00"))
        if c_dt < open_dt:
            valid_pre_open += 1
        else:
            invalid_post_open += 1
    return {
        "total_rows": len(rows),
        "verified_pre_open_true_forward": valid_pre_open,
        "invalid_post_open": invalid_post_open,
        "bist_open_utc_cutoff": "07:00:00+00:00 (10:00 TRT)",
    }


def build_120_ml_configs() -> list[tuple[str, str, dict[str, Any], Any]]:
    """Generates exactly 120 meaningful hyperparameter configs (20 per family x 6 families)."""
    cfgs: list[tuple[str, str, dict[str, Any], Any]] = []
    # 1. LogisticRegression (20 configs)
    for i, c in enumerate(np.logspace(-4, 0, 20)):
        c_f = float(round(c, 6))
        cfgs.append(("LOGISTIC", f"LOG_C{i:02d}_{c_f}", {"C": c_f}, lambda s, c_=c_f: LogisticRegression(C=c_, max_iter=150)))
    # 2. RandomForest (20 configs)
    rf_grid = [(d, l, n) for d in [4, 6, 8, 10, 12] for l in [30, 60, 100, 150] for n in [60]][:20]
    for i, (d, l, n) in enumerate(rf_grid):
        cfgs.append(("RANDOM_FOREST", f"RF_d{d}_l{l}_n{n}", {"max_depth": d, "min_samples_leaf": l, "n_estimators": n},
                     lambda s, d_=d, l_=l, n_=n: RandomForestClassifier(n_estimators=n_, max_depth=d_, min_samples_leaf=l_, n_jobs=-1, random_state=s)))
    # 3. ExtraTrees (20 configs)
    et_grid = [(d, l, n) for d in [4, 6, 8, 10, 12] for l in [30, 60, 100, 150] for n in [60]][:20]
    for i, (d, l, n) in enumerate(et_grid):
        cfgs.append(("EXTRA_TREES", f"ET_d{d}_l{l}_n{n}", {"max_depth": d, "min_samples_leaf": l, "n_estimators": n},
                     lambda s, d_=d, l_=l, n_=n: ExtraTreesClassifier(n_estimators=n_, max_depth=d_, min_samples_leaf=l_, n_jobs=-1, random_state=s)))
    # 4. HistGradientBoosting (20 configs)
    hgb_grid = [(d, lr, l2) for d in [3, 4, 5, 6] for lr in [0.02, 0.05, 0.08, 0.12, 0.18] for l2 in [1.0]][:20]
    for i, (d, lr, l2) in enumerate(hgb_grid):
        cfgs.append(("HIST_GBM", f"HGB_d{d}_lr{lr}", {"max_depth": d, "learning_rate": lr},
                     lambda s, d_=d, lr_=lr: HistGradientBoostingClassifier(max_iter=70, max_depth=d_, learning_rate=lr_, random_state=s)))
    # 5. LightGBM (20 configs)
    lgb_grid = [(d, lr, n) for d in [2, 3, 4, 5, 6] for lr in [0.02, 0.04, 0.06, 0.10] for n in [70]][:20]
    for i, (d, lr, n) in enumerate(lgb_grid):
        cfgs.append(("LIGHTGBM", f"LGB_d{d}_lr{lr}_n{n}", {"max_depth": d, "learning_rate": lr, "n_estimators": n},
                     lambda s, d_=d, lr_=lr, n_=n: lgb.LGBMClassifier(n_estimators=n_, max_depth=d_, learning_rate=lr_, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_jobs=-1, random_state=s)))
    # 6. XGBoost (20 configs)
    xgb_grid = [(d, lr, n) for d in [2, 3, 4, 5, 6] for lr in [0.02, 0.04, 0.06, 0.10] for n in [70]][:20]
    for i, (d, lr, n) in enumerate(xgb_grid):
        cfgs.append(("XGBOOST", f"XGB_d{d}_lr{lr}_n{n}", {"max_depth": d, "learning_rate": lr, "n_estimators": n},
                     lambda s, d_=d, lr_=lr, n_=n: xgb.XGBClassifier(n_estimators=n_, max_depth=d_, learning_rate=lr_, subsample=0.8, colsample_bytree=0.7, verbosity=0, n_jobs=-1, random_state=s)))
    return cfgs


def main() -> None:
    t0 = time.time()
    last_sess = resolve_last_completed_bist_session()
    v957_audit = audit_v957_40_timestamps()
    print(f"DYNAMIC LAST COMPLETED BIST SESSION: {last_sess}")
    print("V957 40-ROW TIMESTAMP AUDIT:", v957_audit)

    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    base_feats, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    extra_feats = compute_extra_indicators(O, H, L, C, V)
    all_feats = {**base_feats, **extra_feats}
    ml_cols = [fn for fn in all_feats.keys() if fn not in ("asymmetric_beta_63d", "downside_beta_63d", "dd_resilience_63d")]
    ml_dict = {fn: all_feats[fn] for fn in ml_cols}
    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)

    # Train/Val screening (compact train subsample for 120-config VAL sweep; FULL 0-skip OOS evaluation ONLY for winner!)
    tr_days = np.where((dates_idx >= pd.Timestamp("2022-01-03")) & (dates_idx < pd.Timestamp("2024-01-01")))[0]
    va_days = np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2024-12-01")))[0]
    oo_days = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]

    def build_and_match(t_arr: np.ndarray):
        X, ti, si = build_prediction_matrix(ml_dict, liq_mask, t_arr)
        ye, ya = lbl1["excess"][ti, si], lbl1["st_ret"][ti, si]
        ok = np.isfinite(ye) & np.isfinite(ya)
        yb = ((ya[ok] > 0.0) & (ye[ok] > 0.0)).astype(np.int8)
        return np.nan_to_num(X[ok], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), yb, int(len(ti)), int(np.sum(~ok))

    # Screening train/val arrays (keep full OOS with ZERO day skipping!)
    X_tr_s, y_tr_s, _, _ = build_and_match(tr_days[::4])
    X_va_s, y_va_s, _, _ = build_and_match(va_days[::2])
    X_oo_full, y_oo_full, n_oo_pred, n_oo_miss = build_and_match(oo_days)
    print(f"ML DATA: X_tr_screen={X_tr_s.shape}, X_va_screen={X_va_s.shape}, X_oo_FULL={X_oo_full.shape} (0 day skipping, {n_oo_miss} missing outcomes)")

    cfgs = build_120_ml_configs()
    rows = []
    ctor_map = {}
    for fam, name, params, ctor in cfgs:
        ctor_map[name] = ctor
        clf = ctor(42)
        clf.fit(X_tr_s, y_tr_s)
        pv = clf.predict_proba(X_va_s)[:, 1]
        rows.append({
            "family": fam, "config": name,
            "val_auc": round(float(roc_auc_score(y_va_s, pv)), 5),
            "val_brier": round(float(brier_score_loss(y_va_s, pv)), 5),
        })

    df_ml = pd.DataFrame(rows).sort_values("val_auc", ascending=False)
    df_ml.to_csv(OUT_DIR / "v972_ml_120configs.csv", index=False)
    print(f"Completed {len(df_ml)} hyperparameter configs across 6 families! Top 6 on VAL:")
    print(df_ml.head(6).to_string(index=False))

    # Evaluate TOP 1 VAL-selected winner on FULL OOS (ZERO day skipping, 5 seeds!)
    win_name = str(df_ml.iloc[0]["config"])
    win_fam = str(df_ml.iloc[0]["family"])
    seed_aucs = []
    for sd in [7, 21, 42, 77, 101]:
        clf = ctor_map[win_name](sd)
        clf.fit(X_tr_s, y_tr_s)
        po = clf.predict_proba(X_oo_full)[:, 1]
        seed_aucs.append(round(float(roc_auc_score(y_oo_full, po)), 5))

    win_stats = {
        "val_selected_family": win_fam,
        "val_selected_config": win_name,
        "oos_full_rows_zero_skip": int(len(y_oo_full)),
        "oos_missing_outcomes": n_oo_miss,
        "seeds": [7, 21, 42, 77, 101],
        "oos_aucs": seed_aucs,
        "mean_oos_auc": round(float(np.mean(seed_aucs)), 5),
        "std_oos_auc": round(float(np.std(seed_aucs, ddof=1)), 5),
        "min_oos_auc": round(float(np.min(seed_aucs)), 5),
        "max_oos_auc": round(float(np.max(seed_aucs)), 5),
    }
    print("FULL-OOS 5-SEED WINNER:", win_stats)

    out = {
        "version": "V9.7.2",
        "elapsed_sec": round(time.time() - t0, 2),
        "dynamic_last_completed_bist_session": last_sess,
        "v957_timestamp_audit": v957_audit,
        "n_ml_configs_tested": len(df_ml),
        "configs_per_family": df_ml["family"].value_counts().to_dict(),
        "val_winner_full_oos_5seed": win_stats,
        "champion_promoted": 0,
    }
    (OUT_DIR / "v972_packet3_and_4.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
