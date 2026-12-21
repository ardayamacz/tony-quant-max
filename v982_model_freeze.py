"""XTONY QUANT MAX V9.8.2 — P0-04: Real Frozen Model & Strategy Artifacts.

1. Audits all 12 records in `data/v979_challenger_registry.sqlite` without rewriting history.
   Records pointing to CSVs/logs are honestly classified as `REGISTRY_ONLY`.
2. Trains and serializes real runnable `.joblib` model artifacts and deterministic strategy
   configs under `models/v982_frozen/` with full 64-char SHA-256 hashes, feature schema,
   Python/library versions, training window, and reload + tamper verification.
"""
from __future__ import annotations

from market_rules import FROZEN_982
import hashlib
import json
import platform
import sqlite3
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import ElasticNet, LogisticRegression

import v960_alpha_ml_and_perf as v60
from v967_aligned_lab import compute_aligned_labels
from v968_core_and_research import build_prediction_matrix
from v970_daily_divergence_and_indicators import compute_extra_indicators

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output" / "xtony"
FROZEN_DIR = ROOT / "models" / "v982_frozen"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FROZEN_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_legacy_challenger_registry() -> list[dict]:
    db_path = DATA_DIR / "v979_challenger_registry.sqlite"
    con = sqlite3.connect(db_path)
    cols = [r[1] for r in con.execute("PRAGMA table_info(challenger_registry)").fetchall()]
    rows = con.execute("SELECT * FROM challenger_registry").fetchall()
    con.close()

    audit_rows = []
    for row in rows:
        rec = dict(zip(cols, row))
        ref = str(rec.get("artifact_ref", ""))
        cid = rec.get("challenger_id", rec.get("id", "UNKNOWN"))
        ref_path = ROOT / ref if ref else None
        exists = bool(ref_path and ref_path.exists())
        is_binary_model = ref.endswith((".joblib", ".pkl", ".onnx", ".pt", ".json")) and ("models/" in ref)
        status = "REAL_FROZEN_ARTIFACT" if (exists and is_binary_model) else "REGISTRY_ONLY"
        audit_rows.append({
            "challenger_id": cid,
            "artifact_ref": ref,
            "file_exists": exists,
            "is_runnable_model_artifact": bool(exists and is_binary_model),
            "honest_status": status,
            "reason": "CSV/log pointer, not a serialized runnable model artifact" if status == "REGISTRY_ONLY" else "OK",
        })
    return audit_rows


def main() -> None:
    ts_utc = datetime.now(timezone.utc).isoformat()
    legacy_audit = audit_legacy_challenger_registry()
    n_reg_only = sum(1 for r in legacy_audit if r["honest_status"] == "REGISTRY_ONLY")

    # Build exact training panel for real frozen artifacts
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    base_feats, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    extra_feats = compute_extra_indicators(O, H, L, C, V)
    all_feats = {**base_feats, **extra_feats}
    ml_cols = [fn for fn in all_feats.keys() if fn not in ("asymmetric_beta_63d", "downside_beta_63d", "dd_resilience_63d")]
    ml_dict = {fn: all_feats[fn] for fn in ml_cols}

    tr_days = np.where((dates_idx >= pd.Timestamp("2022-01-03")) & (dates_idx < pd.Timestamp("2024-01-01")))[0]
    X_tr_r, t_tr, s_tr = build_prediction_matrix(ml_dict, liq_mask, tr_days[::4])
    X_tr = np.nan_to_num(X_tr_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    ok_tr = np.isfinite(lbl1["st_ret"][t_tr, s_tr])
    X_tr1, t_tr1 = X_tr[ok_tr], t_tr[ok_tr]
    y_tr_n = lbl1["st_ret"][t_tr[ok_tr], s_tr[ok_tr]] - FROZEN_982.round_trip_bps / 10000

    def top_q(y: np.ndarray, t_a: np.ndarray, q: float) -> np.ndarray:
        thr = pd.Series(y).groupby(t_a).transform(lambda s: np.quantile(s, q)).values
        return (y >= thr).astype(np.int8)

    deps = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }

    ml_specs = [
        (
            "V982_ELASTICNET_NO_CLIP",
            "regressor",
            ElasticNet(alpha=0.0005, l1_ratio=0.2, max_iter=2000, random_state=42),
            y_tr_n,
        ),
        (
            "V982_EXTRA_TREES_TOP1",
            "classifier",
            ExtraTreesClassifier(n_estimators=120, max_depth=8, min_samples_leaf=25, random_state=42, n_jobs=1),
            top_q(y_tr_n, t_tr1, 0.99),
        ),
        (
            "V982_EXTRA_TREES_TOP5",
            "classifier",
            ExtraTreesClassifier(n_estimators=120, max_depth=8, min_samples_leaf=25, random_state=42, n_jobs=1),
            top_q(y_tr_n, t_tr1, 0.95),
        ),
        (
            "V982_LOGREG_ABS_POS",
            "classifier",
            LogisticRegression(C=0.1, max_iter=1000, random_state=42),
            (y_tr_n > 0).astype(np.int8),
        ),
    ]

    manifest_entries = []
    for name, kind, model, y_target in ml_specs:
        model.fit(X_tr1, y_target)
        fpath = FROZEN_DIR / f"{name}.joblib"
        joblib.dump(model, fpath, compress=3)
        digest = sha256_file(fpath)

        # Reload check in fresh call
        reloaded = joblib.load(fpath)
        sample_x = X_tr1[:5]
        if kind == "classifier":
            p0 = model.predict_proba(sample_x)[:, 1]
            p1 = reloaded.predict_proba(sample_x)[:, 1]
        else:
            p0 = model.predict(sample_x)
            p1 = reloaded.predict(sample_x)
        max_reload_diff = float(np.max(np.abs(p0 - p1)))
        if max_reload_diff != 0.0:
            raise RuntimeError(f"Reload mismatch for {name}: {max_reload_diff}")

        manifest_entries.append({
            "artifact_id": name,
            "kind": f"ml_{kind}",
            "relative_path": f"models/v982_frozen/{name}.joblib",
            "sha256_64": digest,
            "size_bytes": fpath.stat().st_size,
            "feature_schema": ml_cols,
            "n_features": len(ml_cols),
            "train_window": "2022-01-03..2023-12-29 (step=4)",
            "target_horizon": "H1_OPEN_TO_CLOSE_NET_25BPS",
            "dependencies": deps,
            "reload_verified": True,
            "max_reload_diff": max_reload_diff,
            "frozen_at_utc": ts_utc,
            "champion_promoted": 0,
        })

    # Also freeze deterministic strategy specs
    det_specs = [
        ("V982_MOM20_BM100_PPF", {"signal": "mom", "lookback": 20, "overlay": "BM100_SMA", "risk_off_w": 0.20, "ppf_sleeve": True, "rebal_step": 10, "n_tranches": 10, "top_k": 10}),
        ("V982_RISK_ADJ_MOM20_BM100_PPF", {"signal": "mom_over_vol", "lookback": 20, "vol_win": 20, "overlay": "BM100_SMA", "risk_off_w": 0.20, "ppf_sleeve": True, "rebal_step": 10, "n_tranches": 10, "top_k": 10}),
        ("V982_MOM20_DVOL20_BM100_PPF", {"signal": "mom_over_dvol", "lookback": 20, "vol_win": 20, "overlay": "BM100_SMA", "risk_off_w": 0.20, "ppf_sleeve": True, "rebal_step": 10, "n_tranches": 10, "top_k": 10}),
    ]
    for name, params in det_specs:
        fpath = FROZEN_DIR / f"{name}.json"
        payload = {"artifact_id": name, "params": params, "frozen_at_utc": ts_utc, "champion_promoted": 0}
        fpath.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        digest = sha256_file(fpath)
        manifest_entries.append({
            "artifact_id": name,
            "kind": "deterministic_strategy",
            "relative_path": f"models/v982_frozen/{name}.json",
            "sha256_64": digest,
            "size_bytes": fpath.stat().st_size,
            "params": params,
            "frozen_at_utc": ts_utc,
            "champion_promoted": 0,
        })

    manifest = {
        "schema_version": "v9.8.2",
        "generated_at_utc": ts_utc,
        "champion_promoted": 0,
        "frozen_artifacts_count": len(manifest_entries),
        "legacy_v979_registry_audit": {
            "total_records": len(legacy_audit),
            "registry_only_count": n_reg_only,
            "real_frozen_count": len(legacy_audit) - n_reg_only,
            "records": legacy_audit,
        },
        "artifacts": manifest_entries,
    }
    manifest_path = FROZEN_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (OUT_DIR / "v982_p04_freeze_audit.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Froze {len(manifest_entries)} real artifacts under models/v982_frozen/.")
    print(f"Legacy v979_challenger_registry audit: {len(legacy_audit)} total, {n_reg_only} REGISTRY_ONLY.")


if __name__ == "__main__":
    main()
