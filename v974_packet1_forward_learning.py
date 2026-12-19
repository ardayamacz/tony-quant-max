"""XTONY QUANT MAX V9.7.4 — PAKET 1:
1. Full forensic audit of ALL 20 TRUE_FORWARD_PRE_OPEN predictions on 2026-12-18.
2. Missed opportunities analysis (clearly scoped to available 2026-12-18 finalized bars).
3. Persistent Error Learning Engine (data/v974_learning.sqlite) with 12 error categories
   and 12 real testable hypotheses evaluated on historical VAL/OOS panel (no 1-day overfit!).
"""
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
from scipy.stats import spearmanr

import v960_alpha_ml_and_perf as v60
from v967_aligned_lab import compute_aligned_labels
from v970_daily_divergence_and_indicators import compute_extra_indicators

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ERROR_CATEGORIES = [
    "WRONG_TREND",
    "MOMENTUM_TRAP",
    "EXCESS_VOLATILITY",
    "LACK_OF_VOLUME_SUPPORT",
    "SECTOR_WEAKNESS",
    "WRONG_MARKET_REGIME",
    "OVERCONFIDENCE",
    "LIQUIDITY_PROBLEM",
    "MODEL_DISAGREEMENT",
    "FACTOR_CONCENTRATION",
    "WRONG_HORIZON",
    "DATA_QUALITY_ISSUE",
]


def _classify_failure(row: dict[str, Any]) -> str:
    if row["net_ret_pct"] > 0 and row["excess_pct"] > 0:
        return "NONE_SUCCESS"
    if row["prior_5d_pct"] is not None and row["prior_5d_pct"] > 6.0 and row["gross_ret_pct"] < -1.0:
        return "MOMENTUM_TRAP"
    if row["vol_20d_ann_pct"] is not None and row["vol_20d_ann_pct"] > 60.0:
        return "EXCESS_VOLATILITY"
    if row["rel_vol_20d"] is not None and row["rel_vol_20d"] < 0.7:
        return "LACK_OF_VOLUME_SUPPORT"
    if row["prior_20d_pct"] is not None and row["prior_20d_pct"] < -5.0:
        return "WRONG_TREND"
    if row["adv_20d_tl_m"] is not None and row["adv_20d_tl_m"] < 5.0:
        return "LIQUIDITY_PROBLEM"
    if row["gross_ret_pct"] > 0 and row["excess_pct"] < 0:
        return "WRONG_HORIZON"
    return "WRONG_MARKET_REGIME"


def run_forensic_2026_12_18() -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    con957 = sqlite3.connect(f"file:{DATA_DIR / 'v957_challengers_forward.sqlite'}?mode=ro", uri=True)
    tf_rows = con957.execute(
        """SELECT s.forecast_id, s.model_name, s.symbol, s.signal_day, s.exec_day, s.created_utc,
                  s.entry_open, s.exit_close, s.bm_open, s.bm_close, s.gross_ret, s.net_ret,
                  s.excess_ret, s.abs_pos, s.beat_bm, s.joint_ok, s.provenance,
                  f.rank_pos, f.score, f.model_version, f.model_hash
           FROM v971_true_forward_h1_settlements s
           LEFT JOIN challenger_forecasts f ON s.forecast_id = f.id
           WHERE s.provenance = 'TRUE_FORWARD_PRE_OPEN'
           ORDER BY s.model_name, f.rank_pos"""
    ).fetchall()
    cols = [
        "forecast_id", "model_name", "symbol", "signal_day", "exec_day", "created_utc",
        "entry_open", "exit_close", "bm_open", "bm_close", "gross_ret", "net_ret",
        "excess_ret", "abs_pos", "beat_bm", "joint_ok", "provenance",
        "rank_pos", "score", "model_version", "model_hash",
    ]
    con957.close()

    con_m = sqlite3.connect(f"file:{DATA_DIR / 'market.sqlite'}?mode=ro", uri=True)
    syms_tf = sorted(set(r[2] for r in tf_rows))
    all_18 = pd.read_sql_query(
        "SELECT symbol, day, open, high, low, close, volume FROM bars WHERE day='2026-12-18'",
        con_m,
    )
    all_18["intraday_ret_pct"] = (all_18["close"] / all_18["open"] - 1.0) * 100.0
    bm_row = all_18[all_18["symbol"] == "XU100.IS"]
    bm_ret_pct = float(bm_row["intraday_ret_pct"].iloc[0]) if len(bm_row) else 0.904
    all_18["excess_pct"] = all_18["intraday_ret_pct"] - bm_ret_pct

    hist_df = pd.read_sql_query(
        f"SELECT symbol, day, open, close, volume FROM bars WHERE day <= '2026-12-17' AND day >= '2026-10-01' AND symbol IN ({','.join(['?']*len(all_18['symbol'].unique()))}) ORDER BY symbol, day",
        con_m,
        params=all_18["symbol"].unique().tolist(),
    )
    con_m.close()

    # Compute prior causal metrics as of 2026-12-17 (STRICTLY before 2026-12-18!)
    prior_stats: dict[str, dict[str, float | None]] = {}
    for sym, g in hist_df.groupby("symbol"):
        g = g.sort_values("day").reset_index(drop=True)
        c = g["close"].values.astype(float)
        v = g["volume"].values.astype(float)
        n = len(c)
        def ret_k(k: int) -> float | None:
            return round(float((c[-1] / c[-1 - k] - 1.0) * 100.0), 3) if n > k and c[-1 - k] > 0 else None
        rets = np.diff(c) / c[:-1] if n > 1 else np.array([])
        vol20 = round(float(np.std(rets[-20:], ddof=1) * np.sqrt(252) * 100.0), 2) if len(rets) >= 20 else None
        adv20 = round(float(np.mean(c[-20:] * v[-20:]) / 1e6), 2) if n >= 20 else None
        relv = round(float(v[-1] / max(np.mean(v[-21:-1]), 1.0)), 2) if n >= 21 else None
        prior_stats[sym] = {
            "prior_1d_pct": ret_k(1),
            "prior_3d_pct": ret_k(3),
            "prior_5d_pct": ret_k(5),
            "prior_10d_pct": ret_k(10),
            "prior_20d_pct": ret_k(20),
            "vol_20d_ann_pct": vol20,
            "adv_20d_tl_m": adv20,
            "rel_vol_20d": relv,
        }

    records = []
    sym_model_counts: dict[str, int] = {}
    for r in tf_rows:
        d = dict(zip(cols, r))
        sym_model_counts[d["symbol"]] = sym_model_counts.get(d["symbol"], 0) + 1
    for r in tf_rows:
        d = dict(zip(cols, r))
        ps = prior_stats.get(d["symbol"], {})
        rec = {
            "forecast_id": d["forecast_id"],
            "model_name": d["model_name"],
            "symbol": d["symbol"],
            "rank_pos": d["rank_pos"],
            "score": round(float(d["score"]), 5) if d["score"] is not None else None,
            "created_utc": d["created_utc"],
            "model_hash": d["model_hash"],
            "model_version": d["model_version"],
            "n_models_selecting_symbol": sym_model_counts[d["symbol"]],
            "entry_open": round(float(d["entry_open"]), 4),
            "exit_close": round(float(d["exit_close"]), 4),
            "gross_ret_pct": round(float(d["gross_ret"]) * 100.0, 3),
            "net_ret_pct": round(float(d["net_ret"]) * 100.0, 3),
            "excess_pct": round(float(d["excess_ret"]) * 100.0, 3),
            "error_magnitude_pct": round(abs(float(d["excess_ret"]) * 100.0), 3),
            "net_abs_pos": int(d["abs_pos"]),
            "beat_bm": int(d["beat_bm"]),
            "net_joint_ok": int(d["joint_ok"]),
            **{k: ps.get(k) for k in ("prior_1d_pct", "prior_3d_pct", "prior_5d_pct", "prior_10d_pct", "prior_20d_pct", "vol_20d_ann_pct", "adv_20d_tl_m", "rel_vol_20d")},
        }
        rec["failure_category"] = _classify_failure(rec)
        records.append(rec)

    df_tf = pd.DataFrame(records)
    df_tf.to_csv(OUT_DIR / "v974_2026_12_18_forensic_20.csv", index=False)

    # Missed opportunities among available 2026-12-18 bars (exclude XU100.IS)
    uni18 = all_18[all_18["symbol"] != "XU100.IS"].copy()
    tf_sym_set = set(df_tf["symbol"].unique())
    uni18["selected_by_true_forward"] = uni18["symbol"].isin(tf_sym_set).astype(int)
    for k in ("prior_1d_pct", "prior_5d_pct", "prior_20d_pct", "vol_20d_ann_pct", "adv_20d_tl_m", "rel_vol_20d"):
        uni18[k] = uni18["symbol"].map(lambda s: prior_stats.get(s, {}).get(k))
    uni18 = uni18.sort_values("intraday_ret_pct", ascending=False).reset_index(drop=True)
    uni18.to_csv(OUT_DIR / "v974_2026_12_18_missed_opportunities.csv", index=False)

    unique_syms = int(df_tf["symbol"].nunique())
    unique_models = int(df_tf["model_name"].nunique())
    uniq_df = df_tf.drop_duplicates("symbol")
    summary = {
        "exec_day": "2026-12-18",
        "bm_xu100_intraday_ret_pct": round(bm_ret_pct, 3),
        "total_true_forward_predictions": len(df_tf),
        "unique_symbols_selected": unique_syms,
        "unique_models": unique_models,
        "overlap_factor": round(len(df_tf) / max(unique_syms, 1), 2),
        "unique_symbol_mean_gross_pct": round(float(uniq_df["gross_ret_pct"].mean()), 3),
        "unique_symbol_mean_net_pct": round(float(uniq_df["net_ret_pct"].mean()), 3),
        "unique_symbol_mean_excess_pct": round(float(uniq_df["excess_pct"].mean()), 3),
        "unique_symbol_beat_bm_pct": round(float(uniq_df["beat_bm"].mean() * 100.0), 1),
        "failure_category_counts": df_tf["failure_category"].value_counts().to_dict(),
        "universe_2026_12_18_available_count": int(len(uni18)),
        "missed_winners_gt_bm_count": int(((uni18["selected_by_true_forward"] == 0) & (uni18["intraday_ret_pct"] > bm_ret_pct)).sum()),
        "selected_mean_vol_20d": round(float(uniq_df["vol_20d_ann_pct"].mean()), 2),
        "missed_winners_mean_vol_20d": round(float(uni18[(uni18["selected_by_true_forward"] == 0) & (uni18["intraday_ret_pct"] > bm_ret_pct)]["vol_20d_ann_pct"].mean()), 2),
        "selected_mean_prior_5d": round(float(uniq_df["prior_5d_pct"].mean()), 2),
        "missed_winners_mean_prior_5d": round(float(uni18[(uni18["selected_by_true_forward"] == 0) & (uni18["intraday_ret_pct"] > bm_ret_pct)]["prior_5d_pct"].mean()), 2),
        "coverage_note": "Sadece 2026-12-18 kesinlesmis barlari cekilen semboller dahil edilmistir; tam BIST evreni degildir.",
    }
    return df_tf, summary, uni18


def run_12_hypotheses_engine() -> list[dict[str, Any]]:
    """Evaluate 12 economically motivated hypotheses on historical VAL (2024) & OOS (2025-26)
    without overfitting to the single 2026-12-18 session!"""
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    T, N = C.shape
    base_feats, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    extra_feats = compute_extra_indicators(O, H, L, C, V)
    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    lbl5 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=5)

    val_days = np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2024-12-01")))[0]
    oos_days = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]

    # Simple helper: daily mean Spearman IC of signal vs 1d/5d excess & abs return
    def eval_ic(sig: np.ndarray, target: np.ndarray, days: np.ndarray) -> tuple[float, float]:
        ics = []
        for t in days:
            m = liq_mask[t] & np.isfinite(sig[t]) & np.isfinite(target[t])
            if np.sum(m) >= 30:
                c = spearmanr(sig[t, m], target[t, m]).statistic
                if np.isfinite(c):
                    ics.append(float(c))
        if len(ics) < 20:
            return 0.0, 0.0
        mu = float(np.mean(ics))
        sd = float(np.std(ics, ddof=1))
        return round(mu, 4), round(mu / max(sd, 1e-6) * np.sqrt(252), 3)

    # Precompute basic causal derived arrays
    ret1 = np.full((T, N), np.nan)
    ret1[1:] = C[1:] / C[:-1] - 1.0
    ret5 = np.full((T, N), np.nan)
    ret5[5:] = C[5:] / C[:-5] - 1.0
    ret20 = np.full((T, N), np.nan)
    ret20[20:] = C[20:] / C[:-20] - 1.0
    gap = np.full((T, N), np.nan)
    gap[1:] = O[1:] / C[:-1] - 1.0
    bm_ret5 = np.full(T, np.nan)
    bm_ret5[5:] = bm_C[5:] / bm_C[:-5] - 1.0
    # Breadth: fraction of liquid stocks with ret1 > 0
    breadth = np.array([float(np.mean(ret1[t, liq_mask[t]] > 0)) if np.sum(liq_mask[t]) >= 20 else np.nan for t in range(T)])
    # Causal 20d realized vol
    vol20 = pd.DataFrame(ret1).rolling(20, min_periods=10).std().values
    # Causal dollar volume surge
    dv = C * V
    dv_ma20 = pd.DataFrame(dv).rolling(20, min_periods=10).mean().values
    rel_dv = dv / np.where(dv_ma20 > 0, dv_ma20, np.nan)
    # Signed money flow proxy
    cmf = extra_feats.get("cmf_20d", np.full((T, N), np.nan))
    vol_z = extra_feats.get("vol_z_20d", np.full((T, N), np.nan))
    # Range expansion (H-L)/O
    rng = (H - L) / np.where(O > 0, O, np.nan)
    # Residual 5d momentum (stock ret5 - bm ret5)
    resid_mom5 = ret5 - bm_ret5[:, None]

    hypotheses: list[tuple[str, str, str, np.ndarray, np.ndarray]] = [
        ("H01", "MOMENTUM_TRAP", "Kisa vadeli 1g reversal (-ret1) 1g excess getiriyi pozitif tahmin eder", -ret1, lbl1["excess"]),
        ("H02", "MOMENTUM_TRAP", "5g asiri yukselis sonrasi duzeltme (-ret5) 5g excess getiriyi artirir", -ret5, lbl5["excess"]),
        ("H03", "EXCESS_VOLATILITY", "Dusuk 20g volatilite (-vol20) 1g mutlak pozitif getiriyi destekler", -vol20, lbl1["st_ret"]),
        ("H04", "EXCESS_VOLATILITY", "Dusuk gun ici genislik (-rng) ertesi gun pozitif ayrisma uretir", -rng, lbl1["excess"]),
        ("H05", "LACK_OF_VOLUME_SUPPORT", "Yuksek 20g hacim z-skoru tersi (-vol_z_20d) 1g excess getiriyi tahmin eder", -vol_z, lbl1["excess"]),
        ("H06", "LACK_OF_VOLUME_SUPPORT", "Pozitif Chaikin Money Flow (cmf_20d) 5g excess getiriyi destekler", cmf, lbl5["excess"]),
        ("H07", "WRONG_TREND", "20g negatif momentum tersi (-ret20) BIST kisa vadede mean-reversion verir", -ret20, lbl5["excess"]),
        ("H08", "WRONG_MARKET_REGIME", "5g artik momentum (-resid_mom5) asiri fiyatlanmis hisselerde geri donus uretir", -resid_mom5, lbl5["excess"]),
        ("H09", "OVERCONFIDENCE", "Acilis boslugu tersi (-gap) ertesi gun asiri tepkiyi duzeltir", -gap, lbl1["excess"]),
        ("H10", "LIQUIDITY_PROBLEM", "Goreli para hacmi (-rel_dv) asiri isinmis likidite patlamalarini filtreler", -rel_dv, lbl1["excess"]),
        ("H11", "FACTOR_CONCENTRATION", "CMF + dusuk volatilite dengesi (rank(cmf)-rank(vol20)) tek faktorden daha kararli IC verir", pd.DataFrame(cmf).rank(axis=1, pct=True).values - pd.DataFrame(vol20).rank(axis=1, pct=True).values, lbl5["excess"]),
        ("H12", "WRONG_HORIZON", "Ayni dusuk-vol sinyali 5g ufukta 1g ufka gore daha yuksek yillik ICIR uretir", -vol20, lbl5["excess"]),
    ]

    results = []
    for hid, cat, desc, sig, tgt in hypotheses:
        vic, vicir = eval_ic(sig, tgt, val_days)
        oic, oicir = eval_ic(sig, tgt, oos_days)
        verdict = "ACCEPT" if (vic > 0 and oic > 0 and oicir >= 1.0) else ("PARTIAL" if (vic > 0 and oic > 0) else "REJECT")
        results.append({
            "hypothesis_id": hid,
            "error_category": cat,
            "description": desc,
            "val_ic": vic,
            "val_icir": vicir,
            "oos_ic": oic,
            "oos_icir": oicir,
            "verdict": verdict,
        })

    # Store persistently in data/v974_learning.sqlite
    db_path = DATA_DIR / "v974_learning.sqlite"
    con = sqlite3.connect(str(db_path))
    con.execute("""CREATE TABLE IF NOT EXISTS error_categories (
        category TEXT PRIMARY KEY, description TEXT
    )""")
    con.execute("""CREATE TABLE IF NOT EXISTS learning_hypotheses (
        hypothesis_id TEXT PRIMARY KEY, error_category TEXT, description TEXT,
        val_ic REAL, val_icir REAL, oos_ic REAL, oos_icir REAL, verdict TEXT, updated_utc TEXT
    )""")
    now_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    for cat in ERROR_CATEGORIES:
        con.execute("INSERT OR REPLACE INTO error_categories VALUES (?, ?)", (cat, f"Standard XTONY error class: {cat}"))
    for r in results:
        con.execute(
            "INSERT OR REPLACE INTO learning_hypotheses VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (r["hypothesis_id"], r["error_category"], r["description"], r["val_ic"], r["val_icir"], r["oos_ic"], r["oos_icir"], r["verdict"], now_utc),
        )
    con.commit()
    con.close()

    pd.DataFrame(results).to_csv(OUT_DIR / "v974_learning_hypotheses.csv", index=False)
    return results


def main() -> None:
    t0 = time.time()
    print("=== V9.7.4 PAKET 1: 2026-12-18 FORENSIC AUDIT + MISSED OPPORTUNITIES + 12 HYPOTHESES ===")
    df_tf, summary, uni18 = run_forensic_2026_12_18()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nTop 5 Missed Opportunities (2026-12-18 available finalized bars):")
    print(uni18[uni18["selected_by_true_forward"] == 0].head(5)[["symbol", "intraday_ret_pct", "excess_pct", "prior_5d_pct", "vol_20d_ann_pct", "adv_20d_tl_m"]].to_string(index=False))

    hyp_rows = run_12_hypotheses_engine()
    df_h = pd.DataFrame(hyp_rows)
    print("\n12 Economic Hypotheses (VAL 2024 vs OOS 2025-26, NO 1-day overfit!):")
    print(df_h[["hypothesis_id", "error_category", "val_ic", "val_icir", "oos_ic", "oos_icir", "verdict"]].to_string(index=False))

    (OUT_DIR / "v974_packet1_summary.json").write_text(
        json.dumps({"forensic_summary": summary, "hypotheses_counts": df_h["verdict"].value_counts().to_dict(), "elapsed_sec": round(time.time() - t0, 2)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nDONE in {round(time.time() - t0, 2)}s")


if __name__ == "__main__":
    main()
