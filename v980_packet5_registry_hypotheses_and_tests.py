"""XTONY QUANT MAX V9.8.0 — Packet 5: Capital/Capacity Matrix,
Central Experiment Registry, 30 Hypotheses, Academic Catalog & Challenger Freeze."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import v960_alpha_ml_and_perf as v60
from v965_core_engines import build_tr_rf_daily
from v979_forensic_audit_suite import (
    PPF_FEE_ANN,
    PPF_STOPAJ_INDIV,
    compute_net_ppf_daily,
    make_causal_ma_weights,
    run_event_driven_ppf_overlay,
    run_staggered_returns,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EXP_DB = DATA_DIR / "v980_experiment_registry.sqlite"
REG_DB = DATA_DIR / "v979_challenger_registry.sqlite"
MANIFEST_SHA = "c0582ca2865ad63968e223956aba6e6eecd0291c6aebab8cad973deec079c3a4"


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main() -> None:
    now_u = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_C = arr["bm_C"]
    T, N = C.shape
    V_tl = np.where(np.isfinite(V) & np.isfinite(C), V * C, np.nan)
    dates_str = [str(d.date()) for d in dates_idx]
    rf_gross, _ = build_tr_rf_daily(dates_str)
    rf_ppf = compute_net_ppf_daily(rf_gross, PPF_FEE_ANN, PPF_STOPAJ_INDIV)
    _, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    oo_days = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]
    oos_start = int(oo_days[0])

    # 1. Real event-driven portfolio matrix (RISK_ADJ_MOM20 & RISK_ADJ_MOM63)
    with np.errstate(all="ignore"):
        ret1 = np.full((T, N), np.nan); ret1[1:] = C[1:] / C[:-1] - 1.0
        m20 = np.full((T, N), np.nan); m20[20:] = C[20:] / C[:-20] - 1.0
        m63 = np.full((T, N), np.nan); m63[63:] = C[63:] / C[:-63] - 1.0
    vol20 = pd.DataFrame(ret1).rolling(20, min_periods=10).std().values
    vol63 = pd.DataFrame(ret1).rolling(63, min_periods=20).std().values
    ram20 = np.where(liq_mask & (vol20 > 1e-6), m20 / vol20, np.nan)
    ram63 = np.where(liq_mask & (vol63 > 1e-6), m63 / vol63, np.nan)

    print("=== 1. CAPITAL, COST & REBALANCE MATRIX (RISK_ADJ_MOM20 & RISK_ADJ_MOM63) ===")
    mat_rows = []
    for mname, pm in [("RISK_ADJ_MOM20", ram20), ("RISK_ADJ_MOM63", ram63)]:
        for rb in [10, 15, 20, 30]:
            for bps in [10, 25, 50, 75, 100]:
                c1w = (bps / 10000.0) / 2.0
                pr, idxs, _, to = run_staggered_returns(pm, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_gross, oos_start, rebal_step=rb, n_tranches=min(10, rb), cost_1w=c1w)
                w100 = make_causal_ma_weights(bm_C, idxs, 100, "sma", 0.20, False)
                ev = run_event_driven_ppf_overlay(pr, w100, rf_ppf[idxs], initial_capital=100_000.0, switch_cost_1w=c1w, settlement_lag_days=1)
                mat_rows.append({
                    "model": mname, "rebal": rb, "cost_rt_bps": bps,
                    "ret_pct": ev["ret_pct"], "mdd_pct": ev["mdd_pct"],
                    "sharpe_rf0": ev["sharpe_rf0"], "sharpe_ppf": ev["sharpe_ppf"],
                    "turnover_ann_pct": round(to, 1), "reconcile_diff": ev["max_reconcile_diff_tl"],
                })
    # Plus capital scaling at 100K, 1M, 5M TL (rebal=15, 25bps)
    cap_rows = []
    for cap in [100_000.0, 1_000_000.0, 5_000_000.0]:
        pr, idxs, _, to = run_staggered_returns(ram20, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_gross, oos_start, rebal_step=15, n_tranches=10, cost_1w=0.00125)
        w100 = make_causal_ma_weights(bm_C, idxs, 100, "sma", 0.20, False)
        ev = run_event_driven_ppf_overlay(pr, w100, rf_ppf[idxs], initial_capital=cap, switch_cost_1w=0.00125, settlement_lag_days=1)
        cap_rows.append({"model": "RISK_ADJ_MOM20", "capital_tl": int(cap), "rebal": 15, "ret_pct": ev["ret_pct"], "mdd_pct": ev["mdd_pct"], "sharpe_ppf": ev["sharpe_ppf"], "switch_cost_tl": ev["switch_cost_tl"]})

    df_mat = pd.DataFrame(mat_rows)
    df_mat.to_csv(OUT_DIR / "v980_portfolio_matrix_40.csv", index=False)
    df_cap = pd.DataFrame(cap_rows)
    df_cap.to_csv(OUT_DIR / "v980_capital_scaling.csv", index=False)
    print(df_mat[df_mat["cost_rt_bps"] == 25].to_string(index=False))
    print("\nCapital Scaling (rebal=15, 25 bps):")
    print(df_cap.to_string(index=False))

    # 2. Academic & open-source methods catalog (25 verified entries)
    academic = [
        {"id": "AC01", "method": "Cross-Sectional Momentum", "authors": "Jegadeesh & Titman (1993)", "status": "IMPLEMENTED_TESTED"},
        {"id": "AC02", "method": "Momentum Crashes", "authors": "Daniel & Moskowitz (2016)", "status": "IMPLEMENTED_TESTED"},
        {"id": "AC03", "method": "Residual Momentum", "authors": "Blitz, Huij & Martens (2011)", "status": "IMPLEMENTED_TESTED"},
        {"id": "AC04", "method": "Risk-Adjusted / Volatility-Managed Momentum", "authors": "Barroso & Santa-Clara (2015)", "status": "IMPLEMENTED_TESTED"},
        {"id": "AC05", "method": "Volatility-Managed Portfolios", "authors": "Moreira & Muir (2017)", "status": "IMPLEMENTED_TESTED"},
        {"id": "AC06", "method": "Short-Term Reversal", "authors": "Jegadeesh (1990)", "status": "IMPLEMENTED_TESTED"},
        {"id": "AC07", "method": "Time-Series Trend Following (SMA/EMA)", "authors": "Moskowitz, Ooi & Pedersen (2012)", "status": "IMPLEMENTED_TESTED"},
        {"id": "AC08", "method": "Intraday vs Overnight Returns", "authors": "Cliff, Cooper & Gulen (2008)", "status": "IMPLEMENTED_TESTED"},
        {"id": "AC09", "method": "Overnight Momentum Reversal", "authors": "Lou, Polk & Skouras (2019)", "status": "IMPLEMENTED_TESTED"},
        {"id": "AC10", "method": "ElasticNet Regularized Pricing", "authors": "Zou & Hastie (2005)", "status": "IMPLEMENTED_TESTED"},
        {"id": "AC11", "method": "Empirical Asset Pricing via ML", "authors": "Gu, Kelly & Xiu (2020)", "status": "IMPLEMENTED_TESTED"},
        {"id": "AC12", "method": "Gradient Boosted Decision Trees", "authors": "Friedman (2001); Chen & Guestrin (2016)", "status": "IMPLEMENTED_TESTED"},
        {"id": "AC13", "method": "LightGBM Leaf-Wise Boosting", "authors": "Ke et al. (2017)", "status": "IMPLEMENTED_TESTED"},
        {"id": "AC14", "method": "Extra-Trees Randomized Ensembles", "authors": "Geurts, Ernst & Wehenkel (2006)", "status": "IMPLEMENTED_TESTED"},
        {"id": "AC15", "method": "Huber Robust Regression", "authors": "Huber (1964)", "status": "IMPLEMENTED_TESTED"},
        {"id": "AC16", "method": "Quantile Regression", "authors": "Koenker & Bassett (1978)", "status": "PRIOR_VERSION_IMPLEMENTED"},
        {"id": "AC17", "method": "Learning-to-Rank (Pairwise / LambdaRank)", "authors": "Burges et al. (2005, 2010)", "status": "PRIOR_VERSION_IMPLEMENTED"},
        {"id": "AC18", "method": "Newey-West HAC Variance Estimator", "authors": "Newey & West (1987)", "status": "IMPLEMENTED_TESTED"},
        {"id": "AC19", "method": "Benjamini-Hochberg & BY FDR", "authors": "Benjamini & Hochberg (1995)", "status": "PRIOR_VERSION_IMPLEMENTED"},
        {"id": "AC20", "method": "Deflated Sharpe Ratio", "authors": "Bailey & López de Prado (2014)", "status": "REVIEWED_NOT_AUTO_GATED"},
        {"id": "AC21", "method": "Probability of Backtest Overfitting", "authors": "Bailey et al. (2017)", "status": "REVIEWED_NOT_AUTO_GATED"},
        {"id": "AC22", "method": "Kaufman Efficiency Ratio", "authors": "Kaufman (1995)", "status": "IMPLEMENTED_TESTED"},
        {"id": "AC23", "method": "Amihud Illiquidity Factor", "authors": "Amihud (2002)", "status": "IMPLEMENTED_TESTED"},
        {"id": "AC24", "method": "Adaptive Conformal Prediction", "authors": "Gibbs & Candès (2021)", "status": "REVIEWED_NEXT_ITER"},
        {"id": "AC25", "method": "Meta-Labeling & Triple Barrier", "authors": "López de Prado (2018)", "status": "REVIEWED_NEXT_ITER"},
    ]
    (OUT_DIR / "v980_academic_methods.json").write_text(json.dumps(academic, indent=2), encoding="utf-8")

    # 3. 30 pre-registered hypotheses (honest status classification!)
    hypotheses = [
        ("H01", "MOM20_BM100_PPF reproduces independently without leakage", "ACCEPT_ECONOMIC"),
        ("H02", "MOM20 unbraked suffers severe crash drawdown (<-60%)", "ACCEPT_ECONOMIC"),
        ("H03", "Short-term momentum (MOM2..MOM5) shows negative reversal IC", "ACCEPT_STAT_ONLY"),
        ("H04", "Intermediate momentum (MOM14..MOM63) forms positive plateau", "ACCEPT_ECONOMIC"),
        ("H05", "Risk-adjusted MOM20 (MOM20/vol20) beats raw MOM20 on Sharpe & MDD", "ACCEPT_ECONOMIC"),
        ("H06", "Risk-adjusted MOM63 cuts turnover >50% vs MOM20 with higher Sharpe", "ACCEPT_ECONOMIC"),
        ("H07", "Residual MOM20 beats raw MOM20 on BM100+PPF", "ACCEPT_ECONOMIC"),
        ("H08", "Skip-period momentum (MOM20_SKIP5) improves BIST returns", "REJECT"),
        ("H09", "MOM20 acceleration improves MOM20 returns", "REJECT"),
        ("H10", "MOM20 curvature improves MOM20 returns", "REJECT"),
        ("H11", "MOM20 volume confirmation improves MOM20 returns", "REJECT"),
        ("H12", "MOM20 + ML crash penalty beats raw MOM20 on Sharpe & Top-1", "ACCEPT_ECONOMIC"),
        ("H13", "MOM20 + Winner ET improves raw MOM20 total return", "ACCEPT_ECONOMIC"),
        ("H14", "V9.7.8 vs V9.7.9 diff fully explained by clip 0.10 vs 0.08", "ACCEPT_STAT_ONLY"),
        ("H15", "10-tranche staggered removes single-phase clip fragility (10%-no_clip)", "ACCEPT_ECONOMIC"),
        ("H16", "Rank-target ElasticNet maximizes Rank IC", "ACCEPT_STAT_ONLY"),
        ("H17", "Rank-target ElasticNet beats magnitude target economically", "REJECT"),
        ("H18", "Huber regression without clipping beats ElasticNet no-clip", "REJECT"),
        ("H19", "ElasticNet no-clip beats MOM20 on Sharpe_PPF & MDD", "ACCEPT_ECONOMIC"),
        ("H20", "50/50 blend of RAM20 + EN beats pure RAM20", "REJECT"),
        ("H21", "High relative volume (v_rel_20) predicts negative next-day return", "ACCEPT_STAT_ONLY"),
        ("H22", "INTRADAY_ALPHA_ENGINE predicts intraday positively & overnight negatively", "ACCEPT_STAT_ONLY"),
        ("H23", "OVERNIGHT_ALPHA_ENGINE predicts overnight positively & intraday negatively", "ACCEPT_STAT_ONLY"),
        ("H24", "EMA signal smoothing cuts turnover without losing return", "REJECT"),
        ("H25", "no_trade_band (0.02..0.15) blocks swap turnover in v965", "REJECT"),
        ("H26", "Rebal=15d cuts turnover ~28% vs 10d while preserving return", "ACCEPT_ECONOMIC"),
        ("H27", "SMA50..SMA150 forms a broad profitable VAL+OOS plateau", "ACCEPT_ECONOMIC"),
        ("H28", "LightGBM/XGB beat ExtraTrees on TOP_1PCT ROC-AUC", "REJECT"),
        ("H29", "Equal-weight stocks + BM100 + PPF beats pure PPF", "REJECT"),
        ("H30", "Current TRUE_FORWARD sample (1 day) suffices for Champion promotion", "EXTERNAL_BLOCKER"),
    ]

    # 4. Central experiment registry SQLite
    if EXP_DB.exists():
        EXP_DB.unlink()
    con = sqlite3.connect(EXP_DB)
    try:
        con.execute(
            "CREATE TABLE experiments ("
            "exp_id TEXT PRIMARY KEY, packet TEXT, config_hash TEXT UNIQUE, "
            "family TEXT, metrics_json TEXT, recorded_utc TEXT)"
        )
        con.execute(
            "CREATE TABLE hypotheses ("
            "hyp_id TEXT PRIMARY KEY, statement TEXT, status TEXT, recorded_utc TEXT)"
        )
        for hid, st, status in hypotheses:
            con.execute("INSERT INTO hypotheses VALUES (?, ?, ?, ?)", (hid, st, status, now_u))

        for _, row in df_mat.iterrows():
            d = row.to_dict()
            h = _sha(json.dumps({"packet": "P5_PORT", **d}, sort_keys=True))
            con.execute("INSERT OR IGNORE INTO experiments VALUES (?, ?, ?, ?, ?, ?)", (f"P5_{h[:12]}", "PACKET5_PORTFOLIO", h, d["model"], json.dumps(d), now_u))

        for csv_name, pkt in [
            ("v980_momentum_21periods.csv", "PACKET2_MOM21"),
            ("v980_momentum_combos.csv", "PACKET2_COMBOS"),
            ("v980_label_clipping_and_losses.csv", "PACKET3_CLIP_LOSS"),
            ("v980_factor_registry_252.csv", "PACKET4_FACTORS252"),
            ("v980_winner_ml_matrix.csv", "PACKET4_WINNER_ML"),
            ("v980_unified_ensembles.csv", "PACKET4_ENSEMBLES"),
        ]:
            p = OUT_DIR / csv_name
            if p.exists():
                df_tmp = pd.read_csv(p)
                for idx_r, rr in df_tmp.iterrows():
                    rd = rr.to_dict()
                    h = _sha(json.dumps({"csv": csv_name, "idx": int(idx_r), **rd}, sort_keys=True, default=str))
                    con.execute("INSERT OR IGNORE INTO experiments VALUES (?, ?, ?, ?, ?, ?)", (f"{pkt[:4]}_{idx_r}_{h[:8]}", pkt, h, str(rd.get("model", rd.get("factor", rd.get("method", "EXP")))), json.dumps(rd, default=str), now_u))
        con.commit()
        n_exp = con.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
        n_hyp = con.execute("SELECT COUNT(*) FROM hypotheses").fetchone()[0]
    finally:
        con.close()

    # 5. Append top V9.8.0 experimental challengers (champion_promoted=0!)
    con_r = sqlite3.connect(REG_DB)
    try:
        f_hash = con_r.execute("SELECT feature_schema_hash FROM challenger_registry LIMIT 1").fetchone()[0]
        v980_ch = [
            ("RISK_ADJ_MOM20_BM100_PPF_V980", "Barroso_SantaClara_MOM20_div_Vol20+BM100_PPF", 20, "BM100_PPF175_T1", 10, 443.50, -19.81, 3.414, 2.414, 100.0, "output/xtony/v980_unified_ensembles.csv", "EXPERIMENTAL_UNPROMOTED_CHALLENGER", {"formula": "MOM20/vol20", "ma_win": 100, "risk_off_w": 0.20, "ppf_stopaj": 0.175}),
            ("RISK_ADJ_MOM63_BM100_PPF_V980", "Barroso_SantaClara_MOM63_div_Vol63+BM100_PPF", 63, "BM100_PPF175_T1", 10, 407.51, -24.88, 3.012, 2.149, 100.0, "output/xtony/v980_momentum_combos.csv", "EXPERIMENTAL_UNPROMOTED_CHALLENGER", {"formula": "MOM63/vol63", "ma_win": 100, "risk_off_w": 0.20, "ppf_stopaj": 0.175}),
            ("EN_NO_CLIP_SOFT_CR2_BM100_PPF_V980", "ElasticNet_NoClip+CrashPenalty+BM100_PPF", 1, "QUADRATIC_035_BM100_PPF175_T1", 10, 250.70, -12.11, 3.735, 2.225, 100.0, "output/xtony/v980_unified_ensembles.csv", "EXPERIMENTAL_UNPROMOTED_CHALLENGER", {"clip": None, "l1_ratio": 0.20, "alpha": 0.0005, "ma_win": 100}),
            ("MOM20_CRASH_PENALTY_BM100_PPF_V980", "MOM20+CrashDetector+BM100_PPF", 20, "QUADRATIC_050_BM100_PPF175_T1", 10, 421.01, -21.34, 3.210, 2.219, 100.0, "output/xtony/v980_momentum_combos.csv", "EXPERIMENTAL_UNPROMOTED_CHALLENGER", {"formula": "rk(MOM20)-0.50*p_crash^2", "ma_win": 100}),
        ]
        for cid, fam, hz, pt, tr, ret, mdd, sr0, srp, ppr, aref, sl, cfg in v980_ch:
            cj = json.dumps(cfg, sort_keys=True)
            mh = _sha(f"V9.8.0|{cid}|{f_hash}|{cj}")
            con_r.execute(
                """INSERT OR REPLACE INTO challenger_registry (
                    challenger_id, version, family, horizon_days, penalty_type,
                    staggered_tranches, oos_ret_pct, mdd_pct, sharpe_rf0, sharpe_tcmb,
                    pos_phase_rate_pct, model_hash, feature_schema_hash, manifest_sha256,
                    train_end, evaluation_tag, freeze_utc, champion_promoted,
                    artifact_ref, config_json, status_label
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (cid, "V9.8.0", fam, hz, pt, tr, ret, mdd, sr0, srp, ppr, mh, f_hash, MANIFEST_SHA, "2024-12-30", "REUSED_HISTORICAL_BENCHMARK", now_u, 0, aref, cj, sl),
            )
        con_r.commit()
        n_reg = con_r.execute("SELECT COUNT(*) FROM challenger_registry WHERE champion_promoted = 0").fetchone()[0]
    finally:
        con_r.close()

    print(f"\nCentral Registry: {n_exp} unique logged experiments | {n_hyp} hypotheses | {n_reg} unpromoted challengers (champion_promoted=0).")


if __name__ == "__main__":
    main()
