"""XTONY QUANT MAX V9.8.0 — Packet 3: Label Engine, Clipping Robustness & Alternative Loss Research.

Evaluates ALL clipping levels (no_clip, 2%..30%) and alternative losses
(Winsorization, Vol-adjusted clip, Rank target, Huber, Ridge, ElasticNet)
on REALISTIC 10-TRANCHE staggered portfolios (never fragile single-phase offset=0!).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, HuberRegressor, Ridge

import v960_alpha_ml_and_perf as v60
from v965_core_engines import build_tr_rf_daily
from v967_aligned_lab import compute_aligned_labels
from v968_core_and_research import build_prediction_matrix
from v970_daily_divergence_and_indicators import compute_extra_indicators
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
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, H, L, C, V = arr["O"], arr["H"], arr["L"], arr["C"], arr["V"]
    bm_O, bm_C = arr["bm_O"], arr["bm_C"]
    T, N = C.shape
    V_tl = np.where(np.isfinite(V) & np.isfinite(C), V * C, np.nan)
    dates_str = [str(d.date()) for d in dates_idx]
    rf_gross, _ = build_tr_rf_daily(dates_str)
    rf_ppf = compute_net_ppf_daily(rf_gross, PPF_FEE_ANN, PPF_STOPAJ_INDIV)

    base_feats, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    extra_feats = compute_extra_indicators(O, H, L, C, V)
    all_feats = {**base_feats, **extra_feats}
    ml_cols = [fn for fn in all_feats.keys() if fn not in ("asymmetric_beta_63d", "downside_beta_63d", "dd_resilience_63d")]
    ml_dict = {fn: all_feats[fn] for fn in ml_cols}

    tr_days = np.where((dates_idx >= pd.Timestamp("2022-01-03")) & (dates_idx < pd.Timestamp("2024-01-01")))[0]
    oo_days = np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0]
    oos_start = int(oo_days[0])

    X_tr_r, t_tr, s_tr = build_prediction_matrix(ml_dict, liq_mask, tr_days[::3])
    X_oo_r, t_oo, s_oo = build_prediction_matrix(ml_dict, liq_mask, oo_days)
    X_tr = np.nan_to_num(X_tr_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_oo = np.nan_to_num(X_oo_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    lbl1 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=1)
    ok_tr1 = np.isfinite(lbl1["st_ret"][t_tr, s_tr])
    y_raw = lbl1["st_ret"][t_tr[ok_tr1], s_tr[ok_tr1]] - 0.0025
    t_tr_ok = t_tr[ok_tr1]
    X_tr_ok = X_tr[ok_tr1]
    ok_oo1 = np.isfinite(lbl1["excess"][t_oo, s_oo]) & np.isfinite(lbl1["st_ret"][t_oo, s_oo])
    X_oo1, t_oo1, s_oo1 = X_oo[ok_oo1], t_oo[ok_oo1], s_oo[ok_oo1]
    y_oo1 = lbl1["st_ret"][t_oo1, s_oo1] - 0.0025

    def eval_pred(name: str, po: np.ndarray, aff_pct: float, pos_tail_loss: float, neg_tail_loss: float) -> dict:
        z = pd.Series(po).groupby(t_oo1).rank(pct=True).values - 0.5
        df_ic = pd.DataFrame({"t": t_oo1, "p": po, "y": y_oo1})
        ic = float(df_ic.groupby("t")[["p", "y"]].apply(lambda g: g["p"].corr(g["y"], method="spearman") if len(g) >= 10 else np.nan).mean())
        pm = np.full((T, N), np.nan)
        pm[t_oo1, s_oo1] = z
        pr, idxs, _, to = run_staggered_returns(pm, dates_str, syms, O, H, L, C, V_tl, bm_C, rf_gross, oos_start)
        unbr_ret = (float(np.prod(1.0 + pr[1:])) - 1.0) * 100.0
        w100 = make_causal_ma_weights(bm_C, idxs, 100, "sma", 0.20, False)
        ev = run_event_driven_ppf_overlay(pr, w100, rf_ppf[idxs], switch_cost_1w=0.00125, settlement_lag_days=1)
        return {
            "method": name,
            "affected_pct": round(aff_pct, 2),
            "pos_tail_loss_pct": round(pos_tail_loss, 2),
            "neg_tail_loss_pct": round(neg_tail_loss, 2),
            "rank_ic": round(ic, 4),
            "unbr_10t_ret_pct": round(unbr_ret, 2),
            "bm100_ppf_ret_pct": ev["ret_pct"],
            "bm100_ppf_mdd_pct": ev["mdd_pct"],
            "bm100_ppf_sh_ppf": ev["sharpe_ppf"],
            "turnover_ann_pct": round(to, 1),
        }

    rows = []
    # 1. Fixed clipping levels (no_clip, 0.02..0.30)
    print("=== LABEL CLIPPING & ALTERNATIVE LOSS SWEEP (10-TRANCHE STAGGERED) ===")
    for cl in [None, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]:
        if cl is None:
            yt = y_raw.copy()
            nm = "EN_NO_CLIP"
        else:
            yt = np.clip(y_raw, -cl, cl)
            nm = f"EN_CLIP_{int(cl*100):02d}PCT"
        aff = float(np.mean(yt != y_raw) * 100.0)
        pl = float(np.mean(y_raw > cl) * 100.0) if cl is not None else 0.0
        nl = float(np.mean(y_raw < -cl) * 100.0) if cl is not None else 0.0
        m = ElasticNet(alpha=0.0005, l1_ratio=0.20, random_state=42, max_iter=1500).fit(X_tr_ok, yt)
        rows.append(eval_pred(nm, m.predict(X_oo1), aff, pl, nl))

    # 2. Alternative targets & losses
    # Winsorization 1%-99% & 5%-95%
    for p_lo, p_hi in [(1.0, 99.0), (5.0, 95.0)]:
        lo, hi = np.percentile(y_raw, [p_lo, p_hi])
        yt = np.clip(y_raw, lo, hi)
        aff = float(np.mean(yt != y_raw) * 100.0)
        m = ElasticNet(alpha=0.0005, l1_ratio=0.20, random_state=42, max_iter=1500).fit(X_tr_ok, yt)
        rows.append(eval_pred(f"EN_WINSOR_{int(p_lo)}_{int(p_hi)}", m.predict(X_oo1), aff, float(np.mean(y_raw > hi) * 100.0), float(np.mean(y_raw < lo) * 100.0)))

    # Volatility-adjusted clipping (daily std * 2.5)
    dsd = pd.Series(y_raw).groupby(t_tr_ok).transform("std").fillna(0.03).values
    yt_vol = np.clip(y_raw, -2.5 * dsd, 2.5 * dsd)
    m_vol = ElasticNet(alpha=0.0005, l1_ratio=0.20, random_state=42, max_iter=1500).fit(X_tr_ok, yt_vol)
    rows.append(eval_pred("EN_VOL_CLIP_2P5SD", m_vol.predict(X_oo1), float(np.mean(yt_vol != y_raw) * 100.0), float(np.mean(y_raw > 2.5 * dsd) * 100.0), float(np.mean(y_raw < -2.5 * dsd) * 100.0)))

    # Cross-sectional rank target (scale-free, zero clipping sensitivity!)
    yt_rk = pd.Series(y_raw).groupby(t_tr_ok).rank(pct=True).values - 0.5
    m_rk = ElasticNet(alpha=0.0005, l1_ratio=0.05, random_state=42, max_iter=1500).fit(X_tr_ok, yt_rk)
    rows.append(eval_pred("EN_RANK_TARGET", m_rk.predict(X_oo1), 0.0, 0.0, 0.0))

    # Huber Loss (robust to outliers without fixed clipping!)
    m_hub = HuberRegressor(epsilon=1.35, alpha=10.0, max_iter=500).fit(X_tr_ok, y_raw)
    rows.append(eval_pred("HUBER_NO_CLIP", m_hub.predict(X_oo1), 0.0, 0.0, 0.0))

    # Ridge on Rank Target (cleanest zero-clip linear benchmark!)
    m_rg_rk = Ridge(alpha=500.0).fit(X_tr_ok, yt_rk)
    rows.append(eval_pred("RIDGE_RANK_TARGET", m_rg_rk.predict(X_oo1), 0.0, 0.0, 0.0))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "v980_label_clipping_and_losses.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
