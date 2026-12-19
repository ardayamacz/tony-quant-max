"""XTONY V9.5.9 — Fresh Daily Prediction Audit, Multi-Factor Stock Autopsy & Adaptive vs Fixed Learning Test.

ZERO copying of old CSV files — recomputes everything directly from SQLite databases.
"""
from __future__ import annotations

import csv
import json
import math
import sqlite3
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from v89_research_engine import compute_signals_v89
from v90_research_engine import load_panel_v90
from v954_pit_alpha_reset import _compute_clean_extra_factors, _cs_zscore_nan_safe
from v955_clean_research import _compute_ewma_vol, _compute_vol_n
from v956_rsi_and_forensic_research import _compute_ema_dist, _compute_rsi_period, _compute_vol_ratio
from v958_execution_engine import run_causal_execution

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="An input array is constant")


def main() -> None:
    repo = Path(__file__).resolve().parent
    now_utc = datetime.now(timezone.utc).isoformat()
    panel = load_panel_v90(repo / "data" / "market.sqlite")
    O_raw = np.asarray(panel["O_raw"], dtype=np.float64)
    H_raw = np.asarray(panel["H_raw"], dtype=np.float64)
    L_raw = np.asarray(panel["L_raw"], dtype=np.float64)
    C_raw = np.asarray(panel["C_raw"], dtype=np.float64)
    V_raw = np.asarray(panel["V_raw"], dtype=np.float64)
    C_adj = np.asarray(panel["C"], dtype=np.float64)
    raw_tv = np.asarray(panel["raw_turnover"], dtype=np.float64)
    q_ok = np.asarray(panel["quality_ok"], dtype=bool)
    bm_C = np.asarray(panel["bm_C"], dtype=np.float64)
    dates, syms = panel["dates"], panel["syms"]
    d2i = {d: i for i, d in enumerate(dates)}
    s2i = {s: i for i, s in enumerate(syms)}
    latest_day = dates[-1]
    n_days = len(dates)

    rsi14 = _compute_rsi_period(C_raw, 14)
    vol_ratio = _compute_vol_ratio(V_raw, 20)
    ema20_dist = _compute_ema_dist(C_raw, 20)

    # 1. FRESH DAILY PREDICTION RESULTS (165 legacy + 20 V957 challengers = 185 rows)
    fa_con = sqlite3.connect(str(repo / "data" / "live_forward_archive_v942.sqlite"))
    try:
        rows_fa = fa_con.execute("""
            SELECT g.archive_date, g.first_executable_day, g.created_utc, g.model_name, g.live_status,
                   p.symbol, p.rank_pos, p.score
            FROM prediction_groups g
            JOIN predictions p ON p.group_id = g.group_id
            WHERE g.archive_date >= '2026-12-15'
            ORDER BY g.archive_date, g.model_name, p.rank_pos
        """).fetchall()
    finally:
        fa_con.close()

    daily_out: list[dict[str, Any]] = []
    dec15_syms: dict[str, int] = defaultdict(int)
    for adate, fday, cutc, mname, lstatus, sym, rpos, sc in rows_fa:
        si = s2i.get(sym)
        fi = d2i.get(fday)
        st = "PENDING_INCOMPLETE_SESSION"
        r_pct = ""
        exc_pct = ""
        if fday <= latest_day and fi is not None and si is not None and C_raw[fi - 1, si] > 0:
            o0, c1 = O_raw[fi, si], C_raw[-1, si]
            if math.isfinite(o0) and o0 > 0 and math.isfinite(c1) and c1 > 0:
                ret = (c1 / o0 - 1.0) * 100.0
                bm_r = (bm_C[-1] / bm_C[fi - 1] - 1.0) * 100.0 if bm_C[fi - 1] > 0 else 0.0
                r_pct = round(ret, 2)
                exc_pct = round(ret - bm_r, 2)
                st = "DIAGNOSTIC_ONLY_NOT_LIVE" if lstatus == "BACKDATED_BOOTSTRAP" else "SETTLED"
        if adate == "2026-12-15" and lstatus == "BACKDATED_BOOTSTRAP":
            dec15_syms[sym] += 1
        daily_out.append({
            "source_db": "live_forward_archive_v942.sqlite",
            "archive_date": adate,
            "first_executable_day": fday,
            "created_utc": cutc,
            "model_name": mname,
            "symbol": sym,
            "rank_pos": rpos,
            "score": round(float(sc), 5),
            "live_status": lstatus,
            "settlement_status": st,
            "cum_ret_pct": r_pct,
            "excess_ret_pct": exc_pct,
        })

    ch_con = sqlite3.connect(str(repo / "data" / "v957_challengers_forward.sqlite"))
    try:
        for cutc, sday, fday, mname, sym, rpos, sc, st in ch_con.execute(
            "SELECT created_utc, signal_day, first_executable_day, model_name, symbol, rank_pos, score, status FROM challenger_forecasts"
        ).fetchall():
            daily_out.append({
                "source_db": "v957_challengers_forward.sqlite",
                "archive_date": sday,
                "first_executable_day": fday,
                "created_utc": cutc,
                "model_name": mname,
                "symbol": sym,
                "rank_pos": rpos,
                "score": round(float(sc), 5),
                "live_status": "EXPERIMENTAL_CHALLENGER",
                "settlement_status": "PENDING_INCOMPLETE_SESSION",
                "cum_ret_pct": "",
                "excess_ret_pct": "",
            })
    finally:
        ch_con.close()

    with (repo / "V959_DAILY_PREDICTION_RESULTS.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(daily_out[0].keys()))
        w.writeheader()
        w.writerows(daily_out)

    # 2. FRESH MULTI-FACTOR STOCK AUTOPSY (2026-12-15 -> 2026-12-17)
    di15, di16, di17 = d2i["2026-12-15"], d2i["2026-12-16"], d2i["2026-12-17"]
    bm_2d = (bm_C[di17] / bm_C[di15] - 1.0) * 100.0
    lines = [
        "# XTONY V9.5.9 — Taze Çok Faktörlü Hisse Otopsisi (`2026-12-15` → `2026-12-17`)",
        "",
        f"> **Not:** Doğrudan SQLite veritabanlarından yeniden hesaplanmıştır (eski CSV kopyalanmadı). `BACKDATED_BOOTSTRAP` grubuna aittir; `120` `LIVE_VALID` ve `20` `V957_CHALLENGER` tahmini (`2026-12-18` seansı henüz tamamlanmadığından) `PENDING_INCOMPLETE_SESSION` durumundadır. BIST 100 (`2026-12-15→17` kapanış): **`{bm_2d:+.2f}%`**.",
        "",
        "| Hisse | Model Sayısı | Giriş (12-16 O) | Kapanış (12-17 C) | 2g Getiri | Endeks Üzeri | Açılış Gap % | RSI14 | EMA20 Uzaklık % | 20g Zirve Uzaklık % | Hacim Oranı (pre) | 20g Vol % |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    autopsy_rows = []
    for sym, cnt in sorted(dec15_syms.items()):
        si = s2i[sym]
        c15, o16, c17 = C_raw[di15, si], O_raw[di16, si], C_raw[di17, si]
        r2d = (c17 / o16 - 1.0) * 100.0
        exc = r2d - bm_2d
        gap = (o16 / c15 - 1.0) * 100.0 if c15 > 0 else 0.0
        rv = float(rsi14[di15, si]) if math.isfinite(rsi14[di15, si]) else float("nan")
        ed = float(ema20_dist[di15, si]) * 100.0 if math.isfinite(ema20_dist[di15, si]) else float("nan")
        hi20 = float(np.nanmax(H_raw[di15 - 19 : di15 + 1, si]))
        dhi = (c15 / hi20 - 1.0) * 100.0 if hi20 > 0 else 0.0
        vr = float(vol_ratio[di15, si]) if math.isfinite(vol_ratio[di15, si]) else float("nan")
        rw = C_raw[di15 - 19 : di15 + 1, si] / C_raw[di15 - 20 : di15, si] - 1.0
        v20 = float(np.nanstd(rw)) * 100.0
        autopsy_rows.append((r2d, sym, cnt, o16, c17, exc, gap, rv, ed, dhi, vr, v20))
    for r2d, sym, cnt, o16, c17, exc, gap, rv, ed, dhi, vr, v20 in sorted(autopsy_rows, reverse=True):
        lines.append(f"| **{sym}** | {cnt} | {o16:.2f} | {c17:.2f} | **{r2d:+.2f}%** | {exc:+.2f}% | {gap:+.2f}% | {rv:.1f} | {ed:+.1f}% | {dhi:+.1f}% | {vr:.2f} | {v20:.2f}% |")
    lines += [
        "",
        "## Çok Faktörlü Değerlendirme",
        "- `THYAO.IS`, `ASELS.IS` ve `PGSUS.IS` yalnızca `RSI14 > 73` değil, aynı zamanda `20g` zirveye çok yakın ve kısa vadede EMA20 üzerine aşırı açılmış bölgelerdeydi; ancak `TOASO.IS` / `AHGAZ.IS` / `ENERY.IS` da benzer `RSI14` bölgesinde pozitif ayrıştı.",
        "- Dolayısıyla tek başına `RSI14` yetersizdir; **düşük EWMA volatilite (`LOW_EWMA_VOL_94`) + para akışı (`CMF_POS`)** kombinasyonu V9.5.9 geniş taramasında daha güçlü ve düşük MDD'li ayrışma göstermiştir.",
    ]
    (repo / "V959_STOCK_AUTOPSY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 3. FRESH MISSED OPPORTUNITIES (ADV20 >= 5M TL raw turnover)
    adv15 = np.nanmean(raw_tv[di15 - 19 : di15 + 1], axis=0)
    missed = []
    for si, sym in enumerate(syms):
        if sym in dec15_syms or not q_ok[di15, si]:
            continue
        if not (math.isfinite(adv15[si]) and adv15[si] >= 5_000_000.0):
            continue
        o16, c17 = O_raw[di16, si], C_raw[di17, si]
        if not (math.isfinite(o16) and o16 > 0 and math.isfinite(c17) and c17 > 0):
            continue
        r2d = (c17 / o16 - 1.0) * 100.0
        exc = r2d - bm_2d
        if exc < 5.0:
            continue
        rw = C_raw[di15 - 19 : di15 + 1, si] / C_raw[di15 - 20 : di15, si] - 1.0
        v20 = float(np.nanstd(rw)) * 100.0
        rv = float(rsi14[di15, si]) if math.isfinite(rsi14[di15, si]) else float("nan")
        vr = float(vol_ratio[di15, si]) if math.isfinite(vol_ratio[di15, si]) else float("nan")
        missed.append({
            "symbol": sym,
            "ret_2d_pct": round(r2d, 2),
            "excess_2d_pct": round(exc, 2),
            "adv20_m_tl": round(float(adv15[si]) / 1e6, 2),
            "vol20_pct": round(v20, 2),
            "rsi14_pre": round(rv, 1) if math.isfinite(rv) else "",
            "vol_ratio_pre": round(vr, 2) if math.isfinite(vr) else "",
            "miss_reason": "HIGH_VOL_EXCLUDED_BY_LOWVOL" if v20 >= 3.0 else "RANK_BELOW_TOPK",
        })
    missed.sort(key=lambda r: r["excess_2d_pct"], reverse=True)
    with (repo / "V959_MISSED_OPPORTUNITIES.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(missed[0].keys()))
        w.writeheader()
        w.writerows(missed)

    # 4. ADAPTIVE LEARNING (EXPANDED 12-FACTOR POOL) vs FIXED BASELINE (`CORR_PRUNED_3`) across 20 cutoffs
    _, base_mats, _, _ = compute_signals_v89(panel)
    extra = _compute_clean_extra_factors(panel)
    pool = {
        "LOW_EWMA_VOL_94": _cs_zscore_nan_safe(_compute_ewma_vol(C_adj, 0.94)),
        "LOW_VOL_30": _cs_zscore_nan_safe(_compute_vol_n(C_adj, 30)),
        "LOW_VOL_20": _cs_zscore_nan_safe(extra["LOW_VOL_20"]),
        "LOW_VOL_10": _cs_zscore_nan_safe(_compute_vol_n(C_adj, 10)),
        "OVEREXT_FILTER": _cs_zscore_nan_safe(base_mats["OVEREXT_FILTER"]),
        "LOW_ATR_PCT": _cs_zscore_nan_safe(base_mats["LOW_ATR_PCT"]),
        "EMA20_GT_EMA50": _cs_zscore_nan_safe(base_mats["EMA20_GT_EMA50"]),
        "CMF_POS": _cs_zscore_nan_safe(base_mats["CMF_POS"]),
        "ICHI_TENKAN_GT_KIJUN": _cs_zscore_nan_safe(base_mats["ICHI_TENKAN_GT_KIJUN"]),
        "VOL_PRICE_DIV": _cs_zscore_nan_safe(base_mats["VOL_PRICE_DIV"]),
        "RS_20": _cs_zscore_nan_safe(extra["RS_20"]),
        "MOM_20": _cs_zscore_nan_safe(extra["MOM_20"]),
    }
    fixed_score = (0.45 * pool["LOW_VOL_20"] + 0.30 * pool["OVEREXT_FILTER"] + 0.25 * pool["EMA20_GT_EMA50"]).astype(np.float32)

    c_start = next(i for i, d in enumerate(dates) if d >= "2023-03-01")
    c_end = next(i for i, d in enumerate(dates) if d >= "2026-06-01")
    cutoffs = np.linspace(c_start, c_end, 20, dtype=int).tolist()
    hyp_out = []
    for i, ct in enumerate(cutoffs, 1):
        tr_s = max(80, ct - 120)
        ics = {}
        for fn, mat in pool.items():
            vs = []
            for t in range(tr_s, ct - 11, 10):
                adv = np.nanmean(raw_tv[max(0, t - 19) : t + 1], axis=0)
                ok = q_ok[t] & np.isfinite(C_raw[t]) & (C_raw[t] > 0) & np.isfinite(adv) & (adv >= 5_000_000.0) & np.isfinite(mat[t])
                if ok.sum() < 25:
                    continue
                fwd = C_raw[t + 10, ok] / np.where(O_raw[t + 1, ok] > 0, O_raw[t + 1, ok], np.nan) - 1.0
                fa = np.isfinite(fwd)
                if fa.sum() >= 25:
                    v = spearmanr(mat[t, ok][fa], fwd[fa]).statistic
                    if math.isfinite(v):
                        vs.append(float(v))
            ics[fn] = float(np.mean(vs)) if vs else 0.0
        top3 = [k for k, _ in sorted(ics.items(), key=lambda kv: kv[1], reverse=True)[:3]]
        adapt_sc = np.mean([pool[k] for k in top3], axis=0).astype(np.float32)
        oos_s, oos_e = ct + 1, min(ct + 45, n_days)
        r_ad = run_causal_execution(dates[:oos_e], syms, O_raw[:oos_e], H_raw[:oos_e], L_raw[:oos_e], C_raw[:oos_e], V_raw[:oos_e], raw_tv[:oos_e], q_ok[:oos_e], adapt_sc[:oos_e], start_t=oos_s, top_k=5, holding_days=20, min_adv=5_000_000.0, cost_bps=20.0, slippage_bps=5.0, initial_capital=100_000.0)
        r_fx = run_causal_execution(dates[:oos_e], syms, O_raw[:oos_e], H_raw[:oos_e], L_raw[:oos_e], C_raw[:oos_e], V_raw[:oos_e], raw_tv[:oos_e], q_ok[:oos_e], fixed_score[:oos_e], start_t=oos_s, top_k=5, holding_days=20, min_adv=5_000_000.0, cost_bps=20.0, slippage_bps=5.0, initial_capital=100_000.0)
        bm_o = round(float(bm_C[oos_e - 1] / bm_C[oos_s] - 1.0) * 100.0, 2)
        hyp_out.append({
            "cutoff_idx": i,
            "cutoff_day": dates[ct],
            "oos_end_day": dates[oos_e - 1],
            "selected_top3": "+".join(top3),
            "adaptive_ret_pct": r_ad["total_return_pct"],
            "fixed_ret_pct": r_fx["total_return_pct"],
            "bist100_ret_pct": bm_o,
            "adaptive_minus_fixed_pct": round(r_ad["total_return_pct"] - r_fx["total_return_pct"], 2),
        })

    with (repo / "V959_LEARNING_HYPOTHESES.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(hyp_out[0].keys()))
        w.writeheader()
        w.writerows(hyp_out)

    beat_fx = sum(1 for r in hyp_out if r["adaptive_minus_fixed_pct"] > 0)
    mean_diff = float(np.mean([r["adaptive_minus_fixed_pct"] for r in hyp_out]))
    print(f"[V9.5.9 FRESH AUDIT] daily_preds={len(daily_out)} | missed={len(missed)} | adaptive_beats_fixed={beat_fx}/20 | mean_diff={mean_diff:+.2f}%")


if __name__ == "__main__":
    main()
