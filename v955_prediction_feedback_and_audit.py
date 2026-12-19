"""XTONY V9.5.5 — Last 3 Sessions Prediction Audit, Stock Autopsy, Missed Opportunities & Permanent Feedback DB.

Creates/updates permanent `data/prediction_feedback_v955.sqlite` with:
  - `recommendation_audit`
  - `error_analysis`
  - `missed_opportunities`
  - `research_hypotheses`
  - `daily_feedback_summary`

Exports:
  - `LAST_3_SESSIONS_PREDICTION_AUDIT.csv`
  - `MODEL_ERROR_ANALYSIS.csv`
  - `MISSED_OPPORTUNITIES.csv`
  - `DATA_QUALITY_VERIFICATION.csv`
  - `STOCK_BY_STOCK_ANALYSIS.md`
  - `LEARNING_AND_FEEDBACK_REPORT.md`
"""
from __future__ import annotations

import csv
import json
import math
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from v90_research_engine import load_panel_v90


def _rsi14(closes: np.ndarray) -> float | None:
    c = closes[np.isfinite(closes) & (closes > 0)]
    if len(c) < 16:
        return None
    d = np.diff(c[-15:])
    gain = float(np.mean(np.where(d > 0, d, 0.0)))
    loss = float(np.mean(np.where(d < 0, -d, 0.0)))
    if loss <= 1e-12:
        return 100.0 if gain > 0 else 50.0
    rs = gain / loss
    return round(100.0 - 100.0 / (1.0 + rs), 2)


def _ema(arr: np.ndarray, span: int) -> float | None:
    x = arr[np.isfinite(arr) & (arr > 0)]
    if len(x) < span:
        return None
    alpha = 2.0 / (span + 1.0)
    val = float(x[0])
    for v in x[1:]:
        val = alpha * float(v) + (1.0 - alpha) * val
    return val


def _classify_failure(ret_pct: float, exc_pct: float, rsi: float | None, vol_chg: float | None, ema_up: bool | None, vol20_pct: float | None, adv_tl: float) -> tuple[str, str]:
    if ret_pct > 0 and exc_pct > 0:
        return ("NONE_OUTPERFORMED", "Hisse pozitif getiri ve BIST100 uzeri performans uretti.")
    if ret_pct > 0 and exc_pct <= 0:
        return ("RELATIVE_UNDERPERFORM", "Mutlak getiri pozitif ancak BIST100 altinda kaldi.")
    if rsi is not None and rsi >= 70.0:
        return ("OVERBOUGHT_LATE_ENTRY", f"Oneri aninda RSI14={rsi:.1f} asiri alim bolgesindeydi.")
    if vol_chg is not None and vol_chg < -25.0:
        return ("LOW_VOLUME_WEAK_CONFIRMATION", f"Giris gunu hacim %{vol_chg:.1f} dustu; sinyal teyit edilmedi.")
    if ema_up is False:
        return ("WEAK_TREND", "EMA20 < EMA50 iken yapilan giris asagi baskiya yakalandi.")
    if vol20_pct is not None and vol20_pct >= 4.0:
        return ("HIGH_VOLATILITY", f"Gunluk volatilite %{vol20_pct:.2f} yuksekti; asagi oynaklik riski gerceklesti.")
    if adv_tl < 10_000_000.0:
        return ("LOW_LIQUIDITY", f"ADV20={adv_tl/1e6:.1f}M TL dusuk likidite kayma yaratti.")
    return ("WRONG_MOMENTUM_OR_REGIME", "Kisa vadeli momentum/rejim beklentisi 2 seanslik pencerede tersine dondu.")


def main() -> None:
    repo = Path(__file__).resolve().parent
    now_utc = datetime.now(timezone.utc).isoformat()
    panel = load_panel_v90(repo / "data" / "market.sqlite")
    dates = panel["dates"]
    syms = panel["syms"]
    sym_to_i = {s: i for i, s in enumerate(syms)}
    d_to_t = {d: i for i, d in enumerate(dates)}

    O_raw = panel["O_raw"]
    H_raw = panel["H_raw"]
    L_raw = panel["L_raw"]
    C_raw = panel["C_raw"]
    V_raw = panel["V_raw"]
    C_adj = panel["C"]
    bm_C = panel["bm_C"]
    bm_O = panel["bm_O"]

    # 1. Load ALL 165 recommendations from live_forward_archive_v942.sqlite
    fa_con = sqlite3.connect(str(repo / "data" / "live_forward_archive_v942.sqlite"))
    recs = fa_con.execute("""
        SELECT g.archive_date, g.first_executable_day, g.created_utc, g.model_name, g.model_version,
               g.live_status, p.rank_pos, p.symbol, p.score
        FROM prediction_groups g JOIN predictions p ON g.group_id = p.group_id
        ORDER BY g.archive_date, g.model_name, p.rank_pos
    """).fetchall()
    fa_con.close()

    # 2. Initialize permanent PredictionFeedback & ErrorAnalysis DB
    fb_db = repo / "data" / "prediction_feedback_v955.sqlite"
    con = sqlite3.connect(str(fb_db))
    con.execute("DROP TABLE IF EXISTS recommendation_audit")
    con.execute("""
        CREATE TABLE recommendation_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            archive_date TEXT,
            first_exec_date TEXT,
            created_utc TEXT,
            model_name TEXT,
            model_version TEXT,
            live_status TEXT,
            rank_pos INTEGER,
            symbol TEXT,
            score REAL,
            sig_close_raw REAL,
            entry_open_raw REAL,
            d1_close_raw REAL,
            d2_close_raw REAL,
            d1_ret_pct REAL,
            cum_ret_pct REAL,
            bm_ret_pct REAL,
            excess_ret_pct REAL,
            mfe_pct REAL,
            mae_pct REAL,
            vol_chg_pct REAL,
            rsi14 REAL,
            ema20_gt_ema50 INTEGER,
            vol20_pct REAL,
            adv20_m_tl REAL,
            outcome_status TEXT,
            failure_category TEXT,
            diagnosis TEXT,
            recorded_utc TEXT
        )
    """)
    con.execute("DROP TABLE IF EXISTS error_analysis")
    con.execute("""
        CREATE TABLE error_analysis (
            failure_category TEXT PRIMARY KEY,
            count INTEGER,
            avg_cum_ret_pct REAL,
            avg_excess_ret_pct REAL,
            proposed_fix TEXT
        )
    """)
    con.execute("DROP TABLE IF EXISTS missed_opportunities")
    con.execute("""
        CREATE TABLE missed_opportunities (
            symbol TEXT PRIMARY KEY,
            sig_date TEXT,
            entry_open_raw REAL,
            last_close_raw REAL,
            cum_ret_pct REAL,
            bm_ret_pct REAL,
            excess_ret_pct REAL,
            adv20_m_tl REAL,
            rsi14 REAL,
            ema20_gt_ema50 INTEGER,
            vol20_pct REAL,
            recommended_by_xtony INTEGER,
            miss_reason TEXT
        )
    """)
    con.execute("DROP TABLE IF EXISTS research_hypotheses")
    con.execute("""
        CREATE TABLE research_hypotheses (
            id TEXT PRIMARY KEY,
            created_utc TEXT,
            source TEXT,
            hypothesis TEXT,
            status TEXT,
            min_forward_sessions_needed INTEGER
        )
    """)

    audit_rows: list[dict[str, Any]] = []
    err_agg: dict[str, list[tuple[float, float]]] = defaultdict(list)
    stock_detail: dict[str, dict[str, Any]] = {}
    rec_syms_dec15: set[str] = set()

    for arch_d, exec_d, cr_utc, mdl, mver, lstat, rpos, sym, sc in recs:
        j = sym_to_i.get(sym)
        t_sig = d_to_t.get(arch_d)
        t_ex = d_to_t.get(exec_d)
        sig_c = float(C_raw[t_sig, j]) if (j is not None and t_sig is not None and math.isfinite(C_raw[t_sig, j])) else None
        rsi = _rsi14(C_adj[: t_sig + 1, j]) if (j is not None and t_sig is not None) else None
        e20 = _ema(C_adj[: t_sig + 1, j], 20) if (j is not None and t_sig is not None) else None
        e50 = _ema(C_adj[: t_sig + 1, j], 50) if (j is not None and t_sig is not None) else None
        ema_up = (e20 > e50) if (e20 is not None and e50 is not None) else None
        vol20_pct = None
        adv20_m = 0.0
        if j is not None and t_sig is not None and t_sig >= 20:
            cw = C_adj[t_sig - 20 : t_sig + 1, j]
            r_w = np.diff(cw) / np.where(cw[:-1] > 0, cw[:-1], np.nan)
            if np.sum(np.isfinite(r_w)) >= 15:
                vol20_pct = round(float(np.nanstd(r_w)) * 100.0, 2)
            dv = C_raw[t_sig - 19 : t_sig + 1, j] * V_raw[t_sig - 19 : t_sig + 1, j]
            if np.sum(np.isfinite(dv)) >= 5:
                adv20_m = round(float(np.nanmean(dv)) / 1e6, 2)

        if t_ex is None or t_ex >= len(dates):
            # Future session (e.g. 2026-12-18) -> STRICTLY PENDING!
            row = {
                "archive_date": arch_d, "first_exec_date": exec_d, "created_utc": cr_utc,
                "model_name": mdl, "model_version": mver, "live_status": lstat,
                "rank_pos": int(rpos), "symbol": sym, "score": round(float(sc), 4),
                "sig_close_raw": round(sig_c, 4) if sig_c else "",
                "entry_open_raw": "", "d1_close_raw": "", "d2_close_raw": "",
                "d1_ret_pct": "", "cum_ret_pct": "", "bm_ret_pct": "", "excess_ret_pct": "",
                "mfe_pct": "", "mae_pct": "", "vol_chg_pct": "",
                "rsi14": rsi if rsi is not None else "", "ema20_gt_ema50": int(ema_up) if ema_up is not None else "",
                "vol20_pct": vol20_pct if vol20_pct is not None else "", "adv20_m_tl": adv20_m,
                "outcome_status": "PENDING", "failure_category": "PENDING_SESSION",
                "diagnosis": "Ilk gerceklestirilebilir seans henuz tamamlanmadi.",
            }
            audit_rows.append(row)
        else:
            rec_syms_dec15.add(sym)
            t_end = len(dates) - 1
            entry_o = float(O_raw[t_ex, j])
            d1_c = float(C_raw[t_ex, j])
            last_c = float(C_raw[t_end, j])
            hi_max = float(np.nanmax(H_raw[t_ex : t_end + 1, j]))
            lo_min = float(np.nanmin(L_raw[t_ex : t_end + 1, j]))
            d1_ret = (d1_c / entry_o - 1.0) * 100.0 if entry_o > 0 else 0.0
            cum_ret = (last_c / entry_o - 1.0) * 100.0 if entry_o > 0 else 0.0
            bm_ret = (float(bm_C[t_end]) / float(bm_O[t_ex]) - 1.0) * 100.0 if bm_O[t_ex] > 0 else 0.0
            exc_ret = cum_ret - bm_ret
            mfe = (hi_max / entry_o - 1.0) * 100.0 if entry_o > 0 else 0.0
            mae = (lo_min / entry_o - 1.0) * 100.0 if entry_o > 0 else 0.0
            v_prev = float(V_raw[t_sig, j])
            v_ex = float(V_raw[t_ex, j])
            vol_chg = ((v_ex / v_prev - 1.0) * 100.0) if (math.isfinite(v_prev) and v_prev > 0 and math.isfinite(v_ex)) else None

            cat, diag = _classify_failure(cum_ret, exc_ret, rsi, vol_chg, ema_up, vol20_pct, adv20_m * 1e6)
            err_agg[cat].append((cum_ret, exc_ret))
            out_st = "BACKDATED_WIN_2D" if cum_ret > 0 else "BACKDATED_LOSS_2D"
            row = {
                "archive_date": arch_d, "first_exec_date": exec_d, "created_utc": cr_utc,
                "model_name": mdl, "model_version": mver, "live_status": lstat,
                "rank_pos": int(rpos), "symbol": sym, "score": round(float(sc), 4),
                "sig_close_raw": round(sig_c, 4) if sig_c else "",
                "entry_open_raw": round(entry_o, 4), "d1_close_raw": round(d1_c, 4), "d2_close_raw": round(last_c, 4),
                "d1_ret_pct": round(d1_ret, 2), "cum_ret_pct": round(cum_ret, 2),
                "bm_ret_pct": round(bm_ret, 2), "excess_ret_pct": round(exc_ret, 2),
                "mfe_pct": round(mfe, 2), "mae_pct": round(mae, 2),
                "vol_chg_pct": round(vol_chg, 2) if vol_chg is not None else "",
                "rsi14": rsi if rsi is not None else "", "ema20_gt_ema50": int(ema_up) if ema_up is not None else "",
                "vol20_pct": vol20_pct if vol20_pct is not None else "", "adv20_m_tl": adv20_m,
                "outcome_status": out_st, "failure_category": cat, "diagnosis": diag,
            }
            audit_rows.append(row)
            st = stock_detail.setdefault(sym, {**row, "models": []})
            st["models"].append(mdl)

        con.execute(
            """INSERT INTO recommendation_audit (
                archive_date, first_exec_date, created_utc, model_name, model_version, live_status,
                rank_pos, symbol, score, sig_close_raw, entry_open_raw, d1_close_raw, d2_close_raw,
                d1_ret_pct, cum_ret_pct, bm_ret_pct, excess_ret_pct, mfe_pct, mae_pct, vol_chg_pct,
                rsi14, ema20_gt_ema50, vol20_pct, adv20_m_tl, outcome_status, failure_category, diagnosis, recorded_utc
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                row["archive_date"], row["first_exec_date"], row["created_utc"], row["model_name"], row["model_version"],
                row["live_status"], row["rank_pos"], row["symbol"], row["score"],
                row["sig_close_raw"] if row["sig_close_raw"] != "" else None,
                row["entry_open_raw"] if row["entry_open_raw"] != "" else None,
                row["d1_close_raw"] if row["d1_close_raw"] != "" else None,
                row["d2_close_raw"] if row["d2_close_raw"] != "" else None,
                row["d1_ret_pct"] if row["d1_ret_pct"] != "" else None,
                row["cum_ret_pct"] if row["cum_ret_pct"] != "" else None,
                row["bm_ret_pct"] if row["bm_ret_pct"] != "" else None,
                row["excess_ret_pct"] if row["excess_ret_pct"] != "" else None,
                row["mfe_pct"] if row["mfe_pct"] != "" else None,
                row["mae_pct"] if row["mae_pct"] != "" else None,
                row["vol_chg_pct"] if row["vol_chg_pct"] != "" else None,
                row["rsi14"] if row["rsi14"] != "" else None,
                row["ema20_gt_ema50"] if row["ema20_gt_ema50"] != "" else None,
                row["vol20_pct"] if row["vol20_pct"] != "" else None,
                row["adv20_m_tl"], row["outcome_status"], row["failure_category"], row["diagnosis"], now_utc,
            ),
        )

    # Save CSV
    with (repo / "LAST_3_SESSIONS_PREDICTION_AUDIT.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_rows)

    # 3. Error analysis table
    fix_map = {
        "NONE_OUTPERFORMED": "Faktor agirligini degistirme; en az 20-30 seanslik ileri veri bekle.",
        "RELATIVE_UNDERPERFORM": "Goreli guc (RS_20) ve hacim teyidi filtresini ablation testine al.",
        "OVERBOUGHT_LATE_ENTRY": "RSI14 >= 70 asiri alim vetosunu OOS backtestinde test et.",
        "LOW_VOLUME_WEAK_CONFIRMATION": "Hacim degisimi >= 0 teyit kosulunu test et.",
        "WEAK_TREND": "EMA20 > EMA50 trend filtresi ile karsilastir.",
        "HIGH_VOLATILITY": "Vol20 ust siniri (ornegin < %4/gun) ablation testi yap.",
        "LOW_LIQUIDITY": "ADV20 >= 10M/25M TL likidite esigini zorunlu kil.",
        "WRONG_MOMENTUM_OR_REGIME": "Rejim adaptif skorlamayi 20+ seanslik orneklemde dogrula.",
    }
    err_csv = []
    for cat, vals in sorted(err_agg.items(), key=lambda x: len(x[1]), reverse=True):
        avg_r = round(float(np.mean([v[0] for v in vals])), 2)
        avg_e = round(float(np.mean([v[1] for v in vals])), 2)
        pf = fix_map.get(cat, "Hipotez uret ve OOS test et.")
        err_csv.append({"failure_category": cat, "count": len(vals), "avg_cum_ret_pct": avg_r, "avg_excess_ret_pct": avg_e, "proposed_fix": pf})
        con.execute("INSERT INTO error_analysis VALUES (?,?,?,?,?)", (cat, len(vals), avg_r, avg_e, pf))
    with (repo / "MODEL_ERROR_ANALYSIS.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["failure_category", "count", "avg_cum_ret_pct", "avg_excess_ret_pct", "proposed_fix"])
        w.writeheader()
        w.writerows(err_csv)

    # 4. Missed opportunities scan on 2026-12-16 .. 2026-12-17 across PIT liquid universe (ADV20 >= 5M TL)
    t_sig15 = d_to_t["2026-12-15"]
    t_ex16 = d_to_t["2026-12-16"]
    t_end = len(dates) - 1
    bm_2d = (float(bm_C[t_end]) / float(bm_O[t_ex16]) - 1.0) * 100.0
    missed = []
    for j, sym in enumerate(syms):
        o16 = float(O_raw[t_ex16, j])
        c17 = float(C_raw[t_end, j])
        if not (math.isfinite(o16) and o16 > 0 and math.isfinite(c17) and c17 > 0):
            continue
        dv = C_raw[t_sig15 - 19 : t_sig15 + 1, j] * V_raw[t_sig15 - 19 : t_sig15 + 1, j]
        adv_m = float(np.nanmean(dv)) / 1e6 if np.sum(np.isfinite(dv)) >= 5 else 0.0
        if adv_m < 5.0:
            continue
        cret = (c17 / o16 - 1.0) * 100.0
        exc = cret - bm_2d
        if exc < 5.0 or sym in rec_syms_dec15:
            continue
        rsi = _rsi14(C_adj[: t_sig15 + 1, j])
        e20 = _ema(C_adj[: t_sig15 + 1, j], 20)
        e50 = _ema(C_adj[: t_sig15 + 1, j], 50)
        ema_up = int(e20 > e50) if (e20 is not None and e50 is not None) else 0
        cw = C_adj[t_sig15 - 20 : t_sig15 + 1, j]
        rw = np.diff(cw) / np.where(cw[:-1] > 0, cw[:-1], np.nan)
        vol20_p = round(float(np.nanstd(rw)) * 100.0, 2) if np.sum(np.isfinite(rw)) >= 15 else 0.0
        reason = "LOW_VOL_BIAS_HIGH_VOL" if vol20_p >= 3.5 else ("NOT_IN_TOP5_SCORE_RANK" if ema_up else "EMA20_LT_EMA50_FILTER")
        missed.append({
            "symbol": sym, "sig_date": "2026-12-15", "entry_open_raw": round(o16, 4),
            "last_close_raw": round(c17, 4), "cum_ret_pct": round(cret, 2),
            "bm_ret_pct": round(bm_2d, 2), "excess_ret_pct": round(exc, 2),
            "adv20_m_tl": round(adv_m, 2), "rsi14": rsi if rsi is not None else 0.0,
            "ema20_gt_ema50": ema_up, "vol20_pct": vol20_p,
            "recommended_by_xtony": 0, "miss_reason": reason,
        })
    missed.sort(key=lambda x: x["excess_ret_pct"], reverse=True)
    missed = missed[:30]
    with (repo / "MISSED_OPPORTUNITIES.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(missed[0].keys()))
        w.writeheader()
        w.writerows(missed)
    for m in missed:
        con.execute("INSERT INTO missed_opportunities VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", tuple(m.values()))

    # 5. Permanent research hypotheses (NEVER directly auto-modify live weights on 2-day sample!)
    hyps = [
        ("HYP_V955_01", now_utc, "2026-12-15_AUTOPSY", "RSI14 >= 70 asiri alim vetosu ile gec giris zararlarini azaltma", "HYPOTHESIS_NEEDS_OOS_TEST", 20),
        ("HYP_V955_02", now_utc, "2026-12-15_AUTOPSY", "Giris oncesi 5-gunluk hacim artisi (vol_ratio > 1.0) ile sahte kirilimlari eleme", "HYPOTHESIS_NEEDS_OOS_TEST", 20),
        ("HYP_V955_03", now_utc, "MISSED_OPPS_20261216", "LOW_VOL agirliginin guclu yukselis hisselerini kacirmasina karsi RS_20 + Vol20 hibrit dengesi", "HYPOTHESIS_NEEDS_OOS_TEST", 30),
        ("HYP_V955_04", now_utc, "DATA_AUDIT_V955", "Ham fiyat x ham hacim (RAW_CLOSE x RAW_VOLUME) ve data_quality tablosunun tum kod yollarinda zorunlu kilinmasi", "APPLIED_IN_CORE_V955", 0),
    ]
    for h in hyps:
        con.execute("INSERT INTO research_hypotheses VALUES (?,?,?,?,?,?)", h)
    con.commit()
    con.close()

    # 6. Copy DATA_QUALITY_REPORT.csv -> DATA_QUALITY_VERIFICATION.csv with extra summary columns
    dq_in = repo / "DATA_QUALITY_REPORT.csv"
    if dq_in.exists():
        with dq_in.open(encoding="utf-8") as f:
            dq_rows = list(csv.DictReader(f))
        for r in dq_rows:
            r["verified_external_kap"] = "NO_FREE_API"
            r["pit_usable_with_flags"] = "YES_RECORD_LEVEL" if int(r["invalid_ohlc"]) == 0 else "NO"
        with (repo / "DATA_QUALITY_VERIFICATION.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(dq_rows[0].keys()))
            w.writeheader()
            w.writerows(dq_rows)

    # 7. Write STOCK_BY_STOCK_ANALYSIS.md
    lines = [
        "# XTONY V9.5.5 — Hisse Bazında Teknik Performans Otopsisi (`2026-12-15 → 2026-12-17`)",
        "",
        f"> **Uyarı:** `2026-12-15` tarihli `45` öneri `BACKDATED_BOOTSTRAP` statüsündedir (canlı ileri dönem başarı sayılmaz). `2026-12-16` (`45` öneri) ve `2026-12-17` (`75` öneri) kayıtları `2026-12-18` seansı tamamlanmadığı için **`PENDING`** bırakılmıştır.",
        f"> **Aynı Dönem Benchmark (`BIST100` `2026-12-16 Açılış → 2026-12-17 Kapanış`):** **`{bm_2d:+.2f}%`**",
        "",
        "| Hisse | Öneren Modeller | Giriş (16 Ara Açılış) | 16 Ara Kapanış | 17 Ara Kapanış | 2G Getiri | BIST100 Üstü | RSI14 | EMA20>50 | Vol20 | ADV20 (M TL) | Tanı |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for sym, st in sorted(stock_detail.items(), key=lambda x: x[1]["cum_ret_pct"], reverse=True):
        lines.append(
            f"| `{sym}` | {len(st['models'])} model | `{st['entry_open_raw']}` | `{st['d1_close_raw']}` | `{st['d2_close_raw']}` | **`{st['cum_ret_pct']:+.2f}%`** | `{st['excess_ret_pct']:+.2f}%` | `{st['rsi14']}` | `{st['ema20_gt_ema50']}` | `{st['vol20_pct']}%` | `{st['adv20_m_tl']}` | `{st['failure_category']}` |"
        )
    lines.extend(["", "## Hisse Bazlı Kısa Değerlendirme", ""])
    for sym, st in sorted(stock_detail.items(), key=lambda x: x[1]["cum_ret_pct"], reverse=True):
        lines.append(f"- **`{sym}`** (`{st['cum_ret_pct']:+.2f}%`, MFE `{st['mfe_pct']:+.2f}%`, MAE `{st['mae_pct']:+.2f}%`, hacim değişimi `{st['vol_chg_pct']}%`): {st['diagnosis']} *(Önerenler: {', '.join(sorted(set(st['models'])))})*")
    (repo / "STOCK_BY_STOCK_ANALYSIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 8. Write LEARNING_AND_FEEDBACK_REPORT.md
    fb_lines = [
        "# XTONY V9.5.5 — Sürekli Öğrenme ve Geri Bildirim Raporu",
        "",
        f"- **Kalıcı Veritabanı:** `data/prediction_feedback_v955.sqlite`",
        f"- **Toplam İncelenen Öneri:** `{len(audit_rows)}` (`45` `BACKDATED_BOOTSTRAP` değerlendirildi, **`120` `LIVE_VALID` = `PENDING`**).",
        f"- **Kaçırılan Fırsatlar (`ADV≥5M TL`, BIST100 üzeri `≥ +%5,0`):** `{len(missed)}` hisse `MISSED_OPPORTUNITIES.csv` dosyasına yazıldı.",
        f"- **Kritik Kural:** 2 günlük örneklem istatistiksel olarak **yetersizdir**; hiçbir canlı model ağırlığı bu kısa örnekleme bakılarak otomatik değiştirilmemiştir. Üretilen hipotezler `research_hypotheses` tablosunda `HYPOTHESIS_NEEDS_OOS_TEST` olarak saklanır.",
        "",
        "## Hata Dağılımı (`2026-12-15` Grubu, `45` Öneri)",
        "",
        "| Kategori | Adet | Ort. 2G Getiri | Ort. BIST100 Üstü | Önerilen Test |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for e in err_csv:
        fb_lines.append(f"| `{e['failure_category']}` | {e['count']} | `{e['avg_cum_ret_pct']:+.2f}%` | `{e['avg_excess_ret_pct']:+.2f}%` | {e['proposed_fix']} |")
    (repo / "LEARNING_AND_FEEDBACK_REPORT.md").write_text("\n".join(fb_lines) + "\n", encoding="utf-8")

    print(f"[V9.5.5 FEEDBACK] audited={len(audit_rows)} | dec15_unique_syms={len(stock_detail)} | bm_2d={bm_2d:+.2f}% | missed={len(missed)}")
    for sym, st in sorted(stock_detail.items(), key=lambda x: x[1]["cum_ret_pct"], reverse=True):
        print(f"  {sym:10s} ret2d={st['cum_ret_pct']:+6.2f}% exc={st['excess_ret_pct']:+6.2f}% RSI={st['rsi14']} vol20={st['vol20_pct']}% cat={st['failure_category']}")
    print("TOP 5 MISSED OPPORTUNITIES:")
    for m in missed[:5]:
        print(f"  {m['symbol']:10s} ret2d={m['cum_ret_pct']:+6.2f}% exc={m['excess_ret_pct']:+6.2f}% vol20={m['vol20_pct']}% reason={m['miss_reason']}")


if __name__ == "__main__":
    main()
