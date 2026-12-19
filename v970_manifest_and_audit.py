"""XTONY QUANT MAX V9.7.0 — Immutable 73-Task Manifest, V9.6.9 Re-Audit, Top-K Disambiguation & 103-Portfolio Inventory."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import v960_alpha_ml_and_perf as v60
from v967_aligned_lab import compute_aligned_labels
from v969_full_coverage_and_exec import compute_dynamic_weighted_score, reconcile_forward_databases

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output" / "xtony"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# EXACT ORIGINAL 53 TASK IDs (A01..A10, B01..B20, C01..C08, D01..D15) + 20 NEW V9.7.0 (E01..E20)
IMMUTABLE_TASKS: list[dict[str, str]] = [
    # P0 (A01..A10)
    {"id": "A01", "group": "P0", "desc": "Gelecek label sızıntısı"},
    {"id": "A02", "group": "P0", "desc": "Prediction/outcome universe ayrımı"},
    {"id": "A03", "group": "P0", "desc": "Gelecek fiyat mutasyon testi"},
    {"id": "A04", "group": "P0", "desc": "İndikatör tam günlük coverage"},
    {"id": "A05", "group": "P0", "desc": "Kombinasyon tam günlük coverage"},
    {"id": "A06", "group": "P0", "desc": "Validation/OOS ayrımı"},
    {"id": "A07", "group": "P0", "desc": "İstatistiksel anlamlılık"},
    {"id": "A08", "group": "P0", "desc": "Önceki kombinasyonların yeniden doğrulanması"},
    {"id": "A09", "group": "P0", "desc": "Gerçek ForwardArchive workflow"},
    {"id": "A10", "group": "P0", "desc": "Gerçek tahmin ve settlement"},
    # P1 (B01..B20)
    {"id": "B01", "group": "P1", "desc": "Gerçek EMA"},
    {"id": "B02", "group": "P1", "desc": "Geniş indikatör aileleri"},
    {"id": "B03", "group": "P1", "desc": "Periyot optimizasyonu"},
    {"id": "B04", "group": "P1", "desc": "Faktör yönleri"},
    {"id": "B05", "group": "P1", "desc": "Korelasyon ve ablation"},
    {"id": "B06", "group": "P1", "desc": "Keyfî ilk 10 faktör seçiminin kaldırılması"},
    {"id": "B07", "group": "P1", "desc": "Bilimsel faktör seçimi"},
    {"id": "B08", "group": "P1", "desc": "İkili kombinasyonlar"},
    {"id": "B09", "group": "P1", "desc": "Üçlü kombinasyonlar"},
    {"id": "B10", "group": "P1", "desc": "Dörtlü kombinasyonlar"},
    {"id": "B11", "group": "P1", "desc": "Beşli ve daha yüksek kombinasyonlar"},
    {"id": "B12", "group": "P1", "desc": "XTONY Score optimizasyonu"},
    {"id": "B13", "group": "P1", "desc": "Model parametre optimizasyonu"},
    {"id": "B14", "group": "P1", "desc": "Confidence Engine"},
    {"id": "B15", "group": "P1", "desc": "Adaptif Top-K"},
    {"id": "B16", "group": "P1", "desc": "Düşüş günü özel modelleri"},
    {"id": "B17", "group": "P1", "desc": "Net ekonomik değer"},
    {"id": "B18", "group": "P1", "desc": "Yanlış öneri analizi"},
    {"id": "B19", "group": "P1", "desc": "Kaçırılan fırsat analizi"},
    {"id": "B20", "group": "P1", "desc": "Hipotez-deney entegrasyonu"},
    # P2 (C01..C08)
    {"id": "C01", "group": "P2", "desc": "Önceki finansal düzeltmeler"},
    {"id": "C02", "group": "P2", "desc": "Corporate action araştırması"},
    {"id": "C03", "group": "P2", "desc": "103 portföy envanteri"},
    {"id": "C04", "group": "P2", "desc": "ForwardArchive geçmiş kayıtları"},
    {"id": "C05", "group": "P2", "desc": "Streamlit AppTest"},
    {"id": "C06", "group": "P2", "desc": "Deployment-ready patch"},
    {"id": "C07", "group": "P2", "desc": "Migration ve rollback"},
    {"id": "C08", "group": "P2", "desc": "Champion promotion yapılmaması"},
    # V9.6.9 (D01..D15)
    {"id": "D01", "group": "V9.6.9", "desc": "110 günlük coverage probleminin kök nedeni bulundu"},
    {"id": "D02", "group": "V9.6.9", "desc": "Dışlanan 375 gün analiz edildi"},
    {"id": "D03", "group": "V9.6.9", "desc": "Missing feature yönetimi doğrulandı"},
    {"id": "D04", "group": "V9.6.9", "desc": "Tam günlük kombinasyon sonuçları üretildi"},
    {"id": "D05", "group": "V9.6.9", "desc": "XTONY Score tam günlük yeniden değerlendirildi"},
    {"id": "D06", "group": "V9.6.9", "desc": "40/40 FDR sonucu yeniden doğrulandı"},
    {"id": "D07", "group": "V9.6.9", "desc": "Yeni Top-1, Top-3 ve Top-5 sonuçları üretildi"},
    {"id": "D08", "group": "V9.6.9", "desc": "Düşüş günü mutlak pozitif getiri ölçüldü"},
    {"id": "D09", "group": "V9.6.9", "desc": "Net ekonomik katkı hesaplandı"},
    {"id": "D10", "group": "V9.6.9", "desc": "Gerçek tahmin oluşturulma zamanı doğrulandı"},
    {"id": "D11", "group": "V9.6.9", "desc": "Historical replay ve true forward ayrıldı"},
    {"id": "D12", "group": "V9.6.9", "desc": "Olgunlaşmış tahminlerin settlement işlemi çalıştı"},
    {"id": "D13", "group": "V9.6.9", "desc": "ForwardArchive veritabanları uzlaştırıldı"},
    {"id": "D14", "group": "V9.6.9", "desc": "Sürekli öğrenme gerçek deneylere bağlandı"},
    {"id": "D15", "group": "V9.6.9", "desc": "V9.6.7, V9.6.8 ve V9.6.9 aynı koşullarda karşılaştırıldı"},
    # V9.7.0 (E01..E20)
    {"id": "E01", "group": "V9.7.0", "desc": "Orijinal görev manifesti oluşturuldu ve değişmezliği doğrulandı"},
    {"id": "E02", "group": "V9.7.0", "desc": "V9.6.9 sonuçları gerçek fonksiyonlarla yeniden üretildi"},
    {"id": "E03", "group": "V9.7.0", "desc": "Top-K başarı tanımları ayrıştırıldı"},
    {"id": "E04", "group": "V9.7.0", "desc": "Bir günlük pozitif ayrışma araştırması tamamlandı"},
    {"id": "E05", "group": "V9.7.0", "desc": "1–3 günlük uzman modeller değerlendirildi"},
    {"id": "E06", "group": "V9.7.0", "desc": "Gerçek portföy simülasyonu çalıştırıldı"},
    {"id": "E07", "group": "V9.7.0", "desc": "Günlük equity curve ve işlem defteri üretildi"},
    {"id": "E08", "group": "V9.7.0", "desc": "Gerçek işlem maliyeti hassasiyeti çalıştırıldı"},
    {"id": "E09", "group": "V9.7.0", "desc": "Sermaye koruma yöntemleri değerlendirildi"},
    {"id": "E10", "group": "V9.7.0", "desc": "Minimum faktör hassasiyeti tamamlandı"},
    {"id": "E11", "group": "V9.7.0", "desc": "Dinamik skor karşılaştırılabilirliği doğrulandı"},
    {"id": "E12", "group": "V9.7.0", "desc": "Geniş indikatör araştırması tamamlandı"},
    {"id": "E13", "group": "V9.7.0", "desc": "Faktör evreni bilimsel biçimde genişletildi"},
    {"id": "E14", "group": "V9.7.0", "desc": "Faktör ablation gerçekleştirildi"},
    {"id": "E15", "group": "V9.7.0", "desc": "Nihai adaylar yeterli bootstrap tekrarıyla doğrulandı"},
    {"id": "E16", "group": "V9.7.0", "desc": "Confidence kalibrasyonu tamamlandı"},
    {"id": "E17", "group": "V9.7.0", "desc": "Adaptif Top-K coverage-precision frontier üretildi"},
    {"id": "E18", "group": "V9.7.0", "desc": "ForwardArchive settlement motoru doğrulandı"},
    {"id": "E19", "group": "V9.7.0", "desc": "Gerçek ve sentetik forward sonuçları ayrıldı"},
    {"id": "E20", "group": "V9.7.0", "desc": "Günlük üretim operasyonu uçtan uca test edildi"},
]


def write_immutable_manifest() -> dict[str, Any]:
    assert len(IMMUTABLE_TASKS) == 73, f"Expected 73 tasks, got {len(IMMUTABLE_TASKS)}"
    ids = [t["id"] for t in IMMUTABLE_TASKS]
    assert len(ids) == len(set(ids)), "Duplicate task IDs!"
    payload = {
        "version": "V9.7.0",
        "original_53_count": 53,
        "v970_added_count": 20,
        "total_count": 73,
        "tasks": IMMUTABLE_TASKS,
    }
    raw = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    (DATA_DIR / "v970_immutable_task_manifest.json").write_bytes(raw)
    (DATA_DIR / "v970_immutable_task_manifest.sha256").write_text(f"{digest}  v970_immutable_task_manifest.json\n", encoding="utf-8")
    return {"total_tasks": 73, "sha256": digest, "manifest_file": "data/v970_immutable_task_manifest.json"}


def verify_manifest_integrity() -> dict[str, Any]:
    raw = (DATA_DIR / "v970_immutable_task_manifest.json").read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    expected = (DATA_DIR / "v970_immutable_task_manifest.sha256").read_text(encoding="utf-8").split()[0]
    ok = (actual == expected)
    if not ok:
        raise RuntimeError(f"Manifest hash mismatch: {actual} != {expected}")
    return {"integrity_ok": ok, "sha256": actual}


def disambiguate_topk_v969() -> dict[str, Any]:
    """Re-computes EQUAL_10F_CLEAN_95PCT Top-1/3/5 across ALL 6 strict definitions (portfolio vs stock level)."""
    dates_idx, syms, arr, ca_set = v60.load_panel()
    O, C, bm_O, bm_C = arr["O"], arr["C"], arr["bm_O"], arr["bm_C"]
    T, _ = C.shape
    feats, _, _, liq_mask = v60.compute_features(dates_idx, syms, arr, ca_set)
    lbl5 = compute_aligned_labels(O, C, bm_O, bm_C, horizon=5)
    y_ex5, y_abs5, bm5 = lbl5["excess"], lbl5["st_ret"], lbl5["bm_ret"]

    val_days = [int(t) for t in np.where((dates_idx >= pd.Timestamp("2024-01-02")) & (dates_idx < pd.Timestamp("2024-12-01")))[0] if t + 5 < T and np.isfinite(bm5[t])]
    oos_days = [int(t) for t in np.where(dates_idx >= pd.Timestamp("2025-01-02"))[0] if t + 5 < T and np.isfinite(bm5[t])]

    # Exact V9.6.9 clean 10F set + VAL sign orientation
    from scipy.stats import spearmanr
    clean_10 = ["vol_20d", "vol_63d", "down_day_vol_accum_21d", "downside_vol_63d", "vol_compression",
                "mom_5d", "amihud_liq_20d", "dist_high_63d", "trend_efficiency_21d", "rev_5d_vs_63d"]
    signs: dict[str, float] = {}
    for fn in clean_10:
        ics = []
        for t in val_days:
            m = liq_mask[t] & np.isfinite(feats[fn][t]) & np.isfinite(y_ex5[t])
            if np.sum(m) >= 30:
                c = spearmanr(feats[fn][t, m], y_ex5[t, m]).statistic
                if np.isfinite(c):
                    ics.append(float(c))
        signs[fn] = 1.0 if (np.mean(ics) if ics else 0.0) >= 0 else -1.0
    weights = {fn: 1.0 / len(clean_10) for fn in clean_10}

    cost_rt = 0.0025  # 25 bps round-trip
    out_by_k: dict[str, Any] = {}
    for k in [1, 3, 5]:
        p_g_abs, p_n_abs, p_g_beat, p_n_beat, p_g_joint, p_n_joint = [], [], [], [], [], []
        s_g_abs, s_n_abs, s_g_beat, s_n_beat, s_g_joint, s_n_joint = [], [], [], [], [], []
        for t in oos_days:
            s_ok, sc, _ = compute_dynamic_weighted_score(feats, clean_10, signs, weights, liq_mask, t, min_factors=3)
            ye, ya = y_ex5[t, s_ok], y_abs5[t, s_ok]
            fin = np.isfinite(sc) & np.isfinite(ye) & np.isfinite(ya)
            if np.sum(fin) < 30:
                continue
            ord_k = np.argsort(-sc[fin])[:k]
            ye_k = ye[fin][ord_k]
            ya_k = ya[fin][ord_k]
            # Portfolio-level (equal-weight mean of Top-K)
            pe, pa = float(np.mean(ye_k)), float(np.mean(ya_k))
            p_g_abs.append(pa > 0.0)
            p_n_abs.append((pa - cost_rt) > 0.0)
            p_g_beat.append(pe > 0.0)
            p_n_beat.append((pe - cost_rt) > 0.0)
            p_g_joint.append((pa > 0.0) and (pe > 0.0))
            p_n_joint.append(((pa - cost_rt) > 0.0) and ((pe - cost_rt) > 0.0))
            # Stock-level (per-pick across all Top-K picks)
            s_g_abs.extend((ya_k > 0.0).tolist())
            s_n_abs.extend(((ya_k - cost_rt) > 0.0).tolist())
            s_g_beat.extend((ye_k > 0.0).tolist())
            s_n_beat.extend(((ye_k - cost_rt) > 0.0).tolist())
            s_g_joint.extend(((ya_k > 0.0) & (ye_k > 0.0)).tolist())
            s_n_joint.extend((((ya_k - cost_rt) > 0.0) & ((ye_k - cost_rt) > 0.0)).tolist())

        out_by_k[f"top_{k}"] = {
            "n_days": len(p_g_beat),
            "n_stock_picks": len(s_g_beat),
            "portfolio_gross_abs_pos": round(float(np.mean(p_g_abs)), 4),
            "portfolio_net_abs_pos_25bps": round(float(np.mean(p_n_abs)), 4),
            "portfolio_gross_beat_bm": round(float(np.mean(p_g_beat)), 4),
            "portfolio_net_beat_bm_25bps": round(float(np.mean(p_n_beat)), 4),
            "portfolio_gross_joint_pos_and_beat": round(float(np.mean(p_g_joint)), 4),
            "portfolio_net_joint_25bps": round(float(np.mean(p_n_joint)), 4),
            "stock_gross_abs_pos": round(float(np.mean(s_g_abs)), 4),
            "stock_net_abs_pos_25bps": round(float(np.mean(s_n_abs)), 4),
            "stock_gross_beat_bm": round(float(np.mean(s_g_beat)), 4),
            "stock_net_beat_bm_25bps": round(float(np.mean(s_n_beat)), 4),
            "stock_gross_joint_pos_and_beat": round(float(np.mean(s_g_joint)), 4),
            "stock_net_joint_25bps": round(float(np.mean(s_n_joint)), 4),
        }
    return {
        "v969_58_56_definition": "portfolio_gross_beat_bm for EQUAL_10F_CLEAN_95PCT Top-5: mean(mean(y_ex5[top5]) > 0.0) across 485 OOS days",
        "cost_assumption_for_disambiguation": "COST_ADJUSTED_SIGNAL_STATISTIC (25 bps round-trip subtracted per 5d cycle, NOT event-driven backtest)",
        "metrics_by_k": out_by_k,
    }


def audit_103_portfolios() -> dict[str, Any]:
    """Audits every distinct portfolio / account record found in SQLite DBs across data/."""
    rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    dup_count = 0
    for db_path in sorted(DATA_DIR.glob("*.sqlite")):
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            for tbl in tables:
                tl = tbl.lower()
                if "account" in tl or "portfolio" in tl or "model_registry" in tl:
                    cols = [r[1] for r in con.execute(f"PRAGMA table_info('{tbl}')").fetchall()]
                    id_col = next((c for c in ["portfolio_id", "account_id", "model_id", "strategy_id", "name", "id"] if c in cols), None)
                    if not id_col:
                        continue
                    data = con.execute(f"SELECT * FROM '{tbl}'").fetchall()
                    for rec in data:
                        d = dict(zip(cols, rec))
                        pid = str(d.get(id_col, ""))
                        key = (db_path.name, pid)
                        is_dup = key in seen_keys
                        if is_dup:
                            dup_count += 1
                        seen_keys.add(key)
                        rows.append({
                            "portfolio_id": pid,
                            "source_db": db_path.name,
                            "source_table": tbl,
                            "strategy": str(d.get("strategy", d.get("strategy_name", d.get("model_family", "")))),
                            "status": str(d.get("status", "ARCHIVED_OR_ACTIVE")),
                            "created_at": str(d.get("created_at", d.get("start_date", ""))),
                            "is_duplicate_in_db": int(is_dup),
                        })
        except Exception:
            pass
        finally:
            con.close()

    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(OUT_DIR / "v970_portfolio_inventory.csv", index=False)
    # Also scan experiment_registry & paper/study CSV/JSON counts honestly
    json_portfolios = 0
    for p in list(OUT_DIR.glob("*portfolio*.csv")) + list(OUT_DIR.glob("*account*.csv")):
        try:
            json_portfolios += len(pd.read_csv(p))
        except Exception:
            pass

    return {
        "sqlite_account_portfolio_registry_rows": len(rows),
        "unique_db_id_pairs": len(seen_keys),
        "duplicate_db_id_pairs": dup_count,
        "inventory_csv": "output/xtony/v970_portfolio_inventory.csv",
        "claim_103_status": "PARTIAL — exact SQLite inventory exported; static code scenarios NOT counted as live active portfolios",
    }


def main() -> None:
    t0 = time.time()
    man = write_immutable_manifest()
    ver = verify_manifest_integrity()
    topk = disambiguate_topk_v969()
    pinv = audit_103_portfolios()
    fwd = reconcile_forward_databases()

    out = {
        "version": "V9.7.0",
        "elapsed_sec": round(time.time() - t0, 2),
        "manifest": man,
        "manifest_verification": ver,
        "topk_disambiguation": topk,
        "portfolio_inventory": pinv,
        "forward_reconciliation_snapshot": {
            "total_pending_future_bars_status_rows": fwd["total_pending_future_bars_status_rows"],
            "total_settled_status_rows": fwd["total_settled_status_rows"],
            "champion_promoted": fwd["champion_promoted"],
            "v957_rows": fwd["databases"]["v957_challengers_forward.sqlite"]["rows_challenger_forecasts"],
            "v965_rows": fwd["databases"]["v965_production_registry.sqlite"]["rows_forward_predictions"],
            "v968_rows": fwd["databases"]["v968_production_live.sqlite"]["rows_live_predictions"],
        },
    }
    (OUT_DIR / "v970_audit_and_manifest.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("MANIFEST:", man, "VERIFIED:", ver["integrity_ok"])
    print("TOP-5 DISAMBIGUATION:", json.dumps(topk["metrics_by_k"]["top_5"]))
    print("PORTFOLIO INVENTORY:", pinv)
    print(f"DONE in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
