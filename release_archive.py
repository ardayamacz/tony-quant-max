"""Read-only legacy panels. Imported only for the historical release selector."""
import json
from pathlib import Path
import streamlit as st
from table_view import dataframe
from ui_kit_xtony import number, short_date, pct
from ui_kit_v982 import render_kpi_strip

def render_v90_canonical_panel(read):
    v90 = read("adaptive_research_v90.json")
    if not v90:
        return
    st.markdown("### XTONY V9.0 — Kronolojik Portföy Doğrulama & 50.000+ Araştırma")
    srch = v90.get("v90_scale_search", {})
    reg = v90.get("registry_summary", {})
    render_kpi_strip([
        {"label": "V9.0 Yeni Backtest", "value": f"{srch.get('total_completed_v90', 0):,}", "sub": f"{srch.get('completed_per_second', 0):.1f}/sn · RAM {v90.get('peak_rss_mb', 0):.0f} MB"},
        {"label": "Kalıcı Registry Toplam", "value": f"{reg.get('total_created', 0):,}", "sub": "Sıfır seçim yanlılığı"},
        {"label": "Ham Ciro & Kronolojik", "value": "AKTİF", "sub": "future_cash_violations = 0"},
        {"label": "OHLC Düzeltme", "value": f"{v90.get('adjusted_ohlc_rows_scaled', 0):,}", "sub": "Kurumsal işlem uyumlu"},
    ])
    val = read("v89_validation_canonical_v90.json")
    if val:
        with st.expander("V8.9 Sonuçlarının Kronolojik Yeniden Doğrulaması & Benchmarklar"):
            dataframe(val.get("v90_chronological_cases", []), width="stretch", hide_index=True)
            st.json(val.get("benchmarks", {}))
    ml = read("ml_multi_horizon_v90.json")
    if ml:
        with st.expander("Çok Vadeli Nedensel ML (H1..H20)"):
            st.json(ml)

def render_v89_causal_panel(read):
    v89 = read("adaptive_research_v89.json")
    if not v89:
        return
    st.markdown("### XTONY V8.9 — Nedensel İcra, Olay Tabanlı Portföy & 10.000+ Araştırma")
    srch = v89.get("v89_no_sc_search", {})
    re_v = v89.get("v88_reevaluation_causal", {})
    render_kpi_strip([
        {"label": "V8.9 Nedensel Backtest", "value": f"{srch.get('total_completed', 0):,}", "sub": f"{srch.get('completed_per_second', 0):.1f}/sn · RAM {v89.get('peak_rss_mb', 0):.0f} MB"},
        {"label": "V8.8 Pozitif → NO_SC", "value": f"{re_v.get('v88_old_c2c_positive_count', 0)} → {re_v.get('reevaluated_no_sc_positive_count', 0)}", "sub": f"NO_NO: {re_v.get('reevaluated_no_no_positive_count', 0)}"},
        {"label": "BH / BY FDR Geçen", "value": f"{srch.get('bh_survivors', 0)} / {srch.get('by_survivors', 0)}", "sub": f"Pozitif OOS: {srch.get('positive_oos_net_count', 0)}"},
        {"label": "Düzeltilmiş OHLC Satırı", "value": f"{v89.get('adjusted_ohlc_rows_scaled', 0):,}", "sub": "Kurumsal işlem uyumlu"},
    ])
    lg = read("ledger_exit_optimization_v89.json")
    if lg:
        with st.expander("Olay Tabanlı Portföy Muhasebesi (h=1..20, Gap/Stop & Maliyet Matrisi)"):
            dataframe(lg.get("holding_horizons_event_ledger", []), width="stretch", hide_index=True)
            dataframe(lg.get("exit_rules_gap_aware_h5", []), width="stretch", hide_index=True)
            dataframe(lg.get("cost_matrix_h10_ledger", []), width="stretch", hide_index=True)
    mw = read("ml_weights_causal_v89.json")
    if mw:
        with st.expander("Nedensel ML (NO_SC / NO_NO) & Ağırlık Yeniden Doğrulaması"):
            st.json(mw.get("causal_weights_no_sc", {}))
            dataframe(mw.get("ml_no_no", {}).get("models", []), width="stretch", hide_index=True)
    cc = read("champion_challenger_v89.json")
    if cc:
        with st.expander("Gölge Champion–Challenger (V8.9)"):
            st.caption(f"Korunan sanal portföy: {cc.get('preserved_virtual_accounts', 0)} · Üretim değişmedi")
            dataframe(cc.get("challengers", []), width="stretch", hide_index=True)

def render_v88_research_panel(read):
    v88 = read("adaptive_research_v88.json")
    if not v88:
        return
    st.markdown("### XTONY V8.8 — Alfa Keşfi, ML & Optimizasyon")
    c2c = v88.get("c2c_search", {})
    o2c = v88.get("o2c_search", {})
    reg = v88.get("registry_summary", {})
    render_kpi_strip([
        {"label": "Tamamlanan Backtest", "value": f"{reg.get('completed', 0):,}", "sub": f"{reg.get('unique_strategies', 0):,} benzersiz strateji"},
        {"label": "Araştırma Hızı", "value": f"{c2c.get('completed_per_second', 0):.1f}/sn", "sub": f"Tepe RAM: {v88.get('peak_rss_mb', 0):.0f} MB"},
        {"label": "BH / BY FDR Geçen", "value": f"{c2c.get('bh_survivors', 0)} / {c2c.get('by_survivors', 0)}", "sub": "Dürüst çoklu test filtresi"},
        {"label": "Pozitif OOS (C2C)", "value": str(c2c.get("positive_oos_net_count", 0)), "sub": f"O2C: {o2c.get('positive_oos_net_count', 0)}"},
    ])
    ml = read("ml_benchmark_v88.json")
    if ml and ml.get("models"):
        with st.expander("Makine Öğrenmesi Karşılaştırması (Tarih Bazlı Panel OOS)"):
            dataframe(ml["models"], width="stretch", hide_index=True)
    eh = read("exit_holding_optimization_v88.json")
    if eh:
        with st.expander("Zamanlama (O2C / C2C / Overnight), Vade & Çıkış Optimizasyonu"):
            st.json({
                "zamanlama": eh.get("timing_comparison_matched_benchmark"),
                "vadeler": eh.get("holding_horizons"),
                "cikis_kurallari": eh.get("exit_rules_h5"),
                "top_k": eh.get("topk_sensitivity_c2c"),
            })
    pw = read("param_weight_optimization_v88.json")
    if pw:
        with st.expander("İndikatör Parametre & 100 Puan Ağırlık Optimizasyonu"):
            st.json({
                "rsi_en_iyi_train": pw.get("rsi_best_train"),
                "komsuluk_kararliligi": pw.get("rsi_neighborhood_stability_oos_pos_frac"),
                "agirlik_oos": pw.get("scoring_weight_comparison"),
            })
    cc = read("champion_challenger_v88.json")
    if cc:
        with st.expander("Champion–Challenger (Gölge İzleme)"):
            st.caption(f"Korunan sanal portföy sayısı: {cc.get('preserved_virtual_accounts', 0)} · Üretim değişmedi")
            dataframe(cc.get("challengers", []), width="stretch", hide_index=True)
    cov = read("data_coverage_v88.json")
    if cov:
        with st.expander("Tarihsel Veri Kapsamı (V8.8 Denetimi)"):
            st.json(cov)

def _render_v93_status_panel() -> None:
    """XTONY V9.3 Predictive Alpha & Daily Launch summary panel."""
    p93 = Path("output/xtony/daily_launch_v93.json")
    if not p93.exists():
        return
    try:
        d93 = json.loads(p93.read_text(encoding="utf-8"))
        b = d93.get("bist100_technical", {})
        cov = d93.get("universe_coverage", {})
        with st.expander("XTONY V9.3 — Günlük Üretim & Tahmin Özeti", expanded=False):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("BIST100 Rejim", b.get("regime", "—"))
            c2.metric("Doğrulanmış Öneri", len(d93.get("verified_recommendations", [])))
            c3.metric("Gölge Aday", len(d93.get("experimental_shadow_candidates", [])))
            c4.metric("Evren Kapsamı", f"%{number(cov.get('historical_coverage_pct', 0), 2)}")
            st.caption(d93.get("verified_notice", ""))
    except Exception:
        pass

def _render_v94_production_panel() -> None:
    """XTONY V9.4 — Single Canonical Daily Production Closure panel."""
    import pandas as pd
    p94 = Path("output/xtony/daily_production_v94.json")
    if not p94.exists():
        return
    try:
        d = json.loads(p94.read_text(encoding="utf-8"))
        b = d.get("bist100_technical", {})
        cov = d.get("coverage", {})
        dcov = cov.get("daily_scan", {})
        hcov = cov.get("historical_research", {})
        fa = d.get("forward_archive_summary", {})
        cc = d.get("champion_challenger_summary", {}).get("portfolios", [])
        pw = d.get("performance_windows", {})
        with st.expander("XTONY V9.4 — Günlük Üretim, Model Tahminleri & Champion–Challenger", expanded=True):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("BIST100 Rejim", b.get("regime", "—"), f"20G: {pct(b.get('momentum_20d') or 0)}")
            c2.metric("Doğrulanmış Öneri", len(d.get("verified_recommendations", [])))
            c3.metric("Günlük Tarama", f"%{number(dcov.get('coverage_pct', 0), 2)}", f"{dcov.get('fresh', 0)}/{dcov.get('requested', 0)}")
            c4.metric("Tarihsel Araştırma", f"%{number(hcov.get('historical_coverage_pct', 0), 2)}", f"{hcov.get('stocks_in_db', 0)}/{hcov.get('target_universe_count', 575)}")
            st.caption(
                f"Veri: {d.get('data_as_of', '—')} · Son Güncelleme (UTC): {d.get('generated_utc', '—')[:19]} · "
                f"Destek: {b.get('support_20d', '—')} · Direnç: {b.get('resistance_20d', '—')} · "
                f"ForwardArchive: {fa.get('total_predictions', 0)} tahmin / {fa.get('total_outcomes', 0)} sonuç"
            )
            st.info(d.get("verified_notice", "Doğrulanmış aktif öneri yok."))
            preds = d.get("model_predictions_latest", {})
            rows = []
            for mname in ("ENSEMBLE_V93", "IC_WEIGHTED", "CURRENT_V89", "RIDGE_H10", "LGBM_RANKER_H10", "REGIME_DYNAMIC"):
                mp = preds.get(mname)
                if not mp:
                    continue
                if mp.get("status") != "OK":
                    rows.append({"Model": mname, "Durum": f"FAILED: {mp.get('error_reason')}", "İlk 5 Aday": "—"})
                    continue
                cstr = ", ".join(f"{c['symbol']} ({c['score']:.4f})" for c in mp.get("top_candidates", [])[:5])
                rows.append({"Model": mname, "Durum": "EXPERIMENTAL_SHADOW", "İlk 5 Aday": cstr})
            if rows:
                dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            if cc:
                cc_rows = []
                for p in cc:
                    w = pw.get(p["portfolio_id"], {})
                    cc_rows.append({
                        "Portföy": p["portfolio_id"],
                        "Rol": p["role"],
                        "Equity": p["latest_equity"],
                        "Toplam %": p["total_return_pct"],
                        "Dün %": w.get("yesterday"),
                        "Önceki Gün %": w.get("prev_day"),
                        "Son Hafta %": w.get("last_week_5d"),
                        "Son Ay %": w.get("last_month_20d"),
                        "İşlem": p["trades_count"],
                    })
                dataframe(pd.DataFrame(cc_rows), hide_index=True, width="stretch")
    except Exception as exc:
        st.warning(f"V9.4 panel okunamadı: {exc}")

def render_v959_live_status_panel() -> None:
    """XTONY V9.5.9 — Live Challenger Status, Latest Session & Dynamic Hypotheses Panel."""
    import pandas as pd
    import sqlite3
    from pathlib import Path
    repo = Path(__file__).resolve().parent
    ch_db = repo / "data" / "v957_challengers_forward.sqlite"
    mkt_db = repo / "data" / "market.sqlite"
    latest_bar = "bilinmiyor"
    if mkt_db.exists():
        con = sqlite3.connect(str(mkt_db))
        try:
            row = con.execute("SELECT MAX(day) FROM bars").fetchone()
            if row and row[0]:
                latest_bar = str(row[0])
        except Exception:
            pass
        finally:
            con.close()
    with st.expander("XTONY V9.5.9 — Canlı Otomasyon, Challenger Takibi & Dinamik Hipotezler", expanded=False):
        st.caption(f"Son tamamlanmış seans · **{short_date(latest_bar)}** · Canlı ve tarihsel tahminler ayrı tutulur.")
        if ch_db.exists():
            con = sqlite3.connect(str(ch_db))
            try:
                rows = con.execute(
                    "SELECT model_name, signal_day, first_executable_day, rank_pos, symbol, score, status, cum_ret_pct, excess_ret_pct "
                    "FROM challenger_forecasts ORDER BY model_name, rank_pos"
                ).fetchall()
            except Exception:
                rows = []
            finally:
                con.close()
            if rows:
                df = pd.DataFrame(rows, columns=["Model", "Sinyal", "İlk İcra", "Sıra", "Hisse", "Skor", "Durum", "Getiri %", "Ayrışma %"])
                dataframe(df, width="stretch", hide_index=True)
        hyp_csv = repo / "V959_MULTI_HORIZON_HYPOTHESES.csv"
        if hyp_csv.exists():
            st.markdown("**Dinamik Hipotezler (SQLite kaynaklı)**")
            dataframe(pd.read_csv(hyp_csv), width="stretch", hide_index=True)
        ph_json = repo / "output" / "xtony" / "provider_health.json"
        if ph_json.exists():
            try:
                ph = json.loads(ph_json.read_text(encoding="utf-8"))
                fxv = ph.get("fx_cross_validation", {})
                st.markdown("**Veri Sağlayıcı Sağlığı & Kur Çapraz Doğrulaması (0 TL)**")
                st.caption(
                    f"BIST Kapsamı: **{ph.get('bist_coverage', 'bilinmiyor')}** | "
                    f"FX Doğrulama: **{fxv.get('status', 'UNKNOWN')}** "
                    f"(TCMB={fxv.get('tcmb_mid')} vs ECB={fxv.get('ecb_usdtry')}, fark=%{str(fxv.get('rel_diff_pct')).replace('.', ',')}, "
                    f"failover={'EVET' if fxv.get('fallback_used') else 'HAYIR'}) | "
                    f"Maliyet: **{ph.get('cost_budget_tl', 0.0)} TL**"
                )
                provs = ph.get("providers", [])
                if provs:
                    dataframe(pd.DataFrame(provs), width="stretch", hide_index=True)
            except Exception:
                pass
        v961_rm = repo / "output" / "xtony" / "v961_research_metrics.json"
        if v961_rm.exists():
            try:
                m961 = json.loads(v961_rm.read_text(encoding="utf-8"))
                bs = m961.get("best_strategy", {})
                st.markdown("**V9.6.1 Risk Intelligence & Learning-to-Rank Özeti (Tarihsel Kıyas)**")
                st.caption(
                    f"Etiket: **{m961.get('benchmark_label', 'REUSED_HISTORICAL_BENCHMARK')}** | "
                    f"Üst Aday: **{bs.get('strategy', '-')}** (Getiri: **%{str(bs.get('ret_pct', 0)).replace('.', ',')}**, "
                    f"Sharpe: **{bs.get('sharpe', 0)}**, MDD: **%{str(bs.get('mdd_pct', 0)).replace('.', ',')}**, "
                    f"Düşüş Günü Endeksi Geçen: **%{str(bs.get('down_beat_pct', 0)).replace('.', ',')}**) | "
                    f"Champion Terfisi: **{m961.get('champion_promoted', 0)}**"
                )
            except Exception:
                pass

def _render_v952_panel() -> None:
    """XTONY V9.5.2 — Inner-Validated Nested OOS, SPA/RC/PBO & 30-Session Replay Panel."""
    p_r = Path("output/xtony/v952_robust_results.json")
    p_rep = Path("output/xtony/v952_replay_30.json")
    if not p_r.exists() and not p_rep.exists():
        return
    try:
        with st.expander("XTONY V9.5.2 — İç-Fold Doğrulama, SPA/RC/PBO & 30 Seans Replay", expanded=True):
            if p_r.exists():
                d = json.loads(p_r.read_text(encoding="utf-8"))
                rs = d.get("whites_reality_check_and_spa", {})
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Hansen SPA p", f"{rs.get('spa_p', 1.0):.4f}")
                c2.metric("White RC p", f"{rs.get('rc_p', 1.0):.4f}")
                c3.metric("CSCV PBO", f"{d.get('cscv_pbo', 0.5):.3f}")
                c4.metric("BY+DSR Portföy", int(d.get("statistically_verified_portfolios", 0)))
                st.caption(
                    f"4 outer × {d.get('inner_folds_per_outer_fold', 3)} inner fold · "
                    f"Purge+Embargo: {d.get('purge_embargo_sessions', 30)} seans · "
                    f"Causality (fiyat+eksik veri): {d.get('future_mutation_full_test', 'UNKNOWN')}"
                )
            if p_rep.exists():
                rp = json.loads(p_rep.read_text(encoding="utf-8"))
                st.caption(
                    f"İzole REPLAY_SIM ({rp.get('sessions', 30)} seans, {short_date(rp.get('replay_start'))} – {short_date(rp.get('replay_end'))}): "
                    f"{rp.get('groups_inserted', 0)} grup · {rp.get('orders_matched', 0)} emir · "
                    f"{rp.get('outcomes_inserted', 0)} sonuç · Hash={'OK' if rp.get('forward_archive_replay', {}).get('integrity', {}).get('ok') else 'HATA'}"
                )
    except Exception:
        pass

def _render_v951_panels() -> None:
    """XTONY V9.5.1 — Nested Walk-Forward, 6 Challengers, Temporal, Sentiment & STP/HSTP Proxy Panels."""
    p_nv = Path("output/xtony/v951_nested_validation.json")
    p_ch = Path("output/xtony/v951_challengers_live.json")
    p_tm = Path("output/xtony/v951_temporal_alpha.json")
    p_se = Path("output/xtony/v951_sentiment_status.json")
    p_st = Path("output/xtony/v951_stp_hstp_results.json")
    if not any(p.exists() for p in (p_nv, p_ch, p_tm, p_se, p_st)):
        return
    try:
        with st.expander("XTONY V9.5.1 — Nested OOS, 6 Yeni Challenger, Temporal & Sentiment", expanded=True):
            if p_nv.exists():
                nv = json.loads(p_nv.read_text(encoding="utf-8"))
                top_c = (nv.get("nested_oos_candidates") or [{}])[0]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Causality Test", nv.get("future_mutation_causality_test", "UNKNOWN"))
                c2.metric("En İyi Nested OOS IC", f"{top_c.get('nested_oos_rank_ic', 0):+.5f}")
                c3.metric("Kapsam (Tarihsel)", f"{nv.get('panel_shape', [0,0])[1]}/575")
                c4.metric("BY+DSR Portföy", int(nv.get("statistically_verified_portfolios", 0)))
            if p_ch.exists():
                ch = json.loads(p_ch.read_text(encoding="utf-8"))
                fa = ch.get("forward_archive_live", {})
                st.caption(
                    f"6 Yeni Challenger ({ch.get('data_as_of')} → {ch.get('first_executable_day')}): "
                    f"LIVE_VALID={fa.get('live_valid_predictions', 0)} · BACKDATED_BOOTSTRAP={fa.get('backdated_bootstrap_predictions', 0)} · "
                    f"Hash={'OK' if fa.get('integrity', {}).get('ok') else 'HATA'}"
                )
            if p_tm.exists():
                tm = json.loads(p_tm.read_text(encoding="utf-8"))
                ov = tm.get("overnight_intraday_decomposition", {})
                st.caption(
                    f"Temporal Alpha: Overnight EW={pct(ov.get('overnight_prev_close_to_open_ew', {}).get('mean_gross_pct', 0)/100, 4)} vs "
                    f"Intraday EW={pct(ov.get('intraday_open_to_close_ew', {}).get('mean_gross_pct', 0)/100, 4)} · "
                    f"Önerilen takvim ağırlığı: %{number(tm.get('recommended_temporal_score_weight', 0)*100, 1)}"
                )
            if p_se.exists():
                se = json.loads(p_se.read_text(encoding="utf-8"))
                ar = se.get("archive", {})
                st.caption(f"Sentiment Arşivi: {ar.get('total_archived_events', 0)} gerçek haber (geçmişe dönük sentetik veri yok; grafik ≥500 haber biriktiğinde açılır).")
            if p_st.exists():
                stp = json.loads(p_st.read_text(encoding="utf-8"))
                top_p = (stp.get("top_10_pairs") or [{}])[0]
                st.caption(
                    f"STP/HSTP Bağımsız Proxy (orijinal Sentiment Algo formülü kamuya açık değildir): "
                    f"En iyi VWAP çifti ({top_p.get('short_win')},{top_p.get('long_win')}) IC={top_p.get('spread_rank_ic_h10', 0):+.5f}"
                )
    except Exception:
        pass

def _render_v95_alpha_panel() -> None:
    """XTONY V9.5 Alpha Discovery & Canonical Validation Summary."""
    p95 = Path("output/xtony/v95_research_results.json")
    if not p95.exists():
        return
    try:
        d = json.loads(p95.read_text(encoding="utf-8"))
        combos = {c["name"]: c for c in d.get("combo_results", [])}
        ga = combos.get("XTONY_SCORE_V95_GA", {})
        best_bt = (d.get("top_10_portfolio_backtests") or [{}])[0]
        with st.expander("XTONY V9.5 — Alpha Keşfi, Skor Optimizasyonu & Kanonik Doğrulama", expanded=True):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("XTONY_SCORE_V95 IC", f"{ga.get('rank_ic', 0):+.5f}")
            c2.metric("En İyi Combo P@5", f"%{number(combos.get('COMBO_TOP3_PLUS_LOWVOL', {}).get('p_at_5', 0), 1)}")
            c3.metric("En İyi Sharpe (OOS)", f"{best_bt.get('sharpe', 0):.3f}")
            c4.metric("BY+DSR Doğrulanmış", int(d.get("statistically_verified_portfolios", 0)))
            st.caption(
                f"Evren: {d['panel_shape'][1]}/575 hisse · OOS: {short_date(d['oos_period'][0])} – {short_date(d['oos_period'][1])} · "
                f"Kanonik BT: {d['canonical_portfolio_backtests_executed']} · "
                "Aile geneli BY FDR + DSR eşiğini geçen portföy henüz 0 (tüm adaylar gölge portföyde takip edilir)."
            )
    except Exception:
        pass

def _render_v942_temporal_panel() -> None:
    """XTONY V9.4.2 Temporal Integrity Panel (LIVE_VALID vs REPLAY_SIM vs BACKDATED_BOOTSTRAP)."""
    p_live = Path("output/xtony/daily_live_v942.json")
    p_rep = Path("output/xtony/replay_v942.json")
    if not p_live.exists() and not p_rep.exists():
        return
    try:
        with st.expander("XTONY V9.4.2 — Zaman Bütünlüğü & Canlı/Simülasyon Ayrımı", expanded=True):
            if p_live.exists():
                dl = json.loads(p_live.read_text(encoding="utf-8"))
                fa = dl.get("forward_archive_live", {})
                ig = fa.get("integrity", {})
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Canlı Durum", str(dl.get("status", "UNKNOWN")))
                c2.metric("LIVE_VALID", int(fa.get("live_valid_predictions", 0)))
                c3.metric("BACKDATED_BOOTSTRAP", int(fa.get("backdated_bootstrap_predictions", 0)))
                c4.metric("Hash Zinciri", "OK" if ig.get("ok") else "HATA")
                st.caption(
                    f"Veri kesimi: {short_date(dl.get('data_as_of'))} · Beklenen seans: {short_date(dl.get('expected_session'))} · "
                    "Eski 45 V9.4.1 tahmini silinmeden BACKDATED_BOOTSTRAP olarak ayrılmıştır ve canlı emirlerde engellenir."
                )
            if p_rep.exists():
                dr = json.loads(p_rep.read_text(encoding="utf-8"))
                far = dr.get("forward_archive_replay", {})
                ccr = dr.get("champion_challenger_replay", {})
                st.caption(
                    f"REPLAY_SIM ({dr.get('replay_sessions', 0)} seans): "
                    f"{far.get('replay_sim_predictions', 0)} tahmin · "
                    f"{far.get('total_outcomes', 0)} sonuç · "
                    f"{ccr.get('total_virtual_orders', 0)} emir · "
                    f"Reddedilen denetim kaydı: {ccr.get('rejected_orders_audit_count', 0)}"
                )
    except Exception:
        pass

def _render_v941_live_panel() -> None:
    """XTONY V9.4.1 — Live Production Hotfix panel (strictly isolated from replay)."""
    import pandas as pd
    p = Path("output/xtony/daily_live_v941.json")
    if not p.exists():
        return
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        cov = d.get("coverage", {})
        fa = d.get("forward_archive_live", {})
        with st.expander("XTONY V9.4.1 — Canlı Üretim (LIVE Mode · Top-K=5)", expanded=True):
            if d.get("status") != "OK":
                st.warning(f"Canlı üretim durumu: {d.get('status')} — {d.get('reason', '')}")
                return
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Veri Kesim", d.get("data_as_of", "—"), f"İlk İşlem: {d.get('first_executable_day_next', '—')}")
            c2.metric("Canlı Tahmin", fa.get("total_predictions", 0), f"Sonuç: {fa.get('total_outcomes', 0)}")
            c3.metric("Günlük Tarama", f"%{number(cov.get('daily_scan_coverage', {}).get('coverage_pct', 0), 2)}")
            c4.metric("Tarihsel / Model Kapsam", f"%{number(cov.get('historical_research_coverage', {}).get('historical_coverage_pct', 0), 2)}")
            st.caption(f"Eğitim Penceresi: {d.get('window_mode')} · Embargo: {d.get('embargo_sessions')} seans · Top-K: {d.get('canonical_top_k')}")
            rows = []
            for mname in ("ENSEMBLE_V93", "IC_WEIGHTED", "CURRENT_V89", "RIDGE_H10", "LGBM_RANKER_H10"):
                mp = d.get("model_predictions_live", {}).get(mname)
                if not mp:
                    continue
                cstr = ", ".join(f"{c['symbol']} ({c['score']:.4f})" for c in mp.get("top_candidates", [])[:5])
                rows.append({"Model": mname, "Eğitim Bitiş": mp.get("train_end_day", "—"), "İlk 5 (Top-K=5)": cstr})
            if rows:
                dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    except Exception as exc:
        st.warning(f"V9.4.1 panel hatası: {exc}")

def _render_v91_status_panel() -> None:
    """XTONY V9.1 Statistical Integrity & Verified Alpha summary panel."""
    p91 = Path("output/xtony/adaptive_research_v91.json")
    if not p91.exists():
        return
    try:
        d91 = json.loads(p91.read_text(encoding="utf-8"))
        pv = d91.get("portfolio_validation_v91", {})
        ra = d91.get("registry_audit", {})
        ho = d91.get("nested_walk_forward", {}).get("holdout", {})
        with st.expander("XTONY V9.1 — İstatistiksel Güvenilirlik & Doğrulama Özeti", expanded=False):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Portföy Backtest", pv.get("total_portfolio_backtests", 0))
            c2.metric("Geçerli BH / BY", f"{pv.get('bh_fdr_survivors', 0)} / {pv.get('by_fdr_survivors', 0)}")
            c3.metric("Düzeltilen Eski SS", ra.get("downgraded_statistically_supported", 0))
            c4.metric("Holdout Getiri", f"{pct(ho.get('strategy_metrics', {}).get('compounded_return') or 0, 1)}")
            st.caption("Naif IID t-test sonuçları üretim kararlarından çıkarıldı. 0/600 strateji BY+DSR eşiğini geçti.")
    except Exception:
        pass

def _render_v92_status_panel() -> None:
    """XTONY V9.2 Strategy Fidelity, Downside Alpha & Champion-Challenger summary panel."""
    p92 = Path("output/xtony/adaptive_research_v92.json")
    if not p92.exists():
        return
    try:
        d92 = json.loads(p92.read_text(encoding="utf-8"))
        pe = d92.get("exact_600_portfolio_audit", {})
        da = pe.get("d42deca7529c_exact_audit") or {}
        with st.expander("XTONY V9.2 — Strateji Birebirlik & Düşüş Dayanıklılığı Özeti", expanded=False):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Kesin Kural Backtest", f"{pe.get('valid_portfolio_backtests', 0)} / {pe.get('invalid_rejected_count', 0)} geçersiz")
            c2.metric("Alpha BH / BY", f"{pe.get('fdr_alpha_bh_survivors', 0)} / {pe.get('fdr_alpha_by_survivors', 0)}")
            c3.metric("PBO (Tüm Aile)", f"{(pe.get('pbo_cscv_full_family', {}).get('pbo') or 0)*100:.1f}%")
            c4.metric("d42deca7529c Gerçek", f"{(da.get('compounded_return') or 0)*100:+.1f}%")
            st.caption("Doğrulanmış istatistiksel alpha: 0/599. Deneysel adaylar gölge portföyde takip ediliyor.")
    except Exception:
        pass


def show(read):
    archive = {
        "9.5.9": render_v959_live_status_panel, "9.5.2": _render_v952_panel, "9.5.1": _render_v951_panels,
        "9.5": _render_v95_alpha_panel, "9.4.2": _render_v942_temporal_panel, "9.4.1": _render_v941_live_panel,
        "9.4": _render_v94_production_panel, "9.3": _render_v93_status_panel, "9.2": _render_v92_status_panel,
        "9.1": _render_v91_status_panel, "9.0": lambda: render_v90_canonical_panel(read),
        "8.9": lambda: render_v89_causal_panel(read), "8.8": lambda: render_v88_research_panel(read),
    }
    version = st.selectbox("Arşiv sürümü", list(archive), key="qh_version")
    st.caption("Tarihsel sürüm kaydı. Eski hesaplama ve performans varsayımları içerir.")
    archive[version]()
