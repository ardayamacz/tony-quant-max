import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from market_rules import completed_session, intraday_open
from ui_kit_xtony import PAGES, footer, inject_theme, menu, number, pct, render_kpi_strip, render_topbar, short_date, stock_table
from overview_xtony import current_close, pending_radar, previous_close, render_overview

st.set_page_config(page_title="XTONY QUANT MAX | Terminal", layout="wide")
inject_theme()

ROOT = Path(__file__).resolve().parent / "output" / "xtony"
TZ = ZoneInfo("Europe/Istanbul")
now = datetime.now(TZ)

XTONY_WEIGHTS = {
    "daily_excess": ("Günlük BIST farkı", 0.25),
    "relative_20": ("20g göreli güç", 0.25),
    "down_hit_rate": ("Düşüşte pozitif %", 0.25),
    "down_excess": ("Düşüş günü farkı", 0.15),
    "volume_ratio": ("Hacim oranı", 0.10),
}


@st.cache_data(max_entries=24, show_spinner=False)
def cached_json(path, modified, size):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read(name):
    p = ROOT / name
    try:
        stat = p.stat()
        return cached_json(str(p), stat.st_mtime_ns, stat.st_size)
    except FileNotFoundError:
        return {}
    except (ValueError, OSError):
        st.warning(f"{name} okunamadı. Bu bölüm için sonuç doğrulanamadı.")
        return {}


def local_time(value):
    try:
        return datetime.fromisoformat(value).astimezone(TZ).strftime("%d.%m.%Y %H:%M")
    except (ValueError, TypeError):
        return "—"


def delta_summary(rows, current_session, history_data, archive_data):
    current_syms = [str(r.get("symbol", "")).removesuffix(".IS") for r in rows if r.get("symbol")]
    if not current_syms:
        return
    prior_syms = []
    actual = archive_data.get("actual", {}) if isinstance(archive_data, dict) else {}
    prior_dates = sorted(d for d in actual if d < str(current_session))
    if prior_dates:
        prior_syms = [str(c.get("symbol", "")).removesuffix(".IS") for c in actual[prior_dates[-1]].get("candidates", [])]
    elif isinstance(history_data, dict):
        baskets = sorted(
            (b for b in history_data.get("baskets", []) if b.get("session", "") < str(current_session)),
            key=lambda b: b.get("session", ""),
        )
        if baskets:
            prior_syms = [str(s).removesuffix(".IS") for s in baskets[-1].get("symbols", [])]
    if not prior_syms:
        return
    cur_set, prev_set = set(current_syms), set(prior_syms)
    entered = [s for s in current_syms if s not in prev_set]
    retained = [s for s in current_syms if s in prev_set]
    exited = [s for s in prior_syms if s not in cur_set]
    st.caption(
        f"Önceki seansa göre değişim — Yeni giren ({len(entered)}): {', '.join(entered) if entered else 'Yok'} · "
        f"Korunan ({len(retained)}): {', '.join(retained) if retained else 'Yok'} · "
        f"Çıkan ({len(exited)}): {', '.join(exited[:8]) if exited else 'Yok'}"
    )


def score_breakdown_view(item):
    rows = []
    for key, (label, weight) in XTONY_WEIGHTS.items():
        val = item.get(key)
        if not isinstance(val, (int, float)) or pd.isna(val):
            formatted = "—"
        elif key == "volume_ratio":
            formatted = f"{val:.2f}x"
        elif key == "down_hit_rate":
            formatted = f"%{val * 100:.1f}"
        else:
            formatted = f"{val * 100:+.2f}%"
        rows.append({"Bileşen": label, "Ağırlık": f"%{int(weight * 100)}", "Gözlenen değer": formatted})
    with st.expander("XTONY puanı nasıl hesaplanıyor?", expanded=False):
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("XTONY puanı, o gün kriterleri geçen hisseler arasında bu 5 metriğin yüzdelik sıralama ağırlıklarıyla hesaplanır.")


def table(rows, intraday=False):
    if not rows:
        st.info("Bu kayıtta aday hisse yok.")
        return
    f = pd.DataFrame(rows)
    labels = {
        "symbol": "Hisse",
        "score": "Puan",
        "quality_score": "Kalite (deneysel)",
        "daily_return": "Günlük %",
        "daily_excess": "BIST farkı (yp)",
        "relative_20": "20g göreli (yp)",
        "down_hit_rate": "Düşüşte pozitif %",
        "median_turnover_try": "Medyan ciro (mn TL)",
        "volume_ratio": "Hacim x",
        "close_try": "Kapanış TL",
        "price": "Gecikmeli fiyat TL",
        "new_today": "Yeni giriş",
    }
    for k in ["daily_return", "daily_excess", "relative_20", "down_hit_rate"]:
        if k in f:
            f[k] = (f[k] * 100).round(2)
    if "median_turnover_try" in f:
        f["median_turnover_try"] = (f["median_turnover_try"] / 1e6).round(1)
    if "volume_ratio" in f:
        f["volume_ratio"] = f["volume_ratio"].round(2)
    labels = {k: v for k, v in labels.items() if k in f.columns}
    view_df = f[list(labels)].rename(columns=labels)

    stock_table(rows, intraday=intraday)
    with st.expander("Tüm ölçümler ve CSV dosyası"):
        if "quality_score" in f:
            st.caption("Kalite puanı deneysel bir ölçümdür. Sıralamayı XTONY puanı belirler.")
        st.dataframe(
            view_df,
            hide_index=True,
            width="stretch",
            column_config={"Puan": st.column_config.ProgressColumn("XTONY puanı", min_value=0, max_value=100, format="%.1f")},
        )
        st.download_button("CSV indir", view_df.to_csv(index=False).encode("utf-8"), "xtony_candidates.csv", key="download-candidates")


@st.cache_data(ttl=1800, show_spinner=False)
def company(symbol):
    from company_xtony import fetch
    return fetch(symbol)


def company_view(symbol):
    st.subheader("Şirket · bilanço · haber")
    st.link_button("KAP resmi bildirimleri ve finansal raporlar", "https://kap.org.tr/tr/bildirim-sorgu")
    with st.expander("KAP başlık sınıflandırma (elle girilen resmi bildirim)"):
        from kap_xtony import classify
        title = st.text_input("Bildirim başlığı", key="kap-" + symbol)
        if title:
            st.write("Olası bildirim konusu: " + ", ".join(classify(title)))
            st.caption("Yalnızca başlık sınıflandırması; metin ve resmi kaynak teyidi gerekir.")
    st.caption("KAP'tan şirket kodunu arat. Aşağıdaki ikincil veriler resmi KAP akışı değildir.")
    if not st.toggle("Şirket finansal verilerini ve haberlerini yükle", key="company-" + symbol):
        return
    with st.spinner("İkincil kaynak sorgulanıyor..."):
        d = company(symbol)
    st.caption(f"Kaynak: {d['source']} · Alınma: {local_time(d['fetched_utc'])} · Para birimi: {d.get('currency') or 'Belirtilmemiş'}")
    st.dataframe(pd.DataFrame([{"Gösterge": k, "Değer": v} for k, v in d["metrics"].items()]), hide_index=True, width="stretch")
    for label, periods in d["tables"].items():
        with st.expander(label):
            data = pd.DataFrame({p["period"]: p["values"] for p in periods})
            st.dataframe(data, width="stretch")
    st.subheader("Son haberler")
    if not d["news"]:
        st.info("İkincil sağlayıcıdan haber alınamadı.")
    for n in d["news"]:
        st.text(n["title"])
        st.caption(f"{n.get('publisher') or 'Kaynak belirtilmemiş'} · {n.get('published') or 'Tarih belirtilmemiş'}")
        st.link_button("Haberi aç", n["url"])


def candidate_view(r, intraday=False, archived=False, history_data=None, archive_data=None):
    rows = r.get("candidates", [])
    quality = {}
    if not archived and not intraday:
        quality = read("score_research.json")
        if quality.get("session") == r.get("session"):
            scores = quality.get("quality_by_symbol", {})
            rows = [dict(x, quality_score=scores.get(x["symbol"])) for x in rows]

    if not rows:
        st.info("Bu seans için kriterleri geçen kayıt yok.")
        return
    if not archived and not intraday:
        delta_summary(rows, r.get("session", ""), history_data or {}, archive_data or {})
    table(rows, intraday)
    choices = {x["symbol"]: x for x in rows}
    chosen = st.selectbox("İncelenecek hisse", list(choices), format_func=lambda sym: sym.removesuffix(".IS"))
    item = choices[chosen]
    options = ["Analiz", "Puan", "Grafik"]
    if not archived:
        options.append("Şirket")
    detail = menu("Hisse ayrıntıları", options, "xt_detail")
    if detail == "Puan":
        if item.get("reasons"):
            st.caption("Seçim gerekçeleri · " + " · ".join(item["reasons"]))
        if not intraday:
            score_breakdown_view(item)
        else:
            st.caption("Seans içi puan, gecikmeli fiyatlarla taranan hisselerin göreli sırasını gösterir.")
        if not archived and not intraday:
            import study_view
            study_view.detail(item, r, quality, read("league_summary.json"))
    elif detail == "Analiz":
        from intel_view_xtony import intelligence_view, view as diagnostics_view
        if intraday:
            st.caption("Seans içi ölçümler son tamamlanan 15 dakikalık bara aittir.")
            render_kpi_strip([{"label":"Fiyat (TL)", "value":number(item.get("price"))},
                              {"label":"BIST farkı","value":pct(item.get("daily_excess"))},
                              {"label":"20 günlük fark","value":pct(item.get("relative_20"))},
                              {"label":"Düşüşte pozitif","value":pct(item.get("down_hit_rate"))}])
        else:
            diagnostics_view(item, r["session"], archived=archived)
        if not archived and not intraday:
            intelligence_view(read("intelligence.json"), r["session"], chosen)
    elif detail == "Grafik":
        from chart_xtony import chart_view
        try:
            with st.spinner("Teknik grafik yükleniyor..."):
                chart_view(item, r["session"], intraday=intraday, archive=archived)
        except Exception:
            logging.exception("XTONY technical chart failed")
            st.warning("Teknik grafik şu anda yüklenemedi.")
        with st.expander("Diğer grafik dönemleri"):
            from timeframe_xtony import view as timeframe_view
            timeframe_view(item, r["session"], archived=archived)
    elif detail == "Şirket":
        company_view(chosen)


def render_radar_section(expected, health, history, archive):
    radar = menu("Radar türü", ["Kapanış", "Seans içi", "Arşiv"], "xt_radar")
    if radar == "Kapanış":
        r = read("latest.json")
        if not current_close(r, expected):
            with st.container(key="xt_preview"):
                pending_radar(expected, previous_close(archive, expected))
            if r.get("session") == expected and r.get("status") not in (None, "PENDING"):
                st.warning("Bu seansın radar sonucu doğrulanamadı. Veri durumunu Sistem bölümünde inceleyebilirsin.")
        else:
            if health and health.get("radar_generated") == r.get("generated_utc"):
                r = dict(r, fresh_equities=health["fresh"])
            st.subheader("Kapanış radarı")
            st.caption(f"{short_date(expected)} · {r.get('fresh_equities', 0)}/{r.get('requested', 0)} güncel hisse · "
                       f"{r.get('eligible_count', 0)} hisse kriterleri geçti · BIST 100 {pct(r.get('market_return'))}")
            candidate_view(r, intraday=False, history_data=history, archive_data=archive)
            if health and health.get("radar_generated") == r.get("generated_utc"):
                with st.expander("Veri kapsamı ve kaynak kontrolleri", expanded=False):
                    import study_view
                    ref = health.get("reference", {})
                    st.caption(f"{health['as_of']} · {health['fresh']}/{health['requested']} güncel hisse · {ref.get('matched', 0)} eşleşen kapanış · {ref.get('mismatched', 0)} uyuşmazlık")
                    if health.get("unavailable"):
                        st.caption("Güncel barı bulunmayanlar · " + ", ".join(health["unavailable"]))
                    if health.get("warnings"):
                        st.caption("Kısmi veri · " + " · ".join(study_view.warning_label(x) for x in health["warnings"]))
                    audit = health.get("recheck")
                    if audit:
                        st.caption(f"Ayrı kontrol taraması · {audit['fresh']}/{health['requested']} güncel hisse, {audit['matches']} harici fiyat eşleşmesi.")
            with st.expander("Seçim kuralları ve veri sınırları"):
                st.caption(f"Rapor {local_time(r.get('generated_utc'))} TSİ")
                st.json(r.get("rules", {}))
                st.write(r.get("limitations", []))
    elif radar == "Seans içi":
        r = read("intraday.json")
        if not r:
            st.info("Seans içi radar raporu henüz yok.")
        else:
            end = r.get("bar_end")
            try:
                age = (now - datetime.fromisoformat(end)).total_seconds()
            except (ValueError, TypeError):
                age = 1e9
            valid = r.get("status") in ("CANDIDATES", "NO_QUALIFYING_CANDIDATES") and r.get("session") == now.date().isoformat() and intraday_open(now) and 0 <= age <= 2700
            st.caption(f"15 dk tamamlanmış bar: {local_time(end)} · Ön filtreli evren: {r.get('prefiltered', 0)} · Saatlik, gecikmeli tarama")
            if not valid:
                st.warning("Güncel seans içi veri yok veya seans kapalı.")
            else:
                candidate_view(r, intraday=True, history_data=history, archive_data=archive)
            events = read("intraday_events.json").get("events", [])
            current = [e for e in events if e.get("session") == now.date().isoformat()]
            if current:
                with st.expander("Bugünün ilk radar girişleri (tarihsel kayıt)"):
                    st.dataframe(pd.DataFrame(current), hide_index=True, width="stretch")
            with st.expander("Seçim kuralları ve veri sınırları"):
                st.json(r.get("rules", {}))
                st.write(r.get("limitations", []))
    else:
        st.subheader("Radar arşivi")
        actual = archive.get("actual", {})
        replay = archive.get("replay", {})
        for rec in history.get("baskets", []):
            actual.setdefault(rec["session"], {"session": rec["session"], "generated_utc": rec.get("generated_utc"), "regime": rec.get("regime"), "candidates": rec.get("evidence") or [{"symbol": s} for s in rec["symbols"]], "origin": "FROZEN_COHORT", "status": "CANDIDATES"})
        target = st.session_state.pop("xt_archive_target", None)
        intervals = [7, 14, 30, 90]
        default_range = 7
        if target in actual:
            age = (now.date() - datetime.fromisoformat(target).date()).days
            default_range = next((n for n in intervals if n >= age), 90)
        days = st.selectbox("Arşiv aralığı", intervals, index=intervals.index(default_range), key="xt_archive_range",
                            format_func=lambda n: f"Bugün ve önceki {n} gün")
        dates = [(now.date() - timedelta(days=i)).isoformat() for i in range(days + 1)]
        def arch_label(dt_val):
            if dt_val in actual:
                return short_date(dt_val) + " · Radar kaydı"
            if dt_val in replay:
                return short_date(dt_val) + " · Geçmiş simülasyon"
            return short_date(dt_val) + " · Kayıt yok"
        most_recent = next((i for i, day in enumerate(dates) if day in actual), 0)
        if target in actual and target in dates:
            most_recent = dates.index(target)
        dt = st.selectbox("Tarih seç", dates, index=most_recent, format_func=arch_label, key="xt_archive_date")
        with st.expander("Tarihlere göre kayıt sayıları"):
            st.dataframe(pd.DataFrame([{"Tarih": d_i, "Durum": ("Gerçek kayıt" if d_i in actual else "Geçmiş simülasyon" if d_i in replay else "Kayıt yok"), "Aday": len((actual.get(d_i) or replay.get(d_i) or {}).get("candidates", [])) if d_i in actual or d_i in replay else None} for d_i in dates]), hide_index=True, width="stretch")
        record = actual.get(dt) or replay.get(dt)
        if not record:
            st.info("Bu tarihe ait kayıt yok. İşlem yapılmayan gün veya veri eksikliği olabilir.")
        else:
            if dt in actual:
                st.caption("Seansında kaydedilen orijinal radar listesi.")
            else:
                st.warning("GEÇMİŞ SİMÜLASYON — bugünkü hisse evreni ve sonradan revize edilmiş tarihsel verilerle hesaplandı. Başarı karnesine girmez.")
            st.caption(f"{local_time(record.get('generated_utc'))} TSİ · BIST 100 {pct(record.get('market_return'))}")
            if record.get("later_selection"):
                record = record["later_selection"]
                st.caption("İlk boş rapordan sonra aynı seanstaki ilk gerçek seçim.")
            candidate_view(record, archived=True)
            rec = next((x for x in history.get("baskets", []) if x["session"] == dt), None)
            if rec:
                h_rows = []
                for n in ("1", "2", "3", "5", "10", "15", "20"):
                    v = rec.get("horizons", {}).get(n, {})
                    if v and v.get("status") != "PENDING":
                        h_rows.append({"İşlem günü": n, "Durum": v.get("status"), "Sepet": pct(v.get("net_proxy")), "BIST": pct(v.get("benchmark")), "Fark": pct(v.get("excess"))})
                if h_rows:
                    st.subheader("Seçim sonrası performans")
                    st.dataframe(pd.DataFrame(h_rows), hide_index=True, width="stretch")
                else:
                    st.caption("Sepet performansı için ilk seans verisi bekleniyor.")


def render_research_section(expected):
    mode = menu("Araştırma alanı", ["Puanlar", "Keşif", "Deneyler", "Denetim"], "xt_research")
    if mode == "Puanlar":
        import study_view
        from score_view_xtony import view as score_view
        studies = sorted((ROOT / "studies").glob("v*-????-??-??.json"), key=lambda p: (p.name[-15:], p.name))
        if studies:
            with st.expander("Haftalık araştırma raporu"):
                study_view.weekly(read(str(studies[-1].relative_to(ROOT))))
        score = read("score_research.json")
        if score and score.get("session") != expected:
            st.warning("Günlük puan araştırması henüz güncellenmedi.")
        score_view(score, read("combo_replay.json"), read("usage.json"))
    elif mode == "Keşif":
        from discovery_view_xtony import view as discovery_view
        discovery_view(read("discovery_summary.json"))
    elif mode == "Deneyler":
        from lab_view_xtony import lab_view
        lab_view(read("lab.json"))
    else:
        st.subheader("Araştırma verisi")
        health = read("health.json")
        if health.get("requested") and health.get("as_of") == expected:
            ratio = health["fresh"] / health["requested"]
            st.write(f"{short_date(expected)} · {health['fresh']} / {health['requested']} hisse güncel")
            st.progress(min(1.0, max(0.0, ratio)))
            if ratio < .90:
                st.warning("Hisselerin %90’ından azı güncel. Sonuçlar piyasanın tamamını yansıtmayabilir.")
        else:
            st.caption("Beklenen seansa ait kapsam raporu henüz hazır değil.")
        st.caption("Geçmiş testler bugünkü hisse listesine dayanır. Kot dışına çıkan şirketlerin eksikliği sonuçları etkileyebilir.")
        st.write("Stratejiler nasıl izleniyor?")
        st.caption("Portföy bölümünde, sanal hesapların performansını ve yeterli gözlem biriktiğinde risk ölçümlerini inceleyebilirsin. Deneysel puanlar radar sıralamasını değiştirmez.")


def render_portfolios_section():
    mode = menu("Portföy görünümü", ["Strateji ligi", "Sanal hesap"], "xt_accounts")
    if mode == "Strateji ligi":
        from league_view_xtony import view as league_view
        league_view(read("league.json"))
    else:
        from lab_view_xtony import paper_view
        paper_view(read("paper_experimental.json"))


def render_system_section(health, expected):
    st.subheader("Veri durumu")
    if not health:
        st.info("health.json henüz oluşturulmadı.")
    else:
        cov_pct = (health.get("fresh", 0) / max(health.get("requested", 1), 1)) * 100.0
        render_kpi_strip([
            {"label": "Denetlenen Seans", "value": short_date(health.get("as_of")), "sub": f"Beklenen {short_date(expected, False)}"},
            {"label": "Veri Kapsamı", "value": f"%{number(cov_pct, 1)}", "sub": f"{health.get('fresh', 0)}/{health.get('requested', 0)} hisse"},
            {"label": "Eksik Sembol", "value": str(len(health.get("unavailable", []))), "sub": "Güncel bar yok"},
        ])
        if cov_pct < 90.0:
            st.warning("Veri kapsamı %90 eşiğinin altında. Kapsam sağlanmadan optimizasyon parametreleri üretime aktarılmamalıdır.")
        if health.get("unavailable"):
            st.caption("Güncel barı bulunmayanlar: " + ", ".join(health["unavailable"][:25]))
        if health.get("warnings"):
            from study_view import warning_label
            st.write("Veri kontrolleri")
            for msg in health["warnings"]:
                st.caption("• " + warning_label(msg))
    usage = read("usage.json")
    if usage:
        with st.expander("GitHub Actions kullanımı"):
            st.json(usage)


health = read("health.json")
expected = completed_session(now)
latest = read("latest.json")
render_topbar(expected, current_close(latest, expected))
page = menu("Terminal bölümü", PAGES, "xt_navigation")

if page == "Özet":
    archive = None if current_close(latest, expected) else read("archive.json")
    render_overview(expected, health, read("history.json"), latest, archive)
elif page == "Radar":
    render_radar_section(expected, health, read("history.json"), read("archive.json"))
elif page == "Araştırma":
    render_research_section(expected)
elif page == "Portföy":
    render_portfolios_section()
else:
    render_system_section(health, expected)

footer()
