import json
import logging
from datetime import datetime, timedelta
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from market_rules import completed_session, intraday_open
from ui_kit_xtony import inject_theme, render_kpi_strip, render_topbar

st.set_page_config(page_title="XTONY QUANT MAX | Terminal", layout="wide")
inject_theme()

ROOT = Path(__file__).resolve().parent / "output" / "xtony"
TZ = ZoneInfo("Europe/Istanbul")
now = datetime.now(TZ)

NAV_SECTIONS = [
    "Genel Bakış",
    "Hisse Radar",
    "Araştırma",
    "Portföyler",
    "Sistem",
]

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


def pct(v):
    return f"{v * 100:+.2f}%" if isinstance(v, (float, int)) else "—"


def local_time(value):
    try:
        return datetime.fromisoformat(value).astimezone(TZ).strftime("%d.%m.%Y %H:%M")
    except (ValueError, TypeError):
        return "—"


def live_track_record_strip(history_data):
    perf = history_data.get("performance", {})
    observed = int(perf.get("observed_sessions", 0) or 0)
    cohorts = int(perf.get("cohorts", len(history_data.get("baskets", []))) or 0)
    stats = perf.get("stats", {})
    h1, h5 = stats.get("1", {}), stats.get("5", {})
    if observed <= 0:
        st.caption(f"Canlı karne: {cohorts} sepet donduruldu · İleriye dönük 1–20g gözlemler birikmeye devam ediyor.")
        return
    st.caption(
        f"Canlı karne ({observed} gözlemlenen seans): 1g ort. BIST farkı {pct(h1.get('mean_excess'))} · "
        f"5g ort. BIST farkı {pct(h5.get('mean_excess'))} · Düşüşte pozitif oranı {pct(h1.get('positive_in_down_market_fraction'))}"
    )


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
    with st.expander("Neden bu puanı aldı? (5 bileşenli XTONY kırılımı)", expanded=False):
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("XTONY puanı, o gün kriterleri geçen hisseler arasında bu 5 metriğin yüzdelik sıralama ağırlıklarıyla hesaplanır.")


def table(rows):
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

    def fmt(v, pattern):
        return format(v, pattern) if isinstance(v, (int, float)) and pd.notna(v) else "—"

    items = []
    for row in rows:
        symbol = escape(str(row.get("symbol", "")).removesuffix(".IS"))
        score = fmt(row.get("score"), ".1f")
        quality = fmt(row.get("quality_score"), ".1f")
        change = row.get("daily_return")
        color = "xt-up" if isinstance(change, (int, float)) and change >= 0 else "xt-down"
        items.append(
            f'<div class="xt-stock"><div><strong>{symbol}</strong><small>BIST</small></div>'
            f'<div><small>XTONY</small><strong>{score}</strong></div>'
            f'<div><small>Kalite</small><strong>{quality}</strong></div>'
            f'<div class="{color}"><small>Günlük</small><strong>{pct(change)}</strong></div></div>'
        )
    st.markdown('<div class="xt-list">' + "".join(items) + "</div>", unsafe_allow_html=True)
    with st.expander("Tüm ölçümler ve CSV"):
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
            st.caption("Yeni kalite puanı sabit 0–100 ölçeğinde deneysel ölçümdür. Orijinal XTONY sıralaması değiştirilmedi.")
    if not rows:
        st.info("Bu seans için kriterleri geçen kayıt yok.")
        return
    if not archived and not intraday:
        delta_summary(rows, r.get("session", ""), history_data or {}, archive_data or {})
    table(rows)
    choices = {x["symbol"]: x for x in rows}
    chosen = st.selectbox("Aday incele", list(choices))
    item = choices[chosen]
    if item.get("reasons"):
        st.caption("Seçim gerekçeleri: " + " · ".join(item["reasons"]))
    score_breakdown_view(item)
    if not archived and not intraday:
        import study_view
        study_view.detail(item, r, quality, read("league_summary.json"))
    from intel_view_xtony import intelligence_view, view as diagnostics_view
    diagnostics_view(item, r["session"], archived=archived)
    from indicators_xtony import GROUPS
    if st.toggle(f"Teknik grafik ve {sum(len(x) for x in GROUPS.values())} gösterge", value=False, key=f"xt_chart_{chosen}_{r['session']}_{archived}"):
        from chart_xtony import chart_view
        try:
            with st.spinner("Teknik grafik yükleniyor..."):
                chart_view(item, r["session"], intraday=intraday, archive=archived)
        except Exception:
            logging.exception("XTONY technical chart failed")
            st.warning("Teknik grafik şu anda yüklenemedi.")
    with st.expander("Ek grafik periyotları"):
        from timeframe_xtony import view as timeframe_view
        timeframe_view(item, r["session"], archived=archived)
    if not archived:
        if not intraday:
            intelligence_view(read("intelligence.json"), r["session"], chosen)
        company_view(chosen)


def render_overview(expected, health, history, latest):
    p = history.get("performance", {})
    n_obs = int(p.get("observed_sessions", 0) or 0)
    cohorts = int(p.get("cohorts", len(history.get("baskets", []))) or 0)
    fresh = health.get("fresh", latest.get("fresh_equities", 0))
    req = health.get("requested", latest.get("requested", 0))

    render_kpi_strip([
        {"label": "BIST 100", "value": pct(latest.get("market_return")), "sub": f"Seans: {latest.get('session', '—')}"},
        {"label": "Veri Kapsamı", "value": f"{fresh}/{req}", "sub": "Güncel hisse"},
        {"label": "Radar Adayı", "value": str(len(latest.get("candidates", []))), "sub": f"Uygun: {latest.get('eligible_count', 0)}"},
        {"label": "İleri Gözlem", "value": f"{min(n_obs, 60)}/60", "sub": f"Dondurulan sepet: {cohorts}"},
    ])

    st.subheader("BIST 100 · Teknik & Rejim Zekâsı")
    if st.toggle("Endeks grafiğini, destek ve dirençleri göster", value=False, key="xt_bist_intel_toggle"):
        try:
            from chart_xtony import candidate_history
            from index_intel_xtony import analyze_index_intelligence
            import plotly.graph_objects as go

            with st.spinner("BIST 100 endeks zekâsı hesaplanıyor..."):
                market = candidate_history("XU100.IS", latest.get("session", expected))
            if not market.empty and len(market) >= 60:
                intel = analyze_index_intelligence(market)
                if intel.get("status") == "OK":
                    reg = intel["regime"]
                    st.markdown(f"**Piyasa Rejimi:** `{reg['regime']}` · Yıllık Volatilite: `%{reg['annual_vol_pct']}` · Ufuklar: Kısa `{reg['outlook']['short_5d']}` / Orta `{reg['outlook']['medium_20d']}` / Uzun `{reg['outlook']['long_200d']}`")
                    for line in intel["summary_tr"]:
                        st.caption(line)
                    lv = intel["levels"]
                    c1, c2 = st.columns(2)
                    with c1:
                        st.write("Otomatik Destek Kümeleri")
                        st.dataframe(pd.DataFrame(lv.get("support", [])), hide_index=True, width="stretch")
                    with c2:
                        st.write("Otomatik Direnç Kümeleri")
                        st.dataframe(pd.DataFrame(lv.get("resistance", [])), hide_index=True, width="stretch")

                close = market["close"] if "close" in market.columns else market["Close"]
                fig = go.Figure(
                    go.Scatter(
                        x=close.tail(60).index,
                        y=close.tail(60),
                        mode="lines",
                        line=dict(color="#6EE7B7", width=2),
                        fill="tozeroy",
                        fillcolor="rgba(110,231,183,.06)",
                    )
                )
                fig.update_layout(height=210, margin=dict(l=0, r=0, t=8, b=8), paper_bgcolor="#0B0D10", plot_bgcolor="#0B0D10", font=dict(color="#A1A1AA"), showlegend=False)
                fig.update_xaxes(type="category", nticks=5, showgrid=False)
                fig.update_yaxes(gridcolor="#252A30", side="right")
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            else:
                st.info("BIST 100 teknik analizi için yeterli bar alınamadı (INSUFFICIENT_DATA).")
        except Exception:
            logging.exception("Index intelligence failed")
            st.warning("Endeks zekâsı şu anda hesaplanamadı.")

    st.subheader("XTONY İleriye Dönük Başarı Karnesi")
    st.progress(min(n_obs / 60, 1.0))
    curve = p.get("curve", [])
    if curve:
        st.line_chart(pd.DataFrame(curve).set_index("day")[["XTONY", "BIST 100"]])
    else:
        st.info("İlk ileri seans henüz tamamlanmadı; sahte endeks grafiği çizilmiyor.")
    stats = p.get("stats", {})
    rows = []
    for horizon in ("1", "2", "3", "5", "10", "15", "20"):
        s = stats.get(horizon, {})
        rows.append({
            "Seans": horizon,
            "Ölçülen": s.get("observed", 0),
            "Bekleyen/eksik": s.get("pending_or_incomplete", len(history.get("baskets", []))),
            "Ort. net": pct(s.get("mean_net_proxy")),
            "Ort. BIST farkı": pct(s.get("mean_excess")),
            "Pozitif sepet": pct(s.get("positive_basket_fraction")),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    down = stats.get("1", {})
    st.metric(
        "BIST düşerken pozitif sepet oranı",
        pct(down.get("positive_in_down_market_fraction")),
        help=f"Düşüş gözlemi: {down.get('down_market_observations') or 0}",
    )
    st.caption(p.get("method", "Gerçek kayıtlar üzerinden ileri gözlemler henüz oluşturulmadı."))
    st.caption("Endeks yalnızca ölçülebilen ortak seanslarda bileşiklenen varsayımsal seri, resmi BIST endeksi veya yatırım fonu değildir.")


def render_radar_section(expected, health, history, archive):
    radar = st.radio("Radar türü", ["Kapanış", "Seans içi", "Arşiv"], horizontal=True, key="xt_radar")
    if radar == "Kapanış":
        live_track_record_strip(history)
        r = read("latest.json")
        if not r:
            st.info("Kapanış radarı raporu henüz yok.")
        else:
            if health and health.get("radar_generated") == r.get("generated_utc"):
                r = dict(r, fresh_equities=health["fresh"])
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
            if r.get("session") != expected or r.get("status") not in ("CANDIDATES", "NO_QUALIFYING_CANDIDATES"):
                st.warning(f"Bu rapor eski ({r.get('session')}). Beklenen seans: {expected}. Tarihli sonuçlara Öneri Arşivinden ulaşabilirsin.")
            else:
                a, b, c, d_col = st.columns(4)
                a.metric("BIST 100", pct(r.get("market_return")))
                b.metric("Güncel hisse", f"{r.get('fresh_equities', 0)}/{r.get('requested', 0)}")
                c.metric("Kriteri geçen", r.get("eligible_count", 0))
                d_col.metric("Radar adayları", len(r.get("candidates", [])))
                st.caption(f"Seans: {r.get('session')} · Rapor: {local_time(r.get('generated_utc'))} TSİ")
                st.caption("Negatif piyasa · Pozitif ve göreli güçlü hisseler" if r.get("regime") == "DOWN" else "Piyasa yatay/pozitif · Önceki düşüş seanslarında dayanıklı hisseler")
                candidate_view(r, intraday=False, history_data=history, archive_data=archive)
                with st.expander("Seçim kuralları ve veri sınırları"):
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
        st.subheader("Geçmiş öneriler")
        actual = archive.get("actual", {})
        replay = archive.get("replay", {})
        for rec in history.get("baskets", []):
            actual.setdefault(rec["session"], {"session": rec["session"], "generated_utc": rec.get("generated_utc"), "regime": rec.get("regime"), "candidates": rec.get("evidence") or [{"symbol": s} for s in rec["symbols"]], "origin": "FROZEN_COHORT", "status": "CANDIDATES"})
        days = st.selectbox("Arşiv aralığı", [7, 14, 30, 90], index=0, format_func=lambda n: f"Bugün ve önceki {n} gün")
        dates = [(now.date() - timedelta(days=i)).isoformat() for i in range(days + 1)]
        def arch_label(dt_val):
            if dt_val in actual:
                return dt_val + " · Gerçek radar kaydı"
            if dt_val in replay:
                return dt_val + " · Geçmiş simülasyon"
            return dt_val + " · Kayıt yok"
        dt = st.selectbox("Tarih seç", dates, format_func=arch_label)
        st.dataframe(pd.DataFrame([{"Tarih": d_i, "Durum": ("Gerçek kayıt" if d_i in actual else "Geçmiş simülasyon" if d_i in replay else "Kayıt yok"), "Aday": len((actual.get(d_i) or replay.get(d_i) or {}).get("candidates", [])) if d_i in actual or d_i in replay else None} for d_i in dates]), hide_index=True, width="stretch")
        record = actual.get(dt) or replay.get(dt)
        if not record:
            st.info("Bu tarihe ait kayıt yok. İşlem yapılmayan gün veya veri eksikliği olabilir.")
        else:
            if dt in actual:
                st.success("Gerçek, tarihli XTONY radar kaydı. Liste sonradan geçmişe dönük değiştirilmez.")
            else:
                st.warning("GEÇMİŞ SİMÜLASYON — bugünkü hisse evreni ve sonradan revize edilmiş tarihsel verilerle hesaplandı. Başarı karnesine girmez.")
            st.caption(f"Seans: {dt} · Kayıt/hesaplama: {local_time(record.get('generated_utc'))} TSİ · BIST 100: {pct(record.get('market_return'))}")
            if record.get("later_selection"):
                record = record["later_selection"]
                st.caption("İlk boş rapordan sonra aynı seanstaki ilk gerçek seçim.")
            candidate_view(record, archived=True)
            rec = next((x for x in history.get("baskets", []) if x["session"] == dt), None)
            if rec:
                st.subheader("Bu seçimin sonraki performansı")
                h_rows = []
                for n in ("1", "2", "3", "5", "10", "15", "20"):
                    v = rec.get("horizons", {}).get(n, {})
                    h_rows.append({"İşlem günü": n, "Durum": v.get("status", "PENDING"), "Sepet": pct(v.get("net_proxy")), "BIST": pct(v.get("benchmark")), "Fark": pct(v.get("excess"))})
                st.dataframe(pd.DataFrame(h_rows), hide_index=True, width="stretch")


def render_research_section(expected):
    t1, t2, t3, t4 = st.tabs(["Puan & IC Optimizasyonu", "83.253 Kombinasyon & Discovery", "Deney Laboratuvarı", "İstatistiksel Güvenilirlik & Parametreler"])
    with t1:
        import study_view
        from score_view_xtony import view as score_view
        studies = sorted((ROOT / "studies").glob("v*-????-??-??.json"), key=lambda p: (p.name[-15:], p.name))
        if studies:
            study_view.weekly(read(str(studies[-1].relative_to(ROOT))))
            st.divider()
        score = read("score_research.json")
        if score and score.get("session") != expected:
            st.warning("Günlük puan araştırması henüz güncellenmedi.")
        score_view(score, read("combo_replay.json"), read("usage.json"))
    with t2:
        from discovery_view_xtony import view as discovery_view
        discovery_view(read("discovery_summary.json"))
    with t3:
        from lab_view_xtony import lab_view
        lab_view(read("lab.json"))
    with t4:
        st.subheader("İstatistiksel Güvenilirlik & Aşırı Uyum Denetimi")
        st.caption("Bootstrap CI, Deflated Sharpe Ratio (DSR), PBO, Benjamini-Hochberg FDR ve Sızıntı Denetimi.")
        from stats_reliability_xtony import audit_leakage_and_survivorship
        health = read("health.json")
        cov = (health.get("fresh", 0) / max(health.get("requested", 1), 1) * 100.0) if health else None
        audit = audit_leakage_and_survivorship(has_delisted=False, universe_coverage_pct=cov)
        st.write(f"Denetim Durumu: `{audit['status']}` · Bayraklar: `{', '.join(audit['flags']) or 'Yok'}`")
        st.info("Parametre taraması ve 9 çıkış kuralı simülasyonu `param_opt_xtony.py` üzerinden araştırma iş akışlarında çalıştırılır; canlı radar sıralamasını değiştirmez.")


def render_portfolios_section():
    t1, t2 = st.tabs(["103 Strateji Ligi & Risk Analitiği", "Deneysel Sanal Portföy"])
    with t1:
        from league_view_xtony import view as league_view
        league_view(read("league.json"))
    with t2:
        from lab_view_xtony import paper_view
        paper_view(read("paper_experimental.json"))


def render_system_section(health, expected):
    st.subheader("Sistem Sağlığı & Veri Kapsamı")
    if not health:
        st.info("health.json henüz oluşturulmadı.")
    else:
        cov_pct = (health.get("fresh", 0) / max(health.get("requested", 1), 1)) * 100.0
        render_kpi_strip([
            {"label": "Denetlenen Seans", "value": str(health.get("as_of", "—")), "sub": f"Beklenen: {expected}"},
            {"label": "Veri Kapsamı", "value": f"%{cov_pct:.1f}", "sub": f"{health.get('fresh', 0)}/{health.get('requested', 0)} hisse"},
            {"label": "Eksik Sembol", "value": str(len(health.get("unavailable", []))), "sub": "Güncel bar yok"},
        ])
        if cov_pct < 90.0:
            st.warning("Veri kapsamı %90 eşiğinin altında. Kapsam sağlanmadan optimizasyon parametreleri üretime aktarılmamalıdır.")
        if health.get("unavailable"):
            st.caption("Güncel barı bulunmayanlar: " + ", ".join(health["unavailable"][:25]))
        if health.get("warnings"):
            st.write("Uyarılar:", health["warnings"])
    usage = read("usage.json")
    if usage:
        with st.expander("GitHub Actions & Kullanım Bütçesi"):
            st.json(usage)


health = read("health.json")
expected = completed_session(now)
status_txt = f"Seans: {health.get('as_of', expected)}" if health else f"Beklenen: {expected}"
status_tone = "ok" if (health and health.get("as_of") == expected) else "warn"

render_topbar("XTONY QUANT MAX", "Kurumsal Nicel Araştırma Terminali · BIST", status_txt, status_tone)

page = st.selectbox("Terminal Bölümü", NAV_SECTIONS, label_visibility="collapsed", key="xt_navigation")
st.caption("Resmî olmayan fiyat verisi · Araştırma amaçlıdır · Gerçek emir veya yatırım tavsiyesi değildir.")

if page == "Genel Bakış":
    render_overview(expected, health, read("history.json"), read("latest.json"))
elif page == "Hisse Radar":
    render_radar_section(expected, health, read("history.json"), read("archive.json"))
elif page == "Araştırma":
    render_research_section(expected)
elif page == "Portföyler":
    render_portfolios_section()
else:
    render_system_section(health, expected)
