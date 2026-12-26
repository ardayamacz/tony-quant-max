import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from market_rules import completed_session, intraday_open
from ui_kit_v982 import inject_theme, render_kpi_strip
from ui_kit_xtony import number, pct, short_date
from ui_release import ready

st.set_page_config(page_title="XTONY · Borsa İstanbul", layout="wide")
UI_VERSION = "9.8.5"
if not ready(UI_VERSION):
    st.warning("Ekran güncellemesi sürüyor. Bileşenler eşleşince sayfayı yenileyin.")
    st.stop()

# Bind the current functions only after the version check on long-lived workers.
from terminal_home import candidate_brief, dashboard, header, portfolio_summary, stock_grid, verified_report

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


def score_breakdown_view(item, record):
    from radar_review import points
    contributions = points(record).get(item['symbol'], {})
    rows = []
    for key, (label, weight) in XTONY_WEIGHTS.items():
        val = item.get(key)
        if not isinstance(val, (int, float)) or pd.isna(val):
            formatted = "—"
        elif key == "volume_ratio":
            formatted = number(val)+"×"
        elif key == "down_hit_rate":
            formatted = "%"+number(val*100,1)
        else:
            formatted = number(val*100)+" puan"
        rows.append({"Bileşen": label, "Ağırlık": f"%{int(weight * 100)}", "Gözlenen değer": formatted,
                     "Puana katkı": number(contributions[key]) if key in contributions else "—"})
    with st.expander("Puanın beş bileşeni"):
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

    st.html(stock_grid(rows, intraday=intraday))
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
    if not rows:
        st.info("Bu seans için kriterleri geçen kayıt yok.")
        return
    choices = {x["symbol"]: x for x in rows}
    topics = ["Seçim gerekçesi", "Teknik görünüm", "Grafik ve göstergeler", "Diğer zaman aralıkları"]
    if not archived:
        if not intraday:
            topics.extend(["Sektör ve piyasa", "Deneysel puanlar"])
        topics.append("Şirket ve haberler")
    a,b = st.columns([1,2])
    chosen = a.selectbox("Hisse", list(choices), format_func=lambda name:name.removesuffix(".IS"), key="qh_stock")
    topic = b.selectbox("İnceleme", topics, key="qh_topic")
    item = choices[chosen]
    if topic == topics[0]:
        if intraday:
            st.caption("Seans içi puanda günlük endeks farkı %35, 20 günlük göreli güç %25, "
                       "düşüşlerde pozitif gün oranı %25 ve ortalama fark %15 ağırlık taşır.")
        else:
            brief = candidate_brief(item)
            if brief:
                st.html(brief)
            elif item.get("reasons"):
                st.caption(" · ".join(item["reasons"]))
            else:
                st.caption("Bu tarihin seçim gerekçesi arşivde eksik.")
            score_breakdown_view(item, r)
    elif topic == topics[1]:
        from intel_view_xtony import view
        view(item, r["session"], archived=archived)
    elif topic == topics[2]:
        from chart_xtony import chart_view
        try:
            with st.spinner("Teknik grafik yükleniyor…"):
                chart_view(item, r["session"], intraday=intraday, archive=archived)
        except Exception:
            logging.exception("XTONY technical chart failed")
            st.warning("Teknik grafik şu anda yüklenemedi.")
    elif topic == topics[3]:
        from timeframe_xtony import view
        view(item, r["session"], archived=archived)
    elif topic == "Sektör ve piyasa":
        from intel_view_xtony import intelligence_view
        intelligence_view(read("intelligence.json"), r["session"], chosen)
    elif topic == "Deneysel puanlar":
        import study_view
        st.caption("Kalite puanı deneyseldir. Ana radar sıralamasını değiştirmez.")
        study_view.detail(item, r, quality, read("league_summary.json"))
    elif topic == "Şirket ve haberler":
        company_view(chosen)
    st.subheader("Adayları karşılaştır")
    table(rows, intraday)
    if not archived and not intraday:
        with st.expander("Önceki listeye göre değişim"):
            delta_summary(rows, r.get("session", ""), history_data or {}, archive_data or {})


def render_overview(expected, health, history, latest):
    frame, done = dashboard(expected, health, history, latest, read)
    from feedback_view import brief
    brief(read,expected)
    if frame is not None and st.toggle("BIST 100 grafiği, destek ve dirençler", key="xt_bist_intel_toggle"):
        from overview_xtony import render_index
        render_index(latest)
    if st.toggle("Seçimlerin 1–20 seanslık sonuçları", key="qh_metrics"):
        st.caption(f"{len(done)} sepetin ilk seans sonucu var. "
                   "İlk değerlendirme için 60 ortak seans ve 20 düşüş günü izleniyor.")
        show_track(history)


def show_track(history):
    p = history.get("performance", {})
    curve = p.get("curve", [])
    if curve:
        st.line_chart(pd.DataFrame(curve).set_index("day")[["XTONY", "BIST 100"]])
    else:
        st.info("İlk ölçüm bekleniyor.")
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
    st.caption("İşlem dönemi, seçimi izleyen açılışta başlar. Hesaplama eşit ağırlıklı sepete aittir.")
    st.caption("Endeks yalnızca ölçülebilen ortak seanslarda bileşiklenen varsayımsal seri, resmi BIST endeksi veya yatırım fonu değildir.")


def render_radar_section(expected, health, history, archive):
    views = ["Kapanış Radarı", "Seans İçi Fırsat", "Öneri Arşivi", "Seçim günlüğü"]
    labels = dict(zip(views, ["Kapanış", "Seans içi", "Arşiv", "Günlük"]))
    active = st.radio("Radar görünümü", views, key="v982_radar", format_func=labels.get,
                      horizontal=True, label_visibility="collapsed")
    if active == views[3]:
        from radar_review_view import render
        render(history, archive, read)
        return
    if active == views[0]:
        r = read("latest.json")
        if not r:
            st.info("Kapanış radarı raporu henüz yok.")
        else:
            if r.get("session") != expected or r.get("status") not in ("CANDIDATES", "NO_QUALIFYING_CANDIDATES"):
                st.warning(f"Bu rapor eski ({r.get('session')}). Beklenen seans: {expected}. Tarihli sonuçlara Öneri Arşivinden ulaşabilirsin.")
            else:
                fresh = health.get("fresh") if verified_report(health, r, expected) else r.get("fresh_equities")
                st.caption(f"{short_date(expected)} · BIST 100 {pct(r.get('market_return'))} · "
                           f"{fresh}/{r.get('requested')} hisse güncel · {len(r.get('candidates', []))} aday")
                candidate_view(r, intraday=False, history_data=history, archive_data=archive)
                with st.expander("Seçim kuralları ve veri sınırları"):
                    st.json(r.get("rules", {}))
                    st.write(r.get("limitations", []))
    elif active == views[1]:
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
        actual = dict(archive.get("actual", {}))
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
        default = next((i for i, d in enumerate(dates) if d in actual), 0)
        dt = st.selectbox("Tarih seç", dates, index=default, format_func=arch_label)
        with st.expander("Arşiv takvimi"):
            st.dataframe([{"Tarih": d, "Durum": arch_label(d).split(" · ",1)[1],
                           "Aday":len((actual.get(d) or replay.get(d) or {}).get("candidates", []))
                           if d in actual or d in replay else None} for d in dates],
                         hide_index=True, width="stretch")
        record = actual.get(dt) or replay.get(dt)
        if not record:
            st.info("Bu tarihe ait kayıt yok. İşlem yapılmayan gün veya veri eksikliği olabilir.")
        else:
            if dt in actual:
                st.success("Gerçek, tarihli XTONY radar kaydı. Liste sonradan geçmişe dönük değiştirilmez.")
            else:
                st.warning("Geçmiş simülasyon bugünkü evren ve revize edilmiş fiyatları kullanır. Başarı hesabına girmez.")
            st.caption(f"Seans: {dt} · Kayıt/hesaplama: {local_time(record.get('generated_utc'))} TSİ · BIST 100: {pct(record.get('market_return'))}")
            if record.get("later_selection"):
                record = record["later_selection"]
                st.caption("İlk boş rapordan sonra aynı seanstaki ilk gerçek seçim.")
            candidate_view(record, archived=True)
            rec = next((x for x in history.get("baskets", []) if x["session"] == dt), None)
            if rec and dt in actual:
                st.subheader("Bu seçimin sonraki performansı")
                h_rows = []
                for n in ("1", "2", "3", "5", "10", "15", "20"):
                    v = rec.get("horizons", {}).get(n, {})
                    h_rows.append({"İşlem günü": n, "Durum": v.get("status", "PENDING"), "Sepet": pct(v.get("net_proxy")), "BIST": pct(v.get("benchmark")), "Fark": pct(v.get("excess"))})
                st.dataframe(pd.DataFrame(h_rows), hide_index=True, width="stretch")


def show_selection_study():
    from radar_review import measured_baskets, paired_monitor
    from radar_review_view import fraction, pp, show_study
    history = read("history.json")
    observed = [(b["symbols"], ret, h["benchmark"]) for b,h,ret in measured_baskets(history)]
    st.subheader("Seçimler işe yarıyor mu?")
    st.caption("Yeni yöntemleri ve tekil oyları incelemek için yukarıdan Seçim deneyleri’ni aç.")
    st.caption("Bir hisse hem maliyet sonrası pozitifse hem de aynı saatlerde BIST 100’ü geçtiyse başarılı sayılır. "
               "Aynı hisselerin farklı günlerdeki seçimleri ayrı sayılır.")
    if observed:
        stats = []
        for k, label in [(None, "Tüm liste"), (3, "İlk üç"), (1, "İlk sıra")]:
            picks = [(ret[sym], bm) for names, ret, bm in observed for sym in names[:k]]
            ok = sum(r > max(0, bm) for r,bm in picks)
            stats.append({"Liste":label, "Başarılı":f"{ok}/{len(picks)}", "Oran":fraction(ok/len(picks)),
                          "Net pozitif": sum(r>0 for r,_ in picks), "Endeks üstü":sum(r>bm for r,bm in picks)})
        st.dataframe(stats, width="stretch", hide_index=True)
        st.caption(f"{len(observed)} tamamlanmış seans · {sum(bm < 0 for _,_,bm in observed)} düşüş günü · "
                   "Sonraki açılıştan kapanışa, toplam %0,20 işlem maliyetiyle. Bekleyenler hesaba girmez.")
    else:
        st.caption("İlk sonuç bekleniyor.")
    pairs, skipped = paired_monitor(history, read)
    down = [r for r in pairs if r["market"] < 0]
    changed = sum(not r["same_names"] for r in pairs)
    st.subheader("Savunmacı sıralama testi")
    st.caption("Savunmacı kural düşüşe dayanıklılık ve riske daha fazla ağırlık verir. "
               "İki kuralın aynı gün yayımlanmış ilk üç hissesi eşit ağırlıkla karşılaştırılır.")
    st.write(f"Ortak seans sayısı {len(pairs)} · Farklı hisse seçilen seans sayısı {changed}")
    st.progress(min(1.0,len(pairs)/60), text=f"Ortak seans · {len(pairs)} / 60")
    st.progress(min(1.0,len(down)/20), text=f"Düşüş seansı · {len(down)} / 20")
    st.caption("Bu eşikler ilk inceleme içindir. Seans sayısı tek başına model değiştirmeye yetmez."
               + (f" Eşleştirilemeyen {skipped} seans var." if skipped else ""))
    evidence = read("radar_evidence.json")
    if evidence:
        st.subheader("Geçmişteki karşılaştırma")
        st.caption("Sonradan hesaplanan bu sonuçlar yukarıdaki ileri dönem ölçümlerine eklenmez. "
                   "Yüzde puan farkları aynı günlerde ana ilk üçe göre ölçülür.")
        periods = evidence.get("sensitivity", {}).get("periods", {})
        checks = []
        for period in ("2024", "2025", "2026", "2025-26"):
            r = periods.get(period, {}).get("rules", {}).get("DEFENSIVE")
            if r:
                checks.append({"Dönem":period, "Düşüş günü":r["common_down"],
                               "Düşüşte pozitif sepet farkı":pp(r["down_diff"]),
                               "Tüm ortak günler":r["paired"], "Ort. net fark":pp(r["diff_vs_base3"])})
        if checks:
            st.caption(f"Sabit evren · {short_date(evidence['through'])} kapanışına kadar · Eksik endeks günleri ek kaynaktan.")
            st.dataframe(checks, width="stretch", hide_index=True)
        show_study(evidence)


def render_research_section(expected):
    topics = ["Hisse seçimi", "İşlem simülasyonu", "Puan ve faktörler", "Gösterge kombinasyonları",
              "Deney laboratuvarı", "Veri ve istatistik", "Haftalık çalışma", "Seçim deneyleri", "Karar denetimi", "Sürüm arşivi"]
    topic = st.selectbox("Araştırma konusu", topics, key="qh_research")
    if topic == topics[0]:
        show_selection_study()
    elif topic == topics[1]:
        render_execution_research()
    elif topic == "Karar denetimi":
        from feedback_view import show
        show(read,ROOT,expected)
    elif topic == "Seçim deneyleri":
        import selection_watch_view
        selection_watch_view.show(read,expected)
    elif topic == topics[6]:
        import study_view
        studies = sorted((ROOT / "studies").glob("v*-????-??-??.json"), key=lambda p: (p.name[-15:], p.name))
        if studies:
            study_view.weekly(read(str(studies[-1].relative_to(ROOT))))
        else:
            st.info("Haftalık rapor bekleniyor.")
    elif topic == topics[2]:
        from score_view_xtony import view as score_view
        score = read("score_research.json")
        if score and score.get("session") != expected:
            st.warning("Günlük puan araştırması henüz güncellenmedi.")
        score_view(score, read("combo_replay.json"), read("usage.json"), read("combo_leaderboard_v82.json"))
    elif topic == topics[3]:
        from discovery_view_xtony import view as discovery_view
        discovery_view(read("discovery_summary.json"))
    elif topic == topics[4]:
        from lab_view_xtony import lab_view
        lab_view(read("lab.json"))
    elif topic == topics[5]:
        st.subheader("İstatistiksel Güvenilirlik & Aşırı Uyum Denetimi")
        st.caption("Tarihte işlemden kalkmış hisseler ve güncel veri kapsamı kontrol edilir.")
        from stats_reliability_xtony import audit_leakage_and_survivorship
        health = read("health.json")
        cov = (health.get("fresh", 0) / max(health.get("requested", 1), 1) * 100.0) if health else None
        audit = audit_leakage_and_survivorship(has_delisted=False, universe_coverage_pct=cov)
        st.write(f"Denetim Durumu: `{audit['status']}` · Bayraklar: `{', '.join(audit['flags']) or 'Yok'}`")
        st.info("Parametre taraması ve 9 çıkış kuralı simülasyonu `param_opt_xtony.py` üzerinden araştırma iş akışlarında çalıştırılır. Canlı radar sıralamasını değiştirmez.")


    else:
        archive = {
            "9.5.9": render_v959_live_status_panel, "9.5.2": _render_v952_panel, "9.5.1": _render_v951_panels,
            "9.5": _render_v95_alpha_panel, "9.4.2": _render_v942_temporal_panel, "9.4.1": _render_v941_live_panel,
            "9.4": _render_v94_production_panel, "9.3": _render_v93_status_panel, "9.2": _render_v92_status_panel,
            "9.1": _render_v91_status_panel, "9.0": render_v90_canonical_panel,
            "8.9": render_v89_causal_panel, "8.8": render_v88_research_panel,
        }
        version = st.selectbox("Arşiv sürümü", list(archive), key="qh_version")
        st.caption("Tarihsel sürüm kaydı. Eski hesaplama ve performans varsayımları içerir.")
        archive[version]()


def render_portfolios_section():
    from decision_watch_view import verified, account_card
    st.html('<div class="qh">'+account_card(verified(read, completed_session(now)))+'</div>')
    st.caption("Geçmiş defter, brüt takas kontrolü öncesi işlemleri de içerir. 21–25 Aralık mutabakatı Araştırma → Karar denetimi bölümünde.")
    page = st.selectbox("Sanal portföyler", ["Genel durum", "Strateji ligi", "Deneysel hesap"], key="qh_folio")
    if page == "Genel durum":
        portfolio_summary(read("league.json"), read("history.json"))
    elif page == "Strateji ligi":
        from league_view_xtony import view as league_view
        league_view(read("league.json"))
    else:
        from lab_view_xtony import paper_view
        paper_view(read("paper_experimental.json"))


def render_v90_canonical_panel():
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
            st.dataframe(val.get("v90_chronological_cases", []), width="stretch", hide_index=True)
            st.json(val.get("benchmarks", {}))
    ml = read("ml_multi_horizon_v90.json")
    if ml:
        with st.expander("Çok Vadeli Nedensel ML (H1..H20)"):
            st.json(ml)


def render_v89_causal_panel():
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
            st.dataframe(lg.get("holding_horizons_event_ledger", []), width="stretch", hide_index=True)
            st.dataframe(lg.get("exit_rules_gap_aware_h5", []), width="stretch", hide_index=True)
            st.dataframe(lg.get("cost_matrix_h10_ledger", []), width="stretch", hide_index=True)
    mw = read("ml_weights_causal_v89.json")
    if mw:
        with st.expander("Nedensel ML (NO_SC / NO_NO) & Ağırlık Yeniden Doğrulaması"):
            st.json(mw.get("causal_weights_no_sc", {}))
            st.dataframe(mw.get("ml_no_no", {}).get("models", []), width="stretch", hide_index=True)
    cc = read("champion_challenger_v89.json")
    if cc:
        with st.expander("Gölge Champion–Challenger (V8.9)"):
            st.caption(f"Korunan sanal portföy: {cc.get('preserved_virtual_accounts', 0)} · Üretim değişmedi")
            st.dataframe(cc.get("challengers", []), width="stretch", hide_index=True)


def render_v88_research_panel():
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
            st.dataframe(ml["models"], width="stretch", hide_index=True)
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
            st.dataframe(cc.get("challengers", []), width="stretch", hide_index=True)
    cov = read("data_coverage_v88.json")
    if cov:
        with st.expander("Tarihsel Veri Kapsamı (V8.8 Denetimi)"):
            st.json(cov)


def render_system_section(health, expected):
    st.subheader("Veri kontrolleri")
    from selection_watch_view import checks
    checks((read("shadow_monitor.json") or read("selection_preview.json")).get("signal"))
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
            from study_view import warning_label
            for message in health["warnings"]:
                st.write("• " + warning_label(message))
        ref = health.get("reference", {})
        st.caption(f"{ref.get('matched',0)} harici kapanış eşleşmesi · {ref.get('mismatched',0)} uyuşmazlık")
        audit = health.get("recheck")
        if audit:
            st.caption(f"İkinci kontrol · {audit['fresh']}/{health['requested']} güncel hisse · "
                       f"{audit['matches']} harici fiyat eşleşmesi")
        latest = read("latest.json")
        if latest:
            st.caption("Son radar raporu · " + local_time(latest.get("generated_utc")) + " TSİ")
    usage = read("usage.json")
    if usage:
        with st.expander("GitHub Actions & Kullanım Bütçesi"):
            st.json(usage)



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
            c4.metric("Evren Kapsamı", f"%{cov.get('historical_coverage_pct', 0):.2f}")
            st.caption(d93.get("verified_notice", ""))
    except Exception:
        pass



def _render_v94_production_panel() -> None:
    """XTONY V9.4 — Single Canonical Daily Production Closure panel."""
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
            c1.metric("BIST100 Rejim", b.get("regime", "—"), f"20G: {(b.get('momentum_20d') or 0)*100:+.2f}%")
            c2.metric("Doğrulanmış Öneri", len(d.get("verified_recommendations", [])))
            c3.metric("Günlük Tarama", f"%{dcov.get('coverage_pct', 0):.2f}", f"{dcov.get('fresh', 0)}/{dcov.get('requested', 0)}")
            c4.metric("Tarihsel Araştırma", f"%{hcov.get('historical_coverage_pct', 0):.2f}", f"{hcov.get('stocks_in_db', 0)}/{hcov.get('target_universe_count', 575)}")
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
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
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
                st.dataframe(pd.DataFrame(cc_rows), hide_index=True, width="stretch")
    except Exception as exc:
        st.warning(f"V9.4 panel okunamadı: {exc}")



def render_v959_live_status_panel() -> None:
    """XTONY V9.5.9 — Live Challenger Status, Latest Session & Dynamic Hypotheses Panel."""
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
        st.caption(f"Son tamamlanmış seans (market.sqlite): **{latest_bar}** | Canlı ve tarihsel tahminler kesin olarak ayrı tutulur.")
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
                st.dataframe(df, width="stretch", hide_index=True)
        hyp_csv = repo / "V959_MULTI_HORIZON_HYPOTHESES.csv"
        if hyp_csv.exists():
            st.markdown("**Dinamik Hipotezler (SQLite kaynaklı)**")
            st.dataframe(pd.read_csv(hyp_csv), width="stretch", hide_index=True)
        ph_json = repo / "output" / "xtony" / "provider_health.json"
        if ph_json.exists():
            try:
                ph = json.loads(ph_json.read_text(encoding="utf-8"))
                fxv = ph.get("fx_cross_validation", {})
                st.markdown("**Veri Sağlayıcı Sağlığı & Kur Çapraz Doğrulaması (0 TL)**")
                st.caption(
                    f"BIST Kapsamı: **{ph.get('bist_coverage', 'bilinmiyor')}** | "
                    f"FX Doğrulama: **{fxv.get('status', 'UNKNOWN')}** "
                    f"(TCMB={fxv.get('tcmb_mid')} vs ECB={fxv.get('ecb_usdtry')}, fark=%{fxv.get('rel_diff_pct')}, "
                    f"failover={'EVET' if fxv.get('fallback_used') else 'HAYIR'}) | "
                    f"Maliyet: **{ph.get('cost_budget_tl', 0.0)} TL**"
                )
                provs = ph.get("providers", [])
                if provs:
                    st.dataframe(pd.DataFrame(provs), width="stretch", hide_index=True)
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
                    f"Üst Aday: **{bs.get('strategy', '-')}** (Getiri: **%{bs.get('ret_pct', 0)}**, "
                    f"Sharpe: **{bs.get('sharpe', 0)}**, MDD: **%{bs.get('mdd_pct', 0)}**, "
                    f"Düşüş Günü Endeksi Geçen: **%{bs.get('down_beat_pct', 0)}**) | "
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
                    f"İzole REPLAY_SIM ({rp.get('sessions', 30)} seans, {rp.get('replay_start')}..{rp.get('replay_end')}): "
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
                    f"Temporal Alpha: Overnight EW={ov.get('overnight_prev_close_to_open_ew', {}).get('mean_gross_pct', 0):+.4f}% vs "
                    f"Intraday EW={ov.get('intraday_open_to_close_ew', {}).get('mean_gross_pct', 0):+.4f}% · "
                    f"Önerilen takvim ağırlığı: %{tm.get('recommended_temporal_score_weight', 0)*100:.1f}"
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
            c2.metric("En İyi Combo P@5", f"%{combos.get('COMBO_TOP3_PLUS_LOWVOL', {}).get('p_at_5', 0):.1f}")
            c3.metric("En İyi Sharpe (OOS)", f"{best_bt.get('sharpe', 0):.3f}")
            c4.metric("BY+DSR Doğrulanmış", int(d.get("statistically_verified_portfolios", 0)))
            st.caption(
                f"Evren: {d['panel_shape'][1]}/575 hisse · OOS: {d['oos_period'][0]}..{d['oos_period'][1]} · "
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
                    f"Veri kesimi: {dl.get('data_as_of')} · Beklenen seans: {dl.get('expected_session')} · "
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
            c3.metric("Günlük Tarama", f"%{cov.get('daily_scan_coverage', {}).get('coverage_pct', 0):.2f}")
            c4.metric("Tarihsel / Model Kapsam", f"%{cov.get('historical_research_coverage', {}).get('historical_coverage_pct', 0):.2f}")
            st.caption(f"Eğitim Penceresi: {d.get('window_mode')} · Embargo: {d.get('embargo_sessions')} seans · Top-K: {d.get('canonical_top_k')}")
            rows = []
            for mname in ("ENSEMBLE_V93", "IC_WEIGHTED", "CURRENT_V89", "RIDGE_H10", "LGBM_RANKER_H10"):
                mp = d.get("model_predictions_live", {}).get(mname)
                if not mp:
                    continue
                cstr = ", ".join(f"{c['symbol']} ({c['score']:.4f})" for c in mp.get("top_candidates", [])[:5])
                rows.append({"Model": mname, "Eğitim Bitiş": mp.get("train_end_day", "—"), "İlk 5 (Top-K=5)": cstr})
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    except Exception as exc:
        st.warning(f"V9.4.1 panel hatası: {exc}")


def render_execution_research():
    st.subheader("V9.8.2 · İşlem simülasyonu")
    path = ROOT / "v982_recomputed_vs_v981.csv"
    if not path.is_file():
        st.info("Doğrulanmış simülasyon tablosu bulunamadı.")
        return
    frame = pd.read_csv(path)
    if frame.empty or not {"start", "end", "max_daily_diff_tl"}.issubset(frame):
        st.warning("Eski simülasyon çıktısı gösterilmiyor.")
        return
    st.caption(f"{frame.start.iloc[0]} → {frame.end.iloc[0]} · Tekrar kullanılan tarihsel dönem · "
               "100.000 TL başlangıç · Gidiş dönüş 25 baz puan")
    st.info("Bu sonuçlar geçmiş simülasyona aittir. PPF getirisi varsayımsaldır. "
            "Açık fon payları itfa öncesi değerlenir. Canlı radar sıralaması değişmedi.")
    cols = {"strategy":"Strateji", "v982_ret_pct":"Getiri (%)", "v982_mdd_pct":"Maks. düşüş (%)",
            "v982_sharpe_ppf":"Sharpe (PPF)", "blocked_sells":"Engellenen satış", "n_orders":"İşlem"}
    st.dataframe(frame[list(cols)].rename(columns=cols), hide_index=True, width="stretch")
    with st.expander("Veri kapsamı ve hesap kontrolü"):
        st.write("18 Aralık araştırma verisinde 575 hissenin 27’si mevcut. "
                 "Bu seans son değerlemeye alınmadı. Günlük radar ayrı veri akışını kullanır.")
        st.caption(f"Bağımsız defterle en büyük günlük fark {frame.max_daily_diff_tl.max():.3g} TL. "
                   "Kurumsal işlem düzeltmeleri ve gerçekleşebilir fiyatlar bağımsız olarak doğrulanmadı.")
        st.download_button("Simülasyon verilerini indir", path.read_bytes(), path.name, key="ledger982")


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
            c4.metric("Holdout Getiri", f"{(ho.get('strategy_metrics', {}).get('compounded_return') or 0)*100:+.1f}%")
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

def main():
    expected = completed_session(now)
    health, latest = read("health.json"), read("latest.json")
    page = header(expected, health, latest)
    if page == "Genel Bakış":
        render_overview(expected, health, read("history.json"), latest)
    elif page == "Hisse Radar":
        render_radar_section(expected, health, read("history.json"), read("archive.json"))
    elif page == "Araştırma":
        render_research_section(expected)
    elif page == "Portföyler":
        render_portfolios_section()
    else:
        render_system_section(health, expected)
    st.divider()
    st.caption(f"XTONY {UI_VERSION} · Gecikmeli, resmî olmayan verilerle araştırma amaçlıdır. "
               "Yatırım tavsiyesi içermez. Gerçek emir göndermez.")


if __name__ == "__main__":
    main()
