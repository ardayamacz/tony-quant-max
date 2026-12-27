import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import streamlit as st

from market_rules import completed_session, intraday_open
from ui_kit_v982 import inject_theme, render_kpi_strip
from ui_kit_xtony import number, pct, short_date
from ui_release import ready

st.set_page_config(page_title="XTONY · Borsa İstanbul", layout="wide")
UI_VERSION = "9.9.0"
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
def cached_json(path, modified, size, base_only=False):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if base_only:
        return {"accounts":{"BASE":data.get("accounts", {}).get("BASE", {})}}
    return data


def read(name, *, base_only=False):
    p = ROOT / name
    try:
        stat = p.stat()
        return cached_json(str(p), stat.st_mtime_ns, stat.st_size, base_only)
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
    import pandas as pd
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
    import pandas as pd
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
    import pandas as pd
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
            if not archived:
                from learning_view import candidate
                candidate(read, r, item)
            score_breakdown_view(item, r)
    elif topic == topics[1]:
        from intel_view_xtony import view
        view(item, r["session"], archived=archived)
    elif topic == topics[2]:
        import chart_xtony
        if getattr(chart_xtony,'UI_VERSION',None)!=UI_VERSION:
            from importlib import reload
            reload(chart_xtony)
        try:
            with st.spinner("Teknik grafik yükleniyor…"):
                chart_xtony.chart_view(item, r["session"], intraday=intraday, archive=archived)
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
    def home_data(name):
        return read(name, base_only=name == "league.json")
    frame, done = dashboard(expected, health, history, latest, home_data)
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
    import pandas as pd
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
    import pandas as pd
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
              "Deney laboratuvarı", "Veri ve istatistik", "Haftalık çalışma", "Seçim deneyleri", "Karar denetimi", "Öğrenme ve rejim", "Sürüm arşivi"]
    topic = st.selectbox("Araştırma konusu", topics, key="qh_research")
    if topic == topics[0]:
        show_selection_study()
    elif topic == topics[1]:
        render_execution_research()
    elif topic == "Öğrenme ve rejim":
        from learning_view import show
        show(read, ROOT, expected)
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
        from release_archive import show
        show(read)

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


def render_execution_research():
    import pandas as pd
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
