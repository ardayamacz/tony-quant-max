import json
import logging
from datetime import datetime, timedelta
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

import streamlit as st
from table_view import dataframe, local_dates

from market_rules import completed_session, intraday_open, prior_session
from ui_kit_v982 import inject_theme, render_kpi_strip
from ui_kit_xtony import number, pct, short_date
from ui_release import ready

st.set_page_config(page_title="XTONY · Borsa İstanbul", layout="wide")
UI_VERSION = "9.12.3"
if not ready(UI_VERSION):
    st.warning("Ekran güncellemesi sürüyor. Bileşenler eşleşince sayfayı yenileyin.")
    st.stop()

# Bind the current functions only after the version check on long-lived workers.
from terminal_home import (candidate_brief, dashboard, header, period_details, period_picker, period_report,
                           pending_close, portfolio_summary, stock_grid, verified_report, watch_grid)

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
        stamp = datetime.fromisoformat(value).astimezone(TZ)
        return short_date(stamp.date()) + stamp.strftime(" %H:%M")
    except (ValueError, TypeError):
        return "—"


def current_intraday(r, clock):
    if not isinstance(r, dict) or not intraday_open(clock):
        return False
    try:
        bar = datetime.fromisoformat(r.get("bar_end"))
        age = (clock - bar).total_seconds()
    except (ValueError, TypeError):
        return False
    return (r.get("status") in ("CANDIDATES", "NO_QUALIFYING_CANDIDATES")
            and r.get("session") == clock.date().isoformat()
            and r.get("prior_session") == prior_session(clock.date())
            and bar.astimezone(TZ).date() == clock.date() and 0 <= age <= 2700)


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
        f"Önceki listeye göre değişim · Yeni ({len(entered)}) {', '.join(entered) if entered else 'Yok'} · "
        f"Korunan ({len(retained)}) {', '.join(retained) if retained else 'Yok'} · "
        f"Çıkan ({len(exited)}) {', '.join(exited[:8]) if exited else 'Yok'}"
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
    st.markdown("**Puanın beş bileşeni**")
    dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Puan, aynı gün kriterleri geçen hisselerin ağırlıklı yüzdelik sırasıdır.")


def measurements(rows):
    import pandas as pd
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

    dataframe(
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
    dataframe(pd.DataFrame([{"Gösterge": k, "Değer": v} for k, v in d["metrics"].items()]), hide_index=True, width="stretch")
    for label, periods in d["tables"].items():
        with st.expander(label):
            data = pd.DataFrame({p["period"]: p["values"] for p in periods})
            dataframe(data, width="stretch")
    st.subheader("Son haberler")
    if not d["news"]:
        st.info("İkincil sağlayıcıdan haber alınamadı.")
    for n in d["news"]:
        st.text(n["title"])
        st.caption(f"{n.get('publisher') or 'Kaynak belirtilmemiş'} · {local_dates(str(n.get('published') or 'Tarih belirtilmemiş'))}")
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
    focus = rows if intraday else rows[:5]
    if not intraday:
        st.html(watch_grid(focus, archived_day=r.get("session") if archived else None))
    choices = {x["symbol"]: x for x in focus}
    topics = ["Seçim gerekçesi", "Teknik görünüm", "Grafik ve göstergeler", "Diğer zaman aralıkları"]
    if not archived:
        if not intraday:
            topics.extend(["Sektör ve piyasa", "Deneysel puanlar"])
        topics.append("Şirket ve haberler")
    for key, options in (("qh_stock", choices), ("qh_topic", topics)):
        if key in st.session_state and st.session_state[key] not in options:
            del st.session_state[key]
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
        st.caption("Deneysel kalite puanı ana sıralamayı değiştirmez.")
        study_view.detail(item, r, quality, read("league_summary.json"))
    elif topic == "Şirket ve haberler":
        company_view(chosen)
    warnings = {row["symbol"] for row in r.get("latest", []) if row["alert"] != "CHECK_OPEN"}
    if intraday:
        st.html(stock_grid(rows, intraday=True, warnings=warnings))
    with st.expander("Detaylar ve CSV"):
        if not intraday:
            st.caption("Tüm adaylar · Puanlar sıralama içindir. Getiri olasılığı göstermez.")
            st.html(stock_grid(rows, warnings=warnings))
        measurements(rows)
        if not intraday and topic == topics[0]:
            if not archived:
                from learning_view import candidate
                candidate(read, r, item)
            score_breakdown_view(item, r)
        if not archived:
            if not intraday:
                delta_summary(rows, r.get("session", ""), history_data or {}, archive_data or {})
            show_rules(r)


def show_rules(report):
    st.markdown("**Seçim kuralları ve veri sınırları**")
    st.json(report.get("rules", {}))
    for note in report.get("limitations", []):
        st.caption(note)


def render_radar_section(expected, health, history, archive):
    import pandas as pd
    views = ["Kapanış Radarı", "Seans İçi Fırsat", "Öneri Arşivi", "Seçim günlüğü"]
    labels = dict(zip(views, ["Kapanış listesi", "Seans içi · gecikmeli", "Geçmiş listeler", "İşlem günlüğü"]))
    active = st.selectbox("Görünüm", views, key="v982_radar", format_func=labels.get)
    if active == views[3]:
        from radar_review_view import render
        render(history, archive, read)
        return
    if active == views[0]:
        period = period_picker()
        if period != "Günlük":
            book = period_report(period, ROOT, now)
            if book:
                period_details(book, now)
            return
        r = read("latest.json")
        if r.get("session") != expected or r.get("status") not in ("CANDIDATES", "NO_QUALIFYING_CANDIDATES"):
            pending_close(expected, ROOT, read)
            return
        fresh = health.get("fresh") if verified_report(health, r, expected) else r.get("fresh_equities")
        st.caption(f"{short_date(expected)} · BIST 100 {pct(r.get('market_return'))} · "
                   f"{fresh}/{r.get('requested')} hisse güncel · {len(r.get('candidates', []))} aday")
        candidate_view(r, intraday=False, history_data=history, archive_data=archive)
        if not r.get("candidates"):
            with st.expander("Seçim kuralları ve veri sınırları"):
                show_rules(r)
    elif active == views[1]:
        r = read("intraday.json")
        if not r:
            st.info("Seans içi radar raporu henüz yok.")
        else:
            end = r.get("bar_end")
            valid = current_intraday(r, now)
            st.caption(f"Son 15 dakikalık dönem · {local_time(end)} · Ön filtreden geçen {r.get('prefiltered', 0)} hisse · Gecikmeli tarama")
            if not valid:
                st.warning("Güncel seans içi veri yok veya seans kapalı.")
            else:
                reference = r.get("recovered_reference") or {}
                if reference.get("recovery") == "INTRADAY_ONLY" and reference.get("session") == r.get("prior_session"):
                    st.caption(f"{short_date(reference['session'])} kapanışında {reference.get('matched')}/{reference.get('requested')} "
                               "hisse BIST bülteniyle eşleşti. Bu kontrol günlük karar kaydı oluşturmaz.")
                candidate_view(r, intraday=True, history_data=history, archive_data=archive)
            events = read("intraday_events.json").get("events", [])
            current = [e for e in events if e.get("session") == now.date().isoformat()]
            if current:
                with st.expander("Bugünün ilk radar girişleri (tarihsel kayıt)"):
                    dataframe(pd.DataFrame(current), hide_index=True, width="stretch")
            if not valid or not r.get("candidates"):
                with st.expander("Seçim kuralları ve veri sınırları"):
                    show_rules(r)
    else:
        st.subheader("Geçmiş öneriler")
        actual = dict(archive.get("actual", {}))
        replay = dict(archive.get("replay", {}))
        for rec in history.get("baskets", []):
            actual.setdefault(rec["session"], {"session": rec["session"], "generated_utc": rec.get("generated_utc"), "regime": rec.get("regime"), "candidates": rec.get("evidence") or [{"symbol": s} for s in rec["symbols"]], "origin": "FROZEN_COHORT", "status": "CANDIDATES"})
        days = st.selectbox("Arşiv aralığı", [7, 14, 30, 90], index=0, format_func=lambda n: f"Bugün ve önceki {n} gün")
        dates = [(now.date() - timedelta(days=i)).isoformat() for i in range(days + 1)]
        # Only the historical picker may join the separate, fixed reconstructions.
        import replay_xtony
        recovered = set()
        for d in dates:
            path = replay_xtony.book_path(ROOT, d)
            if d in actual or d > expected or not path.is_file():
                continue
            try:
                replay[d] = replay_xtony.latest(ROOT, d)
                recovered.add(d)
            except (OSError, EOFError, ValueError, KeyError, TypeError, IndexError):
                replay.pop(d, None)
                st.warning(f"{short_date(d)} simülasyonunun bütünlüğü teyit edilemedi.")
        def arch_label(dt_val):
            if dt_val in actual:
                return short_date(dt_val) + " · Gerçek radar kaydı"
            if dt_val in replay:
                return short_date(dt_val) + " · Geçmiş simülasyon"
            return short_date(dt_val) + " · Kayıt yok"
        default = next((i for i, d in enumerate(dates) if d in actual or d in recovered), 0)
        dt = st.selectbox("Tarih seç", dates, index=default, format_func=arch_label)
        with st.expander("Arşiv takvimi"):
            dataframe([{"Tarih": d, "Durum": arch_label(d).split(" · ",1)[1],
                           "Aday":len((actual.get(d) or replay.get(d) or {}).get("candidates", []))
                           if d in actual or d in replay else None} for d in dates],
                         hide_index=True, width="stretch")
        record = actual.get(dt) or replay.get(dt)
        if not record:
            st.info("Bu tarihe ait kayıt yok. İşlem yapılmayan gün veya veri eksikliği olabilir.")
        else:
            if dt in actual:
                st.success("Gerçek, tarihli XTONY radar kaydı. Liste sonradan geçmişe dönük değiştirilmez.")
            elif dt in recovered:
                st.warning("Geçmiş simülasyon · O gün yayımlanmış bir liste bulunmuyor. Bu sıralama ileri testin ve başarı oranının dışında.")
                st.caption(f"Son fiyat tarihi {short_date(dt)} · {record['fresh_equities']}/{record['requested']} hisse "
                           f"BIST bülteniyle eşleşti · {record['eligible_count']} aday · BIST 100 {pct(record['market_return'])}")
                st.caption("Tablodaki değişim, seçim gününün kapanış hareketidir. Geçmiş fiyatlarda sonradan düzeltme yapılmış olabilir.")
            else:
                st.warning("Geçmiş simülasyon bugünkü evren ve revize edilmiş fiyatları kullanır. Başarı hesabına girmez.")
            if dt not in recovered:
                st.caption(f"Seans · {short_date(dt)} · Kayıt {local_time(record.get('generated_utc'))} TSİ · BIST 100 {pct(record.get('market_return'))}")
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
                dataframe(pd.DataFrame(h_rows), hide_index=True, width="stretch")


def show_selection_study():
    from radar_review import measured_baskets, paired_monitor
    from radar_review_view import fraction, pp, show_study
    history = read("history.json")
    observed = [(b["symbols"], ret, h["benchmark"]) for b,h,ret in measured_baskets(history)]
    st.subheader("Seçimler işe yarıyor mu?")
    st.caption("Başarı için net getiri pozitif olmalı ve aynı dönemde BIST 100’ü geçmeli. Her seçim günü ayrı sayılır.")
    if observed:
        stats = []
        for k, label in [(None, "Tüm liste"), (3, "İlk üç"), (1, "İlk sıra")]:
            picks = [(ret[sym], bm) for names, ret, bm in observed for sym in names[:k]]
            ok = sum(r > max(0, bm) for r,bm in picks)
            stats.append({"Liste":label, "Başarılı":f"{ok}/{len(picks)}", "Oran":fraction(ok/len(picks)),
                          "Net pozitif": sum(r>0 for r,_ in picks), "Endeks üstü":sum(r>bm for r,bm in picks)})
        dataframe(stats, width="stretch", hide_index=True)
        st.caption(f"{len(observed)} tamamlanmış seans · {sum(bm < 0 for _,_,bm in observed)} düşüş günü · "
                   "Sonraki açılıştan kapanışa, toplam %0,20 işlem maliyetiyle. Bekleyenler hesaba girmez.")
    else:
        st.caption("İlk sonuç bekleniyor.")
    pairs, skipped = paired_monitor(history, read)
    down = [r for r in pairs if r["market"] < 0]
    changed = sum(not r["same_names"] for r in pairs)
    st.subheader("Savunmacı sıralama testi")
    st.caption("Savunmacı sıralamada düşüş dayanıklılığı ve risk öne çıkar. İki listenin ilk üçü eşit ağırlıkla karşılaştırılır.")
    st.write(f"Ortak seans {len(pairs)} · Farklı seçim {changed}")
    st.progress(min(1.0,len(pairs)/60), text=f"Ortak seans · {len(pairs)} / 60")
    st.progress(min(1.0,len(down)/20), text=f"Düşüş seansı · {len(down)} / 20")
    st.caption("Eşikler ilk inceleme içindir. Model değişimi ek kanıt gerektirir."
               + (f" Eşleştirilemeyen {skipped} seans var." if skipped else ""))
    evidence = read("radar_evidence.json")
    if evidence:
        st.subheader("Geçmişteki karşılaştırma")
        st.caption("Geçmiş simülasyon ayrı izlenir. Farklar aynı gün ana listenin ilk üçüne göredir.")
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
            dataframe(checks, width="stretch", hide_index=True)
        show_study(evidence)


def render_research_section(expected):
    topics = ["Hisse seçimi", "İşlem simülasyonu", "Puan ve faktörler", "Gösterge kombinasyonları",
              "Deney laboratuvarı", "Veri ve istatistik", "Haftalık çalışma", "Seçim deneyleri", "Karar denetimi", "Öğrenme ve rejim", "Sürüm arşivi"]
    topic = st.selectbox("Araştırma konusu", topics, key="qh_research",
                         help="Günlük ilk beşin performansı Sonuçlar bölümünde. Bu bölüm geçmiş testler ve ayrıntılı incelemeler içindir.")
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

def render_portfolios_section(expected):
    from decision_watch_view import verified, account_card, benchmark_gap
    watch = verified(read, expected)
    from first_five import show
    show(ROOT, read, expected)
    st.divider()
    page = st.selectbox("Sanal hesap", ["Ana hesap", "Strateji ligi", "Deneysel hesap"], key="qh_folio")
    if page == "Ana hesap":
        st.html('<div class="qh">' + account_card(watch, benchmark_gap(read, watch)) + '</div>')
        st.caption("Hesap kontrolü için Diğer → Araştırma ve geçmiş testler → Karar denetimi.")
        portfolio_summary(read("league.json"), read("history.json"), expected)
    elif page == "Strateji ligi":
        from league_view_xtony import view as league_view
        league_view(read("league.json"))
    else:
        from lab_view_xtony import paper_view
        paper_view(read("paper_experimental.json"))


def system_warnings(health):
    """Use short descriptions here. Keep technical messages in the audit details."""
    from study_view import warning_label
    messages = []
    for raw in health.get("warnings", []):
        label = warning_label(raw)
        if raw in ("shadow_error.json", "score_research_error.json", "feedback_error.json"):
            continue
        if " bloke portföy | " in raw and "EXIT_UNVERIFIED" in raw:
            import re
            tickers = sorted(set(re.findall(r"EXIT_UNVERIFIED ([A-Z0-9]+)\.IS", raw)))
            if tickers and all(v.startswith("EXIT_UNVERIFIED ") for v in raw.split(" | ")[1:]):
                label = f'{", ".join(tickers)} çıkışları teyit edilemedi. {len(health.get("blocked", []))} sanal portföy bekliyor.'
        elif raw.startswith("KAYIT YOK | ") and raw.endswith(" decision") and "," not in raw:
            label = short_date(raw.split(" | ")[1].split()[0]) + " kararı eksik. İleri teste katılmadı."
        elif raw == "Five-session paper reconciliation incomplete":
            label = "Beş seanslık hesap tamamlanmadı. Net getiri bekliyor."
        elif raw.startswith("Sürekli tarihli TLREF KAYIT YOK"):
            label = "Aynı dönem için TLREF karşılaştırması eksik."
        elif " pay KAYIT YOK | " in raw and health.get("unavailable"):
            continue
        if label not in messages:
            messages.append(label)
    return messages


def render_system_section(health, expected):
    st.subheader("Veri kontrolleri")
    from selection_watch_view import checks
    if health.get("as_of") != expected:
        st.warning(f"{short_date(expected)} kapanışına ait kontroller henüz tamamlanmadı.")
    for file, label in (("shadow_error.json", "Araştırma seçimi"), ("score_research_error.json", "Puan kontrolü"),
                        ("feedback_error.json", "Tahmin ve sonuç kaydı")):
        err = read(file)
        if err and err.get("session") == expected:
            st.warning(f"{label} tamamlanamadı. Bu bölümdeki sonuçlar güncel olmayabilir.")
    if not health:
        st.info("health.json henüz oluşturulmadı.")
    else:
        cov_pct = (health.get("fresh", 0) / max(health.get("requested", 1), 1)) * 100.0
        render_kpi_strip([
            {"label": "Denetlenen seans", "value": short_date(health.get("as_of")),
             "sub": "" if health.get("as_of") == expected else f"Beklenen · {short_date(expected)}"},
            {"label": "Veri kapsamı", "value": "%" + number(cov_pct, 1), "sub": f"{health.get('fresh', 0)}/{health.get('requested', 0)} hisse"},
            {"label": "Eksik sembol", "value": str(len(health.get("unavailable", []))), "sub": "Güncel fiyat yok"},
        ])
        if cov_pct < 90.0:
            st.warning("Veri kapsamı %90’ın altında. Parametre güncellemesi beklemeli.")
        if health.get("unavailable"):
            tags = "".join(f"<span>{escape(symbol.removesuffix('.IS'))}</span>"
                           for symbol in health["unavailable"])
            st.html(f'<div class="qh qh-tags" aria-label="Eksik semboller">{tags}</div>')
        labels = system_warnings(health)
        if labels:
            warnings = "".join(f"<li>{escape(msg)}</li>" for msg in labels)
            st.html(f'<ul class="qh qh-warnings">{warnings}</ul>')
        ref = health.get("reference", {})
        if ref.get("matched") is not None and ref.get("mismatched") is not None:
            st.caption(f"İlk kontrol · Tüm piyasa · {ref['matched']} harici kapanış eşleşmesi · "
                       f"{ref['mismatched']} uyuşmazlık")
        else:
            st.caption("İlk kontrolün harici kapanış sayıları eksik.")
        audit = health.get("recheck")
        if audit:
            st.caption(f"İkinci kontrol · {audit['fresh']}/{health['requested']} güncel hisse · "
                       f"{audit['matches']} harici fiyat eşleşmesi")
        latest = read("latest.json")
        if latest:
            st.caption("Son radar raporu · " + local_time(latest.get("generated_utc")) + " TSİ")
            if health.get("as_of") and health["as_of"] <= expected:
                from first_five import show_closes
                show_closes(ROOT, latest, health, local_time)
    with st.expander("Araştırma verisinin teknik kontrolleri"):
        if health.get("warnings"):
            st.text("\n".join(health["warnings"]))
        checks((read("shadow_monitor.json") or read("selection_preview.json")).get("signal"))
    usage = read("usage.json")
    if usage:
        with st.expander("Otomatik görevlerin kaynak kullanımı"):
            daily = {local_dates(k): v for k, v in usage.get("daily_utc", {}).items()}
            st.json({**usage, "daily_utc": daily})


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
    st.caption(f"{short_date(frame.start.iloc[0])} → {short_date(frame.end.iloc[0])} · Tarihsel dönem · "
               "100.000 TL başlangıç · Gidiş dönüş 25 baz puan")
    st.info("Bu sonuçlar geçmiş simülasyona aittir. PPF getirisi varsayımsaldır. "
            "Açık fon payları itfa öncesi değerlenir. Canlı radar sıralaması değişmedi.")
    cols = {"strategy":"Strateji", "v982_ret_pct":"Getiri (%)", "v982_mdd_pct":"Maks. düşüş (%)",
            "v982_sharpe_ppf":"Sharpe (PPF)", "blocked_sells":"Engellenen satış", "n_orders":"İşlem"}
    dataframe(frame[list(cols)].rename(columns=cols), hide_index=True, width="stretch")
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
        if intraday_open(now):
            radar = read("intraday.json")
            if current_intraday(radar, now):
                st.caption(f"Seans içi · {local_time(radar['bar_end'])} · {len(radar.get('candidates') or [])} aday "
                           "· Gecikmeli liste için Hisseler → Seans içi")
        dashboard(expected, health, latest, read, root=ROOT, now=now)
        return
    elif page == "Hisse Radar":
        render_radar_section(expected, health, read("history.json"), read("archive.json"))
    elif page == "Araştırma":
        with st.container(key="xt_research"):
            render_research_section(expected)
    elif page == "Portföyler":
        with st.container(key="xt_portfolios"):
            render_portfolios_section(expected)
    else:
        render_system_section(health, expected)
    st.caption(f"XTONY {UI_VERSION} · Gecikmeli veri · Sanal işlemler · Yatırım tavsiyesi değildir.")


if __name__ == "__main__":
    main()
