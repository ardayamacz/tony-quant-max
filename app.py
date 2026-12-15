import json
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
from pathlib import Path
import pandas as pd
import streamlit as st
from chart_xtony import chart_view
from indicators_xtony import GROUPS
from lab_view_xtony import lab_view,paper_view
from league_view_xtony import view as league_view
from discovery_view_xtony import view as discovery_view
from score_view_xtony import view as score_view
from intel_view_xtony import view as diagnostics_view,intelligence_view
from timeframe_xtony import view as timeframe_view

st.set_page_config(page_title="XTONY | Market Intelligence",layout="wide",page_icon="📈")
ROOT=Path(__file__).resolve().parent/"output"/"xtony"
TZ=ZoneInfo("Europe/Istanbul")
now=datetime.now(TZ)
def read(name):
    p=ROOT/name
    try:return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except (ValueError,OSError):return {}
def pct(v):return f"{v*100:+.2f}%" if isinstance(v,(float,int)) else "—"
def local_time(value):
    try:return datetime.fromisoformat(value).astimezone(TZ).strftime("%d.%m.%Y %H:%M")
    except (ValueError,TypeError):return "—"
def table(rows):
    if not rows:st.info("Bu kayıtta aday hisse yok.");return
    f=pd.DataFrame(rows)
    labels={"symbol":"Hisse","score":"Puan","quality_score":"Yeni kalite puanı (deneysel)","daily_return":"Günlük %","daily_excess":"BIST farkı (yp)","relative_20":"20g göreli (yp)","down_hit_rate":"Düşüşte pozitif %","median_turnover_try":"Medyan ciro (mn TL)","volume_ratio":"Hacim x","close_try":"Kapanış TL","price":"Gecikmeli fiyat TL","new_today":"Yeni giriş"}
    for k in ["daily_return","daily_excess","relative_20","down_hit_rate"]:
        if k in f:f[k]=(f[k]*100).round(2)
    if "median_turnover_try" in f:f["median_turnover_try"]=(f["median_turnover_try"]/1e6).round(1)
    if "volume_ratio" in f:f["volume_ratio"]=f["volume_ratio"].round(2)
    labels={k:v for k,v in labels.items() if k in f.columns}
    view=f[list(labels)].rename(columns=labels)
    st.dataframe(view,hide_index=True,use_container_width=True,column_config={"Puan":st.column_config.ProgressColumn("XTONY puanı",min_value=0,max_value=100,format="%.1f")})
    st.download_button("Aday listesi CSV",view.to_csv(index=False).encode("utf-8"),"xtony_candidates.csv",key="download-candidates")

@st.cache_data(ttl=1800,show_spinner=False)
def company(symbol):
    from company_xtony import fetch
    return fetch(symbol)

def company_view(symbol):
    st.subheader("Şirket · bilanço · haber")
    st.link_button("KAP resmi bildirimleri ve finansal raporlar","https://kap.org.tr/tr/bildirim-sorgu")
    with st.expander("KAP başlık sınıflandırma (elle girilen resmi bildirim)"):
        from kap_xtony import classify
        title=st.text_input("Bildirim başlığı",key="kap-"+symbol)
        if title:
            st.write("Olası bildirim konusu: "+", ".join(classify(title)))
            st.caption("Yalnızca başlık sınıflandırması; metin ve resmi kaynak teyidi gerekir. Fiyat etkisi tahmin edilmez.")
    st.caption("KAP'tan şirket kodunu arat. Aşağıdaki ikincil veriler resmi KAP akışı değildir.")
    if not st.toggle("Şirket finansal verilerini ve haberlerini yükle",key="company-"+symbol):return
    with st.spinner("İkincil kaynak sorgulanıyor..."):d=company(symbol)
    st.caption(f"Kaynak: {d['source']} · Alınma: {local_time(d['fetched_utc'])} · Finansal para birimi: {d.get('currency') or 'Belirtilmemiş'}")
    st.dataframe(pd.DataFrame([{"Gösterge":k,"Değer":v} for k,v in d["metrics"].items()]),hide_index=True,use_container_width=True)
    for label,periods in d["tables"].items():
        with st.expander(label):
            data=pd.DataFrame({p["period"]:p["values"] for p in periods})
            st.dataframe(data,use_container_width=True)
    st.subheader("Son haberler")
    if not d["news"]:st.info("İkincil sağlayıcıdan haber alınamadı.")
    for n in d["news"]:
        st.text(n["title"])
        st.caption(f"{n.get('publisher') or 'Kaynak belirtilmemiş'} · {n.get('published') or 'Tarih belirtilmemiş'}")
        st.link_button("Haberi aç",n["url"])
    if d["errors"]:
        with st.expander("Eksik veri / kaynak hatası"):st.write(d["errors"])
    st.caption(" ".join(d["limitations"]))

def candidate_view(r,intraday=False,archived=False):
    rows=r.get("candidates",[])
    if not archived and not intraday:
        quality=read("score_research.json")
        if quality.get("session")==r.get("session"):
            scores=quality.get("quality_by_symbol",{})
            rows=[dict(x,quality_score=scores.get(x["symbol"])) for x in rows]
            st.caption("Yeni kalite puanı sabit 0–100 ölçeğinde deneysel ölçümdür. Orijinal XTONY sıralaması değiştirilmedi.")
    if not rows:st.info("Bu seans için kriterleri geçen kayıt yok.");return
    table(rows)
    choices={x["symbol"]:x for x in rows}
    chosen=st.selectbox("Aday incele",list(choices))
    item=choices[chosen]
    if item.get("reasons"):st.caption("Seçim gerekçeleri: "+" · ".join(item["reasons"]))
    else:st.caption("Seçim ölçütleri: pozitif günlük getiri, göreli güç, düşüş seansı dayanıklılığı ve likidite.")
    diagnostics_view(item,r["session"],archived=archived)
    if st.toggle(f"Teknik grafik ve {sum(len(x) for x in GROUPS.values())} gösterge",value=not archived):
        try:
            chart_view(item,r["session"],intraday=intraday,archive=archived)
        except Exception:
            import logging
            logging.exception("XTONY technical chart failed")
            st.warning("Teknik grafik şu anda yüklenemedi. Aday listesi ve diğer terminal bölümleri kullanılabilir.")
    with st.expander("Ek grafik periyotları"):
        timeframe_view(item,r["session"],archived=archived)
    if not archived:
        if not intraday:intelligence_view(read("intelligence.json"),r["session"],chosen)
        company_view(chosen)

st.markdown("""<style>
.block-container {padding-top:2rem;padding-bottom:2rem;max-width:1550px;}
@media(max-width:768px){.block-container{padding-left:1rem;padding-right:1rem;padding-top:1.5rem;} [data-testid="stMetricValue"]{font-size:1.3rem;} [data-testid="stHorizontalBlock"]{flex-wrap:wrap;}}
</style>""",unsafe_allow_html=True)
st.markdown("### XTONY  /  MARKET INTELLIGENCE")
st.caption("Piyasanın düşüşünde de pozitif getiri arayan kişisel araştırma terminali")
st.caption("Resmî olmayan fiyat verisi · Araştırma adayları · Gerçek zamanlı emir veya onaylı alım önerisi değil.")
page=st.radio("Terminal",["Kapanış radarı","Seans içi fırsat","Öneri arşivi","XTONY endeksi & başarı","Deney laboratuvarı","Sanal portföy","Strateji ligi","Kombinasyon keşfi","Puan optimizasyonu"],horizontal=True,label_visibility="collapsed")
history=read("history.json")
archive=read("archive.json")
if page in ("Kapanış radarı","Seans içi fırsat"):
    intra=page.startswith("Seans")
    r=read("intraday.json" if intra else "latest.json")
    if not r:st.info("Bu radar için henüz rapor yok.");st.stop()
    expected=(pd.Timestamp(now.date())-pd.offsets.BDay(1)).strftime("%Y-%m-%d")
    if now.weekday()<5 and (now.hour,now.minute)>=(19,15):expected=now.date().isoformat()
    a,b,c,d=st.columns(4)
    a.metric("BIST 100",pct(r.get("market_return")))
    b.metric("Verisi alınan",f"{r.get('fresh_equities',0)}/{r.get('prefiltered' if intra else 'requested',0)}")
    c.metric("Kriteri geçen",r.get("eligible_count",0));d.metric("Radar adayları",len(r.get("candidates",[])))
    st.caption(f"Seans: {r.get('session')} · Rapor: {local_time(r.get('generated_utc'))} TSİ")
    valid=r.get("status") in ("CANDIDATES","NO_QUALIFYING_CANDIDATES")
    if intra:
        end=r.get("bar_end")
        try:age=(now-datetime.fromisoformat(end)).total_seconds()
        except (ValueError,TypeError):age=1e9
        valid=valid and r.get("session")==now.date().isoformat() and 10<=now.hour<18 and 0<=age<=2700
        st.caption(f"15 dk tamamlanmış bar: {local_time(end)} · Ön filtreli evren: {r.get('prefiltered',0)} · Saatlik, gecikmeli tarama")
    else:valid=valid and r.get("session")==expected
    if not valid:st.warning("Güncel veri yok veya rapor eski. Tarihli kayıtlar için Öneri arşivini aç.")
    else:
        if r.get("regime")=="DOWN":st.success("Negatif piyasada pozitif ve göreli güçlü hisseler.")
        else:st.info("Piyasa negatif değil; önceki düşüş seanslarında dayanıklılık gösteren hisseler.")
        candidate_view(r,intraday=intra)
    if intra:
        events=read("intraday_events.json").get("events",[])
        current=[e for e in events if e.get("session")==now.date().isoformat()]
        if current:
            with st.expander("Bugünün ilk radar girişleri (tarihsel kayıt)"):st.dataframe(pd.DataFrame(current),hide_index=True,use_container_width=True)
    with st.expander("Seçim kuralları ve veri sınırları"):
        st.json(r.get("rules",{}));st.write(r.get("limitations",[]));st.caption("Puan adaylar arası göreli sıralamadır, başarı olasılığı değildir.")
elif page=="Öneri arşivi":
    st.subheader("Geçmiş öneriler")
    actual=archive.get("actual",{});replay=archive.get("replay",{})
    # Also show original frozen cohort if archive generation has not run.
    for rec in history.get("baskets",[]):
        actual.setdefault(rec["session"],{"session":rec["session"],"generated_utc":rec.get("generated_utc"),"regime":rec.get("regime"),"candidates":rec.get("evidence") or [{"symbol":s} for s in rec["symbols"]],"origin":"FROZEN_COHORT","status":"CANDIDATES"})
    days=st.selectbox("Arşiv aralığı",[7,14,30,90],index=0,format_func=lambda n:f"Bugün ve önceki {n} gün")
    dates=[(now.date()-timedelta(days=i)).isoformat() for i in range(days+1)]
    def label(dt):
        if dt in actual:return dt+" · Gerçek radar kaydı"
        if dt in replay:return dt+" · Geçmiş simülasyon"
        return dt+" · Kayıt yok"
    dt=st.selectbox("Tarih seç",dates,format_func=label)
    st.dataframe(pd.DataFrame([{"Tarih":d,"Durum":("Gerçek kayıt" if d in actual else "Geçmiş simülasyon" if d in replay else "Kayıt yok"),"Aday":len((actual.get(d) or replay.get(d) or {}).get("candidates",[])) if d in actual or d in replay else None} for d in dates]),hide_index=True,use_container_width=True)
    record=actual.get(dt) or replay.get(dt)
    if not record:st.info("Bu tarihe ait kayıt yok. İşlem yapılmayan gün veya veri eksikliği olabilir.")
    else:
        if dt in actual:st.success("Gerçek, tarihli XTONY radar kaydı. Liste sonradan geçmişe dönük değiştirilmez.")
        else:st.warning("GEÇMİŞ SİMÜLASYON — bugünkü hisse evreni ve sonradan revize edilmiş tarihsel verilerle o günün kapanışına kadar hesaplandı. O tarihte yayınlanmış öneri değildir; başarı karnesine girmez.")
        st.caption(f"Seans: {dt} · Kayıt/hesaplama: {local_time(record.get('generated_utc'))} TSİ · BIST 100: {pct(record.get('market_return'))}")
        if record.get("later_selection"):record=record["later_selection"];st.caption("İlk boş rapordan sonra aynı seanstaki ilk gerçek seçim.")
        candidate_view(record,archived=True)
        rec=next((r for r in history.get("baskets",[]) if r["session"]==dt),None)
        if rec:
            st.subheader("Bu seçimin sonraki performansı")
            rows=[]
            for n in ("1","3","5","20"):
                v=rec.get("horizons",{}).get(n,{})
                rows.append({"İşlem günü":n,"Durum":v.get("status","PENDING"),"Sepet":pct(v.get("net_proxy")),"BIST":pct(v.get("benchmark")),"Fark":pct(v.get("excess"))})
            st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
elif page=="Deney laboratuvarı":
    lab_view(read("lab.json"))
elif page=="Sanal portföy":
    paper_view(read("paper_experimental.json"))
elif page=="Strateji ligi":
    league_view(read("league.json"))
elif page=="Kombinasyon keşfi":
    discovery_view(read("discovery_summary.json"))
elif page=="Puan optimizasyonu":
    score_view(read("score_research.json"),read("combo_replay.json"),read("usage.json"))
else:
    st.subheader("XTONY ileriye dönük başarı karnesi")
    p=history.get("performance",{});curve=p.get("curve",[])
    n=p.get("observed_sessions",0)
    a,b,c=st.columns(3);a.metric("Dondurulan sepetler",p.get("cohorts",len(history.get("baskets",[]))));b.metric("Gözlemlenen seans",n);c.metric("Ön değerlendirme hedefi",f"{min(n,60)}/60")
    st.progress(min(n/60,1))
    if curve:st.line_chart(pd.DataFrame(curve).set_index("day")[["XTONY","BIST 100"]])
    else:st.info("İlk ileri seans henüz tamamlanmadı; sahte endeks grafiği çizilmiyor.")
    stats=p.get("stats",{});rows=[]
    for horizon in ("1","3","5","20"):
        s=stats.get(horizon,{})
        rows.append({"Seans":horizon,"Ölçülen":s.get("observed",0),"Bekleyen/eksik":s.get("pending_or_incomplete",len(history.get("baskets",[]))),"Ort. net":pct(s.get("mean_net_proxy")),"Ort. BIST farkı":pct(s.get("mean_excess")),"Pozitif sepet":pct(s.get("positive_basket_fraction"))})
    st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
    down=stats.get("1",{})
    st.metric("BIST düşerken pozitif sepet oranı",pct(down.get("positive_in_down_market_fraction")),help=f"Düşüş gözlemi: {down.get('down_market_observations') or 0}")
    st.caption(p.get("method","Gerçek kayıtlar üzerinden ileri gözlemler henüz oluşturulmadı."))
    st.caption("Endeks yalnızca ölçülebilen ortak seanslarda bileşiklenen varsayımsal seri, resmi BIST endeksi veya yatırım fonu değildir.")
