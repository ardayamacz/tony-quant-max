import json
import logging
from html import escape
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
from pathlib import Path
import pandas as pd
import streamlit as st
from market_rules import completed_session,intraday_open

st.set_page_config(page_title="XTONY | Market Intelligence",layout="wide",page_icon="📈")
ROOT=Path(__file__).resolve().parent/"output"/"xtony"
TZ=ZoneInfo("Europe/Istanbul")
now=datetime.now(TZ)
@st.cache_data(max_entries=20,show_spinner=False)
def cached_json(path,modified,size):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def read(name):
    p=ROOT/name
    try:
        stat=p.stat()
        return cached_json(str(p),stat.st_mtime_ns,stat.st_size)
    except FileNotFoundError:return {}
    except (ValueError,OSError):
        st.warning(f"{name} okunamadı. Bu bölüm için sonuç doğrulanamadı.")
        return {}
def pct(v):return f"{v*100:+.2f}%" if isinstance(v,(float,int)) else "—"
def local_time(value):
    try:return datetime.fromisoformat(value).astimezone(TZ).strftime("%d.%m.%Y %H:%M")
    except (ValueError,TypeError):return "—"
XTONY_WEIGHTS = {
    "daily_excess": ("Günlük BIST farkı", 0.25),
    "relative_20": ("20g göreli güç", 0.25),
    "down_hit_rate": ("Düşüşte pozitif %", 0.25),
    "down_excess": ("Düşüş günü farkı", 0.15),
    "volume_ratio": ("Hacim oranı", 0.10),
}

def live_track_record_strip(history_data):
    perf = history_data.get("performance", {})
    observed = int(perf.get("observed_sessions", 0) or 0)
    cohorts = int(perf.get("cohorts", len(history_data.get("baskets", []))) or 0)
    stats = perf.get("stats", {})
    h1, h5 = stats.get("1", {}), stats.get("5", {})
    if observed <= 0:
        st.caption(f"Canlı karne: {cohorts} sepet donduruldu · İleriye dönük 1–20g gözlemler birikmeye devam ediyor.")
        return
    st.caption(f"Canlı karne ({observed} gözlemlenen seans): 1g ort. BIST farkı {pct(h1.get('mean_excess'))} · 5g ort. BIST farkı {pct(h5.get('mean_excess'))} · Düşüşte pozitif oranı {pct(h1.get('positive_in_down_market_fraction'))}")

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
        baskets = sorted((b for b in history_data.get("baskets", []) if b.get("session", "") < str(current_session)), key=lambda b: b.get("session", ""))
        if baskets:
            prior_syms = [str(s).removesuffix(".IS") for s in baskets[-1].get("symbols", [])]
    if not prior_syms:
        return
    cur_set, prev_set = set(current_syms), set(prior_syms)
    entered = [s for s in current_syms if s not in prev_set]
    retained = [s for s in current_syms if s in prev_set]
    exited = [s for s in prior_syms if s not in cur_set]
    st.caption(f"Önceki seansa göre değişim — Yeni giren ({len(entered)}): {', '.join(entered) if entered else 'Yok'} · Korunan ({len(retained)}): {', '.join(retained) if retained else 'Yok'} · Çıkan ({len(exited)}): {', '.join(exited[:8]) if exited else 'Yok'}")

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
    if not rows:st.info("Bu kayıtta aday hisse yok.");return
    f=pd.DataFrame(rows)
    labels={"symbol":"Hisse","score":"Puan","quality_score":"Yeni kalite puanı (deneysel)","daily_return":"Günlük %","daily_excess":"BIST farkı (yp)","relative_20":"20g göreli (yp)","down_hit_rate":"Düşüşte pozitif %","median_turnover_try":"Medyan ciro (mn TL)","volume_ratio":"Hacim x","close_try":"Kapanış TL","price":"Gecikmeli fiyat TL","new_today":"Yeni giriş"}
    for k in ["daily_return","daily_excess","relative_20","down_hit_rate"]:
        if k in f:f[k]=(f[k]*100).round(2)
    if "median_turnover_try" in f:f["median_turnover_try"]=(f["median_turnover_try"]/1e6).round(1)
    if "volume_ratio" in f:f["volume_ratio"]=f["volume_ratio"].round(2)
    labels={k:v for k,v in labels.items() if k in f.columns}
    view=f[list(labels)].rename(columns=labels)
    def fmt(v, pattern):
        return format(v,pattern) if isinstance(v,(int,float)) and pd.notna(v) else "—"
    items=[]
    for row in rows:
        symbol=escape(str(row.get("symbol","")).removesuffix(".IS"))
        score=fmt(row.get("score"),".1f")
        quality=fmt(row.get("quality_score"),".1f")
        change=row.get("daily_return")
        color="xt-up" if isinstance(change,(int,float)) and change>=0 else "xt-down"
        items.append(f'<div class="xt-stock"><div><strong>{symbol}</strong><small>BIST</small></div><div><small>XTONY</small><strong>{score}</strong></div><div><small>Kalite</small><strong>{quality}</strong></div><div class="{color}"><small>Günlük</small><strong>{pct(change)}</strong></div></div>')
    st.markdown('<div class="xt-list">'+''.join(items)+'</div>',unsafe_allow_html=True)
    with st.expander("Tüm ölçümler ve CSV"):
        st.dataframe(view,hide_index=True,width="stretch",column_config={"Puan":st.column_config.ProgressColumn("XTONY puanı",min_value=0,max_value=100,format="%.1f")})
        st.download_button("CSV indir",view.to_csv(index=False).encode("utf-8"),"xtony_candidates.csv",key="download-candidates")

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
    st.dataframe(pd.DataFrame([{"Gösterge":k,"Değer":v} for k,v in d["metrics"].items()]),hide_index=True,width="stretch")
    for label,periods in d["tables"].items():
        with st.expander(label):
            data=pd.DataFrame({p["period"]:p["values"] for p in periods})
            st.dataframe(data,width="stretch")
    st.subheader("Son haberler")
    if not d["news"]:st.info("İkincil sağlayıcıdan haber alınamadı.")
    for n in d["news"]:
        st.text(n["title"])
        st.caption(f"{n.get('publisher') or 'Kaynak belirtilmemiş'} · {n.get('published') or 'Tarih belirtilmemiş'}")
        st.link_button("Haberi aç",n["url"])
    if d["errors"]:
        with st.expander("Eksik veri / kaynak hatası"):st.write(d["errors"])
    st.caption(" ".join(d["limitations"]))

def candidate_view(r,intraday=False,archived=False,history_data=None,archive_data=None):
    rows=r.get("candidates",[])
    quality={}
    if not archived and not intraday:
        quality=read("score_research.json")
        if quality.get("session")==r.get("session"):
            scores=quality.get("quality_by_symbol",{})
            rows=[dict(x,quality_score=scores.get(x["symbol"])) for x in rows]
            st.caption("Yeni kalite puanı sabit 0–100 ölçeğinde deneysel ölçümdür. Orijinal XTONY sıralaması değiştirilmedi.")
    if not rows:st.info("Bu seans için kriterleri geçen kayıt yok.");return
    if not archived and not intraday:
        delta_summary(rows, r.get('session', ''), history_data or {}, archive_data or {})
    table(rows)
    choices={x["symbol"]:x for x in rows}
    chosen=st.selectbox("Aday incele",list(choices))
    item=choices[chosen]
    if item.get("reasons"):st.caption("Seçim gerekçeleri: "+" · ".join(item["reasons"]))
    else:st.caption("Seçim ölçütleri: pozitif günlük getiri, göreli güç, düşüş seansı dayanıklılığı ve likidite.")
    score_breakdown_view(item)
    if not archived and not intraday:
        import study_view
        study_view.detail(item,r,quality,read("league_summary.json"))
    from intel_view_xtony import view as diagnostics_view,intelligence_view
    diagnostics_view(item,r["session"],archived=archived)
    from indicators_xtony import GROUPS
    if st.toggle(f"Teknik grafik ve {sum(len(x) for x in GROUPS.values())} gösterge",value=False,key=f"xt_chart_{chosen}_{r['session']}_{archived}"):
        from chart_xtony import chart_view
        try:
            with st.spinner("Teknik grafik yükleniyor..."):
                chart_view(item,r["session"],intraday=intraday,archive=archived)
        except Exception:
            logging.exception("XTONY technical chart failed")
            st.warning("Teknik grafik şu anda yüklenemedi. Aday listesi ve diğer terminal bölümleri kullanılabilir.")
    with st.expander("Ek grafik periyotları"):
        from timeframe_xtony import view as timeframe_view
        timeframe_view(item,r["session"],archived=archived)
    if not archived:
        if not intraday:intelligence_view(read("intelligence.json"),r["session"],chosen)
        company_view(chosen)

st.markdown("""<style>
.stApp {background:#0b0d10;}
.block-container {padding-top:2.8rem;padding-bottom:3rem;max-width:1320px;}
.xt-brand {font-size:2.5rem;font-weight:750;letter-spacing:-.065em;color:#f5f5f4;line-height:1.1;}
.xt-kicker {font-size:.68rem;letter-spacing:.19em;text-transform:uppercase;color:#9ca3af;margin-bottom:.55rem;}
.xt-sub {font-size:.82rem;color:#9ca3af;margin:.6rem 0 1.3rem;}
[data-testid="stMetric"] {background:#121519;border:1px solid #252a30;border-radius:14px;padding:1rem 1.1rem;}
[data-testid="stMetricValue"] {font-size:clamp(1.3rem,3vw,2.15rem);font-weight:550;letter-spacing:-.045em;font-variant-numeric:tabular-nums;}
[data-testid="stMetricLabel"] {color:#a1a1aa;}
[data-testid="stExpander"] details {border:1px solid #272b31;border-radius:12px;}
[data-testid="stDataFrame"] {border-radius:12px;overflow:hidden;}
[data-testid="stSegmentedControl"] button {border-radius:8px;font-weight:550;}
[data-testid="stSelectbox"] [data-baseweb="select"] > div {border-radius:9px;}
.stButton button,.stDownloadButton button {border-radius:9px;}
.xt-list {border:1px solid #252a30;border-radius:16px;overflow:hidden;background:#101215;}
.xt-stock {display:grid;grid-template-columns:1.25fr 1fr 1fr 1fr;gap:8px;padding:13px 15px;border-bottom:1px solid #252a30;align-items:center;font-variant-numeric:tabular-nums;}
.xt-stock:last-child {border-bottom:0;}
.xt-stock strong {display:block;font-size:1rem;font-weight:600;}
.xt-stock small {display:block;font-size:.68rem;color:#a1a1aa;margin:2px 0;}
.xt-stock > div:not(:first-child){text-align:right;}
.xt-up strong{color:#6ee7b7;} .xt-down strong{color:#fda4af;}
[data-testid="stAlert"] {background:#15181d;border:1px solid #272b31;border-radius:12px;}
@media(max-width:900px){
.block-container{padding-left:1rem;padding-right:1rem;padding-top:2.6rem;}
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]){display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.6rem;}
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > div{width:100%!important;min-width:0!important;}
[data-testid="stMetric"]{padding:.8rem;}
[data-testid="stSegmentedControl"] button{font-size:.8rem;padding:.35rem .5rem;}
}
</style>""",unsafe_allow_html=True)
st.markdown('<div class="xt-kicker">Market intelligence / BIST</div><div class="xt-brand">XTONY<span style="color:#6ee7b7">.</span></div><div class="xt-sub">Nicel araştırma terminali · V7</div>',unsafe_allow_html=True)
sections={
    "Piyasa":["Kapanış radarı","Seans içi fırsat"],
    "Performans":["XTONY endeksi & başarı","Öneri arşivi"],
    "Stratejiler":["Sanal portföy","Strateji ligi"],
    "Araştırma":["Deney laboratuvarı","Kombinasyon keşfi","Puan optimizasyonu"],
}
pages=[p for group in sections.values() for p in group]
page=st.selectbox("Terminal görünümü",pages,label_visibility="collapsed",key="xt_navigation")
st.caption("Resmî olmayan fiyat verisi · Araştırma amaçlı · Gerçek zamanlı emir veya onaylı alım önerisi değil.")
expected=completed_session(now)
health=read("health.json")
if health and health.get("as_of")!=expected:st.warning(f"Son denetlenen seans {health.get('as_of')}. Beklenen kapanış {expected}.")
history=read("history.json") if page in ("Kapanış radarı","Öneri arşivi","XTONY endeksi & başarı") else {}
archive=read("archive.json") if page in ("Kapanış radarı","Öneri arşivi") else {}
if page in ("Kapanış radarı","Seans içi fırsat"):
    intra=page.startswith("Seans")
    if not intra and history:
        live_track_record_strip(history)
    r=read("intraday.json" if intra else "latest.json")
    if not r:st.info("Bu radar için henüz rapor yok.");st.stop()
    if not intra and health.get("radar_generated")==r.get("generated_utc") and health:
        r=dict(r,fresh_equities=health["fresh"])
        with st.expander("Veri kapsamı ve kaynak kontrolleri",expanded=False):
            import study_view
            ref=health["reference"]
            st.caption(f"{health['as_of']} · {health['fresh']}/{health['requested']} güncel hisse · {ref['matched']} eşleşen kapanış (endeks dahil) · {ref['mismatched']} uyuşmazlık")
            if health["unavailable"]:st.caption("Güncel barı bulunmayanlar  ·  "+", ".join(health["unavailable"]))
            if health["warnings"]:st.caption("Kısmi veri  ·  "+ " · ".join(study_view.warning_label(x) for x in health["warnings"]))
            audit=health.get("recheck")
            if audit:
                st.caption(f"Ayrı kontrol taraması · {audit['fresh']}/{health['requested']} güncel hisse, {audit['matches']} harici fiyat eşleşmesi. Bu tarama arşivdeki ilk seçimi değiştirmedi.")
    if r.get("session")!=(now.date().isoformat() if intra else expected):
        st.warning("Bu rapor eski. Tarihli sonuçlara Öneri arşivinden ulaşabilirsin.")
        st.stop()
    a,b,c,d=st.columns(4)
    a.metric("BIST 100",pct(r.get("market_return")))
    b.metric("Güncel hisse",f"{r.get('fresh_equities',0)}/{r.get('prefiltered' if intra else 'requested',0)}")
    c.metric("Kriteri geçen",r.get("eligible_count",0));d.metric("Radar adayları",len(r.get("candidates",[])))
    st.caption(f"Seans: {r.get('session')} · Rapor: {local_time(r.get('generated_utc'))} TSİ")
    if not intra:
        st.markdown("#### BIST 100 · Teknik görünüm")
        if st.toggle("BIST 100 teknik grafiğini yükle",value=False,key="xt_bist_chart"):
            try:
                from chart_xtony import candidate_history
                from indicators_xtony import rsi
                import plotly.graph_objects as go
                with st.spinner("BIST 100 teknik verisi yükleniyor..."):
                    market=candidate_history("XU100.IS",r["session"])
                if len(market)>=50 and str(market.index[-1])==r["session"]:
                    close=market.close
                    last=float(close.iloc[-1])
                    support=float(market.low.tail(20).min())
                    resistance=float(market.high.tail(20).max())
                    strength=float(rsi(close,14).iloc[-1])
                    trend="SMA 50 üzerinde" if last>close.tail(50).mean() else "SMA 50 altında"
                    st.caption(f"{last:,.2f} puan · {trend} · RSI 14: {strength:.1f}")
                    fig=go.Figure(go.Scatter(x=close.tail(60).index,y=close.tail(60),mode="lines",line=dict(color="#6ee7b7",width=2),fill="tozeroy",fillcolor="rgba(110,231,183,.06)"))
                    fig.update_layout(height=205,margin=dict(l=0,r=0,t=8,b=8),paper_bgcolor="#0b0d10",plot_bgcolor="#0b0d10",font=dict(color="#a1a1aa"),showlegend=False)
                    fig.update_xaxes(type="category",nticks=4,showgrid=False)
                    fig.update_yaxes(range=[float(close.tail(60).min())*.99,float(close.tail(60).max())*1.01],gridcolor="#252a30",side="right")
                    st.plotly_chart(fig,width="stretch",config={"displayModeBar":False})
                    st.caption(f"20 seans dip / destek: {support:,.2f} · Tepe / direnç: {resistance:,.2f}")
                    st.caption("Kaynak: Yahoo Finance, tamamlanmış günlük barlar. Seviyeler mekanik 20 seans uçlarıdır; tahmin değildir.")
                else:st.caption("Endeks teknik verisi eksik veya seansla uyumsuz.")
            except Exception:
                st.caption("Endeks teknik verisi şu anda alınamadı.")

    valid=r.get("status") in ("CANDIDATES","NO_QUALIFYING_CANDIDATES")
    if intra:
        end=r.get("bar_end")
        try:age=(now-datetime.fromisoformat(end)).total_seconds()
        except (ValueError,TypeError):age=1e9
        valid=valid and r.get("session")==now.date().isoformat() and intraday_open(now) and 0<=age<=2700
        st.caption(f"15 dk tamamlanmış bar: {local_time(end)} · Ön filtreli evren: {r.get('prefiltered',0)} · Saatlik, gecikmeli tarama")
    else:valid=valid and r.get("session")==expected
    if not valid:st.warning("Güncel veri yok veya rapor eski. Tarihli kayıtlar için Öneri arşivini aç.")
    else:
        if r.get("regime")=="DOWN":st.caption("Negatif piyasa · Pozitif ve göreli güçlü hisseler")
        else:st.caption("Piyasa yatay/pozitif · Önceki düşüş seanslarında dayanıklı hisseler")
        candidate_view(r,intraday=intra,history_data=history,archive_data=archive)
    if intra:
        events=read("intraday_events.json").get("events",[])
        current=[e for e in events if e.get("session")==now.date().isoformat()]
        if current:
            with st.expander("Bugünün ilk radar girişleri (tarihsel kayıt)"):st.dataframe(pd.DataFrame(current),hide_index=True,width="stretch")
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
    st.dataframe(pd.DataFrame([{"Tarih":d,"Durum":("Gerçek kayıt" if d in actual else "Geçmiş simülasyon" if d in replay else "Kayıt yok"),"Aday":len((actual.get(d) or replay.get(d) or {}).get("candidates",[])) if d in actual or d in replay else None} for d in dates]),hide_index=True,width="stretch")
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
            for n in ("1","2","3","5","10","15","20"):
                v=rec.get("horizons",{}).get(n,{})
                rows.append({"İşlem günü":n,"Durum":v.get("status","PENDING"),"Sepet":pct(v.get("net_proxy")),"BIST":pct(v.get("benchmark")),"Fark":pct(v.get("excess"))})
            st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
elif page=="Deney laboratuvarı":
    from lab_view_xtony import lab_view
    lab_view(read("lab.json"))
elif page=="Sanal portföy":
    from lab_view_xtony import paper_view
    paper_view(read("paper_experimental.json"))
elif page=="Strateji ligi":
    from league_view_xtony import view as league_view
    league_view(read("league.json"))
elif page=="Kombinasyon keşfi":
    from discovery_view_xtony import view as discovery_view
    discovery_view(read("discovery_summary.json"))
elif page=="Puan optimizasyonu":
    import study_view
    from score_view_xtony import view as score_view
    studies=sorted((ROOT/"studies").glob("v*-????-??-??.json"),key=lambda p:(p.name[-15:],p.name))
    if studies:study_view.weekly(read(str(studies[-1].relative_to(ROOT))))
    st.divider()
    score=read("score_research.json")
    if score.get("session")!=expected:st.warning("Günlük puan araştırması henüz güncellenmedi. Aşağıdaki seans tarihini kontrol et.")
    score_view(score,read("combo_replay.json"),read("usage.json"))
else:
    st.subheader("XTONY ileriye dönük başarı karnesi")
    p=history.get("performance",{});curve=p.get("curve",[])
    n=p.get("observed_sessions",0)
    a,b,c=st.columns(3);a.metric("Dondurulan sepetler",p.get("cohorts",len(history.get("baskets",[]))));b.metric("Gözlemlenen seans",n);c.metric("Ön değerlendirme hedefi",f"{min(n,60)}/60")
    st.progress(min(n/60,1))
    if curve:st.line_chart(pd.DataFrame(curve).set_index("day")[["XTONY","BIST 100"]])
    else:st.info("İlk ileri seans henüz tamamlanmadı; sahte endeks grafiği çizilmiyor.")
    stats=p.get("stats",{});rows=[]
    for horizon in ("1","2","3","5","10","15","20"):
        s=stats.get(horizon,{})
        rows.append({"Seans":horizon,"Ölçülen":s.get("observed",0),"Bekleyen/eksik":s.get("pending_or_incomplete",len(history.get("baskets",[]))),"Ort. net":pct(s.get("mean_net_proxy")),"Ort. BIST farkı":pct(s.get("mean_excess")),"Pozitif sepet":pct(s.get("positive_basket_fraction"))})
    st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
    down=stats.get("1",{})
    st.metric("BIST düşerken pozitif sepet oranı",pct(down.get("positive_in_down_market_fraction")),help=f"Düşüş gözlemi: {down.get('down_market_observations') or 0}")
    st.caption(p.get("method","Gerçek kayıtlar üzerinden ileri gözlemler henüz oluşturulmadı."))
    st.caption("Endeks yalnızca ölçülebilen ortak seanslarda bileşiklenen varsayımsal seri, resmi BIST endeksi veya yatırım fonu değildir.")
