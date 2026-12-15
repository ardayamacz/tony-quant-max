"""XTONY Pro candidate research panels. No paid LLM or order API."""
import pandas as pd
import streamlit as st

def pct(x):return f"{x*100:+.2f}%" if isinstance(x,(int,float)) else "—"
def val(x):return f"{x:.2f}" if isinstance(x,(int,float)) else "—"

def view(item,session,archived=False):
    d=item.get("diagnostics",{})
    with st.expander("Teknik değerlendirme · sinyal uyumu · formasyonlar",expanded=not archived):
        if not d or d.get("error"):
            st.info("Bu radar kaydında ek teknik değerlendirme bulunmuyor.");return
        st.caption(f"Veri seansı: {d.get('as_of')} · Ücretsiz, kurala dayalı özet; yapay zekâ tahmini veya işlem önerisi değildir.")
        for line in d.get("summary",[]):st.write(line)
        matrix=d.get("matrix",{})
        a,b,c=st.columns(3)
        a.metric("Pozitif aile",f"{matrix.get('positive',0)}/{matrix.get('available',0)}")
        b.metric("Negatif aile",matrix.get("negative",0))
        c.metric("Uyum",val(matrix.get("agreement")))
        rows=[]
        names={1:"Pozitif",0:"Nötr",-1:"Negatif",None:"Veri yok"}
        for family in matrix.get("families",[]):
            for k,v in family["checks"].items():rows.append({"Aile":family["family"],"Aile görüşü":names[family["vote"]],"Gösterge":k,"Durum":names[v]})
        if rows:st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        st.caption(matrix.get("note",""))
        lev=d.get("levels",{});rows=[]
        for key,label in [("support","Destek"),("resistance","Direnç")]:
            for r in lev.get(key,[]):rows.append({"Tür":label,"Seviye":round(r["price"],4),"Temas":r["touches"],"Fiyata uzaklık %":round(r["distance_pct"],2)})
        st.subheader("Destek / direnç kümeleri")
        if rows:st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        else:st.info("Yeterli doğrulanmış geçmiş pivot yok.")
        st.caption("Fiyatlar düzeltilmiş seri üzerinden hesaplanır; işlem hedefi veya stop seviyesi değildir.")
        st.subheader("Formasyon ve mum taraması")
        st.write(" · ".join(d.get("patterns",[])) or "Tanımlı geometrilerden hiçbiri son barda bulunmadı.")
        st.caption("Geometri tespiti tek başına yön tahmini değildir.")
        st.subheader("BIST 100'e duyarlılık")
        rows=[]
        for n,r in d.get("risk",{}).items():rows.append({"Seans":n,"Gözlem":r.get("observations"),"Beta":val(r.get("beta")),"Korelasyon":val(r.get("correlation")),"Düşüş betası":val(r.get("down_beta")),"Yıllık volatilite":pct(r.get("annual_vol")),"Düşüş gözlemi":r.get("down_observations")})
        if rows:st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)

def intelligence_view(d,session,chosen=None):
    if not d or d.get("session")!=session:
        st.info("Bu seans için ek piyasa analiz raporu henüz üretilmedi.");return
    with st.expander("Sektörel güç · BIST endeksleri"):
        s=d.get("sectors",{});rows=[]
        for r in s.get("rows",[]):rows.append({"Sektör":r["sector"],"Kod":r["code"],"Günlük":pct(r["daily"]),"Günlük BIST farkı":pct(r["daily_relative"]),"20 seans":pct(r["return20"]),"20 seans BIST farkı":pct(r["relative20"])})
        if rows:st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        else:st.info("Aynı seansa ait sektör verisi yok.")
        st.caption(s.get("note",""));st.caption(s.get("price_source",""))
        if s.get("errors"):st.caption(f"Veri alınamayan sektör: {len(s['errors'])}")
        st.link_button("BIST resmi sektör endeksleri","https://borsaistanbul.com/endeksler/bist-pay/sektor")
    with st.expander("Araştırma laboratuvarı · yükseliş devamlılığı modeli"):
        m=d.get("model",{});st.caption(m.get("method",""))
        if not m.get("horizons"):st.info("Model sonucu henüz yok.")
        rows=[]
        for n,r in m.get("horizons",{}).items():
            rows.append({"Ufuk":n+" seans","Durum":r.get("status"),"Test seansı":r.get("test_days",0),"Model net ort.":pct(r.get("mean_model_net")),"Orijinal XTONY net ort.":pct(r.get("mean_baseline_net")),"Model hata (MAE)":pct(r.get("mae")),"Sıfır tahmini hata":pct(r.get("zero_mae"))})
            if chosen and chosen in r.get("estimates",{}):
                st.caption(f"{chosen} · {n} seans deneysel göreli getiri tahmini: {pct(r['estimates'][chosen])}. Onaylı sinyal değildir.")
        if rows:st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        for n,r in m.get("horizons",{}).items():
            if r.get("folds"):
                st.write(f"{n} seans: tarih sıralı test blokları")
                st.dataframe(pd.DataFrame(r["folds"]),hide_index=True,use_container_width=True)
        opt=m.get("optimization",{})
        if opt:
            st.write("Parametre optimizasyonu — ayrı dış test")
            st.dataframe(pd.DataFrame([{"Ufuk":n,"Durum":r.get("status"),"Test seansı":r.get("test_days",0),"Model net":pct(r.get("mean_model_net")),"Orijinal XTONY net":pct(r.get("mean_baseline_net")),"Seçilen alpha":", ".join(str(f.get("alpha")) for f in r.get("folds",[]))} for n,r in opt.items()]),hide_index=True,use_container_width=True)
            st.caption("10/100/500 alpha adayları yalnızca iç eğitim doğrulamasında seçilir. Dış test skorları parametre seçimine girmez.")
        st.caption("Başarılı keşif testi bile üretim algoritmasını otomatik değiştirmez. Kapsam yanlılığı ve ileri gözlem eksikliği sürmektedir.")
