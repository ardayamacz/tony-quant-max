"""Private Streamlit view of experimental evidence and paper account."""
import pandas as pd
import streamlit as st
from table_view import dataframe, local_dates

from ui_kit_xtony import number, pct, short_date

def money(v):return number(v) + " TL" if isinstance(v,(int,float)) else "—"

def lab_view(lab):
    st.subheader("Deney laboratuvarı")
    st.caption("Sabit aday havuzu · Yalnızca ileri gözlemler · Otomatik onay kapalı")
    if not lab:st.info("İlk deneysel seans kaydı henüz oluşturulmadı.");return
    rows=[]
    for s in lab.get("scoreboard",[]):
        rows.append({"Strateji":s["strategy"],"Gözlem":s["observed"],"Düşüş seansı":s["down_days"],"Ort. net":pct(s["mean_net"]),"Pozitif sepet":pct(s["hit_rate"]),"Düşüşte pozitif":pct(s["down_hit_rate"]),"Düşüşte ort. net":pct(s["down_mean_net"]),"Ortak seans":s.get("common_sessions_vs_base"),"Ortak seans farkı":pct(s.get("common_mean_difference")),"Ortak düşüş farkı":pct(s.get("common_down_mean_difference"))})
    if rows:dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
    st.caption(lab.get("policy",""))
    cs=lab.get("cohorts",[])
    if cs:
        dates=[c["session"] for c in cs[::-1]]
        day=st.selectbox("Deney seansı",dates,format_func=short_date)
        c=next(x for x in cs if x["session"]==day)
        records=[]
        for k,syms in c["strategies"].items():
            o=c.get("outcomes",{}).get(k,{})
            records.append({"Strateji":k,"Adaylar":", ".join(syms),"Durum":o.get("status","PENDING"),"İşlem günü":o.get("entry"),"Net":pct(o.get("net"))})
        dataframe(pd.DataFrame(records),hide_index=True,width="stretch")
        setups=[{"Hisse":x["symbol"],"Formasyon":", ".join(x["patterns"]),"Teyit için kapanış >":x["setup_high"],"İptal seviyesi":x["setup_low"]} for x in c["items"] if x["patterns"]]
        st.write("Mum formasyonu teyit izleme listesi")
        if setups:dataframe(pd.DataFrame(setups),hide_index=True,width="stretch")
        else:st.info("Bu seansta tanımlı boğa formasyonu görülmedi.")
    for key,label in [("pattern_stats","Formasyon başarısı"),("symbol_stats","Hisse × strateji başarısı")]:
        with st.expander(label):
            rows=lab.get(key,[])
            if rows:dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
            else:st.info("İleri gözlem henüz yok.")

def paper_view(d):
    st.subheader("Sanal portföy · deneysel")
    st.caption("Varsayımsal işlemler · Açılışta giriş, aynı gün kapanışta veya stopta çıkış.")
    if not d:st.info("Sanal portföy kaydı henüz oluşmadı.");return
    a,b,c=st.columns(3)
    a.metric("Sanal özsermaye",money(d.get("equity")))
    b.metric("Net toplam getiri",pct(d["equity"]/d["initial_cash"]-1))
    c.metric("Kapanan sanal işlemler",len(d.get("orders",[])))
    st.caption(d.get("note",""))
    if d.get("blocked"):st.warning("Eksik veri · "+local_dates(str(d["blocked"])))
    pending=d.get("pending",[])
    if pending:
        st.write("Sonraki seansın adayları")
        dataframe(pd.DataFrame(pending),hide_index=True,width="stretch")
    sessions=d.get("sessions",[])
    if sessions:
        frame=pd.DataFrame(sessions).set_index("day")
        st.line_chart(frame["equity"])
        dataframe(frame.drop(columns=["skips"],errors="ignore").reset_index(), hide_index=True, width="stretch")
    else:st.info("İlk ileri işlem seansı henüz tamamlanmadı.")
    if d.get("orders"):dataframe(pd.DataFrame(d["orders"]),hide_index=True,width="stretch")
    with st.expander("Risk ve simülasyon kuralları"):st.json(d.get("rules",{}))
