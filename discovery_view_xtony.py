"""Discovery dashboard: only sufficiently observed combinations are ranked."""
import pandas as pd
import streamlit as st
from table_view import dataframe
from ui_kit_xtony import pct as percent, short_date


def pct(v):
    return percent(v, 3)


def table(rows):
    return pd.DataFrame([{"Kombinasyon":" + ".join(r["indicators"]),"Gözlem":r["observed"],"Aktif":r["active"],"Negatif seans":r["down"],"Negatif aktif":r["down_active"],"Ort. net":pct(r["mean_net"]),"Düşüşte ort.":pct(r["down_mean"]),"Düşüşte pozitif":pct(r["down_positive_rate"]),"Ortak düşüş":r["common_down"],"Referans farkı":pct(r["paired_down_difference"])} for r in rows])
def view(d):
    st.subheader("XTONY Discovery · kombinasyon araştırması")
    st.caption("Tüm uygun piyasa evreninde deneysel kurallar. Gerçek emir yok; üretim sıralaması değişmez.")
    if not d:st.info("İlk keşif raporu henüz kaydedilmedi.");return
    a,b,c=st.columns(3);a.metric("Hipotez",f"{d['rules_count']:,}");b.metric("İleri gözlem",d["settled_sessions"]);c.metric("Negatif seans",d["down_sessions"])
    st.caption(f"Son kayıt: {short_date(d['as_of'])} · {d['version']}")
    q=d["latest_coverage"];a,b,c=st.columns(3)
    a.metric("Güncel veri",f"{q['fresh']}/{q['requested']}");b.metric("İndikatör hesaplanan",q["calculated"]);c.metric("Uygun seçim havuzu",q["pool"])
    dataframe(pd.DataFrame([{"İndikatör sayısı":k,"Kural sayısı":v} for k,v in d["counts"].items()]),hide_index=True,width="stretch")
    st.caption("Her hipotez: en fazla 3 aday, %10 ağırlık, kalan nakit; sonraki seans açılış-kapanış varsayımı. Lig stop modelinden farklıdır.")
    st.subheader("Keşif sonuçları")
    if d["exploratory_leaders"]:dataframe(table(d["exploratory_leaders"]),hide_index=True,width="stretch")
    else:st.info("Henüz 60 ortak seans, 20 negatif ortak seans ve gerekli işlem gözlemlerini geçen kombinasyon yok. Kazanan ilan edilmiyor.")
    v=d.get("validation")
    st.subheader("Adaptif deney ve ileri doğrulama")
    if v:
        st.write(f"Tur {v['round']} · {v['status']} · {v['rules_count']} kural ({v['adaptive_count']} yeni kombinasyon)")
        st.caption(f"Kayıt: {v['registered_session']} · İleri seans: {v['observed_sessions']} · Negatif seans: {v['down_sessions']}")
        if v.get("results"):dataframe(table(v["results"]),hide_index=True,width="stretch")
        else:st.info("İleri doğrulamada yeterli gözlem henüz yok.")
        st.caption(v["note"])
    else:st.info("İlk finalist grubu yeterli gerçek ileri gözlemden sonra dondurulacak.")
    with st.expander("Veri kalitesi ve yöntem"):
        st.write(d["method"]);st.json(q)
