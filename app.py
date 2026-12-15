import json
from pathlib import Path
import pandas as pd
import streamlit as st
st.set_page_config(page_title="TONY QUANT MAX V2.2",layout="wide")
st.title("TONY QUANT MAX · V2.2")
root=Path(__file__).resolve().parent
mode=st.sidebar.radio("Evren",["market","all","demo"],format_func=lambda x:{"market":"BIST 100","all":"BIST Tüm","demo":"Sentetik demo"}[x])
p=root/"output"/mode/"report.json"
if not p.exists():st.warning("Bu evren için rapor bulunamadı.");st.stop()
r=json.loads(p.read_text())
st.caption(f"Rapor: {r.get('generated_utc')} | Son bar: {r.get('last_bar')} | Sürüm: {r.get('version','2.1')}")
st.warning("Sentetik veri; gerçek fiyat değil." if r["mode"]=="SYNTHETIC" else "Resmî olmayan veri, keşif amaçlıdır. Onaylanmış işlem sinyali değildir.")
a,b,c,d=st.columns(4)
a.metric("Tarama kapsamı",f"{len(r['scan'])}/{r['requested_equities']}")
b.metric("Veri satırı",r["stored_bars"]);c.metric("Keşif testi",len(r["research"]));d.metric("Onaylanan strateji",0)
t1,t2,t3,t4=st.tabs(["Momentum","Araştırma","Sanal portföy","Veri kalitesi"])
with t1:
    f=pd.DataFrame(r["scan"])
    if not f.empty:
        key=st.selectbox("Sırala",["momentum_20","relative_20","volume_ratio","rsi14"])
        only_trend=st.checkbox("100 günlük ortalama üzerinde")
        if only_trend:f=f[f.above_ma100]
        f=f.sort_values(key,ascending=False)
        st.dataframe(f,use_container_width=True,hide_index=True)
        st.bar_chart(f.head(15).set_index("symbol")[key])
        st.download_button("Taramayı CSV al",f.to_csv(index=False),"tony_scan.csv")
    else:st.info("Tazelik ve kalite kontrollerini geçen kayıt yok.")
with t2:
    records=r["research"]
    if records:
        summary=pd.DataFrame([{"symbol":x["symbol"],"family":x["family"],"hac_t":x.get("hac_t"),"joint_p":x.get("joint_fixed_family_p"),"net_return":x.get("metrics",{}).get("net_return"),"status":x["status"]} for x in records])
        st.dataframe(summary,use_container_width=True,hide_index=True)
        opts={x["id"]:x for x in records}
        selected=st.selectbox("Test ayrıntısı",list(opts),format_func=lambda k:opts[k]["symbol"]+" | "+opts[k]["family"])
        st.json(opts[selected])
    if r.get("walk_forward"):st.subheader("İlerleyen pencere: keşif testi");st.json(r["walk_forward"])
with t3:
    st.json(r["paper"])
    st.info("Onaylı strateji yok; emir gönderilmez.")
with t4:
    st.json(r.get("quality",{}));audit=r.get("audit",{})
    st.subheader("Dış referans karşılaştırması");st.json(audit.get("reference_check",{}))
    st.subheader("Kapsam eksikleri");st.dataframe(pd.DataFrame(audit.get("coverage_gaps",[])))
    st.subheader("Anomali kontrolleri");st.dataframe(pd.DataFrame(audit.get("anomaly_flags",[])))
    st.write(r["limitations"]);st.write(r["sources"])
