import json
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import pandas as pd
import streamlit as st
st.set_page_config(page_title="XTONY | Direnç radarı",layout="wide")
st.title("XTONY")
st.caption("TONY Endeksi · Piyasa düşerken de güç gösteren hisseler")
root=Path(__file__).resolve().parent
p=root/"output"/"xtony"/"latest.json"
if not p.exists():
    st.info("İlk XTONY taraması henüz kaydedilmedi.");st.stop()
r=json.loads(p.read_text())
now=datetime.now(ZoneInfo("Europe/Istanbul"))
expected=(pd.Timestamp(now.date())-pd.offsets.BDay(1)).strftime("%Y-%m-%d")
if now.weekday()<5 and (now.hour,now.minute)>=(19,15):expected=now.date().isoformat()
st.caption(f"Seans: {r.get('session')} | Rapor: {r.get('generated_utc')} UTC")
market=r.get("market_return")
a,b,c,d=st.columns(4)
a.metric("BIST 100",f"{market*100:+.2f}%" if market is not None else "N/A")
b.metric("Verisi alınan",f"{r.get('fresh_equities',0)}/{r.get('requested',0)}")
c.metric("Kriteri geçen",r.get("eligible_count",0))
d.metric("XTONY listesi",len(r.get("candidates",[])))
st.caption("Teknik araştırma radarına giren adaylar. Resmî olmayan kapanış verisi; yatırım tavsiyesi veya doğrulanmış alım sinyali değildir.")
if not r.get("session") or r["session"]<expected:
    st.warning("Son rapor beklenen işlem günüyle eşleşmiyor. Güncel aday listesi gösterilmiyor. Tatil takvimi ayrıca doğrulanmalıdır.");st.stop()
if not r.get("candidates"):
    st.info("Bugün kriterleri geçen aday yok veya veri tazeliği doğrulanamadı.");st.stop()
if r["regime"]=="DOWN":st.success("Negatif piyasa seansında pozitif ve göreli güçlü hisseler.")
else:st.info("Piyasa düşüşte değil; geçmiş düşüş seanslarına dayanıklı pozitif hisseler.")
f=pd.DataFrame(r["candidates"])
labels={"symbol":"Hisse","score":"XTONY puanı","daily_return":"Günlük %","daily_excess":"BIST farkı (yp)","relative_20":"20g göreli (yp)","down_hit_rate":"Düşüş günü pozitif %","median_turnover_try":"Medyan ciro (mn TL)","volume_ratio":"Hacim katsayısı"}
view=f[list(labels)].copy()
for k in ["daily_return","daily_excess","relative_20","down_hit_rate"]:view[k]=(view[k]*100).round(2)
view["median_turnover_try"]=(view["median_turnover_try"]/1e6).round(1)
view["volume_ratio"]=view["volume_ratio"].round(2)
st.dataframe(view.rename(columns=labels),use_container_width=True,hide_index=True)
st.subheader("Aday fiyat grafiği")
choices={x["symbol"]:x for x in r["candidates"]}
chosen=st.selectbox("Hisse",list(choices));item=choices[chosen]
chart=pd.DataFrame(item["chart"]);chart["day"]=pd.to_datetime(chart["day"])
st.line_chart(chart.set_index("day")["close"])
st.caption("Son 30 seans, düzeltilmemiş kapanış. Kurumsal işlem etkileri içerebilir.")
with st.expander("Seçim kuralları ve sınırlamalar"):
    st.json(r["rules"]);st.write(r["limitations"]);st.caption("Puan adaylar arasında göreli sıralamadır; başarı olasılığı değildir.")
h=root/"output"/"xtony"/"history.json"
if h.exists():
    history=json.loads(h.read_text());observed=[dict(session=x["session"],**x["observation"]) for x in history["baskets"] if "observation" in x]
    with st.expander("İleriye dönük sepet gözlemleri"):
        st.caption("Hipotetik, gerçekleşmiş işlem değil; 20 baz puan maliyet varsayımı.")
        if observed:st.dataframe(pd.DataFrame(observed),hide_index=True)
        else:st.info("Henüz ileriye dönük gözlem tamamlanmadı.")
