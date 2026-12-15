import json
from pathlib import Path
import pandas as pd
import streamlit as st
st.set_page_config(page_title='TONY QUANT MAX V2',layout='wide')
st.title('TONY QUANT MAX · V2')
root=Path(__file__).resolve().parent
mode=st.sidebar.radio('Veri modu',['market','demo'])
p=root/'output'/mode/'report.json'
if not p.exists():st.warning('Rapor yok. Önce python tony.py live veya python tony.py demo çalıştırın.');st.stop()
r=json.loads(p.read_text());st.warning('SENTETİK DEMO — gerçek fiyat değildir' if r['mode']=='SYNTHETIC' else 'Resmî olmayan veri; gecikme ve eksiklikleri kontrol edin. Yatırım sinyali değildir.')
a,b,c,d=st.columns(4);a.metric('Son bar',r['last_bar'] or 'N/A');b.metric('Taranan hisse',len(r['scan']));c.metric('Keşif testi',len(r['research']));d.metric('Onaylanan strateji',0)
t1,t2,t3,t4=st.tabs(['Momentum','Araştırma','Sanal portföy','Veri kalitesi'])
with t1:
    f=pd.DataFrame(r['scan']);st.dataframe(f,use_container_width=True)
    if not f.empty:st.bar_chart(f.set_index('symbol').momentum_20)
with t2:
    for x in r['research']:
        with st.expander(x['symbol']+' | '+x['status']):st.json(x)
with t3:st.json(r['paper'])
with t4:st.write(r['limitations']);st.write(r['sources']);st.caption(r['generated_utc'])
