"""Candidate chart horizons; strict completed-bar filters, no lookahead."""
import pandas as pd
import numpy as np
from datetime import datetime
from zoneinfo import ZoneInfo
from market_rules import trading_end

TZ=ZoneInfo("Europe/Istanbul")
COLS=["open","high","low","close","volume"]
AGG={"open":"first","high":"max","low":"min","close":"last","volume":"sum"}

def weekly(f,asof):
    x=f.copy()
    x.index=pd.to_datetime(x.index)
    x=x.loc[:asof]
    if x.empty:return x
    ratio=x.adj_close/x.close
    for k in ("open","high","low","close"):x[k]=x[k]*ratio
    w=x.resample("W-FRI").agg(AGG).dropna()
    # Conservative: only weeks whose Friday is at/before the completed daily cutoff.
    return w.loc[w.index<=pd.Timestamp(asof)]

def hourly(raw,now):
    if raw.empty or not isinstance(raw.index,pd.DatetimeIndex) or raw.index.tz is None:return pd.DataFrame(columns=COLS)
    x=raw.copy();x.index=x.index.tz_convert(TZ)
    x=x.rename(columns={"Open":"open","High":"high","Low":"low","Close":"close","Volume":"volume"})
    x=x[COLS].apply(pd.to_numeric,errors="coerce").dropna()
    i=x.index
    x=x.loc[(i.hour>=10)&((i.hour+1)*60<=np.array([trading_end(day) for day in i.date]))&(i.minute==0)&(i+pd.Timedelta(minutes=65)<=pd.Timestamp(now))]
    x=x[np.isfinite(x).all(axis=1)&(x[COLS[:4]]>0).all(axis=1)&(x.volume>=0)]
    return x[~x.index.duplicated()].sort_index()

def four_hour(f):
    if f.empty:return f
    out=[]
    for day,g in f.groupby(f.index.date):
        for start in (10,14):
            sub=g[(g.index.hour>=start)&(g.index.hour<start+4)]
            if list(sub.index.hour)!=list(range(start,start+4)):continue
            out.append(dict(time=sub.index[0],open=sub.open.iloc[0],high=sub.high.max(),low=sub.low.min(),close=sub.close.iloc[-1],volume=sub.volume.sum()))
    return pd.DataFrame(out).set_index("time") if out else pd.DataFrame(columns=COLS)

def view(item,session,archived=False):
    import streamlit as st
    import plotly.graph_objects as go
    from chart_xtony import candidate_history
    from ui_kit_xtony import short_date
    st.subheader("Çok zaman dilimli grafik")
    options=["Haftalık (tamamlanmış)"] if archived else ["Haftalık (tamamlanmış)","60 dakika (gecikmeli)","4 saat (gecikmeli)"]
    mode=st.selectbox("Ek grafik periyodu",options)
    if not st.button("Ek grafiği yükle",key="multi-"+item["symbol"]+"-"+mode):return
    try:
        if mode.startswith("Haftalık"):
            rows=item.get("ohlcv");f=pd.DataFrame(rows).set_index("day") if rows else candidate_history(item["symbol"],session)
            d=weekly(f,session)
        else:
            import yfinance as yf
            f=yf.Ticker(item["symbol"]).history(period="60d",interval="60m",auto_adjust=False,actions=False,timeout=12,raise_errors=True)
            d=hourly(f,datetime.now(TZ))
            if mode.startswith("4"):d=four_hour(d)
        if d.empty:st.info("Tamamlanmış uygun bar yok.");return
        d=d.tail(120)
        labels = [short_date(t.date()) + ("" if mode.startswith("Haftalık") else t.strftime(" %H:%M")) for t in d.index]
        fig=go.Figure(go.Candlestick(x=labels,open=d.open,high=d.high,low=d.low,close=d.close,name=mode))
        fig.add_trace(go.Scatter(x=labels,y=d.close.rolling(20).mean(),name="SMA 20"))
        fig.update_layout(separators=",.",template="plotly_dark",height=450,xaxis_rangeslider_visible=False)
        fig.update_xaxes(type="category",nticks=8)
        st.plotly_chart(fig,width="stretch")
        st.caption(f"Son bar · {labels[-1]}. Gün içi fiyatlar gecikmeli ve düzeltilmemiştir. Dört saatlik barlar dört tam saat gerektirir. Arşivde tamamlanmış haftalar gösterilir.")
    except Exception as e:st.warning("Ek grafik alınamadı: "+str(e)[:140])
