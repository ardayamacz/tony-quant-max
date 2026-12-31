"""Candidate-only technical chart. Indicators are computed on completed daily bars."""
import json
from pathlib import Path
from datetime import date
from hashlib import sha256
from feedback_store import digest, encoded
import gzip
from tempfile import NamedTemporaryFile
import streamlit as st
from inspect import signature
from market_rules import prior_session
from ui_kit_xtony import short_date
from indicators_xtony import GROUPS, OVERLAYS, wma
from adjusted_inputs import chart_values as calculate, custom_value

extra = ["SMA 8","SMA 21","SMA 30","EMA 8","EMA 21"]
OVERLAYS = OVERLAYS.union(extra)
GROUPS = dict(GROUPS, Trend=GROUPS["Trend"]+extra)

UI_VERSION = "9.13.1"

DEFAULT_OVER = ["SMA 20","SMA 50","Bollinger Upper","Bollinger Lower"]
DEFAULT_SUB = ["Volume","RSI 14","MACD","MACD Signal","MACD Hist"]
CACHE = Path("output/xtony/chart_cache.json.gz")
SOURCE = sha256(b"".join(Path(__file__).with_name(n).read_bytes()
                         for n in ("chart_xtony.py","indicators_xtony.py","ui_kit_xtony.py","sade_series.py","adjusted_inputs.py"))).hexdigest()


def chart_key(symbol, cutoff, rows):
    return digest([SOURCE, symbol, cutoff, rows])


def prepare_cache(snapshot, path=CACHE):
    """Only the disposable default view. Never a price or ledger source."""
    import pandas as pd
    specs = {}
    for item in snapshot["candidates"]:
        symbol, cutoff = item["symbol"], snapshot["session"]
        rows = [r for r in item.get("ohlcv") or [] if r["day"] <= cutoff]
        if not rows:
            continue
        frame = calculate(pd.DataFrame(rows).set_index("day")).tail(90)
        fig = figure(frame, symbol, "Mum", "Lineer", DEFAULT_OVER, DEFAULT_SUB)
        specs[chart_key(symbol, cutoff, rows)] = json.loads(fig.to_json())
    raw = gzip.compress(encoded({"sha256":digest(specs), "specs":specs}), mtime=0)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(raw)
    Path(tmp.name).replace(path)


@st.cache_data(max_entries=12, show_spinner=False)
def prepared(key, stamp):
    try:
        cache = json.loads(gzip.decompress(CACHE.read_bytes()))
        if digest(cache["specs"]) == cache["sha256"] and key in cache["specs"]:
            display(cache["specs"][key])
            return True
    except (EOFError, OSError, ValueError, TypeError, KeyError):
        pass
    return False


@st.cache_data(ttl=900,show_spinner=False)
def candidate_history(symbol,session):
    import numpy as np
    import pandas as pd
    import yfinance as yf
    end=(pd.Timestamp(session)+pd.Timedelta(days=1)).date().isoformat()
    start=(pd.Timestamp(session)-pd.Timedelta(days=550)).date().isoformat()
    f=yf.Ticker(symbol).history(start=start,end=end,auto_adjust=False,actions=False,timeout=10)
    if f is None or f.empty:
        return pd.DataFrame(columns=["open","high","low","close","adj_close","volume"])
    f=f.rename(columns={"Open":"open","High":"high","Low":"low","Close":"close","Adj Close":"adj_close","Volume":"volume"})
    cols=["open","high","low","close","adj_close","volume"]
    if any(col not in f.columns for col in cols):
        return pd.DataFrame(columns=cols)
    f=f[cols].apply(pd.to_numeric,errors="coerce").dropna()
    f=f[np.isfinite(f).all(axis=1)&(f[cols[:5]]>0).all(axis=1)&(f.volume>=0)]
    f.index=pd.to_datetime(f.index).strftime("%Y-%m-%d")
    return f[~f.index.duplicated()].sort_index().loc[:session]

def chart_view(item,session,intraday=False,archive=False):
    st.subheader("Teknik analiz")
    rows=item.get("ohlcv")
    cutoff=str(session)
    if intraday:cutoff=prior_session(date.fromisoformat(cutoff))
    if rows:
        rows = [r for r in rows if r["day"] <= cutoff]
        days = [r["day"] for r in rows]
    else:
        try:f=candidate_history(item["symbol"],cutoff)
        except Exception as e:st.warning("Grafik verisi alınamadı: "+str(e)[:140]);return
        if f.empty:st.info("Grafik verisi yok.");return
        f=f.loc[f.index<=cutoff]
        days = f.index.tolist()
    if not days:st.info("Seans öncesine ait veri yok.");return
    if days[-1]!=cutoff and not intraday:st.warning("Grafiğin son seansı seçilen tarihle eşleşmiyor.")
    st.caption(f"{short_date(days[-1])} · {len(days)} günlük bar · Düzeltilmiş OHLC ve ham hacim. Geçmiş veriler revize edilebilir.")
    a,b,c=st.columns(3)
    with a:look=st.selectbox("Grafik aralığı",[30,60,90,180,280],index=2,format_func=lambda n:f"{n} seans")
    with b:chart_type=st.selectbox("Grafik tipi",["Mum","Çizgi","OHLC"])
    with c:scale=st.selectbox("Ölçek",["Lineer","Logaritmik"])
    overlays=st.multiselect("Fiyat üstü indikatörler",sorted(OVERLAYS),default=DEFAULT_OVER)
    other=[x for group in GROUPS.values() for x in group if x not in OVERLAYS]
    selected=st.multiselect("Alt panel indikatörleri",other,default=DEFAULT_SUB)
    with st.expander("Özel periyot"):
        typ=st.selectbox("Özel gösterge",["SMA","EMA","RSI","ROC","WMA"])
        n=st.slider("Periyot",2,250,20)
        custom = st.checkbox("Özel göstergeyi ekle")
    cached = False
    if (rows and not custom and look == 90 and chart_type == "Mum" and scale == "Lineer"
            and overlays == DEFAULT_OVER and selected == DEFAULT_SUB):
        try:
            cached = prepared(chart_key(item["symbol"],cutoff,rows), CACHE.stat().st_mtime_ns)
        except OSError:
            pass
    if not cached:
        import pandas as pd
        d = indicator_frame(pd.DataFrame(rows).set_index("day") if rows else f)
        if custom:
            key=f"Özel {typ} {n}"
            d[key] = (custom_value(d,typ,n) if typ in ("SMA","EMA","RSI") else
                      100*d.Close.pct_change(n,fill_method=None) if typ=="ROC" else wma(d.Close,n))
            if typ in ("SMA","EMA","WMA"):overlays.append(key)
            else:selected.append(key)
        d=d.tail(look)
        render_plot(d, item["symbol"], chart_type, scale, overlays, selected)
    lazy = "on_change" in signature(st.expander).parameters
    details = st.expander("Tüm indikatör değerleri", **({"on_change": "rerun"} if lazy else {}))
    if lazy and not details.open:
        return
    with details:
        import pandas as pd
        if cached:
            d = indicator_frame(pd.DataFrame(rows).set_index("day")).tail(look)
        from table_view import dataframe
        rows=[]
        for group,names in GROUPS.items():
            for name in names:
                v=d[name].iloc[-1]
                rows.append({"Grup":group,"İndikatör":name,"Son değer":round(float(v),4) if pd.notna(v) else None})
        dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
        st.caption("RSI, SMA, EMA ve MACD için en az 100 kesintisiz düzeltilmiş kapanış gerekir. Ichimoku bulut çizgileri ileri kaydırılmamıştır; VWAP günlük tipik fiyatla 20 bar yuvarlanan yaklaşımdır.")
        st.download_button("Grafik verisi ve indikatörler CSV",d.to_csv().encode("utf-8"),item["symbol"]+"_indicators.csv")

@st.cache_data(max_entries=12, show_spinner=False)
def indicator_frame(frame):
    return calculate(frame)


@st.cache_data(max_entries=12, show_spinner=False)
def render_plot(d, symbol, chart_type, scale, overlays, selected):
    """Cache immutable chart messages, with all data and controls in the key."""
    display(figure(d, symbol, chart_type, scale, overlays, selected))


def figure(d, symbol, chart_type, scale, overlays, selected):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    panels=[];mac=[x for x in selected if x in ("MACD","MACD Signal","MACD Hist")]
    for k in selected:
        if k in mac:
            if mac not in panels:panels.append(mac)
        else:panels.append([k])
    fig=make_subplots(rows=1+len(panels),cols=1,shared_xaxes=True,vertical_spacing=min(.025,.5/(1+len(panels))),row_heights=[3]+[1]*len(panels),subplot_titles=[symbol]+[" / ".join(p) for p in panels])
    x=[short_date(day) for day in d.index]
    if chart_type=="Mum":fig.add_trace(go.Candlestick(x=x,open=d.Open,high=d.High,low=d.Low,close=d.Close,name="Fiyat",increasing_line_color="#20c997",decreasing_line_color="#f87171"),row=1,col=1)
    elif chart_type=="OHLC":fig.add_trace(go.Ohlc(x=x,open=d.Open,high=d.High,low=d.Low,close=d.Close,name="OHLC"),row=1,col=1)
    else:fig.add_trace(go.Scatter(x=x,y=d.Close,name="Fiyat",line=dict(color="#2dd4bf")),row=1,col=1)
    for k in overlays:fig.add_trace(go.Scatter(x=x,y=d[k],name=k,mode="markers" if k=="Parabolic SAR" else "lines",connectgaps=False),row=1,col=1)
    for i,group in enumerate(panels,2):
        for k in group:
            if k in ("MACD Hist","Volume"):fig.add_trace(go.Bar(x=x,y=d[k],name=k),row=i,col=1)
            else:fig.add_trace(go.Scatter(x=x,y=d[k],name=k,connectgaps=False),row=i,col=1)
        if any(k.startswith("RSI") or k.startswith("Özel RSI") for k in group):
            for y in (30,70):fig.add_hline(y=y,line_dash="dot",line_color="#94a3b8",row=i,col=1)
    fig.update_layout(separators=",.",height=max(540,420+160*len(panels)),template="plotly_dark",margin=dict(l=15,r=15,t=60,b=20),legend=dict(orientation="h",y=-.14,yanchor="top",x=0,font=dict(size=10)),hovermode="x unified",paper_bgcolor="#101722",plot_bgcolor="#101722")
    fig.update_xaxes(type="category",nticks=5,tickangle=-35,rangeslider_visible=False)
    fig.update_yaxes(type="log" if scale=="Logaritmik" else "linear",row=1,col=1)
    return fig


def display(fig):
    st.plotly_chart(fig,width="stretch",config={"displaylogo":False,"scrollZoom":False})


if __name__ == "__main__":
    prepare_cache(json.loads(CACHE.with_name("latest.json").read_bytes()))
