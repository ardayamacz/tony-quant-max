"""Candidate-only on-demand company context. Yahoo data is secondary, not KAP."""
import math
from datetime import datetime,timezone
from urllib.parse import urlparse
import pandas as pd

INFO_FIELDS={"marketCap":"Piyasa değeri","trailingPE":"F/K (son 12 ay)","forwardPE":"İleri F/K (tahmin)","priceToBook":"PD/DD","enterpriseToEbitda":"FD/FAVÖK","trailingEps":"HBK","returnOnEquity":"Özsermaye kârlılığı","profitMargins":"Net kâr marjı","operatingMargins":"Faaliyet marjı","revenueGrowth":"Hasılat büyümesi","earningsGrowth":"Kâr büyümesi","debtToEquity":"Borç/özsermaye (sağlayıcı oranı)","currentRatio":"Cari oran","quickRatio":"Asit test oranı","freeCashflow":"Serbest nakit akışı","dividendYield":"Temettü verimi (sağlayıcı birimi)"}
TABLES={"Gelir tablosu":["Total Revenue","Gross Profit","Operating Income","EBITDA","Net Income"],"Bilanço":["Total Assets","Total Liabilities Net Minority Interest","Stockholders Equity","Total Debt","Cash And Cash Equivalents","Current Assets","Current Liabilities"],"Nakit akışı":["Operating Cash Flow","Capital Expenditure","Free Cash Flow"]}
def safe_url(url):
    if not isinstance(url,str):return None
    p=urlparse(url)
    return url if p.scheme=="https" and p.netloc and not p.username and not p.password else None
def number(v):
    try:
        x=float(v)
        return x if math.isfinite(x) else None
    except (TypeError,ValueError):return None
def clean_news(news):
    rows=[];seen=set()
    for item in news or []:
        if not isinstance(item,dict):continue
        c=item.get("content",item)
        if not isinstance(c,dict):continue
        title=c.get("title")
        link=c.get("canonicalUrl") or c.get("clickThroughUrl") or c.get("link")
        if isinstance(link,dict):link=link.get("url")
        link=safe_url(link)
        if not title or not link or link in seen:continue
        seen.add(link);provider=c.get("provider",{})
        when=c.get("pubDate") or c.get("providerPublishTime")
        if isinstance(when,(int,float)):
            try:when=datetime.fromtimestamp(when,timezone.utc).isoformat()
            except (OverflowError,OSError,ValueError):when=None
        rows.append({"title":str(title)[:400],"url":link,"published":str(when) if when else None,"publisher":str(provider.get("displayName") if isinstance(provider,dict) else provider or c.get("publisher") or "")})
    return rows[:15]
def fetch(symbol):
    import yfinance as yf
    t=yf.Ticker(symbol)
    out={"symbol":symbol,"fetched_utc":datetime.now(timezone.utc).isoformat(),"source":"Yahoo Finance / yfinance, secondary source","errors":[],"metrics":{},"tables":{},"news":[],"currency":None}
    try:
        info=t.get_info() or {}
        out["currency"]=info.get("financialCurrency")
        out["metrics"]={label:number(info.get(key)) for key,label in INFO_FIELDS.items()}
        out["name"]=str(info.get("longName") or symbol);out["sector"]=info.get("sector")
    except Exception as e:out["errors"].append("Şirket bilgisi: "+str(e)[:160])
    for label,method in [("Gelir tablosu",t.get_income_stmt),("Bilanço",t.get_balance_sheet),("Nakit akışı",t.get_cashflow)]:
        try:
            f=method(freq="quarterly")
            if f is None or f.empty:raise ValueError("Veri yok")
            selected=f.reindex(TABLES[label]).iloc[:,:6]
            out["tables"][label]=[{"period":str(pd.Timestamp(c).date()),"values":{str(i):number(selected.loc[i,c]) for i in selected.index}} for c in selected.columns]
        except Exception as e:out["errors"].append(label+": "+str(e)[:160])
    try:out["news"]=clean_news(t.get_news(count=15))
    except Exception as e:out["errors"].append("Haber: "+str(e)[:160])
    out["limitations"]=["Dönem tarihleri yayın tarihi değildir. Veri güncelliği, para birimi, TMS 29 düzeltmeleri ve konsolidasyon KAP ile teyit edilmelidir.","Haberler eksik olabilir; resmi KAP akışı değildir.","Eksik değerler sıfır değildir; oranlar sektörler arasında doğrudan kıyaslanamaz.","Bu bilgiler XTONY puanına otomatik eklenmez."]
    return out
