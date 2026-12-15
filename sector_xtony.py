"""Sector index context; official codes, unofficial price source, no assumed memberships."""
import math
import pandas as pd
import numpy as np

SECTORS={"XUSIN.IS":"Sınai","XUHIZ.IS":"Hizmetler","XUMAL.IS":"Mali","XUTEK.IS":"Teknoloji","XBANK.IS":"Banka","XELEKT.IS":"Elektrik","XGIDA.IS":"Gıda","XTCRT.IS":"Ticaret","XGMYO.IS":"Gayrimenkul Y.O.","XULAS.IS":"Ulaştırma"}
def compare(f,b,session):
    if f.empty or b.empty or f.index[-1]!=session or b.index[-1]!=session:return None
    if len(b)<21 or not b.index[-21:].isin(f.index).all():return None
    f=f.reindex(b.index[-21:]);b=b.tail(21)
    if not np.isfinite(f).all() or (f<=0).any():return None
    a=float(f.iloc[-1]/f.iloc[-2]-1);m=float(b.iloc[-1]/b.iloc[-2]-1)
    aa=float(f.iloc[-1]/f.iloc[0]-1);mm=float(b.iloc[-1]/b.iloc[0]-1)
    return {"daily":a,"daily_relative":a-m,"return20":aa,"relative20":aa-mm}

def collect(db,core,rad):
    import yfinance as yf
    out={"session":rad.get("session"),"rows":[],"errors":[],"official_codes":"https://borsaistanbul.com/endeksler/bist-pay/sektor","price_source":"Yahoo Finance; date aligned, not independently verified","note":"Broad sector market context only; no automatic assignment of stocks to official sector indices."}
    if rad.get("status") not in ("CANDIDATES","NO_QUALIFYING_CANDIDATES"):return out
    session=rad["session"];b=core.load(db,core.CFG["benchmark"]).adj_close.loc[:session]
    try:
        data=yf.download(list(SECTORS),start=(pd.Timestamp(session)-pd.Timedelta(days=100)).date().isoformat(),end=(pd.Timestamp(session)+pd.Timedelta(days=1)).date().isoformat(),auto_adjust=False,group_by="ticker",threads=4,timeout=10,progress=False)
        for sym,label in SECTORS.items():
            try:
                f=data[sym]["Adj Close"].dropna()
                f.index=pd.to_datetime(f.index).strftime("%Y-%m-%d")
                f=f.sort_index().loc[:session]
                r=compare(f,b,session)
                if r is None:raise ValueError("missing aligned closes")
                out["rows"].append(dict(r,code=sym,sector=label))
            except Exception as e:out["errors"].append({"code":sym,"error":str(e)[:100]})
    except Exception as e:out["errors"].append({"error":str(e)[:160]})
    out["rows"].sort(key=lambda r:-r["relative20"])
    return out
