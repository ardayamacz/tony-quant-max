"""Sector context. One bounded retry per missing index. No estimated closes."""
import numpy as np
import pandas as pd

SECTORS={"XUSIN.IS":"Sınai","XUHIZ.IS":"Hizmetler","XUMAL.IS":"Mali","XUTEK.IS":"Teknoloji","XBANK.IS":"Banka","XELKT.IS":"Elektrik","XGIDA.IS":"Gıda","XTCRT.IS":"Ticaret","XGMYO.IS":"Gayrimenkul Y.O.","XULAS.IS":"Ulaştırma"}


def compare(f,b,session):
    if any(not s.index.is_unique or not s.index.is_monotonic_increasing or s.empty
           or s.index[-1]!=session for s in (f,b)):
        return None
    if len(b)<21 or not b.index[-21:].isin(f.index).all():
        return None
    b=b.tail(21)
    f=f.reindex(b.index)
    if any(not np.isfinite(s).all() or (s<=0).any() for s in (f,b)):
        return None
    a=float(f.iloc[-1]/f.iloc[-2]-1)
    m=float(b.iloc[-1]/b.iloc[-2]-1)
    aa=float(f.iloc[-1]/f.iloc[0]-1)
    mm=float(b.iloc[-1]/b.iloc[0]-1)
    return {"daily":a,"daily_relative":a-m,"return20":aa,"relative20":aa-mm}


def aligned(frame,b,session):
    for col in ("Adj Close","Close"):
        if col not in frame:
            continue
        f=frame[col].dropna().copy()
        idx=pd.to_datetime(f.index)
        if idx.tz is not None:
            idx=idx.tz_convert("Europe/Istanbul")
        f.index=idx.strftime("%Y-%m-%d")
        raw=f.sort_index().loc[:session]
        r=compare(raw,b,session)
        if r is not None:
            return dict(r,price_field=col)
    raise ValueError("missing aligned index closes")


def collect(db,core,rad):
    import yfinance as yf
    out={"session":rad.get("session"),"rows":[],"errors":[],"retried":[],
         "official_codes":"https://borsaistanbul.com/endeksler/bist-pay/sektor",
         "price_source":"Yahoo Finance, same-provider retries, date aligned",
         "note":"Broad sector context only. No stock memberships inferred."}
    if rad.get("status") not in ("CANDIDATES","NO_QUALIFYING_CANDIDATES"):
        return out
    session=rad["session"]
    b=core.load(db,core.CFG["benchmark"]).adj_close.loc[:session]
    options=dict(start=(pd.Timestamp(session)-pd.Timedelta(days=100)).date().isoformat(),
                 end=(pd.Timestamp(session)+pd.Timedelta(days=1)).date().isoformat(),auto_adjust=False)
    try:
        data=yf.download(list(SECTORS),**options,group_by="ticker",threads=4,timeout=10,progress=False)
    except Exception as e:
        if "rate limit" in str(e).lower() or "429" in str(e):
            out["errors"].append({"error":"bulk rate limit"})
            return out
        data={}
    limited=False
    for sym,label in SECTORS.items():
        try:
            result=aligned(data[sym],b,session)
            via="bulk"
        except Exception:
            if limited:
                out["errors"].append({"code":sym,"error":"retry suspended after rate limit"})
                continue
            try:
                out["retried"].append(sym)
                # Avoid repeating the same cached start/end request. aligned()
                # still requires every benchmark session and the exact close.
                df=yf.Ticker(sym).history(period="3mo",interval="1d",auto_adjust=False,
                                         timeout=5,actions=False,raise_errors=True)
                result=aligned(df,b,session)
                via="same_provider_retry"
            except Exception as e:
                limited=("429" in str(e) or "rate limit" in str(e).lower()
                         or "ratelimit" in type(e).__name__.lower())
                out["errors"].append({"code":sym,"error":str(e)[:100]})
                continue
        out["rows"].append(dict(result,code=sym,sector=label,via=via))
    out["rows"].sort(key=lambda r:-r["relative20"])
    return out
