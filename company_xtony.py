"""Candidate-only on-demand company context. Yahoo data is secondary, not KAP."""
# One in-flight issuer query at a time. A timed-out call never starts more sections.
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import hashlib
import json
import os
from pathlib import Path
from threading import Lock
from time import monotonic
from provider import YAHOO, RateLimited, ticker
from snapshots import atomic_json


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


TTL = 1800
_POOL = ThreadPoolExecutor(max_workers=1,thread_name_prefix="company")
_LOCK = Lock()


def _fresh(symbol, factory, breaker, deadline):
    out = dict(symbol=symbol, source="Yahoo Finance / yfinance", errors=[], metrics={},
               tables={}, news=[], currency=None)
    def call(fn, *args, **kwargs):
        breaker.check()
        if monotonic() >= deadline:
            raise TimeoutError()
        try:
            result = fn(*args, **kwargs)
        except Exception as e:
            breaker.observe(e)
            raise
        breaker.check()
        return result

    t = call(factory,symbol)
    info = call(t.get_info) or {}
    out["currency"] = info.get("financialCurrency")
    out["metrics"] = {label:number(info.get(key)) for key,label in INFO_FIELDS.items()}
    if all(v is None for v in out["metrics"].values()):
        raise ValueError("Empty company")
    out["name"] = str(info.get("longName") or symbol)
    out["sector"] = info.get("sector")
    for label,method in zip(TABLES, (t.get_income_stmt,t.get_balance_sheet,t.get_cashflow)):
        f = call(method,freq="quarterly")
        if f is None or f.empty:
            raise ValueError("Empty statement")
        selected = f.reindex(TABLES[label]).iloc[:,:6]
        periods = [{"period":str(pd.Timestamp(c).date()),
                    "values":{str(i):number(selected.loc[i,c]) for i in selected.index}}
                   for c in selected.columns]
        if all(v is None for r in periods for v in r["values"].values()):
            raise ValueError("Missing values")
        out["tables"][label]=periods
    out["news"] = clean_news(call(t.get_news,count=15))
    out["fetched_utc"] = datetime.now(timezone.utc).isoformat()
    return out


def _cached(path, symbol):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        when = datetime.fromisoformat(data["fetched_utc"])
        age = (datetime.now(timezone.utc)-when).total_seconds()
        if (age>=0 and data["symbol"]==symbol and isinstance(data["metrics"],dict)
                and set(data["metrics"]) == set(INFO_FIELDS.values())
                and any(number(v) is not None for v in data["metrics"].values())
                and isinstance(data["tables"],dict) and set(data["tables"])==set(TABLES)
                and all(isinstance(rows,list) and rows and all(
                    isinstance(r["period"],str) and isinstance(r["values"],dict)
                    and set(r["values"])==set(TABLES[label]) for r in rows)
                    for label, rows in data["tables"].items())
                and isinstance(data["news"],list)
                and all(safe_url(n["url"]) and n["title"] for n in data["news"])
                and data["source"]=="Yahoo Finance / yfinance"):
            return data,age
    except (ValueError, KeyError, TypeError, OSError, AttributeError):
        pass
    return None,None


def fetch(symbol, *, refresh=False, directory=None, factory=ticker, breaker=YAHOO, timeout=10.):
    root = Path(directory or os.getenv("XTONY_CACHE_DIR",Path.home()/".cache"/"xtony"))
    path = root/(hashlib.sha256(symbol.encode()).hexdigest()+".json")
    old,age = _cached(path,symbol)
    if old and age < TTL and not refresh:
        return dict(old,cache="Hafıza",stale=False)
    fallback = old or dict(symbol=symbol, source="Yahoo Finance / yfinance", metrics={}, tables={},
                            news=[], fetched_utc=None)
    def failed(reason):
        return dict(fallback, stale=True, cache="Eski kayıt" if old else "Veri yok", errors=[reason])
    try:
        breaker.check()
    except RateLimited as e:
        return failed(str(e))
    if not _LOCK.acquire(blocking=False):
        return failed("Başka bir sorgu sürüyor.")
    future = None
    try:
        future = _POOL.submit(_fresh,symbol,factory,breaker,monotonic()+timeout)
        data = future.result(timeout=timeout)
        try:
            atomic_json(path,data,compact=True)
        except OSError:
            data["errors"]=["Yerel önbellek yazılamadı."]
        return dict(data,cache="Yeni sorgu",stale=False)
    except RateLimited:
        return failed("HTTP 429 · Sağlayıcı beklemeye alındı.")
    except TimeoutError:
        return failed("Zaman aşımı. Son veri korunuyor.")
    except Exception as e:
        # An incomplete income/balance/cash flow response cannot replace a good snapshot.
        return failed("Sorgu tamamlanamadı · "+type(e).__name__)
    finally:
        if future and not future.done():
            future.add_done_callback(lambda _: _LOCK.release())
        else:
            _LOCK.release()
