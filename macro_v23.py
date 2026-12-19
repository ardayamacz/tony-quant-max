"""V2.3 public macro observations. No API keys, no trading inputs."""
import csv,io,json,math
from datetime import datetime,timezone,date,timedelta
from urllib.request import Request,urlopen
from urllib.parse import urlencode
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

FRED={"DGS10":"US Treasury 10Y (%)","DGS2":"US Treasury 2Y (%)","VIXCLS":"VIX (index)","DCOILBRENTEU":"Brent (USD/barrel)","DTWEXBGS":"Broad USD index (not DXY)","SP500":"S&P 500 close","FEDFUNDS":"Effective federal funds rate (%)"}
def fetch(url):
    req=Request(url,headers={"User-Agent":"TONY personal research/2.3","Accept":"text/csv,application/xml,text/xml,*/*"})
    with urlopen(req,timeout=12) as r:
        raw=r.read(2_000_001)
    if len(raw)>2_000_000:raise ValueError("response exceeds size limit")
    return raw
def parse_fred(raw,series):
    rows=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    out=[]
    for r in rows:
        d=r.get("observation_date") or r.get("DATE")
        try:
            d=date.fromisoformat(d).isoformat();v=float(r[series])
        except (ValueError,TypeError,KeyError):continue
        if math.isfinite(v):out.append((d,v))
    if not out:raise ValueError("No valid observations")
    return sorted(out)
def parse_tcmb(raw):
    root=ET.fromstring(raw)
    d=datetime.strptime(root.attrib["Tarih"],"%d.%m.%Y").date().isoformat()
    out=[]
    for item in root.findall("Currency"):
        code=item.attrib.get("CurrencyCode")
        if code not in ("USD","EUR","GBP"):continue
        unit=float(item.findtext("Unit"));buy=float(item.findtext("ForexBuying"));sell=float(item.findtext("ForexSelling"))
        if min(unit,buy,sell)<=0 or not all(map(math.isfinite,(unit,buy,sell))):raise ValueError("Invalid TCMB quote")
        out.append({"series":code+"TRY","day":d,"buy":buy/unit,"sell":sell/unit,"unit":"TRY per currency unit","source":"https://www.tcmb.gov.tr/kurlar/today.xml"})
    if len(out)!=3:raise ValueError("Expected USD/EUR/GBP")
    return out
def collect(db):
    db.execute("CREATE TABLE IF NOT EXISTS macro_vintages (fetched TEXT NOT NULL, series TEXT NOT NULL, day TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(fetched,series,day))")
    now=datetime.now(timezone.utc).isoformat();today=datetime.now(ZoneInfo("Europe/Istanbul")).date()
    result={"generated_utc":now,"observations":[],"errors":[],"limitations":["Observations may be delayed or revised; not point-in-time historical training data","TCMB indicative rates are not executable prices","No paid feeds or inferred missing values"]}
    for key,label in FRED.items():
        url="https://fred.stlouisfed.org/graph/fredgraph.csv?"+urlencode({"id":key,"cosd":(today-timedelta(days=180)).isoformat()})
        try:
            rows=parse_fred(fetch(url),key)
            d,v=rows[-1]
            if date.fromisoformat(d)>today:raise ValueError("Future observation")
            p={"series":key,"label":label,"day":d,"value":v,"previous_day":rows[-2][0] if len(rows)>1 else None,"previous_value":rows[-2][1] if len(rows)>1 else None,"source":url}
            result["observations"].append(p)
        except Exception as e:result["errors"].append({"series":key,"source":url,"error":str(e)[:200]})
    try:
        fx=parse_tcmb(fetch("https://www.tcmb.gov.tr/kurlar/today.xml"))
        if any(date.fromisoformat(x["day"])>today for x in fx):raise ValueError("Future observation")
        result["observations"].extend(fx)
    except Exception as e:result["errors"].append({"series":"TCMB_FX","source":"https://www.tcmb.gov.tr/kurlar/today.xml","error":str(e)[:200]})
    for p in result["observations"]:
        p["age_days"]=(today-date.fromisoformat(p["day"])).days
        db.execute("INSERT OR IGNORE INTO macro_vintages VALUES (?,?,?,?)",(now,p["series"],p["day"],json.dumps(p,allow_nan=False)))
    db.commit();return result


FRANKFURTER_URL = "https://api.frankfurter.app/latest?from=USD&to=TRY,EUR"


def parse_frankfurter(raw):
    """Parse keyless ECB Frankfurter USD->TRY,EUR FX snapshot (secondary/fallback provider)."""
    payload = json.loads(raw.decode("utf-8"))
    day = date.fromisoformat(payload["date"]).isoformat()
    rates = payload.get("rates") or {}
    out = []
    if "TRY" in rates and math.isfinite(float(rates["TRY"])) and float(rates["TRY"]) > 0:
        out.append({"series": "USDTRY_ECB", "day": day, "value": float(rates["TRY"]), "unit": "TRY per USD", "source": FRANKFURTER_URL})
    if "EUR" in rates and "TRY" in rates and float(rates["EUR"]) > 0:
        eur_try = float(rates["TRY"]) / float(rates["EUR"])
        out.append({"series": "EURTRY_ECB", "day": day, "value": round(eur_try, 6), "unit": "TRY per EUR", "source": FRANKFURTER_URL})
    if not out:
        raise ValueError("No valid Frankfurter FX rates")
    return out


def cross_validate_fx(tcmb_rows, ecb_rows, max_rel_diff=0.02):
    """Cross-check TCMB vs ECB Frankfurter USD/TRY WITHOUT silently merging incompatible quotes."""
    t_usd = next((r for r in (tcmb_rows or []) if r.get("series") == "USDTRY"), None)
    e_usd = next((r for r in (ecb_rows or []) if r.get("series") == "USDTRY_ECB"), None)
    if t_usd is None and e_usd is None:
        return {"status": "UNAVAILABLE", "primary": None, "fallback_used": False, "rel_diff_pct": None}
    if t_usd is None:
        return {"status": "FALLBACK_ECB_ACTIVE", "primary": "FRANKFURTER_ECB", "fallback_used": True, "value": e_usd["value"], "day": e_usd["day"], "rel_diff_pct": None}
    t_mid = (float(t_usd["buy"]) + float(t_usd["sell"])) / 2.0
    if e_usd is None:
        return {"status": "PRIMARY_TCMB_ONLY", "primary": "TCMB", "fallback_used": False, "value": round(t_mid, 6), "day": t_usd["day"], "rel_diff_pct": None}
    rel = abs(t_mid - float(e_usd["value"])) / max(t_mid, 1e-9)
    return {
        "status": "VALIDATED_MATCH" if rel <= max_rel_diff else "DIVERGENCE_WARNING",
        "primary": "TCMB",
        "secondary": "FRANKFURTER_ECB",
        "fallback_used": False,
        "tcmb_mid": round(t_mid, 6),
        "ecb_usdtry": round(float(e_usd["value"]), 6),
        "rel_diff_pct": round(rel * 100.0, 3),
        "day": t_usd["day"],
    }


def collect_fx_with_failover(timeout=12):
    """Fetch TCMB (primary) and Frankfurter ECB (secondary/failover) with cross-validation & health metrics."""
    import time as _time
    health = []
    tcmb_rows, ecb_rows = [], []

    t0 = _time.time()
    try:
        req = Request("https://www.tcmb.gov.tr/kurlar/today.xml", headers={"User-Agent": "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)", "Accept": "application/xml,text/xml,*/*"})
        with urlopen(req, timeout=timeout) as r:
            raw = r.read(2_000_000)
        tcmb_rows = parse_tcmb(raw)
        health.append({"provider": "TCMB_TODAY_XML", "role": "PRIMARY_FX", "status": "OK", "latency_ms": round((_time.time() - t0) * 1000, 1), "cost_tl": 0.0, "rows": len(tcmb_rows)})
    except Exception as exc:
        health.append({"provider": "TCMB_TODAY_XML", "role": "PRIMARY_FX", "status": "ERROR", "latency_ms": round((_time.time() - t0) * 1000, 1), "cost_tl": 0.0, "error": str(exc)[:120]})

    t1 = _time.time()
    try:
        req = Request(FRANKFURTER_URL, headers={"User-Agent": "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)", "Accept": "application/json"})
        with urlopen(req, timeout=timeout) as r:
            raw = r.read(200_000)
        ecb_rows = parse_frankfurter(raw)
        health.append({"provider": "FRANKFURTER_ECB", "role": "SECONDARY_FX_FAILOVER", "status": "OK", "latency_ms": round((_time.time() - t1) * 1000, 1), "cost_tl": 0.0, "rows": len(ecb_rows)})
    except Exception as exc:
        health.append({"provider": "FRANKFURTER_ECB", "role": "SECONDARY_FX_FAILOVER", "status": "ERROR", "latency_ms": round((_time.time() - t1) * 1000, 1), "cost_tl": 0.0, "error": str(exc)[:120]})

    validation = cross_validate_fx(tcmb_rows, ecb_rows)
    return {
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "validation": validation,
        "provider_health": health,
        "tcmb_rows": tcmb_rows,
        "ecb_rows": ecb_rows,
    }


def fetch_frankfurter_fx(timeout=12):
    """Backward-compatible wrapper returning Frankfurter ECB FX rows."""
    return collect_fx_with_failover(timeout=timeout)["ecb_rows"]
