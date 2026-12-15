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
