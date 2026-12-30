"""Read-only, dated trading restrictions. The evidence stays inside the daily record."""
import html
import re
from datetime import datetime
from email.utils import parsedate_to_datetime
from hashlib import sha256
from urllib.request import urlopen

from feedback_store import instant, utc
from market_rules import TZ

SOURCES = ("https://gedik.com/analiz/hisse-senetleri/tedbir-kapsamindaki-pay-senetleri",
           "https://e-borsa.net/market/restricted")
MAX_BYTES = 4_000_000


def parse(raw, day, target):
    if not raw or len(raw)>MAX_BYTES:
        raise ValueError("empty or excessive VBTS response")
    table = raw.decode("utf-8")
    records = []
    for tr in re.findall(r'<tr\b[^>]*>(.*?)</tr>',table,re.I|re.S):
        text = " ".join(html.unescape(re.sub(r"<[^>]+>", " ",tr)).split())
        dates = re.findall(r"\b\d{1,2}\.\d{1,2}\.\d{4}\b",text)
        if not dates:
            if "EVET" in text or "Dönem " in text:
                raise ValueError("missing restriction dates")
            continue
        symbol = text.split()[0]
        if not re.fullmatch(r"[A-Z0-9]{3,7}(?:\.E)?",symbol) or len(dates)!=2:
            raise ValueError("invalid restriction row")
        start,end = [datetime.strptime(t,"%d.%m.%Y").date().isoformat() for t in dates]
        if end<start:
            raise ValueError("reversed measure dates")
        records.append((symbol.removesuffix(".E")+".IS",start,end))
    active = sorted({s for s,start,end in records if start<=target and end>=day})
    if not active or len(active)<5 or len(records)>1500:
        raise ValueError("missing or incomplete restriction table")
    return active


def collect(day,target):
    inputs = []
    blocked = set()
    for url in SOURCES:
        try:
            with urlopen(url,timeout=8) as r:
                if r.geturl().split("?")[0].rstrip("/") != url.rstrip("/"):
                    raise ValueError("unexpected restriction source")
                date_sent = parsedate_to_datetime(r.headers["Date"])
                if date_sent.astimezone(TZ).date().isoformat()!=day:
                    raise ValueError("stale restriction response")
                data = r.read(MAX_BYTES+1)
            active = parse(data,day,target)
            inputs.append(dict(url=url,seen=utc(),sha256=sha256(data).hexdigest(),active=active))
            blocked.update(active)
        except Exception as exc:
            print("::warning::Restriction source",url,type(exc).__name__,str(exc)[:80])
    if not inputs:
        raise ValueError("PENDING: VBTS list unconfirmed")
    print("VBTS coverage",len(inputs),len(blocked))
    return dict(day=day,target=target,sources=inputs,blocked=sorted(blocked))


def validate(book,day,target,clock):
    if not book or (book["day"],book["target"])!=(day,target) or not book["sources"]:
        raise ValueError("PENDING: missing VBTS")
    found = set()
    for source in book["sources"]:
        stamp = instant(source["seen"])
        if (source["url"] not in SOURCES or stamp>clock or stamp.astimezone(TZ).date().isoformat()!=day
                or not re.fullmatch("[0-9a-f]{64}",source["sha256"]) or len(set(source["active"]))<5):
            raise ValueError("unverified VBTS source")
        found.update(source["active"])
    if sorted(found)!=book["blocked"]:
        raise ValueError("inconsistent VBTS union")
