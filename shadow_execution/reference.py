"""Optional read-only check against the user's audit. Never used to train."""
from hashlib import sha256
from zipfile import ZipFile
from xml.etree import ElementTree as ET
from datetime import date,timedelta

IDENTITY="8173fedc30f9308dbbe137b42228da082272e0d71fa2c32fa8ac853246f59e2b"

def sheet(path,index):
    if sha256(path.read_bytes()).hexdigest()!=IDENTITY:
        raise ValueError("expected the original audit, version 0")
    with ZipFile(path) as f:
        strings=["".join(t.itertext()) for t in ET.fromstring(f.read("xl/sharedStrings.xml"))]
        cells={}
        for c in ET.fromstring(f.read("xl/worksheets/sheet%d.xml"%index)).iterfind(".//{*}c"):
            val=c.findtext("{*}v")
            if val is not None:
                cells[c.attrib["r"]]=strings[int(val)] if c.get("t")=="s" else val
        return cells

def day(s):
    return str(date(1899,12,30)+timedelta(days=int(s)))

def check_capacity(path,matrix):
    c=sheet(path,3)
    values={c[f"B{i}"]+".IS":[int(c[k+str(i)]) for k in "CDEFGH"] for i in range(15,213)}
    if len(values)!=198 or values!=matrix:
        raise ValueError("per-symbol matrix does not match workbook")
    return len(values)*6
