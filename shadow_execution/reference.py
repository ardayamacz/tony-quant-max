"""Optional read-only check against the user's audit. Never used to train."""

from datetime import date, timedelta
from hashlib import sha256
from xml.etree import ElementTree as ET
from zipfile import ZipFile

IDENTITY = "8173fedc30f9308dbbe137b42228da082272e0d71fa2c32fa8ac853246f59e2b"


def sheet(path, index):
    if sha256(path.read_bytes()).hexdigest() != IDENTITY:
        raise ValueError("expected the original audit, version 0")
    with ZipFile(path) as f:
        strings = ["".join(t.itertext()) for t in ET.fromstring(f.read("xl/sharedStrings.xml"))]
        cells = {}
        for c in ET.fromstring(f.read(f"xl/worksheets/sheet{index}.xml")).iterfind(".//{*}c"):
            val = c.findtext("{*}v")
            if val is not None:
                cells[c.attrib["r"]] = strings[int(val)] if c.get("t") == "s" else val
        return cells


def day(s):
    return str(date(1899, 12, 30) + timedelta(days=int(s)))


def check_capacity(path, matrix):
    c = sheet(path, 3)
    values = {c[f"B{i}"] + ".IS": [int(c[k + str(i)]) for k in "CDEFGH"] for i in range(15, 213)}
    if len(values) != 198 or values != matrix:
        raise ValueError("per-symbol matrix does not match workbook")
    return len(values) * 6


def check_positions(path, rows):
    c = sheet(path, 2)
    if len(rows) != 50:
        raise ValueError("position count")
    for i, r in enumerate(rows, 10):
        key = str(i)
        if (
            r["day"] != day(c["B" + key])
            or r["symbol"] != c["C" + key] + ".IS"
            or any(
                abs(float(c[col + key]) - r[field] / scale) > 1e-10
                for col, field, scale in [
                    ("E", "weight", 100),
                    ("F", "entry", 1),
                    ("G", "close", 1),
                    ("I", "gross", 1),
                    ("J", "archive_net", 1),
                ]
            )
            or bool(r["flags"]) != (c["N" + key] != "Yok")
        ):
            raise ValueError(f"mismatch at row {i}")
    return len(rows)


def check_filter(path, x):
    c = sheet(path, 4)
    if not all(
        int(c[k]) == x[field]
        for k, field in [
            ("D21", "affected"),
            ("E21", "won"),
            ("D22", "exclusive"),
            ("D23", "recovered"),
            ("F23", "lost"),
        ]
    ):
        raise ValueError("filter totals differ")
    data = {(z["day"], r["symbol"]): r for z in x["cases"] for r in z["extra40"]}
    for i in range(29, 38):
        t = str(i)
        r = data[day(c["B" + t]), c["C" + t] + ".IS"]
        amount = c.get("H" + t)
        if (
            int(c["E" + t]) != r["rank"]
            or (amount is None) != (r["net"] is None)
            or (amount is not None and abs(float(amount) - r["net"]) > 1e-10)
        ):
            raise ValueError("unexpected band")
    return len(data)
