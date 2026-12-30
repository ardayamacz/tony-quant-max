"""Official THB end-of-day data. No conversion of raw quotes into adjusted prices."""

import csv
import math
from datetime import date, datetime, timezone
from hashlib import sha256
from io import BytesIO, TextIOWrapper
from urllib.request import urlopen
from zipfile import ZipFile

from market_rules import is_calendar_verified, trading_end

# Financial controls apply to new sessions. Older simulated orders stay as published.
CONTROL_START = "2026-12-25"
MAX_ZIP = 4_000_000
MAX_CSV = 24_000_000


def source(day):
    d = date.fromisoformat(day)
    if not trading_end(d) or not is_calendar_verified(d):
        raise ValueError("unverified BIST session")
    return f"https://www.borsaistanbul.com/data/thb/{d:%Y/%m}/thb{d:%Y%m%d}1.zip"


def parse(raw, day):
    """Read only the dated equity series from the bilingual bulletin in memory."""
    url = source(day)
    if len(raw) > MAX_ZIP:
        raise ValueError("oversize bulletin")
    bars = {}
    with ZipFile(BytesIO(raw)) as z:
        if len(z.infolist()) != 1:
            raise ValueError("ambiguous bulletin")
        f = z.infolist()[0]
        if f.filename.lower() != url.split("/")[-1][:-4] + ".csv" or f.file_size > MAX_CSV:
            raise ValueError("unexpected bulletin name or size")
        with z.open(f) as stream:
            rows = csv.reader(TextIOWrapper(stream, encoding="latin1"), delimiter=";")
            next(rows)
            header = next(rows)
            fields = [
                "TRADE DATE",
                "INSTRUMENT SERIES CODE",
                "INSTRUMENT GROUP",
                "GROSS SETTLEMENT",
                "SUSPENDED",
                "CORPORATE ACTION",
                "OPENING PRICE",
                "HIGHEST PRICE",
                "LOWEST PRICE",
                "CLOSING PRICE",
                "TOTAL TRADED VOLUME",
                "TRADED VOLUME AT OPENING SESSION",
                "TRADED VOLUME AT CLOSING SESSION",
                "REMAINING BID",
                "REMAINING ASK",
                "PREVIOUS LAST PRICE",
                "OPENING SESSION PRICE",
                "CLOSING SESSION PRICE",
            ]
            idx = [header.index(k) for k in fields]
            method = header.index("TRADING METHOD") if "TRADING METHOD" in header else None
            for row in rows:
                if not row:
                    continue
                dt, ticker, group, gross, suspended, action, *vals = (row[i].strip() for i in idx)
                if group != "EQT" or not ticker.endswith(".E"):
                    continue
                key = ticker[:-2] + ".IS"
                if (
                    dt != day
                    or key in bars
                    or gross not in ("0", "1")
                    or suspended not in ("0", "1")
                ):
                    raise ValueError("invalid bulletin identity or flags")
                nums = [float(x or 0) for x in vals]
                if not all(math.isfinite(v) and v >= 0 for v in nums):
                    raise ValueError("invalid bulletin price")
                bars[key] = dict(
                    zip(
                        ("o", "h", "l", "c", "v", "av", "cv", "bid", "ask", "prev", "ao", "cc"),
                        nums,
                    ),
                    gross=gross == "1",
                    suspended=suspended == "1",
                    action=action,
                    method=row[method].strip() if method is not None else None,
                )
    return dict(day=day, url=url, digest=sha256(raw).hexdigest(), bars=bars)


def download(day):
    with urlopen(source(day), timeout=12) as response:
        raw = response.read(MAX_ZIP + 1)
    result = parse(raw, day)
    if len(result["bars"]) < 400:
        raise ValueError("incomplete THB")
    result["seen"] = datetime.now(timezone.utc).isoformat()
    return result


def restriction(b, *, entry=True, exit=True):
    """Sufficient evidence for a price proxy only. A queue fill cannot be observed."""
    if (
        not b
        or b["v"] <= 0
        or not 0 < b["l"] <= min(b["o"], b["c"]) <= max(b["o"], b["c"]) <= b["h"]
    ):
        return "MISSING"
    if b["action"] or b["suspended"]:
        return "CORPORATE_OR_HALT"
    if entry and exit and b["gross"]:
        return "GROSS_SETTLEMENT"
    if (entry or exit) and b["h"] == b["l"]:
        return "LOCKED"
    if entry and (not b["av"] or b["ao"] != b["o"]):
        return "OPEN_UNVERIFIED"
    if exit and (not b["cv"] or b["cc"] != b["c"] or not b["bid"]):
        return "EXIT_UNVERIFIED"
    return None


def order_gate(bulletins, day, symbol, quote=None):
    # Recheck unbooked sessions as well, e.g. a blocked Dec 25 exit on a later rerun.
    if day < CONTROL_START and (not bulletins or day not in bulletins):
        return None
    market = (bulletins or {}).get(day, {})
    if market.get("day", day) != day:
        return "MISSING"
    b = market.get("bars", {}).get(symbol)
    reason = restriction(b)
    if reason:
        return reason
    if quote is not None and any(
        not math.isclose(quote[k], b[k[0]], abs_tol=0.0005, rel_tol=0.00001)
        for k in ("open", "high", "low", "close")
    ):
        return "PRICE_CONFLICT"
    return None
