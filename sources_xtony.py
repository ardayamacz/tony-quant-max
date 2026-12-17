"""Bounded read-only checks. A second close is not a substitute for an OHLCV bar."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from html.parser import HTMLParser
import json
import math
import re
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from market_rules import TZ

IS = "https://www.isyatirim.com.tr/_layouts/15/IsYatirim.Website/Common/"
DAILY = "https://www.parasal.net/hisse-senetleri"
MAX_BYTES = 6_000_000


def fetch(url):
    request = Request(url, headers={"User-Agent": "XTONY/8.3 (end-of-day research)"})
    with urlopen(request, timeout=6) as response:
        data = response.read(MAX_BYTES + 1)
        if not response.url.startswith("https://") or len(data) > MAX_BYTES:
            raise ValueError("Unexpected price response")
    return data.decode("utf-8-sig")


def one_price(values, key, price):
    v = float(price)
    if not math.isfinite(v) or v <= 0 or isinstance(price, bool):
        raise ValueError("Invalid price")
    if key in values and values[key] != v:
        raise ValueError("Conflicting duplicate")
    values[key] = v


def index_series(symbol, day):
    end = date.fromisoformat(day)
    url = IS + "ChartData.aspx/IndexHistoricalAll?" + urlencode(dict(
        period=1440, **{"from": (end - timedelta(days=56)).strftime("%Y%m%d000000")},
        to=end.strftime("%Y%m%d235959"), endeks=symbol.removesuffix(".IS")))
    rows = json.loads(fetch(url))["data"]
    prices = {}
    for stamp, value in rows:
        key = datetime.fromtimestamp(int(stamp) / 1000, TZ).date().isoformat()
        if key <= day:
            one_price(prices, key, value)
    return pd.Series(prices, dtype=float).sort_index(), url


def stock_close(symbol, day):
    code = symbol.removesuffix(".IS")
    end = date.fromisoformat(day)
    url = IS + "Data.aspx/HisseTekil?" + urlencode(dict(
        hisse=code, startdate=(end - timedelta(days=5)).strftime("%d-%m-%Y"),
        enddate=end.strftime("%d-%m-%Y")))
    prices = {}
    for row in json.loads(fetch(url))["value"]:
        if row["HGDG_HS_KODU"].strip().upper() != code:
            continue
        stamp = str(row["HGDG_TARIH"])
        if stamp[:10] in (day, end.strftime("%d-%m-%Y"), end.strftime("%d.%m.%Y"), end.strftime("%d/%m/%Y")):
            one_price(prices, day, row["HGDG_KAPANIS"])
    return prices[day], url


class Rows(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.cells, self.cell = [], [], None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.cells = []
        if tag in ("td", "th"):
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.cells.append(" ".join("".join(self.cell).split()))
            self.cell = None
        if tag == "tr" and self.cells:
            self.rows.append(self.cells)
            self.cells = []


def daily_closes(html, day):
    """A bulk cross-check only. Require the session in each row, not the page date."""
    table = Rows()
    table.feed(html)
    stamp = date.fromisoformat(day).strftime("%d.%m.%Y")
    prices, conflicts = {}, set()
    for cells in table.rows:
        if len(cells) < 4 or cells[-1] != stamp or not re.fullmatch("[A-Z0-9]{3,6}", cells[0]):
            continue
        code = cells[0] + ".IS"
        match = re.fullmatch(r"([0-9]+(?:\.[0-9]{3})*,[0-9]+)\s*(?:TL|₺)", cells[2])
        if match:
            try:
                one_price(prices, code, match[1].replace(".", "").replace(",", "."))
            except ValueError:
                conflicts.add(code)
    return {s: p for s, p in prices.items() if s not in conflicts}


def lookup(symbols, fn):
    def get(sym):
        try:
            return sym, fn(sym), None
        except Exception as exc:
            return sym, None, type(exc).__name__
    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(get, symbols))


def live_checks(day, benchmark, names, provider):
    """Target the benchmark and the radar shortlist. Never compare different sessions."""
    errors = {}
    try:
        bulk = daily_closes(fetch(DAILY), day)
    except Exception as exc:
        bulk = {}
        errors["bulk"] = type(exc).__name__
    targets = list(dict.fromkeys([benchmark, *names[:15]]))

    def check(sym):
        if sym == benchmark:
            frame, url = index_series(sym, day)
            return float(frame.loc[day]), url
        return stock_close(sym, day)

    refs = {}
    for sym, data, error in lookup(targets, check):
        if error:
            errors[sym] = error
        else:
            refs[sym] = data
    # A summary board can lag the auction. Never veto or overwrite a quote on that alone.
    same, review = [], []
    for sym, price in bulk.items():
        if sym not in provider:
            continue
        if abs(provider[sym] / price - 1) <= .002:
            same.append(sym)
        else:
            review.append(sym)
    return refs, dict(day=day, requested=targets, errors=errors, bulk_source=DAILY,
                      bulk_matches=len(same), bulk_review=sorted(review),
                      bulk_compared=len(same)+len(review), bulk_only_diagnostic=True)
