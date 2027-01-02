"""Single archived-source reconciliation, no repeated intraday or production query."""

import gzip
import html
import json
import re
import sys
from datetime import UTC, datetime
from hashlib import sha256
from urllib.request import urlopen

import bist_daily
from daily_measures import SOURCES
from feedback_store import digest
from minute_batch import batch
from shadow_execution.bars import december
from shadow_execution.capacity import dates

MISSING = {
    "2026-12-17": ["BAHKM.IS", "OZYSR.IS"],
    "2026-12-25": ["RTALB.IS"],
    "2026-12-31": ["KPEKS.IS", "INDES.IS", "NUHCM.IS", "YEOTK.IS", "CRFSA.IS"],
}


def history_requests(symbols):
    result = {}
    for day in dates("2026-12-31", 32):
        try:
            x = bist_daily.download(day)
            bars = {s: x["bars"][s] for s in symbols if s in x["bars"]}
            result[day] = dict(x, bars=bars)
            print(day, x["digest"][:10], len(bars), flush=True)
        except (OSError, ValueError, KeyError, IndexError) as exc:
            print(day, type(exc).__name__, str(exc)[:80])
    return result


def restrictions(symbols):
    reports = []
    for url in SOURCES:
        try:
            with urlopen(url, timeout=12) as response:
                if response.geturl().split("?")[0].rstrip("/") != url.rstrip("/"):
                    raise ValueError("redirect")
                body = response.read(4000001)
                time = response.headers["Date"]
            rows = []
            for tr in re.findall(
                r"<tr\b[^>]*>(.*?)</tr>",
                body.decode("utf-8"),
                re.IGNORECASE | re.DOTALL,
            ):
                text = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", tr)).split())
                dates_found = re.findall(r"\b\d{1,2}\.\d{1,2}\.\d{4}\b", text)
                if len(dates_found) != 2 or not text:
                    continue
                s = text.split()[0].removesuffix(".E") + ".IS"
                if s in symbols:
                    a, b = [
                        datetime.strptime(v, "%d.%m.%Y").date().isoformat()
                        for v in dates_found
                    ]
                    rows.append(
                        {"symbol": s, "start": a, "end": b, "detail": text[:300]}
                    )
            reports.append(
                {
                    "url": url,
                    "seen": time,
                    "sha256": sha256(body).hexdigest(),
                    "rows": rows,
                }
            )
            print(url, len(rows))
        except (OSError, ValueError, KeyError, IndexError) as exc:
            print(url, type(exc).__name__)
    return reports


def minutes():
    result = {}
    # Original multi-session windows for the three older mismatches, then the final session.
    for d, names in MISSING.items():
        lo, hi = {
            "2026-12-17": ("2026-12-16", "2026-12-23"),
            "2026-12-25": ("2026-12-24", "2026-12-30"),
        }.get(d, (d, d))
        plan = {lo: names, d: names, hi: names}
        rows = batch(plan, through=hi)[d]
        result[d] = rows
    return result


def main():
    archived = december()
    symbols = {s for x in archived for s in x["decision"]["symbols"]}
    data = minutes()
    for x in archived:
        d = x["day"]
        for r in x["rows"]:
            s = r["symbol"]
            if s in data.get(d, {}):
                b = data[d][s]
                print(
                    d,
                    s,
                    len(b),
                    r["proof"]["count"],
                    digest(b) == r["proof"]["sha256"],
                    b[-1:] or None,
                )
    out = {
        "minutes": data,
        "bulletins": history_requests(sorted(symbols)),
        "measures": restrictions(symbols),
        "retrieved": datetime.now(UTC).isoformat(),
    }
    with gzip.open(sys.argv[1], "wt") as file:
        json.dump(out, file, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
