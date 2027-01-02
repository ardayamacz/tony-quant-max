"""One bounded, optional, post-close research batch. Never requested by the report."""

import gzip
import json
from pathlib import Path

from feedback_store import digest
from weighted_book import market, verify_day
from weighted_sim import minute_proof

from .capacity import ROOT


def december(root=ROOT):
    return [
        verify_day(root, d)
        for d in ("2026-12-" + str(n) for n in (16, 17, 18, 21, 22, 23, 24, 25, 28, 30, 31))
    ]


def valid_path(x, r, bars, official):
    if not bars or digest(bars) != r["proof"]["sha256"]:
        return False
    return minute_proof(x["day"], bars, official) == r["proof"]


def recover():
    from minute_batch import batch

    books = december()
    plan = {x["day"]: x["decision"]["symbols"] for x in books}
    data = batch(plan, through=max(plan))
    found = {}
    for x in books:
        d = x["day"]
        official = market(ROOT, d)["bars"]
        found[d] = {}
        for r in x["rows"]:
            s = r["symbol"]
            bars = data[d][s]
            if valid_path(x, r, bars, official[s]):
                found[d][s] = bars
            else:
                print("UNVERIFIED", d, s, len(bars))
    print("Identical archived paths", sum(map(len, found.values())), "/ 50")
    return found


if __name__ == "__main__":
    import sys

    with gzip.open(Path(sys.argv[1]), "wt") as out:
        json.dump(recover(), out, separators=(",", ":"))
