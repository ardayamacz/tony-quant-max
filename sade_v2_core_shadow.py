"""Isolated next-open SHADOW. Smoke and study can never write a forward observation."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from feedback_store import digest, freeze, read, utc
from sade_v2.book import archive, close, decision, gate
from sade_v2.exits import HORIZONS, SLIPS, WEIGHTS
from sade_v2.metrics import study
from sade_v2.signals import MODELS, load_db

BASE = Path(__file__).resolve().parent
LEDGER = "sade_v2_shadow/observations"


def brief(book):
    return {k: book[k] for k in ("day", "kind", "mode", "promoted", "run", "regime",
            "universe", "db_symbols", "eligible", "excluded", "DATA_ANOMALY", "controls",
            "gate", "picks", "targets", "audit")} | {"sha256": digest(book)}


def check(book):
    if book["promoted"] or set(book["picks"]) != set(MODELS):
        raise ValueError("model or promotion error")
    for name, slots in book["picks"].items():
        names = [r["symbol"] for r in slots]
        if len(set(names)) != len(names) or len(names) > 5:
            raise ValueError("invalid top five")
        if name == "SADE-2-NOGAP" and set(names) & set(book["audit"]["gap_excluded"]):
            raise ValueError("overnight leak")
        for slot in slots:
            s = slot["symbol"]
            d = slot["stops"]
            if ("excluded" in book["rows"][s] or s in book["DATA_ANOMALY"]
                    or book["rows"][s]["bars"] < 100
                    or d["DISASTER_STOP_8PCT"] != .08 or d["DISASTER_STOP_6PCT"] != .06
                    or not .03 <= d["ATR_STOP_2X_HOLD"] <= .12):
                raise ValueError("invalid stop or symbol: " + s)


def smoke(source, db, out):
    root = source/"output/xtony"
    day = json.loads((root/"feedback.json").read_bytes())["day"]
    book = decision(root, db, day, utc(), "SMOKE")
    book["gate"] = gate([], book["adaptive_days"])
    check(book)
    if day == "2026-12-31":
        old = read(root/"sade_shadow_v1"/f"picks-{day}.json.gz")
        singles = Counter(r["failed"][0] for r in old["rows"] if len(r["failed"]) == 1)
        if (old["eligible"] != 0 or old["picks"]["SADE-1"]
                or singles != {"MACD": 9, "NO_CROSS": 26, "LIQUIDITY_18_20": 2}
                or "DUNYH.IS" not in book["DATA_ANOMALY"]
                or not all("VBTS" in v for v in book["controls"]["BASE-3"].values())
                or "GROSS_SETTLEMENT" not in book["controls"]["BASE-3"]["DMRGD.IS"]
                or any(len(x) != 5 for x in book["picks"].values())):
            raise ValueError("December control mismatch")
        book["control_single_failures"] = dict(singles)
    summary = brief(book)
    print("COVERAGE", day, book["universe"], book["db_symbols"], book["eligible"], book["excluded"])
    print("DATA_ANOMALY", sorted(book["DATA_ANOMALY"]))
    for m, slots in book["picks"].items():
        print(m, [(x["symbol"], round(x["stops"]["ATR_STOP_2X_HOLD"]*100, 4),
                   x["capacity"]["10000"]) for x in slots])
    print("CONTROL", book["controls"], book["gate"])
    if out:
        out.mkdir(parents=True, exist_ok=True)
        freeze(out/"smoke.json.gz", book)
        with (out/"summary.json").open("x") as f:
            json.dump(summary, f, allow_nan=False, indent=2)
    return book


def historical(source, db, out):
    cfg = json.loads((source/"config.json").read_bytes())
    prices = load_db(db, "2018-01-01", "2026-12-31")
    report = study(prices, cfg["benchmark"])
    if (report["end"] != "2026-12-31" or not report["start"].startswith("2018-")
            or len(report["series"]) != len(HORIZONS)*len(MODELS)*len(WEIGHTS)*len(SLIPS)):
        raise ValueError("incomplete study")
    print("CALENDAR", report["calendar_excluded"], "thin days", len(report["thin_sessions"]),
          "widespread input gaps", list(report["source_gaps"].items())[:15])
    print("STUDY", report["start"], report["end"], report["symbols"], report["days"],
          len(report["series"]), report["kind"])
    for key, item in report["series"].items():
        if key.startswith("10/SADE-2-CORE-V2/") and key.endswith("/10"):
            stats = item["all"]
            print(key, {k: stats[k] for k in ("n","missing","cagr","sharpe","max_dd","win")},
                  "observed_only", stats.get("observed_only"))
    if out:
        out.mkdir(parents=True, exist_ok=True)
        freeze(out/"study.json.gz", report)
        with (out/"study.json").open("x") as f:
            json.dump(report, f, allow_nan=False, separators=(",", ":"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["smoke", "study", "close", "verify"])
    parser.add_argument("--source", type=Path, default=BASE)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--journal", type=Path, default=BASE)
    parser.add_argument("--day")
    parser.add_argument("--main-sha")
    parser.add_argument("--code-sha")
    a = parser.parse_args()
    db = a.db or a.source/"data/market.sqlite"
    home = a.journal/LEDGER
    if a.task == "smoke":
        smoke(a.source, db, a.out)
    elif a.task == "study":
        historical(a.source, db, a.out)
    elif a.task == "close":
        if not a.day or not all(re.fullmatch("[a-f0-9]{40}", v or "")
                                for v in (a.main_sha, a.code_sha)):
            parser.error("close requires day, code SHA and pinned input SHA")
        book = close(a.source/"output/xtony", db, home, a.day, a.main_sha, a.code_sha)
        check(book)
        print(book["day"], book["gate"], digest(book))
    else:
        books, head = archive(home)
        for book in books.values():
            check(book)
        print("SADE-2 verified", len(books), head)


if __name__ == "__main__":
    main()
