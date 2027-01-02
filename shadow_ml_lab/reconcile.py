"""Bounded offline check of two existing artifacts. No ledger writes."""

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from daily_measures import SOURCES
from feedback_store import digest
from shadow_execution.bars import december, valid_path
from shadow_execution.capacity import ROOT
from shadow_follow.history import NOTICES
from weighted_book import market

from .exits import study

REFERENCE = "2e62155f9daed464eef56e1efb6884c92cc34d3bfc53ef5c0e20f56505edf5b5"
REVIEW = "b682546fc4ca40f5ab398bf5258a5b26f01e67411b2b4f969971c5401963b4da"


def source(file, expected):
    payload = Path(file).read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("wrong research input")
    return json.loads(gzip.decompress(payload))


def method(original, checked, s):
    old = original["bars"][s]
    new = checked["bars"][s]
    if (
        not all(original[k] == checked[k] for k in ("day", "url", "digest"))
        or any(new.get(k) != v for k, v in old.items())
        or not new.get("method")
    ):
        raise ValueError("bulletin mismatch")
    return new["method"]


def summary(result):
    return {
        k: result[k]
        for k in (
            "paths",
            "without_path",
            "stops",
            "stops_with_later_trades",
            "observed_regain",
            "regain_net_positive",
            "regain_no_flag",
            "cohorts",
            "coverage",
        )
    }


def check(paths, evidence, root=ROOT):
    first = source(paths, REFERENCE)
    audit = source(evidence, REVIEW)
    base = study(root, first)
    before = {(r["day"], r["symbol"]): r["execution"]["state"] for r in base["details"]}
    verified, failed, methods = [], [], Counter()
    reports = audit["measures"]
    if {m["url"] for m in reports} != set(SOURCES) or len(reports) != len(SOURCES):
        raise ValueError("wrong restriction sources")
    kap = {}
    later = Counter()
    for x in december(root):
        day = x["day"]
        original = market(root, day)
        same = audit["bulletins"][day]
        for r in x["rows"]:
            s = r["symbol"]
            methods[method(original, same, s)] += 1
            if before[day, s] == "UNVERIFIED":
                refs = [
                    code for sym, lo, hi, code in NOTICES if sym + ".IS" == s and lo <= day <= hi
                ]
                if refs:
                    kap[day + "/" + s] = refs
                notices = sum(
                    any(
                        rec["symbol"] == s and rec["start"] <= day <= rec["end"]
                        for rec in m["rows"]
                    )
                    for m in reports
                )
                later[str(notices)] += 1
            if s in first.get(day, {}):
                continue
            series = audit["minutes"].get(day, {}).get(s)
            if valid_path(x, r, series, original["bars"][s]):
                verified.append([day, s])
                first.setdefault(day, {})[s] = series
            else:
                failed.append([day, s])
    combined = study(root, first)
    if combined["coverage"] != base["coverage"] or combined["all_price"] != base["all_price"]:
        raise ValueError("retroactive change to fixed sample")
    body = {
        "kind": "RESEARCH_ONLY",
        "runs": [53219357492, 53277049217],
        "inputs": [REFERENCE, REVIEW],
        "retrieved": audit["retrieved"],
        "original": summary(base),
        "expanded": summary(combined),
        "new_matching_paths": verified,
        "unmatched": failed,
        "method_rechecked": dict(methods),
        "later_reports_among_unverified": dict(later),
        "retrospective": {
            "restricted": len(kap),
            "still_uncertain": base["coverage"]["states"]["UNVERIFIED"] - len(kap),
            "notice_ids": kap,
        },
        "historical_control_changes": 0,
        "events": combined["recovery_details"],
    }
    return {"data": body, "sha256": digest(body)}


if __name__ == "__main__":
    import sys

    print(
        json.dumps(
            check(*sys.argv[1:]), indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False
        )
    )
