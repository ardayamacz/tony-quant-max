"""Read-only auction and restriction diagnostics. No portfolio modifications."""
from collections import Counter
from pathlib import Path
import json

from feedback_store import digest, read
from sade_series import END, ROOT, lots, matched_count
from technical_radar import dates, load_panel

BOOK = ROOT / "output/xtony"


def totals(health):
    """Legacy blocked IDs include the reference. Accounts counts only the league."""
    names = health["blocked"]
    league = health["accounts"]
    n = len(names)
    ref = int("reference" in names)
    if len(set(names)) != n or not 0 <= n-ref <= league:
        raise ValueError("inconsistent account list")
    return dict(league_blocked=n-ref,league_total=league,reference_blocked=ref,
                total_blocked=n,total_accounts=league+1)


def breakdown(health, summary, paper):
    if not health["as_of"] == summary["as_of"] == paper["as_of"]:
        raise ValueError("unpaired account reports")
    rows = {s["strategy"]:s.get("blocked") for s in summary["scoreboard"]}
    if (len(rows) != len(summary["scoreboard"]) or len(rows)!=health["accounts"]
            or "reference" in rows):
        raise ValueError("ambiguous account identities")
    rows["reference"] = paper.get("blocked")
    if {s for s,v in rows.items() if v} != set(health["blocked"]):
        raise ValueError("blocked ID mismatch")
    causes = Counter((v["day"],v["reason"]) for v in rows.values() if v)
    result = []
    for (day,reason),n in sorted(causes.items()):
        ref=int(bool(rows["reference"]) and (day,reason)==(
            rows["reference"]["day"],rows["reference"]["reason"]))
        result.append(dict(day=day,reason=reason,league=n-ref,reference=ref))
    return result


def audit_day(root=BOOK):
    """Recheck only the fixed 30 December incidents against their own preceding closes."""
    from sade_panel import bulletin
    study = read(ROOT/"docs/research/sade-2026-12-30.json.gz")
    expected = study["source"]["markets"]
    health,summary,paper = [json.loads((root/(n+".json")).read_text())
                            for n in ("health","league_summary","paper_experimental")]
    if health["as_of"]!=END or digest(study["source"])!=study["source_hash"]:
        raise ValueError("requires the frozen December checkout")
    groups = breakdown(health,summary,paper)
    markets = {}
    for row in groups:
        day = row["day"]
        reason,s = row["reason"].split()
        ds = dates(day)
        markets.update(load_panel(root,day))
        for d in ds:
            if d not in markets:
                markets[d] = bulletin(d)
            m = markets[d]
            if not m or m["day"]!=d or m["digest"]!=expected[d]:
                raise ValueError("unverified THB "+d)
        before = [markets[d]["bars"].get(s) for d in ds[:-1]]
        count = matched_count(before)
        b = markets[day]["bars"][s]
        q=lots(b["o"])
        if count is None or q<=0:
            raise ValueError("missing auction data")
        row.update(symbol=s, decision=ds[-2], matches=count, would_exclude=count<18,
                   open_lots=int(b["av"]),close_lots=int(b["cv"]),order_lots=q,
                   remaining_bid=b["bid"],matched_open=b["ao"]==b["o"],matched_close=b["cc"]==b["c"],
                   reason_code=reason)
    return dict(as_of=END,counts=totals(health),groups=groups,source_hashes=dict(
        health=digest(health),summary=digest(summary),paper=digest(paper),
        markets={d:m["digest"] for d,m in markets.items()}))


if __name__=="__main__":
    report=audit_day()
    print("BLOCKS",json.dumps(dict(sha256=digest(report),data=report),allow_nan=False,sort_keys=True))
