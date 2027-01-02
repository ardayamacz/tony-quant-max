"""Separate ex ante policy vetoes from realized order evidence."""

from collections import Counter

from daily_measures import validate
from feedback_store import instant, read
from weighted_book import market

from .bars import december
from .capacity import ROOT, close_time


def blocked(root, signal, target, asof):
    p = root / "technical_v1" / f"picks-{signal}.json.gz"
    if not p.is_file():
        return None
    x = read(p)
    if x["target"] != target or x["day"] != signal or instant(x["recorded"]) > instant(asof):
        return None
    validate(x["measures"], signal, target, instant(x["recorded"]))
    return set(x["measures"]["blocked"])


def classify(s, bar, flags, veto):
    capacity = [f for f in flags if f in ("OPEN_CAPACITY", "CLOSE_CAPACITY")]
    method = bar.get("method")
    bans = []
    pending = []
    if method == "TF":
        bans.append("SINGLE_PRICE")
    elif method not in ("SI", "PY"):
        pending.append("METHOD_UNKNOWN")
    if bar.get("gross") is True:
        bans.append("GROSS")
    elif bar.get("gross") is not False:
        pending.append("GROSS_UNKNOWN")
    if veto is None:
        pending.append("VBTS_UNKNOWN")
    elif s in veto:
        bans.append("VBTS_POLICY")
    if bar.get("h") == bar.get("l") and bar.get("h") is not None:
        # A flat bar is not confirmation of the official execution method.
        bans.append("FLAT_BAR")
    if bar.get("suspended") or bar.get("action"):
        bans.append("SUSPENDED_OR_ACTION")
    if "EXIT_UNVERIFIED" in flags:
        pending.append("EXIT_UNKNOWN")
    return {
        "symbol": s,
        "method": method,
        "capacity": capacity,
        "policy": bans,
        "unknown": pending,
        "state": "BLOCKED" if bans or capacity else "UNVERIFIED" if pending else "NO_FLAG",
    }


def evidence(root=ROOT):
    rows = []
    for x in december(root):
        d = x["day"]
        signal = x["decision"]["signal"]
        restrictions = blocked(root, signal, d, close_time(signal))
        bars = market(root, d)["bars"]
        for r in x["rows"]:
            s = r["symbol"]
            rows.append(
                dict(
                    day=d,
                    archived_flags=r["flags"],
                    **classify(s, bars[s], r["flags"], restrictions),
                )
            )
    return {
        "rows": rows,
        "flagged": sum(bool(t["archived_flags"]) for t in rows),
        "states": dict(Counter(t["state"] for t in rows)),
        "codes": dict(
            Counter(
                code for t in rows for key in ("policy", "capacity", "unknown") for code in t[key]
            )
        ),
    }
