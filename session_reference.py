"""Cash-period comparators from sealed daily evidence, with optional dated TLREF input."""

from datetime import date
from math import prod, isfinite
from pathlib import Path
from feedback_store import read, digest, window
from market_rules import prior_session, trading_end
from selection_watch import load, write


def compare(root, annual=None):
    cash = load(root / "decision_watch.json")["cash"]
    if cash["status"] != "PROXY":
        return None
    rows = []
    for v in cash["daily"]:
        day = v["day"]
        price = read(root / "feedback_v1" / f"market-{day}.json.gz")
        if price["day"] != day or not price.get("benchmark"):
            return None
        o, c = price["benchmark"]
        if not isfinite(o) or not isfinite(c) or min(o, c) <= 0:
            raise ValueError("invalid benchmark")
        prior = prior_session(date.fromisoformat(day))
        hours = (trading_end(date.fromisoformat(day)) - 600) / 60
        r = (annual or {}).get(prior)
        rows.append(
            dict(
                day=day,
                open=o,
                close=c,
                benchmark=c / o - 1,
                quote_day=prior,
                annual=r,
                hours=hours,
                cash_estimate=r * hours / 24 / 365 if r is not None else None,
            )
        )
    if (
        len(rows) != 5
        or [x["day"] for x in rows] != [cash["start"]] + window(cash["start"], 4)
        or rows[-1]["day"] != cash["end"]
    ):
        raise ValueError("calendar mismatch")
    ix = prod(1 + i["benchmark"] for i in rows) - 1
    rf = (
        prod(1 + i["cash_estimate"] for i in rows) - 1
        if all(i["annual"] is not None for i in rows)
        else None
    )
    return dict(
        day=cash["end"],
        start=cash["start"],
        balance=cash["balance"],
        account=digest(cash),
        net=cash["net"],
        sessions=rows,
        benchmark=ix,
        benchmark_gap=cash["net"] - ix,
        tlref=rf,
        tlref_gap=cash["net"] - rf if rf is not None else None,
    )


if __name__ == "__main__":
    import sys
    from strategy_lab import tlref
    from hashlib import sha256

    folder = Path(sys.argv[1])
    values = {k: v * 365 for k, v in tlref(folder).items()}
    result = compare(Path("output/xtony"), values)
    result.update(
        source="TLREFORANI_D.zip",
        sha256=sha256((folder / "TLREFORANI_D.zip").read_bytes()).hexdigest(),
    )
    write(Path(sys.argv[2]), result)
