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


TLREF = "https://www.borsaistanbul.com/datum/TLREFORANI_D.zip"


def dated_reference(root, fetch=None):
    """Prior-session quote only. Record actual observation time, never impute."""
    from hashlib import sha256
    from tempfile import TemporaryDirectory
    from urllib.request import urlopen
    from zipfile import ZipFile
    from strategy_lab import tlref
    from feedback_store import utc

    reference = compare(root)
    if not reference:
        print("::warning::TLREF | Kontrol hesabı KAYIT YOK")
        return None
    try:
        with (fetch or urlopen)(TLREF, timeout=8) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError("oversize TLREF source")
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "TLREFORANI_D.zip"
            f.write_bytes(raw)
            with ZipFile(f) as z:
                if len(z.infolist()) != 1 or z.infolist()[0].file_size > 8_000_000:
                    raise ValueError("unexpected TLREF archive")
            rates = tlref(f.parent)
        dates = {r["quote_day"] for r in reference["sessions"]}
        annual = {d: rates[d] * 365 for d in dates if d in rates and isfinite(rates[d])}
        reference = compare(root, annual)
        reference.update(source=TLREF, sha256=sha256(raw).hexdigest(), observed=utc())
    except Exception as e:
        reference.update(source=TLREF, error=type(e).__name__, observed=utc())
        print("::warning::TLREF |", type(e).__name__)
    missing = [r["quote_day"] for r in reference["sessions"] if r["annual"] is None]
    if missing:
        print("::warning::TLREF | KAYIT YOK", ",".join(missing))
    return reference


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
