"""A dated reconstruction for a missed publication, outside all decision ledgers."""
from datetime import date
import json
from pathlib import Path
from types import SimpleNamespace

from bist_daily import source
from feedback_store import digest, freeze, instant, read, utc
from market_rules import TZ, next_session, prior_session

ORIGIN = "RETROSPECTIVE_REPLAY"


def book_path(root, day):
    day = date.fromisoformat(day).isoformat()
    return root / "replay_v1" / (day + ".json.gz")


def recheck_path(root, day):
    return book_path(root, day).with_name(day + "-recheck.json.gz")


def unverified(book):
    return {r["symbol"] for r in book["rows"] if "not_fresh" in r["failed"]}


def validate_extension(first, second):
    if (second["previous"] != digest(first)
            or any(first[k] != second[k] for k in ("window", "thb", "weights", "rules", "universe", "benchmark"))
            or instant(second["generated_utc"]) <= instant(first["generated_utc"])
            or not unverified(second) < unverified(first)):
        raise ValueError("unlinked replay recheck")
    return second


def latest(root, day):
    first = verify(read(book_path(root, day)), day)
    extra = recheck_path(root, day)
    if not extra.exists():
        return first
    return validate_extension(first, verify(read(extra), day))


def needs_panel(root, day, ref):
    if recheck_path(root, day).exists() or not missing(root, day):
        return False
    if not book_path(root, day).exists():
        return True
    first = latest(root, day)
    return bool(ref and ref["matched"] > first["fresh_equities"] and ref["bulletin"] == first["thb"])


def missing(root, day):
    if (root / "feedback_v1" / f"prediction-{day}.json.gz").exists():
        return False
    archive = json.loads((root / "archive.json").read_text(encoding="utf-8"))
    history = json.loads((root / "history.json").read_text(encoding="utf-8"))
    return day not in archive["actual"] and not any(
        row["session"] == day for row in history["baskets"])


def reconstruct(day, symbols, benchmark, frames, bulletin, stamp):
    """Only accept the already verified prior-day panel, before today's bars are read."""
    from archive_xtony import snapshot
    import xtony

    days = [day]
    for _ in range(61):
        days.append(prior_session(date.fromisoformat(days[-1])))
    calendar = days[::-1]
    present = set(frames) - {benchmark}
    target = next_session(date.fromisoformat(day))
    if (not symbols or len(set(symbols)) != len(symbols) or benchmark in symbols
            or benchmark not in frames or not present.issubset(symbols)
            or len(present) < .9 * len(symbols)
            or instant(stamp).astimezone(TZ).date().isoformat() != target
            or any(list(frame.index) != calendar for frame in frames.values())):
        raise ValueError("invalid replay dates or coverage")
    core = SimpleNamespace(CFG=dict(symbols=symbols, benchmark=benchmark), load=lambda db, s: db[s])
    report = dict(generated_utc=stamp, mode=ORIGIN,
                  quality=dict(benchmark_last_bar=day, benchmark_fresh=True,
                               fresh_fetch_equities=len(present)),
                  fetch_log=[dict(symbol=s, status="ok") for s in present],
                  audit=dict(reference_check=dict(rows=[dict(symbol=s, match=True) for s in present])))
    trace = {}
    result = xtony.radar(frames, core, report, decisions=trace)
    if result["status"] not in ("CANDIDATES", "NO_QUALIFYING_CANDIDATES"):
        raise ValueError("invalid replay benchmark")
    # Keep every rejection and the signal close for future price continuity checks.
    rows = [dict(symbol=s, rank=r.get("rank"), failed=r["failed"], features=r["features"])
            for s, r in trace.items()]
    return dict(snapshot(result), origin=ORIGIN, target=target, forward=False,
                weights=dict(xtony.WEIGHTS), universe=digest(symbols), window=calendar,
                thb=bulletin, url=source(day), benchmark=benchmark, rows=rows,
                input_hash=digest({s: f.to_numpy().tolist() for s, f in frames.items()}))


def verify(book, day):
    rows = book["rows"]
    tickers = [r["symbol"] for r in rows]
    ranked = sorted((r["rank"], r["symbol"]) for r in rows if r["rank"] is not None)
    if (book["origin"] != ORIGIN or book["forward"] is not False
            or book["session"] != day or book["window"][-1] != day
            or book["target"] != next_session(date.fromisoformat(day))
            or instant(book["generated_utc"]).astimezone(TZ).date().isoformat() != book["target"]
            or book["url"] != source(day) or len(book["thb"]) != 64
            or book["requested"] != len(set(tickers)) or len(rows) != len(set(tickers))
            or digest(tickers) != book["universe"]
            or book["fresh_equities"] != len(rows) - len(unverified(book))
            or book["fresh_equities"] < .9 * len(rows)
            or [n for n, _ in ranked] != list(range(1, book["eligible_count"] + 1))
            or [s for _, s in ranked[:book["rules"]["max_candidates"]]]
            != [c["symbol"] for c in book["candidates"]]):
        raise ValueError("replay integrity error")
    return book


def save(root, day, symbols, benchmark, frames, market):
    path = book_path(root, day)
    if recheck_path(root, day).exists() or not missing(root, day):
        return
    if market["day"] != day or market["url"] != source(day):
        raise ValueError("wrong price session")
    book = reconstruct(day, symbols, benchmark, frames, market["digest"], utc())
    # Separate price evidence for comparing the preceding list on this closed day.
    quote = frames[benchmark].loc[day]
    book["prices"] = dict(market, benchmark=[float(quote.open), float(quote.close)],
                          bars={s: market["bars"][s] for s in symbols if s in market["bars"]})
    if path.exists():
        first = verify(read(path), day)
        book["previous"] = digest(first)
        validate_extension(first, book)
        path = recheck_path(root, day)
    freeze(path, verify(book, day))
    print("RETROSPECTIVE_REPLAY", day, book["fresh_equities"], book["eligible_count"],
          [c["symbol"] for c in book["candidates"][:5]])


def staged_replay(root):
    """Only the prior session paired with this verified delayed scan can be appended."""
    scan = json.loads((root / "intraday.json").read_text())
    day = prior_session(date.fromisoformat(scan["session"]))
    path = book_path(root, day)
    ref = scan.get("recovered_reference") or {}
    if not path.is_file() or ref.get("recovery") != "INTRADAY_ONLY" or not missing(root, day):
        return
    book = latest(root, day)
    if book.get("previous"):
        path = recheck_path(root, day)
    if (ref["session"] != day or ref["bulletin"] != book["thb"]
            or ref["benchmark"] != book["benchmark"] or ref["requested"] != book["requested"]
            or scan["prior_session"] != day or path.is_symlink() or path.parent.is_symlink()):
        raise ValueError("unpaired replay")
    return path


if __name__ == "__main__":
    print(staged_replay(Path("output/xtony")) or "")
