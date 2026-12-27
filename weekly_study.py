"""Read-only historical study. One immutable compact summary per vintage."""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sqlite3
import time
import argparse
from score_xtony import save
from study_data import build
from study_models import test_models, pattern_results
import study_scores
import study_combos

VERSION = "7.0.2"


def calculate(frames, export=None):
    b, p, pool, events = frames
    scores = study_scores.run(b, p, export)
    from study_followup import matched_paths, stock_diagnostics

    combos = study_combos.run(pool, b)
    combos["matched"] = matched_paths(pool, b, combos)
    combos["per_stock"] = stock_diagnostics(pool, b, combos)
    return {
        "version": VERSION,
        "as_of": b.index[-1],
        "from": b.index[0],
        "benchmark_sessions": len(b),
        "production_changed": False,
        "point_in_time_membership": False,
        "price_source": "Yahoo Finance / yfinance",
        "score": scores,
        "combinations": combos,
        "patterns": pattern_results(events, b),
        "models": test_models(p, b),
        "pool_signals": len(pool),
        "alias_vote_count_in_pool": int(
            pool[list(study_combos.NAMES)].T.duplicated().sum()
        ),
        "note": "Current constituents and revised quotes. Exploratory repeated chronological tests. Missing paths omitted pairwise. No live fills or automatic promotion.",
    }


def compact(study):
    scores = study["score"]
    small = {k: v for k, v in scores.items() if k != "horizons"}
    small["horizons"] = {}
    for h, d in scores["horizons"].items():
        small["horizons"][h] = {
            **d,
            "outer": {
                k: {
                    field: value
                    for field, value in row.items()
                    if field
                    in (
                        "test",
                        "equal_slots_down",
                        "weights",
                        "uncertainty",
                        "nonoverlap",
                    )
                }
                for k, row in d["outer"].items()
            },
        }
    return {**study, "score": small}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="data/market.sqlite")
    parser.add_argument("--out", type=Path, default=Path("output/xtony/studies"))
    parser.add_argument("--csv")
    args = parser.parse_args()
    start = time.monotonic()
    db = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    if db.execute("pragma integrity_check").fetchone() != ("ok",):
        raise ValueError("Ledger integrity")
    meta = db.execute(
        "select max(day),min(day),count(*) from bars where symbol='XU100.IS'"
    ).fetchone()
    if db.execute(
        "select 1 from bars where source like 'SYNTHETIC%' limit 1"
    ).fetchone():
        raise ValueError("Synthetic data")
    if meta[2] < 1000:
        raise ValueError("Too few benchmark sessions")
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / f"v{VERSION}-{meta[0]}.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if existing.get("as_of") != meta[0] or not existing.get("combinations", {}).get(
            "results"
        ):
            raise ValueError("Invalid archived weekly report")
        print("Existing vintage retained", path)
        return
    digest = hashlib.sha256()
    for row in db.execute(
        "select symbol,day,open,high,low,close,volume,adj_close from bars order by symbol,day"
    ):
        digest.update(repr(row).encode())
    db.close()
    from study_accounts import run as run_accounts

    frames = build(args.db)
    study = calculate(frames, args.csv)
    study["accounts"] = run_accounts(args.db, frames[0], frames[1])
    study.update(
        price_digest=digest.hexdigest(),
        generated_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=round(time.monotonic() - start, 2),
    )
    print(
        "V7 study",
        meta,
        study["combinations"]["rules"],
        study["score"]["tests"],
        study["elapsed_seconds"],
    )
    if not study["combinations"]["results"] or not study["models"]:
        raise ValueError("Incomplete study")
    save(path, compact(study))


if __name__ == "__main__":
    main()
    from learning_cycle import weekly

    if Path("output/xtony/research_v1/index.json").exists():
        result = weekly()
        report = result["diagnostics"]
        print(
            "Decision research", result["state"], result["distinct_days"], "/ 102", report["errors"]
        )
        print("Kural | Artıda kalan | Önlenen zarar (adet) | Nötr | Ortalama net")
        for key, stats in report["filters"].items():
            print(
                key,
                stats["positive"],
                stats["negative"],
                stats["flat"],
                f"{stats['mean_net']:.2%}",
                sep=" | ",
            )
        print("Önceki zirve mesafesi", report["distance"] or "KAYIT YOK")
        print(
            "Zirve kuralı | Bekleyen",
            len(report["distance_pending"]),
            "| Karar kaydı olmayan tarihler",
            report["missing_decisions"],
        )
        print("Ayrı izlenenler", report["excluded"], "Bekleyen", report["pending"])
