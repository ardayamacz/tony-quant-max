"""XUTUM score and stock diagnostics, historical only."""

from pathlib import Path
import json
import pandas as pd
from study_scores import run
from study_followup import stock_diagnostics
from wide_search import splits


def evaluate(home, out):
    out.mkdir(parents=True, exist_ok=True)
    b = pd.read_parquet(home / "index.parquet")
    p = pd.read_parquet(home / "eligible.parquet")
    p = p.loc[p.day.isin(b.index[b.available])]
    result = run(b, p, out / "score_train_validation.csv")
    (out / "score.json").write_text(json.dumps(result, indent=1, allow_nan=False))
    q = pd.read_parquet(home / "pool.parquet")
    q = q.loc[q.day.isin(b.index[b.available])]
    periods = [[b.index[r.start], b.index[r.stop - 1], len(r)] for r in splits(b)]
    stock = stock_diagnostics(q, b, dict(splits=periods))
    (out / "stock.json").write_text(json.dumps(stock, indent=1, allow_nan=False))
    print(
        "Tests",
        result["tests"],
        "symbols",
        result["symbols"],
        "stock pairs",
        stock["tested_indicator_symbol_pairs"],
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--home", type=Path, default=Path("data/derived"))
    parser.add_argument("--out", type=Path, default=Path("data/study"))
    args = parser.parse_args()
    evaluate(args.home, args.out)
