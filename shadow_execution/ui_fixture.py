"""Read-only UI preflight and missing-only local fixture recovery. Not used by the close."""

import hashlib
import json
import math
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
DB_FILE = "data/market.sqlite"
DB_SHA256 = "50db30709df8a8be66973418cfb81c42c9e11d7332099362f44cf9292776a306"


def verify_db(path, report):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or linked UI fixture")
    with path.open("rb") as inp:
        if hashlib.file_digest(inp, "sha256").hexdigest() != DB_SHA256:
            raise ValueError("unexpected database in pinned UI checkout")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("invalid market.sqlite")
        rows = db.execute(
            """SELECT day,open,high,low,close,adj_close FROM bars
              WHERE symbol='XU100.IS' AND day<=? AND source NOT LIKE '%SYNTHETIC%'
              ORDER BY day DESC LIMIT 380""",
            (report["session"],),
        ).fetchall()
    if (
        len(rows) < 60
        or rows[0][0] != report["session"]
        or len({r[0] for r in rows}) != len(rows)
        or not all(
            isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for r in rows for x in r[1:]
        )
        or not math.isclose(
            rows[0][4] / rows[1][4] - 1, report["market_return"], abs_tol=0.0001, rel_tol=0
        )
    ):
        raise ValueError("mismatched XU100 close")
    return {"sha256": DB_SHA256, "day": rows[0][0], "bars": len(rows)}


def ensure(root, report, *, restore=False):
    """Recover from a pinned local object only. Atomic link refuses to overwrite."""
    target = root / DB_FILE
    if target.parent.is_symlink() or target.is_symlink():
        raise ValueError("refuse linked database location")
    if target.exists() or not restore:
        return verify_db(target, report)
    target.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            subprocess.run(
                ["git", "cat-file", "blob", "HEAD:" + DB_FILE],
                stdout=f,
                check=True,
                cwd=root,
                env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"},
            )
            f.close()
            checked = verify_db(tmp, report)
            os.link(tmp, target)
            return checked
        finally:
            f.close()
            tmp.unlink(missing_ok=True)


def main():
    if Path.cwd().resolve() != ROOT:
        raise ValueError("run at the research checkout root")
    result = ensure(
        ROOT, json.loads((ROOT / "output/xtony/latest.json").read_bytes()), restore=True
    )
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
            "-p",
            "test_first_five.py",
            "-q",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    output = run.stderr + run.stdout
    if run.returncode or any(
        k in output
        for k in ("Cannot match closing series to radar", "Ran 0 tests", "FileNotFoundError")
    ):
        raise RuntimeError("UI test failed " + output[-1200:])
    print(json.dumps({**result, "screen": "PASS"}))


if __name__ == "__main__":
    main()
