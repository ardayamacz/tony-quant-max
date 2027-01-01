import argparse

from . import AREA
from .engine import ROOT, review, save, verify


def main():
    parser = argparse.ArgumentParser(description="XTONY Adaptive ML | SHADOW")
    parser.add_argument("action", choices=("inspect", "init", "close", "verify"))
    parser.add_argument("--source-run")
    args = parser.parse_args()
    if args.action == "verify" or (args.action == "init" and (ROOT / AREA / "status.json").exists()):
        rec = verify()
    else:
        rec = review(publish=args.action == "close", run=args.source_run)
        if rec is None:
            print("No matching same-day close. No backfill.")
            return
        if args.action in ("close", "init"):
            save(ROOT, rec)
            verify()
    h = rec["history"]
    print(
        rec["day"],
        rec["status"],
        h["days"],
        "/",
        rec["needs"],
        "days",
        h["labels"],
        "labels",
        rec["comparison"]["decisions"],
        "forward lists",
    )


if __name__ == "__main__":
    main()
