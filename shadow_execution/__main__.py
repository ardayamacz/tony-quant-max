import json
from argparse import ArgumentParser
from pathlib import Path

from . import audit, forward


def main():
    p = ArgumentParser("XTONY execution research")
    p.add_argument("command", choices=["audit", "close"])
    p.add_argument("--xlsx", type=Path)
    p.add_argument("--paths", type=Path)
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    if args.command == "audit":
        z = audit.run(args.xlsx, args.paths)
        print(json.dumps(z if args.full else audit.summary(z), ensure_ascii=False, allow_nan=False))
    else:
        print(json.dumps(audit.brief(forward.close()), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
