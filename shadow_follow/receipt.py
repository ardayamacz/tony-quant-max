"""Confirm full/summary identity, action inputs, source run and original seal (CI only)."""

import json
import re
import sys
from hashlib import sha256
from pathlib import Path

from feedback_store import instant, read, window
from market_rules import TZ
from shadow_execution.audit import brief
from shadow_execution.capacity import ROOT
from shadow_execution.forward import HOME


def match(record, summary, day, main, ml):
    if not (
        record["day"] == day == ml["day"] == main["day"]
        and main["run"] == record["run"] == ml["run"]
        and main["issues"] == []
        and record["kind"] == ml["mode"] == "SHADOW"
        and ml["promoted"] is False
        and record["ml"]["promoted"] is False
        and record["tracking"]["promoted"] is False
        and record["lab"]["status"]["promoted"] is False
        and record["target"] == window(day, 1)[0] == ml["target"]
        and instant(record["issued"]).astimezone(TZ).date().isoformat() == day
        and instant(record["at"]) <= instant(record["issued"])
        and summary == brief(record)
        and (record["ml"]["days"] >= 102 or not record["predictions"])
    ):
        raise ValueError("mismatched SHADOW receipt")
    if day == "2027-01-04" and record["parent"] is not None:
        raise ValueError("unexpected earlier shadow record")


def certify(file, day, commit):
    if not re.fullmatch("[a-f0-9]{40}", commit):
        raise ValueError("missing pinned main")
    path = HOME / (day + ".json.gz")
    summary = json.loads(file.read_bytes())
    rec = read(path)
    info = json.loads((ROOT / "feedback.json").read_bytes())
    ml = json.loads((ROOT / "adaptive_ml_v1/status.json").read_bytes())
    match(rec, summary, day, info, ml)
    summary["receipt"] = {
        "main_commit": commit,
        "seal": ml["seal"],
        "record_sha256": sha256(path.read_bytes()).hexdigest(),
        "matched": True,
        "parent": rec["parent"],
    }
    file.write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    certify(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
