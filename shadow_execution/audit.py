"""Reconciliation and diagnostics. No fake order, no installation into the app."""

import gzip
import json

from adaptive_ml.engine import verify
from ops_xtony import evidence_archive
from shadow_follow.coverage import compact_check
from shadow_ml_lab.integration import baseline, brief_replay, compact

from . import (
    capacity,
    cash,
    diversify,
    ensemble,
    execution,
    exits,
    joint,
    models,
    reference,
    regimes,
    threshold,
)


def run(xlsx=None, paths=None):
    root = capacity.ROOT
    seal = evidence_archive(root)
    ml = verify(root)
    if ml["seal"] != seal:
        raise ValueError("detached input")
    a = capacity.reference()
    raw = {}
    if paths is not None:
        with gzip.open(paths) as f:
            raw = json.load(f)
    b = exits.evaluate(raw)
    selected = [r for r in b["rows"] if not r["flags"]]
    b["no_archive_flags"] = {k: exits.compare(selected, k) for k in b["comparisons"]}
    c, _ = models.run()
    d = execution.evidence()
    e = threshold.analyse()
    f = regimes.analyse()
    g = cash.fixed()
    h = diversify.analyse()
    i = ensemble.historical()
    lab = baseline(paths, root)
    checks = {}
    if xlsx:
        checks = {
            "matrix": reference.check_capacity(xlsx, a["matrix"]),
            "positions": reference.check_positions(xlsx, b["rows"]),
            "band": reference.check_filter(xlsx, e),
        }
    if evidence_archive(root) != seal:
        raise ValueError("changed archive during audit")
    return {
        "kind": "SHADOW_REPLAY",
        "date": capacity.REFERENCE_DAY,
        "seal": seal,
        "workbook": checks,
        "capacity": a,
        "exits": b,
        "ml": c,
        "lab": lab,
        "execution": d,
        "filter": e,
        "regimes": f,
        "cash": g,
        "limits": h,
        "old_model_replay": i,
        "joint": joint.compare(b["rows"]),
        "approval": False,
    }


def summary(result):
    return {
        "kind": result["kind"],
        "workbook": result["workbook"],
        "passes": result["capacity"]["passed"],
        "paired": {k: v["n"] for k, v in result["exits"]["comparisons"].items()},
        "ml": result["ml"],
        "lab": brief_replay(result["lab"]),
        "execution": result["execution"]["states"],
        "filter": result["filter"]["hit_ranks"],
        "size": {k: v["net"] for k, v in result["cash"].items()},
        "joint_sessions": result["joint"]["eligible"],
        "acceptance": False,
    }


def brief(record):
    if not record:
        return {"state": "NO_NEW_SAME_DAY_CLOSE"}
    return {
        "kind": record["kind"],
        "day": record["day"],
        "target": record["target"],
        "issued": record["issued"],
        "regime": record["profile"]["regime"],
        "threshold": record["profile"]["cut"],
        "fixed": record["profile"]["control"],
        "adaptive": record["profile"]["adaptive"],
        "capacity": record["capacity_pass"],
        "ml_days": record["ml"]["days"],
        "lab": compact(record["lab"]) if record.get("lab") else None,
        "ml_labels": record["ml"]["labels"],
        "calibration": record["calibration"]["state"],
        "state": record["ml"]["state"],
        "paired": record["weights"]["paired"],
        "model_weights": record["weights"],
        "tracking": record["tracking"],
        "execution_review": record["execution_review"],
        **(
            {
                "decision_sources": record["decision_sources"],
                "exit_check": compact_check(record["exit_check"]),
            }
            if "exit_check" in record
            else {}
        ),
        "source_run": record["run"],
        "cash": {k: v["cash"] for k, v in record["plans"].items()},
        "settled": record["settled"],
        "promoted": False,
    }
