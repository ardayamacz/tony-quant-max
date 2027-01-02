"""Attach diagnostics only to the existing isolated research close. No write API."""

from collections import Counter
from statistics import mean

from adaptive_ml.engine import archive
from adaptive_ml.inputs import frame, training
from feedback_store import digest, instant, read, window
from market_rules import completed_session
from shadow_execution.capacity import REFERENCE_DAY, ROOT, close_time, history
from shadow_execution.diversify import sectors
from shadow_execution.execution import blocked
from shadow_execution.threshold import decision
from weighted_book import filename, market, verify_day

from .exits import execution_check, paired, study
from .features import capture
from .learn import (
    BINARY,
    RESPONSES,
    assess,
    daily_labels,
    examples,
    forecast,
    label_counts,
)
from .monitor import VERSION as MONITOR
from .monitor import feature_report, forward_checks, issue, targets
from .protocol import PROTOCOL, REGISTRY
from .recovery import forward_summary, observation


def snapshots(root, book, at, *, sessions=None):
    """A missing optional lab in an older record never creates a new observation."""
    frozen, labels = {}, {}
    if sessions is None:
        sessions = {}
    for d, rec in sorted(book.items()):
        lab = rec.get("lab")
        if not lab or lab["protocol"] != PROTOCOL:
            continue
        x = lab["capture"]
        target = window(d, 1)[0]
        if (
            not instant(rec["at"]) <= instant(rec["issued"]) < instant(at)
            or d != rec["day"]
            or rec["kind"] != "SHADOW"
            or d != x["day"]
            or target != rec["target"]
            or rec["source"] != x["source"]
            or digest(x["inputs"]) != x["input_hash"]
            or lab["status"]["promoted"]
        ):
            raise ValueError("invalid SHADOW input seal")
        p = read(root / "feedback_v1" / f"prediction-{d}.json.gz")
        t = read(root / "technical_v1" / f"picks-{d}.json.gz")
        if (
            digest(p) != rec["source"]
            or digest(t) != rec["technical"]
            or p["run"] != rec["run"]
            or p["day"] != t["day"]
            or p["day"] != d
            or t["target"] != target
            or p["target"] != target
            or max(instant(p["recorded"]), instant(t["recorded"])) > instant(rec["at"])
        ):
            raise ValueError("changed source or clock")
        ids = {r["symbol"]: r["id"] for r in p["rows"]}
        if any(ids.get(s) != v["id"] for s, v in x["inputs"].items()):
            raise ValueError("foreign feature identity")
        frozen[d] = {"issued": rec["issued"], "inputs": x["inputs"]}
        if target > completed_session(instant(at)):
            continue
        batch = sessions[d] = {
            "target": target,
            "expected": len(t["picks"]),
            "state": "PENDING",
            "cases": [],
            "events": [],
        }
        if not filename(root, target).is_file():
            continue
        tape = verify_day(root, target)
        if tape["series"] != "NEW":
            batch["state"] = "EXCLUDED_SERIES"
            continue
        choice = tape["decision"]
        bulletin = market(root, target)
        seen = max([tape["observed"], bulletin["seen"]], key=instant)
        if (
            choice["signal"] != d
            or choice["sha256"] != rec["technical"]
            or instant(tape["observed"]) <= instant(rec["issued"])
        ):
            raise ValueError("out-of-time or detached execution proof")
        if instant(seen) >= instant(at):
            continue
        if choice["symbols"] != t["picks"] or tape["day"] != target:
            raise ValueError("execution basket mismatch")
        veto = blocked(root, d, target, rec["at"])
        batch["state"] = "OBSERVED"
        for r in tape["rows"]:
            s = r["symbol"]
            bar = bulletin["bars"].get(s, {})
            bars = r.get("bars")
            pair = paired(tape, r, bar, bars)
            pair["execution"] = execution_check(pair, bar, veto)
            batch["cases"].append(pair)
            event = observation(pair, r, bars)
            if event is not None:
                batch["events"].append(event)
            if s not in x["inputs"] or pair["execution"]["state"] != "NO_FLAG":
                continue
            arm = pair["arms"]["10"]
            labels[d, s] = {
                "id": x["inputs"][s]["id"],
                "seen": seen,
                "entry": r["entry"],
                "close": r["close"],
                "stop_recovery": int(r["close"] >= r["entry"]) if pair["first_stop"] else None,
                "hold_edge": arm["hold"] - arm["stage"],
                "source": digest(tape),
            }
    return frozen, labels


def review(root, p, at, book, candidates, panel, industry, snap):
    if (
        digest(p) != snap["base"]
        or p["run"] != snap["run"]
        or p["target"] != snap["target"]
        or p["day"] != snap["day"]
        or sorted(r["symbol"] for r in candidates) != snap["eligible"]
    ):
        raise ValueError("detached decision")
    sessions = {}
    frozen, paths = snapshots(root, book, at, sessions=sessions)
    existing = archive(root)[0]

    def vintage(cut):
        raw, _ = training(root, p["day"], cut, existing)
        return examples(raw, cut, frozen, paths)

    data = vintage(at)
    status, fitted = assess(data, vintage)
    current = capture(root, p, candidates, panel, industry, at)
    scores, orders = forecast(fitted, current["inputs"])
    links = {d + "_" + s: item["source"] for (d, s), item in paths.items()}
    return {
        "protocol": PROTOCOL,
        "capture": current,
        "monitor": MONITOR,
        "factor_forecasts": issue(data, status, current["inputs"]),
        "feature_report": feature_report(status, forward_checks(book, data, at)),
        "status": status,
        "scores": scores,
        "orders": orders,
        "references": snap["references"],
        "path_sources": links,
        "execution": forward_summary(sessions),
        "scorecard": scorecard(book, data),
    }


def scorecard(book, data):
    """Measure prior forecasts on known price labels only. Never generate scores on old dates."""
    by_key = {(r["day"], r["symbol"]): r for r in data}
    if len(by_key) != len(data):
        raise ValueError("duplicate evaluation row")
    matched = []
    metrics = {key: [] for key in RESPONSES}
    count, missing, days = 0, 0, set()
    for d, record in book.items():
        lab = record.get("lab")
        if not lab or lab["protocol"] != PROTOCOL or not lab["scores"]:
            continue
        if (
            lab["status"]["state"] != "SHADOW_FIT"
            or lab["status"]["days"] < REGISTRY["minimum_days"]
        ):
            raise ValueError("unqualified score source")
        days.add(d)
        for name, pred in lab["scores"].items():
            count += 1
            row = by_key.get((d, name))
            if not row:
                missing += 1
                continue
            if row["id"] != lab["capture"]["inputs"][name]["id"] or instant(
                record["issued"]
            ) >= instant(row["seen"]):
                raise ValueError("unmatched score")
            matched.append((row, pred))
            for key in RESPONSES:
                y = row["y"][key]
                if y is not None and key in pred:
                    error = pred[key] - y
                    metrics[key].append(error * error if key in BINARY else abs(error))
    return {
        "forecast_days": len(days),
        "positive_separation": targets(matched),
        "predicted": count,
        "matched": count - missing,
        "unavailable": missing,
        "metrics": {
            key: {
                "n": len(values),
                "metric": "Brier" if key in BINARY else "MAE",
                "error": mean(values) if values else None,
            }
            for key, values in metrics.items()
        },
    }


def planning(lab, add):
    """Identical budgets for each k. Cash stays at the end of a truncated positive prefix."""
    if not lab["orders"]:
        return
    for k, ref in ((3, "BASE-3"), (5, "BIRLESIK-1")):
        add("lab_ref_" + str(k), lab["references"][ref][:k])
        for key, names in lab["orders"].items():
            add("lab_" + key + "_" + str(k), names[:k])
    add("lab_diversified_5", lab["orders"]["cash_if_nonpositive"], 1, True)


def comparison(record, results):
    """Only matched, fully observed slots. Report voluntary cash separately from stock picks."""
    lab = record.get("lab")
    if not lab or lab["protocol"] != PROTOCOL or not lab["orders"]:
        return {}
    output = {}
    for k, ref in ((3, "BASE-3"), (5, "BIRLESIK-1")):
        baseline = "lab_ref_" + str(k)
        for key in [*REGISTRY["comparisons"], *(["diversified"] if k == 5 else [])]:
            name = "lab_" + key + "_" + str(k)
            a, b = results.get(baseline), results.get(name)
            plans = [record["plans"].get(t) for t in (baseline, name)]
            diff = capital_delta = None
            if any(
                not plan
                or any(
                    s["unverified"]
                    or s["state"] in ("MISSING", "UNVERIFIED")
                    or set(s["limits"]) & {"NO_WINDOW", "UNKNOWN_SECTOR"}
                    for s in plan["rows"]
                )
                for plan in plans
            ):
                state = "UNVERIFIED"
            elif not a or not b or a["net"] is None or b["net"] is None:
                state = "INCOMPLETE"
            elif not a["orders"] or not b["orders"]:
                state = "CASH_ONLY"
                capital_delta = b["net"] - a["net"]
            else:
                state = "PAIRED_PROXY"
                diff = capital_delta = b["net"] - a["net"]
            output[name] = {
                "state": state,
                "control": ref,
                "delta": diff,
                "capital_delta": capital_delta,
            }
    return {
        "day": record["day"],
        "target": record["target"],
        "regime": record["profile"]["regime"],
        "pairs": output,
    }


def trace(book, settled):
    """Include late results once in the current as-of view, with no writes to prior dates."""
    rows = []
    for d, results in sorted(settled.items()):
        prior = book[d]
        t = comparison(prior, results)
        if t:
            rows.append(t)
    by_regime = {}
    for rg in sorted({r["regime"] for r in rows} | {"ALL"}):
        subset = [r for r in rows if rg == "ALL" or r["regime"] == rg]
        by_regime[rg] = {}
        for key in sorted({k for r in subset for k in r["pairs"]}):
            pairs = [r["pairs"][key] for r in subset if key in r["pairs"]]
            delta = [x["delta"] for x in pairs if x["delta"] is not None]
            capital = [x["capital_delta"] for x in pairs if x["capital_delta"] is not None]
            by_regime[rg][key] = {
                "capital_days": len(capital),
                "including_cash_delta": mean(capital) if capital else None,
                "states": dict(Counter(x["state"] for x in pairs)),
                "days": len(delta),
                "mean_delta": mean(delta) if delta else None,
                "improved": sum(v > 0 for v in delta),
                "worsened": sum(v < 0 for v in delta),
            }
    return {"days": rows, "summary": by_regime}


def compact(lab):
    status = lab["status"]
    return {
        "state": status["state"],
        "days": status["days"],
        "needs": status["needs"],
        "labels": status["labels"],
        "predicted": len(lab["scores"]),
        "scorecard": lab["scorecard"],
        "monitor": lab["monitor"],
        "features": lab["feature_report"],
        "execution": lab["execution"],
        "last_training_day": {
            d: status["by_decision"][d] for d in sorted(status["by_decision"])[-1:]
        },
        "context": lab["capture"]["context"],
        "forward": lab.get("paired", {}).get("summary", {}),
        "protocol": lab["protocol"],
        "promoted": False,
    }


def baseline(paths=None, root=ROOT):
    d = REFERENCE_DAY
    at = close_time(d)
    p, _, regime = decision(root, d, at)
    _, can = frame(root, d, at)
    # Deliberately no reconstructed predictions, no inserts into the forward book.
    x = capture(root, p, can, history(root, d, at), sectors(root, d, at), at)
    samples = training(root, d, at, archive(root)[0])[0]
    counts = examples(samples, at, {}, {})

    return {
        "protocol": PROTOCOL,
        "registry": REGISTRY,
        "regime": regime,
        "context": x["context"],
        "input_hash": x["input_hash"],
        "labels": len(counts),
        "days": len({r["day"] for r in counts}),
        "counts": label_counts(counts),
        "by_decision": daily_labels(counts),
        "net_loss_2": sum(r["y"]["net"] <= REGISTRY["second_stop"] for r in counts),
        "exits": study(root, paths),
        "forward": False,
        "promoted": False,
    }


def brief_replay(x):
    z = x["exits"]
    return {
        "days": x["days"],
        "labels": x["labels"],
        "by_decision": x["by_decision"],
        "hit": x["counts"]["hit"]["positive"],
        "positive": x["counts"]["net"]["positive"],
        "severe": x["counts"]["severe"]["positive"],
        "net_loss_2": x["net_loss_2"],
        "paths": z["paths"],
        "observed_regain": z["observed_regain"],
        "regain_net_positive": z["regain_net_positive"],
        "stop_sample": z["stops_with_later_trades"],
        "price_only": z["all_price"]["by_bp"]["10"],
        "execution": z["execution"],
        "coverage": z["coverage"],
        "cohorts": z["cohorts"],
        "eligible": x["context"]["universe"],
        "forward": False,
        "promoted": False,
    }
