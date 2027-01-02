"""Contemporaneous features. No outcome, no post-close revision, no fill across data gaps."""

import itertools
from collections import Counter
from datetime import date
from math import isfinite, log, prod
from statistics import mean

import numpy as np

from adaptive_ml.inputs import CORE
from feedback_research import vector
from feedback_store import digest, instant, read, window
from market_rules import TZ, completed_session, prior_session

from .protocol import FEATURES, REGISTRY


def streaks(root, day, at, names):
    """Consecutive prior technical picks. Unknown left boundary stays censored."""
    pending, out = set(names), {}
    d, n = prior_session(date.fromisoformat(day)), 0
    while pending:
        f = root / "technical_v1" / f"picks-{d}.json.gz"
        if not f.exists():
            break
        item = read(f)
        issued = instant(item["recorded"])
        if (
            item["day"] != d
            or item["target"] != window(d, 1)[0]
            or item["evidence"] != "FORWARD_SCREEN"
            or issued >= instant(at)
            or issued.astimezone(TZ).date().isoformat() != d
            or completed_session(issued) != d
        ):
            raise ValueError("invalid past technical picks")
        picked = set(item["picks"])
        out.update({s: n for s in pending - picked})
        pending &= picked
        d, n = prior_session(date.fromisoformat(d)), n + 1
    return out


def series(panel, name):
    bars = [p.get(name) for p in panel]
    if (
        len(bars) != 20
        or any(
            not b
            or b.get("action")
            or b.get("suspended")
            or not all(
                isfinite(b.get(k) or 0) and (b.get(k) or 0) > 0
                for k in ("o", "prev", "c", "l", "h", "v")
            )
            or not b["l"] <= min(b["o"], b["c"]) <= max(b["o"], b["c"]) <= b["h"]
            for b in bars
        )
        or any(abs(u["c"] - v["prev"]) > 0.005 for u, v in itertools.pairwise(bars))
    ):
        return None
    return bars


def augmented(names, panel, sectors, repeats):
    """Each peer average excludes the stock itself. Breadth is from today's decision universe."""
    if len(set(names)) != len(names) or len(panel) != 20:
        raise ValueError("invalid cross section")
    series_by_name = {s: bars for s in names if (bars := series(panel, s))}
    tape = {
        s: np.array([b["c"] / b["prev"] - 1 for b in bars]) for s, bars in series_by_name.items()
    }
    total = sum(tape.values(), start=np.zeros(20))
    sums, sizes = Counter(), Counter()
    for s, v in tape.items():
        group = sectors.get(s)
        if group and group not in {"UNKNOWN", "UNMAPPED"}:
            sums[group] += float(v[-1])
            sizes[group] += 1
    breadth = mean(int(x[-1] > 0) for x in tape.values()) if tape else None
    result = {}
    for s in names:
        v = dict.fromkeys(FEATURES)
        v["consecutive_picks"] = repeats.get(s)
        if s in tape:
            a, bars, group = tape[s], series_by_name[s], sectors.get(s)
            if sizes[group] >= 2:
                v["sector_relative"] = float(a[-1] - (sums[group] - a[-1]) / (sizes[group] - 1))
            # A multi-day run-up followed by a fade from the day's high.
            v["extension_5"] = (prod(1 + a[-5:]) - 1) * (1 - bars[-1]["c"] / bars[-1]["h"])
            v["mean_abs_gap_20"] = mean(abs(b["o"] / b["prev"] - 1) for b in bars)
            dips = [b for b in bars if b["l"] <= b["o"] * (1 + REGISTRY["dip"]) + 1e-12]
            v["dip_recovery_20"] = mean(int(b["c"] >= b["o"]) for b in dips) if dips else None
            v["volume_divergence"] = -a[-1] * log(bars[-1]["v"] / mean(b["v"] for b in bars[:-1]))
            v["breadth"] = (breadth - 0.5) * a[-1]
            peer = total - a
            if len(tape) > 1 and min(np.std(peer), np.std(a)) > 1e-10:
                v["peer_correlation"] = float(np.corrcoef(a, peer)[0, 1])
        result[s] = {k: None if a is None else float(a) for k, a in v.items()}
    return result, {"breadth": breadth, "valid_series": len(tape), "universe": len(names)}


def capture(root, pred, candidates, panel, sectors, at):
    day = pred["day"]
    stamp = instant(at)
    if (
        stamp.astimezone(TZ).date().isoformat() != day
        or completed_session(stamp) != day
        or instant(pred["recorded"]) > stamp
        or pred["evidence"] != "TRUE_FORWARD"
        or pred["target"] != window(day, 1)[0]
    ):
        raise ValueError("not a same-day observation")
    ids = {r["symbol"]: r["id"] for r in pred["rows"]}
    names = sorted(r["symbol"] for r in candidates)
    extras, context = augmented(names, panel, sectors, streaks(root, day, at, names))
    items = {}
    for r in candidates:
        s = r["symbol"]
        core = vector(r)
        if (
            ids[s] != r["id"]
            or r["day"] != day
            or len(core) != len(CORE)
            or not np.isfinite(core).all()
            or s in items
            or r.get("outcomes")
        ):
            raise ValueError("foreign or future input")
        items[s] = {"id": r["id"], "core": core, "extra": extras[s]}
    context["coverage"] = {
        k: sum(row["extra"][k] is not None for row in items.values()) for k in FEATURES
    }
    return {
        "source": digest(pred),
        "day": day,
        "inputs": items,
        "context": context,
        "input_hash": digest(items),
    }
