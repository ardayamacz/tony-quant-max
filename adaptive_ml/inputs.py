"""Use published, time-stamped cross sections only. No price downloads."""

import itertools
from collections import Counter
from datetime import date, timedelta
from math import isfinite, log1p, prod
from pathlib import Path

import numpy as np

from adjusted_inputs import validate
from decision_dataset import target
from feedback_research import usable, vector
from feedback_store import FEATURES, digest, instant, ledger, read, window
from market_rules import TZ, completed_session, is_calendar_verified
from sade_series import matched_count
from sade_shadow import controls, references
from technical_radar import dates, load_panel

from . import AREA

# Only these columns are passed to the ranker. No outcome, error or future filter.
CORE = (*FEATURES[:-1], "log_volume_ratio", "market", "resilience_down", "trend_up")
GATES = ("not_positive_today", "daily_excess", "relative_20", "down_hit_rate", "down_excess")
COLUMNS = (
    *CORE,
    "log_turnover",
    "volatility20",
    "above_ma100",
    "base_score",
    "base_rank",
    *("fail_" + x for x in GATES),
    "rsi14",
    "macd",
    "macd_hist",
    "ema8_21",
    "sma8_20",
    "roc5",
    "cmf10",
    "aroon14",
    "pivot_room",
    "auction_matches20",
    "distance_high20",
    "atr14_pct",
    "bollinger_width",
    "obv20_flow",
    "roc10",
    "excess3",
    "excess5",
    "excess10",
    "excess60",
    "stoch_rsi14",
    "adx14",
)
VETO = {
    "GROSS_SETTLEMENT",
    "SINGLE_PRICE",
    "VBTS",
    "VBTS_PENDING",
    "METHOD_MISSING",
    "missing",
    "action",
    "no_volume",
    "invalid",
    "history",
    "adjusted_history",
}
ROOT = Path("output/xtony")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def timely(p):
    d = p["day"]
    close, recorded = instant(p["cutoff"]), instant(p["recorded"])
    return (
        p["evidence"] == "TRUE_FORWARD"
        and p["strategy"] == "BASE-3"
        and p["target"] == window(d, 1)[0]
        and completed_session(close) == d
        and close <= recorded
        and recorded.astimezone(TZ).date().isoformat() < p["target"]
    )


def liquid(r):
    return (
        usable(r)
        and set(r["failed"]) <= set(GATES)
        and all(
            isinstance(r["features"].get(k), (float, int)) and isfinite(r["features"][k]) for k in FEATURES
        )
        and r["features"]["volume_ratio"] > 0
        and r["features"].get("median_turnover_try", 0) >= 10_000_000
    )


def common(r):
    scan = r.get("scan", {})
    return dict(
        zip(CORE, vector(r), strict=True),
        log_turnover=log1p(r["features"]["median_turnover_try"]),
        volatility20=scan.get("volatility_20"),
        above_ma100=scan.get("above_ma100"),
        base_score=r.get("score"),
        base_rank=r.get("rank"),
        **{"fail_" + k: int(k in r["failed"]) for k in GATES},
    )


def tape(bars):
    """Causal 20-session OHLCV features. Do not bridge splits or suspensions."""
    if not bars or any(
        not b
        or b["action"]
        or b["suspended"]
        or b["v"] <= 0
        or not 0 < b["l"] <= b["c"] <= b["h"]
        or not b["prev"]
        for b in bars
    ):
        return {}
    if any(abs(x["c"] - y["prev"]) > 0.005 for x, y in itertools.pairwise(bars)):
        return {}
    c, h, l, v, prev = (np.array([b[k] for b in bars]) for k in ("c", "h", "l", "v", "prev"))
    tr = np.maximum(h, prev) - np.minimum(l, prev)
    result = {
        "distance_high20": c[-1] / max(h[-20:]) - 1,
        "bollinger_width": 4 * np.std(c[-20:]) / np.mean(c[-20:]),
        "obv20_flow": np.sign(c[-20:] - prev[-20:]) @ v[-20:] / v[-20:].sum(),
        "roc10": c[-1] / c[-11] - 1,
    }
    atr = tr[:14].mean()
    for move in tr[14:]:
        atr = (13 * atr + move) / 14
    result["atr14_pct"] = atr / c[-1]
    if len(bars) >= 28:
        up, down = np.diff(h), -np.diff(l)
        plus, minus = np.where((up > down) & (up > 0), up, 0), np.where((down > up) & (down > 0), down, 0)
        a, b = plus[:14].mean(), minus[:14].mean()
        dx = []
        for i in range(13, len(up)):
            if i > 13:
                a, b = (13 * a + plus[i]) / 14, (13 * b + minus[i]) / 14
            dx.append(100 * abs(a - b) / (a + b) if a + b else 0.0)
        result["adx14"] = np.mean(dx[-14:])
    return {k: float(v) for k, v in result.items()}


def lag_features(x, history):
    """A missing session breaks the window, including during initial collection."""
    series = [x, *history]
    extra = {}
    for n in (3, 5, 10, 60):
        if len(series) >= n and all(series[:n]):
            extra[f"excess{n}"] = prod(1 + a["daily_return"] for a in series[:n]) - prod(
                1 + a["market"] for a in series[:n]
            )
    if len(series) >= 14 and all(a and a.get("rsi14") is not None for a in series[:14]):
        vals = [a["rsi14"] for a in series[:14]]
        if max(vals) > min(vals):
            extra["stoch_rsi14"] = (vals[0] - min(vals)) / (max(vals) - min(vals))
    return extra


def frame(root, day, at):
    """Build today's feature view from both original decisions, never a rescan."""
    p, b = references(root, day)
    check(timely(p) and instant(b["recorded"]) <= instant(at), "unavailable source")
    adj = validate(b["adjusted"], p)
    panel = load_panel(root, day)
    check(
        len(panel) == 21
        and {d: digest(m) for d, m in panel.items()} == b["sources"]
        and all(instant(m["seen"]) <= instant(b["recorded"]) for m in panel.values()),
        "bulletin mismatch",
    )
    ds = dates(day, 28)
    for d in ds[:7]:
        f = root / "feedback_v1" / f"market-{d}.json.gz"
        if f.exists():
            old = read(f)
            if old["day"] == d and instant(old["seen"]) <= instant(b["recorded"]):
                panel[d] = old
    previous = []
    for d in reversed(dates(day, 60)[:-1]):
        f = root / AREA / f"day-{d}.json.gz"
        if not f.exists():
            break
        record = read(f)
        check(record["day"] == d and instant(record["recorded"]) < instant(p["cutoff"]), "lag date")
        previous.append({s: dict(zip(COLUMNS, v, strict=True)) for s, v in record["features"].items()})
    features, eligible, denied = {}, {}, Counter()
    for raw, t in zip(p["rows"], b["rows"], strict=True):
        s = raw["symbol"]
        check(raw["id"] == t["id"] and t["symbol"] == s, "symbol mismatch")
        r = dict(raw, market=p["market"], source=p["evidence"])
        if not liquid(r):
            denied["SOURCE_OR_LIQUIDITY"] += 1
            continue
        v = adj[s]
        bars = [panel.get(d, {}).get("bars", {}).get(s) for d in ds]
        matches = matched_count(bars[-20:])
        x = common(r)
        if v["state"] == "OK":
            x.update(
                rsi14=v["rsi14"],
                macd=v["macd"] / v["sma20"],
                macd_hist=v["hist"] / v["sma20"],
                ema8_21=v["ema8"] / v["ema21"] - 1,
                sma8_20=v["sma8"] / v["sma20"] - 1,
                roc5=v["five"],
            )
        f = t.get("factors") or {}
        x.update(
            cmf10=f.get("cmf10"),
            aroon14=f.get("aroon14"),
            pivot_room=f.get("room"),
            auction_matches20=matches,
        )
        x.update(tape(bars) if all(bars) else tape(bars[-20:]))
        x.update(lag_features(x, [z.get(s) for z in previous]))
        features[s] = [x.get(k) for k in COLUMNS]
        check(all(k is None or isfinite(k) for k in features[s]), "bad feature")
        codes = set(t["failed"]) & VETO
        if v["state"] != "OK":
            codes.add("WARMUP")
        if matches is None or matches < 18:
            codes.add("CAPACITY_HISTORY")
        if codes:
            denied.update(codes)
        else:
            eligible[s] = dict(r, day=day, x=features[s])
    return {
        "day": day,
        "target": p["target"],
        "run": p["run"],
        "base": digest(p),
        "technical": digest(b),
        "references": controls(p, b),
        "features": features,
        "eligible": sorted(eligible),
        "denied": dict(denied),
        "universe": len(p["rows"]),
    }, list(eligible.values())


def outcomes(root, through, at, horizons=(1,)):
    """One chronological pass. Let the existing ledger choose the revision visible at the cutoff."""
    before = (instant(at) - timedelta(microseconds=1)).isoformat()
    check(is_calendar_verified(date.fromisoformat(through)), "unverified calendar")
    for r in ledger(root / "feedback_v1", through, before, limit=100000, horizons=horizons):
        if r["source"] != "TRUE_FORWARD":
            continue
        check(
            r["target"] == window(r["day"], 1)[0]
            and instant(r["cutoff"]) <= instant(r["recorded"])
            and instant(r["recorded"]).astimezone(TZ).date().isoformat() < r["target"]
            and completed_session(instant(r["cutoff"])) == r["day"],
            "late or misdated source",
        )
        yield r


def training(root, through, at, book):
    """Keep selected AND rejected liquid shares. Execution outcomes never enter the design matrix."""
    counts = Counter()
    examples = []
    seen = set()
    for r in outcomes(root, through, at):
        d = r["day"]
        check((d, r["symbol"]) not in seen, "duplicate symbol")
        seen.add((d, r["symbol"]))
        y = target(r, 1, at)
        if not y:
            counts["PENDING"] += 1
            continue
        counts[y["error"]] += 1
        if not (liquid(r) and y["train"] and y["feasible"] and y["status"] == "PROXY"):
            continue
        check(
            y["hit"] == r["outcomes"][1]["hit"] and instant(y["available"]) < instant(at), "label identity"
        )
        rec = book.get(d)
        if rec and instant(rec["recorded"]) >= instant(at):
            continue
        if rec:
            x = rec["features"].get(r["symbol"])
            check(x is not None and rec["run"] == r["run"], "missing ML feature link")
        else:
            raw = common(r)
            x = [raw.get(k) for k in COLUMNS]
        examples.append(
            {
                "day": d,
                "id": r["id"],
                "symbol": r["symbol"],
                "features": r["features"],
                "market": r["market"],
                "cutoff": r["cutoff"],
                "x": x,
                "selected": r["selected"],
                "failed": r["failed"],
                "outcomes": r["outcomes"],
            }
        )
    return examples, dict(counts)
