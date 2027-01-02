"""Fixed hypotheses. No parameter selection from the three archived decisions."""

from statistics import mean

from scipy.stats import rankdata

from adaptive_ml.inputs import outcomes

from .capacity import ASOF, REFERENCE_DAY, ROOT, close_time
from .threshold import decision, parallel

# Order: momentum, volume, trend, support, compression, breakout,
# resilience, relative strength, stability. Entries are experimental.
PROFILES = {
    "RALLY": (0.35, 0.25, 0.25, 0, 0, 0.05, 0, 0.10, 0),
    "RANGE": (0, 0.10, 0, 0.35, 0.30, 0.25, 0, 0, 0),
    "DOWN": (0, 0, 0, 0, 0, 0, 0.50, 0.35, 0.15),
    "VOL": (0, 0, 0, 0, 0, 0, 0.30, 0.15, 0.55),
}
SCALE = {"SELL": 0, "VOL": 0.5, "RALLY": 1, "RANGE": 1, "DOWN": 1}


def profile_scores(factors, state):
    if not factors or state == "SELL":
        return {}
    w = PROFILES[state]
    cols = list(zip(*factors.values(), strict=True))
    ranks = [rankdata(v) / len(v) for v in cols]
    return {
        s: sum(a * b for a, b in zip(w, row, strict=True))
        for s, row in zip(factors, zip(*ranks), strict=True)
    }


def factors(f, t):
    if not t or not t.get("prior_low") or not t.get("prior_high") or not t.get("c"):
        return None
    return (
        f["momentum_20"],
        f["volume_ratio"],
        t["ema10"] / t["ema50"],
        -abs(t["c"] / t["prior_low"] - 1),
        -t["compression"],
        t["c"] / t["prior_high"] - 1,
        f["down_hit_rate"],
        f["relative_20"] + f["daily_excess"],
        -t["atr"] / t["c"],
    )


def plan(pred, desk, reg):
    base = parallel(pred, reg)
    snapshot = {r["symbol"]: r.get("timing") for r in desk["rows"]}
    universe = {
        r["symbol"]: factors(r["features"], snapshot.get(r["symbol"]))
        for r in pred["rows"]
        if r.get("rank")
    }
    usable = {s: v for s, v in universe.items() if v}
    weights = profile_scores(usable, reg)
    alt = sorted(weights, key=lambda s: (-weights[s], s))
    return dict(
        **base,
        scale=SCALE[reg],
        scored=len(usable),
        missing=len(universe) - len(usable),
        profile=alt[:3],
        profile5=alt[:5],
    )


def panel_features(bars, features):
    if len(bars) != 20 or any(
        not b or b.get("action") or b.get("suspended") or not b.get("c") or not b.get("prev")
        for b in bars
    ):
        return None
    prices = [b["c"] for b in bars]
    scale = mean(prices)
    low = min(b["l"] for b in bars[:-1])
    high = max(b["h"] for b in bars[:-1])
    if min(low, high, scale) <= 0:
        return None
    tr = mean((max(b["prev"], b["h"]) - min(b["prev"], b["l"])) / b["prev"] for b in bars)
    return (
        features["momentum_20"],
        features["volume_ratio"],
        mean(prices[-5:]) / scale,
        -abs(prices[-1] / low - 1),
        -(max(prices) - min(prices)) / scale,
        prices[-1] / high - 1,
        features["down_hit_rate"],
        features["relative_20"] + features["daily_excess"],
        -tr,
    )


def analyse(root=ROOT):
    cases = [
        plan(*decision(root, d, close_time(d))) for d in ("2026-12-29", "2026-12-30", REFERENCE_DAY)
    ]
    # Price-only paired observation. No re-ranking by execution or missing labels.
    ledger = {
        (r["day"], r["symbol"]): r["outcomes"].get(1) for r in outcomes(root, REFERENCE_DAY, ASOF)
    }
    for case in cases:
        for k in ["control", "profile"]:
            rows = [ledger.get((case["day"], s)) for s in case[k]]
            case[k + "_net"] = (
                mean(r["net"] for r in rows) * (case["scale"] if k == "profile" else 1)
                if (rows and all(r and r["status"] == "PROXY" for r in rows))
                else None
            )
    return cases
