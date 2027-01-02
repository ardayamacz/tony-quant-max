"""Pre-specified adaptive gate. Preserve all other rejections and BASE tie order."""

from adaptive_ml.inputs import outcomes, timely, training
from decision_dataset import target
from feedback_store import digest, instant, read
from regime_desk import EVENT, VOL
from xtony import WEIGHTS, rank_components

from .capacity import ASOF, REFERENCE_DAY, ROOT, close_time
from .execution import blocked

LEVELS = {"RALLY": 0.40, "RANGE": 0.45, "DOWN": 0.50, "SELL": 0.55, "VOL": 0.50}


def regime(move, desk):
    if move <= -0.02 or desk["state"] == EVENT:
        return "SELL"
    if desk["state"] == VOL or (desk.get("vol_pct") or 0) >= 0.8:
        return "VOL"
    if move >= 0.02:
        return "RALLY"
    return "DOWN" if move < 0 else "RANGE"


def decision(root, d, at):
    p = read(root / f"feedback_v1/prediction-{d}.json.gz")
    desk = read(root / f"research_v1/desk/plan-{d}.json.gz")
    if not (
        p["day"] == desk["day"] == d
        and timely(p)
        and digest(p) == desk["prediction"]
        and max(instant(p["recorded"]), instant(desk["recorded"])) <= instant(at)
        and instant(at) <= instant(close_time(d))
    ):
        raise ValueError("stale sector or regime source")
    return p, desk, regime(p["market"], desk["regime"])


def rerank(rows, cut):
    pool = [
        r
        for r in rows
        if (r.get("rank") or r["failed"] == ["down_hit_rate"])
        and r["features"]["down_hit_rate"] >= cut
    ]
    if not pool:
        return []
    scores = rank_components([r["features"] for r in pool])
    pts = (100 * sum(scores[k] for k in WEIGHTS)).tolist()
    order = sorted(
        range(len(pool)),
        key=lambda i: (-round(pts[i], 2), -pool[i]["features"]["daily_excess"], pool[i]["symbol"]),
    )
    return [pool[i]["symbol"] for i in order]


def parallel(p, reg):
    base = rerank(p["rows"], 0.45)[:3]
    if base != [
        r["symbol"]
        for r in sorted((r for r in p["rows"] if r.get("rank")), key=lambda r: r["rank"])[:3]
    ]:
        raise ValueError("locked control not reproduced")
    return {
        "day": p["day"],
        "target": p["target"],
        "regime": reg,
        "cut": LEVELS[reg],
        "control": base,
        "adaptive": rerank(p["rows"], LEVELS[reg])[:3],
    }


def analyse(root=ROOT):
    frozen = []
    for d in ["2026-12-29", "2026-12-30", "2026-12-31"]:
        p, _, reg = decision(root, d, close_time(d))
        case = parallel(p, reg)
        alt = rerank(p["rows"], 0.40)
        extra = {
            r["symbol"]: alt.index(r["symbol"]) + 1
            for r in p["rows"]
            if r["failed"] == ["down_hit_rate"] and r["symbol"] in alt
        }
        frozen.append((case, extra, blocked(root, d, p["target"], close_time(d))))
    data, _ = training(root, REFERENCE_DAY, ASOF, {})
    labels = {(r["day"], r["symbol"]): r for r in outcomes(root, REFERENCE_DAY, ASOF)}
    cases = []
    for case, extra, veto in frozen:
        d = case["day"]
        new = []
        for s, rank in extra.items():
            y = target(labels[d, s], 1, ASOF)
            ok = y and y["feasible"] and y["train"]
            new.append(
                {
                    "symbol": s,
                    "rank": rank,
                    "veto": s in veto if veto is not None else None,
                    "net": y["net"] if ok else None,
                    "hit": y["hit"] if ok else None,
                    "reason": y["error"] if y else "PENDING",
                }
            )
        cases.append(dict(case, extra40=new))
    bad = [r for r in data if "down_hit_rate" in r["failed"]]
    only = [r for r in bad if r["failed"] == ["down_hit_rate"]]
    new = [r for c in cases for r in c["extra40"] if r["net"] is not None]
    return {
        "affected": len(bad),
        "won": sum(r["outcomes"][1]["hit"] for r in bad),
        "exclusive": len(only),
        "recovered": len(new),
        "hit_ranks": sorted(r["rank"] for r in new if r["hit"]),
        "lost": sum(r["net"] < 0 for r in new),
        "cases": cases,
    }
