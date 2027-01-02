"""Read frozen SHADOW predictions after maturity. Does not refit, promote or write."""

from collections import defaultdict
from math import isfinite
from statistics import mean

from scipy.stats import rankdata

from feedback_store import instant, window
from market_rules import TZ, completed_session
from shadow_execution.capacity import CAPITAL, lots
from shadow_execution.execution import blocked, classify
from shadow_execution.exits import replay
from shadow_execution.models import targets
from weighted_book import filename, market, verify_day

from .orders import affordable, incomplete


def binary(pairs, cut):
    n = len(pairs)
    if not n:
        return {"n": 0, "brier": None, "auc": None}
    if any(not 0 <= p <= 1 or y not in (0, 1) for p, y in pairs):
        raise ValueError("probability")
    positive = sum(y for p, y in pairs)
    ranks = rankdata([p for p, y in pairs])
    correct = sum(y for p, y in pairs if p >= cut)
    flagged = sum(p >= cut for p, y in pairs)
    scores = [(p - y) ** 2 for p, y in pairs]
    auc = None
    if 0 < positive < n:
        u = (
            sum(float(r) * y for r, (_, y) in zip(ranks, pairs))
            - positive * (positive + 1) / 2
        )
        auc = u / (positive * (n - positive))
    return {
        "n": n,
        "events": positive,
        "brier": mean(scores),
        "auc": auc,
        "mean_probability": mean(p for p, y in pairs),
        "rate": positive / n,
        "threshold": cut,
        "alerts": flagged,
        "false_positive": flagged - correct,
        "missed": positive - correct,
        "precision": correct / flagged if flagged else None,
        "recall": correct / positive if positive else None,
    }


def path_stats(nets):
    capital = peak = 1.0
    dd = 0.0
    for x in nets:
        if not isfinite(x) or x < -1:
            raise ValueError("return")
        capital *= 1 + x
        peak = max(peak, capital)
        dd = min(dd, capital / peak - 1)
    return {
        "n": len(nets),
        "net": capital - 1 if nets else None,
        "dd": dd if nets else None,
    }


def paired_plan(book, settled, left, right, *, active=False):
    joint = []
    dropped = 0
    cash = 0
    for d, r in sorted(book.items()):
        if not all(k in r["plans"] for k in (left, right)) or (
            active and not r["weights"]["active"]
        ):
            continue
        z = settled.get(d, {})
        if not all(
            k in z and z[k]["net"] is not None and not z[k]["errors"]
            for k in (left, right)
        ) or any(incomplete(x) for k in (left, right) for x in r["plans"][k]["rows"]):
            dropped += 1
            continue
        if not z[left]["orders"] or not z[right]["orders"]:
            cash += 1
            continue
        joint.append((z[left]["net"], z[right]["net"]))
    return {
        "matched": len(joint),
        "missing": dropped,
        "no_common_trade": cash,
        left: path_stats([p[0] for p in joint]),
        right: path_stats([p[1] for p in joint]),
        "delta_mean": mean(b - a for a, b in joint) if joint else None,
    }


def _budget_risk(book, ledgers, at, name):
    """Additional open/close diagnostic for funded slots only. No refit or re-ranking.

    Called after score's identity and timestamp checks. Count all omitted slots.
    This pass is independent of the reference 10,000 TL screen.
    """
    by_day = defaultdict(list)
    pending = excluded = no_pred = funded = incomplete_slots = 0
    for day, record in sorted(book.items()):
        if not record["predictions"] or name not in record["plans"]:
            continue
        rows = record["plans"][name]["rows"]
        if len({v["symbol"] for v in rows}) != len(rows):
            raise ValueError("duplicate budget slot")
        for slot in rows:
            s, amount = slot["symbol"], slot["invested"]
            if incomplete(slot):
                incomplete_slots += 1
                continue
            if not amount:
                continue
            if (
                not 0 < amount <= slot["budget"]
                or slot["state"] != "PASS"
                or slot.get("policy")
                or slot.get("limits")
            ):
                raise ValueError("invalid funded slot")
            funded += 1
            pred = record["predictions"].get(s)
            if pred is None:
                no_pred += 1
                continue
            y = ledgers.get(day, {}).get(s)
            if not y or instant(y["available"]) >= instant(at):
                pending += 1
                continue
            if (
                y["status"] != "PROXY"
                or not 0 < affordable(amount, y["open"]) <= y["capacity"]
            ):
                excluded += 1
                continue
            truth = targets({"outcomes": {1: y}})
            by_day[day].append(
                (pred["loss"], truth["loss"], pred["stop"], truth["stop"])
            )
    pairs = [p for batch in by_day.values() for p in batch]
    daily = [mean((a - b) ** 2 for a, b, _, _ in batch) for batch in by_day.values()]
    return {
        "basis": "FUNDED_CLOSE_PRICE_PROXY",
        "days": len(by_day),
        "funded": funded,
        "missing_input": incomplete_slots,
        "no_prediction": no_pred,
        "pending": pending,
        "unusable": excluded,
        "loss": binary([(p[0], p[1]) for p in pairs], 0.15),
        "loss_brier_daily": mean(daily) if daily else None,
        "stop_touch": binary([(p[2], p[3]) for p in pairs if p[3] is not None], 0.5),
        "ambiguous_stop": sum(p[3] is None for p in pairs),
    }


def score(book, ledgers, settled, at):
    match = defaultdict(list)
    abs_errors = []
    ics = []
    top = []
    by_day = []
    n = 0
    pending = 0
    ambiguous = 0
    days = 0
    missing = 0
    for d, r in sorted(book.items()):
        tt = instant(r["issued"])
        if (
            r["kind"] != "SHADOW"
            or r["day"] != d
            or r["target"] != window(d, 1)[0]
            or tt >= instant(at)
            or tt.astimezone(TZ).date().isoformat() != d
            or completed_session(tt) != d
        ):
            raise ValueError("decision time")
        pred = r["predictions"]
        if not pred:
            continue
        if (
            r["ml"]["days"] < 102
            or r["ml"]["state"] != "SHADOW_FIT"
            or r["ml"]["promoted"]
        ):
            raise ValueError("premature shadow")
        joint = []
        for s, p in sorted(pred.items()):
            y = ledgers.get(d, {}).get(s)
            if not y or instant(y["available"]) >= instant(at):
                pending += 1
                continue
            seen = instant(y["available"])
            if (
                seen <= tt
                or completed_session(seen) < r["target"]
                or y["entry_day"] != r["target"]
                or y["end"] != r["target"]
                or y["n"] != 1
                or y["symbol"] != s
                or y["id"] != r["lab"]["capture"]["inputs"][s]["id"]
            ):
                raise ValueError("unmatched outcome")
            if any(
                not isfinite(p[k]) or not 0 <= p[k] <= 1 for k in ("loss", "stop", "up")
            ):
                raise ValueError("invalid probability")
            if (
                y["status"] != "PROXY"
                or not 0 < lots(10000, y["open"] * 1.001) <= y["capacity"]
            ):
                missing += 1
                continue
            if not all(isfinite(p[k]) for k in ("loss", "up", "stop", "net", "rank")):
                raise ValueError("nonfinite score")
            truth = targets({"outcomes": {1: y}})
            for k in ["loss", "stop", "up"]:
                if truth[k] is None:
                    ambiguous += 1
                else:
                    match[k].append((p[k], truth[k]))
            abs_errors.append(abs(p["net"] - truth["net"]))
            joint.append((s, p["rank"], truth["utility"], p["loss"], truth["loss"]))
            n += 1
        if not joint:
            continue
        days += 1
        by_day.append(mean((v[3] - v[4]) ** 2 for v in joint))
        if (
            len(joint) > 1
            and len({x[1] for x in joint}) > 1
            and len({x[2] for x in joint}) > 1
        ):
            from statistics import correlation

            ics.append(
                float(
                    correlation(
                        rankdata([x[1] for x in joint]), rankdata([x[2] for x in joint])
                    )
                )
            )
        if len(joint) == len(pred) and len(joint) >= 5:
            first = lambda j, joint=joint: {
                x[0] for x in sorted(joint, key=lambda x: (-x[j], x[0]))[:5]
            }
            top.append(len(first(1) & first(2)) / 5)
    return {
        "mode": "SHADOW",
        "promoted": False,
        "days": days,
        "observations": n,
        "price_reference_tl": 10000,
        "budget_risk": {
            k: _budget_risk(book, ledgers, at, k)
            for k in ("weighted", "calibrated", "birlesik5")
        },
        "pending": pending,
        "unusable": missing,
        "ambiguous_stop": ambiguous,
        "direction": binary(match["up"], 0.5),
        "net_mae": mean(abs_errors) if n else None,
        "loss": binary(match["loss"], 0.15),
        "loss_brier_daily": mean(by_day) if by_day else None,
        "stop_touch": binary(match["stop"], 0.5),
        "rank_ic": mean(ics) if ics else None,
        "rank_days": len(ics),
        "top5_overlap": mean(top) if top else None,
        "top5_days": len(top),
        "weights_active": paired_plan(book, settled, "equal", "weighted", active=True),
        "weights_total": paired_plan(book, settled, "equal", "weighted"),
        "limits": paired_plan(book, settled, "birlesik5", "limited5"),
        "sector": paired_plan(book, settled, "birlesik5", "sector5"),
        "correlation": paired_plan(book, settled, "birlesik5", "correlation5"),
    }


def opportunity(root, book, day, at):
    prior = next((r for r in book.values() if r["target"] == day), None)
    if prior is None:
        return {"state": "NO_PRIOR_SHADOW"}
    if not filename(root, day).is_file():
        return {"state": "MISSING_PATH"}
    session = verify_day(root, day)
    b = market(root, day)
    choice = session["decision"]
    if (
        choice["signal"] != prior["day"]
        or choice.get("sha256") != prior["technical"]
        or not instant(prior["issued"]) < instant(session["observed"]) < instant(at)
        or instant(b["seen"]) >= instant(at)
    ):
        raise ValueError("execution linkage")
    veto = blocked(root, prior["day"], day, prior["at"])
    rows = prior["plans"]["birlesik5"]["rows"]
    if [r["symbol"] for r in rows] != [r["symbol"] for r in session["rows"]]:
        raise ValueError("basket mismatch")
    review = []
    for slot, q in zip(rows, session["rows"], strict=True):
        s = slot["symbol"]
        entry = {
            "symbol": s,
            "rank": slot["rank"],
            "liquidity": slot["state"],
            "budget": slot["budget"],
            "realized": False,
        }
        review.append(entry)
        if q.get("error"):
            entry["state"] = "MISSING"
            continue
        bar = b["bars"][s]
        policy = classify(s, bar, q["flags"], veto)
        if q["weight"] * CAPITAL // 100 != slot["budget"] or q["rank"] != slot["rank"]:
            raise ValueError("sizing drift")
        entry.update(
            state=policy["state"],
            flags=q["flags"],
            policy=policy["policy"],
            unknown=policy["unknown"],
        )
        if policy["state"] != "NO_FLAG" or slot["unverified"] or slot["policy"]:
            continue
        atr = prior["atr"].get(s)
        alloc = lots(slot["budget"], q["entry"])
        if not alloc or alloc > bar["av"]:
            continue
        for mode in ("standard", "atr", "tp_only"):
            if mode == "atr" and not atr:
                continue
            path = replay(q["proof"]["extrema"], q["entry"], q["close"], mode, atr)
            if path["remaining"] and (
                not bar.get("bid")
                or bar["cc"] != q["close"]
                or bar["cv"] * 3 < alloc * path["remaining"]
            ):
                continue
            entry[mode] = path["net"]
    admitted = [r for r in review if r["liquidity"] == "PASS"]
    missed = [r for r in review if r["liquidity"] == "CAPACITY" and "standard" in r]
    paired = [r for r in admitted if "atr" in r and "standard" in r]
    return {
        "state": "PRICE_ONLY",
        "day": day,
        "rows": review,
        "capacity_exclusions": sum(r["liquidity"] == "CAPACITY" for r in review),
        "measurable_skips": len(missed),
        "skipped_gains": sum(r["budget"] * max(0, r["standard"]) for r in missed)
        if missed
        else None,
        "avoided_losses": sum(r["budget"] * max(0, -r["standard"]) for r in missed)
        if missed
        else None,
        "atr_pairs": len(paired),
        "atr_mean_edge": mean(r["atr"] - r["standard"] for r in paired)
        if paired
        else None,
        "atr_cushioned": sum(
            r["tp_only"] < 0 and r["atr"] > r["tp_only"]
            for r in paired
            if "tp_only" in r
        ),
        "atr_vs_tp_n": sum("tp_only" in r for r in paired),
    }
