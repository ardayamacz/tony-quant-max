"""Prospective diagnostics only. No live ranking, scheduling, orders or promotion."""

from collections import defaultdict
from datetime import date
from math import isfinite
from statistics import mean

from scipy.stats import binomtest, rankdata

from feedback_store import digest, instant
from market_rules import TZ

from .learn import RESPONSES, correct, estimate, predict
from .protocol import FEATURES, PROTOCOL, REGISTRY

LOWER = {"downside", "severe", "adverse"}
VERSION = digest(
    {
        "parent": PROTOCOL,
        "revision": 1,
        "population": "positive_net_same_day",
        "lower": sorted(LOWER),
        "paired": "core_vs_one_missing_excluded",
        "test": "completed_iso_weeks_sign_holm8",
        "window": "expanding_real_issuances",
    }
)


def separation(pairs, *, inverse=False):
    """Same-day pairs only, equal day weight and half credit for ties."""
    daily = defaultdict(list)
    hit = lag = 0
    for d, beats, value in pairs:
        if not isfinite(value):
            raise ValueError("invalid forecast")
        daily[d].append((int(beats), -value if inverse else value))
        hit += int(beats)
        lag += int(not beats)
    auc = []
    for day in daily.values():
        n = sum(k for k, _ in day)
        m = len(day) - n
        if n and m:
            ranks = rankdata([value for _, value in day])
            area = (
                sum(float(r) for (win, _), r in zip(day, ranks, strict=True) if win)
                - n * (n + 1) / 2
            )
            auc.append(area / (n * m))
    return {
        "beats": hit,
        "lags": lag,
        "joint_days": len(auc),
        "single_class_days": len(daily) - len(auc),
        "auc": mean(auc) if auc else None,
        "lower_better": inverse,
    }


def targets(matched):
    positives = [(r, p) for r, p in matched if r["y"]["net"] > 0]
    return {
        "net_positive": len(positives),
        "beats": sum(r["y"]["hit"] for r, _ in positives),
        "lags": sum(not r["y"]["hit"] for r, _ in positives),
        "by_target": {
            k: separation(
                (
                    (r["day"], r["y"]["hit"], p[k])
                    for r, p in positives
                    if k in p and r["y"][k] is not None
                ),
                inverse=k in LOWER,
            )
            for k in RESPONSES
        },
    }


def issue(data, status, inputs):
    """Freeze paired net predictions after eligibility. No retroactive predictions."""
    trials = {}
    if status["state"] != "SHADOW_FIT" or status["days"] < REGISTRY["minimum_days"]:
        return trials
    for key in FEATURES:
        if status["feature_tests"][key]["state"] != "DIAGNOSTIC":
            continue
        eligible = [s for s in sorted(inputs) if inputs[s]["extra"].get(key) is not None]
        sample = [r for r in data if r["extra"].get(key) is not None]
        if not eligible or len({r["day"] for r in sample}) < REGISTRY["minimum_days"]:
            continue
        models = [estimate(sample, "net", f, minimum=REGISTRY["minimum_days"]) for f in (None, key)]
        x = [inputs[s] for s in eligible]
        a, b = [predict(m, x) for m in models]
        trials[key] = {
            "model_hash": digest(models),
            "pairs": {
                s: [float(base), float(trial)]
                for s, base, trial in zip(eligible, a, b, strict=True)
            },
        }
    return trials


def measure(items, total, current_week):
    daily, weekly = defaultdict(list), defaultdict(list)
    for d, y, a, b in items:
        daily[d].append(abs(b - y["net"]) - abs(a - y["net"]))
    for d, errors in daily.items():
        week = date.fromisoformat(d).isocalendar()[:2]
        if week < current_week:
            weekly[week].append(mean(errors))
    effects = [mean(v) for v in weekly.values() if abs(mean(v)) > 1e-12]
    wins = sum(x < 0 for x in effects)

    def auc(index):
        return separation((t[0], t[1]["hit"], t[index]) for t in items if t[1]["net"] > 0)

    return {
        "state": "DIAGNOSTIC" if effects else "PENDING",
        "issued": total,
        "matched": len(items),
        "unavailable": total - len(items),
        "days": len(daily),
        "weeks": len(effects),
        "wins": wins,
        "mean_error_delta": mean(mean(v) for v in daily.values()) if daily else None,
        "control": auc(2),
        "trial": auc(3),
        "test": {"p": float(binomtest(wins, len(effects)).pvalue) if effects else None},
    }


def forward_checks(book, data, at):
    """One value per issued stock-day. Do not concatenate overlapping rolling test windows."""
    actual = {(r["day"], r["symbol"]): r for r in data}
    if len(actual) != len(data):
        raise ValueError("duplicate observed outcome")
    current_week = instant(at).astimezone(TZ).date().isocalendar()[:2]
    measured = {key: [] for key in FEATURES}
    issued = dict.fromkeys(FEATURES, 0)
    for day, record in sorted(book.items()):
        lab = record.get("lab", {})
        if (
            lab.get("monitor") != VERSION
            or lab.get("protocol") != PROTOCOL
            or not lab.get("factor_forecasts")
        ):
            continue
        if (
            lab["status"]["state"] != "SHADOW_FIT"
            or lab["status"]["days"] < REGISTRY["minimum_days"]
            or instant(record["issued"]) >= instant(at)
        ):
            raise ValueError("untimely factor release")
        for key, tr in lab["factor_forecasts"].items():
            for s, (a, b) in tr["pairs"].items():
                inp = lab["capture"]["inputs"][s]
                if inp["extra"].get(key) is None or not (isfinite(a) and isfinite(b)):
                    raise ValueError("missing feature or prediction")
                issued[key] += 1
                r = actual.get((day, s))
                if r is None:
                    continue
                if inp["id"] != r["id"] or not instant(record["issued"]) < instant(
                    r["seen"]
                ) < instant(at):
                    raise ValueError("unmatched factor outcome")
                measured[key].append((day, r["y"], a, b))
    return correct(
        {key: measure(items, issued[key], current_week) for key, items in measured.items()}
    )


def feature_report(status, forward):
    out = {}
    for key in FEATURES:
        old = status["feature_tests"][key]
        live = forward[key]
        valid = old.get("validation", {}).get("daily_error_delta")
        test = old.get("test", {}).get("daily_error_delta")
        corrected = live["test"].get("holm")
        if valid is None or test is None:
            signal = old["state"]
        elif valid < 0 <= test:
            signal = "OVERFIT_RISK"
        elif valid >= 0 and test >= 0:
            signal = "NO_OBSERVED_GAIN"
        elif valid >= 0 or test >= 0:
            signal = "UNSTABLE"
        elif (
            corrected is not None
            and corrected <= 0.05
            and live["mean_error_delta"] < 0
            and live["wins"] > live["weeks"] / 2
        ):
            signal = "EXPLORATORY_SUPPORT"
        else:
            signal = "AWAIT_FORWARD_REPLICATION"
        out[key] = {
            "state": signal,
            "split_days": old["days"],
            "validation_delta": valid,
            "test_delta": test,
            "test_holm": old.get("test", {}).get("holm"),
            "forward": live,
        }
    return out
