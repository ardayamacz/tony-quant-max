"""Frozen daily cohorts and forward-only benchmark comparison, not an investable index."""

import json, math
from datetime import date, datetime
from zoneinfo import ZoneInfo
import numpy as np

HORIZONS = (1, 2, 3, 5, 10, 15, 20)
from market_rules import net_return, next_session, PRODUCTION


def finite_positive(x):
    try:
        return math.isfinite(float(x)) and float(x) > 0
    except (ValueError, TypeError):
        return False


def evaluate_cohort(rec, benchmark, load, as_of):
    publish = (
        datetime.fromisoformat(rec["generated_utc"])
        .astimezone(ZoneInfo("Europe/Istanbul"))
        .date()
        .isoformat()
    )
    # Target dates come from the session calendar, never from available prices.
    days = []
    day = max(publish, rec["session"])
    for _ in range(max(HORIZONS)):
        day = next_session(date.fromisoformat(day))
        if day > as_of:
            break
        days.append(day)
    result = rec.setdefault("horizons", {})
    for n in HORIZONS:
        key = str(n)
        if key in result and result[key].get("status") == "OBSERVED":
            continue
        if len(days) < n:
            result[key] = {"status": "PENDING", "sessions_elapsed": len(days)}
            continue
        window = days[:n]
        start, end = window[0], window[-1]
        missing_bm = [d for d in window if d not in benchmark.index]
        if missing_bm or not benchmark.index.is_unique or not benchmark.index.is_monotonic_increasing:
            result[key] = {"status":"INCOMPLETE", "reason":"missing or ambiguous benchmark session",
                           "entry":start, "end":end, "missing_sessions":missing_bm}
            continue
        if any(not finite_positive(v) for v in benchmark.loc[window, ["open","close","adj_close"]].to_numpy().flat):
            result[key] = {"status":"INCOMPLETE", "reason":"invalid benchmark"}
            continue
        if len(set(rec.get("symbols", []))) != len(rec.get("symbols", [])):
            result[key] = {"status":"INCOMPLETE", "reason":"duplicate symbol"}
            continue
        returns = []
        missing = []
        for sym in rec.get("symbols", []):
            f = load(sym)
            if f is None or not f.index.is_unique or not all(d in f.index for d in window):
                missing.append(sym)
                continue
            a = f.loc[start]
            z = f.loc[end]
            bars = f.loc[window]
            if (
                not all(finite_positive(x) for x in bars[["open","high","low","close","adj_close","volume"]].to_numpy().flat)
                or not (
                    (bars.volume > 0)
                    & (bars.high > bars.low)
                    & bars.open.between(bars.low, bars.high)
                    & bars.close.between(bars.low, bars.high)
                ).all()
            ):
                missing.append(sym)
                continue
            # Use the originally recorded factor when available. Require the signal bar for legacy records.
            factor = rec.get("factors", {}).get(sym)
            if factor is None and rec["session"] in f.index:
                prior = f.loc[rec["session"]]
                if finite_positive(prior.close) and finite_positive(prior.adj_close):
                    factor = float(prior.adj_close / prior.close)
            if (
                factor is None
                or not finite_positive(factor)
                or not ((bars.adj_close / bars.close / factor - 1).abs() <= 0.001).all()
            ):
                missing.append(sym)
                continue
            adjusted_open = float(a.open * a.adj_close / a.close)
            gross = float(z.adj_close / adjusted_open - 1)
            if not math.isfinite(gross) or gross <= -1:
                missing.append(sym)
                continue
            returns.append(
                {"symbol": sym, "net_proxy": float(net_return(adjusted_open, z.adj_close)),
                 "entry_open":float(a.open), "exit_close":float(z.close)}
            )
        if missing or not returns:
            result[key] = {
                "status": "INCOMPLETE",
                "entry": str(start),
                "end": str(end),
                "missing_count": len(missing), "missing_symbols": missing,
            }
            # Keep the full basket INCOMPLETE. A different, already frozen subset can
            # still be measured if *all its own members* passed the same checks.
            if n == 1 and returns:
                bar = benchmark.loc[start]
                result[key]["verified_members"] = returns
                result[key]["verified_index"] = {"open": float(bar.open), "close": float(bar.close)}
            continue
        a = benchmark.loc[start]
        z = benchmark.loc[end]
        if not all(
            finite_positive(x) for x in (a.open, a.close, a.adj_close, z.adj_close)
        ):
            result[key] = {"status": "INCOMPLETE", "reason": "invalid benchmark"}
            continue
        bm = float(z.adj_close / (a.open * a.adj_close / a.close) - 1)
        rr = [r["net_proxy"] for r in returns]
        result[key] = {
            "status": "OBSERVED",
            "entry": str(start),
            "end": str(end),
            "net_proxy": float(np.mean(rr)),
            "cost_version": PRODUCTION.version, "fee_each_side": PRODUCTION.side,
            "index_open": float(a.open), "index_close": float(z.close),
            "benchmark": bm,
            "excess": float(np.mean(rr) - bm),
            "positive_fraction": float(np.mean(np.array(rr) > 0)),
            "members": len(rr),
            "member_returns": returns,
        }
        if n == 1:
            i = benchmark.index.get_loc(start)
            if i > 0 and finite_positive(benchmark.adj_close.iloc[i - 1]):
                result[key]["market_close_return"] = float(
                    a.adj_close / benchmark.adj_close.iloc[i - 1] - 1
                )
    return rec


def summary(history):
    cohorts = sorted(history.get("baskets", []), key=lambda r:(r["generated_utc"],r["session"]))
    stats = {}
    curve = []
    idx = 100.0
    bmidx = 100.0
    for n in HORIZONS:
        vals = [
            r["horizons"][str(n)]
            for r in cohorts
            if r.get("horizons", {}).get(str(n), {}).get("status") == "OBSERVED"
        ]
        by_end = {}
        for x in vals:
            by_end.setdefault(x["end"], x)
        vals = list(by_end.values())
        downs = (
            [x for x in vals if x["benchmark"] < 0] if n == 1 else []
        )
        stats[str(n)] = {
            "observed": len(vals),
            "pending_or_incomplete": sum(
                r.get("horizons", {}).get(str(n), {}).get("status") != "OBSERVED"
                for r in cohorts
            ),
            "duplicates_excluded": sum(
                r.get("horizons", {}).get(str(n), {}).get("status") == "OBSERVED"
                for r in cohorts
            )
            - len(vals),
            "mean_net_proxy": float(np.mean([x["net_proxy"] for x in vals]))
            if vals
            else None,
            "mean_excess": float(np.mean([x["excess"] for x in vals]))
            if vals
            else None,
            "positive_basket_fraction": float(
                np.mean([x["net_proxy"] > 0 for x in vals])
            )
            if vals
            else None,
            "direction_basis": "OPEN_TO_CLOSE" if n == 1 else None,
            "down_market_observations": len(downs) if n == 1 else None,
            "positive_in_down_market_fraction": float(
                np.mean([x["net_proxy"] > 0 for x in downs])
            )
            if downs
            else None,
        }
    # Deduplicate same execution session, first published basket wins. Do not fill missing days with zero.
    seen = set()
    ordered = sorted(cohorts, key=lambda x: (x["generated_utc"], x["session"]))
    points = []
    for r in ordered:
        o = r.get("horizons", {}).get("1", {})
        if o.get("status") == "OBSERVED" and o["end"] not in seen:
            seen.add(o["end"])
            points.append(o)
    for o in sorted(points, key=lambda x: x["end"]):
        idx *= 1 + o["net_proxy"]
        bmidx *= 1 + o["benchmark"]
        curve.append(
            {
                "day": o["end"],
                "XTONY": idx,
                "BIST 100": bmidx,
                "net_proxy": o["net_proxy"],
                "benchmark": o["benchmark"],
            }
        )
    return {
        "base": 100,
        "cohorts": len(cohorts),
        "observed_sessions": len(curve),
        "stats": stats,
        "curve": curve,
        "method": f"Equal-weight basket from next session open to close, {PRODUCTION.round_trip_bps:g} bps round-trip; compounded only on observed common sessions, missing days excluded. Multi-day cohorts overlap, not independent or compounded into index. No executable fills, no validated strategy. 60 observed sessions required before preliminary evaluation.",
    }


def update(db, core, rad, path):
    history = (
        json.loads(path.read_text())
        if path.exists()
        else {"name": "XTONY forward observation", "baskets": []}
    )
    b = core.load(db, core.CFG["benchmark"])
    cache = {}

    def load(s):
        if s not in cache:
            cache[s] = core.load(db, s)
        return cache[s]

    for rec in history["baskets"]:
        evaluate_cohort(rec, b, load, rad["session"])
    if rad["status"] == "CANDIDATES" and not any(
        r["session"] == rad["session"] for r in history["baskets"]
    ):
        evidence = [
            {k: v for k, v in row.items() if k not in ("chart", "ohlcv")}
            for row in rad["candidates"]
        ]
        factors = {
            row["symbol"]: row["ohlcv"][-1]["adj_close"] / row["ohlcv"][-1]["close"]
            for row in rad["candidates"]
            if row.get("ohlcv")
        }
        history["baskets"].append(
            {
                "factors": factors,
                "session": rad["session"],
                "generated_utc": rad["generated_utc"],
                "regime": rad["regime"],
                "symbols": [r["symbol"] for r in evidence],
                "evidence": evidence,
                "rules": rad["rules"],
                "eligible_count":rad.get("eligible_count"),
                "selection_audit":rad.get("selection_audit"),
                "horizons": {
                    str(n): {"status": "PENDING", "sessions_elapsed": 0}
                    for n in HORIZONS
                },
            }
        )
    history["performance"] = summary(history)
    history["limitations"] = history["performance"]["method"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(history, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return history
