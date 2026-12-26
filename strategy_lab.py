"""Offline, paired instruments only. No parameter tuning or promotion."""

from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter
import sys, zipfile
import numpy as np
from regime_desk import timing, indicators, stop_fill, budget, plans, TREND, VOL, CHOP
from feedback_store import window, freeze, digest
from market_rules import FEE, net_return
from selection_watch import load, write
from research_race import (
    mean,
    periods,
    top,
    score_basket,
    paired,
    CAPITAL,
    SEED,
    corr,
    BASE,
)


def km(states):
    """Deterministic K-means with expanding prior only. Names refer to matching centroids."""
    prior = []
    out = {}
    targets = [TREND, CHOP, VOL]
    for day, a in states.items():
        z = [a["above20"], a["above50"], a["vol_pct"]]
        if None in z:
            continue
        if len(prior) >= 40:
            centers = np.array([[0.65, 0.6, 0.3], [0.35, 0.4, 0.4], [0.5, 0.5, 0.9]])
            x = np.asarray(prior)
            for _ in range(12):
                labels = ((x[:, None, :] - centers) ** 2).sum(2).argmin(1)
                centers = np.array(
                    [
                        x[labels == i].mean(0) if (labels == i).any() else c
                        for i, c in enumerate(centers)
                    ]
                )
            out[day] = targets[int(((centers - z) ** 2).sum(1).argmin())]
        prior.append(z)
    return out


def tlref(folder):
    with zipfile.ZipFile(folder / "TLREFORANI_D.zip") as f:
        rows = f.read(f.namelist()[0]).decode("utf-16").splitlines()
    if "NOTLAR/NOTES" in rows:
        rows = rows[: rows.index("NOTLAR/NOTES")]
    return {
        datetime.strptime(a[0], "%d/%m/%Y").date().isoformat(): float(a[5]) / 36500
        for a in (r.split(";") for r in rows[1:] if r)
    }


def sized(rows, day, weights):
    if len(rows) != 3 or weights is None:
        return dict(status="INCOMPLETE", net=None)
    out = dict(
        net=0.0, gross=0.0, cost=0.0, turnover=0.0, active=0, symbols=[], status="PROXY"
    )
    for r, w in zip(rows, weights):
        s = r["symbol"]
        y = r["outcomes"][1]
        if y["entry_day"] != window(day, 1)[0]:
            raise ValueError("window")
        if w <= 0 or y["status"] in ("GROSS_SETTLEMENT", "LOCKED"):
            continue
        if y["status"] != "PROXY":
            return dict(net=None, status=y["status"])
        qty = int(CAPITAL * min(0.1, w) / (y["open"] * (1 + FEE)))
        if qty > y["capacity"]:
            return dict(net=None, status="CAPACITY")
        if qty == 0:
            continue
        out["symbols"].append(s)
        out["active"] += 1
        out["gross"] += qty * (y["close"] - y["open"]) / CAPITAL
        out["cost"] += qty * (y["close"] + y["open"]) * FEE
    out["net"] = out["gross"] - out["cost"] / CAPITAL
    out["turnover"] = out["cost"] / FEE / CAPITAL
    return out


def books(day, rows, f, state, cluster):
    a = top(rows)
    base = np.array([-r["rank"] for r in a])
    b = {"BASE": score_basket(day, a, base), "CASH": score_basket(day, a, None)}
    t = {
        r["symbol"]: timing(f, day, r["symbol"], r["features"]["relative_20"])
        for r in a
    }
    vec = [t[r["symbol"]] for r in a]
    for k, name in [
        ("RS", "relative_20"),
        ("STRENGTH", "daily_excess"),
        ("DEFENSE", "down_excess"),
        ("VOLUME", "volume_ratio"),
        ("LIQUID", "median_turnover_try"),
    ]:
        b[k] = score_basket(day, a, np.array([r["features"][name] for r in a]))
    for key, factor in [
        ("MOM", lambda x: x["momentum"]),
        ("TREND", lambda x: x["ema20"] / x["ema50"]),
        ("BREAKOUT", lambda x: x["c"] / x["prior_high"]),
        ("PULLBACK", lambda x: x["pullback"]),
        ("REVERSION", lambda x: -x["momentum"]),
        ("LOW_VOL", lambda x: -x["vol"]),
        ("ENTRY", lambda x: x["entry"]),
    ]:
        b[key] = (
            score_basket(day, a, np.array([factor(v) for v in vec]))
            if all(vec)
            else dict(net=None, status="FEATURE_GAP")
        )
    for k, st in [("ROTATE", state), ("KMEANS", cluster)]:
        b[k] = (
            b[{VOL: "LOW_VOL", TREND: "MOM", CHOP: "PULLBACK"}[st]]
            if st
            else dict(net=None, status="REGIME_GAP")
        )
    liq = [r for r in rows if "liquidity" not in r["failed"]]
    for seed in range(3):
        rnd = np.random.default_rng(SEED + seed + int(day.replace("-", "")))
        b["RANDOM_" + str(seed)] = score_basket(day, liq, rnd.random(len(liq)))
    for key, fn in [
        ("MOM_LIQ", lambda r: f["momentum"].at[day, r["symbol"]]),
        ("RS_LIQ", lambda r: r["features"]["relative_20"]),
    ]:
        z = np.array([fn(r) for r in liq])
        b[key] = (
            score_basket(day, liq, z)
            if np.isfinite(z).all()
            else dict(net=None, status="FEATURE_GAP")
        )
    # All liquid names at equal nominal allocation within the same 30% sleeve, no cherry picking.
    y = [r["outcomes"][1] for r in liq]
    issues = Counter(
        i["status"]
        for i in y
        if i["status"] not in ("PROXY", "GROSS_SETTLEMENT", "LOCKED")
    )
    q = [
        int(0.30 * CAPITAL / len(liq) / (i["open"] * (1 + FEE)))
        if i["status"] == "PROXY"
        else 0
        for i in y
    ]
    if any(n and n > i["capacity"] for i, n in zip(y, q)):
        issues["CAPACITY"] += 1
    b["EQUAL_LIQ"] = (
        dict(net=None, status="INCOMPLETE", issues=dict(issues))
        if issues or not liq
        else dict(
            net=sum(
                n * (i["close"] * (1 - FEE) - i["open"] * (1 + FEE))
                for n, i in zip(q, y)
                if n
            )
            / CAPITAL,
            symbols=[r["symbol"] for r, n in zip(liq, q) if n],
            status="PROXY",
        )
    )
    alloc = {"STATIC": [0.10] * 3, "REGIME": [0.05 if state == VOL else 0.10] * 3}
    for key in ["INVERSE_VOL", "SHRINK", "VOL_TARGET", "ENTRY50"]:
        alloc[key] = None
    if len(vec) >= 3 and all(vec[:3]):
        vol = np.array([v["vol"] for v in vec[:3]])
        inv = 1 / np.maximum(vol, 1e-8)
        alloc.update(
            INVERSE_VOL=inv / inv.sum() * 0.3,
            SHRINK=0.05 + inv / inv.sum() * 0.15,
            VOL_TARGET=0.1 * 0.02 / np.maximum(vol, 1e-8),
            ENTRY50=[0.1 if y["entry"] >= 50 else 0 for y in vec[:3]],
        )
    for k, w in alloc.items():
        b[k] = sized(a[:3], day, w)
    return b, t


def redundancy(rows):
    out = []
    keys = [
        "BASE",
        "RS",
        "MOM",
        "TREND",
        "VOLUME",
        "LIQUID",
        "DEFENSE",
        "PULLBACK",
        "LOW_VOL",
        "STRENGTH",
        "REVERSION",
        "BREAKOUT",
    ]
    for i, k in enumerate(keys):
        for h in keys[i + 1 :]:
            common = [
                (row["books"][k], row["books"][h])
                for row in rows
                if row["books"][k]["net"] is not None
                and row["books"][h]["net"] is not None
            ]
            if not common:
                continue
            a, b = np.array([[x["net"], y["net"]] for x, y in common]).T

            def dd(x):
                path = np.cumprod(np.r_[1, 1 + x])
                return (path / np.maximum.accumulate(path) - 1)[1:]

            overlap = mean(
                [len(set(x["symbols"]) & set(y["symbols"])) / 3 for x, y in common]
            )
            c = corr(a, b)
            out.append(
                dict(
                    pair=[k, h],
                    n=len(a),
                    corr=c,
                    dd_corr=corr(dd(a), dd(b)),
                    overlap=overlap,
                    grouped=bool(
                        len(a) >= 10 and c is not None and c > 0.8 and overlap >= 2 / 3
                    ),
                )
            )
    return out


RISKS = (0.001, 0.002, 0.003, 0.005, 0.0075, 0.01)


def scenarios(day, r, t, markets, state):
    """All first-three signals retained. Missing information is a recorded reason."""
    y = r["outcomes"][1]
    s = r["symbol"]
    out = dict(symbol=s, day=day, status=y["status"], risk={}, exits={}, timing={})
    if y["status"] != "PROXY":
        return out
    if not t:
        out["status"] = "FEATURE_GAP"
        return out
    a, z = window(day, 2)
    bar = markets[a]["bars"][s]
    op = bar["o"]
    adv = r["features"]["median_turnover_try"]
    atr = t["atr"]
    n = int(0.10 * CAPITAL / (op * (1 + FEE)))
    if n > y["capacity"] or n == 0:
        out["status"] = "CAPACITY"
        return out
    out.update(lots=n, same_day=y["net"], mae=y["mae"], mfe=y["mfe"], atr=atr, open=op)

    def sale(price):
        return n * (price * (1 - FEE) - op * (1 + FEE)) / CAPITAL

    out["exits"]["TIME"] = sale(bar["c"])
    for label, stop, target in [
        ("FIXED", op * 0.97, float("inf")),
        ("ATR", op - 1.5 * atr, float("inf")),
        ("ATR_TARGET", op - 1.5 * atr, op + 3 * atr),
    ]:
        px, why = stop_fill(bar, stop, target)
        out[label] = why
        out["exits"][label] = sale(px)
    out["exits"]["HALF"] = (
        sale(bar["c"]) + (n // 2) * (op + 2 * atr - bar["c"]) * (1 - FEE) / CAPITAL
        if bar["h"] >= op + 2 * atr
        else sale(bar["c"])
    )
    for risk in RISKS:
        qty = budget(op, op - 1.5 * atr, adv, risk, state)
        out["risk"][str(risk)] = dict(qty=qty, net=out["exits"]["TIME"] * qty / n)
    two = r["outcomes"].get(2)
    out["second"] = two and two["status"]
    if not two or two["status"] != "PROXY":
        return out
    last = markets[z]["bars"][s]
    if n > last["cv"] or n > bar["cv"]:
        out["second"] = "CAPACITY"
        return out
    # One lot path for timing comparison. Only opening/closing auctions are assumed.
    out["timing"]["OPEN"] = two["net"]
    out["timing"]["CLOSE"] = net_return(bar["c"], last["c"])
    out["entry_efficiency"] = (bar["h"] - op) / (bar["h"] - bar["l"])
    for label, flag in [
        ("RETEST", op <= t["ema20"]),
        ("LIMIT_ATR", op <= t["c"] - 0.5 * atr),
    ]:
        out["timing"][label] = two["net"] if flag else None
    # Confirmation on a completed bar, enter the following auction, never the same bar.
    for label, flag in [
        ("BREAKOUT", bar["c"] > t["prior_high"]),
        ("VCB", t["vcb"] and bar["c"] > t["h"]),
    ]:
        if not flag:
            out["timing"][label] = None
        elif (
            not last["gross"]
            and last["ao"] == last["o"]
            and last["av"]
            and last["av"] >= n
        ):
            out["timing"][label] = net_return(last["o"], last["c"])
        else:
            out.setdefault("unverified", []).append(label)

    # Exit levels fixed before session two. No intrabar high used for that session's trailing stop.
    def exit_bar(px):
        return sale(px)

    trail, reason = stop_fill(last, bar["h"] - 2 * atr, float("inf"))
    out["trail_reason"] = reason
    out["day2"] = dict(TIME=sale(last["c"]), TRAIL=exit_bar(trail))
    if last["ao"] == last["o"] and last["av"] and last["av"] >= n:
        for k, condition in [
            ("MA", bar["c"] < t["ema20"]),
            ("RS", y["gross"] < y["bm"]),
            ("PARABOLIC", bar["c"] - t["ema20"] >= 3 * atr),
        ]:
            out["day2"][k] = sale(last["o"] if condition else last["c"])
    return out


def execution(obs):
    valid = [v for v in obs if v["status"] == "PROXY"]
    second = [v for v in valid if v.get("day2")]
    out = dict(
        status=dict(Counter(v["status"] for v in obs)),
        second=dict(Counter(str(v.get("second")) for v in valid)),
        count=len(obs),
        entry_efficiency=mean([v.get("entry_efficiency") for v in second]),
    )
    out["unverified"] = dict(
        Counter(a for v in second for a in v.get("unverified", []))
    )
    for k in ("exits", "risk", "timing", "day2"):
        out[k] = {}
        for name in sorted(set().union(*(x.get(k, {}) for x in valid))):
            vals = [x[k][name] for x in valid if name in x.get(k, {})]
            arr = [v["net"] if isinstance(v, dict) else v for v in vals]
            out[k][name] = dict(
                n=len(arr),
                fills=sum(
                    v is not None and (k != "risk" or vals[i]["qty"] > 0)
                    for i, v in enumerate(arr)
                ),
                avg_including_cash=mean([0 if v is None else v for v in arr]),
                mean_filled=mean(
                    [v for i, v in enumerate(arr) if k != "risk" or vals[i]["qty"] > 0]
                ),
                min=min([v or 0 for v in arr]),
                max=max([v or 0 for v in arr]),
            )
    return out


def run(m, d, ref, radar):
    states, changes, f = indicators(m)
    clusters = km(states)
    trace = {}
    report = {}
    for part, dates in periods(d).items():
        if part == "train":
            continue
        rows = []
        trades = []
        for day in dates:
            state = states[day]["state"]
            b, t = books(day, d[day], f, state, clusters.get(day))
            ix = m[window(day, 1)[0]]["benchmark"]
            rows.append(
                dict(
                    day=day,
                    regime=state,
                    cluster=clusters.get(day),
                    books=b,
                    benchmark=ix[1] / ix[0] - 1,
                    tlref=ref.get(day),
                )
            )
            # Keep second session inside the phase's label boundary.
            for r in top(d[day])[:3]:
                rec = (
                    scenarios(day, r, t[r["symbol"]], m, state)
                    if day != dates[-1]
                    else None
                )
                if rec is not None:
                    trades.append(rec)
        trace[part] = dict(days=rows, trades=trades)
        results = {k: paired(rows, k) for k in rows[0]["books"]}
        for k, res in results.items():
            valid = [
                r
                for r in rows
                if r["books"]["BASE"]["net"] is not None
                and r["books"][k]["net"] is not None
                and r["tlref"] is not None
            ]
            res.update(
                reference_n=len(valid),
                tlref_delta=mean([r["books"][k]["net"] - r["tlref"] for r in valid]),
            )
        report[part] = dict(
            strategy=results,
            execution=execution(trades),
            similarity=redundancy(rows),
            clusters=dict(Counter(str(r["cluster"]) for r in rows)),
            regimes=dict(Counter(str(r["regime"]) for r in rows)),
        )
    day = max(m)
    if radar["session"] != day:
        raise ValueError("different radar")
    replay = dict(
        plans(radar, m[day], states, f, {}, {}),
        kind="REPLAY",
        origin="THB 170",
        transitions=changes,
        observations=0,
    )
    trace.update(states=states, clusters=clusters)
    return report, trace, replay


def save(m, d, ref, radar, dest, commit):
    times = []
    fingerprint = None
    for i in range(3):
        t = perf_counter()
        summary, trace, preview = run(m, d, ref, radar)
        times.append(perf_counter() - t)
        stamp = digest([summary, trace, preview])
        if fingerprint and stamp != fingerprint:
            raise ValueError("nondeterministic")
        fingerprint = stamp
    manifest = dict(
        id="C-01-" + stamp[:12],
        baseline=BASE,
        seed=SEED,
        commit=commit,
        result=stamp,
        cut="2026-12-18",
        replay_day=max(m),
        input_hash=digest(
            [[k, m[k]["digest"], m[k]["benchmark"], ref.get(k)] for k in sorted(m)]
        ),
        hypothesis="Giriş ve rejim filtresi BASE seçimine göre net farkı artırır.",
        acceptance="Her iki kesitte 15 eşleşme ve pozitif alt sınır, düzeltilmiş p ≤ 0,05. Bağımsız ileri gözlem ayrıca gerekli.",
        decision="SHADOW / ARAŞTIRMA",
        financial="strategy.json",
        risk="Günlük OHLC ve açık artırma kapasitesi. Gerçek fill yok.",
        rollback="Gölge çağrısını devre dışı bırak, kayıtları koru.",
        seconds=dict(samples=times, median=median(times), p95=max(times)),
    )
    freeze(dest / "strategy-trace.json.gz", trace)
    write(dest / "strategy.json", summary)
    write(dest / "desk-replay.json", preview)
    write(dest / "C-01.json", manifest)


if __name__ == "__main__":
    from audit_replay import panel, replay

    folder = Path(sys.argv[1])
    m, symbols = panel(folder)
    save(
        m,
        replay(m, symbols),
        tlref(folder),
        load(Path("output/xtony/latest.json")),
        Path(sys.argv[3]),
        sys.argv[2],
    )
