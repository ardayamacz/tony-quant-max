"""Daily cross sections, separate research book. No broker, model change or network."""

from collections import Counter
from datetime import date
from math import floor, isfinite
import numpy as np
import pandas as pd
from feedback_store import read, freeze, digest, measure, instant, window, utc
from market_rules import TZ, FEE, completed_session, is_calendar_verified, trading_end
from selection_watch import write, load

CAPITAL = 100000
SPANS = (5, 10, 20, 50, 150, 200)
TREND = "QUIET_TREND"
CHOP = "MEAN_REVERT_CHOP"
VOL = "VOL_EXPANSION"
EVENT = "MACRO_EVENT_RISK"


def number(x):
    return float(x) if pd.notna(x) and isfinite(x) else None


def regimes(inputs, events=None):
    """First state is provisional. Two confirmations and at least two sessions except event override."""
    old, streak, waiting, count = None, 0, None, 0
    out = {}
    transitions = Counter()
    for day, row in sorted(inputs.items()):
        a, v, w = row["above20"], row["vol_pct"], row["above50"]
        event = (events or {}).get(day)
        if event and instant(event["known"]).astimezone(TZ).date().isoformat() >= day:
            raise ValueError("event not known before session")
        raw = EVENT if event and event["risk"] else None
        if not raw and None not in (a, v, w):
            raw = VOL if v >= 0.8 else TREND if a >= 0.55 and w >= 0.5 else CHOP
        if not raw:
            out[day] = dict(row, state=None, raw=None, duration=0, confidence=None)
            old, streak, waiting, count = None, 0, None, 0
            continue
        count = count + 1 if waiting == raw else 1
        waiting = raw
        before = old
        if not old or raw == EVENT or (streak >= 2 and count >= 2):
            old = raw
        streak = streak + 1 if before == old else 1
        if before:
            transitions[before + "→" + old] += 1
        # Rule agreement, not a probability of profit.
        votes = {
            TREND: [
                a is not None and a >= 0.55,
                w is not None and w >= 0.5,
                v is not None and v < 0.8,
            ],
            VOL: [v is not None and v >= 0.8, v is not None and v >= 0.9],
            CHOP: [
                a is not None and a < 0.55,
                w is not None and w < 0.5,
                v is not None and v < 0.8,
            ],
            EVENT: [bool(event and event["risk"])],
        }
        out[day] = dict(
            row,
            state=old,
            raw=raw,
            duration=streak,
            confidence=float(np.mean(votes[old])),
            macro=event,
            sector=None,
        )
    return out, dict(transitions)


def matrices(x, benchmark, valid):
    """No filling across missing sessions. EMA requires a complete rolling window."""
    c, h, l, v = (x[k].where(valid) for k in ("c", "h", "l", "v"))
    c = c.where(c > 0)
    r = c.pct_change(fill_method=None)
    e = {
        k: c.ewm(span=k, adjust=False, min_periods=k)
        .mean()
        .where(c.rolling(k).count() == k)
        for k in SPANS
    }

    def ratio(s):
        return s.gt(0).where(s.notna()).mean(axis=1)

    high = h.shift().rolling(20).max()
    low = l.shift().rolling(20).min()
    tr = h.combine(c.shift(), np.maximum) - l.combine(c.shift(), np.minimum)
    atr = tr.rolling(14).mean()
    up = h.diff()
    down = -l.diff()
    pos = up.where((up > down) & (up > 0), 0).where(up.notna()).rolling(14).sum()
    neg = down.where((down > up) & (down > 0), 0).where(down.notna()).rolling(14).sum()
    adx = (100 * (pos - neg).abs() / (pos + neg).replace(0, np.nan)).rolling(14).mean()
    bbw = 4 * c.rolling(20).std() / c.rolling(20).mean()
    vol = benchmark.pct_change(fill_method=None).rolling(20).std()
    pct = vol.rolling(60, min_periods=30).rank(pct=True)
    dims = pd.DataFrame(
        dict(
            above20=ratio(c - e[20]),
            above50=ratio(c - e[50]),
            above150=ratio(c - e[150]),
            above200=ratio(c - e[200]),
            adv=(r > 0).sum(axis=1),
            dec=(r < 0).sum(axis=1),
            n=r.count(axis=1),
            new_high=(h > high).sum(axis=1).where(high.notna().any(axis=1)),
            new_low=(l < low).sum(axis=1).where(low.notna().any(axis=1)),
            n20=e[20].count(axis=1),
            n50=e[50].count(axis=1),
            n150=e[150].count(axis=1),
            n200=e[200].count(axis=1),
            atr_pct=(atr / c).median(axis=1),
            adx=adx.median(axis=1),
            bbw=bbw.median(axis=1),
            vol_pct=pct,
        )
    )
    inputs = {
        str(day): {k: number(val) for k, val in row.items()}
        for day, row in dims.to_dict(orient="index").items()
    }
    states, changes = regimes(inputs)
    return (
        states,
        changes,
        dict(
            c=c,
            h=h,
            l=l,
            v=v,
            atr=atr,
            prior_high=high,
            prior_low=low,
            vol=r.rolling(20).std(),
            volume_base=v.shift().rolling(20).mean(),
            momentum=c / c.shift(20) - 1,
            **{"ema" + str(k): e[k] for k in SPANS},
        ),
    )


def indicators(markets):
    ds = sorted(markets)
    for a, b in zip(ds, ds[1:]):
        if window(a, 1)[0] != b:
            raise ValueError("calendar gap")
    x = {
        k: pd.DataFrame(
            {d: {s: b[k] for s, b in markets[d]["bars"].items()} for d in ds}
        ).T
        for k in ("h", "l", "v", "c", "prev")
    }
    good = pd.DataFrame(
        {
            d: {
                s: not (b["action"] or b["suspended"])
                for s, b in markets[d]["bars"].items()
            }
            for d in ds
        }
    ).T
    ok = (
        good.eq(True)
        & ((x["c"].shift() - x["prev"]).abs().le(0.005) | x["c"].shift().isna())
        & (x["v"] > 0)
    )
    return matrices(x, pd.Series({d: markets[d]["benchmark"][1] for d in ds}), ok)


def timing(f, day, sym, relative):
    rec = {k: number(a.at[day, sym]) for k, a in f.items()}
    if (
        any(v is None for k, v in rec.items() if k not in ("ema150", "ema200"))
        or rec["atr"] <= 0
        or rec["volume_base"] <= 0
    ):
        return None
    c, atr, h = rec["c"], rec["atr"], rec["prior_high"]
    trend = c > rec["ema20"] > rec["ema50"]
    z = (c - rec["ema20"]) / atr
    spread = [rec["ema" + str(k)] for k in SPANS if rec["ema" + str(k)] is not None]
    failed = rec["h"] > h and c < h
    climax = z >= 3 and rec["v"] > 2 * rec["volume_base"]
    extended = z > 2
    pullback = 100 * (
        0.35 * trend
        + 0.25 * (0 < h - c <= 2 * atr)
        + 0.25 * (abs(z) <= 1)
        + 0.15 * (rec["v"] < rec["volume_base"])
    )
    quality = 0 if c <= rec["ema50"] else pullback
    entry = max(
        0,
        min(
            100,
            quality + 10 * (relative > 0) - 25 * extended - 25 * failed - 30 * climax,
        ),
    )
    return dict(
        rec,
        trend=trend,
        compression=(max(spread) - min(spread)) / c,
        spans=len(spread),
        leadership="LEADER" if relative > 0 else "LAGGARD",
        extended=extended,
        failed=failed,
        climax=climax,
        pullback=quality,
        entry=entry,
        vcb=rec["v"] < rec["volume_base"] and rec["h"] - rec["l"] < atr,
    )


def breaker(system, portfolio, stock):
    """Independent reasons. Missing mandatory stock data blocks only the research book."""
    sys = [
        k
        for k in (
            "429",
            "timeout",
            "bad_json",
            "stale_cache",
            "missing",
            "calendar",
            "duplicate",
            "reconciliation",
            "drift",
        )
        if system.get(k)
    ]
    book = [
        k
        for k, test in [
            ("drawdown", lambda x: x <= -0.1),
            ("sector", lambda x: x > 0.4),
            ("correlation", lambda x: x >= 0.85),
            ("expectancy", lambda x: x < 0 and portfolio.get("observations", 0) >= 20),
            ("turnover", lambda x: x > 1),
        ]
        if portfolio.get(k) is not None and test(portfolio[k])
    ]
    bad = [
        k for k in ("locked", "stale", "action", "missing", "suspended") if stock.get(k)
    ]
    for k, check in [
        ("adv", lambda x: x >= 1e7),
        ("atr_pct", lambda x: 0 < x <= 0.08),
        ("rr", lambda x: x >= 1.5),
    ]:
        v = stock.get(k)
        if v is None or not isfinite(v) or not check(v):
            bad.append(k)
    return dict(system=sys, portfolio=book, stock=bad, allowed=not (sys or book or bad))


def budget(price, stop, adv, risk, regime, correlation=0):
    if (
        risk not in (0.001, 0.002, 0.003, 0.005, 0.0075, 0.01)
        or not 0 < stop < price
        or adv <= 0
    ):
        return 0
    if regime in (EVENT, None) or correlation >= 0.85:
        return 0
    loss = price * (1 + FEE) - stop * (1 - FEE)
    cap = min(0.10 * CAPITAL, 0.001 * adv)
    scale = 0.5 if regime == VOL else 1
    return floor(min(cap / (price * (1 + FEE)), CAPITAL * risk * scale / loss))


def stop_fill(bar, stop, target):
    """Daily scenario only. Opening gap comes first, ambiguous bars use stop."""
    if bar["h"] == bar["l"] or bar["suspended"] or bar["v"] <= 0:
        return None, "BLOCKED"
    if bar["o"] <= stop:
        return bar["o"], "GAP"
    if bar["o"] >= target:
        return target, "TARGET_OPEN"
    if bar["l"] <= stop:
        return stop, "BOTH_STOP" if bar["h"] >= target else "STOP"
    if bar["h"] >= target:
        return target, "TARGET"
    return bar["c"], "TIME"


def price_path(db, day, symbols):
    # The live job only. Require adjusted-factor continuity around corporate actions.
    days = [day]
    from market_rules import prior_session

    for _ in range(259):
        days.append(prior_session(date.fromisoformat(days[-1])))
    raw = pd.read_sql(
        "select symbol,day,high,low,close,adj_close,volume from bars where day between ? and ? order by day,symbol",
        db,
        params=(days[-1], day),
    )

    def wide(k):
        return raw.pivot(index="day", columns="symbol", values=k).reindex(days[::-1])

    bm = wide("close")["XU100.IS"]
    x = {
        k: wide(n).reindex(columns=symbols)
        for k, n in zip("hlcv", ["high", "low", "close", "volume"])
    }
    factor = wide("adj_close").reindex(columns=symbols) / x["c"]
    ok = (
        (factor > 0)
        & (factor.pct_change(fill_method=None).abs().le(0.001) | factor.shift().isna())
        & (x["v"] > 0)
    )
    return matrices(x, bm, ok)


def plans(radar, bar, states, features, issues, portfolio):
    d = radar["session"]
    names = [r["symbol"] for r in radar["candidates"]]
    state = states[d]["state"]
    sys = dict(
        issues,
        duplicate=len(set(names)) != len(names),
        calendar=not is_calendar_verified(date.fromisoformat(d))
        or not trading_end(date.fromisoformat(d)),
        missing=bool(
            issues.get("missing")
            or not state
            or not bar
            or states[d]["n"] < 0.9 * radar["requested"]
        ),
    )
    rows = []
    for r in radar["candidates"]:
        sym = r["symbol"]
        y = timing(features, d, sym, r["relative_20"]) if sym in features["c"] else None
        b = bar.get("bars", {}).get(sym, {})
        stock = dict(
            adv=r["median_turnover_try"],
            missing=not b or not y,
            locked=bool(b and b["h"] == b["l"]),
            suspended=b.get("suspended"),
            action=bool(b.get("action")),
            stale=bool(b and abs(b["c"] - r["close_try"]) > 0.005),
            atr_pct=y["atr"] / y["c"] if y else None,
            rr=(y["prior_high"] - y["c"]) / (1.5 * y["atr"]) if y else None,
        )
        risk = breaker(sys, portfolio, stock)
        rows.append(
            dict(
                symbol=sym,
                selection=r["score"],
                timing=y,
                risk=risk,
                adv=stock["adv"],
                rr=stock["rr"],
                signal_close=r["close_try"],
            )
        )
    picks = [
        r["symbol"]
        for r in sorted(rows, key=lambda r: -(r["timing"] or {}).get("entry", 0))
        if r["risk"]["allowed"] and r["timing"]["entry"] >= 50
    ][:3]
    return dict(
        day=d,
        source=radar["generated_utc"],
        regime=states[d],
        system=sys,
        portfolio=portfolio,
        rows=rows,
        picks=picks,
        target=window(d, 1)[0],
        capital=CAPITAL,
        fee=FEE,
        policy="ENTRY50_RISK30_V1",
        macro=None,
    )


def settle(plan, market):
    d = plan["target"]
    if (
        market["day"] != d
        or plan["kind"] != "SHADOW"
        or instant(plan["recorded"]).astimezone(TZ).date().isoformat() >= d
    ):
        raise ValueError("late or wrong kind")
    items = []
    for r in plan["rows"]:
        s = r["symbol"]
        if s not in plan["picks"]:
            continue
        y = measure(
            dict(symbol=s, id=s, features={"close_try": r["signal_close"]}),
            [d],
            {d: market},
        )
        n = 0
        if y["status"] == "PROXY":
            n = budget(
                y["open"],
                y["open"] - 1.5 * r["timing"]["atr"],
                r["adv"],
                0.003,
                plan["regime"]["state"],
            )
            if n > y["capacity"]:
                y["status"] = "CAPACITY"
                n = 0
        net = (
            n * (y["close"] * (1 - FEE) - y["open"] * (1 + FEE))
            if y["status"] == "PROXY"
            else 0
            if y["status"] in ("GROSS_SETTLEMENT", "LOCKED")
            else None
        )
        items.append(dict(symbol=s, status=y["status"], qty=n, pnl=net, path=y))
    pnl = (
        sum(i["pnl"] for i in items)
        if all(i["pnl"] is not None for i in items)
        else None
    )
    return dict(
        day=d,
        kind="SHADOW",
        plan=digest(plan),
        data=market["digest"],
        items=items,
        pnl=pnl,
        net=pnl / CAPITAL if pnl is not None else None,
    )


def distance_review(plan, market):
    """Diagnostic next-open/close proxy only. Keep concurrent vetoes visible."""
    day = plan["target"]
    if day != market["day"] or day != window(plan["day"], 1)[0]:
        raise ValueError("wrong review day")
    from decision_dataset import reasons

    result = []
    for r in plan["rows"]:
        if "rr" not in r["risk"]["stock"] or r["rr"] is None:
            continue
        symbol = r["symbol"]
        y = measure(
            dict(id=symbol, symbol=symbol, features={"close_try": r["signal_close"]}),
            [day],
            {day: market},
        )
        codes = reasons({}, {}, r)
        status = y["status"]
        if status == "PROXY":
            qty = floor(10000 / (y["open"] * (1 + FEE)))
            if not 0 < qty <= y["capacity"]:
                status = "CAPACITY"
        level = r["timing"]["prior_high"]
        high = market["bars"].get(symbol, {}).get("h")
        net = y.get("net") if status == "PROXY" else None
        result.append(
            dict(
                symbol=symbol,
                codes=codes,
                sole=codes == ["PRIOR_HIGH_DISTANCE"],
                status=status,
                net=net,
                prior_high=level,
                already_above=r["signal_close"] > level,
                breakout=r["signal_close"] <= level < high if high is not None else None,
            )
        )
    return dict(
        kind=plan["kind"],
        day=plan["day"],
        target=day,
        market=market["digest"],
        plan=digest(plan),
        rows=result,
    )


def close_books(root, day, now):
    from research_race import match

    src = root / "feedback_v1"
    home = root / "research_v1" / "desk"
    for path in sorted(home.glob("plan-*.json.gz")):
        d = path.name[5:15]
        target = window(d, 1)[0]
        dest = home / f"fill-{target}.json.gz"
        bar = src / f"market-{target}.json.gz"
        outcome = src / f"outcome-{d}-01.json.gz"
        if (
            target > day
            or dest.exists()
            or not bar.exists()
            or not outcome.exists()
            or not (src / f"market-{d}.json.gz").exists()
        ):
            continue
        plan, market, batch = read(path), read(bar), read(outcome)
        if instant(batch["seen"]) > instant(now):
            raise ValueError("unavailable settlement")
        pred = read(src / f"prediction-{d}.json.gz")
        fill = settle(plan, market)
        fill.update(
            race=match(plan, pred, batch, market),
            review=distance_review(plan, market),
            recorded=now,
        )
        freeze(dest, fill)
    replay = home.parent / "offline" / "desk-replay.json"
    if replay.exists():
        past = load(replay)
        dest = home / ("review-replay-" + past["day"] + ".json.gz")
        bar = src / ("market-" + past["target"] + ".json.gz")
        if (
            past["kind"] == "REPLAY"
            and past["target"] <= day
            and not dest.exists()
            and bar.exists()
        ):
            market = read(bar)
            if instant(market["seen"]) <= instant(now):
                freeze(dest, dict(distance_review(past, market), recorded=now))


def risk_history(home):
    vals = [read(p) for p in sorted(home.glob("fill-*.json.gz"))[-20:]]
    if any(
        v["net"] is None
        or abs(v["net"] * CAPITAL - sum(i["pnl"] for i in v["items"])) > 0.005
        for v in vals
    ):
        return dict(observations=len(vals)), True
    net = [v["net"] for v in vals]
    path = np.cumprod(np.r_[1, 1 + np.array(net)])
    return dict(
        observations=len(vals),
        expectancy=float(np.mean(net)) if net else None,
        drawdown=float((path / np.maximum.accumulate(path) - 1).min()),
    ), False


def daily(root, db, radar, issues, seen=None):
    """Run after the immutable ledger. Never backdate a book or overwrite order intent."""
    now = seen or utc()
    d = radar["session"]
    src = root / "feedback_v1"
    home = root / "research_v1" / "desk"
    dest = home / ("plan-" + d + ".json.gz")
    if (
        completed_session(instant(now)) != d
        or instant(now) < instant(radar["generated_utc"])
        or instant(now).astimezone(TZ).date().isoformat() >= window(d, 1)[0]
    ):
        raise ValueError("stale or late shadow plan")
    from research_race import intent, forward_report

    close_books(root, d, now)
    portfolio, mismatch = risk_history(home)
    pred = read(src / ("prediction-" + d + ".json.gz"))
    if pred["evidence"] != "TRUE_FORWARD" or instant(pred["recorded"]) > instant(now):
        raise ValueError("no forward decision")
    if dest.exists():
        plan = read(dest)
        if plan["prediction"] != digest(pred):
            raise ValueError("conflicting snapshot")
    else:
        if pred["cutoff"] != radar["generated_utc"]:
            raise ValueError("rescan cannot create intent")
        index = load(root / "research_v1" / "index.json")
        if index["day"] != d or index["run"] != pred["run"]:
            raise ValueError("unpaired index")
        states, changes, mats = price_path(db, d, [r["symbol"] for r in pred["rows"]])
        bulletin = src / ("market-" + d + ".json.gz")
        b = read(bulletin) if bulletin.exists() else {}
        if b and (b["day"] != d or instant(b["seen"]) > instant(now)):
            raise ValueError("market cutoff")
        flags = {
            k: k in str(issues).lower()
            for k in ["429", "timeout", "bad_json", "stale_cache"]
        }
        flags.update(missing=bool(issues or index["issues"]), reconciliation=mismatch)
        drift = (
            load(root / "research_v1" / "drift.json")
            if (root / "research_v1" / "drift.json").exists()
            else {}
        )
        flags["drift"] = bool(drift and drift.get("state") == "QUARANTINED")
        detail = plans(radar, b, states, mats, flags, portfolio)
        plan = dict(
            detail,
            recorded=now,
            kind="SHADOW",
            prediction=digest(pred),
            market=b.get("digest"),
            race=intent(pred),
            transitions=changes,
            origin="Yahoo daily + THB",
        )
        freeze(dest, plan)
    summary = dict(plan, observations=portfolio["observations"], forward=forward_report(home, d))
    write(root / "research_v1" / "desk.json", summary, replace=True)
    return summary
