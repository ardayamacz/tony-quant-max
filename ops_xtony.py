"""Fail closed on missing outputs and accounting mismatches. Never repairs history in place."""

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import json, math, os, sys
import numpy as np
from market_rules import TZ, completed_session, fresh_symbols, intraday_open


def require(value, message):
    if not value:
        raise ValueError(message)


def equal(a, b):
    return math.isclose(a, b, abs_tol=1.0e-6, rel_tol=1.0e-10)


def check_account(account):
    rules = account["rules"]
    start = account["initial_cash"]
    require(
        start == 100000
        and not account["positions"]
        and account["broker_connected"] is False,
        "Invalid initial state or open position",
    )
    grouped = defaultdict(list)
    seen = set()
    for order in account["orders"]:
        key = (order["day"], order["symbol"])
        require(
            key not in seen and order["signal_day"] < order["day"],
            "Duplicate or same-session fill",
        )
        seen.add(key)
        grouped[order["day"]].append(order)
    cash = peak = start
    days = []
    for r in account["sessions"]:
        day = r["day"]
        require(
            (not days or days[-1] < day) and equal(r["starting_cash"], cash),
            "Out of order or opening cash error",
        )
        days.append(day)
        orders = grouped.pop(day, [])
        require(
            len(orders) == r["orders"] <= rules["max_positions"],
            "Position count mismatch",
        )
        require(not r["risk_pause"] or not orders, "Orders during pause")
        fee = rules["fee_each_side"]
        delta = 0.0
        for o in orders:
            qty = o["quantity"]
            require(
                isinstance(qty, int) and qty > 0 and o["entry"] > 0 and o["exit"] > 0,
                "Invalid fill",
            )
            debit = qty * o["entry"] * (1 + fee)
            credit = qty * o["exit"] * (1 - fee)
            risk = debit - qty * o["stop"] * (1 - fee)
            require(
                0 < risk <= cash * rules["risk_per_trade"] + 1.0e-6
                and equal(risk, o["planned_risk"]),
                "Excess risk",
            )
            require(debit <= cash * rules["max_weight"] + 1.0e-6, "Excess notional")
            require(
                equal(debit, o["debit"])
                and equal(credit, o["credit"])
                and equal(credit - debit, o["pnl"]),
                "Fill ledger mismatch",
            )
            delta += credit - debit
        require(
            equal(r["net_return"], delta / cash) and equal(r["equity"], cash + delta),
            "Return mismatch",
        )
        cash += delta
        peak = max(peak, cash)
    require(
        not grouped
        and equal(account["cash"], cash)
        and equal(account["equity"], cash)
        and equal(account["peak"], peak),
        "Cash reconciliation failed",
    )
    return len(days)


def account_metrics(account):
    rows = account["sessions"]
    orders = account["orders"]
    x = np.array([r["net_return"] for r in rows])
    net = np.array([o["pnl"] / o["debit"] for o in orders])
    pnl = np.array([o["pnl"] for o in orders])
    gains = net[net > 0]
    losses = net[net < 0]
    capital = account["initial_cash"]
    eq = np.r_[capital, [r["equity"] for r in rows]]
    draw = float((eq / np.maximum.accumulate(eq) - 1).min())
    sd = x.std(ddof=1) if len(x) > 1 else 0
    downside = np.sqrt(np.mean(np.minimum(x, 0) ** 2)) if len(x) else 0
    average = lambda x: float(np.mean(x)) if len(x) else None
    return dict(
        realized=float(pnl.sum()),
        unrealized=0.0,
        trades=len(orders),
        sessions=len(rows),
        win_rate=average(net > 0),
        expectancy=average(net),
        avg_win=average(gains),
        avg_loss=average(losses),
        win_loss=float(-gains.mean() / losses.mean())
        if len(gains) and len(losses)
        else None,
        profit_factor=float(-pnl[pnl > 0].sum() / pnl[pnl < 0].sum())
        if len(losses)
        else None,
        daily_turnover=sum(o["quantity"] * (o["entry"] + o["exit"]) for o in orders)
        / (2 * sum(eq[:-1]))
        if rows
        else None,
        trades_per_session=len(orders) / len(rows) if rows else None,
        max_drawdown=draw,
        sharpe=float(np.sqrt(252) * x.mean() / sd) if sd and len(x) >= 60 else None,
        sortino=float(np.sqrt(252) * x.mean() / downside)
        if downside and len(x) >= 60
        else None,
        calmar=float(((eq[-1] / capital) ** (252 / len(x)) - 1) / -draw)
        if draw < 0 and len(x) >= 252
        else None,
    )


def read(p):
    def bad(v):
        raise ValueError(f"Nonfinite in {p.name}: {v}")

    return json.loads(p.read_text(encoding="utf-8"), parse_constant=bad)


def check_frozen_order(snapshot, *ledgers):
    """The first published selection is authoritative even after a same-day refresh."""
    day = snapshot["session"]
    symbols = [row["symbol"] for row in snapshot["candidates"]]
    require(len(symbols) == len(set(symbols)), "Duplicate published candidates")
    for ledger in ledgers:
        records = [c for c in ledger["cohorts"] if c["session"] == day]
        require(len(records) == 1, "Missing or duplicate frozen cohort")
        record = records[0]
        require(record["strategies"]["BASE"] == symbols[:3], "Published top three changed")
        ready = [x["symbol"] for x in record["items"]]
        require([s for s in symbols if s in ready] == ready, "Frozen candidate order changed")


def audit(root, day, strict=True):
    from discovery_xtony import fingerprint
    from league_xtony import DEFINITIONS

    root = Path(root)

    def get(name):
        return read(root / (name + ".json"))

    warnings = []
    rad = get("latest")
    summary = get("league_summary")
    league = get("league")
    paper = get("paper_experimental")
    discovery = get("discovery_summary")
    intel = get("intelligence")
    report = read(root.parent / "all" / "report.json")
    require(
        rad["session"] == day == report["quality"]["benchmark_last_bar"]
        and report["quality"]["benchmark_fresh"],
        "Radar not current",
    )
    require(
        rad["status"] in ("CANDIDATES", "NO_QUALIFYING_CANDIDATES"),
        "No valid closing radar",
    )
    require(report["generated_utc"] == rad["generated_utc"], "Stale radar")
    good = fresh_symbols(report["fetch_log"], day)
    stale = [v["symbol"] for v in report["fetch_log"] if v["symbol"] not in good]
    n = len(good - {"XU100.IS"})
    require("XU100.IS" in good and n >= 0.9 * rad["requested"], "Insufficient coverage")
    require(
        all(
            c["symbol"] in good and c["ohlcv"][-1]["day"] == day
            for c in rad["candidates"]
        ),
        "Stale selection",
    )
    if n != rad["fresh_equities"]:
        if strict:
            raise ValueError("Wrong fresh equity count")
        warnings.append("Legacy freshness overcount")
    if stale:
        warnings.append(f"{len(stale)} unavailable symbols")
    published = get("archive")["actual"]
    require(
        day in published and published[day]["session"] == day and get("intraday_baseline")["session"] == day,
        "Missing archived signal or intraday base",
    )
    check_frozen_order(published[day], get("lab"), league)
    require(
        league["generated_utc"] == rad["generated_utc"] == summary["generated_utc"],
        "League provenance mismatch",
    )
    require(league["as_of"] == summary["as_of"] == day, "Outdated league")
    require(
        set(league["accounts"]) == set(DEFINITIONS)
        and len(league["accounts"]) == summary["accounts_count"] == 103,
        "Account count mismatch",
    )
    require(
        len(league["scoreboard"]) == len(summary["scoreboard"]) == 103,
        "Scoreboard mismatch",
    )
    require(league["scoreboard"] == summary["scoreboard"], "League summary differs")
    blocked = []
    for key, a in league["accounts"].items():
        require(a["strategy"] == key, "Wrong account")
        check_account(a)
        entry = next(r for r in summary["scoreboard"] if r["strategy"] == key)
        require(
            equal(entry["equity"], a["equity"]) and entry["trades"] == len(a["orders"]),
            "Scoreboard reconciliation failed",
        )
        if a.get("blocked"):
            blocked.append(key)
    check_account(paper)
    if strict:
        require(paper.get("as_of") == day, "Reference not updated")
    if paper.get("blocked"):
        blocked.append("reference")
    if blocked:
        warnings.append(f"{len(blocked)} blocked portfolios")
    require(
        discovery["as_of"] == day
        and discovery["rules_count"] == 83253
        and discovery["manifest"] == fingerprint(),
        "Wrong discovery snapshot",
    )
    require(
        intel["session"] == day and intel["generated_utc"] >= rad["generated_utc"],
        "Old intelligence",
    )
    for k in ["model", "sectors"]:
        if intel[k].get("status") == "ERROR" or intel[k].get("errors"):
            warnings.append(k + " partial or failed")
    if any(c.get("diagnostics", {}).get("error") for c in rad["candidates"]):
        warnings.append("Candidate diagnostic errors")
    reference = report["audit"]["reference_check"]
    if reference["mismatched"]:
        warnings.append("Reference mismatch")
    if not reference["matched"]:
        warnings.append("No dated external matches")
    if not (root / "score_research.json").exists():
        warnings.append("Missing scores")
    else:
        score = get("score_research")
        if (
            score["session"] != day
            or score["coverage"]["errors"]
            or score["history"]["variants"] != 64
        ):
            warnings.append("Score module incomplete")
    if (root / "combo_replay.json").exists():
        replay = get("combo_replay")
        if (
            replay.get("errors")
            or replay.get("as_of", "") > day
            or replay.get("manifest") != fingerprint()
        ):
            warnings.append("Combination research incomplete")
    else:
        warnings.append("Missing combination replay")
    for path in root.glob("*_error.json"):
        if read(path).get("session") == day:
            warnings.append(path.name)
    if (root / "feedback.json").exists():
        feedback = read(root/"feedback.json")
        if feedback["day"] != day or feedback.get("issues"):
            warnings.append("BIST execution evidence incomplete or stale")
        require(feedback.get("promoted") is False, "Research cannot promote a strategy")
        from feedback_store import read as read_ledger
        pred=read_ledger(root/"feedback_v1"/("prediction-"+feedback["day"]+".json.gz"))
        require(pred["run"]==feedback["run"] and len(pred["rows"])==rad["requested"],
                "Prediction ledger mismatch")
        watch_path=root/"decision_watch.json"
        if watch_path.exists():
            watch=read(watch_path)
            require(watch.get("promoted") is False, "Trial promoted")
            if any(watch.get(key)!=feedback.get(key) for key in ("run","day","seen")):
                warnings.append("Decision watch is stale")
            elif watch["cash"]["status"]!="PROXY":
                warnings.append("Five-session paper reconciliation incomplete")
            else:
                cash=watch["cash"]
                require(len(cash["daily"])==5 and cash["end"]==feedback["day"]
                     and equal(cash["initial"],100000) and equal(cash["balance"],
                          cash["initial"]+sum(v["pnl"] for v in cash["daily"]))
                     and equal(cash["balance"]/cash["initial"]-1,cash["net"]),
                     "Repriced paper reconciliation mismatch")
            lost=watch["coverage"]["counts"].get("lost",0)
            if lost:
                warnings.append(f"{lost} intraday candidates missing at close over five sessions")
        else:
            warnings.append("Missing decision watch")
    bm = read(root.parent / "market" / "report.json")
    if bm["last_bar"] != day:
        warnings.append("Market ledger date mismatch")
    if bm.get("macro", {}).get("errors"):
        warnings.append("Partial macro data")
    data = {
        "as_of": day,
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": os.getenv("GITHUB_RUN_ID"),
        "status": "PARTIAL" if warnings else "OK",
        "warnings": warnings,
        "fresh": n,
        "unavailable": stale,
        "requested": rad["requested"],
        "reference": reference,
        "blocked": blocked,
        "accounts": len(league["accounts"]),
        "trades": sum(len(a["orders"]) for a in league["accounts"].values()),
        "reference_trades": len(paper["orders"]),
        "radar_generated": rad["generated_utc"],
        "eligible": rad["eligible_count"],
        "coverage_ratio": n / rad["requested"],
        "confirmed_sources": sorted(
            {v["reference"] for v in reference["rows"] if v["match"]}
        ),
    }
    return data


def validate_intraday(root, now):
    x = read(root / "intraday.json")
    require(x["session"] == now.date().isoformat(), "Old intraday report")
    require(
        x["status"] in ("CANDIDATES", "NO_QUALIFYING_CANDIDATES")
        or not intraday_open(now),
        "No current intraday data",
    )
    if x["status"] in ("CANDIDATES", "NO_QUALIFYING_CANDIDATES"):
        require(x.get("bar_end"), "Missing intraday stamp")
        require(
            x.get("fresh_equities", 0) >= 0.9 * x.get("prefiltered", 0),
            "Insufficient intraday coverage",
        )
        if x.get("errors"):
            print("::warning::Partial intraday source error")
    if x.get("bar_end"):
        require(
            0 <= (now - datetime.fromisoformat(x["bar_end"])).total_seconds() <= 2700,
            "Stale intraday bar",
        )
    return x


def check_market(root, day):
    m = read(root.parent / "market" / "report.json")
    q = m["quality"]
    require(
        m["last_bar"] == q["benchmark_last_bar"] == day and q["benchmark_fresh"],
        "BIST 100 report not current",
    )
    require(
        m["mode"] == "MARKET_DATA_UNVERIFIED" and m["requested_equities"] == 100,
        "Unexpected market or mode",
    )
    require(q["fresh_fetch_equities"] >= 90, "Insufficient market coverage")
    if m["macro"].get("errors"):
        print("::warning::Partial macro data")
    return day


def check_weekly(root, day):
    from weekly_study import VERSION
    from discovery_xtony import fingerprint

    short = read(root / "combo_replay.json")
    require(
        short["as_of"] == day
        and short["manifest"] == fingerprint()
        and not short["errors"],
        "Short replay failed",
    )
    study = read(root / "studies" / f"v{VERSION}-{day}.json")
    require(
        study["version"] == VERSION
        and study["as_of"] == day
        and study["production_changed"] is False,
        "Wrong research vintage",
    )
    require(
        study["score"]["tests"] >= 4000
        and study["combinations"]["rules"] >= 83253
        and study["models"]
        and study["accounts"],
        "Insufficient research output",
    )
    return day


if __name__ == "__main__":
    root = Path("output/xtony")
    now = datetime.now(TZ)
    day = completed_session(now)
    if "market" in sys.argv:
        print("Market checked", check_market(root, day))
    elif "weekly" in sys.argv:
        print("Weekly checked", check_weekly(root, day))
    elif "verify" in sys.argv:
        frozen = read(root / "latest.json")["session"]
        data = audit(root, frozen, strict=False)
        if frozen != day:
            print("::warning::Archived report predates the expected session")
        print("Archive checked", frozen, data["status"], data["warnings"])
    elif "intraday" in sys.argv:
        print(validate_intraday(root, now)["status"])
    else:
        data = audit(root, day, strict="baseline" not in sys.argv)
        for warn in data["warnings"]:
            print("::warning::" + warn)
        (root / "health.json").write_text(
            json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2)
        )
        print(data["status"], day, data["fresh"], data["accounts"], data["trades"])
