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


# Dated artifacts never change. These four files are replaceable views of sealed records.
VIEWS = ("index.json", "desk.json", "drift.json", "reference.json")


def evidence_archive(root, *, seal=False):
    """Check every original byte, including superseded shards. Seal only additions."""
    from hashlib import sha256
    from feedback_store import digest, freeze, read as frozen

    home = root / "research_v1"
    snapshots = home / "snapshots"
    views = {n: read(home / n) for n in VIEWS if (home / n).exists()}
    info = read(root / "feedback.json")
    day = info["day"]
    views["cash"] = read(root / "decision_watch.json")["cash"]
    views["feedback"] = {k: info[k] for k in ("day", "run", "seen", "forward", "issues")}
    current = {}
    for directory in (root / "feedback_v1", home):
        for f in directory.rglob("*"):
            if not f.is_file() or snapshots in f.parents:
                continue
            if f.parent == home and f.name in (*VIEWS, "desk_error.json"):
                continue
            require(not f.is_symlink(), "linked archive file")
            current[str(f.relative_to(root))] = sha256(f.read_bytes()).hexdigest()
    prev = None
    for i, path in enumerate(sorted(snapshots.glob("*.json.gz")), 1):
        item = frozen(path)
        require(
            item["seq"] == i
            and item["day"] <= day
            and path.name == f"{i:06d}-{item['day']}-{digest(item)}.json.gz"
            and item["parent"] == (digest(prev) if prev else None)
            and (not prev or prev["day"] <= item["day"] <= day),
            "broken dated snapshot chain",
        )
        for name, h in item["added"].items():
            require(current.pop(name, None) == h, "missing or altered archive file " + name)
        prev = item
    if prev and not current and prev["views"] == views:
        return digest(prev)
    require(seal, "unsealed ledger or stale summary")
    # Check embedded checksums before accepting new objects into the chain.
    for name in current:
        if name.endswith(".json.gz"):
            frozen(root / name)
        elif name.endswith(".json"):
            read(root / name)
        elif name.endswith(".jsonl.gz"):
            import gzip

            h = sha256(gzip.decompress((root / name).read_bytes())).hexdigest()
            require(name.endswith(h[:16] + ".jsonl.gz"), "invalid shard " + name)
    seq = prev["seq"] + 1 if prev else 1
    record = dict(
        seq=seq, day=day, views=views, added=current, parent=digest(prev) if prev else None
    )
    freeze(snapshots / f"{seq:06d}-{day}-{digest(record)}.json.gz", record)
    return digest(record)


def check_evidence(root, day):
    """Reconcile date, provenance and time. Surface recoverable gaps without re-dating."""
    import gzip
    from hashlib import sha256
    from datetime import date
    from feedback_store import (
        digest,
        read as frozen,
        instant,
        settlement,
        window,
        HORIZONS,
        revisions,
    )
    from market_rules import next_session
    from research_race import intent, match, forward_report
    from regime_desk import settle, distance_review
    from recommendation_periods import START, path_for, validate
    from xtony import WEIGHTS

    home = root / "research_v1"
    src, desk = root / "feedback_v1", home / "desk"
    summary = read(root / "feedback.json")
    idx = read(home / "index.json")
    require(
        idx["day"] == day
        and all(idx[k] == summary[k] for k in ("day", "seen", "run"))
        and digest(idx["parts"]) == idx["digest"],
        "stale learning index",
    )
    gaps = []
    parts = {(p["day"], p["h"]): p for p in idx["parts"]}
    require(len(parts) == len(idx["parts"]), "duplicate dataset shard")
    markets = {}
    d = "2026-12-21"
    while d <= day:
        f = src / f"market-{d}.json.gz"
        if f.exists():
            m = frozen(f)
            require(
                m["day"] == d
                and m.get("benchmark")
                and len(m["benchmark"]) == 2
                and min(m["benchmark"]) > 0
                and instant(m["seen"]) <= instant(summary["seen"]),
                "invalid market evidence " + d,
            )
            markets[d] = m
        else:
            gaps.append(d + " THB/BIST100")
        d = next_session(date.fromisoformat(d))
    d = "2026-12-21"
    while d <= day:
        target = next_session(date.fromisoformat(d))
        path = src / f"prediction-{d}.json.gz"
        if not path.exists():
            gaps.append(d + " decision")
            d = target
            continue
        pred = frozen(path)
        require(
            pred["day"] == d
            and pred["target"] == target
            and pred["strategy"] == "BASE-3"
            and pred["weights"] == WEIGHTS
            and completed_session(instant(pred["cutoff"])) == d
            and instant(pred["cutoff"]) <= instant(pred["recorded"]) <= instant(summary["seen"])
            and len({r["id"] for r in pred["rows"]})
            == len({r["symbol"] for r in pred["rows"]})
            == len(pred["rows"]),
            "decision mismatch " + d,
        )
        period = path_for(root, target)
        if period.is_file():
            validate(root, frozen(period), pred)
        elif target == START:
            gaps.append(target + " BASE-3 arşiv kaydı")
        batches = {}
        for n in HORIZONS:
            days = window(d, n)
            f = src / f"outcome-{d}-{n:02d}.json.gz"
            if days[-1] > day:
                require(not f.exists(), "premature label " + d)
                continue
            if not f.exists():
                gaps.append(f"{d} outcome {n}")
                continue
            batch = frozen(f)
            require(
                instant(batch["seen"]) <= instant(summary["seen"])
                and batch == settlement(pred, n, markets, day, batch["seen"]),
                "settlement mismatch " + d,
            )
            batches[n] = batch
            latest = revisions(src, batch, summary["seen"])
            part = parts.pop((d, n), None)
            require(part is not None, "missing dated dataset " + d)
            payload = gzip.decompress((home / "dataset" / part["file"]).read_bytes())
            header, *rows = payload.splitlines()
            require(
                sha256(payload).hexdigest() == part["sha256"]
                and json.loads(header)["prediction_hash"] == digest(pred)
                and len(rows) == len(pred["rows"])
                and all(json.loads(y)["available"] == latest["seen"] for y in rows),
                "unlinked dataset " + d,
            )
        if d <= "2026-12-25":
            require(pred["evidence"] == "ARCHIVED_DECISION", "archive misclassified")
        else:
            require(
                pred["evidence"] == "TRUE_FORWARD"
                and instant(pred["recorded"]).astimezone(TZ).date().isoformat() < target,
                "not a forward decision " + d,
            )
            plan_path = desk / f"plan-{d}.json.gz"
            if not plan_path.exists():
                gaps.append(d + " intent")
            else:
                p = frozen(plan_path)
                require(
                    p["prediction"] == digest(pred)
                    and p["source"] == pred["cutoff"]
                    and p["race"] == intent(pred)
                    and p["day"] == d
                    and p["target"] == target
                    and instant(pred["recorded"]) <= instant(p["recorded"])
                    and instant(p["recorded"]).astimezone(TZ).date().isoformat() < target
                    and (p["market"] is None or p["market"] == markets[d]["digest"]),
                    "invalid shadow intent " + d,
                )
                fill_path = desk / f"fill-{target}.json.gz"
                if target <= day and not fill_path.exists():
                    gaps.append(target + " fill")
                if fill_path.exists():
                    value = frozen(fill_path)
                    bar = markets[target]
                    require(
                        1 in batches
                        and instant(batches[1]["seen"]) <= instant(value["recorded"])
                        and value
                        == dict(
                            settle(p, bar),
                            recorded=value["recorded"],
                            race=match(p, pred, batches[1], bar),
                            review=distance_review(p, bar),
                        ),
                        "invalid shadow settlement " + target,
                    )
        d = target
    require(not parts, "orphaned learning shards")
    forward = forward_report(desk, day)
    if day > "2026-12-25":
        require(summary["forward"] == forward, "common-day counter mismatch")
    print(
        "TRUE_FORWARD",
        forward["paired"],
        "paired | pending",
        len(forward["pending"]),
        "| incomplete",
        len(forward["incomplete"]),
        "| BASE-3 locked",
    )
    return gaps


def closing_gaps(root, day, gaps):
    """Separate the documented missed publication from new or unexplained gaps.

    Only call after check_evidence has validated all available decisions and plans.
    A replay is never accepted as a prediction, fill or outcome.
    """
    from feedback_store import digest, read as frozen
    from replay_xtony import book_path, latest, missing, recheck_path

    missed = "2026-12-28"
    incident = missed + " decision"
    src = root / "feedback_v1"
    if (day <= missed or incident not in gaps
            or not (src / f"prediction-{day}.json.gz").is_file()
            or not (src / f"market-{missed}.json.gz").is_file()
            or not book_path(root, missed).is_file()
            or not recheck_path(root, missed).is_file()
            or not missing(root, missed)):
        return gaps, []
    replay = latest(root, missed)
    # Pin the linked pair reviewed after run 52570850997. A new or edited
    # simulation, even for this date, must never waive a publication alarm.
    if (digest(replay) != "f08c254a72e02935835fa0b0002e04d84a56ccace2151c418406885e3aeb6f1d"
            or replay["thb"] != frozen(src / f"market-{missed}.json.gz")["digest"]):
        return gaps, []
    return [g for g in gaps if g != incident], [incident]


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
        warnings.append(f"{len(stale)}/{rad['requested']} pay KAYIT YOK | " + ", ".join(stale))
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
        reasons = defaultdict(list)
        for key in blocked:
            account = paper if key == "reference" else league["accounts"][key]
            reasons[account["blocked"].get("reason") or "KAYIT YOK"].append(key)
        warnings.append(
            f"{len(blocked)} bloke portföy | "
            + " | ".join(cause + " (" + ", ".join(keys) + ")" for cause, keys in reasons.items())
        )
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
    all_gaps = check_evidence(root, day)
    gaps, historical = closing_gaps(root, day, all_gaps)
    if gaps:
        warnings.append("KAYIT YOK | " + ", ".join(gaps))
    if historical:
        warnings.append("28 Aralık 2026 kararı eksik. Geçmiş simülasyon ileri teste dahil edilmedi.")
    if (root / "feedback.json").exists():
        feedback = read(root/"feedback.json")
        if feedback["day"] != day or feedback.get("issues"):
            warnings.append("BIST execution evidence incomplete or stale")
        require(feedback.get("promoted") is False, "Research cannot promote a strategy")
        from feedback_store import read as read_ledger
        pred=read_ledger(root/"feedback_v1"/("prediction-"+feedback["day"]+".json.gz"))
        require(pred["run"]==feedback["run"] and len(pred["rows"])==rad["requested"],
                "Prediction ledger mismatch")
        unknown = sum(not r.get("sector") for r in pred["rows"])
        if unknown:
            warnings.append(f"Sektör eşlemesi {unknown}/{len(pred['rows'])} payda KAYIT YOK")
        ref = root / "research_v1" / "reference.json"
        comp = read(ref) if ref.exists() else {}
        if comp.get("day") != day or comp.get("tlref") is None:
            warnings.append("Sürekli tarihli TLREF KAYIT YOK | " + day)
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
        "ledger_gaps": gaps,
        "historical_gaps": historical,
        "all_ledger_gaps": all_gaps,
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
        "confirmed_sources": sorted({v["reference"] for v in reference["rows"] if v["match"]}),
    }
    # The legacy blocked list includes the separate reference account.
    # Keep its IDs and the league size unchanged for existing readers.
    from sade_blocks import totals
    data["account_counts"] = totals(data)
    return data


def validate_intraday(root, now):
    x = read(root / "intraday.json")
    require(x["session"] == now.date().isoformat(), "Old intraday report")
    if x["status"] in ("PRICE_UPDATE","PENDING"):
        import daily_score
        from feedback_store import read as sealed
        from market_rules import prior_session
        require(not x.get("candidates") and not x.get("technical"),"Unexpected daily list")
        if x["status"] == "PENDING":
            require(not x["quotes"],"Unconfirmed quotes")
            return x
        doc=sealed(root/"technical_v1"/f"picks-{prior_session(now.date())}.json.gz")
        daily_score.verify(doc,daily_score.priority)
        daily_score.checked_prices(x,doc,now)
        return x
    technical = x.get("technical") or {}
    if technical.get("status") in ("CANDIDATES","NO_QUALIFYING_CANDIDATES"):
        from technical_radar import RULES, VERSION
        from market_rules import prior_session
        end = datetime.fromisoformat(technical["bar_end"])
        require(technical["model"] == VERSION and technical["session"] == x["session"]
                and technical["prior_session"] == prior_session(now.date())
                and end.astimezone(TZ).date() == now.date()
                and 0 <= (now-end).total_seconds() <= 2700, "Stale technical intraday data")
        require(technical["fresh"] >= .9 * technical["prefiltered"] > 0
                and technical["fresh"] + len(technical["missing"]) == technical["prefiltered"],
                "Technical price coverage")
        rows = sorted(technical["rows"], key=lambda r:r["rank"])
        require(len(rows) == min(technical["eligible"],RULES["limit"])
                and len(set(technical["picks"])) == len(rows)
                and [r["symbol"] for r in rows] == technical["picks"]
                and all(r["rank"] == i and not r["failed"] and r["symbol"] not in technical["missing"]
                        for i,r in enumerate(rows,1)), "Technical candidate integrity")
        # A clean, independent technical report must survive a BASE-only no-data session.
        if x.get("status") == "NO_FRESH_DATA" and not x.get("candidates"):
            print("::warning::BASE intraday comparison missing, technical quotes verified")
            return technical
    elif "technical" in x:
        print("::warning::Incomplete technical intraday data, suppressing list")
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
    elif "seal" in sys.argv:
        from technical_radar import verify_archive
        verify_archive(root, only_day=day)
        print("Snapshot SHA-256", evidence_archive(root, seal=True))
    elif "verify" in sys.argv:
        print("Snapshot SHA-256", evidence_archive(root))
        from technical_radar import verify_archive
        print("Daily SHA-256 verified",verify_archive(root))
        from horizon_shadow import verify as verify_horizons
        print("SHADOW archive verified", verify_horizons(root))
        from sade_shadow import verify as verify_sade
        print("SADE-1 SHA-256 verified", verify_sade(root))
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
