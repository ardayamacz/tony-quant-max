"""Sidecar to the existing full-market job. No external writes or model promotion."""

import os
from collections import Counter

from feedback_research import (
    avg,
    challenger,
    diagnostics,
    groups,
    obs,
    predict,
    simulate,
    top,
    usable,
)
from feedback_store import (
    collect,
    decision,
    digest,
    freeze,
    instant,
    ledger,
    read,
    settle,
    utc,
)
from market_rules import TZ
from selection_watch import load, verify, write


def prepare(db, core, root, day):
    folder = root / "feedback_v1"
    markets, issues = collect(folder, day)
    index = core.load(db, core.CFG["benchmark"])
    from math import isfinite

    for d, m in list(markets.items()):
        if m["day"] != d:
            raise ValueError("misdated bulletin")
        if "benchmark" in m:
            continue
        if d not in index.index or not all(
            isfinite(v) and v > 0 for v in (index.loc[d].open, index.loc[d].close)
        ):
            del markets[d]
            issues.append([d, "MISSING_INDEX"])
            continue
        if d == day:
            m["bars"] = {s: b for s, b in m["bars"].items() if s in core.CFG["symbols"]}
        bar = index.loc[d]
        m.update(benchmark=[float(bar.open), float(bar.close)])
        freeze(folder / f"market-{d}.json.gz", m)
    return markets, issues


def freeze_today(root, radar, report, raw, league):
    folder = root / "feedback_v1"
    d = radar["session"]
    path = folder / f"prediction-{d}.json.gz"
    if path.exists():
        original = read(path)
        if original["cutoff"] != radar["generated_utc"]:
            # A weekly rerun can have revised prices. It cannot replace the first publication.
            key = digest([radar["generated_utc"], raw])[:24]
            for symbol, record in raw.items():
                record["id"] = digest([key, symbol])[:24]
            freeze(
                folder / f"rescan-{d}-{key}.json.gz",
                dict(
                    run=key,
                    day=d,
                    cutoff=radar["generated_utc"],
                    model=radar["version"],
                    evidence="RESCAN",
                    first_run=original["run"],
                    raw=raw,
                    regime=radar["regime"],
                    differs=top_names(original["rows"])
                    != [x["symbol"] for x in radar["candidates"]][:3],
                ),
            )
        return original
    snap = load(root / "archive.json")["actual"][d]
    if snap["generated_utc"] != radar["generated_utc"]:
        raise ValueError("later revision is not the published session")
    trial_file = root / "shadow_v1" / f"picks-{d}.json"
    shadow = {}
    if trial_file.exists():
        shadow = load(trial_file)
        verify(shadow)
    from closing_guard import get_sectors

    sectors = get_sectors(root, d)
    for sym, rec in raw.items():
        if sym in sectors:
            rec["sector"] = sectors[sym]
        if sym in report.get("intraday_seen", {}):
            rec["intraday_first_seen"] = report["intraday_seen"][sym]
    for retry in report.get("closing_retries", []):
        raw[retry["symbol"]]["recovery"] = retry
    for r in report["scan"] + report.get("short_history_scan", []):
        if r["symbol"] in raw:
            raw[r["symbol"]]["scan"] = {
                k: r[k]
                for k in (
                    "volatility_20",
                    "rsi14",
                    "above_ma100",
                    "relative_20",
                    "momentum_20",
                    "volume_ratio",
                )
                if k in r
            }
    intel = root / "intelligence.json"
    if intel.exists():
        item = load(intel)
        if item["session"] == d:
            for n, model in item.get("model", {}).get("horizons", {}).items():
                for symbol, val in model.get("estimates", {}).items():
                    if symbol in raw:
                        raw[symbol].setdefault("ridge", {})[n] = val
    cohort = next(c for c in league["cohorts"] if c["session"] == d)
    discover = root / "discovery" / f"signal-{d}.json"
    if discover.exists():
        pool = load(discover)
        if pool["session"] != d:
            raise ValueError("wrong discovery date")
        for item in pool["rows"]:
            raw[item["symbol"]]["discovery"] = True
    from boundary_study import plan

    boundary = plan([dict(r, symbol=sym) for sym, r in raw.items()])
    p = decision(radar, raw, shadow, cohort, utc(), run_id=os.getenv("GITHUB_RUN_ID"))
    p["boundary"] = boundary
    freeze(path, p)
    return p


def top_names(rows):
    return [r["symbol"] for r in top(rows)[:3]]


def shadow_log(folder, history, through, seen):
    progress = []
    for d, rows in groups(history).items():
        path = folder / f"experiment-{d}.json.gz"
        if not path.exists():
            continue
        exp = read(path)
        if exp["status"] != "SHADOW" or instant(exp["recorded"]) > instant(seen):
            continue
        if exp["run"] != rows[0]["run"]:
            raise ValueError("unpaired challenger")
        selected = {r["id"]: r for r in rows}
        base = top(rows)[:3]
        alt = [selected[q] for q in exp["selection"]]
        if not base or not alt or any(not obs(r) for r in base + alt):
            continue
        a, b = simulate(base), simulate(alt)
        if not a["active"] or not b["active"]:
            continue
        progress.append(
            dict(
                day=d,
                delta=b["net"] - a["net"],
                down=obs(base[0])["bm"] < 0,
                changed={x["id"] for x in base} != {x["id"] for x in alt},
                loss=int(b["net"] <= -0.03) - int(a["net"] <= -0.03),
            )
        )
    n = len(progress)
    down = sum(x["down"] for x in progress)
    changed = sum(x["changed"] for x in progress)
    half = n // 2
    ready = (
        n >= 60
        and down >= 20
        and changed >= 20
        and all(
            avg(x["delta"] for x in group) > 0 and avg(x["loss"] for x in group) <= 0
            for group in [progress[:half], progress[half:]]
        )
    )
    return dict(
        paired=n,
        down=down,
        changed=changed,
        mean_delta=avg(x["delta"] for x in progress),
        review_ready=ready,
        promoted=False,
    )


def run(root, pred, markets, issues, *, seen=None):
    d = pred["day"]
    folder = root / "feedback_v1"
    seen = seen or utc()
    settle(folder, markets, d, seen)
    rows = list(ledger(folder, d, seen, limit=5, include_plan=True))
    summary = diagnostics(rows)
    history = [
        r
        for r in ledger(folder, d, seen, limit=180, horizons=(1,), include_plan=True)
        if usable(r) or r.get("rank")
    ]
    research = folder / f"experiment-{d}.json.gz"
    if not research.exists() and pred["evidence"] == "TRUE_FORWARD":
        model = challenger(history, seen, offline=False)
        for file in sorted((root / "research_v1" / "models").glob("logit-*.json.gz"), reverse=True):
            previous = read(file)
            if instant(previous["recorded"]) < instant(pred["cutoff"]):
                model = previous["model"]
                break
        candidates = top(pred["rows"])[:15]
        selection = []
        forecast = {}
        if model["status"] == "SHADOW" and candidates:
            for r in candidates:
                forecast[r["id"]] = predict(model["model"], dict(r, market=pred["market"]))
            selection = sorted(forecast, key=forecast.get, reverse=True)[:3]
        recorded = utc()
        if instant(recorded).astimezone(TZ).date().isoformat() >= pred["target"]:
            raise ValueError("late experiment")
        freeze(
            research,
            dict(model, recorded=recorded, run=pred["run"], selection=selection, forecast=forecast),
        )
    ml = read(research) if research.exists() else challenger(history, seen, offline=False)
    if ml.get("run", pred["run"]) != pred["run"]:
        raise ValueError("model source mismatch")
    summary["learning"] = {
        k: v for k, v in ml.items() if k not in ("model", "forecast", "selection")
    }
    from regime_desk import close_books
    from research_race import forward_report

    close_books(root, d, seen)
    summary["logit_forward"] = shadow_log(folder, history, d, seen)
    summary["forward"] = forward_report(root / "research_v1" / "desk", d)
    count = Counter(
        obs(r).get("status", "PENDING" if r["target"] > d else "MISSING")
        for r in rows
        if r["selected"]
    )
    notes = []
    if issues or count["MISSING"]:
        notes.append("Eksik endeks ve bülten günlerini tamamla. Açık ölçümleri eğitim dışında tut.")
    if count["GROSS_SETTLEMENT"]:
        notes.append("Brüt takasa giren güçlü hisseleri iki seanslık ayrı bir sepette sına.")
    if count["LOCKED"]:
        notes.append("Tek fiyattan kapanan adaylar için ilk serbest açılışı ayrı bir deneyde izle.")
    for item in summary["groups"]["1"]["filters"]:
        if item.get("valid") and item["contribution"] < 0:
            labels = {
                "relative_20": "Göreli güç",
                "not_positive_today": "Günlük getiri",
                "down_hit_rate": "Düşüşte pozitiflik",
                "daily_excess": "Günlük fark",
                "down_excess": "Düşüşte endeks farkı",
                "liquidity": "Likidite",
            }
            notes.append(
                f"{labels.get(item['gate'], item['gate'])} eşiğini eğitim ve doğrulama dönemlerinde yeniden sına."
            )
    summary.update(
        day=d,
        seen=seen,
        days=sorted(groups(rows)),
        issues=issues,
        states=dict(count),
        hypotheses=notes or ["Aynı günlerde ilk üç ve sonraki üç arasındaki farkı takip et."],
        promoted=False,
        run=pred["run"],
        evidence=pred["evidence"],
    )
    from decision_watch import report

    report(root, summary, markets, weekly=rows, history=history)
    write(root / "feedback.json", summary, replace=True)
    return summary
