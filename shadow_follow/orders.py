"""Independent integer-lot SHADOW checks. No upload, broker, fit or price request."""

from collections import Counter
from datetime import date
from math import fsum, isfinite
from statistics import mean

from market_rules import trading_end
from shadow_execution.bars import valid_path
from shadow_execution.capacity import BUDGETS, CAPITAL, lots
from shadow_execution.exits import replay
from weighted_sim import OPEN, dec

BUY = dec("1.001")
SELL = dec("0.999")
ARMS = ("standard", "atr", "delay", "trail")
EXTRA = ("tp_only", "hold")
READY = "VOLUME_SCREENED"


def affordable(budget, price):
    """Debit the entry cost before flooring, with no borrowing between slots."""
    if (
        not price
        or not isfinite(price)
        or price <= 0
        or not isfinite(budget)
        or budget < 0
    ):
        raise ValueError("invalid order")
    return lots(budget, dec(price) * BUY)


def incomplete(row):
    """A missing decision input cannot masquerade as a strategic cash choice."""
    return bool(
        row.get("state") in ("MISSING", "UNVERIFIED")
        or row.get("unverified")
        or set(row.get("limits", [])) & {"NO_WINDOW", "UNKNOWN_SECTOR"}
    )


def cash_parts(plan):
    """Separate deliberately unused cash from budget held back for missing evidence."""
    unresolved = sum(
        r["budget"] for r in plan["rows"] if not r["invested"] and incomplete(r)
    )
    if not 0 <= unresolved <= plan["cash"] <= CAPITAL:
        raise ValueError("unbalanced plan")
    return {"cash": plan["cash"] - unresolved, "unknown_budget": unresolved}


def split(events, qty, remaining):
    """Floor cumulative filled thirds so same-bar legs never claim the same lot."""
    assigned = used = 0
    details = []
    last = OPEN
    for t, k, n, p in events:
        if (
            type(t) is not int
            or t < last
            or type(n) is not int
            or n not in (1, 2)
            or not isfinite(p)
            or p <= 0
            or used + n > 3
        ):
            raise ValueError("invalid sell event")
        used += n
        target = (qty * used) // 3
        details.append((t, k, target - assigned, p))
        assigned = target
        last = t
    if used + remaining != 3 or qty < 1 or type(qty) is not int:
        raise ValueError("unbalanced trades")
    return details, qty - assigned


def _missing(reason):
    return {
        "state": "UNKNOWN",
        "reasons": [reason],
        "net": None,
        "pnl": None,
        "model_pnl": None,
    }


def order_result(
    budget,
    entry,
    close,
    trade,
    official,
    volumes,
    end,
    *,
    participation=100,
    ambiguous=False,
):
    """A bound on available quantity, not an assumption of actual fills."""
    if type(participation) is not int or not 1 <= participation <= 100:
        raise ValueError("invalid participation")
    q = affordable(budget, entry)
    if not q:
        return _missing("NO_LOT")
    sells, left = split(trade["events"], q, trade["remaining"])
    cost = dec(entry) * BUY * q
    cash = dec(budget) - cost
    if not 0 <= cash < dec(entry) * BUY:
        raise ValueError("budget drift")
    by_time = Counter()
    revenue = left * dec(close)
    unknown = []
    veto = []
    if ambiguous:
        unknown.append("INTRABAR_ORDER")
    if official.get("o") != entry or official.get("ao") != entry:
        unknown.append("OPEN_PRICE")
    if official.get("av") is None:
        unknown.append("OPEN_VOLUME")
    elif not isfinite(official["av"]) or official["av"] < q:
        veto.append("OPEN_SHORT")
    for t, k, n, p in sells:
        if n == 0:
            unknown.append("TOO_FEW_LOTS")
        by_time[t] += n
        revenue += n * dec(p)
    checks = []
    for t, n in sorted(by_time.items()):
        # Entry and closing-auction prints are never reused as intraday volume.
        vol = volumes.get(t)
        ok = OPEN < t < end and type(vol) is int and vol >= 0
        cap = vol * participation // 100 if ok else None
        if cap is None:
            unknown.append("MINUTE_UNKNOWN")
        elif n > cap:
            veto.append("MINUTE_SHORT")
        checks.append(
            {
                "minute": t,
                "required": n,
                "volume": vol if ok else None,
                "cap": cap,
                "short": max(0, n - cap) if ok else None,
            }
        )
    if left:
        if (
            not official.get("bid")
            or official.get("cc") != close
            or official.get("c") != close
        ):
            unknown.append("CLOSE_PRICE")
        if official.get("cv") is None:
            unknown.append("CLOSE_VOLUME")
        elif not isfinite(official["cv"]) or left > official["cv"]:
            veto.append("CLOSE_SHORT")
    pnl = revenue * SELL - cost
    if not pnl.is_finite() or pnl < -cost:
        raise ValueError("invalid proceeds")
    state = "INSUFFICIENT" if veto else "UNKNOWN" if unknown else READY
    return {
        "state": state,
        "reasons": sorted(set(veto + unknown)),
        "intraday": checks,
        "closing_lots": left,
        "model_pnl": float(pnl),
        "pnl": float(pnl) if state == READY else None,
        "net": float(pnl / dec(budget)) if state == READY else None,
    }


def replay_orders(tape, row, official, atr, info, bars=None, *, participation=100):
    """Use the same recorded decision, price path and fixed exit parameters for every arm."""
    if (
        not 1 <= row["rank"] <= 5
        or row["weight"] * CAPITAL // 100 != BUDGETS[row["rank"] - 1]
    ):
        raise ValueError("rank or budget")
    budget = BUDGETS[row["rank"] - 1]
    base = {
        "budget": budget,
        "rank": row["rank"],
        "symbol": row["symbol"],
        "participation": participation,
    }
    if not info["arms"] or row.get("error"):
        return {
            **base,
            "lots": None,
            "unused": None,
            "arms": {k: _missing("MISSING_ROW") for k in ARMS + EXTRA},
        }
    if bars is not None and not valid_path(tape, row, bars, official):
        raise ValueError("detached minutes")
    end = trading_end(date.fromisoformat(tape["day"]))
    if not end or bool(info["full"]) != (bars is not None):
        raise ValueError("wrong evidence")
    close = row["close"]
    entry = row["entry"]
    seq = (
        row["proof"]["extrema"]
        if bars is None
        else [
            b[:5]
            for b in bars
            if not (b[0] >= end and b[5] == 0 and all(z == close for z in b[1:5]))
        ]
    )
    volumes = {b[0]: b[5] for b in bars or []}
    qty = affordable(budget, entry)
    arms = {}
    for k in ARMS + EXTRA:
        if k in ARMS and info["arms"][k]["net"] is None:
            arms[k] = _missing(info["arms"][k]["basis"])
            continue
        trace = []
        trade = replay(seq, entry, close, k, atr, ambiguities=trace)
        if k in ARMS and abs(trade["net"] - info["arms"][k]["net"]) > 1e-10:
            raise ValueError("price replay drift")
        if k == "standard" and bool(trace) != bool(row.get("ties")):
            raise ValueError("inconsistent event order")
        arms[k] = order_result(
            budget,
            entry,
            close,
            trade,
            official,
            volumes,
            end,
            participation=participation,
            ambiguous=bool(trace),
        )
    return {
        **base,
        "lots": qty,
        "unused": float(dec(budget) - qty * dec(entry) * BUY),
        "arms": arms,
    }


def eligible(row, mode):
    ctrl = row.get("conditions")
    return bool(
        ctrl
        and ctrl["state"] == "NO_FLAG"
        and row["order"]["arms"][mode]["state"] == READY
    )


def screened_summary(rows):
    counts = {}
    for mode in ARMS + EXTRA:
        counts[mode] = dict(
            Counter(
                r["order"]["arms"][mode]["state"]
                if (r.get("conditions") or {}).get("state") == "NO_FLAG"
                else (r.get("conditions") or {}).get("state", "MISSING")
                for r in rows
            )
        )
    shared = [r for r in rows if all(eligible(r, k) for k in ARMS)]
    return {
        "basis": "SIMULATION_ONLY",
        "counts": counts,
        "common": len(shared),
        "means": {
            k: mean(r["order"]["arms"][k]["net"] for r in shared) if shared else None
            for k in ARMS
        },
        "names": [r["symbol"] for r in shared],
        "not_measured": [
            {
                "symbol": r["symbol"],
                "conditions": (r.get("conditions") or {}).get("state", "MISSING"),
                "reasons": r["order"]["arms"]["standard"]["reasons"],
            }
            for r in rows
            if not eligible(r, "standard")
        ],
    }


def screened_plans(rows, plan):
    """A missing sale blocks the whole paired portfolio. No replacement or reweighting."""
    if len(rows) != len(plan["rows"]):
        raise ValueError("unpaired orders")
    matched = []
    for r, slot in zip(rows, plan["rows"], strict=True):
        order = r["order"]
        if any(slot[k] != order[k] for k in ("symbol", "budget", "rank")):
            raise ValueError("unpaired budget")
        if slot["state"] == "PASS" and slot["invested"] != order["budget"]:
            raise ValueError("unexpected BIRLESIK weight")
        if slot["state"] != "PASS" and slot["invested"]:
            raise ValueError("unexpected funded rejection")
        matched.append((r, slot))
    skips = [
        r
        for r, s in matched
        if s["state"] == "CAPACITY" and not incomplete(s) and not s.get("policy")
    ]
    good = [r for r in skips if eligible(r, "standard")]
    values = [r["order"]["arms"]["standard"]["pnl"] for r in good]
    funded = [
        r
        for r, s in matched
        if s["state"] == "PASS" and not incomplete(s) and not s.get("policy")
    ]
    both = [
        r["order"]["arms"]
        for r in funded
        if eligible(r, "standard") and eligible(r, "atr")
    ]
    three = [a for a in both if a["tp_only"]["state"] == READY]
    cash = {}
    for size in (5, 3, 1, 0):
        errors = []
        nums = []
        for r, s in matched[:size]:
            if incomplete(s):
                errors.append([r["symbol"], "INPUT_MISSING"])
            elif s["invested"]:
                if s.get("policy") or not eligible(r, "standard"):
                    errors.append([r["symbol"], "CONDITIONS_OR_VOLUME"])
                else:
                    nums.append(r["order"]["arms"]["standard"]["pnl"])
        cash[str(size)] = {
            "orders": len(nums),
            "errors": errors,
            "net": None if errors else fsum(nums) / CAPITAL,
        }
    return {
        "basis": "VOLUME_SCREENED_SIMULATION",
        "eligible_skips": len(skips),
        "measured_skips": len(good),
        "unmeasured_skips": [r["symbol"] for r in skips if not eligible(r, "standard")],
        "skipped_gains": fsum(max(0, v) for v in values) if values else None,
        "avoided_losses": fsum(max(0, -v) for v in values) if values else None,
        "atr_pairs": len(both),
        "atr_delta": mean(a["atr"]["net"] - a["standard"]["net"] for a in both)
        if both
        else None,
        "atr_comparable": len(three),
        "atr_cushioned": sum(
            a["tp_only"]["net"] < 0 and a["atr"]["net"] > a["tp_only"]["net"]
            for a in three
        )
        if three
        else None,
        "cash": cash,
    }


def comparison(price, checks):
    """Keep nominal price-only benchmarks nested. Only screened figures occupy the headline."""
    if price["state"] != "PRICE_ONLY":
        return {**price, "volume_screened": None}
    data = checks.get("screened_plans")
    if data is None or checks["state"] != "OBSERVED" or checks["day"] != price["day"]:
        return {
            "state": "NO_PAIRED_VOLUME_CHECK",
            "volume_screened": None,
            "price_reference": price,
        }
    if [r["symbol"] for r in checks["rows"]] != [r["symbol"] for r in price["rows"]]:
        raise ValueError("different daily basket")
    # Quantities in this auxiliary price scenario also respect entry costs. Its
    # availability never implies execution. Never substitute it for a missing fill.
    counterfactual = []
    for r, ref in zip(checks["rows"], price["rows"], strict=True):
        if ref["liquidity"] != "CAPACITY" or "standard" not in ref:
            continue
        a = r["order"]["arms"]["standard"]
        if a["model_pnl"] is not None:
            counterfactual.append(
                {"symbol": ref["symbol"], "pnl": a["model_pnl"], "state": a["state"]}
            )
    return {
        "state": "SHADOW_SIMULATION",
        "day": checks["day"],
        "realized": False,
        "basis": "INTEGER_LOTS_VOLUME_SCREENED",
        "capacity_exclusions": price["capacity_exclusions"],
        "measurable_skips": data["measured_skips"],
        "skipped_gains": data["skipped_gains"],
        "avoided_losses": data["avoided_losses"],
        "atr_pairs": data["atr_pairs"],
        "atr_mean_edge": data["atr_delta"],
        "atr_cushioned": data["atr_cushioned"],
        "atr_vs_tp_n": data["atr_comparable"],
        "volume_screened": data,
        "price_reference": price,
        "integer_price_only": counterfactual,
    }
