"""Causal first-touch research. One third, then remainder. No execution claims."""

from datetime import date
from decimal import Decimal as D
from itertools import pairwise
from math import isclose
from statistics import mean

from market_rules import trading_end
from weighted_book import market
from weighted_sim import OPEN, UP, dec

from .bars import december, valid_path
from .capacity import ROOT, close_time, history, instant, read


def prior_atr(root, signal, symbol, panel):
    # Match Regime Desk's 14-bar simple true-range mean, divided by signal close.
    bars = [m.get(symbol) for m in panel]
    if (
        len(bars) == 14
        and all(
            b
            and b.get("prev")
            and b.get("c")
            and b.get("v")
            and not b.get("action")
            and not b.get("suspended")
            for b in bars
        )
        and all(abs(a["c"] - b["prev"]) <= 0.005 for a, b in pairwise(bars))
    ):
        tr = [max(b["h"], b["prev"]) - min(b["l"], b["prev"]) for b in bars]
        if min(tr) >= 0 and sum(tr) > 0:
            return mean(tr) / bars[-1]["c"]
    p = root / f"research_v1/desk/plan-{signal}.json.gz"
    if p.is_file():
        rec = read(p)
        if rec["day"] == signal and instant(rec["recorded"]) <= instant(close_time(signal)):
            for row in rec["rows"]:
                t = row.get("timing") or {}
                if row["symbol"] == symbol and t.get("atr", 0) > 0 and t.get("c", 0) > 0:
                    return t["atr"] / t["c"]
    return None


def replay(path, entry, close, mode, atr=None, *, ambiguities=None):
    if mode not in ("standard", "atr", "delay", "trail", "tp_only", "hold"):
        raise ValueError(mode)
    if mode == "atr" and (atr is None or not 0 < atr < 1):
        raise ValueError("ATR not available")
    if not path or path[0][0] != OPEN:
        raise ValueError("intraday observations required")
    price = dec(entry)
    up = {k: price * (10000 + k) / 10000 for k in UP}
    width = dec(atr) / 2 if mode == "atr" else D("0.01")
    peak = price
    left = 3
    sold = D(0)
    fired = set()
    trades = []
    last = OPEN - 1
    for stamp, op, h, l, c in path:
        if stamp <= last or not 0 < l <= min(op, c) <= max(op, c) <= h:
            raise ValueError("bad minute path")
        last = stamp
        o, hi, lo = map(dec, (op, h, l))
        # A high can move the stop only from the NEXT minute.
        base = peak if mode == "trail" and peak >= up[200] else price
        enabled = mode not in ("tp_only", "hold") and (mode != "delay" or stamp >= OPEN + 15)
        stop = {-j: base * (1 - j * width) for j in (1, 2)} if enabled else {}
        takes = {} if mode == "hold" else up
        for is_open in (True, False):
            levels = [(k, z) for k, z in stop.items() if (o if is_open else lo) <= z]
            levels.extend((k, z) for k, z in takes.items() if (o if is_open else hi) >= z)
            # Optional diagnostic only. Preserve the existing opening and stop priority.
            if not is_open and left and ambiguities is not None:
                signs = {k < 0 for k, _ in levels if k not in fired}
                if len(signs) == 2:
                    ambiguities.append(stamp)
            for k, z in levels:
                if k in fired or not left:
                    continue
                n = min(left, 2 if k == -2 else 1)
                amount = min(o, z) if k < 0 and is_open else z
                sold += n * amount
                trades.append((stamp, k, n, float(amount)))
                fired.add(k)
                left -= n
        peak = max(peak, hi)
    mark = left * dec(close)
    # First reproduce the archived mark, then charge both sides identically.
    cost = 3 * price * 10010
    return {
        "archive": float((sold * 9990 + mark * 10000) / cost - 1),
        "net": float((sold + mark) * 9990 / cost - 1),
        "events": trades,
        "remaining": left,
        "stopped": any(k < 0 for _, k, _, _ in trades),
    }


def compare(rows, mode):
    paired = [r for r in rows if r.get(mode) is not None]
    if not paired:
        return {"n": 0, "delta": None}
    a = [r["standard"] for r in paired]
    b = [r[mode] for r in paired]
    changes = [y - x for x, y in zip(a, b)]
    return {
        "n": len(a),
        "days": len({r["day"] for r in paired}),
        "baseline": mean(a),
        "trial": mean(b),
        "delta": mean(changes),
        "better": sum(z > 1e-10 for z in changes),
        "worse": sum(z < -1e-10 for z in changes),
        "worst": min(b),
        "base_worst": min(a),
    }


def evaluate(paths, root=ROOT):
    out = []
    for x in december(root):
        d = x["day"]
        signal = x["decision"]["signal"]
        panel = history(root, signal, close_time(signal), 14)
        md = market(root, d)["bars"]
        for r in x["rows"]:
            s = r["symbol"]
            raw = paths.get(d, {}).get(s)
            if raw and not valid_path(x, r, raw, md[s]):
                raise ValueError("different historical series")
            # Fixed entry thresholds only require successive extremes.
            path = (
                [
                    bar[:5]
                    for bar in raw
                    if not (
                        bar[0] >= trading_end(date.fromisoformat(d))
                        and bar[5] == 0
                        and all(v == r["close"] for v in bar[1:5])
                    )
                ]
                if raw
                else r["proof"]["extrema"]
            )
            atr = prior_atr(root, signal, s, panel)
            row = {
                "day": d,
                "symbol": s,
                "weight": r["weight"],
                "flags": r["flags"],
                "full": bool(raw),
                "atr_fraction": atr,
                "entry": r["entry"],
                "close": r["close"],
                "archive_net": r["net10"],
                "gross": r["gross"],
            }
            for mode in ["standard", "tp_only", "hold", "atr", "delay", "trail"]:
                if (mode == "atr" and atr is None) or (mode in ("delay", "trail") and not raw):
                    row[mode] = None
                    continue
                y = replay(path, r["entry"], r["close"], mode, atr)
                if mode == "standard":
                    if not isclose(r["net10"], y["archive"], abs_tol=1e-10):
                        raise ValueError("archived baseline mismatch")
                    row["stopped"] = y["stopped"]
                row[mode] = y["net"]
            out.append(row)
    modes = ["atr", "delay", "trail", "hold", "tp_only"]
    return {
        "rows": out,
        "comparisons": {m: compare(out, m) for m in modes},
        "stops_helped": sum(r["standard"] > r["tp_only"] + 1e-10 for r in out),
        "stops_hurt": sum(r["standard"] < r["tp_only"] - 1e-10 for r in out),
        "protected": sum(r["tp_only"] < 0 and r["standard"] > r["tp_only"] + 1e-10 for r in out),
        "flips": sum(r["close"] > r["entry"] and r["gross"] < 0 for r in out),
    }
