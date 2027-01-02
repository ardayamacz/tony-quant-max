"""Cross sizing and exits on the same archived selections. No historical ML imputation."""

from .bars import december
from .capacity import CAPITAL, ROOT, close_time, history, instant
from .diversify import sectors
from .execution import blocked
from .forward import allocation

MODES = ("standard", "atr", "delay", "trail", "tp_only", "hold")


def compare(rows, root=ROOT):
    tape = {(r["day"], r["symbol"]): r for r in rows}
    cases = []
    omitted = {}
    for session in december(root):
        key = session["day"]
        dec = session["decision"]
        d = dec["signal"]
        at = close_time(d)
        if instant(dec["recorded"]) > instant(at):
            omitted[key] = "LATE_SELECTION"
            continue
        symbols = dec["symbols"]
        panel = history(root, d, at)
        if not all(b.get(s) for b in panel for s in symbols):
            omitted[key] = "NO_20_SESSIONS"
            continue
        restrictions = blocked(root, d, key, at)
        industry = sectors(root, d, at)
        if restrictions is None or not industry:
            omitted[key] = "NO_POLICY_OR_SECTORS"
            continue
        # Both the ranking and each budget are fixed before consulting tomorrow's tape.
        plan = allocation(symbols, panel, industry, restrictions)
        result = {"signal": d, "day": key, "plan": plan}
        for name, limit in [("original", False), ("sized", True)]:
            active = [
                (s["symbol"], s["invested"] if limit else s["budget"])
                for s in plan["rows"]
            ]
            positions = [(tape[key, s], b) for s, b in active if b]
            if any(b != CAPITAL * r["weight"] // 100 for r, b in positions):
                raise ValueError("unexpected archived weights")
            prices = {
                mode: (
                    sum(b * r[mode] for r, b in positions) / CAPITAL
                    if positions and all(r[mode] is not None for r, b in positions)
                    else None
                )
                for mode in MODES
            }
            result[name] = {
                "cash": CAPITAL - sum(b for _, b in positions),
                "price_only": prices,
                "symbols": [r["symbol"] for r, _ in positions],
                "warnings": [r["symbol"] for r, _ in positions if r["flags"]],
            }
        cases.append(result)
    return {
        "kind": "PRICE_ONLY",
        "eligible": len(cases),
        "skipped": omitted,
        "sessions": cases,
    }
