"""Capacity diagnostics only. No trading halt or order-book feed is inferred."""
from datetime import date
from math import isfinite
from statistics import mean

from market_rules import next_session


def capacity(bars, position=10_000., *, suspended=None):
    out = dict(status="Eksik veri", adv20=None, adv60=None, ratio=None, share=None,
               normal=None, stress=None, position=position, lock_proxy=None,
               confirmed_halt=suspended)
    if not isfinite(position) or position < 0:
        raise ValueError("Invalid position")
    if suspended is True:
        return {**out,"status":"İşlem durduruldu"}
    try:
        series = bars[-61:]
        if not series:
            return out
        last = series[-1]
        volume = float(last["volume"])
        if volume == 0:
            return {**out,"status":"Sıfır hacim"}
        if not isfinite(volume) or volume < 0:
            return out
        for n in (20,60):
            window = series[-n-1:]
            if len(window) < n+1 or any(next_session(date.fromisoformat(a["day"])) != b["day"]
                                         for a,b in zip(window,window[1:])):
                continue
            vs = [float(r["volume"]) for r in window[:-1]]
            cs = [float(r["close"]) for r in window[:-1]]
            if not all(isfinite(x) and x >= 0 for x in vs) or not all(isfinite(x) and x > 0 for x in cs):
                continue
            out[f"adv{n}"] = mean(x*y for x,y in zip(cs,vs))
            if n == 20 and mean(vs)>0:
                out["ratio"] = volume/mean(vs)
        if not out["adv20"]:
            return out
        share = position / out["adv20"]
        out.update(share=share, normal=share/.01, stress=share/.001)
        low, high, close = (float(last[k]) for k in ("low","high","close"))
        if not 0 < low <= close <= high or not isfinite(high):
            return out
        move = close / float(series[-2]["close"]) - 1
        flag = low == high or abs(move) >= .095
        status = ("Kilit riski" if flag else "Düşük kapasite" if share > .001 else
                  "60 gün eksik" if out["adv60"] is None else "Kilit sinyali yok")
        out.update(status=status, lock_proxy=flag)
    except (KeyError, TypeError, ValueError, ArithmeticError):
        out["status"] = "Eksik veri"
    return out
