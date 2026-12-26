"""Shared price and time conventions. Dates are exchange sessions, not fetch dates."""

from datetime import timedelta
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Europe/Istanbul")
FEE = 0.001
# https://borsaistanbul.com/files/pay-piyasasi-2026-yili-tatil-tablosu.pdf
# https://www.borsaistanbul.com/files/equity-market-2027-holiday-schedule.pdf
# https://borsaistanbul.com/files/pay-piyasasi-2025-yili-tatil-tablosu.pdf
# https://www.borsaistanbul.com/files/pay-piyasasi-2024-yili-tatil-tablosu.pdf
CLOSED = {
    2024: {"04-10", "04-11", "04-12", "06-16", "06-17", "06-18", "06-19"},
    2025: {"03-30", "03-31", "04-01", "06-06", "06-07", "06-08", "06-09"},
    2026: {"03-20", "05-27", "05-28", "05-29", "05-30", "03-21", "03-22"},
    2027: {"03-09", "03-10", "03-11", "05-16", "05-17", "05-18", "05-19"},
}
HALF = {
    2024: {"04-09", "06-15"},
    2025: {"03-29", "06-05"},
    2026: {"03-19", "05-26"},
    2027: {"03-08", "05-15"},
}
FIXED = {"01-01", "04-23", "05-01", "05-19", "07-15", "08-30", "10-29"}


VERIFIED_CALENDAR_YEARS = {2024, 2025, 2026, 2027}


def calendar_status(day):
    return {2024: "BIST_2024", 2025: "BIST_2025", 2026: "BIST_2026", 2027: "BIST_2027"}.get(
        day.year, "FIXED_HOLIDAYS_ONLY"
    )


def is_calendar_verified(day):
    return day.year in VERIFIED_CALENDAR_YEARS


def trading_end(day):
    """End of continuous trading in minutes. Exclude the closing auction."""
    md = day.isoformat()[5:]
    if day.weekday() >= 5 or md in FIXED or md in CLOSED.get(day.year, ()):
        return 0
    if md == "10-28" or md in HALF.get(day.year, ()):
        return 750
    return 1080


def prior_session(day):
    day -= timedelta(days=1)
    while not trading_end(day):
        day -= timedelta(days=1)
    return day.isoformat()



def is_half_day(day):
    md = day.isoformat()[5:]
    return bool(trading_end(day) == 750 and (md == "10-28" or md in HALF.get(day.year, ())))


def next_session(day):
    day += timedelta(days=1)
    while not trading_end(day):
        day += timedelta(days=1)
    return day.isoformat()

def completed_session(now):
    now = now.astimezone(TZ)
    end = trading_end(now.date())
    # Keep an additional 75 minutes for auction, provider delay and publication.
    if end and now.hour * 60 + now.minute >= end + 75:
        return now.date().isoformat()
    return prior_session(now.date())


def intraday_open(now):
    now = now.astimezone(TZ)
    return 600 <= now.hour * 60 + now.minute < trading_end(now.date())


def net_return(entry, exit_price, fee=FEE):
    return exit_price * (1 - fee) / (entry * (1 + fee)) - 1


def tradable_paths(x, horizons):
    """Cumulative validity through each horizon, always relative to the signal's factor."""
    import numpy as np
    import pandas as pd
    horizons=set(horizons)
    if not horizons or min(horizons)<1:
        raise ValueError("positive horizon required")
    o,hi,lo,c,adj,v=(x[k].to_numpy(dtype=float,na_value=np.nan) for k in
                     ("open","high","low","close","adj_close","volume"))
    with np.errstate(invalid="ignore",divide="ignore",over="ignore"):
        factor=adj/c
        good=np.isfinite(factor)&(factor>0)&(c>0)
        valid=(good & np.isfinite(hi) & np.isfinite(v) & (v>0) & (hi>lo) & (lo>0)
               & (lo<=o) & (o<=hi) & (lo<=c) & (c<=hi))
        masks={}
        for k in range(1,max(horizons)+1):
            good[-k:]=False
            good[:-k] &= valid[k:] & (np.abs(factor[k:]/factor[:-k]-1)<=.001)
            if k in horizons:
                masks[k]=pd.Series(good.copy(),index=x.index)
    return masks


def tradable_path(x, n):
    return tradable_paths(x,(n,))[n]


def fresh_symbols(log, expected):
    return {
        x["symbol"]
        for x in log
        if x["status"] == "ok"
        and (x.get("last_day") or x.get("detail", "").split("last ")[-1]) == expected
    }
