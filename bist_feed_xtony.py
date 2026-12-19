"""Secondary BIST official/CSV data integration and multi-source cross-validation.

Provides a deterministic adapter for BIST DataStore / BIST EOD CSV bulletins
and cross-validates primary (Yahoo Finance) OHLCV bars against secondary records
without lookahead or synthetic price generation.
"""

from pathlib import Path
import numpy as np
import pandas as pd

COLS = ["open", "high", "low", "close", "volume", "adj_close"]

COLUMN_ALIASES = {
    "date": "day",
    "tarih": "day",
    "session": "day",
    "day": "day",
    "symbol": "symbol",
    "ticker": "symbol",
    "kod": "symbol",
    "hisse": "symbol",
    "open": "open",
    "acilis": "open",
    "açılış": "open",
    "high": "high",
    "yuksek": "high",
    "yüksek": "high",
    "low": "low",
    "dusuk": "low",
    "düşük": "low",
    "close": "close",
    "kapanis": "close",
    "kapanış": "close",
    "adj_close": "adj_close",
    "adj close": "adj_close",
    "duzeltilmis_kapanis": "adj_close",
    "volume": "volume",
    "hacim": "volume",
    "lot": "volume",
}


def normalize_symbol(symbol):
    s = str(symbol).strip().upper()
    if not s:
        return ""
    return s if s.endswith(".IS") else f"{s}.IS"


def load_bist_csv(path, as_of=None):
    """Parse a BIST DataStore / EOD CSV file into {symbol: DataFrame}."""
    p = Path(path)
    if not p.exists():
        return {}
    raw = pd.read_csv(p)
    if raw.empty:
        return {}

    renamed = {}
    for col in raw.columns:
        key = str(col).strip().lower()
        if key in COLUMN_ALIASES:
            renamed[col] = COLUMN_ALIASES[key]
    df = raw.rename(columns=renamed).copy()

    if "adj_close" not in df.columns and "close" in df.columns:
        df["adj_close"] = df["close"]
    required = {"day", "symbol", *COLS}
    if not required.issubset(df.columns):
        missing = sorted(required - set(df.columns))
        raise ValueError(f"Missing required BIST CSV columns: {missing}")

    df["symbol"] = df["symbol"].map(normalize_symbol)
    df["day"] = pd.to_datetime(df["day"], errors="coerce").dt.strftime("%Y-%m-%d")
    for col in COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["day", "symbol", *COLS])
    if as_of:
        df = df[df["day"] <= str(as_of)]

    valid = (
        (df[["open", "high", "low", "close", "adj_close"]] > 0).all(axis=1)
        & (df["volume"] >= 0)
        & (df["high"] >= df[["open", "close", "low"]].max(axis=1))
        & (df["low"] <= df[["open", "close", "high"]].min(axis=1))
        & np.isfinite(df[COLS]).all(axis=1)
    )
    df = df.loc[valid]

    out = {}
    for sym, grp in df.groupby("symbol", sort=True):
        sub = grp.set_index("day")[COLS]
        sub = sub[~sub.index.duplicated(keep="last")].sort_index()
        if not sub.empty:
            out[sym] = sub
    return out


def load_bist_directory(directory, as_of=None):
    """Load and merge all CSV files under a BIST secondary data directory."""
    root = Path(directory)
    if not root.exists():
        return {}
    merged = {}
    for csv_path in sorted(root.glob("*.csv")):
        parsed = load_bist_csv(csv_path, as_of=as_of)
        for sym, frame in parsed.items():
            if sym not in merged:
                merged[sym] = frame
            else:
                combined = pd.concat([merged[sym], frame])
                merged[sym] = combined[~combined.index.duplicated(keep="last")].sort_index()
    return merged


def cross_validate(primary, secondary, close_rtol=1e-4, close_atol=1e-3, volume_rtol=0.02):
    """Cross-validate primary (Yahoo) vs secondary (BIST CSV) bars on overlapping dates."""
    if primary.empty or secondary.empty:
        return {
            "status": "NO_OVERLAP",
            "overlap_bars": 0,
            "close_mismatches": 0,
            "volume_mismatches": 0,
            "max_close_rel_diff": None,
            "matched": False,
        }

    common = primary.index.intersection(secondary.index).sort_values()
    if common.empty:
        return {
            "status": "NO_OVERLAP",
            "overlap_bars": 0,
            "close_mismatches": 0,
            "volume_mismatches": 0,
            "max_close_rel_diff": None,
            "matched": False,
        }

    a = primary.loc[common]
    b = secondary.loc[common]
    close_ok = np.isclose(a["close"], b["close"], rtol=close_rtol, atol=close_atol)
    vol_ok = np.isclose(a["volume"], b["volume"], rtol=volume_rtol, atol=1.0)
    rel_diff = ((a["close"] - b["close"]).abs() / b["close"].replace(0, np.nan)).max()

    close_mismatches = int((~close_ok).sum())
    volume_mismatches = int((~vol_ok).sum())
    matched = close_mismatches == 0
    return {
        "status": "MATCHED" if matched else "MISMATCH",
        "overlap_bars": int(len(common)),
        "last_overlap": str(common[-1]),
        "close_mismatches": close_mismatches,
        "volume_mismatches": volume_mismatches,
        "max_close_rel_diff": round(float(rel_diff), 6) if pd.notna(rel_diff) else None,
        "matched": matched,
    }


def merge_missing_tail(primary, secondary, calendar, min_overlap=5):
    """Fill missing trailing bars in primary from secondary only after strict overlap match."""
    if secondary.empty or len(calendar) == 0:
        return primary, False
    day = calendar[-1]
    if not primary.empty and primary.index[-1] == day:
        return primary, False
    if day not in secondary.index:
        return primary, False

    if primary.empty:
        valid_days = [d for d in calendar if d in secondary.index and secondary.at[d, "volume"] > 0]
        if day not in valid_days:
            return primary, False
        return secondary.loc[valid_days, COLS].sort_index(), True

    common = primary.index.intersection(secondary.index).intersection(calendar).sort_values()
    if len(common) < min_overlap:
        return primary, False

    check = cross_validate(primary.loc[common], secondary.loc[common])
    if not check["matched"]:
        return primary, False

    tail_days = [
        d
        for d in calendar
        if primary.index[-1] < d <= day
        and d in secondary.index
        and d not in primary.index
        and secondary.at[d, "volume"] > 0
    ]
    if day not in tail_days:
        return primary, False
    return pd.concat([primary, secondary.loc[tail_days, COLS]]).sort_index(), True
