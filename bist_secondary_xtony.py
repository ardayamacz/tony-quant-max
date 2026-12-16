"""Secondary BIST CSV adapter and cross-validation."""
from pathlib import Path
import numpy as np
import pandas as pd

COLS = ["open", "high", "low", "close", "volume", "adj_close"]
COLUMN_ALIASES = {
    "date":"day", "tarih":"day", "session":"day", "day":"day",
    "symbol":"symbol", "ticker":"symbol", "kod":"symbol", "hisse":"symbol",
    "open":"open", "acilis":"open", "açılış":"open",
    "high":"high", "yuksek":"high", "yüksek":"high",
    "low":"low", "dusuk":"low", "düşük":"low",
    "close":"close", "kapanis":"close", "kapanış":"close",
    "adj_close":"adj_close", "adj close":"adj_close", "duzeltilmis_kapanis":"adj_close",
    "volume":"volume", "hacim":"volume", "lot":"volume",
}

def normalize_symbol(symbol):
    if pd.isna(symbol):
        return ""
    s = str(symbol).strip().upper()
    if not s:
        return ""
    if s.endswith(".E"):
        s = s[:-2]
    return s if s.endswith(".IS") else f"{s}.IS"

def load_bist_csv(path, as_of=None):
    p = Path(path)
    if not p.exists():
        return {}
    raw = pd.read_csv(p)
    if raw.empty:
        return {}
    renamed = {col: COLUMN_ALIASES[str(col).strip().lower()] for col in raw.columns if str(col).strip().lower() in COLUMN_ALIASES}
    df = raw.rename(columns=renamed).copy()
    # Raw close is not a verified adjusted close. Fail closed rather than invent it.
    required = {"day", "symbol", *COLS}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing required BIST CSV columns: {sorted(required - set(df.columns))}")
    df["symbol"] = df["symbol"].map(normalize_symbol)
    df["day"] = pd.to_datetime(df["day"], errors="coerce").dt.strftime("%Y-%m-%d")
    for col in COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["day", "symbol", *COLS])
    df = df[df["symbol"] != ""]
    if as_of:
        df = df[df["day"] <= str(as_of)]
    valid = ((df[["open","high","low","close","adj_close"]] > 0).all(axis=1)
        & (df["volume"] >= 0)
        & (df["high"] >= df[["open","close","low"]].max(axis=1))
        & (df["low"] <= df[["open","close","high"]].min(axis=1))
        & np.isfinite(df[COLS]).all(axis=1))
    out = {}
    for sym, grp in df.loc[valid].groupby("symbol", sort=True):
        sub = grp.set_index("day")[COLS]
        sub = sub[~sub.index.duplicated(keep="last")].sort_index()
        if not sub.empty:
            out[sym] = sub
    return out

def load_bist_directory(directory, as_of=None):
    root = Path(directory)
    merged = {}
    for csv_path in sorted(root.glob("*.csv")):
        for sym, frame in load_bist_csv(csv_path, as_of=as_of).items():
            combined = pd.concat([merged[sym], frame]) if sym in merged else frame
            merged[sym] = combined[~combined.index.duplicated(keep="last")].sort_index()
    return merged

def cross_validate(primary, secondary, close_rtol=1e-4, close_atol=1e-3, volume_rtol=0.02):
    common = primary.index.intersection(secondary.index).sort_values()
    if common.empty:
        return {"status":"NO_OVERLAP","overlap_bars":0,"close_mismatches":0,"volume_mismatches":0,"max_close_rel_diff":None,"matched":False}
    a, b = primary.loc[common], secondary.loc[common]
    close_ok = np.isclose(a["close"], b["close"], rtol=close_rtol, atol=close_atol)
    vol_ok = np.isclose(a["volume"], b["volume"], rtol=volume_rtol, atol=1.0)
    rel_diff = ((a["close"] - b["close"]).abs() / b["close"].replace(0,np.nan)).max()
    close_mismatches = int((~close_ok).sum())
    volume_mismatches = int((~vol_ok).sum())
    matched = close_mismatches == 0
    return {"status":"MATCHED" if matched else "MISMATCH","overlap_bars":int(len(common)),"last_overlap":str(common[-1]),"close_mismatches":close_mismatches,"volume_mismatches":volume_mismatches,"max_close_rel_diff":round(float(rel_diff),6) if pd.notna(rel_diff) else None,"matched":matched}

def merge_missing_tail(primary, secondary, calendar, min_overlap=5):
    if secondary.empty or len(calendar) == 0:
        return primary, False
    day = calendar[-1]
    if primary.empty or primary.index[-1] == day or day not in secondary.index:
        return primary, False
    common = primary.index.intersection(secondary.index).intersection(calendar).sort_values()
    if len(common) < min_overlap:
        return primary, False
    check = cross_validate(primary.loc[common], secondary.loc[common])
    if not check["matched"] or not np.allclose(primary.loc[common[-5:],"adj_close"], secondary.loc[common[-5:],"adj_close"], rtol=1e-4, atol=1e-7):
        return primary, False
    tail_days = [d for d in calendar if primary.index[-1] < d <= day and d in secondary.index and d not in primary.index and secondary.at[d,"volume"] > 0]
    if day not in tail_days:
        return primary, False
    return pd.concat([primary, secondary.loc[tail_days,COLS]]).sort_index(), True
