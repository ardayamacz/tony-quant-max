"""Read-only XTONY broad-universe snapshot for private offline research."""

import argparse
from collections import Counter
from datetime import date, timedelta
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import time
import zipfile
import numpy as np
import pandas as pd
import tony
from macro_v23 import fetch, parse_fred
from bist_secondary_xtony import load_bist_directory, cross_validate, merge_missing_tail

ECB = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip"
VIX = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
REPO = (
    "https://www.tcmb.gov.tr/wps/wcm/connect/TR/TCMB%2BTR/Main%2BMenu/"
    "Temel%2BFaaliyetler/Para%2BPolitikasi/Merkez%2BBankasi%2BFaiz%2BOranlari/1%2BHafta%2BRepo"
)
COLS = ["open", "high", "low", "close", "volume", "adj_close"]


def ecb(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as arc:
        item = arc.getinfo("eurofxref-hist.csv")
        if item.file_size > 10_000_000:
            raise ValueError("Unexpected ECB payload")
        x = pd.read_csv(
            io.BytesIO(arc.read(item)),
            usecols=["Date", "USD", "TRY"],
            na_values=["N/A"],
        ).dropna()
    x = x.set_index("Date").astype(float)
    return {"USDTRY": x.TRY / x.USD, "EURTRY": x.TRY}


def policy(raw):
    rows = {}
    for tr in re.findall(
        r"<tr\b[^>]*>(.*?)</tr>", raw.decode("utf-8", errors="replace"), re.I | re.S
    ):
        cells = re.findall(r"<td\b[^>]*>(.*?)</td>", tr, re.I | re.S)
        if len(cells) != 3:
            continue
        d, _, v = [re.sub(r"<[^>]*>|&nbsp;", "", s).strip() for s in cells]
        if re.fullmatch(r"\d{2}\.\d{2}\.\d{4}", d):
            rows[pd.to_datetime(d, format="%d.%m.%Y").date().isoformat()] = float(
                v.replace(",", ".")
            )
    if not rows:
        raise ValueError("No policy rate observations")
    return {"REPO_TR": pd.Series(rows)}


def macro(end):
    frames = {}
    log = []
    urls = {"ECB": ECB, "CBOE": VIX, "TCMB": REPO}
    for k in ["DGS10", "DCOILBRENTEU", "DTWEXBGS", "VIXCLS"]:
        urls[k] = (
            "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
            + k
            + "&cosd=2017-11-01"
        )
    for key, url in urls.items():
        row = {"feed": key, "url": url, "fetched": tony.utc()}
        try:
            raw = fetch(url)
            row["sha256"] = hashlib.sha256(raw).hexdigest()
            if key == "ECB":
                series = ecb(raw)
            elif key == "TCMB":
                series = policy(raw)
            elif key == "CBOE":
                v = pd.read_csv(io.BytesIO(raw))
                series = {
                    "VIX": pd.Series(
                        v.CLOSE.values,
                        index=pd.to_datetime(v.DATE, format="%m/%d/%Y").dt.strftime(
                            "%Y-%m-%d"
                        ),
                    )
                }
            else:
                series = {key: pd.Series(dict(parse_fred(raw, key)))}
            for k, x in series.items():
                x = x.astype(float).sort_index().loc[:end]
                if (
                    x.empty
                    or x.index.has_duplicates
                    or not np.isfinite(x).all()
                    or (x <= 0).any()
                ):
                    raise ValueError("Bad time series")
                pd.to_datetime(x.index, format="%Y-%m-%d")
                row[k] = [len(x), x.index.min(), x.index.max()]
                frames[k] = x
        except Exception as exc:
            row["error"] = str(exc)[:120]
        log.append(row)
    return pd.DataFrame(frames).sort_index(), log


def repair_tail(f, short, calendar):
    day = calendar[-1]
    common = f.index.intersection(short.index).intersection(calendar).sort_values()
    recent_floor = calendar[-min(10, len(calendar))]
    if (
        f.empty
        or short.empty
        or day in f.index
        or day not in short.index
        or len(common) < 5
        or common[-1] < recent_floor
    ):
        return f
    if not np.allclose(
        f.loc[common, "close"], short.loc[common, "close"], atol=1e-6, rtol=1e-7
    ):
        return f
    if not np.allclose(
        f.loc[common[-5:], "adj_close"],
        short.loc[common[-5:], "adj_close"],
        atol=1e-7,
        rtol=1e-4,
    ):
        return f
    if short.at[day, "volume"] <= 0:
        return f
    tail_days = [
        d
        for d in calendar
        if f.index[-1] < d <= day
        and d in short.index
        and d not in f.index
        and short.at[d, "volume"] > 0
    ]
    if day not in tail_days:
        return f
    return pd.concat([f, short.loc[tail_days, COLS]]).sort_index()


def _batch_recent(yf, symbols, end, chunk_size=50):
    """Fetch 1mo daily OHLCV in small batches to avoid per-symbol rate limits."""
    out = {}
    for i in range(0, len(symbols), chunk_size):
        chunk = symbols[i : i + chunk_size]
        if not chunk:
            continue
        try:
            raw = yf.download(
                chunk,
                period="1mo",
                group_by="ticker",
                auto_adjust=False,
                actions=False,
                threads=False,
                progress=False,
                timeout=15,
            )
            if raw is None or raw.empty:
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                level0 = set(raw.columns.get_level_values(0))
                for sym in chunk:
                    if sym not in level0:
                        continue
                    sub = raw[sym].dropna(how="all")
                    if sub.empty or not sub.index.is_unique:
                        continue
                    norm = tony.normalize(sub).loc[:end]
                    if not norm.empty:
                        out[sym] = norm
            elif len(chunk) == 1:
                sub = raw.dropna(how="all")
                if not sub.empty and sub.index.is_unique:
                    norm = tony.normalize(sub).loc[:end]
                    if not norm.empty:
                        out[chunk[0]] = norm
        except Exception as exc:
            print("Batch chunk warning:", str(exc)[:120], flush=True)
    return out


def snapshot(out, db):
    import yfinance as yf

    spec = json.loads(Path("universe_all.json").read_text())
    syms = spec["symbols"]
    if len(syms) != len(set(syms)):
        raise ValueError("Duplicate universe")
    end = spec["as_of"]
    db = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    if db.execute(
        "SELECT 1 FROM bars WHERE source LIKE 'SYNTHETIC%' LIMIT 1"
    ).fetchone():
        raise ValueError("Synthetic ledger")
    idx = tony.load(db, tony.CFG["benchmark"]).loc[:end]
    if idx.index[-1] != end or not idx.index.is_unique:
        raise ValueError("Unaligned index")
    out.mkdir(parents=True, exist_ok=True)
    idx[COLS].to_csv(out / "benchmark.csv")
    source, log = macro(end)
    source.to_csv(out / "macro.csv", index_label="day")
    print(log, flush=True)
    info = {
        "as_of": end,
        "started": tony.utc(),
        "macro": log,
        "symbols": {},
        "hashes": {},
        "cols": COLS,
        "yfinance": yf.__version__,
    }
    secondary_dir = Path(os.environ.get('XTONY_BIST_DIR', 'data/bist_secondary'))
    secondary = load_bist_directory(secondary_dir, as_of=end)
    info['bist_secondary'] = {'directory': str(secondary_dir), 'symbols': len(secondary)}
    print('BIST secondary symbols:', len(secondary), flush=True)
    begin = time.monotonic()
    ledger_frames = {}
    need_remote = []
    for symbol in syms:
        f = tony.load(db, symbol).loc[:end]
        ledger_frames[symbol] = f
        if symbol in secondary:
            f, _ = merge_missing_tail(f, secondary[symbol], idx.index)
        if f.empty or f.index[-1] != end:
            need_remote.append(symbol)

    batch_frames = _batch_recent(yf, need_remote, end) if need_remote else {}
    print(
        f"Batch recent fetched {len(batch_frames)}/{len(need_remote)} missing symbols in {round(time.monotonic() - begin, 1)}s",
        flush=True,
    )

    for j, group in enumerate(np.array_split(np.array(syms), 5)):
        values = np.full((len(group), len(COLS), len(idx)), np.nan)
        for n, symbol in enumerate(group.tolist()):
            r = {"source": "ledger"}
            try:
                f = ledger_frames[symbol]
                if symbol in secondary:
                    r['bist_validation'] = cross_validate(f, secondary[symbol])
                    f, used = merge_missing_tail(f, secondary[symbol], idx.index)
                    if used:
                        r['source'] = 'ledger_bist_tail'
                if not f.empty and f.index[-1] != end and symbol in batch_frames:
                    repaired = repair_tail(f, batch_frames[symbol], idx.index)
                    if not repaired.empty and repaired.index[-1] == end:
                        f = repaired
                        r["source"] = "ledger_batch_tail"
                        r["period_tail_used"] = True

                if f.empty or f.index[-1] != end:
                    r["source"] = "yfinance"
                    if time.monotonic() - begin > 530:
                        raise TimeoutError("Snapshot time budget exceeded")
                    raw = yf.Ticker(symbol).history(
                        start=tony.CFG["start"],
                        end=(date.fromisoformat(end) + timedelta(days=2)).isoformat(),
                        auto_adjust=False,
                        actions=False,
                        timeout=12,
                    )
                    if not raw.index.is_unique:
                        raise ValueError("duplicate date")
                    downloaded = tony.normalize(raw).loc[:end]
                    if not downloaded.empty and (
                        f.empty or downloaded.index[-1] >= f.index[-1]
                    ):
                        f = downloaded
                    else:
                        r["source"] = "ledger_fallback"
                    r["remote_last"] = (
                        downloaded.index[-1] if not downloaded.empty else None
                    )
                    r["rejected_or_outside_cutoff"] = len(raw) - len(f)

                    if not f.empty and f.index[-1] != end and symbol in batch_frames:
                        f = repair_tail(f, batch_frames[symbol], idx.index)
                        r["batch_tail_used"] = f.index[-1] == end
                    if (
                        not f.empty
                        and f.index[-1] != end
                        and time.monotonic() - begin < 510
                    ):
                        r["short_check"] = True
                        try:
                            short = tony.normalize(
                                yf.Ticker(symbol).history(
                                    start=(
                                        date.fromisoformat(end) - timedelta(days=399)
                                    ).isoformat(),
                                    end=(
                                        date.fromisoformat(end) + timedelta(days=1)
                                    ).isoformat(),
                                    auto_adjust=False,
                                    actions=False,
                                    timeout=10,
                                )
                            ).loc[:end]
                            f = repair_tail(f, short, idx.index)
                            r["tail_used"] = f.index[-1] == end
                        except Exception as err:
                            r["tail_error"] = str(err)[:120]
                if symbol in secondary:
                    r['bist_validation_final'] = cross_validate(f, secondary[symbol])
                    f, used = merge_missing_tail(f, secondary[symbol], idx.index)
                    if used:
                        r['source'] = 'bist_tail'
                if f.empty:
                    raise ValueError("No history")
                r.update(
                    first=f.index[0],
                    last=f.index[-1],
                    bars=len(f),
                    off_index=int((~f.index.isin(idx.index)).sum()),
                )
                values[n] = f.reindex(idx.index)[COLS].to_numpy().T
            except Exception as exc:
                r["error"] = str(exc)[:130]
            info["symbols"][symbol] = r
        np.savez_compressed(out / f"prices{j}.npz", tickers=group, bars=values)
        print(
            "Group",
            j,
            len(info["symbols"]),
            round(time.monotonic() - begin, 1),
            flush=True,
        )
    db.close()
    info["ended"] = tony.utc()
    for p in sorted(out.iterdir()):
        if p.suffix in (".csv", ".npz"):
            info["hashes"][p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    (out / "snapshot.json").write_text(json.dumps(info, indent=2))
    usable = sum(row.get("last") == end for row in info["symbols"].values())
    print("Fresh", usable, "of", len(syms), flush=True)
    print(
        "Last session distribution:",
        dict(Counter(str(row.get("last", "missing")) for row in info["symbols"].values())),
        flush=True,
    )
    print(
        "Source distribution:",
        dict(Counter(row.get("source", "unknown") for row in info["symbols"].values())),
        flush=True,
    )
    print(
        "Errors:",
        dict(Counter(row["error"] for row in info["symbols"].values() if "error" in row)),
        flush=True,
    )
    if usable < len(syms) * 0.9:
        raise RuntimeError("Insufficient coverage")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data/wide"))
    p.add_argument("--db", default="data/market.sqlite")
    args = p.parse_args()
    snapshot(args.out, args.db)
