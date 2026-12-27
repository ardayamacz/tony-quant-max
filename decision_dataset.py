"""Point-in-time supervised joins. New cutoffs append to a content-addressed JSONL archive."""

from collections import Counter, defaultdict
from datetime import date, timedelta
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from scipy.stats import rankdata
from feedback_research import usable, EXCLUDED
from feedback_store import (
    HORIZONS,
    FEATURES,
    instant,
    read,
    ledger,
    window,
    encoded,
    digest,
)
from market_rules import completed_session, TZ, FEE
from selection_watch import load, write

ROOT = Path("output/xtony")
AREA = "research_v1"
BASE = "a63db8a8a392b0a16a3042f3948c412860e576a9"
STATUS = (
    "RESEARCH",
    "VALIDATION",
    "OOS_EVALUATED",
    "SHADOW",
    "CHALLENGER",
    "CHAMPION",
    "QUARANTINED",
    "RETIRED",
)
SEED = 20261226


def reasons(row, y, desk=None):
    """Observed gates, not retrospective diagnoses. Keep simultaneous vetoes."""
    codes = set()
    mapping = {
        "rr": "PRIOR_HIGH_DISTANCE",
        "locked": "SINGLE_PRICE",
        "LOCKED": "SINGLE_PRICE",
        "GROSS_SETTLEMENT": "GROSS_SETTLEMENT",
        "CAPACITY": "CAPACITY",
        "regime": "REGIME",
        "entry": "ENTRY_TIMING",
        "missing": "DATA_MISSING",
    }
    for f in row.get("failed", []):
        codes.add("DATA_MISSING" if f in EXCLUDED else mapping.get(f, f.upper()))
    if y.get("error") in ("DATA", "INSUFFICIENT_EVIDENCE"):
        codes.add("DATA_MISSING")
    if y.get("error") == "CAPACITY":
        codes.add("CAPACITY")
    if y.get("status") in mapping:
        codes.add(mapping[y["status"]])
    if row.get("rank") and not row.get("selected"):
        codes.add("RANK_BELOW_TOP3")
    if y.get("error") == "FP":
        codes.add("NONPOSITIVE_NET" if y["net"] <= 0 else "BELOW_BENCHMARK")
    if desk:
        risk = desk["risk"]
        for flag in risk["stock"] + risk["system"] + risk["portfolio"]:
            if flag == "rr" and desk["rr"] is None:
                codes.add("DATA_MISSING")
            else:
                codes.add(mapping.get(flag, flag.upper()))
        if desk.get("timing") and desk["timing"]["entry"] < 50:
            codes.add("ENTRY_TIMING")
    return sorted(codes)


def target(row, horizon, asof):
    """No inference about a fill from price direction. Label availability is checked again strictly before training."""
    y = row["outcomes"].get(horizon)
    if not y or y.get("status") == "PENDING" or instant(y["available"]) > instant(asof):
        return None
    days = window(row["day"], horizon)
    known = instant(y["available"])
    if not (
        instant(row["cutoff"]) < known
        and instant(row["cutoff"]) <= instant(row["recorded"]) <= known
        and y["end"] == days[-1] <= completed_session(known)
        and y["entry_day"] == days[0]
        and row["target"] == days[0]
        and y["id"] == row["id"]
        and y["symbol"] == row["symbol"]
        and y["n"] == horizon
    ):
        raise ValueError("invalid time, horizon or prediction identity")
    if row["source"] == "TRUE_FORWARD" and (
        instant(row["recorded"]) >= known
        or instant(row["recorded"]).astimezone(TZ).date() >= date.fromisoformat(row["target"])
    ):
        raise ValueError("late forward record")
    status = y["status"]
    fields = dict(status=status, available=y["available"], end=y["end"], train=False)
    if status != "PROXY":
        fields["feasible"] = (
            False if status in ("GROSS_SETTLEMENT", "LOCKED", "CAPACITY") else None
        )
        fields["error"] = "EXECUTION" if fields["feasible"] is False else "DATA"
        return fields
    if (
        not all(
            math.isfinite(y[k])
            for k in ("net", "bm", "excess", "mae", "mfe", "open", "close", "capacity")
        )
        or y["open"] <= 0
    ):
        raise ValueError("nonfinite outcome")
    f = row["features"]
    valid = usable(row) and all(f[k] is not None and math.isfinite(f[k]) for k in FEATURES)
    qty = math.floor(10000 / (y["open"] * (1 + FEE)))
    executable = 0 < qty <= y["capacity"]
    # Keep price labels and order-size feasibility separate.
    hit = y["net"] > max(0, y["bm"])
    if not executable:
        error = "CAPACITY"
    elif not valid:
        error = "INSUFFICIENT_EVIDENCE"
    elif row["selected"]:
        error = "TP" if hit else "FP"
    else:
        error = "FN_CANDIDATE" if hit else "TN"
    fields.update(
        net=y["net"],
        excess=y["excess"],
        beat=y["excess"] > 0,
        hit=hit,
        mae=y["mae"],
        mfe=y["mfe"],
        reward_risk=(y["net"] / abs(y["mae"]) if y["mae"] < 0 else None),
        feasible=executable,
        entry_hit=executable and hit,
        train=valid,
        error=error,
        continuation=y["net"] > 0
        if f.get("relative_20") is not None and f["relative_20"] > 0
        else None,
        recovery=y["net"] > 0
        if f.get("relative_20") is not None
        and f["relative_20"] > 0
        and f.get("daily_return") is not None
        and f["daily_return"] < 0
        else None,
    )
    return fields


def joined(root, day, asof, horizons=HORIZONS, limit=100000, decision_day=None):
    folder = root / "feedback_v1"
    sets = defaultdict(list)
    for r in ledger(
        folder, day, asof, limit=limit, horizons=horizons, decision_day=decision_day
    ):
        sets[r["day"]].append(r)
    for d, rows in sorted(sets.items()):
        p = read(folder / f"prediction-{d}.json.gz")
        if (
            len({r["id"] for r in rows}) != len(rows)
            or len({r["symbol"] for r in rows}) != len(rows)
            or p["day"] != d
            or p["run"] != rows[0]["run"]
        ):
            raise ValueError("duplicate or inconsistent prediction")
        for n in horizons:
            labels = [target(r, n, asof) for r in rows]
            if not any(labels):
                continue
            if not all(labels):
                raise ValueError("incomplete label batch")
            ids = [i for i, y in enumerate(labels) if y["train"]]
            if ids:
                ranks = rankdata([labels[i]["net"] for i in ids]) / len(ids)
                for i, v in zip(ids, ranks):
                    labels[i]["cross_rank"] = float(v)
            for i, (r, y) in enumerate(zip(rows, labels)):
                one = r["outcomes"].get(1, {})
                if (
                    n > 1
                    and one.get("status") == "PROXY"
                    and instant(one["available"]) <= instant(y["available"])
                    and "net" in y
                ):
                    y["timing_review"] = one["net"] <= 0 < y["net"]
            yield p, n, labels


def append_lines(path, header, rows):
    raw = b"".join(encoded(x) + b"\n" for x in [header, *rows])
    h = sha256(raw).hexdigest()
    dst = path / (header["day"] + f"-{header['h']:02d}-" + h[:16] + ".jsonl.gz")
    path.mkdir(exist_ok=True, parents=True)
    if not dst.exists():
        with NamedTemporaryFile(dir=path, delete=False) as f:
            f.write(gzip.compress(raw, mtime=0))
        try:
            os.link(f.name, dst)
        except FileExistsError:
            pass
        finally:
            Path(f.name).unlink()
    if gzip.decompress(dst.read_bytes()) != raw:
        raise ValueError("dataset conflict")
    return dict(file=dst.name, sha256=h, count=len(rows))


def build(root=ROOT):
    info = load(root / "feedback.json")
    d, at = info["day"], info["seen"]
    folder = root / "feedback_v1"
    if read(folder / f"prediction-{d}.json.gz")["run"] != info["run"]:
        raise ValueError("feedback mismatch")
    home = root / AREA
    parts = []
    counts = Counter()
    predictions = 0
    idx = home / "index.json"
    old = load(idx) if idx.exists() else {}
    if old and (
        digest(old["parts"]) != old["digest"]
        or len({(i["day"], i["h"]) for i in old["parts"]}) != len(old["parts"])
    ):
        raise ValueError("changed learning index")
    earliest = instant(old["seen"]) if old else None
    if earliest and earliest > instant(at):
        raise ValueError("index rollback")
    prev = {(x["day"], x["h"]): x for x in old.get("parts", [])}
    for f in sorted(folder.glob("prediction-????-??-??.json.gz")):
        day = f.name[11:21]
        if day > d:
            continue
        p = read(f)
        if instant(p["recorded"]) > instant(at):
            continue
        predictions += len(p["rows"])
        for n in HORIZONS:
            item = prev.get((day, n))
            key = f"{day}-{n:02d}"
            batch = folder / f"outcome-{key}.json.gz"
            if not batch.exists():
                if item:
                    raise ValueError("missing committed outcome")
                continue
            chain = [f, batch, *sorted(folder.glob("correction-" + key + "-*.json.gz"))]
            if n > 1:
                chain.extend(sorted(folder.glob(f"correction-{day}-01-*.json.gz")))
            origin = digest([sha256(q.read_bytes()).hexdigest() for q in chain])
            if item and item.get("origin") == origin and item.get("complete"):
                payload = gzip.decompress(
                    (home / "dataset" / item["file"]).read_bytes()
                )
                if sha256(payload).hexdigest() != item["sha256"]:
                    raise ValueError("broken dataset")
                parts.append(item)
                counts.update(item["counts"])
                continue
            batchrows = list(joined(root, d, at, (1, n) if n > 1 else (1,), 1, day))
            for pred, h, labels in batchrows:
                if h != n:
                    continue
                head = dict(
                    schema=1,
                    day=day,
                    h=n,
                    run=p["run"],
                    features=p["features"],
                    source=p["evidence"],
                    snapshot=p["snapshot"],
                    prediction_hash=digest(p),
                    decision=p["cutoff"],
                    recorded=p["recorded"],
                )
                part = append_lines(home / "dataset", head, labels)
                local = Counter(completed_rows=len(labels))
                if n == 1:
                    for r, y in zip(p["rows"], labels):
                        local[y["error"]] += 1
                        if y["train"]:
                            local["selected" if r["selected"] else "unselected"] += 1
                        if y["train"] and y["feasible"]:
                            local["order_size_ok"] += 1
                counts.update(local)
                parts.append(
                    dict(
                        part,
                        day=day,
                        h=n,
                        origin=origin,
                        counts=dict(local),
                        complete=all(
                            instant(read(q)["seen"]) <= instant(at) for q in chain[1:]
                        ),
                    )
                )
    if not set(prev).issubset({(x["day"], x["h"]) for x in parts}):
        raise ValueError("index would lose a batch")
    out = dict(
        day=d,
        seen=at,
        run=info["run"],
        schema=1,
        parts=parts,
        predictions=predictions,
        counts=dict(counts),
        pending_or_missing=predictions * len(HORIZONS) - counts["completed_rows"],
        digest=digest(parts),
        issues=info["issues"],
    )
    if old != out:
        write(home / "index.json", out, replace=True)
    return out


def samples(root, asof, h=1):
    """Choose the newest revision observable before asof. Never train twice on a correction."""
    best = {}
    path = root / AREA / "dataset"
    manifest = path.parent / "index.json"
    committed = {}
    if manifest.exists():
        idx = load(manifest)
        if digest(idx["parts"]) != idx["digest"]:
            raise ValueError("bad learning index")
        committed = {i["file"]: i["sha256"] for i in idx["parts"] if i["h"] == h}
        if not all((path / name).is_file() for name in committed):
            raise ValueError("missing learning shard")
    for file in sorted(path.glob(f"????-??-??-{h:02d}-*.jsonl.gz")):
        raw = gzip.decompress(file.read_bytes())
        checksum = sha256(raw).hexdigest()
        if (
            checksum != committed.get(file.name, checksum)
            or checksum[:16] != file.name.split("-")[-1][:16]
        ):
            raise ValueError("corrupt learning shard")
        head, *ys = map(json.loads, raw.splitlines())
        if (
            not ys
            or head["h"] != h
            or len({y["available"] for y in ys}) != 1
            or head["day"] != file.name[:10]
            or any(y["status"] == "PENDING" for y in ys)
        ):
            raise ValueError("mixed batch")
        t = instant(ys[0]["available"])
        if t >= instant(asof):
            continue
        d = head["day"]
        if d in best and best[d][0] == t and best[d][2] != ys:
            raise ValueError("ambiguous revision")
        if d not in best or best[d][0] < t:
            best[d] = (t, head, ys)
    for d, (t, head, ys) in sorted(best.items()):
        p = read(root / "feedback_v1" / f"prediction-{d}.json.gz")
        if (
            digest(p) != head["prediction_hash"]
            or len(ys) != len(p["rows"])
            or instant(p["cutoff"]) >= t
            or instant(p["recorded"]) > t
            or p["day"] != d
            or p["target"] != window(d, 1)[0]
            or head["snapshot"] != p["snapshot"]
            or head["run"] != p["run"]
            or head["source"] != p["evidence"]
            or head["decision"] != p["cutoff"]
            or head["recorded"] != p["recorded"]
            or head["features"] != p["features"]
        ):
            raise ValueError("bad input link")
        # An index can move forward. Revalidate even superseded shards as of the split.
        until = (instant(asof) - timedelta(microseconds=1)).isoformat()
        batches = joined(root, window(d, h)[-1], until, (1, h) if h > 1 else (1,), 1, d)
        canonical = next((labels for _, n, labels in batches if n == h), None)
        if not canonical or canonical != ys:
            raise ValueError("stale or mismatched outcome revision")
        for r, y in zip(p["rows"], ys):
            if y["train"]:
                yield dict(
                    id=r["id"],
                    symbol=r["symbol"],
                    day=d,
                    selected=r["selected"],
                    rank=r.get("rank"),
                    source=p["evidence"],
                    x={k: r["features"][k] for k in FEATURES},
                    y=dict(y, reasons=reasons(r, y)),
                )


if __name__ == "__main__":
    data = build()
    print(data["counts"], data["predictions"], len(data["parts"]))
