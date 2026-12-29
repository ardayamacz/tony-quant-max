"""Append-only parallel selection trials. No order, account or live-score writes."""
from collections import Counter
import csv
from datetime import date, datetime, timezone
import json
import math
import os
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import pandas as pd

from market_rules import TZ, completed_session, next_session, trading_end
from selection_lab import COMP, KNOWN, TRIALS, VERSION, digest, fit_month, pick, predict

REF = Path(__file__).resolve().parent / "reference"
SHADOW = "shadow_v1"


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, data, *, replace=False):
    """No partially written dates. A second run never replaces a frozen record."""
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as f:
        f.write(raw + "\n")
    tmp = Path(f.name)
    try:
        if replace:
            tmp.replace(path)
        else:
            os.link(tmp, path)
    except FileExistsError:
        if load(path)!=data:
            raise ValueError("conflicting frozen record " + path.name)
    finally:
        tmp.unlink(missing_ok=True)


def stamp(value):
    v = datetime.fromisoformat(value)
    if v.tzinfo is None or v.utcoffset() is None:
        raise ValueError("missing time zone")
    return v.astimezone(TZ)


def close_window(now, day):
    local = stamp(now.isoformat())
    return local.date().isoformat()==day and completed_session(local)==day


def month_model(root, day, training=None):
    month = day[:7]
    file = root / SHADOW / ("model-"+month+".json")
    if file.exists():
        model = load(file)
    else:
        model = load(root / "selection_study.json")["models"].get(month)
        if model is None:
            if training is None:
                raise ValueError("monthly model missing")
            model = fit_month(training.assign(benchmark=training.execution_market),month)
            write(file, model)
    return model


def votes(group, universe):
    # Equal-ranking proposals with the same constituents count once, even if reordered.
    raw, unique = Counter(), set()
    active = 0
    for items in group.values():
        if not isinstance(items,list) or len(items)!=len(set(items)) or not set(items)<=set(universe):
            raise ValueError("invalid league ballot")
        if items:
            active += 1
            unique.add(tuple(sorted(items)))
            raw.update(items)
    clean=Counter(s for v in unique for s in v)
    return dict(accounts=len(group),active=active,distinct=len(unique),
                by_symbol={s:{"raw":raw[s],"distinct":clean[s]} for s in universe})


def context(rows,day,ref=REF,preview=False):
    """Secondary quote check. Late industry snapshots are for retrospective display only."""
    from quality_v22 import compare_reference
    closes={r["symbol"]:r["close_try"] for r in rows}
    adapter=SimpleNamespace(CFG={"symbols":list(closes),"benchmark":"XU100.IS"},
        load=lambda db,s:pd.DataFrame({"close":[closes[s]]},index=[day]) if s in closes else pd.DataFrame())
    check=compare_reference(None,adapter,ref/"closes.csv",day)
    sectors={}
    file=ref / "selection_sectors.csv"
    if file.exists():
        with file.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                sym=r["symbol"]
                if r["day"]!=day or sym not in closes or not r["source"].startswith("https://"):
                    continue
                if not preview and date.fromisoformat(r["captured"])>date.fromisoformat(day):
                    continue
                if sym in sectors or not r["broad"].strip():
                    raise ValueError("ambiguous sector")
                sectors[sym]=r["broad"]
    return dict(count=len(closes),matched=check["matched"],mismatched=check["mismatched"],
                missing=len(closes)-len(check["rows"]),rows=check["rows"],sectors=sectors)


def propose(radar,score,cohort,model,now,ref=REF,preview=False):
    day=radar["session"]
    if score["session"]!=day or cohort["session"]!=day or not trading_end(date.fromisoformat(day)):
        raise ValueError("wrong date")
    if not preview and not close_window(now,day):
        raise ValueError("late or early publication")
    for name in (radar["generated_utc"],score["published"],cohort["published"]):
        recorded=stamp(name)
        if recorded>now or not close_window(recorded,day):
            raise ValueError("unverified closing record")
    if cohort["published"]!=radar["generated_utc"]:
        raise ValueError("different league publication")
    if radar["status"]!="CANDIDATES" or not radar["requested"] or not .9<=radar["fresh_equities"]/radar["requested"]<=1:
        raise ValueError("insufficient coverage")
    rows=radar["candidates"]
    names=[r["symbol"] for r in rows]
    scored=score["rankings"]["BASE"]
    if not 0<len(rows)<=15 or len(names)!=len(set(names)) or names != [r["symbol"] for r in scored]:
        raise ValueError("inconsistent universe")
    if "BASE" in cohort["strategies"] and cohort["strategies"]["BASE"]!=names[:3]:
        raise ValueError("league base differs from published radar")
    sectors=context(rows,day,ref,preview)
    if sectors["mismatched"]:
        raise ValueError("price discrepancy")
    x=[]
    for a,b in zip(rows,scored):
        if (a["score"]!=b["score"] or not math.isclose(a["close_try"],b["close"],abs_tol=.00001)
                or b["close"]<=0):
            raise ValueError("price or score drift")
        x.append(dict(day=day,symbol=a["symbol"],BASE=b["score"],daily_excess=a["daily_excess"],
                      market=radar["market_return"],**{k:b["components"][k] for k in COMP}))
    pred=predict(pd.DataFrame(x)[KNOWN],model)
    if list(pred.symbol)!=names:
        raise ValueError("base order conflict")
    picks={k:list(pick(pred,k).symbol) for k in TRIALS}
    vote=votes(cohort["strategies"],names)
    if vote["distinct"]:
        picks["DISTINCT"]=sorted(names,key=lambda s:-vote["by_symbol"][s]["distinct"])[:3]
    if len(sectors["sectors"])==len(names):
        used=set()
        chosen=[]
        for sym in pred.sort_values(["TAIL","daily_excess","symbol"],ascending=[False,False,True]).symbol:
            industry=sectors["sectors"][sym]
            if industry not in used:
                chosen.append(sym)
                used.add(industry)
        picks["SECTOR"]=chosen[:3]
    forecasts=pred[["symbol","prob","tail","prior","tail_prior"]].to_dict("records")
    rec=dict(version=VERSION,kind="RETROSPECTIVE_PREVIEW" if preview else "FORWARD_SHADOW",
             session=day,target=next_session(date.fromisoformat(day)),source_utc=radar["generated_utc"],
             created=now.astimezone(timezone.utc).isoformat(),inputs=x,model_hash=model["model_hash"],
             votes=vote,context=sectors,picks=picks,forecasts=forecasts,regime=pred.state.iloc[0],
             champion_promoted=0)
    return dict(rec,record_hash=digest(rec))


def verify(rec):
    if rec["record_hash"]!=digest({k:v for k,v in rec.items() if k!="record_hash"}):
        raise ValueError("broken snapshot")
    if (rec["kind"]!="FORWARD_SHADOW" or rec["version"]!=VERSION or rec["champion_promoted"]!=0
        or rec["target"]!=next_session(date.fromisoformat(rec["session"]))
        or not close_window(stamp(rec["created"]),rec["session"])):
        raise ValueError("invalid publication")


def observations_by_source(history):
    """Match only the actual time-stamped source. Never settle on a replacement date."""
    from radar_review import subset_outcome

    observations={}
    seen=set()
    for basket in history.get("baskets",[]):
        key=(basket["session"],basket["generated_utc"])
        if key in seen:
            raise ValueError("duplicate source basket")
        seen.add(key)
        h,ret=subset_outcome(basket,strict=True)
        if ret:
            observations[key]=(basket,h,ret)
    return observations


def evaluate(rec,observations,through):
    verify(rec)
    if rec["target"]>through:
        return None
    names=[i["symbol"] for i in rec["inputs"]]
    for b,h,ret in observations:
        if (b["session"],b["generated_utc"],b["symbols"],h["entry"])!=(
                rec["session"],rec["source_utc"],names,rec["target"]):
            continue
        if not ret or not set(ret)<=set(names) or h["entry"]!=h["end"]:
            continue
        if set(ret)!=set(names) and not h.get("verified_members"):
            continue
        bm=h["benchmark"]
        rules={}
        for k,picks in rec["picks"].items():
            if not set(picks)<=set(ret):
                continue
            value=mean(ret[s] for s in picks) if picks else 0.
            rules[k]=dict(net=value,active=bool(picks),joint=bool(picks) and value>max(bm,0),
                          loss=sum(ret[s]<=-.03 for s in picks),n=len(picks))
        return dict(record_hash=rec["record_hash"],target=h["entry"],benchmark=bm,
                    net=ret,rules=rules,version=VERSION)
    return None


def aggregate(pairs):
    # Evaluate each comparison on its own paired days. An absent sector variant is not cash.
    rules={}
    for rule in [*TRIALS,"DISTINCT","SECTOR"]:
        days=[(p,q) for p,q in pairs if rule in q["rules"] and "BASE" in q["rules"]]
        n=len(days)
        down=sum(q["benchmark"]<0 for _,q in days)
        changed=sum(q["rules"][rule]["active"] and
                    set(p["picks"][rule])!=set(p["picks"]["BASE"]) for p,q in days)
        series=[q["rules"][rule] for p,q in days]
        active=[q for p,q in days if q["rules"][rule]["active"]]
        losses=[q["rules"][rule]["loss"]/q["rules"][rule]["n"] for q in active]
        base_losses=[q["rules"]["BASE"]["loss"]/q["rules"]["BASE"]["n"] for q in active]
        in_red=[q for q in active if q["benchmark"]<0]
        rules[rule]=dict(n=n,down=down,changed=changed,active=len(active),
            loss_rate=mean(losses) if losses else None,base_loss=mean(base_losses) if base_losses else None,
            down_active=len(in_red),down_positive=sum(q["rules"][rule]["net"]>0 for q in in_red),
            base_hits=sum(q["rules"]["BASE"]["joint"] for p,q in days),
            hits=sum(x["joint"] for x in series),loss=sum(x["loss"] for x in series),
            net_diff=mean(q["rules"][rule]["net"]-q["rules"]["BASE"]["net"] for p,q in days) if n else None,
            review_ready=rule!="BASE" and len(active)>=60 and len(in_red)>=20 and changed>=20)
    scores=[]
    for p,q in pairs:
        for f in p["forecasts"]:
            if f["symbol"] not in q["net"]:
                continue
            r=q["net"][f["symbol"]]
            y=int(r>max(0.,q["benchmark"]))
            scores.append(((f["prob"]-y)**2,(f["prior"]-y)**2))
    denom=sum(x[1] for x in scores)
    return dict(rules=rules,observed=rules["BASE"]["n"],scored=len(scores),
                joint_bss=1-sum(x[0] for x in scores)/denom if denom else None)


class _PartialQuoteConflict(ValueError):
    """Unresolved historical quotes block aggregation, not another day's evidence."""


def resolve(root, history, through):
    folder=root/SHADOW
    observations=observations_by_source(history)
    pending,late,checked,pairs=[],[],set(),[]
    conflicts=[]
    for file in sorted(folder.glob("picks-*.json")):
        rec=load(file)
        verify(rec)
        day=rec["session"]
        if rec["target"] in checked or file.name!="picks-"+day+".json" or day>through:
            raise ValueError("duplicate or misdated record")
        checked.add(rec["target"])
        target=folder/("result-"+day+".json")
        source=observations.get((day,rec["source_utc"]))
        out=evaluate(rec,[source] if source else [],through)
        partials=sorted(folder.glob("partial-"+day+"-*.json"))
        # A reprint may display fewer decimals than the original market book.
        # Re-evaluate all comparisons against the same corroborated index.
        if out and partials and source[1].get("verified_index"):
            basket,h,returns=source
            index=h["verified_index"]
            received=[index["open"],index["close"]]
            original=load(partials[0])["benchmark"]
            if out["benchmark"]!=original and out["benchmark"]==received[1]/received[0]-1:
                from feedback_store import original_index
                pair=original_index(root,rec["target"],through,received,original)
                if pair is not None:
                    out=evaluate(rec,[(basket,dict(h,benchmark=original),returns)],through)
        if target.exists() and load(target)!=out:
            raise ValueError("settlement or source changed")
        # A late quote may extend a partial record, but must never rewrite
        # prices, the index, or a basket already measured for this session.
        issues=[]
        for prior in partials:
            previous=load(prior)
            if (previous["record_hash"]!=rec["record_hash"] or previous["target"]!=rec["target"]
                    or rec["target"]>through):
                raise ValueError("partial settlement or source changed")
            if out is None:
                issues.append("missing source")
                continue
            if previous["target"]!=out["target"] or previous["record_hash"]!=out["record_hash"]:
                raise ValueError("partial settlement or source changed")
            if not math.isclose(previous["benchmark"],out["benchmark"],abs_tol=1e-12):
                issues.append(f"index {previous['benchmark']} vs {out['benchmark']}")
            for s,v in previous["net"].items():
                if s not in out["net"] or not math.isclose(v,out["net"][s],abs_tol=1e-12):
                    issues.append(f"{s} {v} vs {out['net'].get(s)}")
            if any(out["rules"].get(k)!=v for k,v in previous["rules"].items()):
                if not issues:
                    raise ValueError(f"partial settlement or source changed: {day} rules")
                issues.append("rules differ")
        if issues:
            conflicts.append(rec["target"]+" "+", ".join(issues))
            continue
        if out is None:
            (late if rec["target"]<=through else pending).append(rec["target"])
        else:
            if len(out["net"])<len(rec["inputs"]):
                late.append(rec["target"])
                target=folder/("partial-"+day+"-"+str(len(out["net"]))+".json")
            write(target,out)
            pairs.append((rec,out))
    if conflicts:
        raise _PartialQuoteConflict("partial settlement or source changed: "+" | ".join(conflicts))
    return dict(frozen=len(checked),pending=pending,incomplete=late,**aggregate(pairs))


def daily(root,radar,now=None,ref=REF,*,preview=False):
    root=Path(root)
    now=now or datetime.now(timezone.utc)
    day=radar["session"]
    history=load(root/"history.json")
    conflict=None
    try:
        progress=resolve(root,history,min(day,completed_session(now))) if not preview else aggregate([])
    except _PartialQuoteConflict as exc:
        # The current signal has its own dated sources, clock and validation.
        # Preserve it if valid, then surface the conflict to the closing job.
        conflict=exc
        progress=None
    report=dict(session=day,version=VERSION,champion_promoted=0,forward=progress)
    frozen=root/SHADOW/("picks-"+day+".json")
    if frozen.exists() and not preview:
        report.update(status="FROZEN",signal=load(frozen))
    elif radar["status"]=="NO_QUALIFYING_CANDIDATES":
        report.update(status="EMPTY")
    elif not preview and not close_window(now,day):
        report.update(status="OUTSIDE_WINDOW")
    else:
        score=load(root/"score_research"/("score-"+day+".json"))
        cohort=next((c for c in load(root/"league.json")["cohorts"] if c["session"]==day),None)
        if not cohort:
            raise ValueError("no dated league record")
        if not preview and not any(b["session"]==day and b["generated_utc"]==radar["generated_utc"]
                    and b["symbols"]==[r["symbol"] for r in radar["candidates"]] for b in history["baskets"]):
            raise ValueError("missing production basket")
        rec=propose(radar,score,cohort,month_model(root,day),now,ref,preview)
        if not preview:
            write(frozen,rec)
            if conflict is None:
                report["forward"]=resolve(root,history,day)
        report.update(status="RETROSPECTIVE_PREVIEW" if preview else "FROZEN",signal=rec)
    if conflict is not None:
        raise conflict
    if not preview:
        write(root/"shadow_monitor.json",report,replace=True)
    return report
