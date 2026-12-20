"""Frozen first valid daily snapshots plus explicitly separate historical replays."""
import json
from datetime import date,timedelta

def slim(row):
    return {k:v for k,v in row.items() if k not in ("chart","ohlcv")}

def snapshot(rad):
    return {"eligible_count":rad.get("eligible_count"),"selection_audit":rad.get("selection_audit"),"session":rad.get("session"),"generated_utc":rad.get("generated_utc"),"status":rad.get("status"),"regime":rad.get("regime"),"market_return":rad.get("market_return"),"fresh_equities":rad.get("fresh_equities"),"requested":rad.get("requested"),"rules":rad.get("rules"),"candidates":[slim(r) for r in rad.get("candidates",[])]}

def update(db,core,rad,path,history_path):
    import xtony
    archive=json.loads(path.read_text()) if path.exists() else {"actual":{},"replay":{}}
    actual=archive.setdefault("actual",{});replay=archive.setdefault("replay",{})
    history=json.loads(history_path.read_text()) if history_path.exists() else {"baskets":[]}
    # Earlier frozen cohorts are genuine selections; do not invent absent historical scores.
    for rec in history.get("baskets",[]):
        day=rec["session"]
        if day not in actual:
            actual[day]={"session":day,"generated_utc":rec.get("generated_utc"),"status":"CANDIDATES","regime":rec.get("regime"),"candidates":rec.get("evidence") or [{"symbol":s} for s in rec["symbols"]],"evidence_complete":bool(rec.get("evidence")),"origin":"FROZEN_COHORT"}
    day=rad.get("session")
    if day and rad.get("status") in ("CANDIDATES","NO_QUALIFYING_CANDIDATES"):
        if day not in actual:
            actual[day]=dict(snapshot(rad),origin="FIRST_VALID_REPORT",evidence_complete=True)
        elif actual[day].get("status")=="NO_QUALIFYING_CANDIDATES" and rad.get("status")=="CANDIDATES":
            # Keep the first valid empty report, but record the first actual later selection separately.
            actual[day].setdefault("later_selection",dict(snapshot(rad),origin="LATER_ACTUAL_REPORT",evidence_complete=True))
    b=core.load(db,core.CFG["benchmark"])
    if not day or rad.get("status") not in ("CANDIDATES","NO_QUALIFYING_CANDIDATES") or b.empty:
        path.write_text(json.dumps(archive,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8");return archive
    # Retrospective model replay, never written into actual or forward performance history.
    days=b.index[(b.index>=str(date.fromisoformat(day)-timedelta(days=7)))&(b.index<day)]
    cache={s:core.load(db,s) for s in [core.CFG["benchmark"]]+core.CFG["symbols"]}
    class AsOf:
        CFG=core.CFG
        def __init__(self,cutoff):self.cutoff=cutoff
        def load(self,db,sym):
            f=cache[sym]
            return f.loc[f.index<=self.cutoff]
    for dt in days:
        dt=str(dt)
        if dt in actual:replay.pop(dt,None);continue
        proxy=AsOf(dt)
        # Availability is reconstructed from today's revised history, not a historical download log.
        have=[s for s in core.CFG["symbols"] if dt in cache[s].index]
        report={"generated_utc":rad["generated_utc"],"mode":"MARKET_DATA_UNVERIFIED","quality":{"benchmark_fresh":True,"benchmark_last_bar":dt,"fresh_fetch_equities":len(have)},"fetch_log":[{"symbol":s,"status":"ok"} for s in have],"audit":{}}
        result=xtony.radar(db,proxy,report)
        replay[dt]=dict(snapshot(result),origin="RETROSPECTIVE_REPLAY",evidence_complete=True)
    archive["limitations"]=["Actual archive contains recorded selections only. Retrospective replay uses today's revised adjusted history and today's universe, not historical membership or as-published quotes.","Replays are not historical recommendations or forward-performance evidence. Missing dates are not fabricated.","A no-candidate session is distinct from missing data or non-trading dates."]
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(archive,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    return archive
