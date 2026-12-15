"""V2.2 data checks, evidence gates and fail-closed paper ledger."""
import csv,json,math
from pathlib import Path
import numpy as np
import pandas as pd

def compare_reference(db,core,path,day):
    # Reference must contain independently obtained, UNADJUSTED close for the same session.
    result={"status":"REFERENCE_MISSING","day":day,"matched":0,"mismatched":0,"missing":0,"rows":[],"tolerance_pct":0.2}
    if not path.exists() or not day:return result
    seen=set()
    with path.open(newline='',encoding='utf-8-sig') as handle:
        for row in csv.DictReader(handle):
            sym=row.get("symbol","").strip().upper()
            if row.get("day")!=day or sym not in core.CFG["symbols"]+[core.CFG["benchmark"]]:continue
            source=row.get("source","").strip()
            if not source.startswith("https://") or any(x in source.lower() for x in ("yahoo","yfinance")):continue
            if sym in seen:raise ValueError("duplicate reference symbol on "+day)
            seen.add(sym)
            try:ref=float(row["close"])
            except (ValueError,KeyError,TypeError):continue
            if not math.isfinite(ref) or ref<=0:continue
            f=core.load(db,sym)
            if day not in f.index:result["missing"]+=1;continue
            actual=float(f.loc[day,"close"]); deviation=abs(actual/ref-1)*100
            match=deviation<=result["tolerance_pct"]
            result["matched" if match else "mismatched"]+=1
            result["rows"].append({"symbol":sym,"day":day,"provider_close":actual,"reference_close":ref,"deviation_pct":deviation,"match":match,"reference":source})
    result["status"]="COMPARISON_AVAILABLE" if result["rows"] else "NO_USABLE_REFERENCE"
    result["missing"]=len(set(core.CFG["symbols"]+[core.CFG["benchmark"]])-set(r["symbol"] for r in result["rows"]))
    return result

def quality_audit(db,core,report):
    cfg=core.CFG; benchmark=core.load(db,cfg["benchmark"]);day=report.get("quality",{}).get("benchmark_last_bar",report.get("last_bar"))
    actual={r["symbol"] for r in report["scan"]}; ok={r["symbol"] for r in report["fetch_log"] if r["status"]=="ok"}
    gaps=[]; flagged=[]
    for sym in cfg["symbols"]:
        f=core.load(db,sym)
        if sym not in actual:
            reason="not_fetched_this_run" if sym not in ok else "insufficient_history" if len(f)<101 else "date_alignment_or_freshness"
            gaps.append({"symbol":sym,"reason":reason,"bars":len(f)})
        if len(f)>1:
            move=f.adj_close.pct_change().tail(20)
            if (move.abs()>.25).any():flagged.append({"symbol":sym,"reason":"adjusted_daily_move_above_25pct_check_corporate_actions","max_abs_move":float(move.abs().max())})
    ref=compare_reference(db,core,core.ROOT/"reference"/"closes.csv",day) if report["mode"]!="SYNTHETIC" else {"status":"SYNTHETIC_NOT_COMPARABLE","rows":[],"matched":0,"mismatched":0}
    return {"coverage_gaps":gaps,"anomaly_flags":flagged,"reference_check":ref,"membership_status":cfg.get("universe",{}).get("verification","unverified"),"historical_membership_verified":False}

def walk_forward_selector(candidates,train_min=252,test_days=63):
    """Select one prespecified rule using only preceding data, evaluate next block.
    Candidate series share aligned dates and use pre-lagged exposure returns.
    This is a model-selection diagnostic, not an untouched final holdout."""
    x=pd.DataFrame(candidates).dropna()
    if len(x)<train_min+test_days or x.empty:return {"status":"INSUFFICIENT_DATA","folds":[]}
    folds=[]; returns=[]
    for i in range(train_min,len(x)-test_days+1,test_days):
        # Purge the last training return: it uses the next open.
        tr=x.iloc[:i-1]; te=x.iloc[i:i+test_days]
        score=tr.mean(); chosen=sorted(score.index,key=lambda c:(-score[c],str(c)))[0]
        r=te[chosen];returns.extend(r.to_list())
        folds.append({"train_end":str(tr.index[-1]),"test_start":str(te.index[0]),"test_end":str(te.index[-1]),"selected":str(chosen),"excess_daily_mean":float(r.mean())})
    return {"status":"EXPLORATORY","folds":folds,"oos_days":len(returns),"mean_daily_excess":float(np.mean(returns)) if returns else None}

def paper_ledger(db,core,report):
    # Only record cash baseline; no positions until an audited strategy and execution data exist.
    db.execute("CREATE TABLE IF NOT EXISTS paper_baseline (day TEXT PRIMARY KEY, cash REAL NOT NULL, equity REAL NOT NULL, reason TEXT NOT NULL)")
    day=report.get("quality",{}).get("benchmark_last_bar")
    if report["mode"]!="SYNTHETIC" and day and report.get("quality",{}).get("benchmark_fresh"):
        db.execute("INSERT OR IGNORE INTO paper_baseline VALUES (?,?,?,?)",(day,core.CFG["capital"],core.CFG["capital"],"NO_APPROVED_STRATEGY"))
        db.commit()
    history=[{"day":d,"cash":c,"equity":e,"reason":r} for d,c,e,r in db.execute("SELECT day,cash,equity,reason FROM paper_baseline ORDER BY day")]
    state=core.paper_state()
    state.update({"cash_baseline":core.CFG["capital"],"equity_baseline":core.CFG["capital"],"ledger":history,"orders_enabled":False,"note":"Cash-only baseline, zero fills, not an active paper strategy. No interest modeled."})
    return state
