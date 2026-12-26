"""Forward-only experimental cash portfolio, daily round trips, never real orders."""
import json,math
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from lab_xtony import quote,day_after,num

CAPITAL=100000.
RULES={"max_positions":3,"max_weight":.10,"risk_per_trade":.005,"weekly_loss_limit":.03,"drawdown_limit":.10,"fee_each_side":.001,"atr_stop_multiple":2.,"max_prior_volume_fraction":.01,"strategy":"BASE"}
def initial():
    return {"version":"paper-v1","start":"2026-12-15","initial_cash":CAPITAL,"cash":CAPITAL,"equity":CAPITAL,"peak":CAPITAL,"positions":[],"sessions":[],"orders":[],"status":"ACTIVE_EXPERIMENTAL","rules":RULES,"pending":[],"broker_connected":False,"note":"Only hypothetical next-open entries, same-day stop or close exits. 10 bps each side. Daily OHLC cannot verify liquidity, auction fills, order queues or price limits. No overnight positions. No real orders. No approved strategy."}
def iso_week(day):
    d=datetime.fromisoformat(day).isocalendar();return (d.year,d.week)
def simulate(state,cohort,b,load,day,*,bulletins=None):
    # Entire session evaluated atomically after close. Entry sizing uses frozen pre-session data and opening price.
    qbm=quote(b,day,index=True)
    if qbm is None:return None,"benchmark missing"
    items={x["symbol"]:x for x in cohort["items"]}
    if len(items)!=len(cohort["items"]):return None,"duplicate frozen setup"
    symbols=cohort["strategies"]["BASE"][:RULES["max_positions"]]
    if len(set(symbols))!=len(symbols):return None,"duplicate selection"
    bar={};skips=[]
    for s in symbols:
        # A missing setup is known at selection time. Keep its slot in cash.
        item=items.get(s)
        if not item or any(not isinstance(item.get(k),(float,int)) or isinstance(item[k],bool)
                           or (num(item[k]) or 0)<=0 for k in ("factor","atr_pct","median_volume")):
            skips.append({"symbol":s,"reason":"missing or invalid frozen risk data"})
            continue
        from bist_daily import order_gate
        reason=order_gate(bulletins,day,s)
        if reason in ("GROSS_SETTLEMENT","LOCKED"):
            skips.append({"symbol":s,"reason":reason})
            continue
        if reason: return None,reason+" "+s
        q=quote(load(s),day)
        if q is None:return None,"missing daily bar for "+s
        if abs(q["adj_close"]/q["close"]/items[s]["factor"]-1)>.001:return None,"corporate action adjustment changed for "+s
        if order_gate(bulletins,day,s,q):
            return None,"PRICE_CONFLICT "+s
        bar[s]=q
    starting=float(state["cash"]);peak=float(state["peak"]);week=iso_week(day)
    prev=[r for r in state["sessions"] if iso_week(r["day"])==week]
    weekly_base=prev[0]["starting_cash"] if prev else starting
    freeze=starting<=peak*(1-RULES["drawdown_limit"]) or starting<=weekly_base*(1-RULES["weekly_loss_limit"])
    free=starting;orders=[];fee=RULES["fee_each_side"]
    if not freeze:
        for s in bar:
            q=bar[s];item=items[s]
            if q["high"]==q["low"]:
                skips.append({"symbol":s,"reason":"flat daily bar, possible locked price"});continue
            # Stop anchored to entry open using previous close ATR percentage.
            raw=q["open"];stop=raw*(1-RULES["atr_stop_multiple"]*item["atr_pct"])
            if not 0<stop<raw:
                skips.append({"symbol":s,"reason":"invalid stop"});continue
            buy=raw*(1+fee);risk=buy-stop*(1-fee)
            qty=math.floor(min(starting*RULES["max_weight"]/buy,free/buy,starting*RULES["risk_per_trade"]/risk,item["median_volume"]*RULES["max_prior_volume_fraction"]))
            if qty<=0:
                skips.append({"symbol":s,"reason":"zero quantity"});continue
            if bulletins is not None and day in bulletins:
                official=bulletins[day]["bars"][s]
                if qty > min(official["av"],official["cv"]):
                    return None, "AUCTION_CAPACITY "+s
            debit=qty*buy;free-=debit
            # Long-only, no overnight, pessimistic stop proxy when daily low crosses the stop.
            hit=q["low"]<=stop
            exit_raw=stop if hit else q["close"]
            credit=qty*exit_raw*(1-fee)
            orders.append({"signal_day":cohort["session"],"day":day,"symbol":s,"quantity":qty,"entry":raw,"exit":exit_raw,"stop":stop,"debit":debit,"credit":credit,"pnl":credit-debit,"exit_reason":"STOP_PROXY" if hit else "CLOSE_PROXY","planned_risk":qty*risk,"status":"HYPOTHETICAL_CLOSED"})
    ending=free+sum(x["credit"] for x in orders)
    rec={"day":day,"signal_day":cohort["session"],"starting_cash":starting,"equity":ending,"net_return":ending/starting-1,"benchmark_open_close":qbm["close"]/qbm["open"]-1,"orders":len(orders),"risk_pause":freeze,"skips":skips}
    return (rec,orders),None

def update(db,core,rad,lab,path,*,bulletins=None):
    path=Path(path);state=json.loads(path.read_text()) if path.exists() else initial()
    if rad.get("status") not in ("CANDIDATES","NO_QUALIFYING_CANDIDATES"):return state
    b=core.load(db,core.CFG["benchmark"]);cache={}
    def load(s):
        if s not in cache:cache[s]=core.load(db,s)
        return cache[s]
    completed={r["signal_day"] for r in state["sessions"]};used={r["day"] for r in state["sessions"]}
    state["pending"]=[];state["blocked"]=None
    for c in sorted(lab.get("cohorts",[]),key=lambda r:r["published"]):
        if c["session"]<state["start"] or c["session"] in completed:continue
        pub=datetime.fromisoformat(c["published"]).astimezone(ZoneInfo("Europe/Istanbul")).date().isoformat()
        day=day_after(b,max(pub,c["session"]))
        if day is None or day>rad["session"]:
            state["pending"].append({"signal_day":c["session"],"published":c["published"],"symbols":c["strategies"]["BASE"],"status":"WAITING_NEXT_SESSION"});continue
        if day in used:continue
        if state["sessions"] and day<=state["sessions"][-1]["day"]:
            state["blocked"]={"day":day,"reason":"out of order execution session"};break
        result,error=simulate(state,c,b,load,day,bulletins=bulletins)
        if error:
            state["blocked"]={"day":day,"reason":error};break
        rec,orders=result
        state["sessions"].append(rec);state["orders"].extend(orders)
        state["cash"]=rec["equity"];state["equity"]=rec["equity"];state["peak"]=max(state["peak"],rec["equity"]);used.add(day)
    state["status"]="BLOCKED_MISSING_DATA" if state["blocked"] else "ACTIVE_EXPERIMENTAL"
    state["as_of"]=rad["session"]
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(state,ensure_ascii=False,indent=2,allow_nan=False))
    return state
