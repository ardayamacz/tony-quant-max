"""Conservative long-only hypothetical fill primitives; disconnected from real orders.
Production paper ledger remains cash-only until all research and data gates pass."""
from dataclasses import dataclass,asdict
import math

@dataclass(frozen=True)
class Limits:
    max_weight:float=.10
    trade_risk:float=.005
    max_positions:int=3
    max_weekly_loss:float=.03
    max_drawdown:float=.10
    max_participation:float=.01
    cost_bps:float=10.

def entry(signal_day,session_day,bar,stop,equity,cash,positions,weekly_return,drawdown,median_volume,limits=Limits(),*,eligible=False):
    # Caller must verify actual session chronology and venue eligibility.
    if not eligible:return {"status":"REJECTED","reason":"NO_APPROVED_STRATEGY_OR_VERIFIED_EXECUTION_DATA"}
    if session_day<=signal_day:return {"status":"REJECTED","reason":"SAME_OR_PRIOR_SESSION"}
    if positions>=limits.max_positions or weekly_return<=-limits.max_weekly_loss or drawdown<=-limits.max_drawdown:
        return {"status":"REJECTED","reason":"RISK_LIMIT"}
    if not bar.get("executable",False):return {"status":"REJECTED","reason":"UNVERIFIED_FILL_OR_LIMIT_LOCK"}
    o,h,l,v=map(float,[bar["open"],bar["high"],bar["low"],bar["volume"]])
    vals=(o,h,l,v,stop,equity,cash,median_volume)
    if not all(math.isfinite(x) for x in vals) or min(o,h,l,equity,cash,median_volume)<=0 or v<=0 or not l<=o<=h or not 0<stop<o:
        return {"status":"REJECTED","reason":"INVALID_BAR_OR_STOP"}
    fee=limits.cost_bps/10000
    price=o*(1+fee)
    loss_per_share=price-stop*(1-fee)
    qty=math.floor(min(equity*limits.max_weight/price,cash/price,equity*limits.trade_risk/loss_per_share,median_volume*limits.max_participation,v*limits.max_participation))
    if qty<=0:return {"status":"REJECTED","reason":"ZERO_SIZE"}
    return {"status":"SIMULATED_ENTRY","session":session_day,"quantity":qty,"price":price,"cash_debit":qty*price,"stop":stop,"planned_risk":qty*loss_per_share,"warning":"Gap loss can exceed planned risk; fill is a conservative proxy."}

def stop_exit(bar,position,limits=Limits()):
    if not bar.get("executable",False):return {"status":"NO_VERIFIED_EXIT"}
    o,l,h=map(float,[bar["open"],bar["low"],bar["high"]])
    if not all(math.isfinite(x) for x in (o,l,h)) or not 0<l<=o<=h:return {"status":"INVALID_BAR"}
    stop=float(position["stop"])
    if l>stop:return {"status":"NO_STOP_TRIGGER"}
    # Overnight gap: use open when below stop; stop otherwise.
    price=min(o,stop)*(1-limits.cost_bps/10000)
    qty=int(position["quantity"]);return {"status":"SIMULATED_EXIT","price":price,"quantity":qty,"cash_credit":qty*price,"pnl":qty*(price-position["price"])}
