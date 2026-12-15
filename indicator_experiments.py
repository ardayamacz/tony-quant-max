"""Fixed indicator experiments for XTONY. Every displayed indicator has an explicit hypothesis.
Not all indicators are directional: volatility compression and support holds are hypotheses.
Missing data remains unknown, never a positive vote."""
import math
from indicators_xtony import GROUPS,calculate
from lab_xtony import num

CATALOG={k:g for g,keys in GROUPS.items() for k in keys}
PAIRS={
 "PAIR_TREND_RSI":("SMA 50","RSI 14"),
 "PAIR_EMA_MACD":("EMA 20","MACD Hist"),
 "PAIR_TREND_FLOW":("Supertrend 10/3","CMF 20"),
 "PAIR_ADX_DI":("ADX 14","+DI 14"),
 "PAIR_BB_VOL":("Bollinger Mid","RVOL 20"),
 "PAIR_BREAK_VOL":("Donchian Upper","RVOL 20"),
 "PAIR_OBV_ROC":("OBV","ROC 20"),
 "PAIR_MFI_STOCH":("MFI 14","Stoch K"),
 "PAIR_VWAP_CMF":("Rolling VWAP 20","CMF 20"),
 "PAIR_ICHI_TSI":("Ichimoku Kijun","TSI"),
 "PAIR_PIVOT_MACD":("Pivot","MACD Hist"),
 "PAIR_ATR_TREND":("ATR %","SMA 50"),
}
REGIMES={
 "REGIME_DOWN":"Previous market return <= -0.25%; LOW_BETA and CONSENSUS",
 "REGIME_UP":"Previous market return >= +0.25%; TREND and MACD",
 "REGIME_FLAT":"Previous market return within +/-0.25%; FLOW or BREAKOUT"
}
def regime(r):
    v=num(r)
    if v is None:return "UNKNOWN"
    return "DOWN" if v<=-.0025 else "UP" if v>=.0025 else "FLAT"
def gt(a,b):
    a=num(a);b=num(b)
    return None if a is None or b is None else a>b
def between(a,lo,hi):
    a=num(a)
    return None if a is None else lo<a<hi
def both(a,b):
    return None if a is None or b is None else bool(a and b)
def vote(d,k):
    z=d.iloc[-1];v=z.get(k);c=z.get("Close")
    if k.startswith(("SMA ","EMA ","WMA ","HMA ","DEMA ","TEMA ","Fib ","Ichimoku ")):
        return gt(c,v)
    if k in ("Supertrend 10/3","Parabolic SAR","Bollinger Mid","Keltner Mid","Rolling VWAP 20","Pivot","R1","R2","S1","S2"):
        return gt(c,v)
    if k in ("Bollinger Upper","Keltner Upper","Donchian Upper"):
        return gt(c,d[k].iloc[-2]) if len(d)>1 else None
    if k in ("Bollinger Lower","Keltner Lower","Donchian Lower"):
        # Recovery above the prior lower boundary with rising close.
        return both(gt(c,d[k].iloc[-2]),gt(c,d.Close.iloc[-2])) if len(d)>1 else None
    if k=="ADX 14":return gt(v,25)
    if k=="+DI 14":return gt(v,z.get("-DI 14"))
    if k=="-DI 14":return gt(z.get("+DI 14"),v)
    if k=="Aroon Up 25":return gt(v,70)
    if k=="Aroon Down 25":return gt(30,v)
    if k.startswith("RSI "):return between(v,50,70)
    if k=="MACD":return gt(v,z.get("MACD Signal"))
    if k=="MACD Signal":return gt(z.get("MACD"),v)
    if k in ("MACD Hist","CCI 20","ROC 10","ROC 20","Momentum 10","TSI","TRIX 15","CMF 20","Chaikin Osc"):return gt(v,0)
    if k=="Stoch K":return both(gt(v,z.get("Stoch D")),between(v,20,80))
    if k=="Stoch D":return between(v,50,80)
    if k=="Stoch RSI":return between(v,50,80)
    if k=="Williams %R":return between(v,-50,-20)
    if k=="MFI 14":return between(v,50,80)
    if k=="Ultimate Osc":return between(v,50,70)
    if k=="Bollinger %B":return between(v,.5,1.1)
    if k in ("ATR 14","ATR %","Bollinger Width %","Historical Vol 20"):
        # Lower-than-own-prior-20-bar median: compression/low-volatility hypothesis.
        hist=d[k].iloc[-21:-1]
        return gt(hist.median(),v) if hist.notna().sum()==20 else None
    if k=="Volume":return gt(v,z.get("Volume SMA 20"))
    if k=="Volume SMA 20":return gt(v,d[k].iloc[-6]) if len(d)>=6 else None
    if k=="RVOL 20":return gt(v,1)
    if k in ("OBV","AD Line","PVT"):return gt(v,d[k].iloc[-6]) if len(d)>=6 else None
    raise ValueError("Unmapped indicator "+k)
def description(k):
    if k in ("ATR 14","ATR %","Bollinger Width %","Historical Vol 20"):return "Below own prior 20-bar median (compression hypothesis)"
    if k in ("Bollinger Upper","Keltner Upper","Donchian Upper"):return "Close above previous upper boundary"
    if k in ("Bollinger Lower","Keltner Lower","Donchian Lower"):return "Close above previous lower boundary and rising"
    return "Fixed positive condition for "+k+"; see indicator_experiments.py"
def flags(d):
    return {k:vote(d,k) for k in CATALOG}
