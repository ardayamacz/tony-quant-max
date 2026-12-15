"""Exploratory candidate diagnostics; no modification of the production rank."""
import math
import numpy as np
import pandas as pd
from indicators_xtony import calculate

def number(v):
    try:
        v=float(v);return v if math.isfinite(v) else None
    except (ValueError,TypeError):return None
def compare(a,b):
    a=number(a);b=number(b)
    if a is None or b is None:return None
    return int(a>b)-int(a<b)
def family_votes(d):
    z=d.iloc[-1]
    def value(k):return z.get(k,np.nan)
    checks={
      "Trend":{"Fiyat / SMA50":compare(value("Close"),value("SMA 50")),"EMA20 / EMA50":compare(value("EMA 20"),value("EMA 50")),"Supertrend":compare(value("Close"),value("Supertrend 10/3"))},
      "Momentum":{"RSI14 / 50":compare(value("RSI 14"),50),"MACD histogram":compare(value("MACD Hist"),0),"ROC10":compare(value("ROC 10"),0)},
      "Hacim / akış":{"CMF20":compare(value("CMF 20"),0),"OBV 5 bar eğimi":compare(value("OBV"),d["OBV"].iloc[-6]) if len(d)>=6 else None,"MFI14 / 50":compare(value("MFI 14"),50)},
      "Fiyat yapısı":{"20 günlük orta bant":compare(value("Close"),value("Bollinger Mid")),"Ichimoku Tenkan / Kijun":compare(value("Ichimoku Tenkan"),value("Ichimoku Kijun"))}
    }
    families=[]
    for name,items in checks.items():
        vals=[v for v in items.values() if v is not None]
        vote=int(np.sign(sum(vals))) if len(vals)>=2 else None
        families.append({"family":name,"vote":vote,"checks":items,"available":len(vals)})
    votes=[r["vote"] for r in families if r["vote"] is not None]
    return {"families":families,"positive":votes.count(1),"negative":votes.count(-1),"neutral":votes.count(0),"available":len(votes),"agreement":float(sum(votes)/len(votes)) if votes else None,"note":"Equal group votes, not independent statistical evidence. Correlated indicators are grouped; price structure and trend may still overlap."}

def levels(d):
    # Only pivots confirmed by two subsequent completed bars, never use unconfirmed extrema.
    z=d.tail(90);h=z.High.to_numpy();l=z.Low.to_numpy();c=float(z.Close.iloc[-1]);atr=number(z["ATR 14"].iloc[-1])
    if atr is None or atr<=0:return {"support":[],"resistance":[],"atr":atr}
    candidates=[]
    for i in range(2,len(z)-2):
        if h[i]==max(h[i-2:i+3]):candidates.append((float(h[i]),"high"))
        if l[i]==min(l[i-2:i+3]):candidates.append((float(l[i]),"low"))
    clusters=[]
    for price,kind in sorted(candidates):
        if clusters and abs(price-np.mean(clusters[-1]))<=.5*atr:clusters[-1].append(price)
        else:clusters.append([price])
    rows=[{"price":float(np.mean(g)),"touches":len(g),"distance_pct":float((np.mean(g)/c-1)*100)} for g in clusters]
    return {"support":sorted([r for r in rows if r["price"]<c],key=lambda r:-r["price"])[:3],"resistance":sorted([r for r in rows if r["price"]>c],key=lambda r:r["price"])[:3],"atr":atr,"note":"Confirmed pivot clusters within 0.5 ATR, adjusted price; not stop/target recommendations."}

def patterns(d):
    if len(d)<3:return []
    a,b=d.iloc[-2],d.iloc[-1];body=abs(b.Close-b.Open);spread=b.High-b.Low
    if spread<=0:return []
    up=b.High-max(b.Close,b.Open);lo=min(b.Close,b.Open)-b.Low;out=[]
    if body<=.1*spread:out.append("Doji")
    if body>.05*spread and lo>=2*body and up<=.3*spread:out.append("Uzun alt fitil / çekiç geometrisi")
    if body>.05*spread and up>=2*body and lo<=.3*spread:out.append("Uzun üst fitil / kayan yıldız geometrisi")
    if a.Close<a.Open and b.Close>b.Open and b.Open<=a.Close and b.Close>=a.Open:out.append("Boğa yutan")
    if a.Close>a.Open and b.Close<b.Open and b.Open>=a.Close and b.Close<=a.Open:out.append("Ayı yutan")
    if b.High<a.High and b.Low>a.Low:out.append("Inside bar")
    if b.High>a.High and b.Low<a.Low:out.append("Outside bar")
    if len(d)>=21:
        if b.Close>d.High.iloc[-21:-1].max():out.append("20 seans zirve kırılımı")
        if b.Close<d.Low.iloc[-21:-1].min():out.append("20 seans dip kırılımı")
    if len(d)>=60:
        hi=d.High.tail(60).to_numpy();lo=d.Low.tail(60).to_numpy()
        peaks=[i for i in range(2,58) if hi[i]==max(hi[i-2:i+3])]
        troughs=[i for i in range(2,58) if lo[i]==min(lo[i-2:i+3])]
        atr=number(b["ATR 14"])
        if atr and len(peaks)>=2:
            i,j=peaks[-2:]
            if j-i>=5 and abs(hi[i]-hi[j])<=atr and b.Close<min(lo[i:j+1]):out.append("Çift tepe, boyun çizgisi altında")
        if atr and len(troughs)>=2:
            i,j=troughs[-2:]
            if j-i>=5 and abs(lo[i]-lo[j])<=atr and b.Close>max(hi[i:j+1]):out.append("Çift dip, boyun çizgisi üstünde")
    return out

def risk(f,b):
    # Align first, require consecutive common benchmark sessions for each interval.
    idx=b.index.intersection(f.index).sort_values()
    out={}
    for n in (20,60,120):
        key=str(n);out[key]={"observations":0,"beta":None,"correlation":None,"down_beta":None,"annual_vol":None}
        if len(idx)<n+1 or not idx[-n-1:].equals(b.index[-n-1:]):continue
        idxn=idx[-n-1:]
        a=f.loc[idxn,"adj_close"].pct_change().iloc[1:];m=b.loc[idxn,"adj_close"].pct_change().iloc[1:]
        if not np.isfinite(a).all() or not np.isfinite(m).all():continue
        var=m.var();down=m<0
        out[key]={"observations":len(a),"beta":number(a.cov(m)/var) if var>0 else None,"correlation":number(a.corr(m)) if a.std()>0 and m.std()>0 else None,"down_beta":number(a[down].cov(m[down])/m[down].var()) if down.sum()>=10 and m[down].var()>0 else None,"annual_vol":number(a.std()*np.sqrt(252)),"down_observations":int(down.sum())}
    return out

def analyze(f,b):
    d=calculate(f)
    if d.empty:return {}
    v=family_votes(d);lev=levels(d);pat=patterns(d);r=risk(f,b)
    notes=[f'{v["positive"]}/{v["available"]} ölçülebilen gösterge ailesi pozitif; {v["negative"]} negatif.']
    if pat:notes.append("Tespit edilen geometriler: "+", ".join(pat)+".")
    if lev["support"]:notes.append(f'En yakın geçmiş destek kümesi {lev["support"][0]["price"]:.2f}.')
    if lev["resistance"]:notes.append(f'En yakın geçmiş direnç kümesi {lev["resistance"][0]["price"]:.2f}.')
    if r["60"]["beta"] is not None:notes.append(f'60 seans beta {r["60"]["beta"]:.2f}; bu geçmiş duyarlılık ölçüsüdür.')
    return {"as_of":str(d.index[-1]),"matrix":v,"levels":lev,"patterns":pat,"risk":r,"summary":notes,"method":"Rule-based descriptive summary; no LLM, probability, target or order. Does not affect XTONY ranking."}

def attach(db,core,rad):
    b=core.load(db,core.CFG["benchmark"])
    for item in rad.get("candidates",[]):
        try:item["diagnostics"]=analyze(core.load(db,item["symbol"]).tail(280),b)
        except Exception as e:item["diagnostics"]={"error":str(e)[:160]}
    return rad
