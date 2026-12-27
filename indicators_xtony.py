"""Daily technical indicators on split/dividend-adjusted OHLC, raw volume.
Causal calculations only; no centered windows or forward fills."""

GROUPS={
"Trend":["SMA 5","SMA 10","SMA 20","SMA 50","SMA 100","SMA 200","EMA 5","EMA 9","EMA 12","EMA 20","EMA 26","EMA 50","EMA 100","EMA 200","WMA 20","HMA 20","DEMA 20","TEMA 20","Supertrend 10/3","Parabolic SAR","ADX 14","+DI 14","-DI 14","Aroon Up 25","Aroon Down 25"],
"Momentum":["RSI 14","RSI 7","MACD","MACD Signal","MACD Hist","Stoch K","Stoch D","Stoch RSI","CCI 20","ROC 10","ROC 20","Momentum 10","Williams %R","TSI","MFI 14","Ultimate Osc","TRIX 15"],
"Volatilite":["ATR 14","ATR %","Bollinger Upper","Bollinger Mid","Bollinger Lower","Bollinger Width %","Bollinger %B","Keltner Upper","Keltner Mid","Keltner Lower","Donchian Upper","Donchian Lower","Historical Vol 20"],
"Hacim":["Volume","Volume SMA 20","RVOL 20","OBV","CMF 20","AD Line","Chaikin Osc","PVT","Rolling VWAP 20"],
"Seviyeler":["Pivot","R1","S1","R2","S2","Ichimoku Tenkan","Ichimoku Kijun","Ichimoku Span A (unshifted)","Ichimoku Span B (unshifted)","Fib 23.6","Fib 38.2","Fib 50","Fib 61.8","Fib 78.6"]}
OVERLAYS=set(GROUPS["Trend"][:20]+["Bollinger Upper","Bollinger Mid","Bollinger Lower","Keltner Upper","Keltner Mid","Keltner Lower","Donchian Upper","Donchian Lower","Rolling VWAP 20"]+GROUPS["Seviyeler"])
# ADX is dimensionless, not a price overlay.
OVERLAYS.discard("ADX 14")
def ema(x,n):return x.ewm(span=n,adjust=False,min_periods=n).mean()
def wild(x,n):return x.ewm(alpha=1/n,adjust=False,min_periods=n).mean()
def divide(a,b):
    import numpy as np
    return a/b.replace(0,np.nan)
def wma(x,n):
    import numpy as np
    w=np.arange(1,n+1,dtype=float)
    return x.rolling(n).apply(lambda a:np.dot(a,w)/w.sum(),raw=True)
def rsi(c,n):
    d=c.diff();g=wild(d.clip(lower=0),n);l=wild(-d.clip(upper=0),n)
    return (100-100/(1+divide(g,l))).mask((l==0)&(g>0),100).mask((l==0)&(g==0),50)
def supertrend(h,l,c,atr):
    import numpy as np
    import pandas as pd
    mid=(h+l)/2;u=(mid+3*atr).to_numpy(dtype=float,copy=True);v=(mid-3*atr).to_numpy(dtype=float,copy=True);cc=c.to_numpy(dtype=float,copy=True);out=np.full(len(c),np.nan);trend=1
    for i in range(len(c)):
        if not np.isfinite(u[i]):continue
        if i==0 or not np.isfinite(out[i-1]):out[i]=v[i];continue
        if u[i]>=u[i-1] and cc[i-1]<=u[i-1]:u[i]=u[i-1]
        if v[i]<=v[i-1] and cc[i-1]>=v[i-1]:v[i]=v[i-1]
        if trend==1 and cc[i]<v[i]:trend=-1
        elif trend==-1 and cc[i]>u[i]:trend=1
        out[i]=v[i] if trend==1 else u[i]
    return pd.Series(out,index=c.index)
def psar(h,l):
    import numpy as np
    import pandas as pd
    hh=h.to_numpy(dtype=float,copy=True);ll=l.to_numpy(dtype=float,copy=True);out=np.full(len(h),np.nan)
    if len(h)<2:return pd.Series(out,index=h.index)
    bull=hh[1]+ll[1]>=hh[0]+ll[0];ep=hh[0] if bull else ll[0];sar=ll[0] if bull else hh[0];af=.02
    for i in range(1,len(h)):
        sar+=af*(ep-sar)
        if bull:
            sar=min(sar,ll[i-1],ll[max(0,i-2)])
            if ll[i]<sar:bull=False;sar=ep;ep=ll[i];af=.02
            elif hh[i]>ep:ep=hh[i];af=min(.2,af+.02)
        else:
            sar=max(sar,hh[i-1],hh[max(0,i-2)])
            if hh[i]>sar:bull=True;sar=ep;ep=hh[i];af=.02
            elif ll[i]<ep:ep=ll[i];af=min(.2,af+.02)
        out[i]=sar
    return pd.Series(out,index=h.index)
def calculate(f):
    import numpy as np
    import pandas as pd
    f=f.copy().sort_index()
    factor=divide(f.adj_close,f.close);c=f.adj_close;h=f.high*factor;l=f.low*factor;o=f.open*factor;v=f.volume
    x={"Open":o,"High":h,"Low":l,"Close":c,"Volume":v}
    for n in (5,10,20,50,100,200):x[f"SMA {n}"]=c.rolling(n).mean()
    for n in (5,9,12,20,26,50,100,200):x[f"EMA {n}"]=ema(c,n)
    x["WMA 20"]=wma(c,20);x["HMA 20"]=wma(2*wma(c,10)-wma(c,20),4)
    e=ema(c,20);e2=ema(e,20);e3=ema(e2,20);x["DEMA 20"]=2*e-e2;x["TEMA 20"]=3*e-3*e2+e3
    prev=c.shift();tr=pd.concat([h-l,(h-prev).abs(),(l-prev).abs()],axis=1).max(axis=1);atr=wild(tr,14)
    x["ATR 14"]=atr;x["ATR %"]=100*divide(atr,c);x["Supertrend 10/3"]=supertrend(h,l,c,wild(tr,10));x["Parabolic SAR"]=psar(h,l)
    up=h.diff();dn=-l.diff();p=wild(up.where((up>dn)&(up>0),0),14);m=wild(dn.where((dn>up)&(dn>0),0),14)
    p=100*divide(p,atr);m=100*divide(m,atr);x["+DI 14"]=p;x["-DI 14"]=m;x["ADX 14"]=wild(100*divide((p-m).abs(),p+m),14)
    x["Aroon Up 25"]=h.rolling(26).apply(lambda a:100*np.argmax(a[::-1]==a.max())*-1/25+100,raw=True)
    x["Aroon Down 25"]=l.rolling(26).apply(lambda a:100-100*np.argmax(a[::-1]==a.min())/25,raw=True)
    x["RSI 14"]=rsi(c,14);x["RSI 7"]=rsi(c,7)
    mac=ema(c,12)-ema(c,26);x["MACD"]=mac;x["MACD Signal"]=ema(mac,9);x["MACD Hist"]=mac-x["MACD Signal"]
    hi=h.rolling(14).max();lo=l.rolling(14).min();k=100*divide(c-lo,hi-lo);x["Stoch K"]=k.rolling(3).mean();x["Stoch D"]=x["Stoch K"].rolling(3).mean();x["Williams %R"]=-100*divide(hi-c,hi-lo)
    r=x["RSI 14"];x["Stoch RSI"]=100*divide(r-r.rolling(14).min(),r.rolling(14).max()-r.rolling(14).min())
    tp=(h+l+c)/3;ma=tp.rolling(20).mean();mad=tp.rolling(20).apply(lambda a:np.mean(np.abs(a-a.mean())),raw=True);x["CCI 20"]=divide(tp-ma,.015*mad)
    for n in (10,20):x[f"ROC {n}"]=100*c.pct_change(n,fill_method=None)
    x["Momentum 10"]=c-c.shift(10);d=c.diff();x["TSI"]=100*divide(ema(ema(d,25),13),ema(ema(d.abs(),25),13))
    money=tp*v;pos=money.where(tp.diff()>0,0).rolling(14).sum();neg=money.where(tp.diff()<0,0).rolling(14).sum();x["MFI 14"]=(100-100/(1+divide(pos,neg))).mask((neg==0)&(pos>0),100).mask((neg==0)&(pos==0),50)
    bp=c-pd.concat([l,prev],axis=1).min(axis=1);uotr=pd.concat([h,prev],axis=1).max(axis=1)-pd.concat([l,prev],axis=1).min(axis=1)
    x["Ultimate Osc"]=100*sum(w*divide(bp.rolling(n).sum(),uotr.rolling(n).sum()) for n,w in [(7,4),(14,2),(28,1)])/7
    x["TRIX 15"]=100*ema(ema(ema(c,15),15),15).pct_change(fill_method=None)
    sd=c.rolling(20).std(ddof=0);mid=c.rolling(20).mean();x["Bollinger Mid"]=mid;x["Bollinger Upper"]=mid+2*sd;x["Bollinger Lower"]=mid-2*sd;x["Bollinger Width %"]=100*divide(4*sd,mid);x["Bollinger %B"]=divide(c-(mid-2*sd),4*sd)
    km=ema(c,20);ka=wild(tr,20);x["Keltner Mid"]=km;x["Keltner Upper"]=km+2*ka;x["Keltner Lower"]=km-2*ka
    x["Donchian Upper"]=h.rolling(20).max();x["Donchian Lower"]=l.rolling(20).min();x["Historical Vol 20"]=100*c.pct_change(fill_method=None).rolling(20).std()*np.sqrt(252)
    x["Volume SMA 20"]=v.rolling(20).mean();x["RVOL 20"]=divide(v,v.shift().rolling(20).mean());x["OBV"]=(np.sign(d).fillna(0)*v).cumsum()
    mf=divide(2*c-h-l,h-l).fillna(0)*v;ad=mf.cumsum();x["AD Line"]=ad;x["CMF 20"]=divide(mf.rolling(20).sum(),v.rolling(20).sum());x["Chaikin Osc"]=ema(ad,3)-ema(ad,10);x["PVT"]=(c.pct_change(fill_method=None).fillna(0)*v).cumsum()
    x["Rolling VWAP 20"]=divide((tp*v).rolling(20).sum(),v.rolling(20).sum())
    p=tp.shift();x["Pivot"]=p;x["R1"]=2*p-l.shift();x["S1"]=2*p-h.shift();x["R2"]=p+(h-l).shift();x["S2"]=p-(h-l).shift()
    t=(h.rolling(9).max()+l.rolling(9).min())/2;k=(h.rolling(26).max()+l.rolling(26).min())/2
    x["Ichimoku Tenkan"]=t;x["Ichimoku Kijun"]=k;x["Ichimoku Span A (unshifted)"]=(t+k)/2;x["Ichimoku Span B (unshifted)"]=(h.rolling(52).max()+l.rolling(52).min())/2
    top=h.rolling(60).max();bottom=l.rolling(60).min()
    for label,fraction in [("23.6",.236),("38.2",.382),("50",.5),("61.8",.618),("78.6",.786)]:x["Fib "+label]=top-(top-bottom)*fraction
    return pd.DataFrame(x,index=f.index).replace([np.inf,-np.inf],np.nan)
