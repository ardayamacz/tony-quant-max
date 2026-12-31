"""Price-only simulation. Buy and sell fractions of a normalized position, never broker orders."""
from datetime import date
from decimal import Decimal
from math import fsum, isfinite, prod

from feedback_store import digest
from market_rules import trading_end

WEIGHTS=(36,28,20,11,5)
OPEN=9*60+55
DOWN=(-100,-200)
UP=(200,450,650)
POLICY=dict(version=1,weights=list(WEIGHTS),minutes="09:55 Europe/Istanbul",
            down=list(DOWN),up=list(UP),thirds=3,commission=0,slip_bps=10,
            tie="open first, then unresolved stops first",overnight=False,
            reset="2027-01-04",notional=100000,mode="PRICE_PROXY")


def clock(m):
    return f"{m//60:02d}:{m%60:02d}"


def dec(value):
    return Decimal(str(value))


def minute_proof(day,bars,official):
    """Store the first bar and every new extreme. Only these bars can touch a new fixed level."""
    end=trading_end(date.fromisoformat(day))
    if not end or not bars or bars[0][0]!=OPEN:
        raise ValueError("MISSING_0955")
    if not official or not (official.get("av",0)>0 and official.get("ao",0)>0
                            and official.get("c",0)>0 and official.get("h",0)>=official.get("l",0)>0):
        raise ValueError("MISSING_AUCTION")
    if (official.get("suspended") or not official["l"]<=official["ao"]<=official["h"]
            or not official["l"]<=official["c"]<=official["h"]):
        raise ValueError("BAD_SESSION")
    extrema=[]
    prev=None
    high=0
    low=float("inf")
    count=0
    gap=0
    for row in bars:
        t,o,h,l,c,_=row
        if (type(t) is not int or t<OPEN or t>end+10 or (prev is not None and t<=prev)
                or not all(isfinite(v) for v in (o,h,l,c)) or not 0<l<=min(o,c)<=max(o,c)<=h):
            raise ValueError("BAD_MINUTE")
        # A zero-volume end marker is the closing valuation, not a timed fill.
        if t>=end and row[5]==0 and o==h==l==c==official["c"]:
            continue
        if prev is not None and t<end:
            gap=max(gap,t-max(prev,599)-1)
        if h>high or l<low:
            extrema.append([t,o,h,l,c])
        prev=t
        high=max(h,high)
        low=min(l,low)
        count+=1
    if bars[0][1]!=official["ao"] or official["ao"]!=official.get("o"):
        raise ValueError("OPEN_CONFLICT")
    # Yahoo omits no-trade minutes and often stops before the closing auction.
    # Neither fill gaps nor create intraday touches from daily OHLC.
    if (max(high,official["c"])!=official["h"] or min(low,official["c"])!=official["l"]
            or (high>low and (count<2 or prev<end-15))):
        raise ValueError("INCOMPLETE_PATH")
    return dict(extrema=extrema,count=count,last=prev,max_gap=gap,sha256=digest(bars))


def position(proof,entry,close):
    """Quantities in thirds. A level fires once, irrespective of later price recrossings."""
    p=dec(entry)
    if p<=0 or dec(close)<=0:
        raise ValueError("BAD_PRICE")
    targets={b:p*(10000+b)/10000 for b in DOWN+UP}
    left=3
    sold=Decimal(0)
    trades=[]
    fired=set()
    ties=[]
    for stamp,op,hi,lo,_ in proof["extrema"]:
        if not left:
            break
        o,h,l=map(dec,(op,hi,lo))
        known=[k for k in DOWN if k not in fired and o<=targets[k]]
        known.extend(k for k in UP if k not in fired and o>=targets[k])
        lower=[k for k in DOWN if k not in fired and k not in known and l<=targets[k]]
        upper=[k for k in UP if k not in fired and k not in known and h>=targets[k]]
        # The open has known precedence. Only still-ambiguous high/low sequences
        # require the conservative convention.
        for phase,levels in (("open",known),("inside",lower+upper)):
            if not left:
                break
            if phase=="inside" and lower and upper:
                ties.append(clock(stamp))
            for b in levels:
                if not left:
                    break
                units=min(left,2 if b==-200 else 1)
                # A gap through a stop cannot sell at the earlier, better price.
                price=min(o,targets[b]) if b<0 and phase=="open" else targets[b]
                left-=units
                fired.add(b)
                sold+=price*units
                trades.append(dict(at=clock(stamp),bp=b,thirds=units,price=float(price),
                                   gap=price!=targets[b],opening_print=phase=="open"))
    if left<0 or sum(t["thirds"] for t in trades)+left!=3:
        raise ValueError("OVERSELL")
    marked=left*dec(close)
    basis=3*p
    realized=(sold-(3-left)*p)/basis
    mark=(marked-left*p)/basis
    # Debit entry slippage, and exit slippage only on actually sold fractions.
    # Unsold shares are marked at the official close, without a fictitious sale.
    net={f"net{b}":float((sold*(10000-b)+marked*10000)/(basis*(10000+b))-1)
         for b in (5,10,15)}
    return dict(entry=entry,close=close,events=trades,ties=ties,remaining=left,
                realized=float(realized),mark=float(mark),gross=float(realized+mark),**net)


def restrictions(bar,weight,out):
    flags=[]
    if bar.get("gross"):
        flags.append("GROSS")
    if bar.get("method")=="TF" or bar["l"]==bar["h"]:
        flags.append("SINGLE_PRICE")
    # An indicative fixed 100k capacity check, separate from the normalized return.
    lots=int(dec(POLICY["notional"])*weight/100/dec(out["entry"]))
    if lots<1 or bar.get("av",0)<lots:
        flags.append("OPEN_CAPACITY")
    if out["remaining"] and (bar.get("cc")!=bar["c"] or not bar.get("bid")):
        flags.append("EXIT_UNVERIFIED")
    if out["remaining"] and bar.get("cv",0)*3<lots*out["remaining"]:
        flags.append("CLOSE_CAPACITY")
    return flags


FIELDS=("realized","mark","gross","net5","net10","net15")


def summarize(rows):
    if any(r.get("error") for r in rows):
        return None
    # Python 3.11 and 3.12 use different float summation in built-in sum.
    # Keep the full precision and the exact archived totals on either runtime.
    return {k:fsum(r["weight"]*r[k]/100 for r in rows) for k in FIELDS}


def basket(day,choice,quotes,market):
    if len(choice["symbols"])>5 or len(set(choice["symbols"]))!=len(choice["symbols"]):
        raise ValueError("bad ranks")
    if market["day"]!=day:
        raise ValueError("wrong bulletin")
    rows=[]
    for i,s in enumerate(choice["symbols"]):
        b=market["bars"].get(s)
        row=dict(rank=i+1,symbol=s,weight=WEIGHTS[i])
        try:
            proof=minute_proof(day,quotes.get(s),b)
            out=position(proof,b["ao"],b["c"])
            row.update(out,proof=proof,flags=restrictions(b,WEIGHTS[i],out))
        except (ValueError,TypeError,KeyError) as e:
            row.update(error=str(e),entry=(b or {}).get("ao"))
        rows.append(row)
    return dict(day=day,decision=choice,market=digest(market),rows=rows,total=summarize(rows),
                cash=100-sum(r["weight"] for r in rows))


def compound(series):
    if not series or any(v is None for v in series):
        return None
    return prod(1+x for x in series)-1
