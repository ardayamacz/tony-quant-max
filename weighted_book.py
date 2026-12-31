"""Append-only simulation, once after close. No changes to signals or the old paper book."""
from datetime import date, datetime, timedelta
from pathlib import Path
import json
import sys

import bist_daily
import daily_score
from daily_measures import validate as validate_measures
from feedback_store import digest, freeze, instant, read
from market_rules import TZ, completed_session, is_calendar_verified, prior_session, trading_end
from minute_batch import BEGIN, CUT, RESET, ROOT, batch, legacy
from weighted_sim import POLICY, WEIGHTS, basket, compound, position, restrictions, summarize

HOME="weighted_v1"
REPORT="weighted-report.md"
LATE="2026-12-29"
HISTORY_SHA="0f76cf895d7542beb9e215603e28f2822bc47c1b3db6f55ae528b3bd35e2b64e"


def filename(root,day):
    return root/HOME/f"session-{day}.json.gz"


# The final December batch was collected at 18:46 TSİ after BIST published
# the official bulletin. Use its own evidence, never change the forward clock.
YEAR_END_THB="22cbd816389d522c6cf193648c290386172244e0140fbd9a13457eba1da779a0"


def settled(day,stamp):
    t=instant(stamp).astimezone(TZ)
    return (completed_session(t)>=day or
            (day==CUT==t.date().isoformat() and t.hour*60+t.minute>=trading_end(t.date())+45))


def market(root,day):
    file=root/"feedback_v1"/f"market-{day}.json.gz"
    if day==CUT:
        file=root/HOME/f"bulletin-{CUT}.json.gz"
    if not file.exists() and day<CUT:
        file=root/"technical_v1"/file.name
    x=read(file)
    if (x["day"]!=day or x["url"]!=bist_daily.source(day)
            or not settled(day,x["seen"]) or (day==CUT and x["digest"]!=YEAR_END_THB)):
        raise ValueError("wrong BIST bulletin")
    return x


def prior_five(root,day):
    prev=prior_session(date.fromisoformat(day))
    b=read(root/"technical_v1"/f"picks-{prev}.json.gz")
    when=instant(b["recorded"]).astimezone(TZ)
    if (b["day"]!=prev or b["target"]!=day or prev!=when.date().isoformat()
            or completed_session(when)!=prev or b.get("missing") or len(b["picks"])>5):
        raise ValueError("late or incomplete selection")
    daily_score.verify(b,daily_score.priority)
    validate_measures(b["measures"],prev,day,when)
    return dict(signal=prev,recorded=b["recorded"],symbols=b["picks"],source="BIRLESIK-1",sha256=digest(b))


def replay_only(root):
    """This basket was reconstructed after the open. Never include it in any return chain."""
    x=read(root/"replay_v1"/"2026-12-28.json.gz")
    if (x["origin"]!="RETROSPECTIVE_REPLAY" or x["forward"] or x["target"]!=LATE
            or x["session"]!="2026-12-28"):
        raise ValueError("unexpected replay")
    return dict(signal=x["session"],recorded=x["generated_utc"],
                symbols=[r["symbol"] for r in x["candidates"][:5]],source="LATE_REPLAY",sha256=digest(x))


def prior_returns(root):
    ledger=json.loads((root/"paper_experimental.json").read_text())
    old={}
    for s in ledger["sessions"]:
        if s["day"] in old or abs(s["equity"]/s["starting_cash"]-1-s["net_return"])>1e-8:
            raise ValueError("unreconciled paper book")
        old[s["day"]]=dict(net=s["net_return"],source=digest(s))
    return old


def save(root,day,selection,minutes,bulletin,old,source_time):
    x=basket(day,selection,minutes,bulletin)
    x.update(rule=POLICY,observed=source_time,old=old.get(day) if day!=LATE else None,
             series="REPLAY_ONLY" if day==LATE else "REVISION" if day<RESET else "NEW",
             vendor="Yahoo Finance 1m / BIST THB")
    freeze(filename(root,day),x)
    return x


def checked(root,day):
    x=read(filename(root,day))
    if (x["day"]!=day or x["rule"]!=POLICY or not settled(day,x["observed"])
            or x["series"]!=("REPLAY_ONLY" if day==LATE else "REVISION" if day<RESET else "NEW")):
        raise ValueError("wrong day, series or rule")
    choice=x["decision"]
    names=choice["symbols"]
    if (len(names)>5 or len(set(names))!=len(names) or names!=[v["symbol"] for v in x["rows"]]
            or x["cash"]!=100-sum(WEIGHTS[:len(names)]) or summarize(x["rows"])!=x["total"]
            or choice["signal"]!=prior_session(date.fromisoformat(day))
            or (day==LATE)!=(choice["source"]=="LATE_REPLAY")):
        raise ValueError("rank or portfolio mismatch")
    return x


def verify_day(root,day,choice=None):
    x=checked(root,day)
    if choice is None:
        choice=prior_five(root,day) if day>=CUT else replay_only(root) if day==LATE else legacy(root)[day]
    if choice!=x["decision"]:
        raise ValueError("decision source mismatch")
    m=market(root,day)
    if digest(m)!=x["market"]:
        raise ValueError("bulletin changed")
    for i,r in enumerate(x["rows"]):
        if (r["rank"],r["weight"])!=(i+1,WEIGHTS[i]):
            raise ValueError("weight drift")
        if r.get("error"):
            continue
        b=m["bars"][r["symbol"]]
        out=position(r["proof"],b["ao"],b["c"])
        if (r["flags"]!=restrictions(b,r["weight"],out)
                or any(r[k]!=v for k,v in out.items())):
            raise ValueError("unreconciled exits")
    return x


def historical(root,file,stamp):
    payload=read(file)
    if digest(payload)!=HISTORY_SHA or payload["picks"]!=legacy(root):
        raise ValueError("unrecognized batch")
    old=prior_returns(root)
    for day,selection in sorted(payload["picks"].items()):
        if day>=CUT or day==LATE or day>completed_session(instant(stamp)):
            raise ValueError("invalid backfill")
        save(root,day,selection,payload["bars"][day],market(root,day),old,stamp)
        verify_day(root,day,selection)


def close(root,now,fetch=batch):
    now=now.astimezone(TZ)
    day=now.date().isoformat()
    if (day<RESET or not is_calendar_verified(now.date()) or completed_session(now)!=day
            or not trading_end(now.date()) or filename(root,day).exists()):
        return False
    # All local proofs must be available before the one daily request.
    choice=prior_five(root,day)
    m=market(root,day)
    if instant(m["seen"])>now:
        raise ValueError("market not yet known")
    old=prior_returns(root)
    plan={day:choice["symbols"]}
    quotes=fetch(plan,through=day) if plan[day] else {day:{}}
    stamp=now.isoformat()
    save(root,day,choice,quotes[day],m,old,stamp)
    verify_day(root,day,choice)
    return True


def records(root,through):
    files=sorted((root/HOME).glob("session-*.json.gz"))
    return [checked(root,p.name[8:18]) for p in files if p.name[8:18]<=through]


def totals(items):
    paired=[x for x in items if x["series"]!="REPLAY_ONLY" and x["old"] and x["total"] is not None]
    old=compound([x["old"]["net"] for x in paired])
    new=compound([x["total"]["net10"] for x in paired])
    normal=[x for x in items if x["series"]!="REPLAY_ONLY" and x["total"] is not None]
    return dict(days=len(normal),common=len(paired),old=old,new=new,
                delta=new-old if paired else None,
                gross=compound([x["total"]["gross"] for x in normal]),
                net=compound([x["total"]["net10"] for x in normal]))


def dates(start,end):
    d=date.fromisoformat(start)
    while d.isoformat()<=end:
        if trading_end(d):
            yield d.isoformat()
        d+=timedelta(days=1)


if __name__=="__main__":
    from weighted_display import publish
    cmd=sys.argv[1]
    if cmd=="close":
        if close(ROOT,datetime.now(TZ)):
            publish(ROOT)
        else:
            print("Weighted simulation skipped outside the closing window or already recorded")
    elif cmd=="verify":
        rows=records(ROOT,"9999-12-31")
        # Read-only verification of the stored books uses no external price request.
        print("Weighted daily snapshots",len(rows),digest([digest(x) for x in rows]))
    else:
        raise SystemExit("close | verify")
