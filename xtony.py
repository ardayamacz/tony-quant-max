"""XTONY daily resistance radar; research only, not an approved trading strategy."""
import json,math
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

RULES={"min_daily_return":0.0,"min_relative_20":0.0,"min_median_turnover_try":10000000,
       "min_down_sessions":10,"min_down_hit_rate":0.45,"lookback":60,"max_candidates":15,
       "max_abs_adjusted_move":0.25,"round_trip_cost_bps":20}
WEIGHTS={"daily_excess":.25,"relative_20":.25,"down_hit_rate":.25,"down_excess":.15,"volume_ratio":.10}

def measure(f,b,rules=RULES):
    n=rules["lookback"]+2
    if len(b)<n or len(f)<n or not f.index[-n:].equals(b.index[-n:]):return None,"history_or_alignment"
    f=f.tail(n);b=b.tail(n);c=f.adj_close;bc=b.adj_close
    r=c.pct_change();br=bc.pct_change()
    if not np.isfinite(r.iloc[1:]).all() or not np.isfinite(br.iloc[1:]).all():return None,"nonfinite"
    if (r.iloc[1:].abs()>rules["max_abs_adjusted_move"]).any():return None,"corporate_action_or_anomaly"
    # Prior 60 sessions only: today's move never boosts its own historical resilience.
    prior=r.iloc[1:-1];prior_b=br.iloc[1:-1];down=prior_b<0
    if int(down.sum())<rules["min_down_sessions"]:return None,"too_few_down_sessions"
    turnover=float((f.close*f.volume).iloc[-21:-1].median())
    baseline=float(f.volume.iloc[-21:-1].mean())
    if not math.isfinite(turnover) or not math.isfinite(baseline) or baseline<=0:return None,"invalid_liquidity"
    values={"daily_return":float(r.iloc[-1]),"daily_excess":float(r.iloc[-1]-br.iloc[-1]),
            "relative_20":float(c.iloc[-1]/c.iloc[-21]-bc.iloc[-1]/bc.iloc[-21]),
            "momentum_20":float(c.iloc[-1]/c.iloc[-21]-1),
            "down_hit_rate":float((prior[down]>0).mean()),"down_sessions":int(down.sum()),
            "down_excess":float((prior[down]-prior_b[down]).mean()),
            "median_turnover_try":turnover,"volume_ratio":float(f.volume.iloc[-1]/baseline),
            "close_try":float(f.close.iloc[-1]),"bars_available":len(f)}
    if not all(math.isfinite(v) for v in values.values()):return None,"nonfinite"
    if values["daily_return"]<=rules["min_daily_return"]:return None,"not_positive_today"
    if values["daily_excess"]<=0 or values["relative_20"]<=rules["min_relative_20"]:return None,"relative_strength"
    if turnover<rules["min_median_turnover_try"] or f.volume.iloc[-1]<=0:return None,"liquidity"
    if values["down_hit_rate"]<rules["min_down_hit_rate"] or values["down_excess"]<=0:return None,"downside_resilience"
    return values,None

def radar(db,core,report):
    q=report.get("quality",{});cfg=core.CFG
    out={"name":"XTONY","version":"1.0","generated_utc":report["generated_utc"],"session":q.get("benchmark_last_bar"),
         "market_return":None,"regime":"UNKNOWN","status":"NO_FRESH_DATA","requested":len(cfg["symbols"]),
         "fresh_equities":q.get("fresh_fetch_equities",0),"eligible_count":0,"candidates":[],"rules":RULES,
         "source":"Yahoo Finance via yfinance (unofficial)","limitations":["EOD research, not live quotes or buy signals","Fixed current universe snapshot; source not fully independently verified","Ranking is heuristic, not probability of gain","No approved strategy or actual orders"]}
    if not q.get("benchmark_fresh") or report["mode"]=="SYNTHETIC":return out
    b=core.load(db,cfg["benchmark"])
    if len(b)<RULES["lookback"]+2:return out
    m=float(b.adj_close.iloc[-1]/b.adj_close.iloc[-2]-1)
    if not math.isfinite(m):return out
    out.update(market_return=m,regime="DOWN" if m<0 else "UP" if m>0 else "FLAT",status="NO_QUALIFYING_CANDIDATES")
    ok={r["symbol"] for r in report["fetch_log"] if r["status"]=="ok"}
    bad={r["symbol"] for r in report.get("audit",{}).get("reference_check",{}).get("rows",[]) if not r["match"]}
    ref={r["symbol"] for r in report.get("audit",{}).get("reference_check",{}).get("rows",[]) if r["match"]}
    rows=[]
    for sym in cfg["symbols"]:
        if sym not in ok or sym in bad:continue
        f=core.load(db,sym)
        values,_=measure(f,b)
        if values is None:continue
        values.update(symbol=sym,reference_matched=sym in ref)
        # Small candidate-only close series, dates explicit.
        values["chart"]=[{"day":str(d),"close":float(v)} for d,v in f.close.tail(30).items()]
        rows.append(values)
    out["eligible_count"]=len(rows)
    if rows:
        frame=pd.DataFrame(rows)
        # Percentile ranking among passing candidates; absolute gates already applied.
        score=sum(frame[k].rank(pct=True,method="average")*w for k,w in WEIGHTS.items())*100
        for i,r in enumerate(rows):r["score"]=round(float(score.iloc[i]),2)
        rows.sort(key=lambda r:(-r["score"],-r["daily_excess"],r["symbol"]))
        selected=rows[:RULES["max_candidates"]]
        for item in selected:
            f=core.load(db,item["symbol"]).tail(280)
            item["ohlcv"]=[dict(day=str(d),**{k:float(row[k]) for k in ("open","high","low","close","adj_close","volume")}) for d,row in f.iterrows()]
            item["reasons"]=["Pozitif günlük getiri","Günlük ve 20 seans göreli güç","Geçmiş düşüş seanslarında dayanıklılık","Medyan işlem cirosu eşiği"]
        out.update(status="CANDIDATES",candidates=selected,version="2.0")
    return out

def update_history(db,core,rad,path):
    # Append a frozen first observed candidate basket per session; never rewrite selection.
    history=json.loads(path.read_text()) if path.exists() else {"name":"XTONY forward observation","baskets":[]}
    b=core.load(db,core.CFG["benchmark"])
    tz=ZoneInfo("Europe/Istanbul")
    for rec in history["baskets"]:
        if "observation" in rec:continue
        # If published after the signal date, only measure the first session after actual publication.
        publish_day=datetime.fromisoformat(rec["generated_utc"]).astimezone(tz).date().isoformat()
        later=b.index[b.index>max(publish_day,rec["session"])]
        if not len(later):continue
        day=str(later[0]);ok=True;rr=[]
        # Require the session to be complete and present for all names.
        for sym in rec["symbols"]:
            f=core.load(db,sym)
            if day not in f.index:ok=False;break
            row=f.loc[day];o=float(row.open);c=float(row.close)
            if not math.isfinite(o) or not math.isfinite(c) or o<=0 or c<=0 or float(row.volume)<=0:ok=False;break
            rr.append(c/o-1-RULES["round_trip_cost_bps"]/10000)
        if ok and rr:
            br=float(b.loc[day,"close"]/b.loc[day,"open"]-1)
            rec["observation"]={"day":day,"equal_weight_open_close_net_proxy":float(np.mean(rr)),"benchmark_open_close":br,"positive_fraction":float(np.mean(np.asarray(rr)>0)),"assumption":"Unverified hypothetical next-session open-close, 20 bps total; not executable fills"}
    if rad["status"]=="CANDIDATES" and not any(x["session"]==rad["session"] for x in history["baskets"]):
        history["baskets"].append({"session":rad["session"],"generated_utc":rad["generated_utc"],"regime":rad["regime"],"symbols":[r["symbol"] for r in rad["candidates"]]})
    history["limitations"]="Forward observation only, no trade orders, no validated performance index. Missing observations stay unresolved."
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(history,ensure_ascii=False,indent=2,allow_nan=False))
    return history

def markdown(rad):
    lines=["# XTONY | Günlük direnç radarı","",f"**Seans:** {rad['session']} · **Rapor:** {rad['generated_utc']} UTC",f"**Piyasa:** {rad['regime']} · **BIST 100:** "+(f"%{rad['market_return']*100:.2f}" if rad['market_return'] is not None else "N/A"),f"**Verisi alınan:** {rad['fresh_equities']}/{rad['requested']} · **Kriterleri geçen:** {rad['eligible_count']} · **Gösterilen:** {len(rad['candidates'])}","","Sadece teknik araştırma adayları. Canlı fiyat veya onaylı alım sinyali değildir. Veri kaynağı bağımsız olarak tam doğrulanmamıştır.",""]
    if not rad["candidates"]:lines+=["Bugün gösterilecek güvenilir aday yok. Eski liste güncelmiş gibi gösterilmez."]
    else:
        lines+=["| Hisse | XTONY puanı | Günlük | BIST farkı | 20g göreli | Düşüş günü pozitif oranı | Medyan ciro |","|---|---:|---:|---:|---:|---:|---:|"]
        for x in rad["candidates"]:
            lines.append(f"| {x['symbol'].removesuffix('.IS')} | {x['score']:.1f} | %{x['daily_return']*100:.2f} | {x['daily_excess']*100:+.2f} yp | {x['relative_20']*100:+.2f} yp | %{x['down_hit_rate']*100:.0f} | {x['median_turnover_try']/1e6:.1f} mn TL |")
    lines+=["","Kriterler: günlük pozitif getiri, günlük ve 20 seans göreli güç, 20 seans medyan ciro ≥10 mn TL, önceki 60 seansın en az 10 düşüş gününde gözlem, düşüş günlerinin en az %45'inde pozitif getiri ve ortalama pozitif göreli getiri. En fazla 15 aday. Puan, adaylar arasındaki göreli sıralamadır; başarı olasılığı değildir."]
    return "\n".join(lines)+"\n"
