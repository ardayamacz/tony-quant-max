"""XTONY daily resistance radar; research only, not an approved trading strategy."""
import math
from datetime import date
from market_rules import next_session
import numpy as np
import pandas as pd

RULES={"min_daily_return":0.0,"min_relative_20":0.0,"min_median_turnover_try":10000000,
       "min_down_sessions":10,"min_down_hit_rate":0.45,"lookback":60,"max_candidates":15,
       "max_abs_adjusted_move":0.25,"round_trip_cost_bps":20}
WEIGHTS={"daily_excess":.25,"relative_20":.25,"down_hit_rate":.25,"down_excess":.15,"volume_ratio":.10}

def measure(f,b,rules=RULES, *, trace=None):
    n=rules["lookback"]+2
    if len(b)<n or len(f)<n or not f.index[-n:].equals(b.index[-n:]):return None,"history_or_alignment"
    f=f.tail(n);b=b.tail(n);c=f.adj_close;bc=b.adj_close
    if not f.index.is_unique or not f.index.is_monotonic_increasing:
        return None,"history_or_alignment"
    if not (np.isfinite(c).all() and np.isfinite(bc).all() and (c>0).all() and (bc>0).all()):
        return None,"nonfinite"
    if not (np.isfinite(f.volume.tail(21)).all() and (f.volume.tail(21)>=0).all()
            and np.isfinite(f.close.tail(21)).all() and (f.close.tail(21)>0).all()):
        return None,"invalid_liquidity"
    r=c.pct_change(fill_method=None);br=bc.pct_change(fill_method=None)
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
    gates = [
        ("not_positive_today", values["daily_return"] <= rules["min_daily_return"]),
        ("daily_excess", values["daily_excess"] <= 0),
        ("relative_20", values["relative_20"] <= rules["min_relative_20"]),
        ("liquidity", turnover < rules["min_median_turnover_try"] or f.volume.iloc[-1] <= 0),
        ("down_hit_rate", values["down_hit_rate"] < rules["min_down_hit_rate"]),
        ("down_excess", values["down_excess"] <= 0),
    ]
    if trace is not None:
        trace["values"] = dict(values)
    failed = [key for key, fail in gates if fail]
    if failed:
        if trace is not None:
            trace.update(failed=failed)
            if len(failed) == 1 and failed[0] != "liquidity":
                trace.update(metrics={k:values[k] for k in ("daily_return", *WEIGHTS)})
        return None, {"daily_excess":"relative_strength", "relative_20":"relative_strength",
                      "down_hit_rate":"downside_resilience", "down_excess":"downside_resilience"}.get(failed[0],failed[0])
    return values,None


def rank_components(rows, weights=WEIGHTS):
    """Weighted rank contributions, computed before the display cap. Ties share the average rank."""
    frame = pd.DataFrame(rows)
    return pd.DataFrame({k: frame[k].rank(pct=True,method="average")*w
                         for k,w in weights.items()})

def radar(db,core,report, *, decisions=None):
    q=report.get("quality",{});cfg=core.CFG
    out={"name":"XTONY","version":"1.0","generated_utc":report["generated_utc"],"session":q.get("benchmark_last_bar"),
         "market_return":None,"regime":"UNKNOWN","status":"NO_FRESH_DATA","requested":len(cfg["symbols"]),
         "fresh_equities":q.get("fresh_fetch_equities",0),"eligible_count":0,"candidates":[],"rules":RULES,
         "source":"Yahoo Finance via yfinance (unofficial)","limitations":["EOD research, not live quotes or buy signals","Fixed current universe snapshot; source not fully independently verified","Ranking is heuristic, not probability of gain","No approved strategy or actual orders"]}
    if not q.get("benchmark_fresh") or report["mode"]=="SYNTHETIC":return out
    b=core.load(db,cfg["benchmark"])
    if (len(b)<RULES["lookback"]+2 or str(b.index[-1]) != str(out["session"])
            or not b.index.is_unique or not b.index.is_monotonic_increasing
            or not np.isfinite(b.adj_close.tail(62)).all() or (b.adj_close.tail(62)<=0).any()):
        return out
    window = b.index[-(RULES["lookback"]+2):]
    missing = [next_session(date.fromisoformat(str(a))) for a,z in zip(window,window[1:])
               if str(a)>="2025-01-01" and next_session(date.fromisoformat(str(a))) < str(z)]
    if missing:
        out["status"]="INCOMPLETE_BENCHMARK"
        out["missing_sessions"]=missing
        return out
    m=float(b.adj_close.iloc[-1]/b.adj_close.iloc[-2]-1)
    if not math.isfinite(m):return out
    out.update(market_return=m,regime="DOWN" if m<0 else "UP" if m>0 else "FLAT",status="NO_QUALIFYING_CANDIDATES")
    ok={r["symbol"] for r in report["fetch_log"] if r["status"]=="ok"}
    bad={r["symbol"] for r in report.get("audit",{}).get("reference_check",{}).get("rows",[]) if not r["match"]}
    ref={r["symbol"] for r in report.get("audit",{}).get("reference_check",{}).get("rows",[]) if r["match"]}
    rows=[]
    audit = {"weights":dict(WEIGHTS), "rejected":{}, "single_gate":[], "below_cap":[]}
    out["selection_audit"] = audit
    for sym in dict.fromkeys(cfg["symbols"]):
        info = {}
        if sym not in ok or sym in bad:
            reason = "reference_mismatch" if sym in bad else "not_fresh"
            values = None
        else:
            f=core.load(db,sym)
            values,reason=measure(f,b,trace=info)
        if decisions is not None:
            decisions[sym] = dict(features=info.get("values", {}), failed=info.get("failed", [reason] if reason else []))
        if values is None:
            reason = info.get("failed", [reason])[0]
            audit["rejected"][reason] = audit["rejected"].get(reason,0)+1
            if "metrics" in info:
                audit["single_gate"].append(dict(symbol=sym, gate=reason, **info["metrics"]))
            continue
        values.update(symbol=sym,reference_matched=sym in ref)
        # Small candidate-only close series, dates explicit.
        values["chart"]=[{"day":str(d),"close":float(v)} for d,v in f.close.tail(30).items()]
        rows.append(values)
    out["eligible_count"]=len(rows)
    if rows:
        points = rank_components(rows)
        score = sum(points[k] for k in WEIGHTS)*100
        for i,r in enumerate(rows):
            r["score_points"] = {key:round(float(v)*100,6) for key,v in points.iloc[i].items()}
            # Retain the original floating point expression for archived tie compatibility.
            r["score"] = round(float(score.iloc[i]), 2)
        rows.sort(key=lambda r:(-r["score"],-r["daily_excess"],r["symbol"]))
        if decisions is not None:
            for rank, item in enumerate(rows, 1):
                decisions[item["symbol"]].update(rank=rank, score=item["score"], points=item["score_points"])
        selected=rows[:RULES["max_candidates"]]
        audit["below_cap"] = [{k:r[k] for k in ("symbol","score")} for r in rows[len(selected):]]
        for item in selected:
            f=core.load(db,item["symbol"]).tail(280)
            item["ohlcv"]=[dict(day=str(d),**{k:float(row[k]) for k in ("open","high","low","close","adj_close","volume")}) for d,row in f.iterrows()]
            item["reasons"]=["Pozitif günlük getiri","Günlük ve 20 seans göreli güç","Geçmiş düşüş seanslarında dayanıklılık","Medyan işlem cirosu eşiği"]
        out.update(status="CANDIDATES",candidates=selected,version="2.0")
    return out

def update_history(db,core,rad,path):
    """Legacy API delegates to the same date, cost and fill checks as the terminal."""
    from performance_xtony import update
    return update(db,core,rad,path)

def markdown(rad):
    lines=["# XTONY | Günlük direnç radarı","",f"**Seans:** {rad['session']} · **Rapor:** {rad['generated_utc']} UTC",f"**Piyasa:** {rad['regime']} · **BIST 100:** "+(f"%{rad['market_return']*100:.2f}" if rad['market_return'] is not None else "N/A"),f"**Verisi alınan:** {rad['fresh_equities']}/{rad['requested']} · **Kriterleri geçen:** {rad['eligible_count']} · **Gösterilen:** {len(rad['candidates'])}","","Sadece teknik araştırma adayları. Canlı fiyat veya onaylı alım sinyali değildir. Veri kaynağı bağımsız olarak tam doğrulanmamıştır.",""]
    if not rad["candidates"]:lines+=["Bugün gösterilecek güvenilir aday yok. Eski liste güncelmiş gibi gösterilmez."]
    else:
        lines+=["| Hisse | XTONY puanı | Günlük | BIST farkı | 20g göreli | Düşüş günü pozitif oranı | Medyan ciro |","|---|---:|---:|---:|---:|---:|---:|"]
        for x in rad["candidates"]:
            lines.append(f"| {x['symbol'].removesuffix('.IS')} | {x['score']:.1f} | %{x['daily_return']*100:.2f} | {x['daily_excess']*100:+.2f} yp | {x['relative_20']*100:+.2f} yp | %{x['down_hit_rate']*100:.0f} | {x['median_turnover_try']/1e6:.1f} mn TL |")
    lines+=["","Kriterler: günlük pozitif getiri, günlük ve 20 seans göreli güç, 20 seans medyan ciro ≥10 mn TL, önceki 60 seansın en az 10 düşüş gününde gözlem, düşüş günlerinin en az %45'inde pozitif getiri ve ortalama pozitif göreli getiri. En fazla 15 aday. Puan, adaylar arasındaki göreli sıralamadır; başarı olasılığı değildir."]
    return "\n".join(lines)+"\n"
