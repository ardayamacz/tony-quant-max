"""TONY v2: reproducible exploratory research, never a live trading system."""
import argparse, hashlib, json, sqlite3, math, time
from pathlib import Path
from datetime import datetime, timezone, date, timedelta
import numpy as np
import pandas as pd
import statsmodels.api as sm
from market_rules import completed_session,calendar_status,fresh_symbols,TZ
from scipy.stats import norm
ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'config.json').read_text())

def utc(): return datetime.now(timezone.utc).isoformat()
def digest(x): return hashlib.sha256(x.encode()).hexdigest()
def connect(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(path)
    db.executescript('''CREATE TABLE IF NOT EXISTS bars(symbol TEXT, day TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, adj_close REAL, source TEXT, fetched TEXT, PRIMARY KEY(symbol,day));
    CREATE TABLE IF NOT EXISTS trials(id TEXT PRIMARY KEY, created TEXT, record TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS fetch_log(created TEXT, symbol TEXT, status TEXT, detail TEXT);''')
    return db

def normalize(df):
    f=df.rename(columns={'Open':'open','High':'high','Low':'low','Close':'close','Volume':'volume','Adj Close':'adj_close'}).copy()
    cols=['open','high','low','close','volume','adj_close']
    if not set(cols).issubset(f.columns): raise ValueError('OHLCV / adjusted close missing')
    f=f[cols].apply(pd.to_numeric,errors='coerce').dropna(); f.index=pd.to_datetime(f.index).strftime('%Y-%m-%d'); f=f[~f.index.duplicated(keep='last')].sort_index()
    good=(f[['open','high','low','close','adj_close']]>0).all(axis=1)&(f.volume>=0)&(f.high>=f[['open','close','low']].max(axis=1))&(f.low<=f[['open','close','high']].min(axis=1))
    return f.loc[good & np.isfinite(f).all(axis=1)]

def store(db,sym,f,source):
    fetched=utc()
    db.executemany('''INSERT INTO bars VALUES (?,?,?,?,?,?,?,?,?,?)
       ON CONFLICT(symbol,day) DO UPDATE SET open=excluded.open,high=excluded.high,
       low=excluded.low,close=excluded.close,volume=excluded.volume,adj_close=excluded.adj_close,
       source=excluded.source,fetched=excluded.fetched
       WHERE (bars.open,bars.high,bars.low,bars.close,bars.volume,bars.adj_close,bars.source)
          IS NOT (excluded.open,excluded.high,excluded.low,excluded.close,excluded.volume,excluded.adj_close,excluded.source)''',[(sym,d,*map(float,r),source,fetched) for d,r in zip(f.index,f.itertuples(index=False,name=None))]);db.commit()

def reuse_prices(conn,sym,expected,since):
    """Only use the BIST 100 rows from a verified fresh fetch in this job."""
    if conn is None:return None
    row=conn.execute("SELECT status,detail FROM fetch_log WHERE symbol=? AND created>=? ORDER BY rowid DESC LIMIT 1",(sym,since)).fetchone()
    if not row or row[0]!="ok" or not row[1] or "1h " in row[1] or not row[1].endswith("last "+expected):return None
    frame=load(conn,sym).loc[CFG["start"]:expected]
    if frame.empty or frame.index[-1]!=expected or not frame.source.str.startswith("Yahoo Finance").all():return None
    return frame[["open","high","low","close","volume","adj_close"]]

def hourly_diagnostic(ticker, expected, end):
    """Hourly quotes are not closing-auction or adjusted-price evidence."""
    h = ticker.history(start=expected, end=end, interval="1h",
                       auto_adjust=False, actions=False, timeout=5)
    if h.empty or not isinstance(h.index, pd.DatetimeIndex) or h.index.tz is None:
        return "unavailable"
    idx = h.index.tz_convert(TZ)
    day = h.loc[idx.strftime("%Y-%m-%d") == expected].sort_index()
    day = day.dropna(subset=["Open", "High", "Low", "Close"])
    if day.empty or not day.index.is_unique:
        return "unavailable"
    return f"{len(day)} bars, end quote {day['Close'].iloc[-1]:.4f}"


def daily_retry(ticker, f, expected, end):
    """Only append an actual daily quote on the same adjusted series."""
    from market_rules import prior_session
    prior = prior_session(date.fromisoformat(expected))
    if f.empty or f.index[-1] != prior:
        return f
    raw = ticker.history(start=prior, end=end, interval="1d",
                         auto_adjust=False, actions=False, timeout=6)
    if len(raw) != 2 or not raw.index.is_unique:
        return f
    short = normalize(raw)
    if list(short.index) != [prior, expected]:
        return f
    if not all(math.isclose(f.at[prior, key], short.at[prior, key], rel_tol=1e-5, abs_tol=0.0005)
               for key in ("open", "high", "low", "close", "adj_close")):
        return f
    return pd.concat([f, short.loc[[expected]]])


def ingest(db,expected,cache=None,since=None):
    import yfinance as yf
    end=(date.fromisoformat(expected)+timedelta(days=1)).isoformat()
    successful=0
    started=time.monotonic()
    diagnostics=retries=0
    for sym in [CFG['benchmark']]+CFG['symbols']:
        if time.monotonic()-started>CFG.get('max_ingest_seconds',240):
            db.execute('INSERT INTO fetch_log VALUES (?,?,?,?)',(utc(),sym,'skipped','Time budget exceeded'));db.commit();continue
        try:
            f=reuse_prices(cache,sym,expected,since)
            tag="cache " if f is not None else ""
            if f is None:
                ticker=yf.Ticker(sym)
                f=normalize(ticker.history(start=CFG['start'],end=end,auto_adjust=False,actions=False,timeout=15)).loc[:expected]
                if not f.empty and f.index[-1] < expected and retries < 10:
                    try:
                        retries+=1
                        f=daily_retry(ticker,f,expected,end)
                        if f.index[-1] == expected:
                            tag="retry 1d "
                        elif diagnostics < 3:
                            # A diagnostic sample cannot become a session or enter the cache.
                            diagnostics+=1
                            tag="1h diagnostic only ("+hourly_diagnostic(ticker,expected,end)+") "
                    except Exception as exc:
                        tag=f"daily gap ({type(exc).__name__}) "
            if f.empty:
                raise ValueError("empty data")
            store(db,sym,f,"Yahoo Finance via yfinance (unofficial)")
            successful+=1
            status,detail="ok",f"{tag}{len(f)} bars; last {f.index[-1]}"
        except Exception as e:
            status,detail="error",str(e)[:500]
        db.execute("INSERT INTO fetch_log VALUES (?,?,?,?)",(utc(),sym,status,detail))
        db.commit()
        print(sym,status,detail)
    return successful


def demo(db):
    rng=np.random.default_rng(CFG['seed']); days=pd.bdate_range('2018-01-01','2025-12-31'); common=rng.normal(.0003,.012,len(days))
    for j,sym in enumerate(CFG['symbols'][:5]+[CFG['benchmark']]):
        c=100*np.exp(np.cumsum(common+rng.normal(0,.009,len(days)))); o=c*np.exp(rng.normal(0,.003,len(days))); v=rng.integers(10000,1000000,len(days));f=pd.DataFrame({'open':o,'high':np.maximum(o,c)*1.006,'low':np.minimum(o,c)*.994,'close':c,'volume':v,'adj_close':c},index=days.strftime('%Y-%m-%d'));store(db,sym,f,'SYNTHETIC DEMO - NOT MARKET DATA')

def load(db,sym,cutoff=None):
    query='SELECT day,open,high,low,close,volume,adj_close,source FROM bars WHERE symbol=?';args=[sym]
    if cutoff: query+=' AND day<?';args.append(cutoff)
    f=pd.read_sql_query(query+' ORDER BY day',db,params=args,index_col='day'); return f

def metrics(r):
    r=pd.Series(r).dropna();n=len(r)
    if not n:return {}
    eq=(1+r).cumprod();draw=eq/eq.cummax().clip(lower=1)-1;sd=r.std();down=np.sqrt(np.mean(np.minimum(r,0)**2));loss=-r[r<0].sum()
    return {'bars':n,'net_return':float(eq.iloc[-1]-1),'cagr':float(eq.iloc[-1]**(252/n)-1),'max_drawdown':float(draw.min()),'sharpe_zero_rf':float(r.mean()/sd*np.sqrt(252)) if sd>0 else None,'sortino_zero_rf':float(r.mean()/down*np.sqrt(252)) if down>0 else None,'daily_profit_factor_proxy':float(r[r>0].sum()/loss) if loss>0 else None}

def signal(f):
    c=f.adj_close; return ((c>c.rolling(100).mean())&(c>c.shift(1).rolling(20).max())).astype(int)

def backtest(f,b,cost_bps):
    # Adjusted open-to-open total-return proxy; actual exchange fill not verified.
    ao=f.open*f.adj_close/f.close; bo=b.open*b.adj_close/b.close
    s=signal(f); position=s.shift(1).fillna(0); change=position.diff().abs().fillna(position.abs());ret=ao.shift(-1)/ao-1; bench=bo.shift(-1)/bo-1
    x=pd.concat({'strategy':position*ret-change*cost_bps/10000,'benchmark':bench,'position':position,'change':change},axis=1).dropna()
    return x

def hac_t(x):
    x=np.asarray(x,dtype=float)
    if len(x)<30 or np.std(x)<1e-12:return None
    z=sm.OLS(x,np.ones((len(x),1))).fit(cov_type='HAC',cov_kwds={'maxlags':5});return float(z.tvalues[0])

def effective_n(x):
    x=pd.Series(x);n=len(x); ac=[x.autocorr(i) for i in range(1,min(21,n))];den=max(1,1+2*sum(v for v in ac if pd.notna(v) and v>0));return n/den

def bootstrap_p(x,reps=1000,seed=42):
    # Centered circular block bootstrap of one prespecified series, not full max-stat selection.
    x=np.asarray(x,dtype=float); n=len(x)
    if n<30 or np.std(x)<1e-12:return None
    obs=x.mean(); y=x-obs; rng=np.random.default_rng(seed); count=0; block=10
    for _ in range(reps):
        starts=rng.integers(0,n,size=math.ceil(n/block)); idx=(starts[:,None]+np.arange(block))%n; count+=y[idx.ravel()[:n]].mean()>=obs
    return float((1+count)/(1+reps))

def scan(db):
    from adjusted_inputs import aligned
    from sade_series import rsi as wilder, MIN_BARS
    rows=[]; b=load(db,CFG['benchmark']);
    for sym in CFG['symbols']:
        f=load(db,sym)
        if len(f)<101 or b.empty or b.index[-1]!=f.index[-1]:continue
        if len(b)<21 or not f.index[-21:].equals(b.index[-21:]):continue
        c=f.adj_close; bench=b.adj_close.reindex(c.index)
        adjusted = aligned(f, f.index[-1]).adj_close
        adjusted = adjusted.where((adjusted > 0) & np.isfinite(adjusted))
        rsi = wilder(adjusted,14).where(adjusted.rolling(MIN_BARS).count() == MIN_BARS)
        rows.append({'symbol':sym,'last_bar':f.index[-1],'source':f.source.iloc[-1],'momentum_20':float(c.iloc[-1]/c.iloc[-21]-1),'relative_20':float(c.iloc[-1]/c.iloc[-21]-bench.iloc[-1]/bench.iloc[-21]) if pd.notna(bench.iloc[-21]) else None,'volume_ratio':float(f.volume.iloc[-1]/f.volume.shift(1).rolling(20).mean().iloc[-1]) if f.volume.shift(1).rolling(20).mean().iloc[-1]>0 else None,'rsi14':float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else None,'volatility_20':float(c.pct_change().tail(20).std()*np.sqrt(252)),'above_ma100':bool(c.iloc[-1]>c.rolling(100).mean().iloc[-1])})
    return sorted(rows,key=lambda x:x['momentum_20'],reverse=True)

def legacy_research(db):
    cutoff=CFG['holdout_start']; b=load(db,CFG['benchmark'],cutoff);result=[]
    if b.empty:return result
    family='breakout20_ma100_v1'; old=db.execute('SELECT record FROM trials').fetchall(); known={json.loads(x[0])['id'] for x in old}; N=len(known)+len(CFG['symbols'])
    for sym in CFG['symbols']:
        f=load(db,sym,cutoff)
        if len(f)<150:continue
        # Fixed chronological validation; untouched holdout never loaded by research.
        x=backtest(f,b,CFG['cost_bps']); x=x.iloc[100:]; split=int(len(x)*.7);v=x.iloc[split:];ex=v.strategy-v.benchmark
        if len(v)<30:continue
        changes=int(v.change.sum()); exits=int(((v.position.shift(1)==1)&(v.position==0)).sum()); t=hac_t(ex);p=bootstrap_p(ex,CFG['bootstrap_reps'],CFG['seed']); threshold=max(3,float(norm.ppf(1-.05/max(1,N))))
        data_hash=digest(f.to_csv()+b.to_csv());id=digest(f'{family}|{sym}|{data_hash}|{CFG["cost_bps"]}|{cutoff}')
        g1=len(f)>=1260 and changes>=100;g2=t is not None and t>3 and ex.mean()>0;g3=t is not None and t>threshold
        stress=backtest(f,b,2*CFG['cost_bps']).reindex(v.index); stress_ok=bool((stress.strategy-stress.benchmark).mean()>0)
        rec={'id':id,'family':family,'symbol':sym,'data_hash':data_hash,'source':f.source.iloc[-1],'research_cutoff':cutoff,'validation_from':v.index[0],'validation_to':v.index[-1],'changes':changes,'closed_trades_proxy':exits,'effective_n':effective_n(ex),'hac_t':t,'individual_block_p':p,'family_trial_upper_count':N,'screening_threshold':threshold,'metrics':metrics(v.strategy),'benchmark':metrics(v.benchmark),'double_cost_positive_excess':stress_ok,'gates':[g1,g2,g3,'INCOMPLETE: full selection bootstrap and stress suite not implemented','LOCKED: holdout not evaluated'],'status':'EXPLORATORY_ONLY / NOT APPROVED'}
        db.execute('INSERT OR IGNORE INTO trials VALUES (?,?,?)',(id,utc(),json.dumps(rec,ensure_ascii=False,allow_nan=False)));db.commit();result.append(rec)
    return result

def research(db):
    import sys,research_v21
    return research_v21.research(db,sys.modules[__name__])

def paper_state():
    return {'initial_capital':CFG['capital'],'status':'NOT_STARTED_NO_APPROVED_STRATEGY','positions':[],'limits':{k:CFG[k] for k in ['position_limit','trade_risk','weekly_loss_limit','drawdown_limit','max_positions']}}

def require_publication_window(root, day, now):
    """A later rescan needs an existing decision. Never backdate the first one."""
    from market_rules import next_session
    target = next_session(date.fromisoformat(day))
    original = root / "feedback_v1" / f"prediction-{day}.json.gz"
    if now.astimezone(TZ).date().isoformat() >= target and not original.is_file():
        raise SystemExit(f"KAYIT YOK | {day} için ilk yayın süresi geçti. "
                         f"{target} seansına geriye dönük tahmin yazılmadı.")


def main():
    import contextlib
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['demo','live','report']);p.add_argument('--db');p.add_argument('--out');p.add_argument('--universe',choices=['bist100','all'],default='bist100');p.add_argument('--reuse-db');p.add_argument('--since');a=p.parse_args();
    if a.universe=='all':
        if a.mode!='live' or not a.db or not a.out:raise SystemExit('All-universe scan requires live mode and explicit separate db/out')
        snapshot=json.loads((ROOT/'universe_all.json').read_text());symbols=snapshot.pop('symbols')
        if not symbols or len(set(symbols))!=len(symbols) or not set(CFG['symbols']).issubset(symbols):raise SystemExit('Invalid dated universe snapshot')
        CFG.update(symbols=symbols,universe=snapshot,start=(datetime.now(TZ).date()-timedelta(days=400)).isoformat(),max_ingest_seconds=480)
    dbpath=a.db or str(ROOT/'data'/('demo.sqlite' if a.mode=='demo' else 'market.sqlite'));out=Path(a.out or ROOT/'output'/('demo' if a.mode=='demo' else 'market'));out.mkdir(parents=True,exist_ok=True);db=connect(dbpath);__import__('atexit').register(lambda _d=db: _d.close())
    fetched=None; run_start=utc()
    if a.mode=='demo':
        if db.execute("SELECT COUNT(*) FROM bars WHERE source NOT LIKE 'SYNTHETIC%'").fetchone()[0]:raise SystemExit('Refusing to mix demo and live data')
        demo(db)
    elif a.mode=='live':
        if db.execute("SELECT COUNT(*) FROM bars WHERE source LIKE 'SYNTHETIC%'").fetchone()[0]:raise SystemExit('Refusing to mix live and demo data')
        now=datetime.now(TZ)
        expected=completed_session(now)
        if a.universe=="all":
            require_publication_window(ROOT/"output"/"xtony",expected,now)
        cache=None
        if a.reuse_db:
            if a.universe!="all" or not a.since:raise SystemExit("Reuse requires a run start and all-universe mode")
            since=datetime.fromisoformat(a.since)
            if not since.tzinfo or not 0<=(datetime.now(timezone.utc)-since).total_seconds()<1800:raise SystemExit("Invalid job start")
            cache=sqlite3.connect(f"file:{a.reuse_db}?mode=ro",uri=True)
        try:
            fetched=ingest(db,expected,cache,a.since)
        finally:
            if cache:cache.close()
    else: fetched=None
    if a.universe=='all':
        import closing_guard,sys
        xtony_dir=ROOT/'output'/'xtony'
        bulletins,feed_issues,retries,intraday_seen=closing_guard.before_scan(
            db,sys.modules[__name__],xtony_dir,expected,run_start)
    scanrows=scan(db); trials=research(db) if a.universe!='all' else [];latest=db.execute('SELECT MAX(day),COUNT(DISTINCT symbol),COUNT(*) FROM bars').fetchone(); sources=[r[0] for r in db.execute('SELECT DISTINCT source FROM bars')];report={'generated_utc':utc(),'mode':'SYNTHETIC' if any('SYNTHETIC' in s for s in sources) else 'MARKET_DATA_UNVERIFIED','sources':sources,'fetch_success_this_run':fetched,'fetch_log':[{ 'time':t,'symbol':s,'status':st,'detail':d} for t,s,st,d in db.execute('SELECT created,symbol,status,detail FROM fetch_log ORDER BY rowid DESC LIMIT 21')],'last_bar':latest[0],'coverage_symbols_including_benchmark':latest[1],'requested_equities':len(CFG['symbols']),'stored_bars':latest[2],'scan':scanrows,'research':trials,'paper':paper_state(),'limitations':['Fixed current watchlist; not historical BIST membership; survivorship bias','Yahoo is unofficial, adjusted open proxy, no fill validation or official total-return benchmark','Holdout never read by research; scan is separate and not a sealed security boundary','No full selection max-stat, walk-forward or validated portfolio simulation; no candidate can be approved','AKD, financials, KAP, macro, real-time quotes unavailable in this engine; use separate TONY automation','No investment recommendation; stale prices may remain in database; inspect dates and fetch log']}
    report['universe']=CFG.get('universe',{'name':'watchlist'});report['universe_scope']=a.universe
    report['fetch_log']=[{'time':t,'symbol':s,'status':st,'detail':d} for t,s,st,d in db.execute('SELECT created,symbol,status,detail FROM fetch_log WHERE created>=? ORDER BY rowid DESC',(run_start,))]
    if a.mode=='live':
        if a.universe=='all':
            # Newest first. Preserve failed initial attempts in the DB and the recovery audit.
            unique={}
            for rec in report['fetch_log']:unique.setdefault(rec['symbol'],rec)
            report.update(fetch_log=list(unique.values()),closing_retries=retries,
                          intraday_seen=intraday_seen)
            report['fetch_success_this_run']=sum(x['status']=='ok' for x in unique.values())
        ok=fresh_symbols(report['fetch_log'],expected)
        for item in report['fetch_log']:
            if item['status']=='ok':
                item['last_day']=item['detail'].split('last ')[-1]
                if item['symbol'] not in ok:item['status']='stale'
        benchmark=load(db,CFG['benchmark'])
        benchmark_day=None if benchmark.empty else benchmark.index[-1]
        ready=CFG['benchmark'] in ok and benchmark_day is not None and benchmark_day==expected
        report['quality']={'expected_weekday_bar':expected,'benchmark_last_bar':benchmark_day,'benchmark_fresh':bool(ready),'fresh_fetch_equities':len(ok&set(CFG['symbols'])),'requested_equities':len(CFG['symbols']),'calendar':calendar_status(date.fromisoformat(expected)), 'expected_session':expected, 'index_volume_zero':bool(ready and benchmark.volume.iloc[-1]==0), 'stale':[r['symbol'] for r in report['fetch_log'] if r['status']=='stale'],'source_verified':False}
        scanrows=[r for r in scanrows if ready and r['symbol'] in ok and r['last_bar']==benchmark_day]
        report['scan']=scanrows;report['quality']['scan_eligible_equities']=len(scanrows)
    report['limitations']=['Dated current constituent snapshot, not historical membership; survivorship bias','Yahoo is unofficial; adjusted open proxy, no verified fills or official total-return benchmark','Dated reference coverage only; calendar status in quality, exceptional closures not inferred','Holdout not used in research; no sealed security boundary','Joint fixed-family bootstrap and chronological blocks are exploratory; full selection/walk-forward fitting/stress suite incomplete; no approval','AKD, financials, KAP, macro, real-time quotes unavailable in engine','Full-market short window is separate from the stored BIST 100 ledger']
    import quality_v22
    report['version']='2.3'
    report['audit']=quality_v22.quality_audit(db, __import__('sys').modules[__name__], report)
    if a.universe=='all':
        # Reference rows must stay independent of daily, retried and cached quotes.
        closing_guard.crosscheck(db,expected,bulletins.get(expected),report)
    bad={r['symbol'] for r in report['audit']['reference_check']['rows'] if not r['match']}
    if CFG['benchmark'] in bad:
        scanrows=[]
        if 'quality' in report:report['quality']['benchmark_fresh']=False
        report['audit']['reference_veto']='BENCHMARK_MISMATCH'
    else:scanrows=[r for r in scanrows if r['symbol'] not in bad]
    report['scan']=scanrows
    if 'quality' in report:report['quality']['scan_eligible_equities']=len(scanrows)
    if a.universe!='all':
        import research_v21
        report['walk_forward']=research_v21.LAST_WALK_FORWARD
        report['paper']=quality_v22.paper_ledger(db,__import__('sys').modules[__name__],report)
    report['limitations'].append('V2.2 external comparison limited to dated reference rows, source upstream independence not established; walk-forward is exploratory on previously observed data; no orders permitted')
    # Separate short-history coverage; never treat unavailable MA100 as false.
    report['short_history_scan']=[]
    if a.mode=='live' and report.get('quality',{}).get('benchmark_fresh'):
        bench=load(db,CFG['benchmark']);day=bench.index[-1]
        for sym in CFG['symbols']:
            if sym not in ok or sym in bad:continue
            x=load(db,sym)
            if not 21<=len(x)<101 or x.index[-1]!=day or not x.index[-21:].equals(bench.index[-21:]):continue
            c=x.adj_close;vol=c.pct_change().tail(20).std()*np.sqrt(252)
            report['short_history_scan'].append({'symbol':sym,'last_bar':day,'bars':len(x),'momentum_20':float(c.iloc[-1]/c.iloc[-21]-1),'relative_20':float(c.iloc[-1]/c.iloc[-21]-bench.adj_close.iloc[-1]/bench.adj_close.iloc[-21]),'volatility_20':float(vol),'above_ma100':None,'status':'SHORT_HISTORY_NOT_APPROVED'})
        report['short_history_scan'].sort(key=lambda r:r['momentum_20'],reverse=True)
    if a.mode=='live' and (not report['quality']['benchmark_fresh'] or (len(ok-set(bad)-{CFG['benchmark']}) < .9*len(CFG['symbols']))):
        # Fail before producing a new dated snapshot or advancing any forward ledger.
        raise SystemExit(f"STALE_OR_PARTIAL: expected {expected}, benchmark {benchmark_day}, fresh {len(ok)}, bf={report['quality']['benchmark_fresh']}, bad={len(bad)}, bench_bad={CFG['benchmark'] in bad}, sample={sorted(bad)[:10]}")
    if a.universe!='all' and a.mode=='live':
        import macro_v23,ml_v23
        report['macro']=macro_v23.collect(db)
        report['ml_diagnostic']=ml_v23.run(db,__import__('sys').modules[__name__])
    report['limitations'].append('V2.3 short-history scans and ML diagnostics are exploratory; paper execution primitives not enabled; macro observations are not used as historical point-in-time model inputs')
    if a.universe=='all' and a.mode=='live':
        import xtony,intraday_xtony,performance_xtony,archive_xtony
        import diagnostics_xtony,model_xtony,sector_xtony
        import lab_xtony,paper_xtony,league_xtony,discovery_xtony
        import score_xtony,combo_replay_xtony
        import feedback_xtony
        decisions={}
        radar=xtony.radar(db,__import__('sys').modules[__name__],report,decisions=decisions)
        xtony_dir=ROOT/'output'/'xtony';xtony_dir.mkdir(parents=True,exist_ok=True)
        diagnostics_xtony.attach(db,__import__('sys').modules[__name__],radar)
        intelligence={'session':radar.get('session'),'generated_utc':utc(),'model':{},'sectors':{}}
        for key,fn in [('model',model_xtony.run),('sectors',sector_xtony.collect)]:
            try:intelligence[key]=fn(db,__import__('sys').modules[__name__],radar)
            except Exception as e:intelligence[key]={'status':'ERROR','error':str(e)[:200]}
        (xtony_dir/'intelligence.json').write_text(json.dumps(intelligence,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        (xtony_dir/'latest.json').write_text(json.dumps(radar,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        (xtony_dir/'README.md').write_text(xtony.markdown(radar),encoding='utf-8')
        base=intraday_xtony.baseline(db,__import__('sys').modules[__name__],report)
        (xtony_dir/'intraday_baseline.json').write_text(json.dumps(base,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        archive_xtony.update(db,__import__('sys').modules[__name__],radar,xtony_dir/'archive.json',xtony_dir/'history.json')
        if report.get('quality',{}).get('benchmark_fresh'):
            performance_xtony.update(db,__import__('sys').modules[__name__],radar,xtony_dir/'history.json')
        if report.get('quality',{}).get('benchmark_fresh'):
            lab=lab_xtony.update(db,__import__('sys').modules[__name__],radar,xtony_dir/'lab.json')
            if feed_issues:
                print('::warning::BIST execution evidence incomplete',feed_issues)
            paper_xtony.update(db,__import__('sys').modules[__name__],radar,lab,xtony_dir/'paper_experimental.json',bulletins=bulletins)
            league=league_xtony.update(db,__import__('sys').modules[__name__],radar,xtony_dir/'league.json',bulletins=bulletins)
            discovery_xtony.update(db,__import__('sys').modules[__name__],radar,report,xtony_dir/'discovery')
            # Isolate optional research so a failure cannot block production outputs.
            if not (xtony_dir/'score_research.json').exists() or json.loads((xtony_dir/'score_research.json').read_text()).get('session')!=radar['session']:
                try:
                    score_xtony.run(db,__import__('sys').modules[__name__],radar,report,xtony_dir/'score_research')
                    marker=xtony_dir/'score_research_error.json'
                    if marker.exists() and json.loads(marker.read_text())['session']==radar['session']:marker.unlink()
                except Exception as e:
                    (xtony_dir/'score_research_error.json').write_text(json.dumps({'session':radar['session'],'error':str(e)[:200]}))
                    print('::warning::OPTIONAL SCORE RESEARCH ERROR:',str(e)[:200])
            marker=xtony_dir/'shadow_error.json'
            try:
                import selection_watch
                shadow=selection_watch.daily(xtony_dir,radar)
                print('Shadow selection:',shadow['status'],shadow['forward']['observed'],'observed')
                if shadow['forward']['incomplete']:
                    print('::warning::Shadow observations incomplete:',shadow['forward']['incomplete'][-5:])
                marker.unlink(missing_ok=True)
            except Exception as e:
                marker.write_text(json.dumps({'session':radar['session'],'error':str(e)[:180]}))
                print('::warning::SHADOW RESEARCH ERROR:',str(e)[:180])
            if radar['status'] in ('CANDIDATES','NO_QUALIFYING_CANDIDATES'):
                prediction=feedback_xtony.freeze_today(xtony_dir,radar,report,decisions,league)
                marker=xtony_dir/'feedback_error.json'
                try:
                    monitor=feedback_xtony.run(xtony_dir,prediction,bulletins,feed_issues)
                    from decision_dataset import build as build_dataset
                    build_dataset(xtony_dir)
                    marker.unlink(missing_ok=True)
                    print("Decision feedback",monitor["states"],monitor["learning"]["status"])
                except Exception as e:
                    marker.write_text(json.dumps({"session":radar['session'],"error":type(e).__name__}))
                    print('::warning::Feedback analysis failed',type(e).__name__,str(e)[:160])
                publication=None
                technical_marker=xtony_dir/'technical_error.json'
                try:
                    import technical_radar
                    publication=technical_radar.daily(xtony_dir,radar["session"],lambda s:load(db,s))
                    technical_marker.unlink(missing_ok=True)
                except Exception as e:
                    technical_marker.write_text(json.dumps({"session":radar["session"],"error":type(e).__name__}))
                    print("::warning::Technical close not confirmed",type(e).__name__,str(e)[:140])
                desk_marker=xtony_dir/'research_v1'/'desk_error.json'
                try:
                    from selection_watch import write as save_reference
                    from session_reference import dated_reference
                    comparison=dated_reference(xtony_dir)
                    if comparison:
                        save_reference(xtony_dir/'research_v1'/'reference.json',comparison,replace=True)
                except Exception as e:
                    print('::warning::Reference calculation failed',type(e).__name__,str(e)[:160])
                try:
                    if marker.exists():raise ValueError('feedback incomplete')
                    from regime_desk import daily as desk_daily
                    desk=desk_daily(xtony_dir,db,radar,feed_issues)
                    monitor["forward"]=desk["forward"]
                    save_reference(xtony_dir/'feedback.json',monitor,replace=True)
                    print("BASE-3 locked | TRUE_FORWARD",desk["forward"]["paired"],"paired")
                    desk_marker.unlink(missing_ok=True)
                except Exception as e:
                    from selection_watch import write as desk_write
                    desk_write(desk_marker,dict(day=radar['session'],error=type(e).__name__),replace=True)
                    print('::warning::Shadow desk failed',type(e).__name__,str(e)[:160])
                try:
                    from chart_xtony import prepare_cache
                    charts=[x for x in (publication or {}).get("rows",[]) if x.get("selected") and x.get("ohlcv")]
                    prepare_cache(dict(radar,candidates=radar["candidates"]+charts),xtony_dir/'chart_cache.json.gz')
                except Exception as e:
                    print('::warning::Chart cache unavailable, using live calculation',type(e).__name__)
            replay_path=xtony_dir/'combo_replay.json'
            if radar['status'] in ('CANDIDATES','NO_QUALIFYING_CANDIDATES') and (not replay_path.exists() or __import__('datetime').datetime.now(__import__('zoneinfo').ZoneInfo('Europe/Istanbul')).weekday()==5):
                try:
                    new_replay=combo_replay_xtony.run(db,__import__('sys').modules[__name__],radar,report,replay_path)
                    marker=xtony_dir/'combo_replay_error.json'
                    if new_replay and not new_replay['errors'] and marker.exists() and json.loads(marker.read_text())['session']==radar['session']:marker.unlink()
                except Exception as e:
                    (xtony_dir/'combo_replay_error.json').write_text(json.dumps({'session':radar['session'],'error':str(e)[:200]}))
                    print('::warning::OPTIONAL COMBINATION REPLAY ERROR:',str(e)[:200])
        print('XTONY:',radar['status'],len(radar['candidates']))
    (out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False));pd.DataFrame(scanrows).to_csv(out/'scan.csv',index=False);print(json.dumps({k:report[k] for k in ['mode','last_bar','coverage_symbols_including_benchmark','stored_bars']},ensure_ascii=False));print(f'{len(trials)} exploratory tests, 0 approved. {out}')
    db.close()
    if a.mode=='live' and not fetched: raise SystemExit('No successful market downloads; stale data if any, no current confirmation')
if __name__=='__main__':main()
