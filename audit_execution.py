"""Read-only reproduction on the V982 research panel. No tuning or portfolio writes."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

import v960_alpha_ml_and_perf as prices
from market_rules import PRODUCTION, FROZEN_982
from run_daily_forward import load_model, verify_frozen_manifest
from v965_core_engines import build_tr_rf_daily
from v968_core_and_research import build_prediction_matrix
from v970_daily_divergence_and_indicators import compute_extra_indicators
from v979_forensic_audit_suite import make_causal_ma_weights
from v982_execution_engine import (ExecutionConfig, compute_uncipped_ppf_daily,
    independent_verify_orders_replay, run_integrated_execution)
from v982_prediction_api import predict_universe
from v982_recompute_and_audit import compute_mom, compute_vol


def audit(panel):
    dates, symbols, a, actions = prices.load_panel(panel)
    O,H,L,C,V,bm = (a[k] for k in ("O","H","L","C","V","bm_C"))
    days = dates.strftime("%Y-%m-%d").tolist()
    start, stop = days.index("2025-01-02"), days.index("2026-12-17")
    if C.shape[1]!=575 or np.isfinite(C[stop]).mean()<.90:
        raise ValueError("Incomplete reference panel")
    with np.errstate(invalid="ignore", divide="ignore"):
        ret = np.vstack((np.full(C.shape[1],np.nan),C[1:]/C[:-1]-1))
    base, _, _, eligible = prices.compute_features(dates,symbols,a,actions)
    feats = {**base, **compute_extra_indicators(O,H,L,C,V)}
    e = next(e for e in verify_frozen_manifest()["artifacts"] if e["kind"]=="ml_regressor")
    X,t,s = build_prediction_matrix({k:feats[k] for k in e["feature_schema"]}, eligible, np.arange(start,stop+1))
    en = np.full_like(C,np.nan)
    en[t,s] = predict_universe(load_model(e),X,t,s,"REPLAY").score
    w = make_causal_ma_weights(bm,np.arange(len(bm)),100)
    rf = build_tr_rf_daily(days)[0]
    fund = compute_uncipped_ppf_daily(rf)
    volume = C * V
    m = compute_mom(C,20)
    vol = compute_vol(ret,20)
    def scaled(mom,sigma):
        return mom / np.where(sigma>1e-6,sigma,np.nan)
    crash = pd.DataFrame(ret<=-.05).rolling(20,min_periods=5).sum().to_numpy()
    adj = scaled(m,vol)
    metrics = {}
    events = {(i,j) for i,j in zip(*np.where(np.isfinite(ret) & (np.abs(ret)>.25))) if start<=i<=stop}
    events.update((days.index(d),symbols.index(sym)) for sym,d in actions
                  if sym in symbols and days[start]<=d<=days[stop] and d in days)
    by_day = {}
    for i,j in sorted(events):
        by_day.setdefault(i,[]).append(j)
    published = pd.read_csv(Path(__file__).parent/"output/xtony/v982_recomputed_vs_v981.csv").set_index("strategy")

    def simulate(name, score, *, history=False, capacity=volume, part=.1, hyst=0., use_ppf=True, ew=False,
                 exposure=w, mask=eligible, detail=False):
        cfg = ExecutionConfig(top_k=len(symbols) if ew else 10, max_part_rate=part,
            min_replacement_adv_rank=hyst, use_ppf_sleeve=use_ppf,
            cost_one_way=(FROZEN_982 if history else PRODUCTION).side)
        x = run_integrated_execution(np.where(mask, score, np.nan),O,H,L,C,capacity,exposure,fund,start,stop,cfg)
        trace = []
        independent_verify_orders_replay(x["orders_log"],C,fund,start,stop,
            use_ppf_sleeve=use_ppf, fund_log=x["fund_log"],daily_trace=trace)
        diff = float(np.max(np.abs(x["daily_eq"]-trace)))
        if not np.isfinite(diff) or diff > 1e-6:
            raise AssertionError((name,diff))
        row = {k:x[k] for k in ("ret_pct","mdd_pct","sharpe_ppf","total_costs_tl","avg_exposure_pct",
                                   "blocked_sells","blocked_buys","partial_fills","n_orders","final_nav_tl")}
        row.update(side_bps=cfg.cost_one_way*10000, max_diff_tl=diff,
                   stale_marks=sum(x["stale_marks"].values()))
        inventory, fills, exposed = Counter(), {}, []
        for order in x["orders_log"]:
            fills.setdefault(order["t"],[]).append(order)
        for i in range(start,stop+1):
            for j in by_day.get(i,[]):
                if inventory[j]:
                    exposed.append([days[i], symbols[j], int(inventory[j])])
            for order in fills.get(i,[]):
                inventory[order["s"]] += order["lots"] * (1 if order["side"]=="BUY" else -1)
        row["unverified_carried_events"] = exposed
        if history:
            ref=published.loc[name]
            row["stored_nav_difference"]=round(x["final_nav_tl"]-float(ref.final_nav_tl),4)
        if detail or history:
            for side in ["SELL","BUY"]:
                reasons, by_name = Counter(),Counter()
                for block in x["blocked_details"]:
                    if block["side"]==side:
                        reasons[block["reason"]]+=block["count"]
                        by_name[symbols[block["symbol_index"]]]+=block["count"]
                row[side]={"reasons":dict(reasons),"top":by_name.most_common(5)}
                if sum(reasons.values()) != x["blocked_"+side.lower()+"s"]:
                    raise AssertionError("Inconsistent blocked orders")
        metrics[name]=row

    for name,signal in [("MOM20",m),("MOM42",compute_mom(C,42)),("RISK_ADJ_MOM20",adj),
            ("RISK_ADJ_MOM20_HYST030",adj),("RISK_ADJ_MOM63",scaled(compute_mom(C,63),compute_vol(ret,63))),
            ("MOM20_DVOL20",scaled(m,compute_vol(ret,20,True))),("MOM20_CRASH_PENALTY",m-.03*crash),
            ("EN_NO_CLIP",en)]:
        simulate(name+"_BM100_PPF",signal,history=True,hyst=.30 if "HYST" in name else 0.)
    simulate("EW_LIQ_UNIVERSE",1.,history=True,use_ppf=False,ew=True,exposure=np.ones(len(days)))
    simulate("PURE_PPF_100PCT",np.nan,history=True,exposure=np.zeros(len(days)))
    # No future volume used. Execution engine reads t-1 and shares capacity across tranches.
    simulate("MOM20",m,detail=True)
    simulate("LOWVOL20",-vol)
    # Sensitivity only. Never anticipate an event or change the valuation of existing holdings.
    clean = eligible.copy()
    for i,j in events:
        clean[i:i+21,j] = False
    simulate("MOM20_CA_QUARANTINE",m,mask=clean,detail=True)
    for seed in range(10):
        simulate(f"RANDOM{seed}",np.random.default_rng(seed).random(C.shape))
    for n in (20,60):
        adv = pd.DataFrame(volume).rolling(n,min_periods=n).mean().to_numpy()
        cap = np.minimum(adv,volume)
        simulate(f"ADV{n}",m,capacity=cap,part=.01,detail=True)
        simulate(f"STRESS{n}",m,capacity=cap,part=.001,detail=True)
        simulate(f"FILTER{n}",m,mask=eligible & (adv>=10e6) & (V>0),detail=True)
    return dict(mode="REUSED_HISTORICAL_BENCHMARK",champion_promoted=0,days=stop-start+1,
        start=days[start],end=days[stop],index_pct=(bm[stop]/a["bm_O"][start]-1)*100,
        rf_proxy_pct=(np.prod(1+rf[start+1:stop+1])-1)*100,strategies=metrics)


if __name__=="__main__":
    import sys
    print(json.dumps(audit(Path(sys.argv[1]).resolve()),ensure_ascii=False,allow_nan=False,indent=1))
