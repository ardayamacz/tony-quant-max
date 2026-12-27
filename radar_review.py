"""Read-only joins for the published closing radar. No strategy selection here."""
from datetime import date, datetime
import math
from statistics import mean

from market_rules import TZ, next_session, net_return

LABELS = {
    "daily_excess": "Günlük BIST farkı", "relative_20": "20 günlük göreli güç",
    "down_hit_rate": "Düşüşte pozitif gün oranı", "down_excess": "Düşüşte ortalama fark",
    "volume_ratio": "Göreli hacim",
}
GATES = dict(LABELS, not_positive_today="Günlük getiri pozitif değil",
             liquidity="Ciro veya hacim yetersiz", invalid_liquidity="Ciro verisi geçersiz",
             corporate_action_or_anomaly="Olağan dışı fiyat değişimi",
             history_or_alignment="Geçmiş eksik veya tarihler uyumsuz",
             nonfinite="Fiyat verisi eksik", too_few_down_sessions="Az sayıda düşüş seansı",
             reference_mismatch="Kaynaklar uyuşmuyor", not_fresh="Veri güncel değil")
VARIANTS = {"BASE":"Ana sıra", "BALANCED":"Dengeli", "DEFENSIVE":"Savunmacı",
            "MOMENTUM":"Momentum", "FLOW":"Akış puanı", "REGIME":"Piyasa rejimi",
            "DOWNSIDE":"Düşüş riski", "CAPPED":"Sınırlı ağırlık", "BREADTH":"Piyasa genişliği",
            "RVOL10_2":"10 günlük hacim > 2 kat", "STOCH_RSI":"Stokastik RSI", "MACRO":"Makro"}
FILTERS = {"TREND":"Trend", "RSI":"RSI 14", "MACD":"MACD", "FLOW":"CMF ve hacim",
           "BREAKOUT":"20 günlük zirve", "CONSENSUS":"Gösterge uyumu", "LOW_BETA":"Düşük beta"}


def points(record):
    """Old records may not contain the whole ranking pool. Never re-rank a short list."""
    from xtony import RULES, WEIGHTS, rank_components
    rows = record.get("candidates") or []
    if not rows:
        return {}
    if all(r.get("score_points") for r in rows):
        return {r["symbol"]: r["score_points"] for r in rows}
    count = record.get("eligible_count")
    cap = (record.get("rules") or RULES).get("max_candidates", 15)
    if (count is None and len(rows) >= cap) or (count is not None and count != len(rows)):
        return {}
    if any(any(not isinstance(r.get(k), (int,float)) or not math.isfinite(r[k])
               for k in (*WEIGHTS,"score")) for r in rows):
        return {}
    parts = rank_components(rows)
    scores = sum(parts[k] for k in WEIGHTS) * 100
    if any(round(float(scores.iloc[i]),2) != r["score"] for i,r in enumerate(rows)):
        return {}
    return {r["symbol"]: {k:float(v)*100 for k,v in parts.iloc[i].items()} for i,r in enumerate(rows)}


def record_for(basket, archive):
    day = basket["session"]
    a = archive.get("actual", {}).get(day, {})
    a = a.get("later_selection") or a
    if (a.get("generated_utc") == basket["generated_utc"]
            and [r["symbol"] for r in a.get("candidates",[])] == basket["symbols"]):
        return a
    evidence = basket.get("evidence") or []
    if [r["symbol"] for r in evidence] != basket["symbols"]:
        evidence = [{"symbol": s} for s in basket["symbols"]]
    return dict(basket, candidates=evidence)


def target(basket):
    published = datetime.fromisoformat(basket["generated_utc"]).astimezone(TZ).date()
    return next_session(max(date.fromisoformat(basket["session"]), published))


def outcome(basket, n=1):
    h = basket.get("horizons", {}).get(str(n), {})
    if h.get("status") != "OBSERVED":
        return {"status": h.get("status","PENDING")}, {}
    first = end = target(basket)
    for _ in range(n-1):
        end = next_session(date.fromisoformat(end))
    rows = h.get("member_returns", [])
    ret = {x["symbol"]:x.get("net_proxy") for x in rows}
    valid = (h.get("entry") == first and h.get("end") == end and ret
             and len(rows)==len(ret)==len(basket["symbols"]) and set(ret)==set(basket["symbols"])
             and all(isinstance(x,(int,float)) and math.isfinite(x)
                     for x in [*ret.values(),h.get("net_proxy"),h.get("benchmark")])
             and math.isclose(mean(ret.values()),h["net_proxy"],abs_tol=1e-9))
    return (h,ret) if valid else ({"status":"INCOMPLETE"},{})


def subset_outcome(basket, *, strict=False):
    """Verified one-day quotes for a frozen subset. Full basket status stays unchanged."""
    full,ret=outcome(basket)
    if ret:
        return full,ret
    h=basket.get("horizons",{}).get("1",{})
    if h.get("status")!="INCOMPLETE" or not h.get("verified_members"):
        return full,{}
    try:
        if h.get("entry")!=target(basket) or h.get("end")!=h["entry"]:
            raise ValueError("invalid partial date")
        rows=h["verified_members"]
        missing=h.get("missing_symbols",[])
        names=basket["symbols"]
        present=[x["symbol"] for x in rows]
        if (not missing or len(missing)!=h.get("missing_count") or
            len(set(names))!=len(names) or sorted(present+missing)!=sorted(names)):
            raise ValueError("inconsistent incomplete basket")
        index=h["verified_index"]
        quotes=[index["open"],index["close"]]+[x[k] for x in rows for k in ("entry_open","exit_close")]
        if any(not math.isfinite(z) or z<=0 for z in quotes):
            raise ValueError("invalid partial prices")
        if any(not math.isclose(net_return(x["entry_open"],x["exit_close"]),x["net_proxy"],
                                abs_tol=1e-12,rel_tol=0.) for x in rows):
            raise ValueError("inconsistent partial net return")
        ret={x["symbol"]:float(x["net_proxy"]) for x in rows}
        return dict(h,benchmark=float(index["close"]/index["open"]-1)),ret
    except (TypeError,KeyError,ValueError,OverflowError) as exc:
        if strict:
            raise ValueError(str(exc)) from exc
        return full,{}


def paper(basket, league):
    a = league.get("accounts",{}).get("BASE",{})
    key = (basket["session"], target(basket))
    match = lambda x: (x.get("signal_day"),x["day"]) == key
    entry = next((x for x in a.get("sessions", []) if match(x)),None)
    if not entry:
        return None, {}
    orders = [x for x in a["orders"] if match(x)]
    if (len(orders) != entry["orders"] or entry["starting_cash"]<=0
            or not math.isclose(entry["equity"]-entry["starting_cash"], sum(x["pnl"] for x in orders), abs_tol=1e-6)):
        return None, {}
    return dict(entry, exposure=sum(x["debit"] for x in orders)/entry["starting_cash"]), {x["symbol"]:x for x in orders}


def alternatives(basket, score, lab):
    """Matched next-open proxy. Keep a separate label for frozen experimental picks."""
    d = basket["session"]
    def timely(stamp):
        try:
            z = datetime.fromisoformat(stamp)
            return z.tzinfo is not None and d <= z.astimezone(TZ).date().isoformat() < target(basket)
        except (TypeError, ValueError):
            return False
    chosen = []
    if score.get("session")==d and timely(score.get("published")):
        for k, label in VARIANTS.items():
            if k in score.get("rankings", {}):
                chosen.append((label,[r["symbol"] for r in score["rankings"][k][:3]]))
    for cohort in lab.get("cohorts", []):
        if cohort.get("session")==d and timely(cohort.get("published")):
            for k, label in FILTERS.items():
                if k in cohort["strategies"]:
                    chosen.append((label,cohort["strategies"][k][:3]))
            break
    _, net = subset_outcome(basket)
    return [(label, names, mean(net[s] for s in names) if names and len(set(names))==len(names) and all(s in net for s in names) else None)
            for label, names in chosen]


def measured_baskets(history, *, first_three=False):
    """Only the first verifiable basket for each next-session measurement counts."""
    seen = set()
    for b in sorted(history.get("baskets", []), key=lambda x:(x["generated_utc"], x["session"])):
        h, returns = subset_outcome(b) if first_three else outcome(b)
        if first_three and not set(b["symbols"][:3])<=returns.keys():
            continue
        if returns and h["entry"] not in seen:
            seen.add(h["entry"])
            yield b, h, returns


def recent(history, league, limit=4):
    rows = []
    # Match the summary's first-observed-basket convention while retaining pending dates.
    chosen = {h["entry"]: b for b,h,_ in measured_baskets(history)}
    for b in history.get("baskets",[]):
        chosen.setdefault(target(b), b)
    for key in sorted(chosen, reverse=True)[:limit]:
        b = chosen[key]
        h, ret = outcome(b)
        account, _ = paper(b,league)
        rows.append(dict(signal=b["session"], execution=target(b), members=len(b["symbols"]),
                         status=h["status"], net=h.get("net_proxy"), benchmark=h.get("benchmark"),
                         joint=sum(x>max(0,h["benchmark"]) for x in ret.values()) if ret else None,
                         positive=sum(x>0 for x in ret.values()) if ret else None,
                         paper=account["net_return"] if account else None))
    return rows


def paired_monitor(history, read):
    """Evaluate pre-existing frozen lists. One pair per execution day, no fallback picks."""
    pairs = []
    unmatched = 0
    for b,h,_ in measured_baskets(history,first_three=True):
        snap=read("score_research/score-"+b["session"]+".json")
        rows={k:(v,n) for k,v,n in alternatives(b,snap,{})}
        base, x=rows.get(VARIANTS["BASE"],([],None))
        other, y=rows.get(VARIANTS["DEFENSIVE"],([],None))
        if x is None or y is None or base!=b["symbols"][:3] or len(set(other))!=len(other):
            unmatched += 1
            continue
        pairs.append(dict(day=h["entry"], base=x, defensive=y, market=h["benchmark"],
                          same_names=set(base)==set(other)))
    return pairs,unmatched
