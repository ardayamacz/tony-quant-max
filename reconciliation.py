"""Read-only H1 reconciliation. All amounts in TRY, returns in decimal units."""
from contextlib import closing
import math
from statistics import mean
import sqlite3

from market_rules import PRODUCTION
from radar_review import outcome, target

SOURCES = ("history", "archive", "league", "lab", "paper_experimental")


class Incomplete(Exception):
    pass


def require(ok, name):
    if not ok:
        raise ValueError(name)


def agree(a, b, name, tol=1e-10):
    require(math.isfinite(a) and math.isfinite(b) and abs(a-b) <= tol, name)


def single(rows, key, value):
    found = [r for r in rows if r[key] == value]
    if not found:
        raise Incomplete(key + " kaydı yok")
    require(len(found) == 1, "Mükerrer " + key)
    return found[0]


def _one(b, records, db):
    signal, day = b["session"], target(b)
    h, returns = outcome(b)
    require(returns and h["entry"] == day, "Tarih, üye veya ortalama hatası")
    names = b["symbols"]
    snap = records["archive"]["actual"][signal]
    if snap.get("generated_utc") != b["generated_utc"]:
        snap = snap.get("later_selection") or {}
    require(snap.get("generated_utc") == b["generated_utc"] and
            [x["symbol"] for x in snap["candidates"]] == names, "Yayın ile sepet farklı")
    fee = PRODUCTION.side
    for obj in [b, snap]:
        if "round_trip_cost_bps" in obj.get("rules", {}):
            agree(obj["rules"]["round_trip_cost_bps"], 20000*fee, "Arşiv maliyeti farklı")
    require(h.get("cost_version", PRODUCTION.version) == PRODUCTION.version, "Maliyet sürümü")
    agree(h.get("fee_each_side", fee), fee, "Hatalı komisyon")
    q = db.execute("""SELECT open,close FROM bars WHERE symbol='XU100.IS' AND day=?
                    AND source NOT LIKE '%SYNTHETIC%'""", (day,)).fetchall()
    if not q:
        raise Incomplete("BIST fiyatı yok")
    require(len(q) == 1 and min(q[0]) > 0, "BIST fiyatı")
    op, cl = q[0]
    bm = h["benchmark"]
    drift = (cl/op-1) - bm
    # Compare unrounded archive values internally. A later provider revision of
    # up to 0.01 bp is disclosed separately, never folded into the return.
    agree(drift, 0., "BIST fiyat farkı", 1e-6)
    if "index_open" in h:
        agree(h["index_close"]/h["index_open"]-1, bm, "Arşiv BIST fiyatları")
    agree(h["net_proxy"] - bm, h["excess"], "Fazla getiri")
    curve = single(records["history"]["performance"]["curve"], "day", day)
    agree(curve["net_proxy"], h["net_proxy"], "Performans eğrisi")
    agree(curve["benchmark"], bm, "Endeks eğrisi")
    base = records["league"]["accounts"]["BASE"]
    ref = records["paper_experimental"]
    sessions = [single(a["sessions"], "signal_day", signal) for a in (base, ref)]
    start = sessions[0]["starting_cash"]
    require(start > 0, "Başlangıç değeri")
    books = []
    for acc, rec in zip((base, ref), sessions):
        agree(acc["rules"]["fee_each_side"], fee, "Hesap maliyeti")
        require(rec["day"] == day, "İşlem tarihi")
        agree(rec["benchmark_open_close"], bm, "Hesap endeksi")
        agree(start, rec["starting_cash"], "Başlangıç nakdi", 1e-6)
        orders = [r for r in acc["orders"] if r["signal_day"] == signal]
        book = {o["symbol"]: o for o in orders}
        require(len(book) == len(orders) == rec["orders"] and set(book) <= set(names[:3]), "Emir sayısı")
        if not rec["risk_pause"]:
            skips = {s["symbol"] for s in rec["skips"]}
            require(skips == set(names[:3]) - set(book), "Eksik emir gerekçesi")
        else:
            require(not book, "Risk duraklatması")
        books.append(book)
    require(books[0].keys() == books[1].keys(), "Referans pozisyonları")
    # Legacy H1 snapshots omitted raw prices. Recover only from the same dated lab
    # observations. Never invert reported returns to invent an execution price.
    cohort = single(records["lab"]["cohorts"], "session", signal)
    quotes = {}
    for result in cohort["outcomes"].values():
        if result.get("status") == "OBSERVED" and result.get("entry") == day:
            for m in result.get("members", []):
                pair = m["open"], m["close"]
                require(quotes.setdefault(m["symbol"], pair) == pair, "Çelişkili fiyat")
    rows = []
    for m in h["member_returns"]:
        symbol = m["symbol"]
        pair = (m["entry_open"], m["exit_close"]) if "entry_open" in m else quotes.get(symbol)
        if not pair:
            raise Incomplete(symbol+" için arşiv fiyatı yok")
        buy, close = pair
        require(buy > 0 and close > 0, "Fiyat geçersiz")
        if symbol in quotes:
            require(pair == quotes[symbol], "Arşiv fiyatı")
        # Independent cash ledger. Do not call production net_return here.
        net = ((close-buy)-fee*(close+buy))/(buy+fee*buy)
        agree(returns[symbol], net, symbol + " net")
        original = books[0].get(symbol)
        n = original["quantity"] if original else 0
        exit_px = original["exit"] if original else None
        debit = n * (buy + fee*buy)
        credit = n * (exit_px - fee*exit_px) if original else 0
        for book in books if original else ():
            o = book[symbol]
            require(type(n) is int and n > 0 and o["quantity"] == n and o["day"] == day
                    and o["status"] == "HYPOTHETICAL_CLOSED", "Geçersiz gerçekleşme")
            require(o["exit_reason"] in ("CLOSE_PROXY","STOP_PROXY"), "Çıkış türü")
            agree(o["entry"], buy, "Alış")
            agree(o["exit"], close if o["exit_reason"]=="CLOSE_PROXY" else o["stop"], "Satış")
            agree(o["exit"], exit_px, "Referans satış")
            for k,v in (("debit",debit),("credit",credit),("pnl",credit-debit)):
                agree(o[k],v,symbol+" "+k,1e-6)
        rows.append(dict(symbol=symbol, entry=buy, close=close, exit=exit_px, lots=n,
                         gross=close/buy-1, net=net, weight=debit/start,
                         charges=n*(buy+(exit_px or 0))*fee, pnl=credit-debit))
    gross, net = (mean(r[k] for r in rows) for k in ("gross", "net"))
    wealth = start+sum(r["pnl"] for r in rows)
    paper = wealth/start-1
    for rec in sessions:
        agree(rec["equity"],wealth,"Bitiş değeri",1e-6)
        agree(rec["net_return"],paper,"Hesap getirisi")
    exposure = sum(r["weight"] for r in rows)
    require(exposure <= 1+1e-10, "Negatif nakit")
    weighted_close = sum(r["weight"]*r["net"] for r in rows)
    subset = mean([r["net"] for r in rows if r["lots"]]) if exposure else 0.
    bridge = {"selection": subset-net, "cash": (exposure-1)*subset,
              "sizing": weighted_close-exposure*subset, "exit": paper-weighted_close}
    residual = sessions[0]["net_return"] - h["net_proxy"] - sum(bridge.values())
    agree(residual,0.,"Açıklanamayan getiri")
    return dict(status="MATCH", signal=signal, published=b["generated_utc"], day=day,
                benchmark=bm, index_open=op, index_close=cl, index_drift=drift, gross=gross, net=net,
                start=start, end=wealth, cash_weight=1-exposure, ppf_weight=0.,
                paper=paper, rows=rows, skips=sessions[0]["skips"], paused=sessions[0]["risk_pause"],
                bridge=bridge, residual=residual, fee=fee, version=PRODUCTION.version)


def reconcile(records, path):
    results = {}
    for b in records["history"].get("baskets", []):
        signal = b["session"]
        raw = b.get("horizons",{}).get("1",{}).get("status")
        if raw != "OBSERVED":
            results[signal] = {"status":raw}
            continue
        try:
            with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=1)) as db:
                results[signal] = _one(b, records, db)
        except (sqlite3.Error, Incomplete, KeyError) as e:
            results[signal] = dict(status="INCOMPLETE", reason=str(e))
        except (TypeError, ValueError, ArithmeticError, IndexError, AttributeError) as e:
            results[signal] = dict(status="MISMATCH", reason=str(e))
    return results
