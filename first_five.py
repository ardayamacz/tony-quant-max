"""Read-only first-five view. Never infer a replacement, a fill or a forward day."""
from collections import defaultdict
from pathlib import Path

UI_VERSION = "9.13.1"


def compare_closes(latest, health, market):
    """Separate first-publication coverage from an archived THB check on that close."""
    from math import isclose, isfinite
    from feedback_store import instant
    from bist_daily import source
    day = latest["session"]
    stamp = instant(health["checked_utc"])
    if (day != health["as_of"] or day != market["day"] or market["url"] != source(day)
            or latest["generated_utc"] != health["radar_generated"]
            or instant(latest["generated_utc"]) > stamp or instant(market["seen"]) <= stamp):
        return None
    rows = latest["candidates"]
    if not rows or len({r["symbol"] for r in rows}) != len(rows):
        return None
    counts = dict(total=len(rows), initial=0, matched=0, missing=0, conflicts=0)
    for r in rows:
        if type(r["reference_matched"]) is not bool:
            raise ValueError("invalid publication flag")
        counts["initial"] += int(r["reference_matched"])
        a = r["close_try"]
        b = market["bars"].get(r["symbol"], {}).get("c")
        if not all(v is not None and isfinite(v) and v > 0 for v in (a, b)):
            counts["missing"] += 1
        elif isclose(a, b, abs_tol=.0005, rel_tol=.00001):
            counts["matched"] += 1
        else:
            counts["conflicts"] += 1
    return counts


def show_closes(root, latest, health, local_time):
    import streamlit as st
    from feedback_store import read
    from ui_kit_xtony import short_date
    path = Path(root) / "feedback_v1" / f"market-{health['as_of']}.json.gz"
    if not path.is_file():
        return
    try:
        market = read(path)
        check = compare_closes(latest, health, market)
    except (OSError, EOFError, ValueError, KeyError, TypeError):
        st.warning("Adayların bülten kontrolü doğrulanamadı.")
        return
    if check:
        n = check["total"]
        st.markdown(f"**{short_date(health['as_of'])} · Adayların kapanış teyidi**")
        st.write(f"İlk kontrol · {local_time(health['checked_utc'])} TSİ · {check['initial']}/{n} eşleşme")
        st.write(f"Sonraki kontrol · {local_time(market['seen'])} TSİ · {check['matched']}/{n} eşleşme")
        if check["conflicts"] or check["missing"]:
            st.warning(f"{check['conflicts']} fiyat uyuşmazlığı · {check['missing']} eksik fiyat")
        st.caption(f"[BIST bülteni]({market['url']}) sonradan kayda girdi. İlk karar ve ileri test sayacı korundu.")


def result_day(records, expected):
    # Prefer the latest matured list, even if its close can only be checked provisionally.
    return next((d for d, v in records.items() if v["target"] <= expected), next(iter(records)))


def exit_detail(bar):
    if not bar.get("cv"):
        return "Kapanış seansında işlem hacmi yok."
    if bar.get("cc") != bar.get("c"):
        return "Kapanış seansı fiyatı gün sonu fiyatıyla eşleşmedi."
    if not bar.get("bid"):
        return "Kapanışta bekleyen alış emri görünmüyor."
    return "Çıkış teyidi yetersiz."


def snapshot(rows):
    """Preserve the stored order. Invalid or absent ranks never get filled."""
    ordered = sorted((r for r in rows if r.get("rank")), key=lambda r: r["rank"])
    if (any(r["rank"] != i or r["selected"] != (i <= 3)
            for i, r in enumerate(ordered, 1))
            or len({r["symbol"] for r in ordered}) != len(ordered)):
        raise ValueError("rank or selection mismatch")
    return ordered[:5]


def item(r, y, session, expected):
    status = y.get("status", "PENDING" if session > expected else "MISSING")
    if y.get("error") in ("CAPACITY", "INSUFFICIENT_EVIDENCE"):
        status = y["error"]
    ok = status == "PROXY" and y.get("error") in ("TP", "FP", "TN", "FN_CANDIDATE")
    return dict(rank=r["rank"], symbol=r["symbol"], status=status,
                net=y["net"] if ok else None, excess=y["excess"] if ok else None,
                hit=y["hit"] if ok else None)


def report(root, summary, expected, limit=12):
    from decision_dataset import target
    from feedback_store import ledger, window

    day, seen = summary["day"], summary["seen"]
    if day > expected:
        raise ValueError("future report")
    grouped = defaultdict(list)
    for row in ledger(Path(root) / "feedback_v1", day, seen, limit=limit, horizons=(1,)):
        grouped[row["day"]].append(row)
    result = {}
    for key, rows in sorted(grouped.items(), reverse=True):
        source, session = rows[0]["source"], rows[0]["target"]
        if session != window(key, 1)[0] or source not in ("TRUE_FORWARD", "ARCHIVED_DECISION", "LATE"):
            raise ValueError("wrong target or provenance")
        if key == day and rows[0]["run"] != summary["run"]:
            raise ValueError("different run")
        items = []
        for r in snapshot(rows):
            items.append(item(r, target(r, 1, seen) or {}, session, expected))
        result[key] = dict(source=source, target=session, rows=items)
    return result


def stats(rows):
    valid = [r for r in rows if r["hit"] is not None]
    return (sum(r["hit"] for r in valid), len(valid),
            sum(r["net"] for r in valid) / len(valid) if valid else None)


def prices(day):
    """Use the same THB and unadjusted index sources, never an intraday price."""
    from datetime import date, timedelta
    from math import isfinite
    from bist_daily import download
    from feedback_store import utc
    import yfinance as yf

    bulletin = download(day)
    end = (date.fromisoformat(day) + timedelta(days=1)).isoformat()
    index = yf.Ticker("XU100.IS").history(start=day, end=end, auto_adjust=False, actions=False, timeout=6)
    if len(index) != 1 or index.index[0].date().isoformat() != day:
        raise ValueError("unmatched benchmark")
    quote = [float(index[key].iloc[0]) for key in ("Open", "Close")]
    if not all(isfinite(q) and q > 0 for q in quote):
        raise ValueError("invalid index value")
    return dict(bulletin, benchmark=quote, seen=utc())


def late_check(root, day, group, expected, market):
    """An isolated price check for a missing report. Do not write or train."""
    from decision_dataset import target
    from feedback_store import read, measure, window, instant
    from market_rules import completed_session
    session = group["target"]
    folder = Path(root) / "feedback_v1"
    if (session > expected or session != window(day, 1)[0] or market["day"] != session
            or session > completed_session(instant(market["seen"]))
            or group["source"] not in ("TRUE_FORWARD", "ARCHIVED_DECISION")
            or any(r["status"] != "MISSING" for r in group["rows"])
            or (folder / f"outcome-{day}-01.json.gz").exists()):
        raise ValueError("not an unresolved closed session")
    pred = read(folder / f"prediction-{day}.json.gz")
    ranked = snapshot(pred["rows"])
    if (pred["day"] != day or pred["target"] != session or pred["evidence"] != group["source"]
            or pred["strategy"] != "BASE-3"
            or [r["symbol"] for r in ranked] != [r["symbol"] for r in group["rows"]]):
        raise ValueError("unmatched list")
    checked = []
    for r in ranked:
        y = measure(r, [session], {session: market})
        y["available"] = market["seen"]
        row = dict(r, day=day, target=session, source=pred["evidence"], recorded=pred["recorded"],
                   cutoff=pred["cutoff"], outcomes={1: y})
        checked.append(item(r, target(row, 1, market["seen"]) or {}, session, expected))
    return checked


def show(root, read, expected):
    import streamlit as st
    from table_view import dataframe
    from ui_kit_xtony import pct, short_date
    import logging

    summary = read("feedback.json")
    st.subheader("BASE-3 kontrolü · İlk 5 hissenin sonuçları")
    if not summary or read("feedback_error.json"):
        st.warning("Sonuç dosyası doğrulanamadı. Eksik fiyatlar getiriye katılmadı.")
        return
    try:
        records = report(root, summary, expected)
    except (OSError, EOFError, ValueError, KeyError, IndexError, TypeError):
        logging.exception("Invalid first-five data")
        st.warning("Tahmin ve sonuç dosyaları eşleşmedi. Getiri gösterilemiyor.")
        return
    if not records:
        st.info("Henüz tarihli liste yok.")
        return
    if summary["day"] < expected:
        st.warning(f"Son yayımlanan liste {short_date(summary['day'])}. {short_date(expected)} kapanış raporu eksik.")
    dates = list(records)
    default = result_day(records, expected)
    day = st.selectbox("Liste tarihi", dates, index=dates.index(default),
                       format_func=short_date, key="five_day")
    group = records[day]
    kind = {"ARCHIVED_DECISION": "Geçmiş kayıt", "LATE": "Geç kayıt",
            "TRUE_FORWARD": "Zamanında kaydedilen liste"}[group["source"]]
    st.caption(f"{kind} · Ölçüm {short_date(group['target'])} · İlk 3 ana seçim, 4 ve 5 takip.")
    rows = group["rows"]
    if not rows:
        st.info("Bu tarihte seçim kriterlerini geçen hisse yok.")
        return
    provisional = None
    if (group["target"] <= expected and group["source"] != "LATE"
            and all(r["status"] == "MISSING" for r in rows)
            and not (Path(root) / "feedback_v1" / f"outcome-{day}-01.json.gz").exists()):
        try:
            fetch = st.cache_data(ttl=1800, max_entries=8, show_spinner=False)(prices)
            with st.spinner("Tarihli BIST bülteni ve endeks kontrol ediliyor…"):
                market = fetch(group["target"])
                rows = late_check(root, day, group, expected, market)
            provisional = market
        except Exception:
            logging.exception("Late price verification unavailable")
            st.caption("Bülten ve endeks birlikte doğrulanamadı. Kayıtlı sonuçlar için önceki bir liste tarihini seç.")
    if provisional:
        from feedback_store import instant
        from market_rules import TZ
        checked = instant(provisional['seen']).astimezone(TZ).strftime("%d.%m.%Y %H:%M")
        st.info("Geçici fiyat kontrolü · Bu rakamlar kayıtlı performansa veya ileri sayaca eklenmedi.")
        st.caption(f"[BIST bülteni]({provisional['url']}) · XU100 açılış/kapanış (Yahoo Finance) "
                   f"{provisional['benchmark'][0]:.2f} / {provisional['benchmark'][1]:.2f} · "
                   f"Kontrol {checked} TSİ · Bülten özeti {provisional['digest'][:12]}")
    reasons = {"PENDING": "Bekliyor", "MISSING": "Veri eksik", "LOCKED": "Tek fiyat",
               "GROSS_SETTLEMENT": "Brüt takas", "CAPACITY": "Hacim yetersiz",
               "INSUFFICIENT_EVIDENCE": "Veri yetersiz", "EXIT_UNVERIFIED": "Çıkış belirsiz",
               "OPEN_UNVERIFIED": "Açılış belirsiz", "INVALID_PATH": "Fiyat geçersiz",
               "MISSING_INDEX": "Endeks eksik", "DISCONTINUITY": "Fiyat kesintisi"}
    def label(r):
        if r["hit"] is None:
            return reasons.get(r["status"], "Doğrulanamadı")
        return "İsabet" if r["hit"] else ("Endeks altı" if r["net"] > 0 else "İsabet yok")
    dataframe([{"Sıra": str(r["rank"]), "Hisse": r["symbol"].removesuffix(".IS"),
                "Net": pct(r["net"]), "BIST farkı": pct(r["excess"]).replace("%", "") + " puan"
                if r["excess"] is not None else "—", "Sonuç": label(r)}
               for r in rows], hide_index=True, width="stretch", height=42 + 36*len(rows))
    parts = []
    for title, subset in (("İlk 3", rows[:3]), ("Takip", rows[3:]),
                          ("Toplam", rows if len(rows) > 3 else [])):
        hits, n, avg = stats(subset)
        if subset:
            parts.append(f"**{title}** · {hits}/{n} isabet · Ort. {pct(avg)}" if n else f"**{title}** · Sonuç yok")
    st.markdown("　/　".join(parts))
    if provisional:
        for r in rows:
            if r["status"] == "EXIT_UNVERIFIED":
                reason = exit_detail(provisional["bars"][r["symbol"]])
                st.caption(f"{r['symbol'].removesuffix('.IS')} · {reason} Getiriye ve isabete katılmadı.")
    st.caption("İsabet için net getiri pozitif olmalı ve BIST 100’ü geçmeli. "
               "Açılıştan kapanışa iki yönde binde bir gider ve 10.000 TL işlem kapasitesi dikkate alınır. "
               "Eksik ve kısıtlı gözlemler ortalamaya girmez. Getiriler fiyat simülasyonudur.")
