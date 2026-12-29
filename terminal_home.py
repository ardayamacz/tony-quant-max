"""Presentation only. Read the archived snapshots, never recompute a live selection."""
import logging
import math
import sqlite3
from collections import Counter
from html import escape
from pathlib import Path

from contextlib import closing
import streamlit as st
from table_view import dataframe

from market_rules import completed_session
from radar_review import recent
from radar_review_view import switch
from ui_kit_xtony import _icon, _spark, number, pct, short_date, tone

DB = Path(__file__).resolve().parent / "data" / "market.sqlite"


def current_close(record, day):
    return record.get("status") in ("CANDIDATES","NO_QUALIFYING_CANDIDATES") and record.get("session")==day


NAV = {"Genel Bakış": "Özet", "Hisse Radar": "Hisseler",
       "Portföyler": "Sonuçlar", "Diğer": "Diğer"}
EXTRAS = {"Araştırma": "Araştırma ve geçmiş testler", "Sistem": "Veri durumu ve hatalar"}


def verified_report(health, report, expected):
    return bool(current_close(report, expected) and health.get("as_of") == expected
                and report.get("generated_utc")
                and report["generated_utc"] == health.get("radar_generated"))


def header(expected, health, latest):
    st.html("<style>" + Path(__file__).with_name("terminal_home.css").read_text(encoding="utf-8") + "</style>")
    current = current_close(latest, expected)
    ok = verified_report(health, latest, expected) and health.get("status") == "OK"
    if not current:
        status = "Rapor bekleniyor"
    elif ok:
        status = "Kontroller geçti"
    elif health.get("status") == "PARTIAL" and verified_report(health, latest, expected):
        status = "Kısmi doğrulama"
    else:
        status = "Kontrol bekleniyor"
    mark = _icon("0 0 34 32", '<path fill="#50e4b4" d="M0 2h10l8 11-5 7zM20 10l6-8h8L24 16z"/>'
                 '<path fill="#edf4fa" d="M0 30l10-13 4 6-5 7zM16 21l5-7 13 16H24z"/>')
    st.html(f"""<div class="qh qh-brand"><div>{mark}XTONY<span>QUANT MAX</span><small class="qh-version">{UI_VERSION}</small></div>
    <div class="qh-status"><time>{short_date(expected)}</time>
    <span class="{'ok' if ok else 'warn'}">{status}</span></div></div>""")
    if st.session_state.get("xt_navigation") in EXTRAS:
        st.session_state.xt_more = st.session_state.xt_navigation
        st.session_state.xt_navigation = "Diğer"
    section = st.radio("Ana menü", list(NAV), format_func=NAV.get, horizontal=True,
                       label_visibility="collapsed", key="xt_navigation", width="stretch")
    if section == "Diğer":
        return st.selectbox("Bölüm", list(EXTRAS), format_func=EXTRAS.get, key="xt_more")
    return section


@st.cache_data(show_spinner=False, max_entries=4)
def _read_index(path, session, revision):
    # Same fields and validity conditions as overview_xtony. Avoid importing pandas on the home page.
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        data = db.execute("""SELECT day,open,high,low,close,adj_close FROM bars
             WHERE symbol='XU100.IS' AND day<=? AND source NOT LIKE '%SYNTHETIC%'
             ORDER BY day DESC LIMIT 380""", (session,)).fetchall()
    return tuple(reversed(data))


def _closes(frame):
    if not isinstance(frame,tuple):
        return tuple(zip(frame.index,frame.close))
    return tuple((r[0],r[4]) for r in frame)


def index_frame(report):
    """Require the exact date and agreement to 1 bp with the close report."""
    try:
        day = report["session"]
        frame = _read_index(str(DB), day, DB.stat().st_mtime_ns)
        if isinstance(frame, tuple):
            valid = (len(frame)>=60 and frame[-1][0]==day
                     and all(x[0]<y[0] for x,y in zip(frame,frame[1:]))
                     and all(isinstance(v,(int,float)) and math.isfinite(v) and v>0
                             for row in frame for v in row[1:]))
        else:
            from overview_xtony import usable
            valid = usable(frame, day)
        if valid:
            (a,b) = _closes(frame)[-2:]
            if math.isclose(float(b[1]/a[1]-1), float(report["market_return"]), abs_tol=.0001):
                return frame
    except (sqlite3.Error, KeyError, TypeError, ValueError, OSError):
        logging.warning("Cannot match closing series to radar", exc_info=True)
    return None


def index_line(series):
    values = list(series)
    lo, hi = min(values), max(values)
    ink = "#58e0b5" if values[-1] >= values[0] else "#ff898b"
    xy = [(3 + i*553/(len(values)-1), 46 if hi==lo else 82 - 72*(v-lo)/(hi-lo))
          for i,v in enumerate(values)]
    path = "M" + " L".join(f"{x:.1f},{y:.1f}" for x,y in xy)
    x, y = xy[-1]
    svg = f"""<defs><linearGradient id="wash" x1="0" x2="0" y1="0" y2="1">
        <stop stop-color="{ink}" stop-opacity=".27"/><stop offset="1" stop-color="{ink}" stop-opacity=".005"/>
        </linearGradient></defs>
        <path d="M2 14H560M2 47H560M2 80H560" fill="none" stroke="#273436" stroke-dasharray="3 5"/>
        <path d="{path} L556,94 L3,94Z" fill="url(#wash)"/>
        <path d="{path}" fill="none" stroke="{ink}" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>
        <circle cx="{x}" cy="{y}" r="7" fill="{ink}" fill-opacity=".15"/>
        <circle cx="{x}" cy="{y}" r="3.3" fill="{ink}"/>"""
    return _icon("0 0 564 94", svg, f"BIST 100 son {len(series)} kapanış. En düşük {number(lo)}, en yüksek {number(hi)}.")


def market_card(latest, frame):
    move = latest.get("market_return")
    label = short_date(latest["session"], False)
    if frame is None:
        return f"""<div class="qh-card"><div class="qh-head">BIST 100 <small>{label}</small></div>
        <div class="qh-num {tone(move)}">{pct(move)}</div><div class="qh-muted">Günlük değişim</div>
        <p>Bu tarih için endeks grafiği doğrulanamadı.</p></div>"""
    days, series = zip(*_closes(frame)[-60:])
    return f"""<div class="qh-card qh-market">
        <div class="qh-head">BIST 100 <small>Son {len(series)} kapanış · <span class="{tone(series[-1]-series[0])}">{pct(float(series[-1]/series[0]-1))}</span></small></div>
        <div class="qh-numbers"><span class="qh-num">{number(float(series[-1]))}</span>
        <span class="qh-change {tone(move)}">{pct(move)}</span><small>Günlük</small></div>
        <div class="qh-line">{index_line(series)}</div>
        <div class="qh-axis"><span>{short_date(days[0],False)}</span>
        <span>{short_date(days[len(series)//2],False)}</span><span>{label}</span></div></div>"""


def result_card(row):
    if not row:
        return '<div class="qh-card"><div class="qh-head">Son sepet sonucu</div><p>İlk tam ölçüm bekleniyor.</p></div>'
    net = row["net"]
    signal, day = [short_date(row[k], False) for k in ("signal", "execution")]
    parts = [("BIST 100", pct(row["benchmark"])), ("Sanal hesap", pct(row["paper"])),
             ("Pozitif ve endeks üstü", f"{row['joint']}/{row['members']}")]
    facts = "".join(f'<div><span>{k}</span><strong>{v}</strong></div>' for k,v in parts)
    return f"""<div class="qh-card qh-result">
        <div class="qh-head">Son sepet sonucu <small>{signal} seçimi</small></div>
        <div class="qh-numbers"><span class="qh-num {tone(net)}">{pct(net)}</span>
        <small>{day} · Açılış → kapanış</small></div>
        <div class="qh-facts">{facts}</div>
        <small>Eşit ağırlıklı sepet · %0,20 işlem maliyeti dahil</small></div>"""


def watch_grid(rows, *, archived_day=None):
    """Daily display only. No replacement if the first three include a restricted name."""
    shown = rows[:5]
    if not shown:
        return ""
    body = []
    for i, row in enumerate(shown, 1):
        name = escape(row["symbol"].removesuffix(".IS"))
        group = "Ana" if i <= 3 else "Takip"
        code = "base" if i <= 3 else "extra"
        change = row.get("daily_return")
        body.append(f'<tr class="{code}"><th scope="row"><span>{i}</span>{name}</th>'
                    f'<td><b>{group}</b></td><td>{number(row.get("close_try"))}</td>'
                    f'<td class="{tone(change)}">{pct(change)}</td>'
                    f'<td>{number(row.get("score"), 1)}</td></tr>')
    title = "İlk 5 hisse" if len(shown) == 5 else f"{len(shown)} aday"
    subtitle = ("Arşiv · " + short_date(archived_day)) if archived_day else "Günlük kapanış"
    measure = "Seçim günü" if archived_day else "Günlük"
    return (f'<div class="qh qh-five"><div class="qh-head">{title}'
            f'<small>{subtitle}</small></div>'
            '<table aria-label="Günlük ilk beş"><thead><tr><th>Hisse</th><th>Grup</th>'
            f'<th>Kapanış ₺</th><th>{measure}</th><th>Puan</th></tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table>'
            '<p>İlk 3 ana seçim. 4 ve 5 yalnızca takipte. Günlük değişim, seçim öncesi fiyat hareketidir.</p></div>')


def stock_grid(rows, *, intraday=False, entries=None, warnings=()):
    # Never re-sort displayed candidates by their realized outcome or chart.
    chart = not intraday and any(r.get("chart") for r in rows)
    price = "Fiyat" if intraday else "Kapanış"
    trend = '<th class="trend">20 seans</th>' if chart else ""
    parts = []
    for i, r in enumerate(rows,1):
        code = escape(str(r.get("symbol","—")).removesuffix(".IS"))
        close = number(r.get("price" if intraday else "close_try"))
        ret = r.get("daily_return")
        ratio = r.get("volume_ratio")
        volume = number(ratio)+"x" if number(ratio)!="—" else "—"
        low = r.get("symbol") in warnings and volume != "—" and ratio < 1
        score = r.get("score")
        points = number(score,1)
        entry = '<td class="qh-entry">'+number(entries.get(r["symbol"]),0)+'</td>' if entries else ""
        width = min(max(0, score),100) if points != "—" else 0
        hit = r.get("down_hit_rate")
        resilience = "%"+number(hit*100,1) if number(hit)!="—" else "—"
        spark = '<td class="trend">'+_spark(r.get("chart") or [])+'</td>' if chart else ""
        parts.append(f"""<tr><th scope="row"><span class="qh-rank">{i:02d}</span>{code}</th>
          {spark}<td>{close}</td><td class="{tone(ret)}">{pct(ret)}</td>
          <td class="wide">{resilience}</td><td class="qh-vol{' low' if low else ''}">{volume}</td>
          <td><span class="qh-bar"><i style="width:{width:.1f}%"></i></span>{points}</td>{entry}</tr>""")
    return f"""<div class="qh qh-table"><table aria-label="Radar sıralaması">
      <thead><tr><th>Hisse</th>{trend}<th>{price} ₺</th><th>Günlük</th>
      <th class="wide">Düşüşte pozitif</th><th>Hacim</th><th>{'Seçim' if entries else 'Puan'}</th>{'<th>Giriş</th>' if entries else ''}</tr></thead>
      <tbody>{''.join(parts)}</tbody></table></div>"""


def candidate_brief(item):
    """Explain the cut-off snapshot, never the next day's move."""
    from radar_review_view import risk_notes
    symbol = escape(str(item["symbol"]).removesuffix(".IS"))
    day, month, hit, n, vol = (item.get(k) for k in (
        "daily_excess","relative_20","down_hit_rate","down_sessions","volume_ratio"))
    if any(number(v)=="—" for v in (day, month, hit, n, vol)) or n<=0:
        return ""
    if not (0 <= hit <= 1 and n == int(n) and math.isclose(hit*n,round(hit*n),abs_tol=.01)):
        return ""
    facts = [
        ("Günlük BIST farkı", number(100*day)+" puan"),
        ("20 seanslık fark", number(100*month)+" puan"),
        ("Düşüşte pozitif", f"{round(hit*n)} / {int(n)} gün"),
        ("Göreli hacim", number(vol)+"×"),
    ]
    labels = "".join(f"<div><small>{title}</small><strong>{value}</strong></div>"
                     for title,value in facts)
    note = risk_notes(item)
    alert = f'<div class="qh-alert">İzlenecek nokta · {escape(note)}</div>' if note != "—" else ""
    return f"""<div class="qh qh-card qh-pick">
        <div class="qh-head">{symbol} neden seçildi?<small class="qh-score">{number(item.get('score'),1)} / 100</small></div>
        <div class="qh-reasons">{labels}</div>
        <small>Farklar BIST 100’e göre. Düşüş günleri son 60, hacim ortalaması önceki 20 seansa ait.</small>{alert}</div>"""


def open_radar(name):
    st.session_state.xt_navigation = "Hisse Radar"
    st.session_state.v982_radar = name


def period_picker():
    options = ("Günlük", "Haftalık", "Aylık")
    # A separate value survives Streamlit's widget cleanup on other pages.
    last = st.session_state.get("xt_period_choice", "Günlük")
    choice = st.radio("Öneri dönemi", options, index=options.index(last) if last in options else 0,
                      key="qh_period", horizontal=True, label_visibility="collapsed", width="stretch")
    st.session_state["xt_period_choice"] = choice
    return choice


FACTOR_NAMES = {
    "relative_5": "5 seanslık göreli güç", "ema5_20": "EMA 5/20",
    "volume_ratio": "Göreli hacim", "pullback": "Geri çekilme",
    "relative_20": "20 seanslık göreli güç", "ema20_50": "EMA 20/50",
    "down_hit_rate": "Düşüş dayanıklılığı", "low_volatility": "Düşük oynaklık",
}


def period_report(choice, root, now):
    from recommendation_periods import PERIODS
    from horizon_shadow import FIRST, PROFILES, active
    from market_rules import TZ

    kind = PERIODS[choice]
    try:
        span, book = active(root, kind, now)
    except (OSError, ValueError, TypeError, KeyError, EOFError):
        logging.exception("Horizon verification failed")
        st.warning("Dönem kaydı veya işlem takvimi doğrulanamadı.")
        return
    first, last, source, renewal = (short_date(span[k], year=k != "first")
                                    for k in ("first", "last", "source", "renewal"))
    if span["first"] < FIRST:
        note = f"KAYIT YOK · İlk bağımsız liste için {short_date(FIRST)} bekleniyor."
    elif now.astimezone(TZ).date().isoformat() < span["first"]:
        note = f"İlk işlem günü {short_date(span['first'])}."
    elif book is None:
        note = f"KAYIT YOK · {source} dönem kararı eksik. Yenileme {renewal}."
    else:
        note = f"{source} kapanışı · Yenileme {renewal}"
    factors = " · ".join(FACTOR_NAMES[k] for k in PROFILES[kind])
    st.html(f'<div class="qh qh-period" data-period="{choice}"><strong>{first} – {last}</strong>'
            f'<span>SHADOW / ARAŞTIRMA</span><small>{note}</small><small>{factors}</small></div>')
    if not book:
        return
    picks = sorted((r for r in book["rows"] if r["selected"]),key=lambda r:r["rank"])
    if not picks:
        st.caption("Bu dönem giriş ve risk koşullarını birlikte geçen hisse yok.")
    else:
        st.html(stock_grid([dict(r,close_try=r["signal_close"]) for r in picks],
                           entries={r["symbol"]:r["entry"] for r in picks}))
    last_mark = book["latest"]
    if not last_mark:
        status = "PENDING" if completed_session(now) < span["first"] else "KAYIT YOK"
        st.caption("İlk kapanış sonucu · " + status)
    else:
        from feedback_view import tr
        updates = {r["symbol"]:r for r in last_mark["rows"]}
        lines = []
        for pick in picks:
            r = updates[pick["symbol"]]
            text = (f'{pct(r["net"])} net · {pct(r["drawdown"])} düşüş' if r["net"] is not None
                    else f'KAYIT YOK · {tr(r["status"])}')
            lines.append(pick["symbol"].removesuffix(".IS")+" · "+text)
        state = "Dönem sonu" if last_mark["status"]=="CLOSED" else "PENDING · Ara sonuç"
        if last_mark["day"] < min(completed_session(now),span["last"]):
            state += " · Son kapanış KAYIT YOK"
        st.caption("  \n".join([short_date(last_mark["day"])+" · "+state]+lines))
    return book


def period_details(book, now):
    import pandas as pd
    from feedback_view import tr
    from learning_view import REASONS

    picks = {r["symbol"]:r for r in sorted(book["rows"],key=lambda r:r["rank"] or 10**6) if r["selected"]}
    if picks:
        topics = ["Seçim gerekçesi","Grafik ve göstergeler"]
        for key, options in (("qh_stock",picks),("qh_topic",topics)):
            if key in st.session_state and st.session_state[key] not in options:
                del st.session_state[key]
        a,b = st.columns([1,2])
        symbol = a.selectbox("Hisse", list(picks), format_func=lambda s:s.removesuffix(".IS"), key="qh_stock")
        topic = b.selectbox("İnceleme",topics,key="qh_topic")
        r = picks[symbol]
        if topic == topics[0]:
            parts = " · ".join(f"{FACTOR_NAMES[k]} {number(r['points'][k],1)}" for k in book["factors"])
            st.caption(f"Seçim puanının bileşenleri · {parts}")
            st.caption("Her bileşen %25 ağırlıklı. Giriş için en az 50 puan ve risk onayı aranır.")
        else:
            import chart_xtony
            chart_xtony.chart_view(dict(symbol=symbol,ohlcv=book["charts"][symbol]),book["span"]["source"],archive=True)
    last = book["latest"] or {}
    updates = {r["symbol"]:r for r in last.get("rows",[])}
    empty = "PENDING" if not last and completed_session(now)<book["span"]["first"] else "KAYIT YOK"
    def ret(row,key):
        return pct(row[key]) if row.get(key) is not None else empty
    codes = {**{k.upper():v for k,v in REASONS.items()}, "PRIOR_HIGH_DISTANCE":"Zirve mesafesi",
             "ENTRY_TIMING":"Giriş puanı", "RANK_BELOW_TOP3":"Kontenjan",
             "DATA_MISSING":"Eksik veri", "SINGLE_PRICE":"Tek fiyat", "REGIME":"Rejim"}
    rows=[]
    for r in sorted(book["rows"],key=lambda x:(not x["selected"],x["rank"] or 10**6,x["symbol"])):
        y=updates.get(r["symbol"],{})
        rows.append({"Hisse":r["symbol"].removesuffix(".IS"),
            "Karar":"Seçildi" if r["selected"] else " · ".join(codes.get(k,tr(k)) for k in r["reasons"]),
            "Sıra": str(r["rank"]) if r["rank"] else "KAYIT YOK",
            "Seçim":number(r["score"],1) if r["score"] is not None else "KAYIT YOK",
            "Giriş":number(r["entry"],0) if r["entry"] is not None else "KAYIT YOK",
            "Sonuç":tr(y.get("status",empty)), "Brüt":ret(y,"gross"),"Net":ret(y,"net"),
            "Düşüş":ret(y,"drawdown"),"BIST farkı":ret(y,"benchmark_gap"),"TLREF farkı":ret(y,"tlref_gap"),
            "Maliyet":ret(y,"cost"),"5 bp kaymalı net":ret(y,"net_5bps")})
    with st.expander("Detaylar ve CSV"):
        st.caption("İlk açılıştan izlenen kapanışa kadar. Elenenlerde sonuçlar varsayımsaldır. "
                   "Her yönde 10 baz puan komisyon. Ek 5 baz puan kayma yalnızca senaryodur.")
        frame=pd.DataFrame(rows)
        dataframe(frame,hide_index=True,width="stretch")
        st.download_button("CSV indir",frame.to_csv(index=False,sep=";").encode("utf-8-sig"),
                           f"{book['kind']}-{book['span']['first']}.csv",mime="text/csv")


def archived_home(root, read, expected):
    """Use the sealed report, never a stale latest.json, replay or rescan."""
    from datetime import date
    from first_five import snapshot
    from feedback_store import instant, read as frozen
    if not root:
        return None
    try:
        summary = read("feedback.json")
        day = date.fromisoformat(summary["day"]).isoformat()
        if day >= expected:
            return None
        p = frozen(Path(root) / "feedback_v1" / f"prediction-{day}.json.gz")
        if (p["day"] != day or p["strategy"] != "BASE-3" or p["run"] != summary["run"]
                or p["evidence"] != summary["evidence"]
                or p["evidence"] not in ("TRUE_FORWARD", "ARCHIVED_DECISION")
                or completed_session(instant(p["cutoff"])) != day
                or not instant(p["cutoff"]) <= instant(p["recorded"]) <= instant(summary["seen"])):
            return None
        rows = [dict(symbol=r["symbol"], score=r["score"], close_try=r["features"]["close_try"],
                     daily_return=r["features"]["daily_return"]) for r in snapshot(p["rows"])]
        return dict(session=day, market_return=p["market"], candidates=rows)
    except (OSError, EOFError, KeyError, ValueError, TypeError, AttributeError):
        logging.warning("Cannot link archived dashboard to a sealed close", exc_info=True)
        return None


def pending_close(expected, root, read, *, cards=False):
    from decision_watch_view import verified, account_card
    past = archived_home(root, read, expected)
    if not past:
        st.warning(f"{short_date(expected)} kapanışı henüz doğrulanmadı. Sonuçlar bölümünde kayıt durumunu inceleyebilirsin.")
        return
    day = past["session"]
    st.warning(f"{short_date(expected)} kapanış raporu eksik. Aşağıda {short_date(day)} tarihli son kayıt gösteriliyor.")
    if past["candidates"]:
        st.html(watch_grid(past["candidates"], archived_day=day))
    else:
        st.info(f"{short_date(day)} arşivinde seçim kriterlerini geçen hisse yok.")
    if cards:
        market = market_card(past, index_frame(past))
        account = account_card(verified(read, day))
        st.html(f'<div class="qh qh-hero">{market}{account}</div>')
    st.caption("Hisselerin sonraki seanstaki getirilerini Sonuçlar’da görebilirsin.")


def pending_note(watch, summary, candidates):
    """Show the target of a verified, unscored forward list only."""
    day=watch.get("day")
    rows=watch.get("latest") or []
    forward=summary.get("forward") or {}
    if (not day or not rows or summary.get("evidence")!="TRUE_FORWARD"
            or type(forward.get("paired")) is not int or forward["paired"]<0
            or any(not watch.get(k) or watch[k]!=summary.get(k) for k in ("day","run","seen"))
            or day not in forward.get("pending",[])
            or [r.get("symbol") for r in rows]!=[r.get("symbol") for r in candidates[:3]]):
        return ""
    from feedback_store import window
    target=window(day,1)[0]
    if any(r.get("target")!=target for r in rows):
        return ""
    return (f'{short_date(day, False)} kapanışında kaydedildi · {short_date(target, False)} sonucu bekleniyor. '
            f'İleri testte eşleşen gün sayısı {forward["paired"]}/60.')


def dashboard(expected, health, latest, read, *, root=None, now=None):
    from decision_watch_view import account_card, alerts, verified

    watch = verified(read, expected) if verified_report(health, latest, expected) else {}
    account = account_card(watch)
    if current_close(latest, expected):
        market = market_card(latest, index_frame(latest))
        st.html(f'<div class="qh qh-hero">{market}{account}</div>')
    choice = period_picker()
    if choice in ("Haftalık", "Aylık"):
        book = period_report(choice, root, now)
        if not book:
            return
    elif current_close(latest, expected):
        warning = alerts(watch)
        if warning:
            st.html(warning)
        candidates = latest.get("candidates") or []
        if candidates:
            st.html(watch_grid(candidates))
            note = pending_note(watch, read("feedback.json"), candidates)
            if note:
                st.caption(note)
        else:
            st.caption("Bu kapanışta kriterleri geçen hisse yok.")
    else:
        pending_close(expected, root, read, cards=True)
    archive = choice == "Günlük" and not current_close(latest, expected)
    st.button("Son listeyi arşivde aç" if archive else "Hisseleri incele", on_click=open_radar,
              args=("Öneri Arşivi" if archive else "Kapanış Radarı",),
              key="xt_radar_open", type="primary", width="stretch")


def overlap(cohort):
    """Group equal symbol sets once. Ignore rank, account size and order fills."""
    choices = cohort.get("strategies", {})
    groups = Counter(tuple(sorted(set(v))) for v in choices.values() if v)
    active = sum(groups.values())
    common, n = groups.most_common(1)[0] if groups else ((), 0)
    return dict(day=cohort["session"], accounts=len(choices), active=active, sets=len(groups),
                common=common, n=n, groups=groups)


def visible_session(row, completed):
    """Hide only future placeholders in this view. Keep gaps and any partial result."""
    return not (
        row["status"] == "PENDING" and row["execution"] > completed
        and all(row[key] is None for key in ("paper", "net", "benchmark"))
    )


def portfolio_summary(league, history, completed):
    cohorts = sorted(league.get("cohorts", []), key=lambda x:x["session"], reverse=True)
    if not cohorts:
        st.info("Sanal hesaplar için henüz seçim kaydı yok.")
        return
    stats = [overlap(c) for c in cohorts]
    s = stats[0]
    from ui_kit_v982 import render_kpi_strip
    st.subheader("Ana sanal hesap")
    rows = [row for row in recent(history, league, 12) if visible_session(row, completed)]
    st.caption("Sepet eşit ağırlıklıdır. Sanal hesap en fazla üç hisse tutar.")
    if rows:
        dataframe([{"İşlem günü":short_date(x["execution"]), "Sanal hesap":pct(x["paper"]),
                       "Tüm sepet":pct(x["net"]), "BIST 100":pct(x["benchmark"])}
                      for x in rows], hide_index=True, width="stretch")
    st.button("İşlem günlüğünü aç", on_click=switch, key="qh_book")
    with st.expander("Araştırma hesaplarını karşılaştır"):
        st.caption(f"{short_date(s['day'])} kapanışı · Sanal portföyler")
        render_kpi_strip([dict(label=key, value=str(value)) for key,value in (
            ("Strateji",s["accounts"]), ("Seçim yapan",s["active"]), ("Farklı sepet",s["sets"]),
            ("Seçim yapmayan",s["accounts"]-s["active"]))])
        if s["active"]:
            names = " · ".join(x.removesuffix(".IS") for x in s["common"])
            st.markdown(f"**{names}**  ·  {s['n']}/{s['active']} strateji")
        st.caption("Aynı hisseler tek sepet sayılır. Ağırlıklar ve işlemler değişebilir.")
        if stats:
            day = st.selectbox("Kapanış", [x["day"] for x in stats], format_func=short_date, key="qh_day")
            group = next(x for x in stats if x["day"]==day)
            if group["active"]:
                dataframe([{"Hisseler":" · ".join(t.removesuffix(".IS") for t in basket),
                               "Strateji":n, "Seçimlerdeki payı": "%"+number(100*n/group["active"],1)}
                              for basket,n in group["groups"].most_common()], hide_index=True, width="stretch")
            else:
                st.caption("Bu seansta seçim yok.")


UI_VERSION = "9.12.3"
