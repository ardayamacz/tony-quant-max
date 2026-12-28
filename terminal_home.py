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

from radar_review import recent
from radar_review_view import switch
from ui_kit_xtony import _icon, _spark, number, pct, short_date, tone

DB = Path(__file__).resolve().parent / "data" / "market.sqlite"


def current_close(record, day):
    return record.get("status") in ("CANDIDATES","NO_QUALIFYING_CANDIDATES") and record.get("session")==day


NAV = {"Genel Bakış": "Özet", "Hisse Radar": "Radar", "Araştırma": "Araştırma",
       "Portföyler": "Portföy", "Sistem": "Sistem"}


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
    return st.radio("Ana menü", list(NAV), format_func=NAV.get, horizontal=True,
                    label_visibility="collapsed", key="xt_navigation", width="stretch")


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


def period_report(choice, root, now):
    from decision_watch_view import alerts
    from recommendation_periods import PERIODS, active
    from market_rules import TZ

    try:
        span, book = active(root, PERIODS[choice], now)
    except (OSError, ValueError, TypeError, KeyError, EOFError):
        logging.exception("BASE-3 period verification failed")
        st.warning("Dönem kaydı veya işlem takvimi doğrulanamadı.")
        return
    first, last, source, renewal = (short_date(span[k], year=k != "first")
                                    for k in ("first", "last", "source", "renewal"))
    if now.astimezone(TZ).date().isoformat() < span["first"]:
        note = f"İlk işlem günü {short_date(span['first'])}."
    elif book is None:
        note = f"KAYIT YOK · {source} kapanışına ait dönem listesi bulunamadı. Yenileme {renewal}."
    else:
        note = f"{source} kapanışı · Yenileme {renewal}"
    st.html(f'<div class="qh qh-period" data-period="{choice}"><strong>{first} – {last}</strong>'
            f'<span>BASE-3</span><small>{note}</small></div>')
    if book:
        if not book["candidates"]:
            st.caption("Bu dönem için kriterleri geçen hisse yok.")
        warning = alerts(book)
        if warning:
            st.html(warning)
    return book


def dashboard(expected, health, latest, read, *, root=None, now=None):
    from decision_watch_view import account_card, alerts, flagged, verified
    from learning_view import paired

    watch = verified(read, expected) if verified_report(health, latest, expected) else {}
    account = account_card(watch)
    if current_close(latest, expected):
        market = market_card(latest, index_frame(latest))
        st.html(f'<div class="qh qh-hero">{market}{account}</div>')
    else:
        st.html(f'<div class="qh">{account}</div>')
    choice = period_picker()
    if choice in ("Haftalık", "Aylık"):
        book = period_report(choice, root, now)
        if not book or not book["candidates"]:
            return
        st.html(stock_grid(book["candidates"], warnings={r["symbol"] for r in flagged(book)}))
    elif current_close(latest, expected):
        warning = alerts(watch)
        if warning:
            st.html(warning)
        candidates = latest.get("candidates") or []
        plan = paired(read, latest, expected)
        entries = {a["symbol"]: (a.get("timing") or {}).get("entry") for a in plan.get("rows", [])}
        title = f'<div class="qh qh-title"><div>Kapanış radarı <span>{len(candidates)}</span></div></div>'
        warnings = {r["symbol"] for r in flagged(watch)}
        grid = stock_grid(candidates, entries=entries, warnings=warnings) if candidates else ""
        st.html(title + grid)
        if not candidates:
            st.caption("Bu kapanışta kriterleri geçen hisse yok.")
    else:
        st.warning(f"{short_date(expected)} kapanış raporu bekleniyor.")
    st.button("Hisseleri incele", on_click=open_radar, args=("Kapanış Radarı",),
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
    st.subheader("Stratejiler ne kadar farklı?")
    st.caption(f"{short_date(s['day'])} kapanışı · Sanal portföyler")
    render_kpi_strip([dict(label=key, value=str(value)) for key,value in (
        ("Strateji",s["accounts"]), ("Seçim yapan",s["active"]), ("Farklı sepet",s["sets"]),
        ("Seçim yapmayan",s["accounts"]-s["active"]))])
    if s["active"]:
        names = " · ".join(x.removesuffix(".IS") for x in s["common"])
        st.markdown(f"**{names}**  ·  {s['n']}/{s['active']} strateji")
    st.caption("Aynı hisseler tek sepet sayılır. Ağırlıklar ve işlemler değişebilir.")
    with st.expander("Sepetler ve tekrar sayıları"):
        day = st.selectbox("Kapanış", [x["day"] for x in stats], format_func=short_date, key="qh_day")
        group = next(x for x in stats if x["day"]==day)
        if group["active"]:
            dataframe([{"Hisseler":" · ".join(t.removesuffix(".IS") for t in basket),
                           "Strateji":n, "Seçimlerdeki payı": "%"+number(100*n/group["active"],1)}
                          for basket,n in group["groups"].most_common()], hide_index=True, width="stretch")
        else:
            st.caption("Bu seansta seçim yok.")
    st.subheader("Ana sanal hesap")
    rows = [row for row in recent(history, league, 12) if visible_session(row, completed)]
    st.caption("Sepet eşit ağırlıklıdır. Sanal hesap en fazla üç hisse tutar.")
    if rows:
        dataframe([{"İşlem günü":short_date(x["execution"]), "Sanal hesap":pct(x["paper"]),
                       "Tüm sepet":pct(x["net"]), "BIST 100":pct(x["benchmark"])}
                      for x in rows], hide_index=True, width="stretch")
    st.button("Lotları ve sonuçları incele", on_click=switch, key="qh_book")


UI_VERSION = "9.10.0"
