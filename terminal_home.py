"""Presentation only. Read the archived snapshots, never recompute a live selection."""
import logging
import math
import sqlite3
from collections import Counter
from html import escape
from pathlib import Path

from contextlib import closing
import streamlit as st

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


def stock_grid(rows, *, intraday=False, entries=None):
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
        volume = number(ratio)+"×" if number(ratio)!="—" else "—"
        score = r.get("score")
        points = number(score,1)
        entry = '<td class="qh-entry">'+number(entries.get(r["symbol"]),0)+'</td>' if entries else ""
        width = min(max(0, score),100) if points != "—" else 0
        hit = r.get("down_hit_rate")
        resilience = "%"+number(hit*100,1) if number(hit)!="—" else "—"
        spark = '<td class="trend">'+_spark(r.get("chart") or [])+'</td>' if chart else ""
        parts.append(f"""<tr><th scope="row"><span class="qh-rank">{i:02d}</span>{code}</th>
          {spark}<td>{close}</td><td class="{tone(ret)}">{pct(ret)}</td>
          <td class="wide">{resilience}</td><td class="wide">{volume}</td>
          <td><span class="qh-bar"><i style="width:{width:.1f}%"></i></span>{points}</td>{entry}</tr>""")
    return f"""<div class="qh qh-table"><table aria-label="Radar sıralaması">
      <thead><tr><th>Hisse</th>{trend}<th>{price} ₺</th><th>Günlük</th>
      <th class="wide">Düşüşte pozitif</th><th class="wide">Hacim</th><th>{'Seçim' if entries else 'Puan'}</th>{'<th>Giriş</th>' if entries else ''}</tr></thead>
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
        <div class="qh-head">{symbol} neden seçildi?<small>{number(item.get('score'),1)} / 100</small></div>
        <div class="qh-reasons">{labels}</div>
        <small>Fark, hissenin getirisi ile BIST 100 getirisi arasındadır. Düşüş günleri önceki 60 seanstan,
        hacim ortalaması önceki 20 seanstan alınır.</small>{alert}</div>"""


def open_radar(name):
    st.session_state.xt_navigation = "Hisse Radar"
    st.session_state.v982_radar = name


def open_records():
    st.session_state.xt_navigation = "Araştırma"
    st.session_state.qh_research = "Karar denetimi"
    st.session_state.feedback_part = "Mutabakat"


def dashboard(expected, health, history, latest, read):
    rows = recent(history, read("league.json"), len(history.get("baskets", [])))
    done = [r for r in rows if r["net"] is not None]
    from decision_watch_view import account_card, alerts, verified, open_watch
    watch = verified(read, expected) if verified_report(health, latest, expected) else {}
    last = account_card(watch)
    valid = current_close(latest, expected)
    frame = index_frame(latest) if valid else None
    if valid:
        st.html(f'<div class="qh qh-hero">{market_card(latest,frame)}{last}</div>')
        from learning_view import brief
        entries = brief(read, latest, expected, watch)
        if done:
            row = done[0]
            day = short_date(row["execution"], False)
            with st.expander(f"Arşiv · {day} · Tek seanslık sepet {pct(row['net'])}"):
                st.html(f'<div class="qh">{result_card(row)}</div>')
                st.caption("Arşivdeki son tam sepet tüm adaylara eşit ağırlık verir. "
                           "Karttaki sanal hesap aynı günün özgün defteridir. Üstteki beş seanslık "
                           "hesap 100.000 TL ile yeniden başlar ve işlem kısıtlarını içerir.")
        warning = alerts(watch)
        if warning:
            st.html(warning)
        with st.container(horizontal=True, gap="small"):
            if watch:
                st.button("Sınır adayları ve işlem kontrolleri", on_click=open_watch,
                          key="xt_watch_open", width="stretch")
            st.button("Kayıtlar ve mutabakat", on_click=open_records,
                      key="xt_records_open", width="stretch")
        candidates = latest.get("candidates") or []
        matched = verified_report(health, latest, expected)
        fresh = (health if matched else {}).get("fresh", latest.get("fresh_equities"))
        count = latest.get("requested")
        total = f'{int(fresh)} / {int(count)} hisse güncel' if fresh is not None and count else ''
        signal = next((r for r in rows if r["signal"] == expected), None)
        status = ("İlk ölçüm " + short_date(signal["execution"],False)
                  if signal and signal["status"] == "PENDING" else short_date(expected,False)+" kapanışı")
        title = f"""<div class="qh qh-title"><div>Kapanış radarı <span>{len(candidates)}</span></div>
                  <small>{escape(total)} <b>·</b> {status}</small></div>"""
        st.html(title+(stock_grid(candidates[:7], entries=entries) if candidates else ''))
        if not candidates:
            st.caption("Bu kapanışta seçim kriterlerini geçen hisse yok.")
        else:
            tail = "İlk 7 hisse gösteriliyor. " if len(candidates)>7 else ""
            st.caption(tail+("Seçim ana sıralamadır. Giriş 0–100 arası araştırma puanıdır. İşlem koşulları ayrıca denetlenir." if entries else "Günlük değişim önceki kapanışa göredir. Puan yalnızca adayların sıralamasını gösterir."))
    else:
        st.warning(f"{short_date(expected)} kapanış raporu bekleniyor. Önceki listelere arşivden ulaşabilirsin.")
        st.html(f'<div class="qh">{last}</div>')
    with st.container(horizontal=True, key="qh_actions", gap="small"):
        st.button("Hisseleri incele" if valid else "Arşivi aç",
                  on_click=open_radar, args=("Kapanış Radarı" if valid else "Öneri Arşivi",),
                  key="xt_radar_open", type="primary", width="stretch")
        st.button("Seçim günlüğü", on_click=switch, key="xt_review_open", width="stretch")
    return frame, done


def overlap(cohort):
    """Group equal symbol sets once. Ignore rank, account size and order fills."""
    choices = cohort.get("strategies", {})
    groups = Counter(tuple(sorted(set(v))) for v in choices.values() if v)
    active = sum(groups.values())
    common, n = groups.most_common(1)[0] if groups else ((), 0)
    return dict(day=cohort["session"], accounts=len(choices), active=active, sets=len(groups),
                common=common, n=n, groups=groups)


def portfolio_summary(league, history):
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
        st.markdown(f"**{names}**  ·  {s['active']} stratejinin {s['n']} tanesi bu sepeti seçti.")
    st.caption("Aynı hisseler farklı sırada seçilse de tek sepet sayılır. Ağırlıklar ve gerçekleşen sanal işlemler farklı olabilir.")
    with st.expander("Sepetler ve tekrar sayıları"):
        day = st.selectbox("Kapanış", [x["day"] for x in stats], format_func=short_date, key="qh_day")
        group = next(x for x in stats if x["day"]==day)
        if group["active"]:
            st.dataframe([{"Hisseler":" · ".join(t.removesuffix(".IS") for t in basket),
                           "Strateji":n, "Seçimlerdeki payı": "%"+number(100*n/group["active"],1)}
                          for basket,n in group["groups"].most_common()], hide_index=True, width="stretch")
        else:
            st.caption("Bu seansta seçim yok.")
    st.subheader("Ana sanal hesap")
    rows = recent(history, league, 12)
    st.caption("Sepet tüm adayları eşit ağırlıkla ölçer. Sanal hesap en fazla üç hisseye, risk sınırları içinde pay ayırır.")
    if rows:
        st.dataframe([{"İşlem günü":short_date(x["execution"]), "Sanal hesap":pct(x["paper"]),
                       "Tüm sepet":pct(x["net"]), "BIST 100":pct(x["benchmark"])}
                      for x in rows], hide_index=True, width="stretch")
    st.button("Lotları ve sonuçları incele", on_click=switch, key="qh_book")


UI_VERSION = "9.9.0"
