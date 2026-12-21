"""Dated BIST overview. Never mix the intraday tape into the close report."""
from __future__ import annotations

from market_rules import PRODUCTION
import logging
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from index_intel_xtony import analyze_index_intelligence
from market_rules import prior_session
from ui_kit_xtony import menu, number, pct, render_kpi_strip, short_date, stock_table, tone

DB = Path(__file__).resolve().parent / "data" / "market.sqlite"
VALID = {"CANDIDATES", "NO_QUALIFYING_CANDIDATES"}


def current_close(report, expected):
    return report.get("status") in VALID and report.get("session") == expected


def previous_close(archive, expected):
    """Use only an actual record from the immediately preceding trading session."""
    day = prior_session(date.fromisoformat(expected))
    record = archive.get("actual", {}).get(day)
    if isinstance(record, dict) and current_close(record, day):
        return record
    return None


def ledger_history(db_path, session):
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return pd.read_sql_query(
            """SELECT day, open, high, low, close, adj_close, volume FROM bars
               WHERE symbol=? AND day<=? AND source NOT LIKE '%SYNTHETIC%'
               ORDER BY day DESC LIMIT 380""",
            db, params=("XU100.IS", session), index_col="day"
        ).sort_index()


def usable(frame, session):
    fields = ["open", "high", "low", "close", "adj_close"]
    if frame.empty or not set(fields).issubset(frame.columns):
        return False
    return (len(frame) >= 60 and frame.index[-1] == session and frame.index.is_unique
            and frame.index.is_monotonic_increasing and np.isfinite(frame[fields]).all().all()
            and (frame[fields] > 0).all().all())


@st.cache_data(ttl=900, show_spinner=False, max_entries=6)
def index_snapshot(session, revision):
    frame = pd.DataFrame()
    if revision:
        try:
            frame = ledger_history(DB, session)
        except (sqlite3.Error, pd.errors.DatabaseError, OSError):
            logging.exception("Could not read dated index data")
    if not usable(frame, session):
        from chart_xtony import candidate_history
        frame = candidate_history("XU100.IS", session)
    if not usable(frame, session):
        return None
    return frame.close, analyze_index_intelligence(frame)


def price_chart(closes):
    # Use session positions so holidays have no invented points.
    x = list(range(len(closes)))
    y = closes.to_list()
    ticks = sorted(set(np.linspace(0, len(x)-1, 4, dtype=int).tolist()))
    span = max(max(y)-min(y), y[-1]*.002)
    bottom = min(y)-span*.10
    fig = go.Figure()
    fig.add_scatter(x=x, y=[bottom]*len(x), mode="lines", line_width=0, hoverinfo="skip")
    fig.add_scatter(
        x=x, y=y, mode="lines", line={"color":"#65e2c3", "width":2.35}, fill="tonexty",
        fillgradient={"type":"vertical", "colorscale":[[0,"rgba(101,226,195,0)"],[1,"rgba(101,226,195,.25)"]]},
        customdata=[f"{short_date(d)} · {number(v)}" for d,v in closes.items()],
        hovertemplate="%{customdata}<extra></extra>")
    fig.add_scatter(x=x[-1:], y=y[-1:], mode="markers", marker={"size":8,"color":"#8af6d7"},
                    hoverinfo="skip")
    fig.update_layout(
        height=214, margin={"l":18,"r":4,"t":9,"b":0}, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font={"color":"#a0b0c2","size":12},
        hoverlabel={"bgcolor":"#1c3440","font_color":"white"}, separators=",.",
        hovermode="x", dragmode=False, showlegend=False)
    fig.update_xaxes(range=[-.02*len(x),len(x)-1+.03*len(x)], tickvals=ticks,
                     ticktext=[short_date(closes.index[i],False) for i in ticks],
                     showgrid=False, fixedrange=True, zeroline=False, automargin=True)
    fig.update_yaxes(range=[bottom,max(y)+span*.10], gridcolor="#233340", side="right",
                     tickformat=",.0f", nticks=5, fixedrange=True, zeroline=False, automargin=True)
    return fig


def technical_details(intel):
    tech, reg = intel["technicals"], intel["regime"]
    outlook = reg.get("outlook", {})
    desc = {"POZİTİF":"Pozitif", "NEGATİF":"Negatif", "NÖTR":"Nötr"}
    with st.expander("Teknik göstergeler ve tüm seviyeler"):
        render_kpi_strip([dict(label=label,value=desc.get(outlook.get(k),"—"))
                          for k,label in (("short_5d","Kısa vade"),("medium_20d","Orta vade"),("long_200d","Uzun vade"))])
        t = tech["trend_systems"]
        cloud = {"ABOVE_CLOUD":"Bulut üstü","BELOW_CLOUD":"Bulut altı","IN_CLOUD":"Bulut içinde"}
        st.write("Supertrend", "·", ("Yukarı" if t["supertrend_bull"] else "Aşağı") if t["supertrend"] is not None else "—",
                 "　 Ichimoku ·", cloud.get(t["ichimoku_state"], "—"))
        st.caption(f'Yıllık oynaklık %{number(reg.get("annual_vol_pct"))} · '
                   f'MACD {number(tech["momentum"]["macd"])} · ATR {number(tech["volatility"]["atr_14"])}')
        rows = [{"Seviye":label, "Puan":number(r["price"]), "Uzaklık":pct(r["distance_pct"]/100),
                 "Temas":r["touches"]} for k,label in (("support","Destek"),("resistance","Direnç"))
                for r in intel["levels"].get(k,[])]
        if rows:
            st.dataframe(rows, hide_index=True, width="stretch")
        else:
            st.caption("Yeterli sayıda doğrulanmış fiyat seviyesi bulunamadı.")
        st.caption("Seviyeler geçmiş tepe ve diplerden hesaplanır. Uzaklık son kapanışa göredir.")


def render_index(latest, *, historical=False):
    session = latest["session"]
    title = "BIST 100"
    if historical:
        title += f" · {short_date(session, False)}"
    try:
        snapshot = index_snapshot(session, DB.stat().st_mtime_ns if DB.exists() else 0)
    except Exception:
        logging.exception("Benchmark snapshot unavailable")
        snapshot = None
    change = latest.get("market_return")
    if not snapshot:
        st.html(f'<div class="xt"><div class="title">{title} <span class="{tone(change)}">{pct(change)}</span></div></div>')
        st.caption("Bu kapanışa ait fiyat serisi alınamadı. Grafik ve seviyeler için veri bekleniyor.")
        return
    closes, intel = snapshot
    reg = intel.get("regime", {})
    trend = {"BULL":"Yükseliş","BEAR":"Düşüş","SIDEWAYS":"Yatay"}.get(reg.get("trend"),"Belirsiz")
    vol = {"HIGH_VOL":"Yüksek","LOW_VOL":"Düşük","NORMAL_VOL":"Normal"}.get(reg.get("volatility_state"),"Belirsiz")
    trend = "Yatay seyir" if trend == "Yatay" else f"{trend} eğilimi"
    st.html(f"""<div class="xt"><div class="flex"><span class="index-label">{title}</span>
        <span class="trend">{trend} · {vol.lower()} oynaklık</span></div>
        <div class="next"><span class="quote">{number(float(closes.iloc[-1]))}</span>
        <span class="move {tone(change)}">{pct(change)}</span> <span class="muted">günlük</span></div></div>""")
    periods = {"1 ay":1, "3 ay":3, "6 ay":6, "1 yıl":12}
    available = [k for k,n in periods.items() if len(closes) >= n*19]
    key = menu("Endeks grafiği dönemi",available,"xt_period",min(1,len(available)-1))
    start = (pd.Timestamp(session) - pd.DateOffset(months=periods[key])).date().isoformat()
    st.plotly_chart(price_chart(closes.loc[start:]), width="stretch", theme=None,
                    config={"displayModeBar":False, "scrollZoom":False}, key="xt_index_chart")
    if intel.get("status") != "OK":
        st.caption("Teknik göstergeler için yeterli veri yok.")
        return
    facts = []
    for k,label in (("support","Destek"),("resistance","Direnç")):
        levels = intel["levels"].get(k) or []
        facts.append(dict(label=label, value=number(levels[0]["price"]) if levels else "—"))
    m = intel["technicals"]["momentum"]
    facts.extend([dict(label="RSI (14)",value=number(m.get("rsi_14"))),
                  dict(label="ADX (14)",value=number(m.get("adx_14")))])
    render_kpi_strip(facts)
    technical_details(intel)


def open_radar():
    st.session_state["xt_navigation"] = "Radar"
    st.session_state["xt_radar"] = "Kapanış"


def open_archive(day):
    st.session_state["xt_navigation"] = "Radar"
    st.session_state["xt_radar"] = "Arşiv"
    st.session_state["xt_archive_target"] = day


def pending_radar(expected, previous, *, overview=False):
    st.html(f"""<div class="xt"><div class="title">Kapanış radarı</div>
      <div class="muted next">{short_date(expected)} kapanış raporu bekleniyor.</div></div>""")
    if previous:
        day = previous["session"]
        if overview:
            st.caption(f"Endeksin son kaydı {short_date(day)} kapanışına ait.")
        st.button(f"{short_date(day, False)} arşivini aç", key="xt_open_archive",
                  on_click=open_archive, args=(day,), width="stretch", icon=":material/history:")


def radar_summary(latest, health):
    rows = latest.get("candidates", [])
    matched = health.get("as_of") == latest["session"] and health.get("radar_generated") == latest.get("generated_utc")
    source = health if matched else latest
    fresh = source.get("fresh" if matched else "fresh_equities")
    requested = source.get("requested")
    note = "Veri kapsamı bekleniyor"
    if fresh is not None and requested:
        note = f"{int(fresh)} / {int(requested)} hisse güncel"
        if fresh < requested:
            note += f" · {int(requested-fresh)} eksik"
    st.html(f"""<div class="xt"><div class="flex"><span class="title">Kapanış radarı</span>
            <span class="muted">{len(rows)} aday</span></div><div class="muted next">{note}</div></div>""")
    if rows:
        stock_table(rows[:5], compact=True)
    else:
        st.caption("Bu seansta seçim koşullarını sağlayan hisse yok.")
    label = f"{len(rows)} adayı incele" if rows else "Radarı aç"
    st.button(label, key="xt_open_radar", width="stretch", on_click=open_radar, icon=":material/arrow_forward:")


def track(history):
    perf = history.get("performance", {})
    n = int(perf.get("observed_sessions") or 0)
    count = int(perf.get("cohorts", len(history.get("baskets", []))) or 0)
    progress = f"{n} / 60 seans" if n < 60 else f"{n} seans"
    if n:
        msg = f"{count} kayıtlı sepet · Ön değerlendirme eşiği 60 gözlem."
    elif count:
        msg = f"{count} sepet kaydedildi. İlk karşılaştırma, sonraki seansın verileri tamamlandığında görünecek."
    else:
        msg = "İlk radar sepeti kaydedildiğinde performans takibi başlayacak."
    st.html(f"""<div class="xt"><div class="flex"><span class="title">Sepet performansı</span>
      <span class="muted">{progress}</span></div>
      <div class="progress"><i style="width:{min(n/60,1)*100:.2f}%"></i></div>
      <div class="muted">{msg}</div></div>""")
    if not n:
        return
    curve = perf.get("curve")
    if curve:
        st.line_chart(pd.DataFrame(curve).set_index("day")[["XTONY","BIST 100"]],color=["#65e2c3","#a0b0c2"])
    rows = []
    for horizon, data in sorted(perf.get("stats",{}).items(), key=lambda x:int(x[0])):
        if data.get("observed"):
            rows.append({"Seans":horizon,"Ölçülen":data["observed"],"Bekleyen":data.get("pending_or_incomplete"),
                         "Ort. net":pct(data.get("mean_net_proxy")),"BIST farkı":pct(data.get("mean_excess")),
                         "Pozitif sepet":pct(data.get("positive_basket_fraction"))})
    if rows:
        st.dataframe(rows,hide_index=True,width="stretch")
    down = perf.get("stats",{}).get("1",{})
    if down.get("down_market_observations"):
        st.caption(f'BIST düşerken pozitif sepet oranı {pct(down.get("positive_in_down_market_fraction"))} '
                   f'· {down["down_market_observations"]} düşüş seansı')
    with st.expander("Performans nasıl hesaplanıyor?"):
        st.write(f"Sepet eşit ağırlıklıdır. Sonraki açılıştan itibaren varsayımsal getiriye toplam {PRODUCTION.label} işlem maliyeti uygulanır. "
                 "Grafik yalnızca ortak ve ölçülebilir seansları içerir. Çok günlük sonuçlar örtüşebilir.")


def render_overview(expected, health, history, latest, archive=None):
    current = current_close(latest, expected)
    record = latest if current else previous_close(archive or {}, expected)
    if record:
        with st.container(key="xt_overview"):
            left,right = st.columns([1.36,1])
            with left, st.container(key="xt_index"):
                render_index(record, historical=not current)
            with right, st.container(key="xt_preview"):
                if current:
                    radar_summary(latest, health)
                else:
                    pending_radar(expected, record, overview=True)
            if not current and not history.get("performance", {}).get("observed_sessions"):
                with right, st.container(key="xt_track"):
                    track(history)
                return
    else:
        st.info(f"{short_date(expected)} kapanış raporu henüz hazır değil. Geçmiş kayıtlar Radar bölümündeki Arşiv’de.")
    with st.container(key="xt_track"):
        track(history)
