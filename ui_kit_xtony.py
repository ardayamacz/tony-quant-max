"""Shared terminal components. All text originating from reports is escaped."""
from __future__ import annotations

import math
from base64 import b64encode
from datetime import date
from html import escape
from pathlib import Path

import streamlit as st

MONTHS = "Oca Şub Mar Nis May Haz Tem Ağu Eyl Eki Kas Ara".split()
PAGES = ("Özet", "Radar", "Araştırma", "Portföy", "Sistem")


def inject_theme():
    st.html("<style>" + Path(__file__).with_name("terminal_xtony.css").read_text(encoding="utf-8") + "</style>")


def number(v, decimals=2):
    if not isinstance(v, (float, int)) or not math.isfinite(v):
        return "—"
    return f"{v:,.{decimals}f}".translate(str.maketrans(".,", ",."))


def pct(v, decimals=2):
    if not isinstance(v, (float, int)) or not math.isfinite(v):
        return "—"
    sign = "+" if v > 0 else "−" if v < 0 else ""
    return f"{sign}%{number(abs(v)*100, decimals)}"


def short_date(value, year=True):
    try:
        day = date.fromisoformat(str(value))
    except ValueError:
        return "—"
    return f"{day.day} {MONTHS[day.month-1]}" + (f" {day.year}" if year else "")


def tone(value):
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return ""
    return "plus" if value > 0 else "minus" if value < 0 else ""


def _icon(view_box, shapes, alt=""):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view_box}">{shapes}</svg>'
    src = b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img alt="{alt}" src="data:image/svg+xml;base64,{src}">'


def render_topbar(session, current):
    stamp = f"Kapanış · {short_date(session)}" if current else "Rapor bekleniyor"
    mark = _icon("0 0 36 30", '<path fill="#65e2c3" d="M0 0h10l9 12-5 7zM21 10 29 0h7L25 15zM0 30l11-14 4 5-7 9z"/>'
                             '<path fill="#f0f5fa" d="M16 20l5-7 13 17H24z"/>')
    st.html(f"""<div class="xt flex">
      <div class="brand">{mark}XTONY<span class="edition">QUANT MAX</span></div>
      <div class="stamp"><i class="{'plus' if current else 'amber'}"></i>{stamp}</div>
    </div>""")


def menu(label, options, key, index=0):
    return st.radio(label, options, key=key, horizontal=True, label_visibility="collapsed",
                    index=index, width="stretch")


def render_kpi_strip(items):
    parts = []
    for item in items:
        sub = f'<em>{escape(str(item["sub"]))}</em>' if item.get("sub") else ""
        parts.append(f'<div><small>{escape(str(item["label"]))}</small>'
                     f'<b>{escape(str(item["value"]))}</b>{sub}</div>')
    cls = " three" if len(items) == 3 else ""
    st.html(f'<div class="xt data"><div class="facts{cls}">{"".join(parts)}</div></div>')


def _spark(chart):
    values = [v.get("close") for v in chart[-20:]]
    if len(values) != 20 or any(not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in values):
        return "—"
    low, high = min(values), max(values)
    ys = [13 if low == high else 24 - 22 * (v-low)/(high-low) for v in values]
    points = " ".join(f"{i*5+1},{y:.2f}" for i, y in enumerate(ys))
    color = "#65e2c3" if values[-1] >= values[0] else "#ff938d"
    return _icon("0 0 97 26", f'<polyline points="{points}" fill="none" stroke="{color}" '
                 'stroke-linejoin="round" stroke-linecap="round" stroke-width="1.8"/>', "Son 20 kapanış")


def stock_table(rows, *, intraday=False, compact=False):
    spark = any(r.get("chart") for r in rows)
    quality = not compact and any(r.get("quality_score") is not None for r in rows)
    headers = ['<th>Hisse</th>']
    if spark:
        headers.append('<th class="spark">20 seans</th>')
    headers += [f'<th class="price">{"Fiyat" if intraday else "Kapanış"} ₺</th>', '<th>Günlük</th>']
    if quality:
        headers.append('<th class="quality">Kalite</th>')
    headers.append('<th>Puan</th>')
    body = []
    for row in rows:
        symbol = escape(str(row.get("symbol", "")).removesuffix(".IS"))
        change = row.get("daily_return")
        price = row.get("price" if intraday else "close_try")
        cells = [f'<td>{symbol}</td>']
        if spark:
            cells.append(f'<td class="spark">{_spark(row.get("chart") or [])}</td>')
        cells += [f'<td class="price">{number(price)}</td>', f'<td class="{tone(change)}">{pct(change)}</td>']
        if quality:
            cells.append(f'<td class="quality">{number(row.get("quality_score"), 1)}</td>')
        cells.append(f'<td>{number(row.get("score"), 1)}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    st.html('<div class="xt data"><table class="grid" aria-label="Radar sıralaması"><thead><tr>'
            + "".join(headers) + '</tr></thead><tbody>' + "".join(body) + '</tbody></table></div>')


def footer():
    st.html('<div class="xt footer"><span>Gecikmeli, resmî olmayan veriler · Araştırma amaçlıdır. '
            'Yatırım tavsiyesi içermez. Gerçek emir gönderilmez.</span><strong>XTONY &nbsp; 8.2</strong></div>')
