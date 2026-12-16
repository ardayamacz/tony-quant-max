"""XTONY Institutional Terminal UI Kit.
Obsidian (#0B0D10) / Graphite (#15181D) / Emerald (#6EE7B7) design system.
Mobile-first responsive layout (375px - 1440px), tabular numerals, zero emoji clutter.
"""
from __future__ import annotations

from html import escape
import streamlit as st


THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  --xt-bg: #0B0D10;
  --xt-surface: #15181D;
  --xt-surface-2: #1B1F26;
  --xt-border: rgba(255, 255, 255, 0.08);
  --xt-text: #F5F5F4;
  --xt-muted: #9CA3AF;
  --xt-emerald: #6EE7B7;
  --xt-emerald-dim: rgba(110, 231, 183, 0.14);
  --xt-amber: #FBBF24;
  --xt-amber-dim: rgba(251, 191, 36, 0.14);
  --xt-red: #F87171;
  --xt-red-dim: rgba(248, 113, 113, 0.14);
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  font-variant-numeric: tabular-nums;
}

.block-container {
  max-width: 1380px;
  padding-top: 1.15rem;
  padding-bottom: 2.5rem;
}

.xt-topbar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 0.75rem;
  padding: 0.9rem 1.15rem;
  background: var(--xt-surface);
  border: 1px solid var(--xt-border);
  border-radius: 12px;
  margin-bottom: 1rem;
}

.xt-brand {
  display: flex;
  flex-direction: column;
  gap: 0.15rem;
}

.xt-brand-title {
  font-size: 1.05rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  color: var(--xt-text);
}

.xt-brand-sub {
  font-size: 0.78rem;
  color: var(--xt-muted);
}

.xt-kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 0.7rem;
  margin-bottom: 1rem;
}

.xt-kpi-card {
  background: var(--xt-surface);
  border: 1px solid var(--xt-border);
  border-radius: 10px;
  padding: 0.85rem 1rem;
}

.xt-kpi-label {
  font-size: 0.74rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--xt-muted);
  margin-bottom: 0.3rem;
}

.xt-kpi-value {
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.25rem;
  font-weight: 600;
  color: var(--xt-text);
}

.xt-kpi-sub {
  font-size: 0.74rem;
  color: var(--xt-muted);
  margin-top: 0.2rem;
}

.xt-badge {
  display: inline-block;
  padding: 0.22rem 0.58rem;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.03em;
}

.xt-badge-ok { background: var(--xt-emerald-dim); color: var(--xt-emerald); }
.xt-badge-warn { background: var(--xt-amber-dim); color: var(--xt-amber); }
.xt-badge-err { background: var(--xt-red-dim); color: var(--xt-red); }
.xt-badge-neutral { background: rgba(255,255,255,0.08); color: var(--xt-text); }

.xt-list {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
  gap: 0.65rem;
  margin: 0.65rem 0 0.9rem 0;
}

.xt-stock {
  display: grid;
  grid-template-columns: 1.2fr 0.8fr 0.8fr 0.9fr;
  align-items: center;
  gap: 0.4rem;
  background: var(--xt-surface);
  border: 1px solid var(--xt-border);
  border-radius: 10px;
  padding: 0.75rem 0.9rem;
}

.xt-stock small {
  display: block;
  font-size: 0.68rem;
  color: var(--xt-muted);
  text-transform: uppercase;
}

.xt-stock strong {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.92rem;
}

.xt-up strong { color: var(--xt-emerald); }
.xt-down strong { color: var(--xt-red); }

@media (max-width: 768px) {
  .block-container {
    padding-left: 0.75rem;
    padding-right: 0.75rem;
    padding-top: 0.7rem;
  }
  .xt-kpi-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.5rem;
  }
  .xt-list {
    grid-template-columns: 1fr;
  }
  .xt-stock {
    padding: 0.65rem 0.75rem;
  }
}

@media (max-width: 400px) {
  .xt-kpi-value { font-size: 1.08rem; }
}
</style>
"""


def inject_theme() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def badge_html(text: str, tone: str = "neutral") -> str:
    cls = {
        "ok": "xt-badge-ok",
        "warn": "xt-badge-warn",
        "err": "xt-badge-err",
        "neutral": "xt-badge-neutral",
    }.get(tone, "xt-badge-neutral")
    return f'<span class="xt-badge {cls}">{escape(text)}</span>'


def render_topbar(title: str, subtitle: str, status_text: str = "", status_tone: str = "neutral") -> None:
    badge = badge_html(status_text, status_tone) if status_text else ""
    st.markdown(
        f"""
        <div class="xt-topbar">
          <div class="xt-brand">
            <div class="xt-brand-title">{escape(title)}</div>
            <div class="xt-brand-sub">{escape(subtitle)}</div>
          </div>
          <div>{badge}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_strip(items: list[dict[str, str]]) -> None:
    cards = []
    for item in items:
        label = escape(str(item.get("label", "")))
        val = escape(str(item.get("value", "—")))
        sub = escape(str(item.get("sub", "")))
        sub_html = f'<div class="xt-kpi-sub">{sub}</div>' if sub else ""
        cards.append(
            f'<div class="xt-kpi-card"><div class="xt-kpi-label">{label}</div>'
            f'<div class="xt-kpi-value">{val}</div>{sub_html}</div>'
        )
    st.markdown('<div class="xt-kpi-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)
