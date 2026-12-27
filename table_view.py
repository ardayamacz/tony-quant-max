"""Turkish display strings and signed colours. Keep source cells and exports intact."""

import re
from numbers import Real

import streamlit as st

from ui_kit_xtony import short_date

_DATE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
_VALUE = re.compile(r"([+−-]?)%?([\d.,]+)\s*(%|yp|puan|TL)?", re.I)
_SIGNED = re.compile(
    r"%|\byp\b|fark|getiri|\bnet\b|kazanç|kâr|\bpnl\b|return|excess|drawdown|_pct\b|_diff\b",
    re.I,
)


def local_dates(text):
    def date(match):
        label = short_date(match[0])
        return match[0] if label == "—" else label

    if _DATE.match(text) and text[10:11] == "T":
        text = text[:10] + " " + text[11:]
    return _DATE.sub(date, text)


def label(value):
    if isinstance(value, str):
        if "%" in value and (match := _VALUE.fullmatch(value)):
            digits = match[2]
            if "," not in digits:
                digits = digits.replace(".", ",")
            return match[1].replace("-", "−") + "%" + digits
        return local_dates(value)
    if isinstance(value, float):
        return str(value).replace(".", ",")
    return value


def colour(value, signed=False):
    """Colour percentages and differences only. A count or date has no direction."""
    if isinstance(value, str):
        match = _VALUE.fullmatch(value)
        if not match or not (signed or "%" in value or match[3] in ("yp", "puan")):
            return ""
        if not any(c in "123456789" for c in match[2]):
            return ""
        negative = match[1] in ("−", "-")
    elif signed and isinstance(value, Real) and (value < 0 or value > 0):
        negative = value < 0
    else:
        return ""
    return "color: #ff8e91" if negative else "color: #65e4bb"


def dataframe(data, *, formats=None, **kwargs):
    # Styler supplies a display layer to Streamlit's canvas. Sorting uses raw cells.
    import pandas as pd

    frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    if frame.empty:
        return st.dataframe(frame, **kwargs)

    def shades(series):
        # "Net pozitif" counts stocks, not a percentage or return.
        signed = series.name != "Net pozitif" and bool(_SIGNED.search(str(series.name)))
        return [colour(value, signed) for value in series]

    view = frame.style.format(label, na_rep="—").apply(shades)
    if formats:
        view.format(formats, subset=list(formats), na_rep="—")
    return st.dataframe(view, **kwargs)
