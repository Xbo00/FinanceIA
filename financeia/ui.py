"""Componentes visuales del panel de FinanceIA."""

from html import escape

import pandas as pd
import streamlit as st

from financeia.charts import CORAL, GOLD, MINT, short_date
from financeia.model import SIGNAL_LABELS
from financeia.portfolio import get_ai_decision

BRAND = """
<div class="fi-brand">
    <div aria-hidden="true" class="fi-mark"><i></i><i></i><i></i></div>
    <div>Finance<span>IA</span></div>
</div>
"""


def number(value, decimals=2, signed=False):
    formatted = f"{value:{'+' if signed else ''},.{decimals}f}"
    return formatted.translate(str.maketrans(".,", ",."))


def usd(value):
    return "$" + number(value, 4 if abs(value) < 10 and value else 2)


def percent(value):
    return number(value, 2, signed=True) + " %"


def tone(value):
    return "fi-up" if value > 0 else "fi-down" if value < 0 else ""


def introduction(asset, ticker, demo, last):
    source = "Demo · Datos sintéticos" if demo else "Yahoo Finance"
    st.html(f"""
        <div class="fi-intro">
            <div class="fi-asset">
                <h1>{escape(asset)}</h1><span class="fi-ticker">{escape(ticker)}</span>
            </div>
            <div class="fi-date">
                <span class="fi-badge {"" if demo else "real"}">{source}</span>
                Cierre del {short_date(last)} · UTC
            </div>
        </div>
    """)


def cards(*items):
    body = "".join(
        f'<div class="fi-card"><div>{escape(label)}</div>'
        f'<div class="fi-value {color}">{escape(value)}</div>'
        f'<div class="fi-note">{escape(note)}</div></div>'
        for label, value, note, color in items
    )
    st.html(f'<div class="fi-cards">{body}</div>')


def market_summary(result, days, units):
    price = result["signals"]["price"]
    change = (price.iloc[-1] / price.iloc[-2] - 1) * 100
    month = (price.iloc[-1] / price.iloc[-31] - 1) * 100
    signal = result["latest_signal"]
    decision = get_ai_decision(signal, units > 0)
    note = (
        "Sin posición que vender"
        if signal == -1 and not units
        else f"Peso estimado · {number(100 * result['probabilities'][signal], 1)} %"
    )
    color = {"ESPERAR": "fi-neutral", "COMPRAR": "fi-up", "VENDER": "fi-down"}[decision]
    cards(
        ("Precio de cierre", usd(price.iloc[-1]), f"{percent(change)} en 24 h", ""),
        ("Variación · 30 días", percent(month), f"Desde {usd(price.iloc[-31])}", tone(month)),
        (f"Señal a {days}", decision.capitalize(), note, color),
        (
            "Acierto en prueba",
            number(result["accuracy"], 1) + " %",
            f"Referencia {number(result['baseline_accuracy'], 1)} %",
            "",
        ),
    )


def distribution(result):
    rows = ""
    for label, color in [(1, MINT), (0, GOLD), (-1, CORAL)]:
        value = result["probabilities"][label] * 100
        rows += (
            f'<div class="fi-bar"><span>{SIGNAL_LABELS[label].capitalize()}</span>'
            f'<div><i style="width:{value:.3f}%;background:{color}"></i></div>'
            f"<span>{number(value, 1)} %</span></div>"
        )
    st.html(rows)


def plot(figure, key):
    st.plotly_chart(
        figure,
        theme=None,
        width="stretch",
        key=key,
        config={"displayModeBar": False, "scrollZoom": False},
    )


def download(label, data: pd.DataFrame, name):
    st.download_button(
        label,
        data.to_csv(index=False).encode("utf-8-sig"),
        f"{name}.csv",
        mime="text/csv",
        icon=":material/download:",
        on_click="ignore",
    )
