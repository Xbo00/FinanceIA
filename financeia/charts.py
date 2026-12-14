"""Gráficos interactivos de precios y de capital acumulado."""

from datetime import timedelta

import pandas as pd
import plotly.graph_objects as go

MINT = "#48E1B5"
BLUE = "#8B9EFF"
GOLD = "#F5BC67"
CORAL = "#FF8696"
MONTHS = "ene feb mar abr may jun jul ago sep oct nov dic".split()


def short_date(date) -> str:
    return f"{date.day} {MONTHS[date.month - 1]} {date.year}"


def _chart(frame: pd.DataFrame, *, dollars: bool) -> go.Figure:
    low, high = frame.min().min(), frame.max().max()
    padding = (high - low) * 0.1 or high * 0.05
    dates = frame.index
    ticks = [dates[int((len(dates) - 1) * i / 5)] for i in range(6)]
    fig = go.Figure()
    fig.update_layout(
        height=350,
        margin=dict(l=23, r=74 if dollars else 52, t=48, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="system-ui, sans-serif", size=12, color="#AABAD1"),
        separators=",.",
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#162336", font_color="#F3F8FF"),
        legend=dict(orientation="h", x=0, y=1.04, yanchor="bottom"),
        xaxis=dict(
            showgrid=False,
            tickvals=ticks,
            ticktext=[f"{d.day} {MONTHS[d.month - 1]}" for d in ticks],
            hoverformat="%d/%m/%Y",
            fixedrange=True,
            range=[dates[0], dates[-1].to_pydatetime() + timedelta(days=len(dates) / 100)],
        ),
        yaxis=dict(
            side="right",
            range=[low - padding, high + padding],
            tickprefix="$ " if dollars else "",
            tickformat=",.4f" if high < 10 else ",.2f" if high < 1000 else ",.0f",
            gridcolor="#213042",
            griddash="dot",
            nticks=6,
            fixedrange=True,
            zeroline=False,
        ),
    )
    return fig


def _line(fig, values, label, color, *, primary=False):
    decimals = 4 if values.max() < 10 else 2
    fig.add_scatter(
        x=values.index,
        y=values,
        name=label,
        mode="lines",
        line=dict(color=color, width=2.6 if primary else 1.6),
        fill="tozeroy" if primary else None,
        fillgradient=dict(
            type="vertical",
            start=values.min(),
            stop=values.max(),
            colorscale=[[0, "rgba(72,225,181,0)"], [1, "rgba(72,225,181,0.22)"]],
        )
        if primary
        else None,
        hovertemplate=f"%{{y:,.{decimals}f}}<extra>{label}</extra>",
    )


def price_chart(signals: pd.DataFrame, show_signals: bool) -> go.Figure:
    fig = _chart(signals[["price", "ma_30", "ma_90"]], dollars=True)
    _line(fig, signals["price"], "Cierre", MINT, primary=True)
    _line(fig, signals["ma_30"], "Media 30 d", BLUE)
    _line(fig, signals["ma_90"], "Media 90 d", GOLD)
    if show_signals:
        for code, label, color, shape in [
            (1, "Comprar", MINT, "triangle-up"),
            (-1, "Vender", CORAL, "triangle-down"),
        ]:
            points = signals[signals["signal"] == code]
            if not points.empty:
                fig.add_scatter(
                    x=points.index,
                    y=points["price"],
                    name=label,
                    mode="markers",
                    marker=dict(
                        symbol=shape, size=10, color=color, line=dict(color="#0A101A", width=1)
                    ),
                    hovertemplate=label + "<extra></extra>",
                )
    return fig


def equity_chart(equity: pd.DataFrame) -> go.Figure:
    fig = _chart(equity, dollars=False)
    _line(fig, equity["strategy"], "Estrategia neta", MINT, primary=True)
    _line(fig, equity["market"], "Comprar y mantener", BLUE)
    fig.add_hline(y=100, line_dash="dot", line_color="#8696AC", line_width=1)
    return fig
