"""Punto de entrada de la aplicación de Streamlit."""

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

from financeia import ui
from financeia.charts import equity_chart, price_chart, short_date
from financeia.data import ASSET_OPTIONS, demo_data, load_data
from financeia.model import SIGNAL_LABELS, analyze_market
from financeia.portfolio import Portfolio

PERIODS = {"1M": 30, "3M": 90, "6M": 180, "1A": 365}
cached_prices = st.cache_data(ttl=3600, show_spinner=False)(load_data)
cached_analysis = st.cache_data(max_entries=32, show_spinner=False)(analyze_market)


def duration(horizon):
    return "1 día" if horizon == 1 else f"{horizon} días"


def walkthrough():
    """Avanza el mismo reloj para todos los activos, sin exponer cierres futuros."""
    end = date(2025, 12, 31)
    current = st.session_state.setdefault("replay_date", date(2025, 1, 1))
    with st.container(horizontal=True):
        for step in (1, 7, 30):
            if st.button(f"+{step} d", disabled=current >= end, key=f"advance_{step}"):
                current = min(end, current + timedelta(days=step))
                st.session_state.replay_date = current
    st.caption(f"Simulación al {short_date(current)} · Cartera independiente")
    return current


def settings():
    st.html(ui.BRAND)
    st.html('<div class="fi-kicker">CONFIGURACIÓN</div>')
    source = st.segmented_control(
        "Fuente de datos",
        ["Demo", "Yahoo Finance"],
        default="Demo",
        required=True,
        width="stretch",
        key="source",
    )
    asset = st.selectbox("Criptomoneda", list(ASSET_OPTIONS), key="asset")
    ticker = ASSET_OPTIONS[asset]
    horizon = st.slider("Horizonte de predicción (días)", 1, 7, 1, key="horizon")
    fee = st.number_input(
        "Comisión del backtest (%)",
        min_value=0.0,
        max_value=5.0,
        value=0.10,
        step=0.05,
        help="El backtest descuenta este porcentaje al entrar y de nuevo al salir.",
    )
    cutoff = None
    if source == "Yahoo Finance":
        if st.button("Actualizar precios", icon=":material/refresh:", width="stretch"):
            cached_prices.clear(ticker)
        st.caption("Cierres diarios en UTC. Los precios se guardan en caché durante una hora.")
    else:
        if st.toggle(
            "Recorrer 2025",
            key="replay",
            help="Avanza desde enero con precios ficticios y una cartera propia.",
        ):
            cutoff = walkthrough()
        else:
            st.caption(
                "Esta demo usa precios ficticios. Elige Yahoo Finance para ver cierres reales."
            )
    st.divider()
    return source, asset, ticker, horizon, round(fee * 100), cutoff


def market(result, days, units, horizon):
    ui.market_summary(result, days, units)
    with st.container(border=True, key="chart"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.html('<div class="fi-title">Evolución del precio</div>')
            markers = st.toggle("Señales", key="markers")
            period = st.segmented_control(
                "Periodo visible",
                list(PERIODS),
                default="6M",
                required=True,
                label_visibility="collapsed",
                key="period",
            )
        frame = result["signals"].tail(PERIODS[period])
        ui.plot(price_chart(frame, markers), "price")
        if markers:
            st.caption(
                "Los triángulos muestran las señales de compra y venta del modelo en prueba "
                "y en el último cierre, sin aplicar las restricciones de la cartera."
            )
    distribution, limits = st.columns(2, gap="large")
    with distribution:
        st.subheader("Distribución de la señal")
        ui.distribution(result)
        st.caption(
            "Pesos del modelo en el último cierre. Estas probabilidades no están calibradas."
        )
    with limits:
        st.subheader(f"Umbrales a {days}")
        price = result["latest_price"]
        low, high = (ui.usd(price * (1 + sign * horizon / 100)) for sign in (-1, 1))
        st.write(f"El modelo usa un margen de ±{horizon} % sobre el último cierre.")
        st.markdown(
            f"**Comprar** por encima de {high} · **Vender** por debajo de {low}. "
            "Entre ambos límites, incluidos los extremos, la clase es **Esperar**.",
        )


def evaluation(result, horizon, name):
    st.subheader("Prueba cronológica")
    st.write(
        f"Del {short_date(result['test_start'])} al {short_date(result['test_end'])}. "
        "La referencia siempre predice la clase más frecuente del entrenamiento."
    )
    diff = result["accuracy"] - result["baseline_accuracy"]
    ui.cards(
        (
            "Acierto del modelo",
            ui.number(result["accuracy"], 1) + " %",
            f"{ui.number(diff, 1, signed=True)} puntos frente a la base",
            ui.tone(diff),
        ),
        (
            "Acierto de referencia",
            ui.number(result["baseline_accuracy"], 1) + " %",
            "Clase mayoritaria",
            "",
        ),
        (
            "Entrenamiento",
            str(result["training_rows"]),
            "1 fila excluida en el corte"
            if horizon == 1
            else f"{horizon} filas excluidas en el corte",
            "",
        ),
        ("Prueba", str(result["test_rows"]), "Último 20 % etiquetado", ""),
    )
    st.subheader("Resultados por clase")
    report = result["report_df"].rename(
        columns={
            "precision": "Precisión",
            "recall": "Sensibilidad",
            "f1-score": "F1",
            "support": "Casos",
        }
    )
    report["Casos"] = report["Casos"].astype(int)
    st.dataframe(report.round(3), width="stretch")
    st.subheader("Matriz de confusión")
    st.caption("Cada fila indica el movimiento observado y cada columna la predicción del modelo.")
    st.dataframe(result["confusion_df"], width="stretch")
    test = result["test_eval"].reset_index()
    for col in ("prediction", "target"):
        test[col] = test[col].map(SIGNAL_LABELS)
    test["future_pct_change"] *= 100
    test.columns = [
        "Fecha",
        "Cierre (USD)",
        "Clase observada",
        "Predicción",
        "Variación futura (%)",
    ]
    ui.download("Descargar predicciones", test, f"{name}-prueba")


def backtest(result, days, fees, name):
    st.subheader("Estrategia frente al mercado")
    st.write(
        f"Simulación desde el {short_date(result['test_start'])} hasta el "
        f"{short_date(result['equity'].index[-1])}. Ambas curvas parten de 100 antes de costes."
    )
    trades = result["trades"]
    ui.cards(
        (
            "Estrategia",
            ui.percent(result["strategy_return"]),
            "Neta de comisiones",
            ui.tone(result["strategy_return"]),
        ),
        (
            "Mercado",
            ui.percent(result["market_return"]),
            "Comprar y mantener, bruto",
            ui.tone(result["market_return"]),
        ),
        (
            "Caída máxima",
            ui.percent(result["max_drawdown"]),
            "Desde un máximo previo",
            ui.tone(result["max_drawdown"]),
        ),
        ("Operaciones", str(len(trades)), f"Posiciones de {days}", ""),
    )
    ui.plot(equity_chart(result["equity"]), "equity")
    st.caption(
        f"Cada compra invierte todo el capital al cierre de la señal y se liquida tras {days}. "
        f"Se descuenta un {ui.number(fees / 100)} % por lado. No se solapan operaciones ni "
        "se abren cortos. Se supone ejecución al mismo cierre, sin deslizamiento."
    )
    if trades.empty:
        st.info(
            "El modelo no abrió ninguna posición durante este periodo. El capital se mantuvo en efectivo."
        )
    else:
        table = trades.copy()
        table.columns = ["Entrada", "Salida", "Compra (USD)", "Venta (USD)", "Resultado neto (%)"]
        with st.expander("Operaciones simuladas"):
            st.dataframe(table.round(4), hide_index=True, width="stretch")
        ui.download("Descargar operaciones", table, f"{name}-{fees}pb-backtest")


def record(portfolio, ticker, price, action, price_date):
    try:
        portfolio.trade(ticker, action, st.session_state.quantity, price, price_date=price_date)
        st.session_state.receipt = (True, f"{action.capitalize()} de {ticker} registrada.")
    except ValueError as exc:
        st.session_state.receipt = (False, str(exc))


def wallet(portfolio, position, ticker, price, source, price_date):
    symbol = ticker.split("-")[0]
    st.subheader(f"Mi posición en {symbol}")
    st.caption(
        f"Cartera de sesión · {source}. Las compras y ventas se simulan al último cierre, "
        "sin comisiones ni límite de efectivo. Al recargar la página se pierde el historial."
    )
    ui.cards(
        ("Unidades", ui.number(position["units"], 8).rstrip("0").rstrip(","), symbol, ""),
        (
            "Valor de mercado",
            ui.usd(position["market_value"]),
            f"Coste medio {ui.usd(position['average_cost'])}",
            "",
        ),
        (
            "Resultado pendiente",
            ui.usd(position["unrealized_pnl"]),
            "Posición abierta",
            ui.tone(position["unrealized_pnl"]),
        ),
        (
            "Resultado realizado",
            ui.usd(position["realized_pnl"]),
            "Ventas acumuladas",
            ui.tone(position["realized_pnl"]),
        ),
    )
    with st.form("trade"):
        st.number_input(
            "Unidades de la operación",
            min_value=0.0,
            value=0.01,
            step=0.01,
            format="%.8f",
            key="quantity",
        )
        with st.container(horizontal=True):
            for action in ("COMPRA", "VENTA"):
                st.form_submit_button(
                    f"Registrar {action.lower()}",
                    on_click=record,
                    args=(portfolio, ticker, price, action, price_date),
                    type="primary" if action == "COMPRA" else "secondary",
                )
    if receipt := st.session_state.pop("receipt", None):
        (st.success if receipt[0] else st.error)(receipt[1])
    if portfolio.history:
        st.subheader("Historial de la sesión")
        history = pd.DataFrame(portfolio.history)
        st.dataframe(history.iloc[::-1], hide_index=True, width="stretch")
        ui.download("Descargar historial", history, f"cartera-{source.lower().replace(' ', '-')}")


def main():
    st.set_page_config(page_title="FinanceIA · Mercados", layout="wide")
    st.html(Path(__file__).parent / "financeia" / "style.css")
    with st.sidebar:
        source, asset, ticker, horizon, fees, cutoff = settings()
    demo = source == "Demo"
    try:
        with st.spinner("Preparando los cierres y evaluando el modelo…"):
            data = demo_data(ticker) if demo else cached_prices(ticker)
            if cutoff:
                data = data.loc[: pd.Timestamp(cutoff)]
            result = cached_analysis(data, horizon, fees)
    except (RuntimeError, ValueError) as exc:
        st.error(str(exc))
        if not demo:
            st.info(
                "Prueba a actualizar los precios o elige Demo en la barra lateral para seguir sin conexión."
            )
        st.stop()

    wallet_name = "Demo 2025" if cutoff else source
    portfolio = st.session_state.setdefault(f"wallet_{wallet_name}", Portfolio())
    position = portfolio.position(ticker, result["latest_price"])
    last = data.index[-1]
    days = duration(horizon)
    name = f"{'demo' if demo else 'yahoo'}-{ticker}-{horizon}d-{last.date()}"
    ui.introduction(asset, ticker, demo, last)
    if discarded := data.attrs.get("discarded_rows"):
        st.warning(
            f"Hay huecos en la serie. Se han excluido {discarded} cierres anteriores al último hueco."
        )
    if not demo and (pd.Timestamp.now(tz="UTC").date() - last.date()).days > 1:
        st.warning(
            "El proveedor aún no ha publicado el último cierre diario. Revisa la fecha de los datos."
        )
    with st.sidebar:
        st.html('<div class="fi-kicker">SERIE DIARIA</div>')
        st.caption(f"{len(data)} cierres · {short_date(data.index[0])} – {short_date(last)}")
        prices = data.reset_index()
        prices.columns = ["Fecha", "Cierre (USD)"]
        ui.download("Descargar precios", prices, f"{name}-precios")

    tabs = st.tabs(
        [
            ":material/show_chart: Mercado",
            ":material/psychology: Modelo",
            ":material/query_stats: Backtest",
            ":material/account_balance_wallet: Cartera",
        ],
        key="tabs",
    )
    with tabs[0]:
        market(result, days, position["units"], horizon)
    with tabs[1]:
        evaluation(result, horizon, name)
    with tabs[2]:
        backtest(result, days, fees, name)
    with tabs[3]:
        wallet(
            portfolio, position, ticker, result["latest_price"], wallet_name, result["latest_date"]
        )


if __name__ == "__main__":
    main()
