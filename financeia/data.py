"""Cierres diarios en UTC y series sintéticas reproducibles para la demo."""

import numpy as np
import pandas as pd
import yfinance as yf

ASSET_OPTIONS = {
    "Bitcoin": "BTC-USD",
    "Ethereum": "ETH-USD",
    "Solana": "SOL-USD",
    "Cardano": "ADA-USD",
    "Binance Coin": "BNB-USD",
    "XRP": "XRP-USD",
}

# Semilla, precio inicial ficticio en USD y volatilidad diaria de la demo.
_DEMO_PARAMS = {
    "BTC-USD": (11, 47_000, 0.023),
    "ETH-USD": (12, 3_500, 0.030),
    "SOL-USD": (13, 125, 0.038),
    "ADA-USD": (14, 1.30, 0.037),
    "BNB-USD": (15, 390, 0.028),
    "XRP-USD": (16, 0.80, 0.034),
}


def demo_data(ticker: str) -> pd.DataFrame:
    """Genera precios ficticios con cambios de tendencia y volatilidad, sin red."""
    if ticker not in _DEMO_PARAMS:
        raise ValueError("Elige un activo disponible en la demo.")

    seed, initial_price, sigma = _DEMO_PARAMS[ticker]
    dates = pd.date_range("2022-01-01", "2025-12-31", name="date")
    rng = np.random.default_rng(seed)
    day = np.arange(1, len(dates))
    phase = rng.uniform(0, 2 * np.pi)
    drift = 0.00045 + 0.003 * np.sin(2 * np.pi * day / 340 + phase)
    volatility = sigma * (1 + 0.35 * np.sin(2 * np.pi * day / 110 + phase))
    log_returns = rng.normal(drift, volatility)
    prices = initial_price * np.exp(np.r_[0, log_returns.cumsum()])
    return pd.DataFrame({"price": prices}, index=dates)


def load_data(ticker: str) -> pd.DataFrame:
    """Descarga hasta cuatro años de cierres consecutivos, excluido el día en curso."""
    if ticker not in ASSET_OPTIONS.values():
        raise ValueError("Elige una criptomoneda de la lista.")

    today = pd.Timestamp.now(tz="UTC").normalize().tz_localize(None)
    start = today - pd.DateOffset(years=4)
    try:
        history = yf.Ticker(ticker).history(
            start=start.date().isoformat(),
            end=today.date().isoformat(),
            interval="1d",
            auto_adjust=False,
            timeout=10,
        )
    except Exception as exc:
        raise RuntimeError(f"No se pudo consultar Yahoo Finance para {ticker}.") from exc

    no_data = f"Yahoo Finance no devolvió cierres diarios válidos para {ticker}."
    if history is None or history.empty or "Close" not in history:
        raise RuntimeError(no_data)

    prices = pd.to_numeric(history["Close"], errors="coerce").astype(float)
    dates = pd.to_datetime(history.index, errors="coerce", utc=True)
    prices.index = dates.tz_localize(None).normalize().rename("date")
    prices = prices[(prices.index >= start) & (prices.index < today)]
    prices = prices[np.isfinite(prices) & (prices > 0)]
    if prices.empty:
        raise RuntimeError(no_data)
    prices = prices[~prices.index.duplicated(keep="last")].sort_index()

    # Un salto de una fila debe equivaler siempre a un día natural.
    gaps = np.flatnonzero(np.diff(prices.index.to_numpy()) > np.timedelta64(1, "D"))
    first = int(gaps[-1]) + 1 if gaps.size else 0
    data = prices.iloc[first:].to_frame(name="price")
    data.attrs["discarded_rows"] = first
    return data
