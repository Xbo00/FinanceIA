"""Clasificación de movimientos y simulación sobre cierres diarios consecutivos."""

from math import isclose

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

FEATURES = ["ma_7", "volatility_7", "ma_30", "ma_90", "long_trend"]
SIGNAL_LABELS = {-1: "VENDER", 0: "ESPERAR", 1: "COMPRAR"}
TRADE_COLUMNS = ["entry_date", "exit_date", "entry_price", "exit_price", "return_pct"]


def add_indicators(data: pd.DataFrame) -> pd.DataFrame:
    series = data[["price"]].copy()
    for window in (7, 30, 90):
        series[f"ma_{window}"] = series["price"].rolling(window).mean()
    series["volatility_7"] = series["price"].rolling(7).std()
    series["long_trend"] = series["ma_30"] - series["ma_90"]
    return series


def create_signal(pct_change: float, prediction_days: int) -> int:
    threshold = 0.01 * prediction_days
    # El margen es inclusivo incluso si, por ejemplo, 0,101 / 0,100 se redondea.
    if isclose(abs(pct_change), threshold, rel_tol=0, abs_tol=1e-14):
        return 0
    if pct_change > threshold:
        return 1
    if pct_change < -threshold:
        return -1
    return 0


def _fit(rows: pd.DataFrame) -> RandomForestClassifier:
    model = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
    return model.fit(rows[FEATURES], rows["target"])


def _metrics(test: pd.DataFrame, baseline: int) -> dict:
    actual, predicted = test["target"], test["prediction"]
    labels, names = list(SIGNAL_LABELS), list(SIGNAL_LABELS.values())
    report = classification_report(
        actual, predicted, labels=labels, target_names=names, output_dict=True, zero_division=0
    )
    confusion = pd.DataFrame(
        confusion_matrix(actual, predicted, labels=labels),
        index=[f"Real {name}" for name in names],
        columns=[f"Pred {name}" for name in names],
    )
    return {
        "accuracy": float(accuracy_score(actual, predicted)) * 100,
        "baseline_accuracy": float((actual == baseline).mean()) * 100,
        "report_df": pd.DataFrame({name: report[name] for name in names}).T,
        "confusion_df": confusion,
        "buy_signals": int((predicted == 1).sum()),
        "sell_signals": int((predicted == -1).sum()),
    }


def _backtest(
    prices: pd.Series, predictions: pd.Series, prediction_days: int, fee_bps: int
) -> dict:
    """Invierte el saldo completo por operación, sin apalancamiento ni cortos."""
    after_fee = 1 - fee_bps / 10_000
    cash = 100.0
    entry_day = None
    units = 0.0
    values, trades = [], []
    for day, (date, price) in enumerate(prices.items()):
        # Liquidar primero permite reinvertir al mismo cierre pagando ambos costes.
        if entry_day is not None and day == entry_day + prediction_days:
            entry_date = prices.index[entry_day]
            entry_price = prices.iloc[entry_day]
            cash = units * price * after_fee
            net_change = (price / entry_price * after_fee**2 - 1) * 100
            trades.append((entry_date, date, entry_price, price, net_change))
            entry_day = None
        if entry_day is None and predictions.get(date) == 1:
            entry_day = day
            units = cash * after_fee / price
        values.append(cash if entry_day is None else units * price)

    equity = pd.DataFrame(
        {"strategy": values, "market": 100 * prices / prices.iloc[0]}, index=prices.index
    )
    # La primera operación puede devengar una comisión ya en la primera fila.
    peak = equity["strategy"].cummax().clip(lower=100)
    drawdown = equity["strategy"] / peak - 1
    return {
        "strategy_return": float(equity["strategy"].iloc[-1]) - 100,
        "market_return": float(equity["market"].iloc[-1]) - 100,
        "max_drawdown": float(drawdown.min()) * 100,
        "equity": equity,
        "trades": pd.DataFrame(trades, columns=TRADE_COLUMNS),
    }


def analyze_market(data: pd.DataFrame, prediction_days: int, fee_bps: int = 10) -> dict:
    """Evalúa un bosque en el tramo final y ajusta otro para el cierre más reciente."""
    if type(prediction_days) is not int or not 1 <= prediction_days <= 7:
        raise ValueError("El horizonte debe ser de 1 a 7 días.")
    if type(fee_bps) is not int or not 0 <= fee_bps < 10_000:
        raise ValueError("La comisión debe estar entre 0 y 9999 puntos básicos.")
    if "price" not in data or data.empty:
        raise ValueError("Faltan los precios de cierre.")
    dates = data.index
    if (
        not isinstance(dates, pd.DatetimeIndex)
        or dates.hasnans
        or not dates.equals(pd.date_range(dates[0], periods=len(dates), freq="D"))
    ):
        raise ValueError("Se necesita un cierre por día en orden cronológico y sin huecos.")
    prices = pd.to_numeric(data["price"], errors="coerce")
    if prices.isna().any() or (prices <= 0).any() or (prices == float("inf")).any():
        raise ValueError("Los cierres deben ser números positivos y finitos.")

    signals = add_indicators(prices.to_frame()).dropna()
    if len(signals) < 120:
        raise ValueError("Se necesitan al menos 209 cierres para calcular indicadores y entrenar.")
    price = signals["price"]
    labeled = signals.iloc[:-prediction_days].copy()
    labeled["future_pct_change"] = (price.shift(-prediction_days) - price) / price
    labeled["target"] = labeled["future_pct_change"].apply(create_signal, args=(prediction_days,))

    # El objetivo de cada fila usa el precio de h días después. Ni siquiera el
    # último objetivo de entrenamiento debe consultar el primer cierre de prueba.
    split = int(len(labeled) * 0.8)
    train = labeled.iloc[: split - prediction_days]
    test = labeled.iloc[split:].copy()
    if train["target"].nunique() < 2:
        raise ValueError("El tramo de entrenamiento no tiene suficientes tipos de señal.")
    baseline = int(train["target"].mode().iloc[0])
    test["prediction"] = _fit(train).predict(test[FEATURES])

    current = _fit(labeled)
    scores = current.predict_proba(signals[FEATURES].tail(1))[0]
    probabilities = dict.fromkeys(SIGNAL_LABELS, 0.0)
    for label, score in zip(current.classes_, scores, strict=True):
        probabilities[int(label)] = float(score)
    latest = max(probabilities, key=probabilities.get)
    signals["signal"] = test["prediction"]
    signals.loc[signals.index[-1], "signal"] = latest

    return {
        "error": None,
        "signals": signals,
        "training_rows": len(train),
        "test_rows": len(test),
        "test_start": test.index[0],
        "test_end": test.index[-1],
        "test_eval": test[["price", "target", "prediction", "future_pct_change"]],
        "latest_price": float(price.iloc[-1]),
        "latest_signal": latest,
        "latest_date": signals.index[-1].strftime("%Y-%m-%d"),
        "probabilities": probabilities,
        **_metrics(test, baseline),
        **_backtest(price.loc[test.index[0] :], test["prediction"], prediction_days, fee_bps),
    }
