"""Cartera virtual por sesión, sin saldo límite, comisiones ni ventas en corto."""

from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation


def _positive(value, message: str) -> Decimal:
    # Conserva las fracciones decimales introducidas en el formulario.
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(message) from exc
    if not number.is_finite() or number <= 0:
        raise ValueError(message)
    return number


@dataclass
class _Holding:
    units: Decimal = Decimal(0)
    cost: Decimal = Decimal(0)
    realized: Decimal = Decimal(0)

    @property
    def average_cost(self) -> Decimal:
        return self.cost / self.units if self.units else Decimal(0)


class Portfolio:
    def __init__(self):
        self._holdings: dict[str, _Holding] = {}
        self.history: list[dict] = []

    def trade(
        self,
        ticker: str,
        action: str,
        quantity: float,
        price: float,
        *,
        price_date: str | None = None,
    ) -> None:
        """Registra una compra o venta y conserva el coste medio en ventas parciales."""
        if action not in ("COMPRA", "VENTA"):
            raise ValueError("La operación debe ser COMPRA o VENTA.")
        units = _positive(quantity, "La cantidad debe ser mayor que cero.")
        if units.normalize().as_tuple().exponent < -8:
            raise ValueError("La cantidad admite hasta ocho decimales.")
        price_usd = _positive(price, "El precio debe ser mayor que cero.")
        holding = self._holdings.get(ticker, _Holding())
        amount = units * price_usd
        profit = None

        if action == "COMPRA":
            holding.units += units
            holding.cost += amount
        else:
            if units > holding.units:
                raise ValueError("No puedes vender más unidades de las que tienes en cartera.")
            # Al cerrar la posición se descuenta toda la base de coste restante.
            basis = holding.cost if units == holding.units else holding.average_cost * units
            profit = amount - basis
            holding.units -= units
            holding.cost -= basis
            holding.realized += profit

        self._holdings[ticker] = holding
        self.history.append(
            {
                "Fecha (UTC)": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S"),
                "Fecha del cierre": price_date,
                "Activo": ticker,
                "Operación": action,
                "Unidades": float(units),
                "Precio (USD)": float(price_usd),
                "Importe (USD)": float(amount),
                "Resultado realizado (USD)": float(profit) if profit is not None else None,
            }
        )

    def position(self, ticker: str, price: float) -> dict[str, float]:
        """Valora las unidades abiertas y conserva el resultado de las ya vendidas."""
        price_usd = _positive(price, "El precio debe ser mayor que cero.")
        holding = self._holdings.get(ticker, _Holding())
        value = holding.units * price_usd
        return {
            "units": float(holding.units),
            "average_cost": float(holding.average_cost),
            "market_value": float(value),
            "unrealized_pnl": float(value - holding.cost),
            "realized_pnl": float(holding.realized),
        }


def get_ai_decision(signal: int, has_position: bool) -> str:
    if signal == 1:
        return "COMPRAR"
    if signal == -1 and has_position:
        return "VENDER"
    return "ESPERAR"
