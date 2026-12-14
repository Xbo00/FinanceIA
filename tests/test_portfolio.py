import unittest
from datetime import datetime

from financeia.portfolio import Portfolio, get_ai_decision


class PortfolioTests(unittest.TestCase):
    def setUp(self):
        self.portfolio = Portfolio()

    def test_partial_sale_uses_weighted_average_cost(self):
        self.portfolio.trade("BTC-USD", "COMPRA", 1, 100)
        self.portfolio.trade("BTC-USD", "COMPRA", 3, 200)
        self.portfolio.trade("BTC-USD", "VENTA", 2, 220)
        self.assertEqual(
            self.portfolio.position("BTC-USD", 150),
            {
                "units": 2,
                "average_cost": 175,
                "market_value": 300,
                "unrealized_pnl": -50,
                "realized_pnl": 90,
            },
        )
        self.assertIsNone(self.portfolio.history[0]["Resultado realizado (USD)"])
        sale = self.portfolio.history[-1]
        datetime.strptime(sale["Fecha (UTC)"], "%Y-%m-%d %H:%M:%S")
        self.assertEqual(sale["Importe (USD)"], 440)
        self.assertEqual(sale["Resultado realizado (USD)"], 90)

    def test_fractional_close_and_reopening(self):
        self.portfolio.trade("BTC-USD", "COMPRA", 0.3, 100)
        self.portfolio.trade("BTC-USD", "VENTA", 0.1, 120)
        self.portfolio.trade("BTC-USD", "VENTA", 0.2, 80)
        position = self.portfolio.position("BTC-USD", 50)
        self.assertEqual(position["units"], 0)
        self.assertEqual(position["average_cost"], 0)
        self.assertEqual(position["realized_pnl"], -2)
        self.portfolio.trade("BTC-USD", "COMPRA", 0.01, 50)
        reopened = self.portfolio.position("BTC-USD", 50)
        self.assertEqual(reopened["average_cost"], 50)
        self.assertEqual(reopened["realized_pnl"], -2)

    def test_sales_cannot_exceed_units_of_the_selected_asset(self):
        self.portfolio.trade("BTC-USD", "COMPRA", 1, 100)
        for ticker, units in [("ETH-USD", 1), ("BTC-USD", 1.00000001)]:
            with self.subTest(ticker=ticker), self.assertRaises(ValueError):
                self.portfolio.trade(ticker, "VENTA", units, 100)
        self.assertEqual(len(self.portfolio.history), 1)
        self.assertEqual(self.portfolio.position("BTC-USD", 100)["units"], 1)
        self.assertTrue(all(v == 0 for v in self.portfolio.position("ETH-USD", 100).values()))

    def test_invalid_inputs_leave_history_untouched(self):
        with self.assertRaisesRegex(ValueError, "ocho decimales"):
            self.portfolio.trade("BTC-USD", "COMPRA", 0.000000001, 100)
        for value in (0, -1, float("nan"), float("inf"), None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.portfolio.trade("BTC-USD", "COMPRA", value, 100)
                with self.assertRaises(ValueError):
                    self.portfolio.trade("BTC-USD", "COMPRA", 1, value)
        with self.assertRaises(ValueError):
            self.portfolio.trade("BTC-USD", "OTRA", 1, 100)
        self.assertEqual(self.portfolio.history, [])

    def test_sell_decision_requires_a_position(self):
        self.assertEqual(get_ai_decision(-1, False), "ESPERAR")
        self.assertEqual(get_ai_decision(-1, True), "VENDER")
        for has_position in (False, True):
            self.assertEqual(get_ai_decision(1, has_position), "COMPRAR")
            self.assertEqual(get_ai_decision(0, has_position), "ESPERAR")
