"""Pruebas de interacción sin conexión a Yahoo Finance."""

import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    @patch("financeia.data.yf.Ticker")
    def test_demo_controls_and_portfolio(self, ticker):
        app = AppTest.from_file("../main.py", default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs), 4)
        self.assertEqual(len(app.get("plotly_chart")), 2)
        app.button[1].click().run()
        self.assertIn("vender más", app.error[0].value)
        app.button[0].click().run()
        self.assertFalse(app.error)
        self.assertEqual(app.session_state["wallet_Demo"].history[0]["Activo"], "BTC-USD")
        app.selectbox(key="asset").select("Ethereum")
        app.slider(key="horizon").set_value(7)
        app.toggle(key="markers").set_value(True)
        app.segmented_control(key="period").select("1M").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state["wallet_Demo"].history), 1)
        self.assertIn("Ethereum", app.get("html")[0].proto.body)
        ticker.assert_not_called()

    def test_walkthrough_trades_at_visible_close_and_keeps_wallet_separate(self):
        app = AppTest.from_file("../main.py", default_timeout=30).run()
        app.toggle(key="replay").set_value(True).run()
        self.assertIn("1 ene 2025", app.get("html")[0].proto.body)
        next(button for button in app.button if button.label == "Registrar compra").click().run()
        app.button(key="advance_7").click().run()
        self.assertIn("8 ene 2025", app.get("html")[0].proto.body)
        next(button for button in app.button if button.label == "Registrar venta").click().run()
        self.assertFalse(app.exception)
        trades = app.session_state["wallet_Demo 2025"].history
        self.assertEqual([row["Fecha del cierre"] for row in trades], ["2025-01-01", "2025-01-08"])
        self.assertNotEqual(trades[-1]["Resultado realizado (USD)"], 0)
        app.toggle(key="replay").set_value(False).run()
        self.assertFalse(app.session_state["wallet_Demo"].history)

    @patch("financeia.data.yf.Ticker", side_effect=TimeoutError)
    def test_recover_from_missing_prices(self, ticker):
        app = AppTest.from_file("../main.py", default_timeout=30).run()
        app.segmented_control(key="source").select("Yahoo Finance").run()
        self.assertFalse(app.exception)
        self.assertIn("Yahoo Finance", app.error[0].value)
        self.assertEqual(len(app.get("plotly_chart")), 0)
        app.segmented_control(key="source").select("Demo").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.tabs), 4)
        ticker.assert_called_once()
