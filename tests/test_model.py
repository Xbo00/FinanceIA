import unittest
from unittest.mock import patch

import pandas as pd

from financeia import model


def history():
    dates = pd.date_range("2024-01-01", periods=320, tz="UTC")
    return pd.DataFrame({"price": [100.0, 110.0] * 160}, index=dates)


class AnalysisTests(unittest.TestCase):
    def test_thresholds_are_inclusive_for_wait(self):
        for change, expected in ((-0.031, -1), (-0.03, 0), (0.03, 0), (0.031, 1)):
            self.assertEqual(model.create_signal(change, 3), expected)
        for close in (0.101, 0.099):
            self.assertEqual(model.create_signal((close - 0.100) / 0.100, 1), 0)

    def test_evaluation_is_isolated_and_live_fit_uses_all_known_labels(self):
        data = history()
        horizon = 3
        with patch.object(model, "_fit", wraps=model._fit) as fit:
            result = model.analyze_market(data, horizon)
        train, live = [call.args[0] for call in fit.call_args_list]
        test = result["test_eval"]
        self.assertEqual(len(train), result["training_rows"])
        self.assertEqual(len(train) + horizon, int(0.8 * len(live)))
        last_target = data.index.get_loc(train.index[-1]) + horizon
        self.assertLess(data.index[last_target], test.index[0])
        self.assertEqual(live.index[-1], data.index[-1 - horizon])
        self.assertEqual(result["test_start"], test.index[0])
        self.assertEqual(result["test_end"], live.index[-1])
        self.assertEqual(result["equity"].index[-1], data.index[-1])
        self.assertEqual(result["latest_price"], data["price"].iloc[-1])
        self.assertEqual(result["latest_date"], data.index[-1].strftime("%Y-%m-%d"))

        # Los precios alternan de forma que no hay ejemplos de ESPERAR.
        probabilities = result["probabilities"]
        self.assertEqual(probabilities[0], 0.0)
        self.assertAlmostEqual(sum(probabilities.values()), 1)
        signals = result["signals"]["signal"].dropna()
        self.assertEqual(signals.iloc[-1], result["latest_signal"])
        self.assertEqual(signals.index[-1], data.index[-1])
        pd.testing.assert_series_equal(
            signals.iloc[:-1].astype(int), test["prediction"], check_names=False, check_freq=False
        )
        self.assertEqual(result["confusion_df"].values.sum(), len(test))
        self.assertEqual(result["report_df"].loc["ESPERAR", "support"], 0)
        baseline = train["target"].mode().iloc[0]
        self.assertAlmostEqual(
            result["baseline_accuracy"], 100 * (test["target"] == baseline).mean()
        )

    def test_rejects_bad_prices_missing_dates_and_untrainable_series(self):
        data = history()
        for invalid in (
            data.iloc[:100],
            data.drop(data.index[5]),
            data.assign(price=0),
            data.assign(price=float("inf")),
            data.assign(price=100),
        ):
            with self.assertRaises(ValueError):
                model.analyze_market(invalid, 1)

    def test_rejects_bad_parameters(self):
        for horizon, fee in ((0, 0), (8, 0), (1.5, 0), (1, -1), (1, 10_000)):
            with self.assertRaises(ValueError):
                model.analyze_market(history(), horizon, fee)


class BacktestTests(unittest.TestCase):
    def test_trades_do_not_overlap_and_reentry_pays_both_fees(self):
        dates = pd.date_range("2024-01-01", periods=5)
        prices = pd.Series([100, 50, 120, 110, 150], index=dates)
        predictions = pd.Series([1, 1, 1], index=dates[:3])
        result = model._backtest(prices, predictions, prediction_days=2, fee_bps=100)
        trades = result["trades"]
        self.assertEqual(list(trades["entry_date"]), [dates[0], dates[2]])
        self.assertEqual(list(trades["exit_date"]), [dates[2], dates[4]])
        self.assertAlmostEqual(trades.iloc[0]["return_pct"], 120 * 0.99**2 - 100)
        self.assertAlmostEqual(result["strategy_return"], 150 * 0.99**4 - 100)
        self.assertAlmostEqual(result["market_return"], 50)
        self.assertAlmostEqual(result["max_drawdown"], -50.5)
        self.assertAlmostEqual(result["equity"].loc[dates[2], "strategy"], 120 * 0.99**3)

    def test_wait_and_sell_keep_cash_when_flat(self):
        dates = pd.date_range("2024-01-01", periods=4)
        prices = pd.Series([100, 102, 120, 90], index=dates)
        predictions = pd.Series([0, -1], index=dates[:2])
        result = model._backtest(prices, predictions, prediction_days=2, fee_bps=10)
        self.assertTrue(result["trades"].empty)
        self.assertTrue((result["equity"]["strategy"] == 100).all())
        self.assertEqual(result["max_drawdown"], 0)
        self.assertEqual(result["market_return"], -10)
