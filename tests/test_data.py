import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from financeia.data import ASSET_OPTIONS, demo_data, load_data


class DemoDataTests(unittest.TestCase):
    @patch("financeia.data.yf.Ticker")
    def test_demo_covers_all_assets_offline_and_is_reproducible(self, ticker):
        dates = pd.date_range("2022-01-01", "2025-12-31", name="date")
        for symbol in ASSET_OPTIONS.values():
            with self.subTest(symbol=symbol):
                data = demo_data(symbol)
                pd.testing.assert_frame_equal(data, demo_data(symbol))
                pd.testing.assert_index_equal(data.index, dates)
                self.assertEqual(list(data.columns), ["price"])
                self.assertTrue(np.isfinite(data["price"]).all())
                self.assertTrue((data["price"] > 0).all())
        ticker.assert_not_called()


@patch("financeia.data.yf.Ticker")
class LoadDataTests(unittest.TestCase):
    def setUp(self):
        self.today = pd.Timestamp.now(tz="UTC").normalize()

    def test_sorts_deduplicates_and_excludes_unfinished_utc_day(self, ticker):
        dates = self.today - pd.to_timedelta([1, 0, 3, 2, 1], unit="D")
        ticker.return_value.history.return_value = pd.DataFrame(
            {"Close": [9, 99, 7, 8, 10]}, index=dates.tz_convert("America/New_York")
        )
        data = load_data("BTC-USD")
        expected = pd.date_range(end=self.today.tz_localize(None), periods=4, name="date")
        pd.testing.assert_index_equal(data.index, expected[:-1])
        self.assertEqual(data["price"].tolist(), [7.0, 8.0, 10.0])
        self.assertEqual(data.attrs["discarded_rows"], 0)
        options = ticker.return_value.history.call_args.kwargs
        self.assertEqual(options["end"], self.today.date().isoformat())
        self.assertEqual(options["interval"], "1d")
        self.assertGreater(options["timeout"], 0)

    def test_keeps_only_last_contiguous_run_of_valid_prices(self, ticker):
        dates = self.today.tz_localize(None) - pd.to_timedelta([6, 4, 3, 2, 1], unit="D")
        for invalid in ("bad", 0, -1, np.inf, np.nan):
            with self.subTest(invalid=invalid):
                ticker.return_value.history.return_value = pd.DataFrame(
                    {"Close": [1, 2, invalid, "3", 4]}, index=dates
                )
                data = load_data("ETH-USD")
                self.assertEqual(data["price"].tolist(), [3.0, 4.0])
                self.assertEqual(data.attrs["discarded_rows"], 2)

    def test_unavailable_or_invalid_data(self, ticker):
        for result in (
            None,
            pd.DataFrame(),
            pd.DataFrame({"Open": [1]}),
            pd.DataFrame({"Close": [np.nan]}, index=[self.today - pd.DateOffset(days=1)]),
        ):
            ticker.return_value.history.return_value = result
            with self.assertRaisesRegex(RuntimeError, "cierres diarios válidos"):
                load_data("BTC-USD")

    def test_handles_download_error(self, ticker):
        ticker.return_value.history.side_effect = TimeoutError("network timeout")
        with self.assertRaisesRegex(RuntimeError, "No se pudo consultar Yahoo Finance"):
            load_data("BTC-USD")

    def test_unknown_asset_rejected_before_download(self, ticker):
        for loader in (load_data, demo_data):
            with self.assertRaises(ValueError):
                loader("UNKNOWN")
        ticker.assert_not_called()
