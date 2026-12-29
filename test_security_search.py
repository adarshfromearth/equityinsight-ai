import unittest
from unittest.mock import patch

import requests

import data_fetcher as fetch
import main


class SecuritySearchTests(unittest.TestCase):
    def setUp(self):
        for cached in (fetch._sec_directory, fetch.get_company_directory):
            cached.clear()
            self.addCleanup(cached.clear)

    def test_directory_order_deduplication_and_cache(self):
        rows = {
            "0": {"ticker": "VRT", "title": "Vertiv Holdings Co", "cik_str": 1},
            "1": {"ticker": "vrt", "title": "Duplicate"},
            "2": {"ticker": "AB", "title": "AB Corp"},
        }
        with patch.object(fetch, "sec_json", return_value=rows) as request:
            directory = fetch.get_company_directory()
            self.assertEqual(list(directory), [*fetch.POPULAR_TICKERS, "AB", "VRT"])
            self.assertEqual(directory["VRT"], "Vertiv Holdings Co")
            self.assertEqual(fetch.sec_symbols()["VRT"], 1)
            request.assert_called_once_with("https://www.sec.gov/files/company_tickers.json")

    def test_offline_snapshot(self):
        with patch.object(fetch, "sec_json", side_effect=requests.Timeout("test timeout")):
            with self.assertLogs(fetch.LOG, level="WARNING") as log:
                directory = fetch.get_company_directory()
        self.assertIn("test timeout", log.output[0])
        self.assertGreater(len(directory), 5000)
        self.assertIn("vertiv", directory["VRT"].lower())
        self.assertIn("costco", directory["COST"].lower())

    def test_curated_suggestions(self):
        with patch.object(fetch, "sec_json", side_effect=AssertionError("network lookup")):
            main._security_index.clear()
            index = main._security_index()
            self.assertTrue(450 <= len(index) <= 550)
            for symbol in "VRT MSFT NVDA ABBV JPM AAPL AMZN GOOGL META TSLA BRK-B PLTR CRWD ARM COIN COST LLY AVGO".split():
                self.assertEqual(main.search_securities(symbol)[0], symbol)
            self.assertEqual(index["VRT"][0], "Vertiv Holdings Co")
            self.assertEqual(main.search_securities("vr")[0], "VRT")
            self.assertEqual(main.search_securities("micro")[0], "MSFT")
            self.assertEqual(main.search_securities("ab")[:2], ["ABT", "ABBV"])
            self.assertEqual(main.search_securities("nv")[:2], ["NVR", "NVDA"])
            self.assertEqual(main.search_securities(""), [])
            self.assertLessEqual(len(main.search_securities("a")), 7)
            self.assertEqual(main.search_securities("abc", {
                "X": "A Big Company", "Y": "New ABC", "Z": "ABC Group",
                "ABCD": "Other", "ABC": "Exact",
            }), ["ABC", "ABCD", "Z", "Y"])

    def test_enter_and_list_selection(self):
        directory = {"VRT": "Vertiv Holdings Co", "COST": "COSTCO WHOLESALE CORP"}
        directory["7203.TX"] = "Prefix collision"
        with patch.object(main, "_security_index", return_value=main._normalize_directory(directory)), \
                patch.object(main, "verify_yahoo_symbol", side_effect=lambda q: q == "7203.T") as yahoo, \
                patch.object(main, "select_ticker") as select:
            for value, ticker in [("VRT", "VRT"), ("Vertiv", "VRT"), ("Costco", "COST"),
                                  ("cost", "COST"), (" 7203.t ", "7203.T")]:
                assert main.submit_search(value)
                select.assert_called_with(ticker)
            yahoo.assert_called_with("7203.T")
            select.reset_mock()
            self.assertFalse(main.submit_search("VR"))
            select.assert_not_called()

    def test_yahoo_requires_exact_symbol(self):
        with patch.object(fetch.yf, "Ticker") as ticker:
            ticker.return_value.get_history_metadata.return_value = {"symbol": "7203.T"}
            self.assertTrue(fetch.verify_yahoo_symbol("7203.T"))
            self.assertFalse(fetch.verify_yahoo_symbol("7203"))
            fetch.verify_yahoo_symbol.clear()
