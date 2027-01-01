"""Offline checks for the Finnhub fallback. Every response is mocked."""
import unittest
from io import BytesIO
from unittest.mock import patch

import pandas as pd
import requests
from pypdf import PdfReader
from streamlit.testing.v1 import AppTest

import analyzer
import data_fetcher as fetch
import finnhub_quotes as finnhub
import main as ui


def _raise(name, exc):
    raise exc


ui.report_failure = _raise  # The page's safety nets must not hide a crash from these tests.

QUOTE = dict(c=310.0, d=3.0, dp=.98, h=312.0, l=305.0, o=306.0, pc=307.0, t=1798500000)
PROFILE = dict(name="Apple Inc", currency="USD", exchange="NASDAQ NMS - GLOBAL MARKET", finnhubIndustry="Technology",
               marketCapitalization=4_650_000.0, shareOutstanding=15_000.0, ticker="AAPL", country="US")
METRIC = {"52WeekHigh": 330.0, "52WeekLow": 200.0, "beta": 1.1, "epsTTM": 10.0, "peTTM": 31.0, "netProfitMarginTTM": 27.0,
          "operatingMarginTTM": 32.0, "roeTTM": 140.0, "roaTTM": 30.0, "revenueGrowthQuarterlyYoy": 12.0, "pbQuarterly": 45.0,
          "epsGrowthQuarterlyYoy": 14.0, "psTTM": 9.0, "totalDebt/totalEquityQuarterly": 1.2, "marketCapitalization": 4_650_000.0,
          "dividendPerShareTTM": 1.04, "currentDividendYieldTTM": .34}
REAL_API_KEY = finnhub.api_key  # setUp replaces it.


class Reply:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def json(self):
        if isinstance(self.body, Exception):
            raise self.body
        return self.body


REAL_SLEEP = finnhub.time.sleep


class Yahoo:
    """Refuses every quote and has no chart."""
    def __init__(self, symbol):
        self.symbol = symbol

    @property
    def info(self):
        raise TimeoutError("blocked")

    def get_history_metadata(self):
        return {}


class FinnhubTests(unittest.TestCase):
    def setUp(self):
        self.replies = {"quote": QUOTE, "stock/profile2": PROFILE, "stock/metric": {"metric": METRIC},
                        "stock/peers": ["AAPL", "DELL", "HPQ", "GOOG", "GOOGL"]}
        self.key = "test-key"
        self.reset()
        for patcher in (patch.object(fetch.yf, "Ticker", Yahoo), patch.object(finnhub.time, "sleep"),
                        patch.object(finnhub, "api_key", lambda: self.key),
                        patch.object(fetch, "snapshot_entry", return_value={})):  # A fresh snapshot would come first.
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(finnhub.requests, "get", side_effect=self.reply)
        self.get = patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.reset)

    def reset(self):
        for cached in (finnhub._quote, finnhub._profile, finnhub._metrics, finnhub._peers,
                       fetch.yahoo_quote, fetch._peer_record, fetch.resolve_peers_universal, fetch._last_good):
            cached.clear()
        finnhub._calls.clear()
        finnhub._state.update(next=0.0, blocked_until=0.0)

    def reply(self, url, **kwargs):
        body = self.replies[url.removeprefix(finnhub.BASE + "/")]
        if callable(body):
            body = body(kwargs["params"]["symbol"])
        if isinstance(body, Exception):
            raise body
        return body if isinstance(body, Reply) else Reply(body)

    def test_success_maps_into_the_yahoo_shape(self):
        info = fetch.quote("AAPL", [])
        self.assertNotIn("quote_unavailable", info)
        expected = dict(currentPrice=310, regularMarketPreviousClose=307, currency="USD", financialCurrency="USD",
                        marketCap=4.65e12, sharesOutstanding=1.5e10, trailingEps=10, trailingPE=31, beta=1.1,
                        fiftyTwoWeekHigh=330, profitMargins=.27, revenueGrowth=.12, debtToEquity=120, dividendRate=1.04,
                        sector="Technology", industry="Consumer Electronics", quoteType="EQUITY", quote_source="finnhub")
        for key, value in expected.items():
            self.assertEqual(info[key], value, key)
        metrics = fetch.comparison_metrics(info)
        self.assertEqual((metrics["Net Margin (%)"], metrics["Debt / Equity"]), (27, 1.2))
        for call in self.get.call_args_list:
            self.assertEqual(call.kwargs["headers"], {"X-Finnhub-Token": "test-key"})
            self.assertNotIn("test-key", call.args[0] + str(call.kwargs["params"]))

    def test_yahoo_success_never_calls_finnhub(self):
        good = dict(longName="Apple Inc.", currency="USD", currentPrice=300.0)
        with patch.object(Yahoo, "info", good):
            self.assertEqual(fetch.quote("AAPL", []), good)
        self.get.assert_not_called()

    def test_no_key_behaves_as_before(self):
        self.key = ""
        info = fetch.quote("AAPL", [])
        self.assertEqual(info, dict(fetch.basic_details("AAPL"), quote_unavailable=True))
        self.assertEqual(fetch.peers_table("AAPL", "", [])[1]["confidence"], "unavailable")
        self.get.assert_not_called()

    def test_failures_keep_the_saved_company_and_are_not_cached(self):
        for bad in (Reply({}, 403), Reply({}, 429), Reply({}, 500), Reply(ValueError("html")), dict(QUOTE, c=0), {}, [],
                    requests.ConnectionError("down")):
            with self.subTest(bad=bad):
                self.reset()
                self.replies["quote"] = bad
                info = fetch.quote("AAPL", [])
                self.assertEqual(info, dict(fetch.basic_details("AAPL"), quote_unavailable=True))
                finnhub._state["blocked_until"] = 0
                self.replies["quote"] = QUOTE
                self.assertNotIn("quote_unavailable", fetch.quote("AAPL", []))

    def test_429_pauses_every_call(self):
        self.replies["quote"] = Reply({}, 429)
        self.assertEqual(finnhub.price_fields("AAPL"), {})
        self.replies["quote"] = QUOTE
        self.assertEqual(finnhub.price_fields("MSFT"), {})
        self.assertEqual(self.get.call_count, 1)

    def test_success_is_cached_and_the_minute_budget_holds(self):
        for _ in range(3):
            fetch.quote("AAPL", [])
        self.assertEqual(self.get.call_count, 3)
        for i in range(80):
            finnhub.price_fields(f"T{i}")
        self.assertEqual(self.get.call_count, finnhub.CALLS_PER_MINUTE)

    def test_partial_details_keep_the_price_but_hold(self):
        for path in ("stock/profile2", "stock/metric"):
            for body in ({}, Reply({}, 403)):
                with self.subTest(path=path, body=body):
                    self.reset()
                    with patch.dict(self.replies, {path: body}):
                        info = fetch.quote("AAPL", [])
                    self.assertTrue(info["quote_unavailable"])
                    self.assertEqual(info["currentPrice"], 310)

    def test_foreign_reporter_and_non_company_symbols(self):
        # TSM trades in dollars and reports in Taiwan dollars.
        self.assertTrue(fetch.quote("TSM", [])["quote_unavailable"])
        self.replies["stock/profile2"] = dict(PROFILE, currency="TWD")
        self.assertTrue(fetch.quote("ZZADR", [])["quote_unavailable"])
        self.get.reset_mock()
        for symbol in ("EURUSD=X", "^GSPC"):
            self.assertEqual(finnhub.price_fields(symbol), {})
        self.get.assert_not_called()

    def test_share_class_symbols_and_units(self):
        self.replies["quote"] = dict(QUOTE, c=600.0)
        self.replies["stock/profile2"] = dict(PROFILE, marketCapitalization=1_200_000.0, shareOutstanding=1.4)
        self.replies["stock/metric"] = {"metric": {**METRIC, "epsTTM": 60_000.0, "peTTM": 15.0, "forwardPE": 26.0,
                                                   "52WeekHigh": 894_950.0, "52WeekLow": 698_000.0}}
        info = fetch.quote("BRK-B", [])
        self.assertFalse({"fiftyTwoWeekHigh", "fiftyTwoWeekLow", "forwardPE"} & set(info))
        self.assertEqual(self.get.call_args.kwargs["params"]["symbol"], "BRK.B")
        self.assertEqual((info["sharesOutstanding"], info["trailingEps"]), (2e9, 40))

    def test_hand_picked_peers_come_first(self):
        self.assertEqual(fetch.finnhub_peer_set("BRK-B")["symbols"], ["CB", "PGR", "UNP", "DUK"])
        self.get.assert_not_called()
        self.key = ""
        self.assertIsNone(fetch.finnhub_peer_set("BRK-B"))

    def test_saved_yahoo_quote_takes_a_live_price(self):
        good = dict(longName="Apple Inc.", currency="USD", currentPrice=300.0, forwardEps=12.0)
        with patch.object(Yahoo, "info", good):
            fetch.quote("AAPL", [])
        fetch.yahoo_quote.clear()
        info = fetch.quote("AAPL", [])
        self.assertEqual((info["currentPrice"], info["forwardEps"], info["quote_saved"], info["quote_source"]),
                         (310, 12, True, "finnhub"))
        self.assertEqual(self.get.call_count, 1)

    def test_key_lookup(self):
        for secrets, env, expected in (({"FINNHUB_API_KEY": " s "}, "e", "s"), ({}, "e", "e"), ({}, "", "")):
            with patch.object(finnhub.st, "secrets", secrets), patch.dict(finnhub.os.environ, {"FINNHUB_API_KEY": env}):
                self.assertEqual(REAL_API_KEY(), expected)

    def snapshot(self):
        info = fetch.quote("AAPL", [])
        history = pd.DataFrame({"Close": [300.0, 310.0]}, index=pd.to_datetime(["2026-12-24", "2026-12-28"]))
        rows = [dict(fiscal_date=f"{year}-09-30", revenue=sales, net_income=income, operating_income=sales * .3, cfo=income * 1.1,
                     capex=-12e9, equity=80e9, assets=370e9, debt=95e9, total_cash=60e9)
                for year, sales, income in ((2026, 470e9, 150e9), (2025, 416e9, 130e9), (2024, 391e9, 115e9))]
        reply = (info, fetch.price_action(history["Close"], history["Close"]), rows, {}, {}, fetch.analyst_consensus({}), [], [])
        with patch.object(fetch, "yahoo_snapshot", return_value=reply) as load, patch.object(fetch, "earnings_dates", return_value={}), \
                patch.object(fetch, "filings", return_value=[]), patch.object(fetch, "statements", return_value=[]):
            data = fetch.get_stock_data("AAPL")
            load.clear.assert_called_once_with("AAPL")
        return data

    def page(self, data):
        def page():
            import main
            main.main()
        # The sleep mock is process-wide, and Streamlit's own loop needs real pauses.
        with patch.object(finnhub.time, "sleep", REAL_SLEEP), \
                patch.object(ui, "snapshot", return_value=data), patch.object(ui, "cached_insider_filings", return_value={}), \
                patch.object(ui, "cached_fii", return_value={}), patch.object(ui, "cached_risk_themes", return_value=[]), \
                patch.object(ui, "cached_business_signals", return_value=dict(source="none", points={})), \
                patch.object(ui, "dossier", return_value=b"%PDF"):
            app = AppTest.from_function(page, default_timeout=30)
            app.query_params["ticker"] = "AAPL"
            app.run()
        self.assertFalse(app.exception, app.exception)
        return app

    def test_verdict_thesis_pdf_and_page(self):
        data = self.snapshot()
        self.assertEqual((data["quote_source"], data["quote_unavailable"]), ("finnhub", False))
        self.assertEqual(list(data["peers"]["Ticker"])[:2], ["DELL", "HPQ"])
        self.assertEqual(sum(data["peers"]["Ticker"].isin(["GOOG", "GOOGL"])), 1)
        prepared = analyzer.prepare_snapshot(data)
        weights = [p["weight"] for p in prepared["headline"]["components"]]
        self.assertAlmostEqual(sum(weights), 1)
        self.assertTrue(weights[0] and weights[1] and not weights[2])
        self.assertTrue(prepared["headline"]["fair"])
        self.assertIn(analyzer.build_executive_thesis(prepared)["stance"], ("BUY", "HOLD", "SELL"))
        text = " ".join(page.extract_text() for page in PdfReader(BytesIO(analyzer.research_pdf(data))).pages)
        self.assertIn("Yahoo Finance · Finnhub · SEC EDGAR", text)
        app = self.page(data)
        self.assertTrue(any("come from Finnhub" in note.value for note in app.caption))
        self.assertFalse(any("temporarily unavailable" in note.value for note in app.info))

    def test_conviction_is_capped_everywhere(self):
        def stock(price, source):
            # Fair value is 100 from peers and 100 from targets, with healthy results.
            return analyzer.prepare_snapshot(dict(
                ticker="DEMO", name="Demo Inc.", price=price, currency="USD", financial_currency="USD", sector="Technology",
                peers_resolved=True, peers=[{"Ticker": "A", "Forward P/E": 20}, {"Ticker": "B", "Forward P/E": 20}],
                forward_eps=5, analyst_targets={"mean": 100}, rev_growth_yoy=.15, quote_source=source,
                financials=[dict(fiscal_date="2025-12-31", revenue=1000, net_income=200, assets=1000, equity=500)]))
        for price, stance in ((70, "BUY"), (100, "HOLD"), (160, "SELL")):
            with self.subTest(stance=stance):
                normal, capped = (analyzer.build_executive_thesis(stock(price, s)) for s in ("yahoo", "finnhub"))
                self.assertEqual((normal["stance"], capped["stance"]), (stance, stance))
                self.assertNotEqual(normal["conviction_label"], "Low conviction")
                self.assertNotIn("fallback", normal["stance_label"])
                self.assertNotIn("backup", normal["thesis_text"])
                self.assertEqual(capped["conviction_label"], "Low conviction")
                note = "conviction capped at Low, fallback data in use"
                self.assertIn(note, capped["stance_label"])
                self.assertIn("backup quote data", capped["thesis_text"])
                data = stock(price, "finnhub")
                self.assertIn(note, ui.scorecard_html(data))
                text = " ".join(" ".join(p.extract_text() for p in PdfReader(BytesIO(analyzer.research_pdf(data))).pages).split())
                self.assertIn(note, text)
                self.assertIn(f"{stance} · Low conviction", text)
                self.assertIn("backup quote data", text)

    def test_one_estimate_stays_on_hold(self):
        self.replies["stock/peers"] = Reply({}, 403)
        data = self.snapshot()
        headline = analyzer.prepare_snapshot(data)["headline"]
        self.assertTrue(headline["thin_fallback"])
        self.assertIsNone(headline["fair"])
        app = self.page(data)
        self.assertTrue(any(analyzer.THIN_FALLBACK in note.value for note in app.info))


if __name__ == "__main__":
    unittest.main()
