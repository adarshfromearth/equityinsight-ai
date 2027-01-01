"""Offline checks for the saved Yahoo snapshot and its builder. No test touches the network or the real file."""
from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from pypdf import PdfReader
from streamlit.testing.v1 import AppTest

import analyzer
import build_yahoo_snapshot as build
import data_fetcher as fetch
import main as ui


def _raise(name, exc):
    raise exc


ui.report_failure = _raise  # The page's safety nets must not hide a crash from these tests.

REAL_SLEEP = fetch.time.sleep


def company(name, price=300.0, **extra):
    return dict(quoteType="EQUITY", longName=name, currency="USD", financialCurrency="USD", currentPrice=price,
                regularMarketPrice=price, previousClose=price - 3, regularMarketPreviousClose=price - 3, marketCap=price * 15e9,
                sharesOutstanding=15e9, sector="Technology", industry="Consumer Electronics", trailingPE=30.0, forwardPE=25.0,
                trailingEps=price / 30, forwardEps=price / 25, targetLowPrice=price * .8, targetMeanPrice=price * 1.2,
                targetMedianPrice=price * 1.1, targetHighPrice=price * 1.4, numberOfAnalystOpinions=40, totalRevenue=470e9,
                profitMargins=.27, operatingMargins=.32, returnOnEquity=.5, revenueGrowth=.12, debtToEquity=120.0,
                priceToSalesTrailing12Months=9.0, regularMarketTime=1798500000, **extra)


def ago(**delta):
    return (datetime.now(timezone.utc) - timedelta(**delta)).strftime(fetch.SNAPSHOT_TIME)


class Refused:
    """Yahoo refuses every quote. The chart answers only when a test sets one."""
    chart = {}

    def __init__(self, symbol):
        self.symbol = symbol

    @property
    def info(self):
        raise TimeoutError("blocked")

    def get_history_metadata(self):
        return dict(self.chart)


class SnapshotCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "yahoo_snapshot.json"
        self.finnhub = patch.object(fetch.finnhub, "_get", side_effect=fetch.finnhub.FinnhubError("offline")).start()
        for target, name, value in ((fetch, "SNAPSHOT_PATH", self.path), (build, "PATH", self.path), (fetch.yf, "Ticker", Refused),
                                    (fetch.time, "sleep", lambda seconds: None), (fetch.finnhub, "api_key", lambda: "test-key"),
                                    (fetch.yf, "screen", self.refuse)):
            patch.object(target, name, value).start()
        self.addCleanup(patch.stopall)
        self.reset()
        self.addCleanup(self.reset)
        self.peers = dict(symbols=["DELL", "HPQ"], confidence="normal", reason="Chosen for the same industry.",
                          selected_at="2026-12-25T22:00:00Z")
        self.write(AAPL=self.entry(company("Apple Inc."), peers=self.peers),
                   DELL=self.entry(company("Dell Technologies Inc.", 120.0)), HPQ=self.entry(company("HP Inc.", 30.0)))

    @staticmethod
    def refuse(*args, **kwargs):
        raise TimeoutError("blocked")

    @staticmethod
    def reset():
        for cached in (fetch.yahoo_quote, fetch._peer_record, fetch.resolve_peers_universal, fetch._last_good, fetch._snapshot_tickers):
            cached.clear()

    @staticmethod
    def entry(info, age=None, **extra):
        return dict(fetched_at=ago(**(age or {"hours": 5})), info=info, **extra)

    def write(self, **tickers):
        self.path.write_text(json.dumps({"tickers": tickers}), encoding="utf-8")
        fetch._snapshot_tickers.clear()

    def saved(self):
        return json.loads(self.path.read_text(encoding="utf-8"))["tickers"]


class LookupTests(SnapshotCase):
    def test_snapshot_loads_when_yahoo_fails(self):
        issues = []
        info = fetch.quote("AAPL", issues)
        self.assertEqual((info["quote_source"], info["quote_snapshot_date"]), ("snapshot", ago(hours=5)[:10]))
        self.assertEqual((info["currentPrice"], info["forwardEps"], info["targetMeanPrice"]), (300, 12, 360))
        self.assertFalse({"quote_unavailable", "quote_saved"} & set(info))
        self.assertTrue(issues)
        self.finnhub.assert_not_called()

    def test_live_yahoo_comes_first(self):
        good = company("Apple Inc.", 310.0)
        with patch.object(Refused, "info", good):
            self.assertEqual(fetch.quote("AAPL", []), good)

    def test_an_incomplete_live_quote_yields_to_the_snapshot(self):
        with patch.object(Refused, "info", dict(longName="Apple Inc.", quoteType="EQUITY", currency="USD")):
            self.assertEqual(fetch.quote("AAPL", [])["quote_source"], "snapshot")
            self.assertNotIn("quote_source", fetch.quote("NEWCO", []))  # Nothing better exists.
        with patch.object(Refused, "info", company("Apple Inc.", 310.0)):
            self.assertEqual(fetch.quote("AAPL", [])["currentPrice"], 310)  # The thin answer was not cached.

    def test_finnhub_only_without_a_fresh_snapshot(self):
        for age, source in ((dict(days=6, hours=23), "snapshot"), (dict(days=7, minutes=1), None)):
            with self.subTest(age=age):
                self.reset()
                self.finnhub.reset_mock()
                self.write(AAPL=self.entry(company("Apple Inc."), age))
                self.assertEqual(fetch.quote("AAPL", []).get("quote_source"), source)
                self.assertEqual(self.finnhub.called, source is None)

    def test_bad_files_and_entries_are_ignored(self):
        good = company("Apple Inc.")
        for bad in ({}, {"info": good}, {"fetched_at": "yesterday", "info": good}, self.entry({}), self.entry(None),
                    self.entry(dict(good, marketCap=None)), []):
            self.write(AAPL=bad)
            self.assertEqual(fetch.snapshot_entry("AAPL"), {}, bad)
        for text in ("not json", "[]", '{"tickers": []}'):
            self.path.write_text(text, encoding="utf-8")
            fetch._snapshot_tickers.clear()
            self.assertEqual(fetch.snapshot_entry("AAPL"), {}, text)
        self.path.unlink()
        self.assertTrue(fetch.quote("AAPL", [])["quote_unavailable"])

    def test_a_refreshed_file_is_picked_up(self):
        self.assertEqual(fetch.snapshot_entry("AAPL")["info"]["currentPrice"], 300)
        self.path.write_text(json.dumps({"tickers": {"AAPL": self.entry(company("Apple Inc.", 320.0))}}), encoding="utf-8")
        os.utime(self.path, ns=(1, 1))
        self.assertEqual(fetch.snapshot_entry("AAPL")["info"]["currentPrice"], 320)

    def test_chart_price_replaces_the_saved_one_unless_the_shares_split(self):
        chart = dict(currency="USD", regularMarketPrice=306.0, regularMarketChangePercent=1.5, instrumentType="EQUITY")
        with patch.object(Refused, "chart", chart):
            info = fetch.quote("AAPL", [])
        self.assertEqual((info["currentPrice"], info["regularMarketChangePercent"], info["targetMeanPrice"]), (306, 1.5, 360))
        self.assertFalse({"previousClose", "regularMarketPreviousClose", "regularMarketTime"} & set(info))
        fetch._last_good.clear()
        with patch.object(Refused, "chart", dict(chart, regularMarketPrice=75.0)):
            self.assertNotIn("targetMeanPrice", fetch.quote("AAPL", []))

    def test_a_newer_quote_in_memory_wins(self):
        with patch.object(Refused, "info", company("Apple Inc.", 310.0)):
            fetch.quote("AAPL", [])
        fetch.yahoo_quote.clear()
        info = fetch.quote("AAPL", [])
        self.assertEqual((info["currentPrice"], info["quote_saved"], info.get("quote_source")), (310, True, None))
        self.finnhub.assert_not_called()

    def test_london_quote_is_converted_once(self):
        self.write(**{"HSBA.L": self.entry(dict(company("HSBC Holdings plc", 1200.0), currency="GBp"))})
        for _ in range(2):
            info = fetch.quote("HSBA.L", [])
            self.assertEqual((info["currency"], info["currentPrice"], info["targetMeanPrice"]), ("GBP", 12, 14.4))

    def test_peers_come_from_the_snapshot(self):
        with patch.object(fetch, "statements", return_value=[]):
            table, status = fetch.peers_table("AAPL", "", [])
        self.assertEqual(list(table["Ticker"]), ["DELL", "HPQ"])
        self.assertEqual(list(table["Forward P/E"]), [25, 25])
        self.assertEqual(status["confidence"], "normal")
        self.assertIn("saved on 2026-12-25", status["reason"])
        self.finnhub.assert_not_called()


class ReportTests(SnapshotCase):
    def data(self, live):
        history = pd.DataFrame({"Close": [297.0, 300.0]}, index=pd.to_datetime(["2026-12-24", "2026-12-28"]))
        rows = [dict(fiscal_date=f"{year}-09-30", revenue=sales, net_income=income, operating_income=sales * .3, cfo=income * 1.1,
                     capex=-12e9, equity=80e9, assets=370e9, debt=95e9, total_cash=60e9)
                for year, sales, income in ((2026, 470e9, 150e9), (2025, 416e9, 130e9), (2024, 391e9, 115e9))]
        infos = {s: e["info"] for s, e in self.saved().items()}
        self.reset()
        answer = property(lambda ticker: infos[ticker.symbol]) if live else Refused.info
        choice = dict(self.peers)
        with patch.object(Refused, "info", answer), patch.object(fetch, "statements", return_value=[]), \
                patch.object(fetch, "earnings_dates", return_value={}), patch.object(fetch, "filings", return_value=[]), \
                patch.object(fetch, "select_peers", **({"return_value": choice} if live else {"side_effect": TimeoutError})):
            info = fetch.quote("AAPL", [])
            reply = (info, fetch.price_action(history["Close"], history["Close"]), rows, {}, {}, fetch.analyst_consensus(info), [], [])
            with patch.object(fetch, "yahoo_snapshot", return_value=reply) as load:
                data = fetch.get_stock_data("AAPL")
            self.assertEqual(load.clear.called, not live)
        return data

    def test_verdict_thesis_and_pdf_match_live_yahoo(self):
        live, stored = self.data(True), self.data(False)
        self.assertEqual((live["quote_source"], stored["quote_source"]), ("yahoo", "snapshot"))
        self.assertIsNone(live["retry_at"])
        self.assertTrue(stored["retry_at"])
        first, second = analyzer.prepare_snapshot(live), analyzer.prepare_snapshot(stored)
        self.assertTrue(second["headline"]["fair"])
        self.assertTrue(all(part["weight"] for part in second["headline"]["components"]))
        self.assertEqual(first["headline"]["fair"], second["headline"]["fair"])
        a, b = analyzer.build_executive_thesis(first), analyzer.build_executive_thesis(second)
        for key in ("stance", "conviction_label", "stance_label", "thesis_text"):
            self.assertEqual(a[key], b[key], key)
        date = stored["quote_snapshot_date"]
        text = " ".join(" ".join(p.extract_text() for p in PdfReader(BytesIO(analyzer.research_pdf(stored))).pages).split())
        self.assertIn(f"{b['stance']} · {b['conviction_label']}", text)
        self.assertIn(f"Yahoo snapshot {date} · SEC EDGAR", text)
        self.assertNotIn("Finnhub", text)
        self.assertIn(date, analyzer.disclosures(stored)[0])
        self.assertEqual(ui.scorecard_html(first), ui.scorecard_html(second))

    def page(self, data):
        def page():
            import main
            main.main()
        with patch.object(fetch.time, "sleep", REAL_SLEEP), \
                patch.object(ui, "snapshot", return_value=data), patch.object(ui, "cached_insider_filings", return_value={}), \
                patch.object(ui, "cached_fii", return_value={}), patch.object(ui, "cached_risk_themes", return_value=[]), \
                patch.object(ui, "cached_business_signals", return_value=dict(source="none", points={})), \
                patch.object(ui, "dossier", return_value=b"%PDF"):
            app = AppTest.from_function(page, default_timeout=30)
            app.query_params["ticker"] = "AAPL"
            app.run()
        self.assertFalse(app.exception, app.exception)
        return app

    def test_page_names_the_snapshot(self):
        data = self.data(False)
        app = self.page(data)
        date = data["quote_snapshot_date"]
        self.assertTrue(any(f"saved on {date}" in note.value for note in app.caption))
        self.assertTrue(any(f"Quote: Snapshot ({date})" in str(block.proto) for block in app.get("html")))
        self.assertFalse(any("temporarily unavailable" in note.value for note in app.info))

    def test_every_page_ends_with_the_disclaimer_and_contact(self):
        company_page = self.data(False)
        fund = dict(company_page, quoteType="ETF", name="Example Fund")
        for kind, data, marker in (("company", company_page, None), ("fund", fund, ui.FUND_NOTICE),
                                   ("unknown", dict(ticker="ZZZZZZ"), "Ticker not found"),
                                   ("index", dict(ticker="^GSPC", quoteType="INDEX", price=1.0), "Not supported")):
            with self.subTest(kind=kind):
                app = self.page(data)
                if marker:
                    self.assertTrue(any(marker in note.value for note in [*app.info, *app.warning]))
                notes = [note.value for note in app.caption]
                self.assertEqual(sum("not investment advice" in note for note in notes), 1)
                self.assertIn(ui.ISSUES_URL, notes[-1])


class SharedStateTests(SnapshotCase):
    def test_callers_cannot_change_the_saved_quote(self):
        with patch.object(Refused, "info", company("Apple Inc.")):
            fetch.quote("AAPL", [])["forwardEps"] = -1
        self.assertEqual(fetch._last_good()["quotes"]["AAPL"][1]["forwardEps"], 12)


class BuilderTests(SnapshotCase):
    def setUp(self):
        super().setUp()
        self.answers = {}
        patch.object(Refused, "info", property(self.answer)).start()
        patch.object(build, "select_peers", return_value=dict(symbols=["DELL"], confidence="normal", reason="r")).start()

    def answer(self, ticker):
        info = self.answers.get(ticker.symbol, TimeoutError("blocked"))
        if isinstance(info, Exception):
            raise info
        return info

    def test_only_healthy_quotes_replace_saved_ones(self):
        before = self.saved()
        thin = {k: v for k, v in company("HP Inc.", 31.0).items() if k not in build.DETAILS}
        self.answers.update(AAPL=dict(company("Apple Inc.", 310.0), phone="x", beta=float("nan")), HPQ=thin)
        started = ago(seconds=1)
        self.assertEqual(build.main(["AAPL", "DELL", "HPQ"]), 0)
        after = self.saved()
        self.assertEqual((after["DELL"], after["HPQ"]), (before["DELL"], before["HPQ"]))
        self.assertEqual(after["AAPL"]["info"]["currentPrice"], 310)
        self.assertGreaterEqual(after["AAPL"]["fetched_at"], started)
        self.assertEqual(after["AAPL"]["peers"]["symbols"], ["DELL"])
        self.assertFalse({"phone", "beta"} & set(after["AAPL"]["info"]))

    def test_total_failure_leaves_the_file_alone(self):
        before = self.path.read_bytes()
        self.assertEqual(build.main([]), 1)
        self.assertEqual(self.path.read_bytes(), before)
        for reply in ({}, {"trailingPegRatio": None}, dict(longName="Apple Inc.")):
            self.answers["AAPL"] = reply
            self.assertEqual(build.main(["AAPL"]), 1)
            self.assertEqual(self.path.read_bytes(), before)

    def test_a_failed_or_empty_peer_choice_keeps_the_saved_set(self):
        self.answers["AAPL"] = company("Apple Inc.", 310.0)
        for reply in (dict(side_effect=TimeoutError), dict(return_value=dict(symbols=[], confidence="none", reason=""))):
            with patch.object(build, "select_peers", **reply):
                build.main(["AAPL"])
            self.assertEqual(self.saved()["AAPL"]["peers"], self.peers)

    def test_an_unreadable_file_is_never_replaced(self):
        self.answers["AAPL"] = company("Apple Inc.")
        self.path.write_text("broken", encoding="utf-8")
        with self.assertRaises(ValueError):
            build.main(["AAPL"])
        self.assertEqual(self.path.read_text(encoding="utf-8"), "broken")

    def test_requests_are_spaced_and_stop_when_throttled(self):
        pauses = []
        with patch.object(build.time, "sleep", pauses.append):
            yahoo = build.Yahoo()
            for symbol in build.CORE:
                self.assertFalse(build.update_quote({}, symbol, yahoo))
        self.assertEqual(len(pauses), build.MAX_FAILURES)
        self.assertTrue(all(1.5 <= pause <= 2.5 for pause in pauses))


if __name__ == "__main__":
    unittest.main()
