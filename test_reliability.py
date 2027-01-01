"""Offline regression tests: a failing provider, file or report must never take down the page."""
from contextlib import ExitStack
from datetime import date
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch

from curl_cffi.requests import exceptions as curl
import requests
from streamlit.testing.v1 import AppTest
from yfinance.exceptions import YFRateLimitError

import data_fetcher as fetch
import fii_tracker as fii
import insider_tracker as insiders
import main

NO_SIGNALS = dict(source="none", points={})
SECTIONS = ("Overview", "Financials", "Valuation & Peers", "Filings & Earnings", "Sales & Ownership")
INSIDERS = dict(insiders.summarize([]), trades=[], notices=[], warnings=[], is_foreign_filer=False, unavailable=False)


def company(**extra):
    return dict(dict(
        ticker="TEST", name="Test Corp", quoteType="EQUITY", price=100, currency="USD", financial_currency="USD",
        sector="Technology", industry="Software", peers_resolved=True, market_cap=1e11, shares_outstanding=1e9, ttm_fcf=5e9,
        analyst_targets={"mean": 120}, trailing_eps=4, forward_eps=5,
        financials=[dict(fiscal_date="2026-06-30", revenue=5e10, net_income=1e10, operating_income=1.2e10, cfo=7e9,
                         capex=2e9, equity=4e10, assets=9e10)]), **extra)


def page():
    import main
    main.main()


class PageTests(unittest.TestCase):
    def draw(self, section="Overview", ticker="TEST", **replaced):
        """Draw one tab, replacing functions in main. Returns the app and the failures it logged."""
        report = Mock()
        defaults = dict(snapshot=Mock(return_value=company()), cached_insider_filings=Mock(return_value=INSIDERS),
                        cached_fii=Mock(return_value=dict(status="empty")), cached_risk_themes=Mock(return_value=[]),
                        cached_business_signals=Mock(return_value=NO_SIGNALS), dossier=Mock(return_value=b"%PDF"),
                        report_failure=report)
        with ExitStack() as stack:
            for name, value in (defaults | replaced).items():
                if value is not None:
                    stack.enter_context(patch.object(main, name, value))
            app = AppTest.from_function(page, default_timeout=30)
            app.query_params["ticker"] = ticker
            app.run()
            app.session_state["research_section"] = section
            app.run()
        self.assertFalse(app.exception, app.exception)
        return app, report

    def texts(self, app):
        return " ".join(str(block.value) for kind in (app.warning, app.caption, app.info) for block in kind)

    def test_healthy_tabs_report_no_failure(self):
        for section in SECTIONS:
            app, report = self.draw(section)
            report.assert_not_called()
            self.assertNotIn("could not be shown", self.texts(app))

    def test_failed_pdf_costs_only_the_button(self):
        app, report = self.draw(dossier=Mock(side_effect=RuntimeError("font missing")))
        self.assertIn("PDF unavailable right now", self.texts(app))
        self.assertIn("Verdict and valuation", str([block.proto for block in app.get("html")]))
        self.assertIn("Questions or problems?", self.texts(app))
        report.assert_called()
        fund = company(quoteType="ETF")
        app, _ = self.draw(snapshot=Mock(return_value=fund), dossier=Mock(side_effect=RuntimeError("font missing")))
        self.assertIn("PDF unavailable right now", self.texts(app))

    def test_each_panel_fails_alone(self):
        for section, broken, name, survivor in (
                ("Overview", "executive", "The executive summary", "News, targets and background"),
                ("Financials", "piotroski_card", "Financials", "Revenue and profit"),
                ("Valuation & Peers", "valuation_sensitivity", "Valuation", "Peer snapshot"),
                ("Filings & Earnings", "risk_detector", "Annual report changes", "Latest earnings"),
                ("Sales & Ownership", "stakeholder_moves", "Insider and fund activity", None)):
            with self.subTest(panel=broken):
                app, report = self.draw(section, **{broken: Mock(side_effect=ValueError("odd data"), __name__=broken)})
                text = self.texts(app)
                self.assertIn("Questions or problems?", text)
                self.assertIn(f"{name} could not be shown", text)
                self.assertNotIn("odd data", text)  # Details belong in the log.
                self.assertEqual({call.args[0] for call in report.call_args_list}, {name})
                if survivor:
                    self.assertIn(survivor, str([block.proto for block in [*app.get("html"), *app.markdown]]))

    def test_fragments_guard_themselves(self):
        app, _ = self.draw("Financials", statement_periods=Mock(side_effect=KeyError("revenue")))
        self.assertIn("Financial history could not be shown", self.texts(app))
        with patch.object(main.earnings, "sec_user_agent", side_effect=OSError("secrets")):
            app, _ = self.draw("Filings & Earnings")
        self.assertIn("Latest earnings could not be shown", self.texts(app))

    def test_loading_failure_keeps_the_header_and_footer(self):
        app, report = self.draw(snapshot=Mock(side_effect=RuntimeError("unexpected")))
        self.assertIn("Overview could not be shown for TEST", self.texts(app))
        self.assertIn("Questions or problems?", self.texts(app))
        report.assert_called()

    def test_guard_lets_streamlit_control_flow_through(self):
        from streamlit.runtime.scriptrunner_utils.exceptions import RerunException, StopException
        for signal in (StopException(), RerunException(None)):
            with self.assertRaises(type(signal)), main.section_guard("Panel"):
                raise signal

    def test_unresolved_isin_reads_as_not_found(self):
        main.snapshot.clear()
        fetch.yahoo_snapshot.clear()
        with patch("yfinance.utils.get_ticker_by_isin", side_effect=YFRateLimitError()), \
                patch("yfinance.cache.get_isin_cache") as saved:
            saved.return_value.lookup.return_value = None
            app, report = self.draw(ticker="US0378331005", snapshot=None)
            self.assertEqual(fetch.earnings_dates.__wrapped__("US0378331005"), {})
        self.assertIn("Ticker not found", self.texts(app))
        report.assert_not_called()

    def test_failed_insider_lookup_runs_once_per_page(self):
        outage = Mock(return_value=dict(error="SEC filings are temporarily unavailable.", temporary=True))
        self.draw(cached_insider_filings=outage)
        self.assertEqual(outage.call_count, 2)  # Once for each of the two runs.


class FundTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "fii.db"
        source = Path(fii.__file__).read_text(encoding="utf-8")
        schema = re.search(r"(CREATE TABLE IF NOT EXISTS institutions.*?)\"\"\"", source, re.S)[1]
        with fii.closing(sqlite3.connect(path)) as db:
            db.executescript(schema)
            db.execute("INSERT INTO reports VALUES ('1','2026Q3','2026-11-14')")
            db.commit()
        patcher = patch.object(fii, "DB_PATH", path)
        patcher.start()
        self.addCleanup(patcher.stop)
        main._fii_summary.clear()
        self.addCleanup(main._fii_summary.clear)

    def lookup(self, isin, reply):
        ticker = Mock()
        type(ticker).isin = property(Mock(side_effect=isin) if isinstance(isin, Exception) else lambda self: isin)
        with patch("yfinance.Ticker", return_value=ticker), patch.object(requests, "post") as post:
            post.return_value.json.return_value = reply
            return main.cached_fii("QQZ", 1)

    def test_provider_errors_become_a_message_and_are_not_cached(self):
        for error in (YFRateLimitError(), curl.Timeout("slow"), curl.ConnectionError("down"), AttributeError("shape")):
            with self.subTest(error=type(error).__name__):
                self.assertEqual(self.lookup(error, [{"warning": "No identifier found."}]), {"status": "error"})
        self.assertEqual(self.lookup("-", [{"warning": "No identifier found."}]), {"status": "unresolved"})

    def test_odd_openfigi_replies(self):
        for reply in ([], {"error": "busy"}, [None], "text", None):
            with self.subTest(reply=reply):
                self.assertEqual(self.lookup("-", reply), {"status": "error"})

    def test_unreadable_database(self):
        Path(fii.DB_PATH).write_bytes(b"not a database, only some text that is long enough to be read")
        self.assertEqual(main.cached_fii("QQZ", 1), {"status": "error"})


class InsiderTests(unittest.TestCase):
    def trades(self, day):
        return insiders.parse_form4(f"""<ownershipDocument><reportingOwner><reportingOwnerId><rptOwnerCik>1</rptOwnerCik>
            <rptOwnerName>Pat Doe</rptOwnerName></reportingOwnerId></reportingOwner><nonDerivativeTransaction>
            <transactionDate><value>{day}</value></transactionDate>
            <transactionCoding><transactionCode>P</transactionCode></transactionCoding><transactionAmounts>
            <transactionShares><value>10</value></transactionShares>
            <transactionPricePerShare><value>5</value></transactionPricePerShare></transactionAmounts>
            </nonDerivativeTransaction></ownershipDocument>""", "2026-12-11", "https://www.sec.gov/a.htm")

    def test_trade_dates(self):
        for raw, day in (("2026-12-10", "2026-12-10"), (" 2026-12-10-05:00 ", "2026-12-10"), ("2026-12-10Z", "2026-12-10"),
                         ("12/10/2026", ""), ("2026-02-30", ""), ("", "")):
            self.assertEqual(self.trades(raw)[0]["trade_date"], day, raw)
        with patch.object(main, "st") as display:
            main.trade_table(insiders.group_trades(self.trades("2026-12-10-05:00")))
        self.assertIn("Pat Doe", display.html.call_args.args[0])

    def test_unreadable_dates_are_left_out_and_last_day_counts(self):
        recent = dict(filingDate=["2026-12-11"] * 2, form=["4"] * 2, accessionNumber=["0-1", "0-2"], primaryDocument=["a.xml", "b.xml"])
        batches = [self.trades("2026-12-31-05:00"), self.trades("soon")]
        with patch.object(insiders, "sec_cik", return_value=1), patch.object(insiders, "_load", side_effect=batches), \
                patch.object(insiders, "sec_json", return_value={"filings": {"recent": recent}}):
            result = insiders.insider_activity("TEST", date(2026, 12, 31))
        self.assertEqual([row["trade_date"] for row in result["trades"]], ["2026-12-31"])

    def test_only_outages_skip_the_cache(self):
        today = date(2026, 12, 31)
        for answer, calls in ((dict(error="down", temporary=True), 2), (dict(INSIDERS, unavailable=True), 2),
                              (dict(error="No SEC company identifier was found for this ticker."), 1), (INSIDERS, 1)):
            main._insider_filings.clear()
            with self.subTest(answer=answer), patch.object(insiders, "insider_activity", return_value=answer) as load:
                self.assertEqual([main.cached_insider_filings("TEST", today) for _ in range(2)], [answer] * 2)
                self.assertEqual(load.call_count, calls)
        main._insider_filings.clear()
        with patch.object(insiders, "sec_cik", side_effect=AttributeError("a list")):
            self.assertTrue(insiders.insider_activity("TEST")["temporary"])


class SecRetryTests(unittest.TestCase):
    def setUp(self):
        for patcher in (patch.object(fetch, "sec_user_agent", return_value="test"), patch.object(fetch, "_sec_retry_from", 0.0),
                        patch.object(fetch, "_next_sec_request", 0.0)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def ask(self, *replies, **headers):
        responses = []
        for status in replies:
            response = requests.Response()
            response.status_code = status
            response.headers.update(headers)
            responses.append(response)
        with patch.object(requests, "get", side_effect=responses) as get, patch.object(fetch.time, "sleep") as sleep:
            try:
                status = fetch.sec_response("https://data.sec.gov/x.json").status_code
            except requests.HTTPError as exc:
                status = exc.response.status_code
        return status, get.call_count, max((call.args[0] for call in sleep.call_args_list), default=0)

    def test_one_retry_for_busy_answers_only(self):
        for busy in (429, 503):
            self.assertEqual(self.ask(busy, 200)[:2], (200, 2))
        for final in (403, 404, 500):
            self.assertEqual(self.ask(final)[:2], (final, 1))

    def test_wait_is_bounded(self):
        for asked, wait in (("600", fetch.SEC_RETRY_SECONDS), ("0", .15), ("-5", .15), ("Wed, 21 Oct 2026 07:28:00 GMT", 1)):
            self.assertLessEqual(self.ask(429, 200, **{"Retry-After": asked})[2], wait, asked)

    def test_failed_retry_starts_a_cooldown(self):
        self.assertEqual(self.ask(429, 429)[:2], (429, 2))
        self.assertEqual(self.ask(429)[:2], (429, 1))


class MemoryTests(unittest.TestCase):
    def test_last_good_is_bounded_and_keeps_the_newest(self):
        store = {}
        for n in range(fetch.LAST_GOOD_LIMIT + 10):
            fetch._remember(store, n, n)
            fetch._remember(store, 0, "kept fresh")
        self.assertEqual(fetch.LAST_GOOD_LIMIT, 256)
        self.assertEqual(len(store), 256)
        self.assertIn(0, store)
        self.assertNotIn(1, store)

    def test_failures_can_change_while_quotes_load(self):
        fetch._last_good.clear()
        self.addCleanup(fetch._last_good.clear)
        failures, stop, errors = fetch._last_good()["failures"], threading.Event(), []

        def write():
            n = 0
            while not stop.is_set():
                fetch._remember(failures, f"W{n}", 0)
                n += 1

        def read():
            try:
                for _ in range(300):
                    fetch.quote("TEST", [])
            except RuntimeError as exc:
                errors.append(exc)
        with patch.object(fetch, "yahoo_quote", return_value=dict(longName="Test", currency="USD", currentPrice=1)), \
                patch.object(fetch.time, "sleep"):
            writer, reader = threading.Thread(target=write), threading.Thread(target=read)
            writer.start()
            reader.start()
            reader.join()
            stop.set()
            writer.join()
        self.assertEqual(errors, [])

    def test_every_data_cache_has_limits(self):
        for path in Path(main.__file__).parent.glob("*.py"):
            for options in re.findall(r"^@st\.cache_data(.*)$", path.read_text(encoding="utf-8"), re.M):
                self.assertIn("ttl=", options, path.name)
                self.assertIn("max_entries=", options, path.name)


class SearchListTests(unittest.TestCase):
    def setUp(self):
        main._security_index.clear()
        self.addCleanup(main._security_index.clear)

    def test_missing_or_corrupt_lists(self):
        real = Path.read_text

        def read(bad):
            def text(path, *args, **kwargs):
                if path.name in bad:
                    if isinstance(bad[path.name], Exception):
                        raise bad[path.name]
                    return bad[path.name]
                return real(path, *args, **kwargs)
            return text
        for broken in (FileNotFoundError("gone"), "{bad", "[]", "{}", json.dumps({"A": None})):
            with self.subTest(broken=broken):
                main._security_index.clear()
                with patch.object(Path, "read_text", read({"search_stocks.json": broken})):
                    self.assertGreater(len(main._security_index()), 5000)
                main._security_index.clear()
                with patch.object(Path, "read_text", read({"search_stocks.json": broken, "sec_companies.json": broken})):
                    self.assertEqual(main._security_index()["MSFT"][0], "Microsoft Corporation")


if __name__ == "__main__":
    unittest.main()
