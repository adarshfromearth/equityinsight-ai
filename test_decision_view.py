"""Offline checks for the four-pillar Overview, sourced SWOT points and the hosted ownership fallback."""
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

import analyzer
import build_yahoo_snapshot as build
import data_fetcher as fetch
import main as ui
import news_summary


def _raise(name, exc):
    raise exc


ui.report_failure = _raise  # The page's safety nets must not hide a crash from these tests.

HOLDERS = dict(held=.665, saved_at="2026-12-30T06:02:38Z", institutions=[dict(Holder="Blackrock Inc.", pctHeld=.0796)],
               funds=[dict(Holder="Example Index Fund", pctHeld=.0319)])


def company(*titles, **extra):
    data = dict(ticker="NVDA", name="NVIDIA Corporation", currency="USD", financial_currency="USD", price=100, sector="Technology",
                industry="Semiconductors", peers_resolved=True, analyst_targets={"mean": 130}, comparison_metrics={"Rev Growth YoY (%)": 20},
                total_cash=60e9, total_debt=10e9, news=[dict(title=title, summary="") for title in titles],
                peers=[{"Ticker": "AMD", "Company": "Advanced Micro Devices, Inc.", "Forward P/E": 30, "Trailing P/E": 40},
                       {"Ticker": "INTC", "Company": "Intel Corporation", "Forward P/E": 20, "Trailing P/E": 25}],
                financials=[dict(fiscal_date="2026-01-31", revenue=200e9, net_income=100e9, operating_income=120e9, cfo=100e9,
                                 capex=5e9, equity=150e9, assets=250e9)])
    return dict(data, **extra)


def local(*titles, **extra):
    with patch.object(news_summary, "gemini_api_key", return_value=""):
        return analyzer.business_signals(company(*titles, **extra))


class SignalTests(unittest.TestCase):
    def test_headlines_reach_the_right_quadrant(self):
        cases = {
            "Nvidia unveils Rubin architecture for AI data centers": ("strengths", "Product rollout"),
            "NVDA partners with Siemens on factory software": ("opportunities", "New partnerships"),
            "Nvidia expands into the automotive market": ("opportunities", "Market expansion"),
            "AMD launches a cheaper chip to challenge Nvidia": ("threats", "Competitive pressure"),
            "Nvidia stock falls as new export controls hit China sales": ("threats", "Policy exposure"),
            "Nvidia warns of packaging shortages": ("weaknesses", "Supply constraints"),
        }
        for title, (group, lead) in cases.items():
            with self.subTest(title=title):
                result = local(title)
                self.assertEqual(result["source"], "headlines")
                self.assertEqual(list(result["points"]), [group])
                self.assertEqual(result["points"][group][0][0], lead)
                self.assertIn(title, result["points"][group][0][1])

    def test_noise_is_ignored(self):
        for title in ("5 Stocks I Like More Than Nvidia for 2027",
                      "When a stock trails a rival for five years, owners assume the worst",
                      "Samsung unveils a phone that uses an Nvidia chip",
                      "Nvidia says tariffs will not affect its costs",
                      "Nvidia faces a probe after it launches a chip",
                      "Will Nvidia expand into the car market?",
                      "Intel opens a new office", "", None):
            with self.subTest(title=title):
                self.assertEqual(local(title)["points"], {})

    def test_company_documents_count_without_the_name(self):
        release = ("• The company introduced two new systems this quarter.\n"
                   "Research and development 7,454 4,705 20,829 12,985\nNew partnerships\n"
                   "Gross margin was 47.9 percent, including a favorable impact from tariff refunds.\n"
                   "Research and development (R&D) expenses were $485 million in the quarter.\n"
                   "Cash used by working capital for the third quarter was primarily driven by lower inventories and by payments before we launched a van.\n"
                   "Forward-looking statements include risks such as tariffs and competition.")
        points = local(earnings_release=release)["points"]
        self.assertEqual(list(points), ["strengths"])
        self.assertTrue(points["strengths"][0][1].startswith("The company introduced two new systems"))

    def test_matrix_keeps_figures_beside_the_news(self):
        titles = ("Nvidia unveils Rubin architecture for AI data centers", "AMD launches a cheaper chip to challenge Nvidia",
                  "Nvidia stock falls as new export controls hit China sales")
        data = company(*titles)
        with patch.object(news_summary, "gemini_api_key", return_value=""):
            swot, plain = analyzer.build_swot_analysis(data), analyzer.build_swot_analysis(company())
            thesis = analyzer.build_executive_thesis(analyzer.prepare_snapshot(data), swot)
        self.assertEqual({lead for lead, _ in swot["threats"][:2]}, {"Policy exposure", "Competitive pressure"})
        self.assertIn(swot["threats"][2], plain["threats"])
        self.assertTrue(set(swot["strengths"][1:]) <= set(plain["strengths"]))
        self.assertIn("The main risk", thesis["thesis_text"])  # News points must not displace the explained risk.
        for points in swot.values():
            self.assertLessEqual(len(points), 3)
            for lead, detail in points:
                self.assertTrue(len(lead + detail) <= 140 and detail.endswith("."), detail)

    def gemini(self, reply, *titles):
        with patch.object(news_summary, "gemini_api_key", return_value="test"), \
                patch.object(news_summary, "gemini_json", **reply):
            return analyzer.business_signals(company(*titles))

    def test_gemini_quotes_are_checked_against_the_source(self):
        title = "Nvidia unveils Rubin architecture for AI data centers"
        good = self.gemini(dict(return_value=[dict(topic=4, quote="Nvidia unveils Rubin architecture")]), title)
        self.assertEqual(good, dict(source="gemini", points={"strengths": [
            ("Product rollout", "Nvidia unveils Rubin architecture. Watch customer adoption.")]}))
        self.assertEqual(self.gemini(dict(return_value=[]), title), dict(source="none", points={}))
        denial = "Nvidia said it will not enter the phone market this year"
        invented = [dict(topic=4, quote="Nvidia sold 9 million Rubin chips")]
        dropped = [dict(topic=7, quote="enter the phone market this year")]
        for reply, source_title, expected in (
                (dict(return_value=invented), title, "headlines"), (dict(return_value=dropped), denial, "none"),
                (dict(return_value=None), title, "headlines"), (dict(return_value=[{"topic": 1}]), title, "headlines"),
                (dict(return_value=["x"]), title, "headlines"), (dict(side_effect=RuntimeError("429")), title, "headlines")):
            with self.subTest(reply=reply):
                result = self.gemini(reply, source_title)
                self.assertEqual(result["source"], expected)
                self.assertNotIn("9 million", str(result))
        self.assertTrue(all(self.gemini(dict(side_effect=ImportError), title)["points"].values()))

    def test_gemini_topics_must_fit_the_quote(self):
        launch, partner = "Nvidia unveils Rubin architecture for AI data centers", "Nvidia partners with Siemens on factory software"
        refund = "Nvidia had a benefit of $0.26 per diluted share from IEEPA tariff refunds"
        halted = "Nvidia halted sales of the chip it launched in May"
        for i, quote in ((4, refund), (1, refund), (4, partner), (4, "the chip it launched in May")):
            with self.subTest(topic=i, quote=quote):
                reply = [dict(topic=i, quote=quote), dict(topic=5, quote=partner)]
                result = self.gemini(dict(return_value=reply), launch, partner, refund, halted)
                self.assertEqual(result, dict(source="gemini", points={"opportunities": [
                    ("New partnerships", partner + ". Watch contract revenue.")]}))
        # With nothing left, the keyword matches take over and also leave the refund out.
        self.assertEqual(self.gemini(dict(return_value=[dict(topic=4, quote=refund)]), refund), dict(source="none", points={}))

    def test_only_one_place_reads_the_key(self):
        for path in Path(__file__).parent.glob("*.py"):
            if path.name.startswith("test_"):
                continue
            reads = re.findall(r"(?:secrets|environ|getenv)[^\n]*GEMINI_API_KEY", path.read_text(encoding="utf-8"))
            self.assertEqual(len(reads), 2 if path.name == "news_summary.py" else 0, path.name)


class OwnershipTests(unittest.TestCase):
    def test_compact_summary(self):
        major = pd.DataFrame({"Value": {"insidersPercentHeld": .01, "institutionsPercentHeld": .665}})
        table = pd.DataFrame([dict(Holder=f"Fund {i}", pctHeld=i / 100, Shares=1) for i in range(1, 8)]
                             + [dict(Holder=None, pctHeld=.5), dict(Holder="No stake", pctHeld=None)])
        result = fetch.compact_ownership(major, table, None)
        self.assertEqual((result["held"], len(result["institutions"]), "funds" in result), (.665, 5, False))
        self.assertEqual(result["institutions"][0], dict(Holder="Fund 7", pctHeld=.07))
        for empty in (None, pd.DataFrame(), pd.DataFrame({"Other": [1]})):
            self.assertEqual(fetch.compact_ownership(empty, empty, empty), {})

    def test_verdict_uses_the_holder_summary(self):
        verdict = analyzer.build_smart_money_verdict({}, analyzer.with_ownership(dict(status="empty"), dict(ownership_summary=HOLDERS)))
        self.assertEqual(verdict["headline"], "Institutions hold 66.5% of shares")
        self.assertIn("institutions hold 66.5% of shares (Yahoo snapshot 2026-12-30)", verdict["sentence"])
        self.assertEqual(verdict["tone"], "gold")  # A level is not a buying or selling signal.
        only_holder = dict(institutions=[dict(Holder="Tiny", pctHeld=0)], funds=HOLDERS["funds"])
        sentence = analyzer.build_smart_money_verdict({}, dict(status="empty", ownership_summary=only_holder))["sentence"]
        self.assertIn("Example Index Fund holds 3.19%", sentence)
        self.assertIn("unavailable", analyzer.build_smart_money_verdict({}, dict(status="empty"))["sentence"])

    def test_quarterly_data_still_comes_first(self):
        quarterly = dict(status="ok", sentiment_signal="Strong Foreign Buying")
        self.assertIs(analyzer.with_ownership(quarterly, dict(ownership_summary=HOLDERS)), quarterly)

    def test_panel_never_dead_ends(self):
        with patch.object(ui, "st") as st:
            ui.fii_panel("AAPL", analyzer.with_ownership(dict(status="empty"), dict(ownership_summary=HOLDERS)))
            shown = str(st.mock_calls)
            for text in ("66.5%", "Blackrock Inc.", "7.96%", "Example Index Fund", "saved on 2026-12-30"):
                self.assertIn(text, shown)
            for status in ("empty", "error", "unresolved"):
                st.reset_mock()
                ui.fii_panel("7203.T", dict(status=status))
                self.assertNotIn("not bundled", str(st.mock_calls))
                self.assertTrue(st.info.called or st.warning.called)

    def test_builder_keeps_the_fuller_summary(self):
        major = pd.DataFrame({"Value": {"institutionsPercentHeld": .7}})
        table = pd.DataFrame([dict(Holder="New Holder", pctHeld=.09)])
        yahoo = SimpleNamespace(_ask=lambda action: action())
        for majors, expected in ((major, .7), (None, .665)):
            entry = dict(ownership=dict(HOLDERS))
            ticker = SimpleNamespace(major_holders=majors, institutional_holders=table, mutualfund_holders=table)
            with patch.object(fetch.yf, "Ticker", return_value=ticker):
                build.update_ownership(entry, "AAPL", yahoo)
            self.assertEqual(entry["ownership"]["held"], expected)

    def test_core_tickers_are_saved(self):
        saved = fetch._snapshot_tickers(str(fetch.SNAPSHOT_PATH), 0)
        self.assertEqual([s for s in build.CORE if "held" not in (saved[s].get("ownership") or {})], [])


class QualityTests(unittest.TestCase):
    def test_takeaway(self):
        def read(**extra):
            return analyzer.business_quality(analyzer.prepare_snapshot(company(**extra)))
        headline, text = read()
        self.assertEqual(headline, "Strong business quality")
        self.assertIn("NVIDIA keeps a strong 50.0% of sales as profit and grew revenue 20.0%", text)
        self.assertIn("more cash than debt", text)
        loss = [dict(fiscal_date="2026-01-31", revenue=10e9, net_income=-2e9, equity=5e9, debt=15e9, assets=30e9, true_debt_to_equity=3)]
        headline, text = read(financials=loss, total_cash=1e9, total_debt=15e9, comparison_metrics={"Rev Growth YoY (%)": -5})
        self.assertNotIn("Strong", headline)
        self.assertIn("loses $0.20 on every $1 of sales and shrank revenue 5.0%", text)
        self.assertIn("heavy at 3.0x", text)
        self.assertEqual(analyzer.business_quality(analyzer.prepare_snapshot(dict(ticker="X")))[0], "Not enough data")


class LayoutTests(unittest.TestCase):
    def page(self, section="Overview", choice=None, analyst=False):
        def page():
            import main
            main.main()
        data = fetch.normalize_stock_payload(company(
            "Nvidia unveils Rubin architecture for AI data centers", quoteType="EQUITY", ownership_summary=HOLDERS, issues=[],
            forensics=fetch.forensic([], None)))
        with patch.object(ui, "snapshot", return_value=data), patch.object(ui, "cached_insider_filings", return_value=dict(
                    trades=[], warnings=[], notices=[], unavailable=False, net_insider_usd=0, plain_english_summary="No trades.")), \
                patch.object(ui, "cached_fii", return_value=dict(status="empty")), patch.object(ui, "cached_risk_themes", return_value=[]), \
                patch.object(ui.earnings, "fetch_earnings_release", side_effect=ValueError), \
                patch.object(news_summary, "gemini_api_key", return_value=""), patch.object(ui, "dossier", return_value=b"%PDF"):
            ui.cached_business_signals.clear()
            app = AppTest.from_function(page, default_timeout=30)
            app.query_params["ticker"] = "NVDA"
            app.run()
            if section != "Overview":  # Opening a ticker always starts on Overview.
                app.session_state["research_section"] = section
                if choice:
                    app.session_state["ownership_reports"] = choice
                app.run()
                # Each tab opens with the company name instead of a section heading.
                opening = {"Financials": "Revenue and profit", "Valuation & Peers": "Peer snapshot",
                           "Filings & Earnings": "Latest earnings", "Sales & Ownership": "Where every $1.00 of sales goes"}[section]
                self.assertIn(opening, "".join(str(block.proto) for block in app.get("html")))
            ui.cached_business_signals.clear()
        self.assertFalse(app.exception, app.exception)
        return app

    def test_four_pillars_lead_and_details_are_closed(self):
        app = self.page()
        body = "".join(str(block.proto) for block in app.get("html"))
        order = [body.index(text) for text in ("Verdict and valuation", "Executive thesis", "report-summary", "Business quality", "case-panel", "Smart money verdict",
                                               "Details behind the verdict", "Executive Scorecard")]
        self.assertEqual(order, sorted(order))
        self.assertIn("Rubin architecture", body)
        self.assertIn("Institutions hold 66.5% of shares", body)
        labels = [box.label for box in app.expander]
        for label in ("My note", "Scorecard and fair value", "Financial health and cash flow", "Latest news", "Key drivers"):
            self.assertTrue(any(name.startswith(label) for name in labels), (label, labels))
        self.assertFalse([box.label for box in app.expander if box.proto.expanded])

    def test_every_tab_draws(self):
        for section in ("Financials", "Valuation & Peers", "Filings & Earnings", "Sales & Ownership"):
            with self.subTest(section=section):
                self.assertFalse([box.label for box in self.page(section).expander if box.proto.expanded])
        # One period control drives the chart and the statements, which stay closed until asked for.
        labels = [box.label for box in self.page("Financials").expander]
        self.assertEqual(labels, ["Financial statements", "Piotroski financial health checklist"])
        app = self.page("Sales & Ownership", "Funds · quarterly")
        self.assertIn("Blackrock Inc.", "".join(str(block.proto) for block in app.get("html")))


if __name__ == "__main__":
    unittest.main()
