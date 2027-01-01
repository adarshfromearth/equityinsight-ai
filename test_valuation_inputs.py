"""Offline checks for the inputs behind fair value and the annual ratios: share counts, cash flow, multiples, currencies and fiscal years."""
import unittest
from unittest.mock import Mock, patch

import pandas as pd

import analyzer
import data_fetcher as fetch
import dcf_model as model
import main


def stamp(day):
    return int(pd.Timestamp(day, tz="UTC").timestamp())


def company(**extra):
    row = dict(fiscal_date="2025-12-31", revenue=1000, net_income=100, cfo=150, capex=-50, diluted_shares=20)
    return dict(dict(ticker="ANY", price=50, market_cap=1000, shares_outstanding=20, currency="USD", financial_currency="USD",
                     total_cash=100, total_debt=100, sector="Technology", industry="Software", peers_resolved=True,
                     financials=[row, dict(row, fiscal_date="2024-12-31"), dict(row, fiscal_date="2023-12-31")]), **extra)


class ShareCountTests(unittest.TestCase):
    def test_every_share_class_counts(self):
        # Yahoo lists 9 shares of one class, while the market value and statements cover 20.
        one_class = company(shares_outstanding=9)
        self.assertEqual(model.company_shares(one_class), 20)
        self.assertEqual(model.run_forward_dcf(one_class)["implied_price"], model.run_forward_dcf(company())["implied_price"])
        self.assertIsNone(model.valuation_warning(one_class, None))

    def test_ebitda_multiples_use_every_class(self):
        peers = [{"Ticker": "A", "EV/EBITDA": 10}]
        value, _ = model.peer_fair_value(company(shares_outstanding=9, ttm_ebitda=100, peers=peers))
        self.assertEqual(value, 50)

    def test_listed_count_stands_without_support(self):
        # Partners' units lift the market value, but the statements only cover the listed shares.
        self.assertEqual(model.company_shares(company(shares_outstanding=20, market_cap=4000)), 20)
        # A newer price against an older market value is not a second share class.
        self.assertEqual(model.company_shares(company(price=42)), 20)
        self.assertEqual(model.company_shares(company(shares_outstanding=9, financials=[])), 9)
        self.assertEqual(model.company_shares(company(shares_outstanding=9, market_cap=None)), 9)
        self.assertIsNone(model.company_shares({}))


class TrailingCashTests(unittest.TestCase):
    annual = dict(fiscal_date="2026-08-31", cfo=15.8e9, capex=-6.4e9)

    def flow(self, statement=None, annual=None, **info):
        return fetch.fallback_trailing_fcf(statement, info, self.annual if annual is None else annual)

    def test_statements_beat_the_quote(self):
        statement = dict(fiscal_date="2026-11-30", cfo=16e9, capex=-7e9)
        self.assertEqual(self.flow(statement, mostRecentQuarter=stamp("2026-11-22"), freeCashflow=12e9, operatingCashflow=16e9),
                         (9e9, False))
        self.assertEqual(self.flow(dict(statement, capex=-20e9))[0], -4e9)

    def test_quote_cannot_exceed_operating_cash(self):
        quote = dict(mostRecentQuarter=stamp("2026-11-22"), operatingCashflow=16.6e9)
        self.assertEqual(self.flow(freeCashflow=19.7e9, **quote), (None, False))
        self.assertEqual(self.flow(freeCashflow=9e9, **quote), (9e9, True))

    def test_calendar_dates_do_not_make_a_new_period(self):
        # The fiscal year closed on 3 October but the statement is dated 30 September.
        annual = dict(fiscal_date="2026-09-30", cfo=19.3e9, capex=-8.7e9)
        quote = dict(mostRecentQuarter=stamp("2026-10-03"), freeCashflow=7.5e9, operatingCashflow=19.3e9)
        self.assertEqual(self.flow(None, annual, **quote), (None, False))
        self.assertEqual(self.flow(dict(fiscal_date="2026-10-03", cfo=19.3e9, capex=-8.7e9), annual, **quote), (None, False))

    def test_annual_report_without_a_cash_flow_statement(self):
        annual = dict(fiscal_date="2026-10-31", cfo=None, capex=None)
        statement = dict(fiscal_date="2026-11-01", cfo=40e9, capex=-1e9)
        self.assertEqual(self.flow(statement, annual), (39e9, False))
        self.assertEqual(self.flow(None, {}), (None, False))


class MultipleTests(unittest.TestCase):
    def history(self, *incomes):
        years = [dict(fiscal_date=f"{2025 - i}-12-31", net_income=n, diluted_shares=10) for i, n in enumerate(incomes)]
        closes = pd.DataFrame({"Close": 100.}, index=pd.to_datetime([y["fiscal_date"] for y in years]))
        return fetch.historical_multiples(years, closes).get("historical_pe")

    def test_near_zero_profit_years_are_left_out(self):
        self.assertEqual(self.history(50, 1, 40), 22.5)   # 20, 1,000 and 25 times earnings.
        self.assertIsNone(self.history(50, 1, 2))         # One usable year is not a history.
        self.assertEqual(self.history(50, 10, 40), 25)    # Exactly 100 times still counts, as for peers.

    def test_peer_sales_multiple_needs_one_currency(self):
        def sales_multiple(reporting):
            info = dict(longName="Peer", currency="USD", financialCurrency=reporting, currentPrice=10, marketCap=1e9, trailingPE=15,
                        enterpriseToRevenue=2.3, revenueGrowth=.1, profitMargins=.1, returnOnEquity=.1, operatingMargins=.1,
                        sector="Technology", industry="Semiconductors")
            fetch._peer_record.clear()
            with patch.object(fetch, "peer_profile", return_value=info), patch.object(fetch, "statements", return_value=[]), \
                    patch.object(fetch, "statement_fx_rate", return_value=.03):
                return fetch._peer_record("PEER")["EV/Sales"]
        self.assertEqual(sales_multiple("USD"), 2.3)
        self.assertIsNone(sales_multiple("TWD"))
        fetch._peer_record.clear()


class GapNoteTests(unittest.TestCase):
    def note(self, **extra):
        return analyzer.compute_blended_fair_value(company(**extra))["divergence_note"]

    def test_peer_multiple(self):
        note = self.note(financials=[], forward_eps=5, peers=[{"Ticker": "A", "Forward P/E": 20}], analyst_targets={"mean": 60})
        self.assertIn("above 12-month analyst consensus, mainly due to peer multiples: 20.0x expected earnings, "
                      "against 12.0x in analyst targets.", note)
        self.assertIn("20.0x expected earnings (half from its own past P/E), against", self.note(
            financials=[], forward_eps=5, historical_pe=20, peers=[{"Ticker": "A", "Forward P/E": 20}], analyst_targets={"mean": 60}))

    def test_cash_flow_assumptions(self):
        fair = analyzer.compute_blended_fair_value(company())["fair"]
        self.assertIn("first-year growth moving to 2.5%, discounted at", self.note(analyst_targets={"mean": fair * 1.6}))
        self.assertIn("debt net of cash takes", self.note(analyst_targets={"mean": fair * 1.6}, total_debt=1100))
        heavy = dict(company()["financials"][0], cfo=150, capex=-90)
        self.assertIn("CapEx takes 60% of operating cash flow", self.note(analyst_targets={"mean": fair * 1.6}, financials=[heavy] * 3))

    def test_only_gaps_over_a_fifth(self):
        for target, shown in ((125, False), (125.2, True), (100, False), (83.2, True)):
            result = model.compute_blended_fair_value(dict(price=100, forward_eps=5, peers=[{"Forward P/E": 20}],
                                                           analyst_targets={"mean": target}))
            gap = abs(result["blended_fair_value"] / target - 1)
            self.assertEqual(bool(result["divergence_note"]), gap > .2, (target, gap))


class MissingDcfNoteTests(unittest.TestCase):
    """A company without a DCF must not be told that unusual cash flow removed it."""

    def view(self, **extra):
        # Earnings support a value far above the price, which raises the warning.
        data = dict(company(forward_eps=20, peers=[{"Ticker": "A", "Forward P/E": 20}], analyst_targets={"mean": 300}), **extra)
        snapshot = analyzer.prepare_snapshot(data)
        valuation = snapshot["headline"]
        self.assertTrue(valuation["is_cashflow_outlier"])
        self.assertEqual(analyzer.thesis_stance(snapshot)["stance"], "HOLD")
        threats = dict(analyzer.build_swot_analysis(snapshot)["threats"])
        return valuation["valuation_warning"], valuation["raw_dcf_fair_value"], "Unusual cash flow" in threats

    def test_each_reason_is_named(self):
        burning = [dict(row, cfo=50, capex=-90) for row in company()["financials"]]
        for reason, extra in (("free cash flow is not positive", dict(financials=burning)),
                              ("financial firms", dict(sector="Financial Services", industry="Banks - Diversified")),
                              ("currencies differ", dict(financial_currency="EUR")),
                              ("figures are missing", dict(total_debt=None))):
            with self.subTest(reason):
                warning, raw, threat = self.view(**extra)
                self.assertIsNone(raw)
                self.assertIn(reason, warning)
                self.assertNotIn("one-time", warning)
                self.assertFalse(threat)

    def test_a_removed_dcf_keeps_its_warning(self):
        warning, raw, threat = self.view(ttm_fcf=900, ttm_revenue=1000)
        self.assertIsNotNone(raw)
        self.assertIn("one-time cash flow", warning)
        self.assertTrue(threat)


class ReportingYearTests(unittest.TestCase):
    """Yahoo can add a year with only revenue and EPS before the full report is out."""
    FULL = dict(operating_income=200, equity=500, assets=900, debt=250, true_debt_to_equity=.5)

    def snapshot(self, newest=None, **extra):
        data = company(comparison_metrics={"ROE (%)": 30}, total_cash=50, **extra)
        for row in data["financials"]:
            row.update(self.FULL)
        if newest is not None:
            data["financials"].insert(0, dict(fiscal_date="2026-12-31", **newest))
        return analyzer.prepare_snapshot(data)

    def test_partial_newest_year_falls_back(self):
        expected = {"Operating Margin": 20, "FCF Margin": 10, "ROE": 30, "Debt / Equity": .5}
        blank = dict(revenue=None, net_income=None, cfo=None, equity=float("nan"))
        for newest in (dict(revenue=5000, diluted_eps=9), blank, None):
            with self.subTest(newest=newest):
                data = self.snapshot(newest)
                core = dict(analyzer.core_ratio_values(data))
                for label, value in expected.items():
                    self.assertAlmostEqual(core[label], value)
                with patch.object(main, "st") as ui:
                    main.quality_card(data)
                ui.markdown.assert_called_once_with("**Core ratios** · FY 2025")
                # The sales split must not pair one year's revenue with another year's costs.
                self.assertAlmostEqual(analyzer.build_dollar_of_sales_breakdown(data)["profit_kept"], .1)
                named = "kept a solid 10.0% of sales as profit in FY 2025" if newest else "keeps a solid 10.0% of sales as profit"
                self.assertIn(named, analyzer.business_quality(data)[1])

    def test_complete_newest_year_is_used(self):
        newest = dict(self.FULL, revenue=1000, net_income=300, cfo=400, capex=-100, equity=-5, true_debt_to_equity=-50)
        data = self.snapshot(newest)
        self.assertEqual(analyzer.fiscal(analyzer.reporting_year(data)), "FY 2026")
        core = dict(analyzer.core_ratio_values(data))
        self.assertAlmostEqual(core["FCF Margin"], 30)
        self.assertIsNone(core["Debt / Equity"])  # Negative equity is an answer, not a gap to fill from last year.

    def test_without_a_complete_year_the_newest_stands(self):
        rows = [dict(fiscal_date="2026-12-31", revenue=10), dict(fiscal_date="2025-12-31", revenue=9)]
        self.assertIs(analyzer.reporting_year(dict(financials=rows)), rows[0])
        self.assertEqual(analyzer.reporting_year({}), {})

    def test_the_partial_year_never_moves_fair_value(self):
        data = self.snapshot(dict(revenue=5000))
        with patch.object(analyzer, "reporting_year", lambda d: next(iter(d.get("financials") or []), {})):
            old = self.snapshot(dict(revenue=5000))
        self.assertEqual(data["headline"]["fair"], old["headline"]["fair"])

    def test_low_equity_message_needs_an_equity_figure(self):
        for equity, low in ((None, False), (float("nan"), False), (0, True), (-5, True)):
            with self.subTest(equity=equity):
                data = company(total_cash=50)
                for row in data["financials"]:
                    row.update(self.FULL, equity=equity, true_debt_to_equity=None)
                text = analyzer.business_quality(analyzer.prepare_snapshot(data))[1]
                self.assertIn("It owes more than it holds in cash", text)
                self.assertEqual("too low to compare" in text, low)


class TrailingPeriodTests(unittest.TestCase):
    """Yahoo can publish a quarter's revenue weeks before its profit and cash flow."""
    ENDS = ("2026-10-31", "2026-07-31", "2026-04-30", "2026-01-31", "2025-10-31")

    def quarters(self, partial=True):
        flows = dict.fromkeys(fetch.ROWS) | dict(net_income=20, operating_income=30, cfo=40, capex=-10, equity=100, debt=50)
        rows = [dict(flows, fiscal_date=end, revenue=100) for end in self.ENDS]
        rows[0]["revenue"] = 500
        if partial:
            rows[0] = dict(dict.fromkeys(fetch.ROWS), fiscal_date=self.ENDS[0], revenue=500)
        return rows

    def test_margins_never_mix_periods(self):
        late = [dict(fiscal_date=self.ENDS[0], revenue=800)]
        quote = dict(mostRecentQuarter=stamp("2026-11-01"), totalRevenue=800)
        for direct, info in (([], {}), (late, {}), ([], quote), (late, quote)):
            with self.subTest(direct=direct, info=info):
                notes = []
                row = fetch.aligned_statement(self.quarters(), direct, info, notes)
                self.assertEqual((row["fiscal_date"], row["revenue"], row["net_income"]), (self.ENDS[1], 400, 80))
                self.assertAlmostEqual(row["operating_margin_pct"], 30)
                self.assertIn("2026-1", notes[-1])  # Names the newer, incomplete period.

    def test_complete_results_use_the_newest_period(self):
        notes = []
        row = fetch.aligned_statement(self.quarters(False), [], dict(mostRecentQuarter=stamp("2026-11-01")), notes)
        self.assertEqual((row["fiscal_date"], row["revenue"], row["net_income"]), (self.ENDS[0], 800, 80))
        self.assertEqual(notes, [])

    def test_a_field_from_another_period_is_left_out(self):
        rows = self.quarters(False)
        rows[0]["cfo"] = rows[0]["capex"] = None
        rows[1]["operating_income"] = None
        row = fetch.aligned_statement(rows[:4] + [dict(rows[4], operating_income=None)])
        self.assertIsNone(row["operating_margin_pct"])
        self.assertIsNone(fetch.aligned_statement([]))

    def test_the_column_sits_by_date_and_models_keep_their_input(self):
        ticker, rows = Mock(), self.quarters()
        ticker.get_income_stmt.return_value = ticker.get_cash_flow.return_value = None
        with patch.object(fetch, "statement_records", side_effect=[rows, []]):
            history = fetch.resolve_statement_history(ticker, None, None, None, {}, [])
        self.assertEqual(history["ttm_statement"], fetch.trailing_statement(rows))
        full = dict(revenue=300, net_income=60, cfo=90, equity=100)
        annual = [dict(fiscal_date="2026-10-31", revenue=800), dict(full, fiscal_date="2025-10-31")]
        self.assertEqual(list(analyzer.statement_periods(dict(history, financials=annual))), ["FY 2026", "TTM (Q3 '26)", "FY 2025"])
        # Once the year is complete, an older rolling period adds nothing.
        annual[0].update(full)
        self.assertEqual(list(analyzer.statement_periods(dict(history, financials=annual))), ["FY 2026", "FY 2025"])

    def test_cash_margin_uses_revenue_from_its_own_period(self):
        rows = self.quarters()
        data = company(quarterly_financials=rows, ttm_aligned=fetch.aligned_statement(rows), signed_ttm_fcf=120, ttm_fcf=120,
                       ttm_revenue=800, ttm_period_end=self.ENDS[0], ttm_net_income=80)
        for end, expected in ((self.ENDS[1], 30), (None, 30), (self.ENDS[4], None)):
            with self.subTest(end=end):
                margin = analyzer.canonical_metrics(dict(data, fcf_period_end=end))["fcf_margin"]
                self.assertIsNone(margin) if expected is None else self.assertAlmostEqual(margin, expected)


if __name__ == "__main__":
    unittest.main()
