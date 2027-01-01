"""Run with python test_invariants.py. Use --offline for deterministic checks only."""
import math
import re
import sys
import traceback
from numbers import Real
from unittest.mock import patch

import pandas as pd
import requests

import analyzer
import data_fetcher as fetch
import dcf_model as model
import main as ui
import peer_selection
import risk_diff
import insider_tracker as tracker


def _raise(name, exc):
    raise exc


ui.report_failure = _raise  # The page's safety nets must not hide a crash from these tests.

PEER_ARCHETYPES = {"MSFT", "WMT", "JPM", "AAPL", "SPCX", "TSM"}
TICKERS = ["GE", "ABUS", "ABBV", "AVGO", "MSFT", "WMT", "AMZN", "GOOGL", "AAPL", "SPCX", "COHR", "JPM", "TSM", "BA", "NVDA", "BE"]


NO_SIGNALS = dict(source="none", points={})


def clean(value, path="root"):
    if isinstance(value, pd.DataFrame):
        clean(value.to_dict("records"), path)
    elif isinstance(value, dict):
        for key, item in value.items():
            clean(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            clean(item, f"{path}[{index}]")
    elif isinstance(value, Real):
        assert math.isfinite(value), f"{path} nonfinite"
    elif isinstance(value, str):
        assert "$-" not in value and not re.fullmatch(r"(?i)[+-]?(nan|inf|infinity)", value.strip()), f"{path} malformed {value[:60]}"


def check_fair_value(data, page):
    valuation = analyzer.headline_valuation(data)
    price, fair = valuation["price"], valuation["fair"]
    value, pill = ui.fair_value_card(valuation, data.get("currency"))
    displayed = ui.fmt(valuation["upside"], "%", 1, True)
    clean([value, pill, displayed])
    labels = ["Current Share Price", "Estimated Fair Value", "Fair Value Upside", "Verdict"]
    assert all(label in page for label in labels)
    assert analyzer.SAFETY_LABEL not in page
    assert value in page and displayed in page
    if fair is None:
        assert (value, pill, displayed) == ("N/A", "Valuation unavailable", "N/A")
        return
    assert price > 0 and fair > 0
    if valuation["dcf"]["status"] == "ok":
        with patch.object(ui, "st") as display:
            ui.comparison_card(valuation, data.get("currency"))
            card = display.html.call_args.args[0]
            assert value in card and f"{valuation['valuation_gap_pct']:+.1%}" in card
    expected = (fair-price)/price
    assert abs(float(displayed[:-1].replace(",", ""))/100 - expected) <= .005
    assert pill == "Future cash · Rivals · Analysts"
    assert math.isclose(fair, sum(p["weight"] * (p["value"] or 0) for p in valuation["components"]))


def test_size_and_rival_rules():
    base = dict(price=100, shares_outstanding=10, total_cash=10, total_debt=5,
                currency="USD", financial_currency="USD", ttm_fcf=50, ttm_revenue=200)
    for cap, limit in [(5e8, .22), (5e9, .22), (10e9, .18), (100e9, .18),
                       (500e9, .18), (500e9 + 1, .15), (2e12, .15)]:
        data = dict(base, market_cap=cap, rev_growth_yoy=.60)
        assert model.default_dcf_rates(data)[0] == limit
        for terminal in (.025, .03):
            v = analyzer.compute_blended_fair_value(dict(data, dcf_rates=(.60, .10, terminal)))
            path = list(v["dcf"]["projections"]["Growth"])
            assert path[0] == limit and path[4:] == [terminal] * 6
            assert all(math.isclose(path[i] - path[i+1], (limit-terminal)/4) for i in range(4))
    assert model.growth_ceiling(dict(currency="JPY", market_cap=6e11, market_cap_usd=4e9)) == .22
    assert model.default_dcf_rates(dict(base, market_cap=1e9))[1] > model.default_dcf_rates(dict(base, market_cap=1e12))[1]
    peers = [{"Forward P/E": x, "Trailing P/E": 15, "EV/EBITDA": 10, "P/FCF": 30}
             for x in (2, 1000)]
    data = dict(base, peers=peers, forward_eps=4, trailing_eps=2, ttm_ebitda=50, historical_pe=20)
    assert model.peer_fair_value(data)[0] == 2 * (15 + 20)/2
    assert model.peer_fair_value(dict(data, forward_eps=-1))[0] == 35
    assert "one-time gain" in model.peer_fair_value(dict(data, forward_eps=-1), True)[1]
    assert model.peer_fair_value(dict(data, forward_eps=-1, trailing_eps=-1))[0] == 50.5
    years = [dict(fiscal_date=f"{y}-12-31", net_income=10, diluted_shares=2) for y in (2024, 2023)]
    closes = pd.DataFrame({"Close": [100, 150]}, index=pd.to_datetime(["2023-12-29", "2024-12-31"]))
    assert fetch.historical_multiples(years, closes)["historical_pe"] == 25
    for fields in (dict(ttm_fcf=401), dict(financials=[dict(reported_fcf=10)]*2)):
        v = analyzer.compute_blended_fair_value(dict(base, forward_eps=5, peers=[{"Forward P/E":20}], **fields))
        assert v["is_cashflow_outlier"] and v["components"][0]["weight"] == 0
        assert sum(p["weight"] for p in v["components"]) == 1
    # A runaway target is capped, so a sound DCF is no longer thrown out for the gap it caused.
    for fields in (dict(analyst_targets={"mean": 1500}), dict(rev_growth_yoy=-.21, analyst_targets={"mean": 600})):
        v = analyzer.compute_blended_fair_value(dict(base, forward_eps=5, peers=[{"Forward P/E":20}], **fields))
        assert not v["is_cashflow_outlier"] and [p["weight"] for p in v["components"]] == [.475, .475, .05]
    # Aligned models that still land too far from the price keep the older exclusion rule.
    v = model.compute_blended_fair_value(dict(price=100, rev_growth_yoy=-.21, forward_eps=12,
        peers=[{"Forward P/E": 20}], analyst_targets={"mean": 230}), 145)
    assert v["is_cashflow_outlier"] and v["components"][0]["weight"] == 0
    assert not model.valuation_warning(dict(base, financials=[dict(reported_fcf=10)]), 1.5)


def test_blend_transparency():
    base = dict(analyst_targets={"mean": 100}, price=100)
    for cash, note in [(66.68, False), (133.32, False), (66.66, True), (133.34, True)]:
        result = model.compute_blended_fair_value(base, cash)
        assert bool(result["divergence_note"]) == note
        if note:
            assert "DCF cash flow assumptions" in result["divergence_note"]
    assert not model.compute_blended_fair_value({}, 100)["divergence_note"]
    bad = [{"Net Margin (%)": -201, "Forward P/E": 30}, {"Rev Growth YoY (%)": 301, "Forward P/E": 45}]
    assert model.peer_fair_value(dict(peers=bad, forward_eps=2))[0] is None
    assert model.peer_fair_value(dict(peers=[{"Price / Book": .001}]))[0] is None
    growth = dict(base, rev_growth_yoy=.25, trailing_eps=-1, forward_eps=1,
                  peers=[*bad, {"Forward P/E": 10}])
    assert model.peer_fair_value(growth)[0] is None
    growth["peers"].append({"Forward P/E": 14})
    result = model.compute_blended_fair_value(growth)
    assert result["reduced_comps"] and math.isclose(result["blended_fair_value"], .5 * 12 + .5 * 100)
    aligned = model.compute_blended_fair_value(dict(growth, forward_eps=5))
    assert aligned["reduced_comps"] and aligned["blended_fair_value"] == 80 and not aligned["weight_notes"]
    assert "DCF N/A" in analyzer.blend_lines(result, "USD")[1]
    flagged = model.compute_blended_fair_value(base, 200, True)
    assert "DCF N/A" in analyzer.blend_lines(flagged, "USD")[1]
    for cash, multiple, driver in [(64, 30, "peer multiples"), (60, 32, "DCF cash flow")]:
        result = model.compute_blended_fair_value(dict(base, forward_eps=2, peers=[{"Forward P/E": multiple}]), cash)
        assert driver in result["divergence_note"]


def test_blended_fair_value():
    for target, score, stance in [(80, 6, "HOLD"), (75, 6, "SELL"), (80, 3, "SELL")]:
        snapshot = analyzer.prepare_snapshot(dict(price=100, sector="Banks", analyst_targets={"mean": target},
            forensics=dict(piotroski_passed=score, piotroski_assessed=9, piotroski_criteria={
                "Positive operating cash flow": False, "Cash flow exceeds net income": False,
                **{f"Check {i}": i < score for i in range(7)}}),
            financials=[dict(cfo=10, capex=1, net_income=5, revenue=20)]))
        thesis = analyzer.build_executive_thesis(snapshot)
        assert thesis["stance"] == stance, thesis
        assert analyzer.classify_valuation(thesis["upside_pct"])["label"] == "Overvalued"
        if score == 3:
            assert thesis["conviction_label"] == "Low conviction"
    for field, value in [("ROE (%)", -1), ("Rev Growth YoY (%)", -10),
                         ("cash_flow_strength", "Accrual-heavy"), ("current_fcf", -1)]:
        snapshot = analyzer.prepare_snapshot(dict(price=100, sector="Technology", analyst_targets={"mean": 80}))
        snapshot["canonical_metrics"][field] = value
        assert analyzer.build_executive_thesis(snapshot)["conviction_label"] == "Low conviction"
    for mask in range(8):
        data = dict(price=100, forward_eps=5, peers=[{"Forward P/E": 20}] if mask & 2 else [],
                    analyst_targets={"mean": 150 if mask & 4 else None})
        result = model.compute_blended_fair_value(data, 80 if mask & 1 else None)
        weights = [p["weight"] for p in result["components"]]
        assert sum(weights) == (1 if mask else 0)
        assert [bool(w) for w in weights] == [bool(mask & flag) for flag in (1, 2, 4)]
    assert weights == [.4, .4, .2] and result["blended_fair_value"] == 102
    with patch.object(ui, "st") as display:
        ui.estimate_breakdown(dict(result, raw_dcf_fair_value=80), str)
        display.write.assert_called_once_with("40% Future cash · 40% Rivals · 20% Analysts")
        display.caption.assert_any_call("Future cash alone, before adjustments · 80")
        display.caption.assert_any_call("Models range from 80.0 to 150.0")
        assert all(str(p["value"]) in display.html.call_args.args[0] for p in result["components"])
    flagged = model.compute_blended_fair_value(data, 10000, True)
    assert flagged["components"][0]["weight"] == 0
    assert sum(p["weight"] for p in flagged["components"]) == 1
    assert model.compute_blended_fair_value({}, 10000, True)["blended_fair_value"] is None
    assert math.isclose(flagged["blended_fair_value"], 120)  # 60% and 40%, not 2:1.
    fallback = dict(peers=[{"P/FCF": 100, "EV/Sales": 3}], forward_eps=-1, ttm_fcf=10,
                    shares_outstanding=5, ttm_revenue=100, total_cash=10, total_debt=20)
    assert model.peer_fair_value(fallback, False)[0] == 130
    assert model.peer_fair_value(fallback, True)[0] == 58


def test_outlier_damping():
    def blend(dcf, comps, target, price=100, **fields):
        data = dict(price=price, forward_eps=comps / 20 if comps else None, peers=[{"Forward P/E": 20}],
                    analyst_targets={"mean": target}, **fields)
        result = model.compute_blended_fair_value(data, dcf)
        weights = [p["weight"] for p in result["components"]]
        if result["blended_fair_value"] is None:
            # A lone DCF excluded by the price-gap rule leaves nothing to weigh.
            assert result["is_cashflow_outlier"] and weights == [0, 0, 0]
            return weights, result
        assert math.isclose(sum(weights), 1) and all(w >= 0 for w in weights), weights
        assert math.isclose(result["blended_fair_value"],
                            sum(p["weight"] * (p["value"] or 0) for p in result["components"]))
        return weights, result

    grid = (None, 5, 30, 60, 100, 170, 240, 900)
    for price in (None, 100):
        for dcf in grid:
            for comps in grid:
                for target in grid:
                    if dcf or comps or target:
                        blend(dcf, comps, target, price)
    # Exactly at a threshold is still aligned.
    for dcf, expected in [(57, .4), (56, .15), (40, .15), (39, .05), (100, .4), (175, .4), (176, .15), (249, .15)]:
        weights, result = blend(dcf, 100, 100)
        assert math.isclose(weights[0], expected), (dcf, weights)
        assert math.isclose(weights[1], min(.6, (1 - expected) * 2 / 3)), "the rest is shared pro rata up to 60%"
        assert bool(result["weight_notes"]) == (expected < .4)
        assert result["components"][0]["value"] == dcf, "raw value stays visible"
    # An extreme DCF is cut with or without the older price-gap exclusion.
    weights, result = blend(260, 100, 100, 110)
    assert weights[0] == .05 and result["weight_notes"] == [
        "DCF weight reduced to 5% — diverges sharply from peers and analyst targets"]
    assert blend(900, 100, 100)[0][0] == 0
    # When the outer two both stand apart, the middle one leads at the 60% limit (the ADBE pattern).
    weights, result = blend(489, 968, 232, 207)
    assert [round(w, 4) for w in weights] == [.6, .2667, .1333] and result["split_note"]
    # With two models neither can be blamed, whatever the price.
    for price in (100, None):
        weights, result = blend(None, 300, 110, price)
        assert weights == [0, .6, .4] and result["weight_notes"] == [] and result["split_note"]
    assert blend(None, 900, None)[0] == [0, 1, 0]
    # The MSFT pattern: heavy CapEx explains a low DCF, so standard weights stay. Otherwise it is cut.
    heavy = dict(ttm_statement=dict(cfo=100, capex=-69))
    weights, result = blend(169.54, 717.76, 635.32, 463.73, **heavy)
    assert weights == [.4, .4, .2] and "kept at 40%" in result["weight_notes"][0]
    assert blend(169.54, 717.76, 635.32, 463.73)[0][0] == .05
    assert blend(260, 100, 100, 110, **heavy)[0][0] == .05, "heavy CapEx never excuses a high DCF"
    assert blend(100, 120, 110)[0] == [.4, .4, .2]

    dcf = dict(status="ok", pv_tv=81, enterprise_value=100, projection_growth_rate=15)
    flags = model.dcf_flags(dict(trailing_eps=10, forward_eps=10.5), dcf)
    assert len(flags) == 2 and "81%" in flags[0] and "5.0% growth outlook" in flags[1]
    assert not model.dcf_flags(dict(trailing_eps=10, forward_eps=11.2), dict(dcf, pv_tv=80))
    assert not model.dcf_flags({}, dict(dcf, pv_tv=80)) and not model.dcf_flags({}, {"status": "unavailable"})

    note = result["weight_notes"][0]
    with patch.object(ui, "st") as display:
        ui.estimate_breakdown(dict(result, raw_dcf_fair_value=169.54, dcf_flags=flags), str)
        for line in (note, *flags):
            display.caption.assert_any_call(line)


def test_turnaround_breakout():
    annual = dict(fiscal_date="2025-12-31", revenue=1e9, net_income=-80e6, assets=2e9, cfo=120e6, capex=20e6)
    quarters = pd.DataFrame([[100e6, 110e6, 130e6, 160e6, -200e6], [500e6]*5],
                            index=["Net Income", "Total Revenue"],
                            columns=pd.to_datetime(["2025-12-31", "2026-06-30", "2026-03-31", "2026-09-30", "2025-09-30"]))
    trailing = fetch.trailing_income(quarters, {}, annual)
    assert trailing == dict(ttm_net_income=500e6, ttm_revenue=2e9, ttm_period_end="2026-09-30")
    data = dict(ticker="MOCK_TURNAROUND", sector="Industrials", financials=[annual],
                forensics=fetch.forensic([annual], None), ttm_fcf=600e6, rev_growth_yoy=1.20,
                forward_eps=5., price=90, currency="USD", financial_currency="USD",
                shares_outstanding=100e6, total_cash=1e9, total_debt=500e6, **trailing)
    prepared = analyzer.prepare_snapshot(data)
    metrics = prepared["canonical_metrics"]
    assert metrics["annual_net_income"] == annual["net_income"] == -80e6
    assert metrics["current_net_income"] == 500e6 and metrics["current_net_margin"] == 25
    assert metrics["cash_flow_strength"] == "Cash-backed"
    pitch = analyzer.build_executive_thesis(prepared)["thesis_text"]
    assert "slipped to a loss" not in pitch and "returned to profit" in pitch, pitch
    assert not prepared["headline"]["is_cashflow_outlier"] and prepared["headline"]["fair"] > 0
    assert not ui.header_archetype("  INDUSTRIALS ", data["sector"])
    assert ui.header_archetype("Cash Compounder", data["sector"]) == "Cash Compounder"
    assert analyzer.analyze(prepared)["archetype"] != data["sector"]

    quote = dict(mostRecentQuarter=1790726400, totalRevenue=2e9, netIncomeToCommon=500e6)
    assert fetch.trailing_income(quarters.iloc[:, :3], quote, annual) == trailing
    assert not fetch.trailing_income(quarters, quote, dict(annual, fiscal_date="2026-09-30"))
    burn = dict(data, signed_ttm_fcf=-10e6, ttm_fcf=None)
    assert model.forward_fcf(burn) == 100e6
    assert not model.high_growth(burn) and analyzer.canonical_metrics(burn)["cash_flow_strength"] == "Negative FCF"
    stale = dict(data, ttm_period_end=annual["fiscal_date"])
    assert analyzer.canonical_metrics(stale)["current_net_income"] == -80e6 and not model.high_growth(stale)
    loss = dict(data, ttm_net_income=-1e6, financials=[dict(annual, net_income=50e6)])
    assert analyzer.canonical_metrics(loss)["cash_flow_strength"] == "Net Loss"
    assert "slipped to a loss" in analyzer.build_executive_thesis(analyzer.prepare_snapshot(loss))["thesis_text"] and not model.high_growth(loss)


def test_high_growth():
    row = dict(fiscal_date="2024-12-31", cfo=40e9, capex=10e9, net_income=50e9, revenue=90e9)
    quarters = pd.DataFrame([[12e9, 13e9, 14e9, 14e9, 5e9], [-2e9]*5],
                            index=["Operating Cash Flow", "Capital Expenditure"],
                            columns=pd.to_datetime(["2025-03-31","2025-06-30","2025-09-30","2025-12-31","2024-12-31"]))
    ttm = model.trailing_fcf(quarters, {}, row)
    assert ttm == 45e9 and model.trailing_fcf(quarters, {}, dict(row, fiscal_date="2025-12-31")) is None
    partial = quarters.drop(columns=quarters.columns[1])
    assert model.trailing_fcf(partial, {}, row) is None
    assert model.trailing_fcf(partial, dict(mostRecentQuarter=1767139200, freeCashflow=42e9), row) == 42e9
    data = dict(ticker="FAST", market_cap=2e12, financials=[row], price=400, total_cash=10e9, total_debt=20e9,
                shares_outstanding=5e9, currency="USD", financial_currency="USD", ttm_fcf=ttm,
                rev_growth_yoy=.60, forward_eps=12., trailing_eps=7.5)
    v = analyzer.headline_valuation(data)
    assert v["valuation_method"] == "Blended fair value" and v["rates"][0] == .15
    assert model.run_forward_dcf(data, .45)["projections"]["Growth"].iloc[0] == .15
    assert v["rates"][1] == .095 and model.growth_multiple(.1) == 14 and model.growth_multiple(.4) == 25
    override = analyzer.headline_valuation(dict(data, dcf_rates=(.28, .08, .025)))
    assert override["rates"] == (.15, .095, .025) and override["fair"] == v["fair"]
    assert model.run_forward_dcf(data, .28, .08, .025)["implied_price"] == v["dcf_fair_value"]
    assert model.default_dcf_rates(dict(data, beta=2))[1] == .115
    assert model.default_dcf_rates(dict(data, rev_growth_yoy=.249, beta=0))[1] == .075
    assert v["dcf"]["base_fcf"] == ttm and v["dcf"]["projections"]["Growth"].iloc[-1] == .025
    assert v["fair"] == v["dcf_fair_value"]
    assert v["fair"] > 1.2 * model.run_forward_dcf(dict(data, ttm_fcf=None), .15)["implied_price"]
    assert analyzer.headline_valuation(dict(data, eps_basis="Trailing EPS"))["model"] == "Blended fair value"
    assert analyzer.headline_valuation(dict(data, rev_growth_yoy=.25))["model"] == "Blended fair value"
    for case in (dict(data, rev_growth_yoy=.249), dict(data, financials=[dict(row, net_income=0)])):
        assert model.run_forward_dcf(case, .28)["projections"]["Growth"].iloc[0] == .15
        assert model.default_dcf_rates(case)[0] == .15 and not model.growth_blend(case)
    check_exports(data)


def test_capex_fade():
    row = dict(cfo=130e9, capex=80e9, revenue=250e9, net_income=100e9)
    data = dict(ticker="MOCK_BLENDED", financials=[row], shares_outstanding=5e9, price=400,
                currency="USD", financial_currency="USD", total_cash=40e9, total_debt=20e9,
                peers=pd.DataFrame([{"Ticker":"A","Trailing P/E":30},{"Ticker":"B","Trailing P/E":-500}]),
                dcf_rates=(.15,.085,.025))
    v = analyzer.headline_valuation(data)
    assert v["fair"] == v["dcf_fair_value"]
    growth, wacc, terminal = data["dcf_rates"]
    forecast = v["dcf"]["projections"]
    assert len(forecast) == 10
    fcf = 50e9
    pv = 0
    for year, amount, factor, discounted, rate in forecast.itertuples(index=False, name=None):
        expected = growth + min(4, year-1)*(terminal-growth)/4
        assert math.isclose(rate, expected)
        fcf *= 1 + expected
        assert math.isclose(amount,fcf) and math.isclose(discounted,fcf/(1+wacc)**year)
        pv += discounted
        if year == 5:
            old = (pv + discounted*(1+terminal)/(wacc-terminal) + 20e9)/5e9
    assert math.isclose(v["dcf"]["pv_tv"], fcf*(1+terminal)/(wacc-terminal)/(1+wacc)**10)
    assert math.isclose(v["fair"], (pv + v["dcf"]["pv_tv"] + 20e9) / 5e9) and math.isclose(v["fair"], old)
    for conversion, weight in [(.5499,.6),(.55,.5),(.6999,.5),(.70,0),(1,0)]:
        item = dict(row,capex=row["cfo"]-conversion*row["net_income"])
        case = analyzer.headline_valuation(dict(data,financials=[item]))
        assert model.earnings_weight(dict(data, financials=[item])) == weight
        if not weight:
            assert case["estimated_fair_value"] == case["dcf_fair_value"]
    for beta in (-2, 8):
        g, w, t = model.default_dcf_rates(dict(data, beta=beta, financials=[row,dict(row,revenue=1,net_income=1)]))
        assert -.05 <= g <= .20 and .075 <= w <= .115 and .025 <= t <= .03
    # A capex jump changes the cash base, not the underlying operating trend.
    previous = dict(cfo=120e9, capex=10e9)
    trend = dict(data, financials=[row,previous])
    assert model.default_dcf_rates(trend)[0] == round(130/120-1,4)
    distressed = dict(data, total_debt=1e14)
    floor = analyzer.headline_valuation(distressed)
    assert floor["dcf_fair_value"] == 0 and floor["dcf"]["equity_value"] < 0
    assert floor["estimated_fair_value"] is None
    check_exports(distressed)
    check_exports(data)


def test_fair_value_models():
    base = dict(price=147.20, financials=[dict(cfo=100, capex=20, revenue=200, net_income=30)],
                shares_outstanding=10, currency="USD", financial_currency="USD", total_cash=50,
                total_debt=10, forward_eps=5, forward_pe=20, ticker="TEST")
    for inputs, expected in [(base, "Blended fair value"), (dict(base, dcf_rates=(.06,.11,.03)), "Blended fair value"),
                             (dict(base, sector="Banks"), "Valuation unavailable"),
                             (dict(base, financials=[dict(cfo=10, capex=20)]), "Valuation unavailable"),
                             (dict(base, financial_currency="TWD"), "Valuation unavailable"),
                             (dict(base, forward_eps=-1, total_cash=None), "Valuation unavailable")]:
        assert analyzer.headline_valuation(inputs)["model"] == expected
        check_exports(inputs)
    for v in (0, -1, math.nan, math.inf, None):
        assert model.fair_value_upside(v, 10) is None and model.fair_value_upside(10, v) is None


def test_forward_pe():
    base = dict(ticker="TEST", price=112, forward_eps=5,
                financials=[dict(revenue=100, gross_profit=65, operating_income=25, net_income=20)])
    metrics = analyzer.canonical_metrics(base)
    assert metrics["gross_margin"] == metrics["Gross Margin (%)"] == 65
    assert metrics["Forward P/E"] == metrics["forward_pe"] == 22.4
    assert analyzer.format_peer_ratio(metrics["forward_pe"], "Forward P/E") == "22.4x"
    assert analyzer.canonical_metrics(dict(base, info={"forwardPE": 16}))["forward_pe"] == 16
    assert fetch.comparison_metrics({"currentPrice": 112, "forwardEps": 5})["Forward P/E"] == 22.4
    assert analyzer.canonical_metrics(dict(base, eps_basis="Trailing EPS"))["forward_pe"] is None
    for bad in (-1, 0, 250, 999):
        assert fetch.comparison_metrics(dict(forwardPE=bad, currentPrice=112, forwardEps=5))["Forward P/E"] is None
        assert analyzer.canonical_metrics(dict(base, forward_pe=bad))["forward_pe"] is None
    for invalid in ({}, dict(price=112, forward_eps=0), dict(price=112, forward_eps=-1),
                    dict(price=-1, forward_eps=5), dict(price=500, forward_eps=2)):
        value = analyzer.canonical_metrics(invalid)["forward_pe"]
        assert value is None and analyzer.format_peer_ratio(value, "Forward P/E") == "N/A"
    check_exports(base)
    check_exports(dict(base, forward_pe=250))


def check_core_ratios(data, page):
    labels = ["Operating Margin", "FCF Margin", "ROE", "Debt / Equity", "Forward P/E"]
    ratios = analyzer.core_ratio_values(data)
    assert [label for label, _ in ratios] == labels
    with patch.object(ui, "st") as display:
        ui.core_ratios(data, next(iter(data.get("financials") or []), {}))
        html = display.html.call_args.args[0]
    assert re.findall(r"<div>(.*?) <span class=\"ratio-help\"", html) == labels
    rendered = re.findall(r"<b [^>]+>([^<]+)</b>", html)
    pdf = " ".join(page.split("Core ratios", 1)[1].split("Cost of revenue", 1)[0].split())
    assert "Gross Margin" not in pdf and len(rendered) == 5
    expected = []
    for i, (label, value) in enumerate(ratios):
        shown = analyzer.format_peer_ratio(value, label)
        assert rendered[i] == shown
        expected.extend([label, shown])
    assert pdf.endswith(" ".join(expected)), pdf


def check_peer_exports(data, page, supplied):
    from report_views import PEER_LABELS
    rows, keys, _ = analyzer.snapshot_peers(data, supplied)
    pdf = " ".join(page.split("Peer comparison", 1)[1].split("Business summary", 1)[0].split())
    for key in keys:
        assert any(analyzer.format_peer_ratio(row.get(key), key) != "N/A" for row in rows)
        assert PEER_LABELS.get(key, key) in pdf, (key, pdf)
        for row in rows:
            if key not in ("ROA (%)", "Price / Book"):
                continue
            displayed = analyzer.format_peer_ratio(row.get(key), key)
            assert displayed in pdf, (displayed, pdf)
    if data.get("ticker") == "MOCK_BANK":
        assert "Op. margin" not in pdf and "Debt/equity" not in pdf


def test_bank_peers():
    info = dict(sector="Financial Services", returnOnAssets=.0132, priceToBook=2.4)
    metrics = fetch.comparison_metrics(info)
    assert metrics["ROA (%)"] == 1.32 and metrics["Price / Book"] == 2.4
    bank = dict(ticker="MOCK_BANK", sector=info["sector"], roa=.0132, price_to_book=2.4,
                financials=[dict(revenue=100, net_income=20, operating_income=30, true_debt_to_equity=4)],
                peers=[{"Ticker": name, "ROA (%)": roa, "Price / Book": book,
                        "Operating Margin (%)": 40, "Debt / Equity": 2}
                       for name, roa, book in [("A", 1.324, 1.21), ("B", .8, 1.24),
                                               ("C", 51, 0), ("D", -51, 50)]])
    rows, keys, winners = analyzer.rival_scorecard(bank)
    assert keys == ["ROA (%)", "Net Margin (%)", "Price / Book"]
    _, medians = analyzer.compute_peer_winners_and_averages(rows[0], rows[1:])
    assert math.isclose(medians["ROA (%)"], 1.062) and math.isclose(medians["Price / Book"], 1.225)
    assert winners["ROA (%)"] == winners["Price / Book"] == 1
    html = ui.rival_table(rows, keys, winners)
    assert html.count('class="winner">1.32%') == html.count('class="winner">1.2x') == 2
    assert "Operating Margin" not in html and "Debt / Equity" not in html
    check_exports(bank)
    other = dict(ticker="MOCK_SOFTWARE", financials=[dict(equity=100)], comparison_metrics={"ROE (%)": 13},
                 peers=[{"Ticker": "A", "ROE (%)": None, "Trailing P/E": "N/A"},
                        {"Ticker": "B", "ROE (%)": None, "Trailing P/E": None}])
    rows, keys, winners = analyzer.rival_scorecard(other)
    assert keys == ["ROE (%)"] and "P/E Ratio" not in ui.rival_table(rows, keys, winners)
    with patch.object(ui, "st") as display:
        ui.table(pd.DataFrame(other["peers"]), hide_empty=True)
        assert list(display.dataframe.call_args.args[0]) == ["Ticker"]
    check_exports(other)


JARGON = (r"DCF|EBITDA|P/E|P/S|ROE|CapEx|WACC|GAAP|free cash flow|\bmargins?\b|\bmultiples?\b|leverage|consensus|net debt|"
          r"basis points|Composite|median|valuation|N/A|\b(?:None|nan|null)\b|insufficient")


def check_thesis(thesis, name=""):
    """One short paragraph in plain words: the view first, the takeaway last, and no figures or jargon."""
    from thesis_text import short_name
    text = thesis["thesis_text"]
    assert text.startswith("We rate ") and f" a {thesis['stance']} " in text and " Bottom line: " in text, text
    assert "\n" not in text and 150 <= len(text) <= 900 and 2 <= len(re.findall(r"\.(?: |$)", text)) <= 9, (len(text), text)
    words = text.replace(short_name(name), "")
    assert not re.search(r"\d|[$£€¥%]", words) and not re.search(JARGON, words, re.I), text
    assert text.endswith(".") and not re.search(r"  |\.\.|[ ,;:]\.", text), text
    return text


def check_stance_sync(data, pdf_text=None):
    """The verdict card, Executive Thesis and PDF tell one story, and every mismatch is explained."""
    from html import unescape
    from types import SimpleNamespace
    from scorecard import annualized_volatility, scorecard
    data = analyzer.prepare_snapshot(data)
    card, thesis = scorecard(data), analyzer.build_executive_thesis(data)
    label, stance, conviction = card["stance_label"], thesis["stance"], thesis["conviction_label"]
    assert (card["stance"], card["conviction_label"], label) == (stance, conviction, thesis["stance_label"])
    assert data["canonical_metrics"]["stance_label"] == label
    direction = {"Undervalued": "BUY", "Overvalued": "SELL"}.get(card["quote"]["Verdict"], "HOLD")
    # (a) An override or low conviction always carries its reason.
    if stance != direction or conviction == "Low conviction":
        assert label.startswith(f"Stance: {stance} — ") and len(label) <= 62, (card["quote"], stance, label)
        assert ("low conviction" in label) == (conviction == "Low conviction"), label
        clean(label)
    # (b) Price risk needs only a beta, a month of closes or a 52-week range with no daily prices.
    history = (data.get("price_action") or {}).get("history")
    if model.number(data.get("beta")) is not None or annualized_volatility(history) is not None:
        assert card["risk"] in ("Low", "Medium", "High"), card["risk"]
    if card["risk_basis"]:
        assert model.number(data.get("beta")) is None and card["risk"] != "N/A"
    # (c) Every surface prints the same words.
    html = unescape(ui.scorecard_html(data))
    if label:
        assert re.search(r'Verdict</small><strong[^>]*>[^<]*</strong><small[^>]*>' + re.escape(label) + "</small>", html), label
    else:
        assert "Stance: " not in html
    assert f'Price risk <b style="--tone:' in html and f'>{card["risk"]}</b>' in html
    with patch.object(ui, "st") as display:
        display.session_state = {}
        display.empty.return_value.button.return_value = False
        ui.executive_thesis(data)
        assert "report-summary" in display.empty.return_value.html.call_args.args[0]
    # On the Overview only the verdict card states the call, so it must match the thesis and the PDF.
    if data.get("headline"):
        verdict = unescape(ui.verdict_card(data))
        if card["split"]:
            assert f"{stance} · {conviction}</strong>" in re.sub("</?span[^>]*>", "", verdict)
        else:
            assert f">{stance}</strong>" in verdict and f">{conviction}</small>" in verdict
        if thesis["upside_pct"] is not None:
            assert f'>{analyzer.classify_valuation(thesis["upside_pct"])["label"]}</span>' in verdict
    if pdf_text:
        first, last = (" ".join(pdf_text[i].split()) for i in (0, 2))
        assert (label in first) if label else ("Stance: " not in first), label
        assert f'Price risk {card["risk"]}' in first
        assert f"Executive thesis · {stance} · {conviction}" in last, last[:300]
    return card, thesis


def test_stance_sync():
    row = dict(fiscal_date="2025-12-31", revenue=1000, net_income=200, cfo=300, capex=50, assets=1000, equity=500)
    base = dict(ticker="SYNC", name="Sync Inc.", price=100, currency="USD", financial_currency="USD", sector="Industrials",
                financials=[row], rev_growth_yoy=.12)
    seen = set()
    for target in (20, 80, 95, 105, 130, 190, 240, 260, None):
        for net in (200, -200):
            for growth in (.12, -.05, -.3, 1.5):
                for score in (None, 2, 8):
                    data = dict(base, financials=[dict(row, net_income=net)], rev_growth_yoy=growth,
                                comparison_metrics={"Rev Growth YoY (%)": growth * 100}, analyst_targets={"mean": target})
                    data["forensics"] = dict(piotroski_passed=score, piotroski_assessed=9) if score else {}
                    data = analyzer.prepare_snapshot(data)
                    # Fix the estimate so every verdict meets every kind of company.
                    data["headline"].update(fair=target, upside=None if target is None else float(target - 100),
                                            is_cashflow_outlier=False, valuation_gap_pct=None if target is None else target/100 - 1,
                                            financial_health_ratio=score / 9 if score else None)
                    data["canonical_metrics"].update(upside=data["headline"]["upside"], estimated_fair_value=target)
                    data["canonical_metrics"]["stance_label"] = analyzer.thesis_stance(data)["stance_label"]
                    card, thesis = check_stance_sync(data)
                    check_thesis(thesis, "Sync Inc.")
                    seen.add((card["quote"]["Verdict"], thesis["stance"]))
    # Both directions of every mismatch were really exercised.
    assert seen >= {("Undervalued", "BUY"), ("Undervalued", "HOLD"), ("Overvalued", "SELL"), ("Overvalued", "HOLD"),
                    ("Fairly Valued", "HOLD"), ("Fairly Valued", "SELL"), ("N/A", "HOLD")}, seen
    held = analyzer.prepare_snapshot(dict(base, quote_unavailable=True))
    assert "wait for quote data" in check_stance_sync(held)[0]["stance_label"]


def test_unusual_swings():
    """Peaks, spin-offs and unadjusted splits never earn a confident BUY."""
    row = dict(revenue=1000, net_income=300, cfo=300, capex=50, assets=1000, equity=800)
    base = dict(ticker="CYCLE", name="Cycle Inc.", price=100, currency="USD", financial_currency="USD", sector="Technology",
                industry="Computer Hardware", comparison_metrics={"Rev Growth YoY (%)": 12}, analyst_targets={"mean": 150}, financials=[row])
    def view(**fields):
        data = analyzer.prepare_snapshot(dict(base, **fields))
        # Keep the blend out of it, so only the stance rule is tested.
        data["headline"].update(fair=150, upside=50.0, valuation_gap_pct=.5, is_cashflow_outlier=False)
        data["canonical_metrics"].update(upside=50.0, estimated_fair_value=150)
        return analyzer.thesis_stance(data), analyzer.build_executive_thesis(data)["thesis_text"]
    assert view()[0]["stance"] == "BUY"
    burned = dict(row, cfo=-20)
    for fields, reason in [(dict(comparison_metrics={"Rev Growth YoY (%)": 100}), "normal results"),
                           (dict(financials=[row, burned, burned], ttm_fcf=600, ttm_revenue=1000), "normal results"),
                           (dict(fifty_two_week_low=400, fifty_two_week_high=900), "settled prices"),
                           (dict(fifty_two_week_low=5, fifty_two_week_high=12), "settled prices")]:
        found, text = view(**fields)
        assert (found["stance"], found["conviction_label"]) == ("HOLD", "Low conviction"), (fields, found)
        assert reason in found["stance_label"] and "a HOLD for now" in text, (found, text)
    assert "share split" in text
    # A modest first year of positive cash is an ordinary turnaround.
    assert view(financials=[row, burned, burned], ttm_fcf=100, ttm_revenue=1000)[0]["stance"] == "BUY"
    assert view(fifty_two_week_low=80, fifty_two_week_high=120)[0]["stance"] == "BUY"
    assert "traded in the past year" in view(fifty_two_week_low=80, fifty_two_week_high=120)[1]
    # More than 100% upside keeps its stance but not its confidence.
    data = analyzer.prepare_snapshot(base)
    data["headline"].update(fair=210, upside=110.0, valuation_gap_pct=1.1, is_cashflow_outlier=False)
    found = analyzer.thesis_stance(data)
    assert (found["stance"], found["conviction_label"]) == ("BUY", "Low conviction") and "unusually large gap" in found["stance_label"]
    assert "rough guide" in analyzer.build_executive_thesis(data)["thesis_text"]


def test_price_risk_fallback():
    from scorecard import annualized_volatility, scorecard
    def risk(daily=None, days=250, **fields):
        if daily is not None:
            closes = [100 * (1 + (daily if i % 2 else 0)) for i in range(days)]
            fields["price_action"] = {"history": pd.DataFrame({"Close": closes})}
        return scorecard(dict(beta=None, **fields))
    assert [risk(d)["risk"] for d in (.01, .02, .05)] == ["Low", "Medium", "High"]
    assert "volatility" in risk(.05)["risk_basis"]
    assert risk(.02, fifty_two_week_low=30, fifty_two_week_high=100)["risk"] == "High"
    # Beta still leads whenever it exists.
    beta = scorecard(dict(beta=.5, price_action={"history": pd.DataFrame({"Close": [100, 110] * 50})}))
    assert beta["risk"] == "Low" and not beta["risk_basis"]
    for low, expected in [(90, "Low"), (60, "Medium"), (40, "High")]:
        assert risk(fifty_two_week_low=low, fifty_two_week_high=100)["risk"] == expected
    # A few days of trading cannot show Low risk, but can show High.
    assert risk(.01, days=5, fifty_two_week_low=95, fifty_two_week_high=100)["risk"] == "N/A"
    assert risk(.01, days=5, fifty_two_week_low=40, fifty_two_week_high=100)["risk"] == "High"
    assert risk()["risk"] == risk(.01, days=5)["risk"] == "N/A" and not risk()["risk_basis"]
    # One unadjusted 8-for-1 split does not turn a calm stock into a volatile one.
    calm = [100, 101] * 60
    split = pd.DataFrame({"Close": calm + [p / 8 for p in calm]})
    assert math.isclose(annualized_volatility(split), annualized_volatility(pd.DataFrame({"Close": calm})), rel_tol=.05)


def check_exports(data, **context):
    from io import BytesIO
    from pypdf import PdfReader

    swot = analyzer.build_swot_analysis(data, **context)
    assert set(swot) == {"strengths", "weaknesses", "opportunities", "threats"}
    assert all(len(group) <= 3 and all(group) and len(set(group)) == len(group) for group in swot.values())
    for group in swot.values():
        for lead, detail in group:
            assert 2 <= len(lead.split()) <= 4 and len(lead + detail) <= 140 and not re.search(r"\d", lead)
            assert detail.endswith(".") and " vs. " not in detail
    clean(swot)
    assert "DON'T BUY" not in str(swot).upper()
    fcf = model.annual_fcf(data)
    latest = next(iter(data.get("financials") or []), {})
    if (fcf is not None and fcf <= 0) or (latest.get("net_income") or 0) < 0:
        assert not re.search("cash-backed|real cash profits|cash backs earnings", str(swot["strengths"]), re.I)
    pdf = analyzer.research_pdf(data, **context)
    assert pdf.startswith(b"%PDF")
    pages = PdfReader(BytesIO(pdf)).pages
    assert len(pages) == 3
    text = [page.extract_text() for page in pages]
    clean(text)
    from scorecard import factor_columns, scorecard, LABELS
    brief = analyzer._brief(data, **context)
    check_stance_sync(brief["data"], text)
    matrix = " ".join(text[0].split())
    valuation = brief["valuation"]
    for line in analyzer.blend_lines(valuation, data.get("currency")):
        assert " ".join(line.split()) in matrix, line
    note = valuation["divergence_note"]
    if note:
        assert note in " ".join(text[2].split())
    dashboard_matrix = " ".join(re.sub("<[^>]+>", " ", ui.scorecard_html(brief["data"])).split())
    for name, grade in factor_columns(scorecard(brief["data"])):
        expected = f"{name} {grade} {LABELS.get(grade, '')}".strip()
        assert expected in matrix and expected in dashboard_matrix, expected
    for i, page in enumerate(text, 1):
        assert all(label in page for label in (
            "EquityInsight AI", "EquityInsight AI Report", "Generated", "Data as of",
            "Sources: Yahoo Finance", "SEC EDGAR", "not investment advice", f"Page {i} of {len(text)}"))
        assert f"({data.get('ticker') or 'Unknown'}) · EquityInsight AI Report" in page
        assert pages[i-1].images
    assert all(label in text[0] for label in ("EXECUTIVE SUMMARY", "Market Cap", "Beta", "52W Range"))
    assert all(label in text[0] for label in (
        "Composite", "Price risk", "Growth", "Quality", "Valuation", "Momentum", "Stability"))
    for index, titles in enumerate([
        ("Key metrics", "Price & volume"),
        ("Revenue & EPS trajectory", "Analyst consensus & forecast range", "Peer comparison", "Business summary"),
        ("Executive thesis", "Key risks & opportunities", "Next earnings", "SEC filings", "Methodology Note"),
    ]):
        for title in titles:
            assert [i for i, body in enumerate(text) if title in body] == [index], title
    assert "ROE and Debt / Equity show N/A" in text[1]
    assert all(key.title() in text[2] for key in swot)
    with patch.object(ui, "st") as dashboard:
        ui.case_cards(swot)
        markup = "".join(call.args[0] for call in dashboard.html.call_args_list)
    page = " ".join(text[2].split())
    for points in swot.values():
        for lead, detail in points:
            assert f"<b>{lead}</b>" in markup
            assert f"{lead} — {detail}" in page
    assert "Peer comparison" in text[1] and "Smart money snapshot" in text[2]
    check_core_ratios(data, text[1])
    check_peer_exports(data, text[1], context.get("peer_summary"))
    check_report_language(brief)
    if data.get("financials") or data.get("price"):
        assert swot["weaknesses"] and swot["threats"], swot
    if swot["threats"]:
        assert "Insufficient evidence" not in text[2].split("Threats", 1)[1].split("Annual dividend", 1)[0]
    for line in check_thesis(brief["thesis"]):
        assert " ".join(line.split()) in page, line
    check_fair_value(data, text[0])
    return swot


def test_scorecard():
    from scorecard import scorecard
    missing = dict(beta=None, canonical_metrics={"upside": None, "ROE (%)": float("nan")},
                   price_action={"history": None}, peers=None, forward_eps=None)
    for item in ({}, missing, dict(trailing_eps=3, forward_eps=3, eps_basis="Trailing EPS")):
        card = scorecard(item)
        assert len(card["factors"]) == 5 and set(card["factors"].values()) == {"N/A"}
        assert card["composite"] == card["risk"] == "N/A"
    for beta, risk in [(.2, "Low"), (.85, "Medium"), (1.35, "Medium"), (2.16, "High")]:
        assert scorecard(dict(beta=beta))["risk"] == risk
    assert scorecard(dict(beta=.5, fifty_two_week_high=100, fifty_two_week_low=30))["risk"] == "Medium"
    assert scorecard(dict(canonical_metrics={"upside": 0}))["factors"]["Valuation"] == "C"
    sample = dict(
        canonical_metrics={"Rev Growth YoY (%)": 21, "Gross Margin (%)": 41, "Forward P/E": 8},
        peers=pd.DataFrame({"Forward P/E": [None, -1, 10, 14]}),
        price_action={"history": pd.DataFrame({"Close": [100] * 126 + [75]})},
        beta=2, fifty_two_week_high=100, fifty_two_week_low=30)
    card = scorecard(sample)
    assert card["factors"] == dict(Growth="A", Quality="B", Valuation="A", Momentum="F", Stability="F")
    assert card["composite"] == "C" and card["risk"] == "High"


def test_fair_value_rule():
    from io import BytesIO
    from pypdf import PdfReader
    from scorecard import fair_value_rule

    def sample(price, fair, low=100, high=200):
        return dict(currency="USD", fifty_two_week_low=low, fifty_two_week_high=high,
                    canonical_metrics=dict(current_price=price, estimated_fair_value=fair))

    rule = fair_value_rule(sample(150, 125))
    assert (rule["price"]["position"], rule["fair"]["position"]) == (.5, .25)
    assert rule["price"]["note"] == rule["fair"]["note"] == ""
    # Values at the ends are inside the range. Values beyond them stay pinned and are labelled.
    for fair, position, side in [(100, 0, 0), (200, 1, 0), (99, 0, -1), (5000, 1, 1)]:
        mark = fair_value_rule(sample(150, fair))["fair"]
        assert (mark["value"], mark["position"], mark["side"]) == (fair, position, side)
        note = {-1: "below 52W low", 1: "above 52W high"}.get(side, "")
        shown = {99: "1.0% below 52W low", 5000: "2,400.0% above 52W high"}.get(fair, "")
        html = ui.value_rule_html(sample(150, fair))
        assert mark["note"] == note and html.count(shown or "52W low") == (2 if shown else 1), html
    assert "under 0.1% above 52W high" in ui.value_rule_html(sample(150, 200.01))
    for bad in (None, math.nan, math.inf, 0, -5):
        html = ui.value_rule_html(sample(150, bad))
        assert "Estimated fair value not available" in html and html.count("left:calc") == 1
        clean(html)
    for item in ({}, sample(None, None), sample(150, 160, None), sample(150, 160, 200, 200), sample(150, 160, 200, 100)):
        assert fair_value_rule(item) is None and ui.value_rule_html(item) == ""
    base = dict(ticker="DEMO", name="Example Inc.", currency="USD", price=150,
                fifty_two_week_low=100, fifty_two_week_high=200)
    for extra, label in [(dict(analyst_targets={"mean": 160}), "Estimated fair value"),
                         (dict(analyst_targets={"mean": 260}), "Estimated fair value (above 52W high)"),
                         (dict(quoteType="ETF"), "Estimated fair value not available"),
                         (dict(fifty_two_week_low=None), None)]:
        text = [page.extract_text() for page in PdfReader(BytesIO(analyzer.research_pdf(dict(base, **extra)))).pages]
        assert len(text) == 3 and all(f"Page {i} of 3" in page for i, page in enumerate(text, 1))
        assert ("Today's price" in text[0]) == (label is not None)
        assert label is None or label in text[0]


def test_universal_guards():
    from scorecard import factor_columns, scorecard, LABELS
    for upside, close, expected in [(-55, 140, ("F", "A")), (55, 60, ("A", "F"))]:
        card = scorecard(dict(canonical_metrics={"upside": upside},
                              price_action={"history": pd.DataFrame({"Close": [100]*250 + [close]})}))
        card["factors"] = dict(reversed(card["factors"].items()))
        names, grades = zip(*factor_columns(card))
        assert names == ("Growth", "Quality", "Valuation", "Momentum", "Stability")
        assert grades[2:4] == expected
        assert card["composite"] == "N/A"
        assert [LABELS[g] for g in grades[2:4]] == (["Weak", "Positive"] if upside < 0 else ["Positive", "Weak"])

    key = "Price / Book"
    for raw in (-1, 0, .001, .049, None):
        bank = dict(sector="Financial Services", price_to_book=raw, financials=[dict(equity=100)])
        assert analyzer.format_peer_ratio(raw, key) == "N/A"
        for cap, expected in [(150, "1.5x"), (2, "N/A"), (None, "N/A")]:
            data = dict(bank, market_cap=cap)
            for metrics in (analyzer.canonical_metrics(data), analyzer.analyst_metrics(data)):
                assert analyzer.format_peer_ratio(metrics[key], key) == expected
    assert analyzer.format_peer_ratio(.05, key) == "0.1x"
    peers = [{"Ticker": "A", "Forward P/E": 10}, {"Ticker": "B", "Net Margin (%)": -201, "Forward P/E": 40},
             {"Ticker": "C", "Rev Growth YoY (%)": 301, "Forward P/E": 40}]
    data = dict(peers=peers, forward_eps=2)
    assert [r["Ticker"] for r in analyzer.rival_scorecard(data)[0][1:]] == ["A"]
    assert model.peer_fair_value(data)[0] == 20
    assert analyzer.compute_peer_winners_and_averages({}, peers)[1]["Forward P/E"] == 10
    income = pd.DataFrame({"2024-12-31": [123]}, index=["Total Revenue"])
    balance = pd.DataFrame({"2025-12-31": [100]}, index=["Stockholders Equity"])
    years = fetch.statement_records(income, None, balance)
    assert [y["revenue"] for y in years] == [None, 123]
    assert model.trend_amounts([1234000000, 1233000000, None]) == ["1.234B", "1.233B", "N/A"]


def test_export_edges():
    from report_views import _as_of
    snapshot = dict(fetched_at="2026-12-27 04:27:12 UTC")
    assert _as_of(snapshot) == "27 Dec 2026"
    snapshot["price_action"] = {"history": pd.DataFrame(index=pd.to_datetime(["2026-12-23"]))}
    assert _as_of(snapshot) == "23 Dec 2026"
    snapshot["regularMarketTime"] = 1798135202
    assert _as_of(snapshot) == "24 Dec 2026"
    check_exports({})
    trade = dict(filer_name="Officer", trade_date="2025-01-01", transactionCode="S",
                 is_scheduled_10b5_1=True, shares=2, total_value_usd=50, filing_url="https://www.sec.gov/a.htm")
    scan = {"top_risks":[{"headline":"Tariffs could raise component costs", "status":"New"}],
            "top_opportunities":[{"headline":"Management launches new products in Europe","status":"Expanded"}]}
    data = dict(ticker="TEST", financials=[dict(cfo=5, capex=15, revenue=80, net_income=-2)],
                comparison_metrics={"Trailing P/E": 5}, peers=pd.DataFrame([{"Ticker":"B","Trailing P/E":-300},
                                                                         {"Ticker":"C","Trailing P/E":10}]))
    swot = check_exports(data, risk_diff_result=scan, insider_summary=dict(trades=[trade, trade],net_activity_usd=-100),
                               fii_summary=dict(sentiment_signal="Strong Foreign Buying", qoq_net_value_change_usd=-40,
                                                top_holders=[dict(name="Fund", ownership_percent=math.nan)]))
    assert swot["threats"][0][0] == "Tariff exposure" and "profit" in swot["threats"][0][1]
    assert swot["opportunities"][0][0] == "New products" and "customers" in swot["opportunities"][0][1]


def check_sales_card(data):
    result = analyzer.build_dollar_of_sales_breakdown(data)
    clean(result)
    with patch.object(ui, "st") as st:
        ui.sales_card(data)
        if result["mode"] == "unavailable":
            st.caption.assert_called_once()
            return result
        html = st.html.call_args.args[0]
    margin = analyzer.canonical_metrics(data)["Net Margin (%)"] / 100
    if result["mode"] == "excess":
        assert margin > 1
        return result
    widths = [float(w) for w in re.findall(r"width:([^%]+)%", html)]
    assert widths and all(0 <= w <= 100 for w in widths)
    assert math.isclose(sum(widths), 100, abs_tol=1e-6)
    if result["mode"] == "profit":
        amounts = [s["amount"] for s in result["segments"]]
        assert all(v > 0 for v in amounts) and math.isclose(sum(amounts), 1, abs_tol=.001)
        assert result["profit_kept"] == margin and "#34D399" not in html
    else:
        assert result["loss_per_dollar"] == -margin and result["spent_per_dollar"] == 1 - margin
        if margin < 0:
            assert "#F87171" in html
    return result


def test_dollar_of_sales():
    row = dict(revenue=100, cost_of_revenue=50, rd=10, sga_expense=15, net_income=20)
    standard = check_sales_card(dict(financials=[row]))
    assert standard["profit_kept"] == .20
    assert [s["amount"] for s in standard["segments"]] == [.50, .10, .15, .05, .20]
    bank = check_sales_card(dict(sector="Financial Services", financials=[
        dict(revenue=100, cost_of_revenue=None, net_income=31)]))
    assert [s["amount"] for s in bank["segments"]] == [.69, .31]
    loss = check_sales_card(dict(financials=[dict(row, net_income=-18)]))
    assert loss["mode"] == "loss" and loss["spent_per_dollar"] == 1.18
    assert loss["loss_per_dollar"] == .18
    assert check_sales_card(dict(financials=[{}]))["mode"] == "unavailable"
    assert check_sales_card(dict(financials=[dict(row, net_income=0)]))["spent_per_dollar"] == 1
    assert len(check_sales_card(dict(financials=[dict(row, rd=None)]))["segments"]) == 4
    assert len(check_sales_card(dict(financials=[dict(row, net_income=45)]))["segments"]) == 2


def check(data):
    check_sales_card(data)
    metrics = analyzer.prepare_snapshot(data)["canonical_metrics"]
    assert_signal_cards(analyzer.build_proactive_signals(metrics, {}, {}, {}))
    clean(data, "snapshot")
    rows, columns, winners = analyzer.rival_scorecard(data)
    assert rows[0]["Ticker"] == data["ticker"] and len(rows) <= 5
    if data["ticker"] in ("JPM", "GS"):
        assert {"ROA (%)", "Price / Book"} <= set(columns), columns
        assert not {"Operating Margin (%)", "Debt / Equity"}.intersection(columns)
        assert all(winners[k] is not None for k in ("ROA (%)", "Price / Book"))
    html = ui.rival_table(rows, columns, winners)
    expected = sum(analyzer.peer_is_winner(rows, winners, key, i) for key in columns for i in range(len(rows)))
    assert html.count('class="winner"') == expected
    if data["ticker"] in PEER_ARCHETYPES:
        symbols = [r["Ticker"] for r in rows]
        assert len(symbols) == len(set(symbols))
        valid = [r for r in rows[1:] if sum(fetch.valid_peer_value(r.get(k), k) for k in columns) >= 3]
        assert len(valid) == len(rows)-1 and len(valid) >= 2, symbols
        assert expected and "too little" not in analyzer.peer_snapshot(rows, columns)
        print(data["ticker"], "verified peers", symbols[1:], flush=True)
    clean([html, analyzer.peer_snapshot(rows, columns)], "peer comparison")
    report = analyzer.analyze(data)
    clean(report, "analysis")
    clean(ui.display_table(data["peers"]), "peer table")
    clean(analyzer.build_top_drivers(data), "drivers")
    check_exports(data)
    row = data["financials"][0]
    cfo, capex = row.get("cfo"), row.get("capex")
    expected = None if None in (cfo, capex) else cfo - abs(capex)
    assert expected == data["free_cash_flow"] == model.annual_fcf(data), "annual FCF mismatch"
    result = model.run_forward_dcf(data, .1, .095, .03)
    clean(result, "DCF")
    clean(model.build_dcf_sensitivity_grid(data, .1, .095, .03), "grid")
    facts = data["forensics"]
    label = data["cash_flow_label"]
    tags = ui.kpi_statuses(facts, None)
    clean([tags, ui.starter_price(expected, "USD"), ui.compact(expected, True),
           analyzer._entry_targets(data), analyzer._dossier_cases(data, report)], "KPIs")
    assert label == facts["accrual_flag"], "cash label mismatch"
    if expected is not None and expected <= 0:
        assert label == "Negative FCF" and tags[1] == "Spending exceeds cash earned", "cash burn gate"
        assert data["reverse_dcf"] == fetch.NONPOSITIVE_FCF, "reverse fallback"
        if not data.get("ttm_fcf"):
            assert result["status"] == "unavailable" and result["message"] and "implied_price" not in result, "DCF fallback"
    elif (row.get("net_income") or 0) < 0:
        assert label == "Net Loss", "loss gate"
    if data["ticker"] in ("MSFT", "AAPL") or result["status"] == "ok":
        assert result["status"] == "ok" and math.isclose(data.get("ttm_fcf") or expected, result["raw_base_fcf"], rel_tol=.01), f"DCF base {result.get('message')}"
        assert result["base_fcf"] == (model.historical_fcf(data) if result["normalized"] else result["raw_base_fcf"])
        assert result["implied_price"] > 0 or (result["implied_price"] == 0 and
            result["equity_value"] <= 0 and (model.earnings_weight(data) or model.growth_blend(data))), "invalid valuation"
    metrics = report["analyst_metrics"]
    if expected is not None and data["market_cap"] and data["currency"] == data["financial_currency"] and "FCF Yield" in metrics:
        assert metrics["FCF Yield"] is not None, "missing yield"
        assert data["reverse_dcf"] == fetch.reverse_dcf(expected, data["market_cap"], data["wacc"], data["terminal_growth"]), "reverse DCF input"
    if metrics.get("FCF Yield") is not None:
        assert math.isclose(metrics["FCF Yield"], 100*expected/data["market_cap"], abs_tol=1e-9), "yield"



def check_search():
    universe = {**fetch._MAJOR_COMPANIES, "TXCP": "TEXAS CAPITAL BANCSHARES INC/TX",
                "TXN": "Texas Instruments", "USB": "US Bancorp Bank", "SPCXW": "Space warrants"}
    for query, expected in {**fetch.COMMON_ALIASES, "SpaceX": "SPCX", "jpm": "JPM",
                            "  J.P. Morgan ": "JPM", "brk.b": "BRK-B", "spa": "SPCX",
                            "txc": "TXCP", "instruments": "TXN"}.items():
        assert fetch.resolve_ticker_query(query, universe) == (expected, []), query
    with patch.object(fetch, "_live_directory", return_value=(universe, fetch._search_index(universe))):
        popular = fetch.search_ticker_suggestions("  ")
        assert [symbol for _, symbol in popular] == list(fetch.POPULAR_TICKERS)
        for query, expected in fetch.COMMON_ALIASES.items():
            results = fetch.search_ticker_suggestions(query)
            assert results[0] == (f"{expected} · {universe[expected]}", expected)
        assert fetch.search_ticker_suggestions("SpaceX") == [(f"SPCX · {universe['SPCX']}", "SPCX")]
        assert [symbol for _, symbol in fetch.search_ticker_suggestions("SPCX")] == ["SPCX", "SPCXW"]
        assert len(fetch.search_ticker_suggestions("a")) == 8
        assert fetch.search_ticker_suggestions("zzzzzzz") == []
    for query in ("bank", "texas"):
        best, choices = fetch.resolve_ticker_query(query, universe)
        assert best is None and 2 <= len(choices) <= 5
        assert (best, choices) == fetch.resolve_ticker_query(query, dict(reversed(list(universe.items()))))
    assert fetch.resolve_ticker_query("spacex", {"TXCP": universe["TXCP"]}) == (None, [])
    assert fetch.resolve_ticker_query(" ... ", universe) == (None, [])
    assert fetch.resolve_ticker_query("google", {**universe, "GOOGLE": "Other"})[0] == "GOOGLE"


def test_peer_winners():
    pick = analyzer.peer_winner
    missing = [None, float("nan"), float("inf")]
    for key in ("Rev Growth YoY (%)", "Operating Margin (%)", "Net Margin (%)", "ROE (%)"):
        assert pick([*missing, -7, 18, 3], key) == 4
        assert pick([-8, -2, None], key) == 1
        assert pick(missing, key) is None
    for key in ("Trailing P/E", "EV/EBITDA", "P/S"):
        assert pick([-12.5, None, 0, 21, 8, 8, float("nan")], key) == 4
        assert pick([*missing, -12.5, 0], key) is None
    assert pick([-1, .3, 0, None], "Debt / Equity") == 2
    assert pick([-1, None], "Debt / Equity") is None
    sample = {"ticker": "A", "comparison_metrics": {"P/S": 2, "Trailing P/E": -12.5},
              "peers": pd.DataFrame([{"Ticker": "B", "EV/EBITDA": 4, "P/S": 3, "Trailing P/E": 9}])}
    rows, columns, winners = analyzer.rival_scorecard(sample)
    assert "EV/EBITDA" not in columns and winners["P/S"] == 0 and winners["Trailing P/E"] == 1
    assert 'class="winner">-12.50x' not in ui.rival_table(rows, columns, winners)
    assert fetch.comparison_metrics({"debtToEquity": 32})["Debt / Equity"] == .32


def test_sparse_and_stress():
    import fii_tracker as fii

    with patch.object(ui, "st") as st:
        ui.core_ratios({}, {})
        assert "N/A" in st.html.call_args.args[0]
    sparse = fetch.normalize_stock_payload(dict(financials=None, peers=None, price_action=None))
    assert sparse["peers"].empty and not sparse["financials"] and sparse["valuation"] == {}
    analyzer.analyze(sparse)
    for key in ("Trailing P/E", "Forward P/E", "P/S", "EV/EBITDA"):
        active = {"Ticker": "X", key: 5}
        invalid = [{key: v} for v in (-300, -1, 0, None, math.nan, math.inf)]
        winners, averages = analyzer.compute_peer_winners_and_averages(active, invalid + [{key: 10}, {key: 20}])
        assert winners[key] == 0 and averages[key] == 15
        winners, averages = analyzer.compute_peer_winners_and_averages(active, invalid)
        assert winners[key] is averages[key] is None
        assert "no eligible ratios" in analyzer.peer_snapshot([active, *invalid], [key])
    assert ui.display_table(pd.DataFrame([{"Debt / Equity": 2.9333999, "ROE (%)": 40.79,
                                           "P/S": math.inf}])).iloc[0].tolist() == ["2.9x", "40.8%", "N/A"]
    for changes in ([1, 2, -10], [-1, -2, 10], [5, 4, -2], [-5, -4, 2], [1, 1, -2]):
        holders = [dict(shares_change_qoq=n, shares_held=20+n,
                        action_type="ADDED" if n > 0 else "TRIMMED") for n in changes]
        net = sum(changes)
        totals = {"2025Q1": (60, 6000), "2025Q2": (60+net, (60+net)*10)}
        buys, sells, move, signal, summary = fii.reconcile_flow(holders, "2025Q2", totals)
        assert move == net * 10
        assert ("Buying" not in signal or move > 0) and ("Selling" not in signal or move < 0)
        if (buys - sells) * net < 0:
            assert signal == "Mixed / Rotating" and "but" in summary and "7 shares" in summary
    for action, pct, expected in [("ADDED", 14, "Added +14%"), ("TRIMMED", -8, "Trimmed -8%"),
                                  ("ADDED", math.nan, "Added"), ("NEW", None, "New Position")]:
        assert fii.holder_action(dict(action_type=action, percent_change_qoq=pct))[0] == expected
    trade = dict(filer_name="Example", filer_role="Director", transactionCode="S", trade_date="2025-01-02",
                 is_scheduled_10b5_1=True, filing_url="https://www.sec.gov/example.htm", shares=3, total_value_usd=30)
    grouped = tracker.group_trades([trade, dict(trade, shares=4, total_value_usd=60)])
    assert len(grouped) == 1 and grouped[0]["shares"] == 7 and grouped[0]["total_value_usd"] == 90
    with patch.object(ui, "st") as st:
        ui.trade_table(grouped)
        html = st.html.call_args.args[0]
        assert "(2 trades)" in html and trade["filing_url"] in html
    for field, value in dict(transactionCode="P", trade_date="2025-01-03", filer_name="Other",
                             is_scheduled_10b5_1=False).items():
        assert len(tracker.group_trades([trade, dict(trade, **{field: value})])) == 2


def check_brief(scan):
    assert not scan.get("notice"), scan.get("notice")
    assert len(scan["filings"]) == 2
    for filing in scan["filings"]:
        assert re.fullmatch(r"https://www\.sec\.gov/Archives/.*\.html?", filing["url"], re.I)
    for key, items in [("top_risks", {"1A"}), ("top_opportunities", {"1", "7"})]:
        assert len(scan[key]) <= 3
        for card in scan[key]:
            assert card["item"] in items and card["status"] in {"New", "Expanded", "Escalated"}
            assert 5 <= len(card["headline"].split()) <= 9
            assert 0 < len(card["summary"]) <= 220 and 1 <= len(card["topic"].split()) <= 2
            assert card["full_excerpt"] and "prior_excerpt" in card


def test_annual_discovery():
    def block(*items):
        fields = ("form", "reportDate", "filingDate", "accessionNumber", "primaryDocument")
        return dict(zip(fields, map(list, zip(*items))))

    annual = ("10-K", "2025-12-31", "2026-02-13", "0000000123-26-000100", "ix?doc=/Archives/data/Report.HTM")
    prior = ("10-K", "2024-12-31", "2025-02-14", "0000000123-25-000101", "xslF345/Older.HTML")
    amend = ("10-K/A", annual[1], "2026-03-10", "0000000123-26-000102", "Amended.htm")
    archive = {"name": "CIK0000000123-submissions-001.json"}
    busy = {"recent": {"form": ["424B2"] * 1000}, "files": [archive, {"name": "unused.json"}]}
    with patch.object(risk_diff, "_history", return_value=busy), patch.object(
            risk_diff, "sec_json", return_value=block(amend, annual, prior)) as get:
        pair, notice = risk_diff._filings(123)
        assert not notice and [f["form"] for f in pair] == ["10-K", "10-K"]
        assert [f["period"] for f in pair] == [annual[1], prior[1]]
        assert [f["url"].split("/")[-1] for f in pair] == ["Report.HTM", "Older.HTML"]
        get.assert_called_once_with("https://data.sec.gov/submissions/" + archive["name"])

    # Consecutive fiscal year-ends can land in the same calendar year.
    january = ("10-K", "2025-01-01", "2025-02-14", *prior[3:])
    with patch.object(risk_diff, "_history", return_value={"recent": block(annual, january)}):
        assert [f["period"] for f in risk_diff._filings(123)[0]] == [annual[1], january[1]]
    undated = ("10-K/A", "", *amend[2:])
    with patch.object(risk_diff, "_history", return_value={"recent": block(undated, annual, prior)}):
        assert [f["form"] for f in risk_diff._filings(123)[0]] == ["10-K", "10-K"]

    transition = ("10-KT", *prior[1:])
    with patch.object(risk_diff, "_history", return_value={"recent": block(amend, transition), "files": [archive]}), \
            patch.object(risk_diff, "sec_json", return_value=block(annual)):
        assert [f["form"] for f in risk_diff._filings(123)[0]] == ["10-K", "10-KT"]
    with patch.object(risk_diff, "_history", return_value={"recent": block(amend, transition)}):
        assert [f["form"] for f in risk_diff._filings(123)[0]] == ["10-K/A", "10-KT"]

    directory = {"directory": {"item": [dict(name=n, size=str(s)) for n, s in [
        ("R22.HTM", 90000), ("000123-index.htm", 80000), ("data.xml", 50000),
        ("Exhibit.htm", 999), ("Annual.HTML", 1000)]]}}
    for doc in ("", "filing.txt"):
        with patch.object(risk_diff, "_history", return_value={"recent": block((*annual[:-1], doc), prior)}), \
                patch.object(risk_diff, "sec_json", return_value=directory) as get:
            pair, notice = risk_diff._filings(123)
            assert not notice and pair[0]["url"].endswith("/Annual.HTML")
            get.assert_called_once_with("https://www.sec.gov/Archives/edgar/data/123/000000012326000100/index.json")

    # More than five archives between reports. Comparative figures in the same
    # accession must never be counted as two distinct filings.
    history = {"recent": block(annual), "files": [{"name": f"page-{i}.json"} for i in range(7)]}
    facts = [dict(accn=prior[3], form="10-K", filed=prior[2], end=d) for d in ("2024-12-31", "2023-12-31")]
    fallback = {"facts": {"us-gaap": {"Assets": {"units": {"USD": facts}}}}}
    with patch.object(risk_diff, "_history", return_value=history), patch.object(
            risk_diff, "sec_json", side_effect=[busy["recent"]]*5 + [fallback, directory]) as get:
        pair, notice = risk_diff._filings(123)
        assert not notice and pair[1]["period"] == prior[1]
        assert [call.args[0].split("/")[-1] for call in get.call_args_list][:6] == [
            "page-0.json", "page-1.json", "page-2.json", "page-3.json", "page-4.json", "CIK0000000123.json"]

    for form in ("20-F", "40-F"):
        history = {"recent": block((form, *annual[1:])), "files": [archive]}
        with patch.object(risk_diff, "_history", return_value=history), patch.object(
                risk_diff, "sec_json", return_value=block((form, *prior[1:]))), patch.object(risk_diff, "_read") as read:
            scan = risk_diff.compare_risk_factors("FOREIGN", 123)
            assert form in scan["notice"] and len(scan["filings"]) == 2
            assert all(f["url"].startswith("https://www.sec.gov/Archives/") for f in scan["filings"])
            read.assert_not_called()
            with patch.object(ui, "st") as st:
                st.session_state = {"annual_scan_FOREIGN": scan}
                st.button.return_value = False
                ui.risk_detector("FOREIGN", False)
                assert all(f["url"] in st.html.call_args.args[0] for f in scan["filings"])
    with patch.object(risk_diff, "_history", return_value={"recent": block(annual, amend)}):
        scan = risk_diff.compare_risk_factors("RECENT", 123)
        assert "Only 1 annual" in scan["notice"] and len(scan["filings"]) == 1
    response = requests.Response()
    response.status_code = 429
    threshold = requests.Response()
    threshold.status_code = 403
    threshold._content = b"<title>SEC.gov | Request Rate Threshold Exceeded</title>"
    for exc, reason in [(requests.HTTPError(response=response), "rate-limited"),
                        (requests.HTTPError(response=threshold), "rate-limited"), (requests.Timeout(), "timed out")]:
        with patch.object(risk_diff, "_history", return_value=busy), patch.object(risk_diff, "sec_json", side_effect=exc):
            assert reason in risk_diff.compare_risk_factors("BUSY", 123)["notice"]


def test_filing_brief():
    noise = [
        "Jane Smith served as Chief Technology Officer and launched new AI products for 500 customers.",
        "Note 12. Deferred income tax includes $450 million for research and development investments.",
        "Our stock price may experience significant volatility due to market demand for AI products.",
        "Forward-looking statements about new products and AI investments involve risks and uncertainties.",
        "Table of Contents Page 42 New products and R&D investments of $90 million.",
    ]
    old = "We may experience supply chain disruptions that delay delivery of critical components to major customers."
    new = old.replace("may experience", "have experienced")
    dated = "We launched a new product for 500 customers during fiscal 2024."
    baseline = "The company sells its products through a network of distributors."
    prior = {"1A": [old], "1": [dated], "7": [baseline]}
    current = {"1A": noise + [new, "Tariffs could raise our input costs by 25%.",
                              "We may need to refinance $800 million of debt by 2028.",
                              "Cybersecurity breaches may affect 500 customers."],
               "1": noise + [dated.replace("2024", "2025"), "We launched a new product for 280 customers.",
                             "We invested $30 million in AI training infrastructure."],
               "7": ["We expanded manufacturing capacity by 40% at our largest plant.",
                     "We partnered with three suppliers to develop new semiconductor tooling."]}
    pair = [dict(period=str(year), date=str(year+1), url=f"https://www.sec.gov/Archives/{year}.htm")
            for year in (2025, 2024)]
    with patch.object(risk_diff, "_filings", return_value=(pair, "")), patch.object(
            risk_diff, "_read", side_effect=[current, prior]):
        scan = risk_diff.compare_risk_factors("EXAMPLE", 1)
    check_brief(scan)
    assert len(scan["top_risks"]) == len(scan["top_opportunities"]) == 3
    card = scan["top_risks"][0]
    assert card["status"] == "Escalated" and card["prior_excerpt"] == old and card["full_excerpt"] == new
    assert not any(c["after"] in noise + [dated.replace("2024", "2025")]
                   for c in scan["changes"] + scan["initiatives"])
    assert not risk_diff._cards(risk_diff._diff(noise, [baseline]))
    assert not risk_diff._escalation("We are facing uncertainty and may experience supply chain disruptions.",
                                     [("We may experience supply chain disruptions.", old)])
    assert risk_diff._diff([new.replace("have experienced", "are experiencing")], [old])[0]["status"] == "Escalated"
    with patch.object(risk_diff, "_filings", return_value=(pair[:1], "Only one filing")):
        assert risk_diff.compare_risk_factors("EXAMPLE", 1)["notice"] == "Only one filing"


def test_canonical_peers():
    import random
    rng = random.Random(921)
    tech = dict(ticker="FAKE_TECH", financials=[dict(equity=100)], comparison_metrics={"ROE (%)": 140, "EV/EBITDA": 4},
                peers=[{"Ticker": str(i), "ROE (%)": roe, "EV/EBITDA": ev}
                       for i, (roe, ev) in enumerate([(2679, 8), (10, .3), (20, 10), (90, 90)])])
    rows, keys, best = analyzer.rival_scorecard(tech)
    _, typical = analyzer.compute_peer_winners_and_averages(rows[0], rows[1:])
    assert typical["ROE (%)"] == 20 and typical["EV/EBITDA"] == 9
    assert best["ROE (%)"] == best["EV/EBITDA"] == 0
    assert "ROE" not in str(analyzer.build_swot_analysis(tech)["weaknesses"])
    for key, valid in {
        "ROA (%)": lambda x: -50 <= x <= 50,
        "Price / Book": lambda x: .05 <= x < 50,
        "ROE (%)": lambda x: -100 <= x <= 150,
        "Rev Growth YoY (%)": lambda x: x <= 150,
        "Trailing P/E": lambda x: 0 < x < 250,
        "Forward P/E": lambda x: 0 < x < 250,
        "EV/EBITDA": lambda x: 1 <= x < 150,
        "P/S": lambda x: 0 < x < 100,
        "Debt / Equity": lambda x: x >= 0,
    }.items():
        for x in [-101, -100, -50, 0, .3, 1, 50, 100, 150, 250] + [rng.uniform(-200, 300) for _ in range(100)]:
            assert analyzer.valid_peer_value(x, key) == valid(x), (key, x)
            assert (analyzer.peer_winner([x], key) == 0) == valid(x)
    retail = dict(ticker="FAKE_RETAIL", industryKey="grocery-stores", sector="Consumer Defensive")
    candidates = [{"Ticker": k, "industry": k, "sector": retail["sector"]} for k in
                  ("Beverages", "Discount Stores", "Grocery Stores", "Software")]
    for subset, expected in [([{"Ticker": "UNKNOWN", "sector": retail["sector"]}], []), (candidates, ["Grocery Stores"]), (candidates[:2], ["Discount Stores"]),
                             (candidates[:1], [])]:
        rows, _, _ = analyzer.rival_scorecard(dict(retail, peers=subset))
        assert [r["Ticker"] for r in rows[1:]] == expected

    bank = dict(ticker="FAKE_BANK", industryKey="banks-regional", comparison_metrics={"Operating Margin (%)": 99},
                financials=[dict(revenue=100, net_income=12, operating_income=20, true_debt_to_equity=5)],
                peers=[{"Ticker": "P", "Operating Margin (%)": 1, "Debt / Equity": 1}])
    for sector in ("Banks", "Financial Services", "Insurance"):
        brief = analyzer._brief(dict(bank, sector=sector, industryKey=None))
        assert brief["peers"][0][0] is brief["canonical_metrics"] is brief["data"]["canonical_metrics"]
        assert brief["canonical_metrics"]["Gross Margin (%)"] is None
        for key in ("Operating Margin", "FCF Margin", "Debt / Equity"):
            assert dict(brief["core"])[key] is None
            assert analyzer.format_peer_ratio(dict(brief["core"])[key], key) == "N/A"
            assert key.lower() not in str(brief["swot"]).lower()
        assert brief["peers"][0][0]["Net Margin (%)"] == 12
    check_exports(bank)


def test_signed_flows_and_titles():
    from io import BytesIO
    from pypdf import PdfReader
    data = dict(ticker="FAKE_OUTFLOW", name="Example Corp..  ", currency="USD", market_cap=2e12,
                financials=[dict(cfo=1e9, capex=72e9, revenue=100e9, net_income=2e9)],
                filings=[dict(form="10-K/A (Amendment Number 12345)", date="2026-01-02",
                              url="https://www.sec.gov/Archives/filing.htm")])
    context = dict(insider_summary=dict(net_insider_usd=12.4e6),
                   fii_summary=dict(net_fii_flow_usd=-14.3e9, sentiment_signal="Neutral / Holding"))
    swot = check_exports(data, **context)
    pdf = PdfReader(BytesIO(analyzer.research_pdf(data, **context)))
    text = " ".join(page.extract_text() for page in pdf.pages)
    assert "SEC.gov · 10-K/A (Amendment Number 12345) · 2026-01-02" in text.splitlines()
    assert "Cash shortfall" in text and "-$71.0B" not in text
    assert analyzer.fmt_signed_currency(-71e9) == "-$71.0B"
    for expected in ("-$14.3B", "+$12.4M", "Example Corp (FAKE_OUTFLOW)"):
        assert expected in text, expected
    assert "USD " not in text and "Corp.." not in text
    assert ui.fii_move(-14.3e9) == "-$14.3B" and ui.fii_move(12.4e6) == "+$12.4M"
    snapshot = analyzer.prepare_snapshot(data)
    report = analyzer.generate_hybrid_report(data["ticker"], snapshot)
    assert report["canonical_metrics"] is snapshot["canonical_metrics"]
    with patch.object(ui, "st") as st, patch.object(ui, "cached_insider_filings", return_value={}), \
            patch.object(ui, "cached_fii", return_value={}), patch.object(ui, "cached_risk_themes", return_value=[]), \
            patch.object(ui, "cached_business_signals", return_value=NO_SIGNALS), \
            patch.object(ui, "dossier") as pdf_call:
        st.columns.return_value = [st.container() for _ in range(4)]
        details = ui.executive(snapshot, report, False)
        assert "Valuation unavailable" in details
        st.download_button.assert_called_once()
        assert st.download_button.call_args.kwargs["mime"] == "application/pdf"
        assert re.fullmatch(r"FAKE_OUTFLOW_EquityInsight_AI_Report_\d{4}-\d{2}-\d{2}\.pdf",
                            st.download_button.call_args.kwargs["file_name"])
        assert pdf_call.call_args.args[0]["canonical_metrics"] is snapshot["canonical_metrics"]
    assert "Foreign fund outflows" not in dict(swot["threats"])
    for signal, flow, flagged in [("Moderate Foreign Selling", -1, True), ("Heavy Foreign Selling", -1, True),
                                  ("Heavy Foreign Selling", 1, False), ("Neutral / Holding", -20e9, True),
                                  ("Neutral / Holding", -19.99e9, False), ("Mixed / Rotating", 0, False)]:
        result = analyzer.build_swot_analysis(data, fii_summary=dict(net_fii_flow_usd=flow, sentiment_signal=signal))
        assert ("Foreign fund outflows" in dict(result["threats"])) == flagged
        if signal == "Neutral / Holding":
            assert "selling" not in str(result["threats"]).lower()


def test_peer_navigation():
    assert ui.build_peer_link("HUBB", "VRT") == "/?ticker=HUBB&from=VRT"
    assert ui.build_peer_link(" brk-b ", "7203.t") == "/?ticker=BRK-B&from=7203.T"
    assert ui.build_peer_link("^GSPC", "EURUSD=X") == "/?ticker=%5EGSPC&from=EURUSD%3DX"
    assert ui.sanitize_ticker(" hubb ") == "HUBB"
    for invalid in (None, "", "  ", "^", "A" * 25, "ABC&from=X", "<script>", [], 42):
        assert not ui.sanitize_ticker(invalid)
        assert not ui.build_peer_link(invalid, "VRT")

    html = ui.rival_table([{"Ticker": t} for t in ("VRT", "HUBB", "BRK-B")], [], {})
    assert '<tr class="active"><th scope="row">VRT</th>' in html
    assert html.count('target="_self"') == html.count('class="peer-link-arrow"') == 2
    assert 'href="/?ticker=HUBB&amp;from=VRT"' in html

    class Params(dict):
        def to_dict(self):
            return dict(self)

        def from_dict(self, values):
            self.clear()
            self.update(values)

    params = Params(ticker=" hubb ", **{"from": " vrt "})
    state = {"active_ticker": "VRT", "search_query": "old"}
    with patch.object(ui.st, "session_state", state), patch.object(ui.st, "query_params", params):
        assert ui.sync_ticker_query() == "VRT"
        assert state["active_ticker"] == state["search"] == "HUBB" and "search_query" not in state
        assert params == {"ticker": "HUBB", "from": "VRT"}
        state["search"] = "unfinished"
        assert ui.sync_ticker_query() == "VRT" and state["search"] == "unfinished"
        ui.select_ticker(" msft ")
        assert params == {"ticker": "MSFT"} and not ui.sync_ticker_query()
        params["ticker"] = "???"
        assert not ui.sync_ticker_query() and params == {"ticker": "MSFT"}
        for symbol in ("VRT", "BE", "WMT", "AVGO", "JPM", "BE"):
            ui.select_ticker(symbol, source=state["active_ticker"])
        assert state["recent_tickers"] == ["MSFT", "VRT", "WMT", "AVGO", "JPM"]
        assert params == {"ticker": "BE", "from": "JPM"}


def check_report_language(brief):
    pitch, groups, data = check_thesis(brief["thesis"], brief["data"]["name"]), brief["swot"], brief["data"]
    # News points quote a source, so the thesis words its main risk from the first threat that is not one.
    quoted = [detail for _, detail in groups["threats"] if " Watch " in detail]
    assert not any(detail in pitch for detail in quoted), pitch
    own = [lead for lead, detail in groups["threats"] if detail not in quoted]
    if own:
        from thesis_text import RISKS
        assert re.search(r"The main risk(?:, .*?,)? is that " + re.escape(RISKS[own[0]]), pitch), pitch
    if brief["valuation"]["is_cashflow_outlier"] and brief["valuation"].get("raw_dcf_fair_value") is not None:
        assert "Unusual cash flow" in dict(groups["threats"])
    if model.is_financial(data.get("sector"), data.get("industry")):
        assert not re.search(r"each sale|absorb some cost increases|thin equity cushion|higher leverage",
                             pitch + str(groups), re.I)


def test_report_consistency():
    import news_summary
    base = dict(ticker="SYNTHETIC", price=100, analyst_targets={"mean": 120},
                financials=[dict(revenue=1000, net_income=313, equity=5, assets=200, true_debt_to_equity=2),
                            dict(revenue=1000, net_income=322)],
                ttm_net_income=325, ttm_revenue=1000, total_cash=80, total_debt=40,
                peers_resolved=True, peers=[{"Ticker": "RIVAL", "Debt / Equity": 1}])
    for sector, industry in [("Financial Services", "Investments"), ("Other", "Regional Banks"),
                             ("Other", "Commercial Banking"), ("Other", "Life Insurance"), ("Other", "Reinsurance")]:
        brief = analyzer._brief(dict(base, sector=sector, industry=industry))
        check_report_language(brief)
        metrics, groups = brief["canonical_metrics"], brief["swot"]
        assert metrics["current_net_margin"] == 32.5 and metrics["Net Margin (%)"] == 31.3
        assert groups["threats"] and "Modest margin compression" in dict(groups["weaknesses"])
        assert metrics["Debt / Equity"] is None
        thesis = analyzer.build_executive_thesis(brief["data"])
        assert thesis["key_risk"] == groups["threats"][0][0].lower()
        facts = news_summary.thesis_facts("SYNTHETIC", thesis, metrics)
        assert facts["Net Margin (%)"] == "31.3%" and "current_net_margin" not in facts
    industrial = analyzer._brief(dict(base, sector="Industrials"))
    assert "Cash cushion" in dict(industrial["swot"]["strengths"])
    assert "higher gross debt relative to equity than peers" in str(industrial["swot"]["weaknesses"])
    for equity in (None, -1, 0):
        metrics = analyzer.canonical_metrics(dict(financials=[dict(equity=equity, true_debt_to_equity=2)],
                                                  comparison_metrics={"ROE (%)": 12}))
        assert metrics["ROE (%)"] is None and metrics["Debt / Equity"] is None
    empty = analyzer._brief({})
    assert not empty["swot"]["threats"] and "main risk" not in empty["thesis"]["thesis_text"]


def test_thesis_warnings():
    brief = analyzer._brief(dict(ticker="SYNTH", price=100, sector="Banks", currency="USD", financial_currency="JPY",
                                 financials=[dict(revenue=100, net_income=-5, equity=12, assets=100)],
                                 analyst_targets={"mean": 484}))
    assert brief["metrics"]["Verdict"] == "Undervalued"
    assert "cannot put a dependable value" in check_thesis(brief["thesis"])
    assert "currencies differ" in brief["valuation"]["warning"]
    assert not model.valuation_warning({}, 1.5)
    assert "share count" in model.valuation_warning(dict(price=100, shares_outstanding=5, market_cap=2000), 2)


def _row(year, revenue, income, **fields):
    return dict(fiscal_date=f"{year}-12-31", revenue=revenue, net_income=income, **fields)


def test_swot_and_thesis_by_type():
    """Every ticker type gets sourced weaknesses, threats and a complete thesis without a network or AI call."""
    peers = [{"Ticker": t, "Forward P/E": 22, "Trailing P/E": 30, "Operating Margin (%)": 30, "Net Margin (%)": 25,
              "Rev Growth YoY (%)": 25, "ROE (%)": 18, "Debt / Equity": .5} for t in "AB"]
    base = dict(price=100, peers_resolved=True, peers=peers, trailing_eps=4, forward_eps=5, eps_basis="Forward EPS",
                trailing_pe=25, shares_outstanding=10e9, market_cap=1e12, analyst_targets={"mean": 110})
    mega = dict(base, ticker="MEGA", name="Mega Corp", sector="Technology", industry="Software", currency="USD",
                financial_currency="USD", rev_growth_yoy=.17, total_cash=60e9, total_debt=50e9, dividend_rate=.8,
                financials=[_row(2025, 80e9, 28e9, operating_income=36e9, cfo=40e9, capex=26e9, equity=100e9, assets=200e9,
                                 debt=50e9, true_debt_to_equity=.3),
                            _row(2024, 70e9, 24e9, cfo=35e9, capex=15e9, equity=90e9, assets=180e9, true_debt_to_equity=.3)])
    foreign_bank = dict(base, ticker="BANK.L", name="Bank plc", sector="Financial Services", industry="Banks - Diversified",
                        currency="GBP", financial_currency="USD", fx_to_quote_currency=.8, rev_growth_yoy=.06, comparison_metrics={"ROE (%)": 14},
                        financials=[_row(2025, 60e9, 20e9, equity=60e9, assets=1e12), _row(2024, 58e9, 18e9, equity=60e9, assets=1e12)])
    foreign = dict(mega, ticker="7000.T", name="Kaisha", currency="JPY", financial_currency="JPY",
                   sector="Consumer Cyclical", industry="Auto Manufacturers", financials=[
                       _row(2025, 80e9, 28e9, operating_income=36e9, cfo=40e9, capex=2e9, equity=100e9, assets=200e9)])
    burning = dict(base, ticker="BURN", name="Burn Inc.", sector="Consumer Cyclical", industry="Auto Manufacturers",
                   currency="USD", financial_currency="USD", trailing_eps=-3, forward_eps=-2, trailing_pe=None,
                   rev_growth_yoy=.1, total_cash=4e9, total_debt=1e9,
                   financials=[_row(2025, 5e9, -3e9, operating_income=-3e9, cfo=-1e9, capex=1e9, equity=5e9, assets=12e9)])
    reit = dict(base, ticker="REIT", name="Rent Trust", sector="Real Estate", industry="REIT - Retail", currency="USD",
                financial_currency="USD", dividend_rate=5, shares_outstanding=1e9, market_cap=100e9, total_cash=1e9, total_debt=30e9, ttm_ebitda=5e9, ttm_cfo=6e9,
                financials=[_row(2025, 8e9, 1e9, operating_income=3e9, cfo=6e9, equity=40e9, assets=75e9)])
    themes = [("AI execution and costs", "The 10-K raises this in 37% of its risk paragraphs, and AI costs could outrun the returns.")]
    results = {}
    for data, context in [(mega, dict(risk_themes=themes)), (mega, {}), (foreign_bank, {}), (foreign, {}), (burning, {}), (reit, {})]:
        swot = check_exports(data, **context)
        brief = analyzer._brief(data, **context)
        text = check_thesis(brief["thesis"], data["name"])
        assert 450 <= len(text), text
        if not context:
            assert "10-K" not in str(swot) and "annual report" not in text
        results[data["ticker"], bool(context)] = dict(swot["weaknesses"]), dict(swot["threats"]), text
    weak, threats, thesis = results["MEGA", True]
    assert "65%" in weak["Heavy capital spending"] and next(iter(threats)) == "AI execution and costs", (weak, threats)
    assert "stresses in its annual report, is that its investments in artificial intelligence" in thesis
    assert "software and online services" in thesis and "each sale as profit" in thesis
    weak, threats, thesis = results["BANK.L", False]
    assert "6.0% of assets" in weak["Thin capital ratio"] and {"Credit losses", "Currency translation"} <= set(threats)
    assert "taking deposits" in thesis and "shareholders’ money" in thesis and "each sale" not in thesis
    assert "Cyclical demand" in results["7000.T", False][1]
    weak, threats, thesis = results["BURN", False]
    assert "Operating at a loss" in weak and "2.0 years" in threats["Funding needs"]
    assert "not making a profit" in thesis and "more cash than it brings in" in thesis
    weak, threats, thesis = results["REIT", False]
    assert "83% of operating cash flow" in weak["Thin dividend coverage"] and "Interest rate sensitivity" in threats
    assert "rent it collects" in thesis
    # Only genuinely missing data leaves the quadrants empty. Filing themes count as evidence.
    assert not any(analyzer.build_swot_analysis({"ticker": "EMPTY"}).values())
    assert analyzer.build_swot_analysis({"ticker": "EMPTY"}, risk_themes=themes)["threats"] == themes


def test_thesis_wording():
    """Every threat heading and every listed industry has a plain-English version."""
    import inspect
    import swot_signals
    import thesis_text
    source = inspect.getsource(analyzer.build_swot_analysis)
    leads = {label for _, _, label, _ in risk_diff.RISK_THEMES} | {lead for lead, _ in swot_signals._CYCLES.values()}
    leads |= set(re.findall(r'threats(?:\.append\(|, \[)\("([^"]+)"', source))
    leads |= set(re.findall(r'", "([^"]+)", "', source.split('"top_risks"')[1].split('"top_opportunities"')[0]))
    for build in (swot_signals.ratio_threats, swot_signals.market_threats):
        leads |= set(re.findall(r'add\("([^"]+)"', inspect.getsource(build)))
    assert len(leads) > 40 and not leads - set(thesis_text.RISKS), leads - set(thesis_text.RISKS)
    industries = {row[2] for row in fetch.company_basics().values()} - {"Shell Companies"}
    missing = {i for i in industries if not any(re.search(p, i.lower()) for p, _ in thesis_text._BUSINESSES)}
    assert len(industries) > 100 and not missing, missing
    for wording in [*thesis_text.RISKS.values(), *(t for _, t in thesis_text._BUSINESSES), *thesis_text._SECTORS.values()]:
        assert not re.search(r"\d", wording) and not re.search(JARGON, wording, re.I), wording
    for name, short in (("Microsoft Corporation", "Microsoft"), ("HSBC Holdings plc", "HSBC"), ("JPMorgan Chase & Co.", "JPMorgan Chase"),
                        ("The Coca-Cola Company", "Coca-Cola"), ("Nestlé S.A.", "Nestlé"), ("3M Company", "3M"), ("Visa Inc.", "Visa"), ("Example Corp..", "Example"), ("Unknown", "this company"), (None, "this company")):
        assert thesis_text.short_name(name) == short, thesis_text.short_name(name)


def test_quote_failures():
    """Failures are logged and retried, never cached. A saved quote or basic details fill in."""
    import logging
    calls, replies = [], []

    class Ticker:
        def __init__(self, symbol):
            self.symbol = symbol

        @property
        def info(self):
            calls.append(self.symbol)
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            if isinstance(reply, str):  # yfinance logs a refusal and returns a near-empty record.
                logging.getLogger("yfinance").error(reply)
                return {"trailingPegRatio": None}
            return reply

        def get_history_metadata(self):
            return dict(currency="GBp", regularMarketPrice=1230.0, instrumentType="EQUITY") if self.symbol == "HSBA.L" else {}

    def reset():
        calls.clear()
        fetch.yahoo_quote.clear()
        fetch._last_good.clear()
    good = dict(longName="HSBC Holdings plc", currency="GBp", currentPrice=1200.0, dividendRate=.5, previousClose=1190.0)
    with patch.object(fetch.yf, "Ticker", Ticker), patch.object(fetch.time, "sleep") as sleep:
        # A refused first attempt recovers on the retry, and the good answer is cached.
        reset()
        replies[:] = ["HTTP Error 401: Invalid Crumb crumb=SECRET&x=1", good]
        with patch.object(fetch.LOG, "warning") as log:
            assert fetch.quote("HSBA.L", [])["currentPrice"] == 12
        message = log.call_args.args[0] % log.call_args.args[1:]
        assert "HTTP Error 401" in message and "HSBA.L" in message and "SECRET" not in message
        fetch.quote("HSBA.L", [])
        assert len(calls) == 2 and [c.args[0] for c in sleep.call_args_list][:2] == [0, 1]

        # A later failure reuses the saved quote with the current chart price.
        fetch.yahoo_quote.clear()
        replies[:] = [TimeoutError("slow")] * 3
        issues = []
        saved = fetch.quote("HSBA.L", issues)
        assert saved["quote_saved"] and saved["currentPrice"] == 12.3 and saved["dividendRate"] == .5 and issues
        assert "previousClose" not in saved and "quote_unavailable" not in saved

        # With nothing saved, basic details keep a bank a bank. The cooldown avoids asking again at once.
        reset()
        replies[:] = ["HTTP Error 429: Too Many Requests"] * 3
        basic = fetch.quote("HSBA.L", [])
        assert basic["quote_unavailable"] and "Banks" in basic["industry"] and basic["financialCurrency"] == "USD"
        assert basic["currency"] == "GBP" and basic["currentPrice"] == 12.3 and len(calls) == 3
        fetch.quote("HSBA.L", [])
        assert len(calls) == 3
        replies[:] = [TimeoutError("slow")]
        assert fetch.quote("JPM", [])["sector"] == "Financial Services" and len(calls) == 4  # One try while Yahoo is refusing.
        fetch._last_good()["failures"].clear()
        replies[:] = [good]
        assert "quote_unavailable" not in fetch.quote("HSBA.L", [])

        # An unknown symbol is not retried.
        reset()
        replies[:] = ["HTTP Error 404: Quote not found"]
        assert fetch.quote("ZZZZQQ", []) == {"quote_unavailable": True} and len(calls) == 1
        reset()
    assert all(len(row) == 5 and row[1] and row[2] and row[3] for row in fetch.company_basics().values())


def test_peer_burst():
    """At most two quotes load at once, and a blocked provider stops the search early."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor
    import peer_selection
    lock, state = threading.Lock(), dict(now=0, peak=0)

    class Ticker:
        def __init__(self, symbol):
            self.symbol = symbol

        @property
        def info(self):
            with lock:
                state["now"] += 1
                state["peak"] = max(state["peak"], state["now"])
            time.sleep(.01)
            with lock:
                state["now"] -= 1
            return {"longName": self.symbol}
    fetch.yahoo_quote.clear()
    with patch.object(fetch.yf, "Ticker", Ticker), ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch.yahoo_quote, [f"T{i}" for i in range(12)]))
    fetch.yahoo_quote.clear()
    assert state["peak"] == 2
    tried = []

    def refuse(symbol):
        tried.append(symbol)
        raise fetch.QuoteError("HTTP Error 401")
    quotes = [dict(quoteType="EQUITY", symbol=f"P{i}", longName=f"Peer {i}", marketCap=1e11, currency="USD") for i in range(20)]
    try:
        peer_selection.select_peers("ME", dict(longName="Me", marketCap=1e11, currency="USD", industry="Semiconductors", sector="Technology"),
                                    screen=lambda *_: quotes, load=refuse, fx_to_usd=lambda _: 1, eligible=lambda _: True)
        raise SystemError("a blocked provider must not look like an answer")
    except peer_selection.PeerFetchError:
        assert len(tried) <= 8


def test_missing_yahoo_quote():
    """AAPL and JPM with only statements and saved details, as on a blocked cloud server."""
    apple = [_row(2026, 450e9, 124e9, operating_income=148e9, cfo=140e9, capex=12e9, equity=80e9, assets=370e9, debt=95e9),
             _row(2025, 416e9, 112e9, operating_income=133e9, cfo=111e9, capex=12e9, equity=74e9, assets=359e9, debt=99e9)]
    bank = [_row(2025, 182e9, 57e9, cfo=-148e9, capex=0, equity=360e9, assets=4400e9, debt=900e9),
            _row(2024, 177e9, 58e9, cfo=-42e9, capex=0, equity=345e9, assets=4000e9, debt=750e9)]
    industrial = {"Cash shortfall", "Reliance on outside funding", "Debt payments", "Funding needs", "Heavy borrowing", "Cash cushion",
                  "Refinancing pressure", "Low cash conversion", "Stretched balance sheet", "Investment payoff", "Rising leverage"}
    history = pd.DataFrame({"Close": [300.0, 310.0]}, index=pd.to_datetime(["2026-12-24", "2026-12-28"]))
    for symbol, rows, known in (("AAPL", apple, True), ("AAPL", apple, False), ("JPM", bank, True), ("JPM", bank, False)):
        info = dict(fetch.basic_details(symbol) if known else {}, quote_unavailable=True)
        prices = dict(fetch.price_action(history["Close"], history["Close"]))
        reply = (info, prices, rows, {}, {}, fetch.analyst_consensus({}), [], [])
        with patch.object(fetch, "yahoo_snapshot", return_value=reply) as load, \
                patch.object(fetch, "earnings_dates", return_value={}), patch.object(fetch, "filings", return_value=[]), \
                patch.object(fetch, "resolve_peers_universal", side_effect=fetch.QuoteError("blocked")):
            fetch._last_good.clear()
            data = fetch.get_stock_data(symbol)
            load.clear.assert_called_once_with(symbol)  # The gap is not kept for an hour.
        assert data["quote_unavailable"] and data["retry_at"] and data["price"] == 310
        swot, brief = check_exports(data), analyzer._brief(data)
        leads = {lead for group in swot.values() for lead, _ in group}
        assert swot["weaknesses"] and swot["threats"] and "dividend" not in str(swot).lower(), swot
        assert brief["metrics"]["Estimated Fair Value"] is None and brief["thesis"]["stance"] == "HOLD"
        text = check_thesis(brief["thesis"], data["name"])
        assert "temporarily unavailable" in text and "dividend" not in text
        if symbol == "JPM" or not known:
            assert not leads & industrial and "more cash than" not in text, leads
        if symbol == "JPM" and known:
            assert "Credit losses" in leads and "taking deposits" in text
        check_sections(data)
    fetch._last_good.clear()


def check_sections(data):
    """Draw every tab of the real page from one snapshot, without a network call."""
    from contextlib import ExitStack
    from streamlit.testing.v1 import AppTest

    def page():
        import main
        main.main()
    for section in ("Overview", "Financials", "Valuation & Peers", "Filings & Earnings", "Sales & Ownership"):
        with ExitStack() as stack:
            stack.enter_context(patch.object(ui, "snapshot", return_value=data))
            stack.enter_context(patch.object(ui, "cached_insider_filings", return_value=dict(error="SEC data unavailable.")))
            stack.enter_context(patch.object(ui, "cached_fii", return_value={}))
            stack.enter_context(patch.object(ui, "cached_risk_themes", return_value=[]))
            stack.enter_context(patch.object(ui, "cached_business_signals", return_value=NO_SIGNALS))
            stack.enter_context(patch.object(ui, "dossier", return_value=b"%PDF"))
            app = AppTest.from_function(page, default_timeout=30)
            app.query_params["ticker"] = data["ticker"]
            app.run()
            app.session_state["research_section"] = section  # Opening a ticker always starts on Overview.
            app.run()
            opening = {"Overview": "Verdict and valuation", "Financials": "Revenue and profit",
                       "Valuation & Peers": "Peer snapshot", "Filings & Earnings": "Latest earnings", "Sales & Ownership": "Smart money verdict"}[section]
            # Each tab opens with the company name instead of a section heading.
            assert any(opening in str(block.proto) for block in [*app.get("html"), *app.markdown]), section
        assert not app.exception, (data["ticker"], section, app.exception)
        assert any("Quote data temporarily unavailable" in note.value for note in app.info), section


def test_risk_themes():
    filler = ["Our business could be affected by many general matters that are difficult to predict in any year."] * 15
    ai = ["Our investments in AI may not achieve the returns we expect and could harm our operating results over time."] * 5
    rules = ["New regulations may increase our costs and could limit the way we sell products to our customers."] * 5
    themes = risk_diff.rank_risk_themes(filler + ai + rules)
    # Both topics take 20% of paragraphs, but regulation is boilerplate in most filings.
    assert [lead for lead, _ in themes] == ["AI execution and costs", "Regulatory changes"] and "20%" in themes[0][1]
    assert not risk_diff.rank_risk_themes(ai) and not risk_diff.rank_risk_themes([])
    with patch.object(risk_diff, "sec_cik", return_value=None):
        assert risk_diff.risk_factor_themes("BANK.L") == []
    with patch.object(risk_diff, "sec_cik", return_value=1), patch.object(risk_diff, "_history", side_effect=requests.Timeout):
        assert risk_diff.risk_factor_themes("SLOW") == []
    with patch.object(risk_diff, "sec_cik", return_value=1), \
            patch.object(risk_diff, "_history", return_value={"recent": {"form": ["20-F"]}}):
        assert risk_diff.risk_factor_themes("ADR") == []


def test_valuation_context():
    targets = fetch.analyst_consensus(dict(targetMeanPrice=120, targetLowPrice=90, targetHighPrice=140,
                                           numberOfAnalystOpinions=20))
    assert all(v is None for v in fetch.analyst_consensus(dict(targetMeanPrice=None)).values())
    data = dict(price=100, market_cap=400e9, ttm_fcf=8e9, total_cash=0, total_debt=0,
                shares_outstanding=10e9, currency="USD", financial_currency="USD",
                forensics=dict(piotroski_passed=6, piotroski_assessed=9), rev_growth_yoy=.10,
                analyst_targets=targets)
    dcf = model.run_forward_dcf(data, .30, .10, .025)
    assert dcf["projection_growth_rate"] == 18 and dcf["discount_rate_wacc"] == 10
    assert dcf["terminal_growth_rate"] == 2.5 and dcf["base_fcf_display"] == "$8.0B"
    assert dcf["implied_fcf_multiple"] == 50
    annual = dict(data, ttm_fcf=None, financials=[dict(cfo=9e9, capex=1e9)],
                  ttm_statement=dict(reported_fcf=10e9))
    year_end = model.run_forward_dcf(annual)
    assert year_end["base_fcf"] == 8e9 and year_end["implied_fcf_multiple"] == 40
    assert model.run_forward_dcf(dict(annual, signed_ttm_fcf=-1))["implied_fcf_multiple"] is None
    assert model.run_forward_dcf(dict(data, market_cap=None))["implied_fcf_multiple"] is None
    for score, growth, downside, expected in [(6, .10, -40, True), (5, .10, -40, False),
                                               (6, .099, -40, False), (6, .10, -39.99, False)]:
        context = analyzer.valuation_context(dict(data, rev_growth_yoy=growth,
                    forensics=dict(piotroski_passed=score, piotroski_assessed=9)), dict(upside_pct=downside))
        assert context["is_premium_multiple_divergence"] is expected
    valuation = analyzer.headline_valuation(data)
    assert valuation["is_premium_multiple_divergence"]
    with patch.object(ui, "st") as display:
        ui.estimate_details(valuation, lambda val: ui.starter_price(val, "USD"))
        html = display.html.call_args.args[0]
        for text in ("How we estimated future cash", "$8.0B", "50.0×", "$120.00", "+20.0%", "20 analysts",
                     "$90.00 – $140.00", analyzer.PREMIUM_NOTE):
            assert text in html, text
        ui.estimate_details(analyzer.headline_valuation(dict(price=100, sector="Banks")), str)
        assert "No analyst target available" in display.html.call_args.args[0]
        assert "How we estimated future cash" not in display.html.call_args.args[0]


def test_cashflow_outliers():
    for upside, label, color in [(306, "Undervalued", "#34D399"), (10, "Undervalued", "#34D399"),
                                 (9.99, "Fairly Valued", "#E5B966"), (0, "Fairly Valued", "#E5B966"),
                                 (-9.99, "Fairly Valued", "#E5B966"), (-10, "Overvalued", "#F87171"),
                                 (-25, "Overvalued", "#F87171"), (None, "N/A", "#94A3B8")]:
        badge = analyzer.classify_valuation(upside)
        assert (badge["label"], badge["color"]) == (label, color)
    data = dict(ticker="SYNTH", price=100, ttm_fcf=250, ttm_revenue=100, shares_outstanding=10,
                total_cash=0, total_debt=0, currency="USD", financial_currency="USD",
                financials=[dict(cfo=x, capex=0, revenue=100) for x in (30, 50, 40)])
    incomplete = model.run_forward_dcf(dict(ttm_fcf=201, ttm_revenue=100))
    assert incomplete["is_cashflow_outlier"] and incomplete["valuation_warning"]
    snapshot = analyzer.prepare_snapshot(data)
    v = snapshot["headline"]
    assert v["is_cashflow_outlier"] and v["valuation_warning"]
    assert model.run_forward_dcf(dict(data, market_cap=1000))["implied_fcf_multiple"] == 4
    assert v["dcf"]["base_fcf"] == 40 and v["raw_dcf_fair_value"] > v["dcf_fair_value"]
    assert analyzer.build_executive_thesis(snapshot)["conviction_label"] == "Low conviction"
    negative = dict(data, financials=[dict(cfo=x, capex=0) for x in (-30, -10, -5)])
    excluded = analyzer.headline_valuation(negative)
    assert excluded["dcf_fair_value"] is None and excluded["raw_dcf_fair_value"] > 0
    assert excluded["is_cashflow_outlier"] and excluded["dcf"]["median_3yr_fcf"] == -10
    for draw in (ui.upside_details, ui.estimate_details):
        with patch.object(ui, "st") as display:
            draw(excluded, str)
            note = display.html.call_args_list[0].args[0]
            assert "#E5B966" not in note and "Original cash estimate" in note and excluded["valuation_warning"] in note
    for fields, gap in [(dict(ttm_fcf=201, ttm_revenue=100), None), ({}, 1.51), ({}, -1.51),
                        (dict(rev_growth_yoy=-.21), .51), (dict(data, ttm_revenue=1000, ttm_fcf=121), 0)]:
        assert model.valuation_warning(fields, gap)
    assert not model.valuation_warning(dict(data, ttm_revenue=60, ttm_fcf=120), 1.5)
    assert not model.valuation_warning(dict(rev_growth_yoy=-.2), .51)
    assert not model.valuation_warning(dict(rev_growth_yoy=-.21), .5)
    with patch.object(analyzer, "scenario_values", return_value=({}, 406)):
        extreme = analyzer.headline_valuation(dict(price=100, sector="Banks"))
        assert extreme["fair"] is None and extreme["upside"] is None


def test_gap_and_gates():
    assert analyzer.valuation_verdict(None) == "UNAVAILABLE"
    for price, fair, expected in [(1, 1.15, "ATTRACTIVE"), (1, .85, "CAUTION"),
                                  (2.20, 1.87, "CAUTION"), (2.20, 2.53, "ATTRACTIVE"),
                                  (2.20, 1.99, "WAIT"), (2.20, 2.41, "WAIT")]:
        assert analyzer.valuation_verdict(model.valuation_gap_pct(price, fair)) == expected
    for step in range(-60, 61):
        brief = analyzer._brief(dict(ticker="SYNTH", price=100, currency="USD", sector="Banks", analyst_targets={"mean": 100 + step}))
        gap = step / 100
        assert brief["valuation"]["valuation_gap_pct"] == gap
        expected = "CAUTION" if step <= -10 else "ATTRACTIVE" if step >= 10 else "WAIT"
        assert brief["canonical_metrics"]["verdict"] == expected
        assert brief["metrics"]["Verdict"] == analyzer.classify_valuation(step)["label"]
        feel = {"WAIT": "fairly priced", "ATTRACTIVE": "cheap|at a discount", "CAUTION": "expensive|cost noticeably more"}[expected]
        assert re.search(feel, check_thesis(brief["thesis"]))
        assert ("Below fair value" in str(brief["swot"]["opportunities"])) == (step >= 10)
        assert ("Above fair value" in str(brief["swot"]["weaknesses"])) == (step <= -10)
    data = dict(price=100, financials=[dict(cfo=100, capex=20, revenue=300, net_income=50)],
                shares_outstanding=10, currency="USD", financial_currency="USD", total_cash=20, total_debt=10)
    presets = ui.preset_rates(data)
    assert presets["Base Case"] == model.default_dcf_rates(data)
    estimates = [analyzer.headline_valuation(dict(data, dcf_rates=r))["fair"] for r in presets.values()]
    assert estimates[0] < estimates[1] < estimates[2]
    for margin in (-1, 0, 2, 3, 14.99, 15, 30):
        for conversion in (.79, .8, 1.2):
            for peer in (1, 2, 20):
                data = dict(ticker="FAKE_RETAIL", comparison_metrics={"Net Margin (%)": 95},
                            financials=[dict(revenue=100, net_income=margin, cfo=margin*conversion, capex=0)],
                            peers=[{"Ticker": "P", "Net Margin (%)": peer}])
                strengths = str(analyzer.build_swot_analysis(data)["strengths"]).lower()
                assert ("net margin" in strengths) == (margin >= 15 or margin >= peer + 2)
                assert ("cash backs earnings" in strengths) == (margin > 0 and conversion >= .8)
    assert not any(analyzer.build_swot_analysis({"ticker": "EMPTY"}).values())


def test_active_filers():
    import sqlite3
    from contextlib import closing
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import fii_tracker as fii

    with TemporaryDirectory() as temp, patch.object(fii, "DB_PATH", Path(temp)/"test.db"):
        with closing(sqlite3.connect(fii.DB_PATH)) as db:
            db.executescript(fii.SCHEMA)
            db.execute("INSERT INTO ticker_cusip_map VALUES ('MOCK_NONFILER','X',CURRENT_TIMESTAMP)")
            for cik in ("missing", "empty", "active"):
                db.execute("INSERT INTO institutions(cik,name) VALUES (?,?)", (cik, cik))
                db.execute("INSERT INTO reports VALUES (?, '2025Q4','2026-02-01')", (cik,))
            db.executemany("INSERT INTO reports VALUES (?, '2026Q1','2026-05-01')", [("empty",), ("active",)])
            db.executemany("""INSERT INTO fii_holdings
                (institution_cik,cusip,report_quarter,shares_held,market_value_usd) VALUES (?,?,?,?,?)""",
                [("missing","X","2025Q4",10**9,50*10**9), ("empty","X","2025Q4",500,50000),
                 ("active","X","2025Q4",30,300), ("active","Y","2026Q1",100,1000)])
            fii._save(db, set(), {}, [])
            assert db.execute("SELECT institution_cik FROM fii_holdings WHERE action_type='SOLD_OUT'").fetchall() == [("active",)]
            # Simulate erroneous synthetic exits in an older database.
            db.execute("""INSERT INTO fii_holdings (institution_cik,cusip,report_quarter,shares_held,
                         market_value_usd,action_type,shares_change_qoq)
                         VALUES ('empty','X','2026Q1',0,0,'SOLD_OUT',-500)""")
            db.commit()
        result = fii.get_fii_summary("MOCK_NONFILER")
        assert [(h["institution_cik"], h["action_type"]) for h in result["top_holders"]] == [("active","SOLD_OUT")]
        assert result["funds_selling_count"] == 1 and result["qoq_net_shares_change"] == -30
        assert result["net_fii_flow_usd"] == -300 and result["total_fii_holders"] == 0


def test_manager_display_and_export():
    from io import BytesIO
    from pypdf import PdfReader
    import fii_tracker as fii

    name = "Nan Shan Life Insurance Co., Ltd."
    for value in (None, math.nan, math.inf, -math.inf, pd.NA, pd.NaT, " NaN ", "None", "null", "INF", "-inf"):
        assert analyzer.report_text(value) == fii.clean_institution_name(value) == "N/A"
    for suffix in ("/CAN/", "/FI/", "/JAPAN", "/TA", "/BD", "/", "\\"):
        assert fii.clean_institution_name("  Nan   Shan Life Insurance Co., Ltd. " + suffix) == name
    assert fii.clean_institution_name("DEUTSCHE BANK AG\\") == "DEUTSCHE BANK AG"
    assert analyzer.report_text(name) == name
    for pct in (.2, -.3, 0, .499, -.499, .5, -.5, 2, -2):
        row = dict(ticker="MOCK_TINY_MOVE", action_type="ADDED" if pct > 0 else "TRIMMED", percent_change_qoq=pct)
        label, _ = fii.holder_action(row)
        assert (label == "No Change") == (abs(pct) < .5)
        assert "+0%" not in label and "-0%" not in label
    holders = [dict(name=f"Manager {i}", market_value_usd=i*1000, ownership_percent=.08,
                    action_type="ADDED", percent_change_qoq=.2) for i in range(1,121)]
    holders[-1].update(name=name + "/CAN/", ownership_percent=.32)
    holders[-2].update(name="DEUTSCHE BANK AG\\")
    foreign = dict(top_holders=holders, total_fii_holders=120, quarter="2026Q1")
    pdf = analyzer.research_pdf(dict(ticker="MOCK_NAN_NAME"), fii_summary=foreign)
    assert name in PdfReader(BytesIO(pdf)).pages[2].extract_text()
    trades = [dict(filer_name="Officer", trade_date="2026-02-04", transactionCode=code,
                   is_scheduled_10b5_1=False, shares=1, filing_url="", total_value_usd=100 if code in "PS" else 0,
                   is_routine=code in "FAMG") for code in "PSFAMG"]
    trades.extend([dict(trades[0], is_routine=True), dict(trades[2], is_routine=False)])
    check_exports(dict(ticker="MOCK_EXPORT"), fii_summary=foreign,
                  insider_summary=dict(trades=trades, net_insider_usd=0))
    check_exports(dict(ticker="MOCK_EXPORT"), insider_summary=dict(trades=trades[2:]),
                  fii_summary=dict(top_holders=[], total_fii_holders=0))


def peer_company(symbol, cap, industry="Obscure Tools", sector="Technology", **extra):
    base = dict(symbol=symbol, longName=f"{symbol} Works", quoteType="EQUITY", currency="USD", marketCap=cap,
                industry=industry, sector=sector, country="United States", forwardPE=20, trailingPE=22,
                profitMargins=.1, operatingMargins=.2, returnOnEquity=.15, revenueGrowth=.1, debtToEquity=20,
                averageDailyVolume3Month=100, longBusinessSummary="Makes obscure tools.")
    return {**base, **extra}


def pick_peers(ticker, companies, fail=(), fx=None):
    """Run the selector over an in-memory market that honours the query's filters."""
    book = {c["symbol"]: c for c in companies}

    def matches(node, c):
        op, args = node["operator"].upper(), node["operands"]
        if op in ("AND", "OR"):
            return (all if op == "AND" else any)(matches(n, c) for n in args)
        field, value = args[0], args[1]
        if field == "intradaymarketcap":
            return (c["marketCap"] or 0) > value if op == "GT" else (c["marketCap"] or 0) < value
        tag = peer_selection._tag
        actual = {"region": c.get("region", "us"), "exchange": c.get("exchange", "NMS")}.get(field, c.get(field))
        return tag(actual) in [tag(v) for v in args[1:]]

    def screen(query, size):
        if "screen" in fail:
            raise TimeoutError()
        found = [c for c in companies if matches(query.to_dict(), c)]
        return sorted(found, key=lambda c: -(c["marketCap"] or 0))[:size]

    def load(symbol):
        if symbol in fail:
            raise fail[symbol] if isinstance(fail, dict) else TimeoutError()
        return book[symbol]
    return peer_selection.select_peers(ticker, book[ticker], screen=screen, load=load, eligible=fetch._eligible,
                                       fx_to_usd=(fx or {}).get)


def test_peer_selection():
    tools = "Software - Infrastructure"
    def company(symbol, cap, industry=tools, **extra):
        return peer_company(symbol, cap, industry, **extra)
    me = company("ME", 10e9)
    assert math.isclose(sum(peer_selection.WEIGHTS.values()), 1)
    assert list(peer_selection.WEIGHTS.values()) == [.40, .25, .25, .10]

    # The band widens 5x, 10x, 25x, and stops once three direct peers are found.
    close = [company(s, cap) for s, cap in (("A", 9e9), ("B", 20e9), ("C", 40e9))]
    far = [company("TEN", 80e9), company("WIDE", 200e9), company("GIANT", 900e9)]
    result = pick_peers("ME", [me, *close, *far])
    assert result["symbols"] == ["A", "B", "C"] and result["confidence"] == "normal", result
    assert result["reason"] == "Chosen for the same industry, 0.9–4.0x ME's size and similar margins."
    result = pick_peers("ME", [me, *close[:2], *far])
    assert result["symbols"] == ["A", "B", "TEN"] and result["confidence"] == "normal", result
    result = pick_peers("ME", [me, close[0], *far])
    assert result["symbols"] == ["A", "TEN", "WIDE"] and result["confidence"] == "low"
    assert "Low confidence: sizes differ widely" in result["reason"]
    assert "Low confidence: few direct peers" in pick_peers("ME", [me, *close[:2]])["reason"]

    # Sector names fill in only when fewer than two direct peers exist.
    sector = [company(s, 11e9, "Computer Hardware") for s in ("S1", "S2", "S3")]
    assert pick_peers("ME", [me, *close[:2], *sector])["symbols"] == ["A", "B"]
    result = pick_peers("ME", [me, close[0], *sector])
    assert result["symbols"][0] == "A" and len(result["symbols"]) == 3 and result["confidence"] == "low"
    assert "plus sector names" in result["reason"]

    # Gates: loss makers, extreme multiples, distorted growth and other business types are not peers.
    bad = [company("LOSS", 10e9, forwardPE=None), company("HYPE", 10e9, forwardPE=101),
           company("JUMP", 10e9, revenueGrowth=3.5), company("ME-PA", 10e9), company("OTC", 10e9, exchange="PNK")]
    assert pick_peers("ME", [me, *close, *bad])["symbols"] == ["A", "B", "C"]
    bank = company("BANK", 10e9, "Banks - Regional", sector="Financial Services")
    insurers = [company(f"I{i}", 10e9, "Insurance - Life", sector="Financial Services") for i in range(3)]
    assert pick_peers("BANK", [bank, *insurers])["confidence"] == "none"

    # Technology platforms are related only when both exceed $1T.
    big = [company("BIG", 3e12), company("SHOP", 2e12, "Internet Retail", sector="Consumer Cyclical"),
           company("ADS", 1.5e12, "Internet Content & Information", sector="Communication Services"),
           company("PHONE", 4e12, "Consumer Electronics"), company("SMALLADS", .9e12, "Internet Content & Information")]
    assert set(pick_peers("BIG", big)["symbols"]) == {"SHOP", "ADS", "PHONE"}

    # Share classes collapse to the most traded line, and the subject never meets itself.
    classes = [company("AAX", 9e9, longName="Twin Inc. Class C", averageDailyVolume3Month=5),
               company("AAXL", 9e9, longName="Twin Inc.", averageDailyVolume3Month=9),
               company("MEB", 10e9, longName="ME Works Class B")]
    symbols = pick_peers("ME", [me, *classes, *close[1:]])["symbols"]
    assert sorted(symbols) == ["AAXL", "B", "C"], symbols


def test_peer_markets():
    def lender(symbol, cap, **extra):
        return peer_company(symbol, cap, "Banks - Diversified", "Financial Services", **extra)
    london = dict(currency="GBp", region="gb", exchange="LSE", country="United Kingdom")
    fx = {"GBP": 1.25, "INR": .01}
    me = lender("ME.L", 100e9, **dict(london, currency="GBP"))
    # Forty foreign lines sit closest in size. None may use a slot meant for a British bank.
    lines = [lender(f"0Q{i:02d}.L", 100e9, **dict(london, country="United States")) for i in range(20)]
    lines += [lender(f"F{i}.L", 100e9, **dict(london, country="Spain")) for i in range(20)]
    home = [lender("HOME.L", 40e9, longName="Home Bank plc", **london),
            lender("HMB", 50e9, longName="Home Bank plc", country="United Kingdom")]
    us = [lender(s, cap) for s, cap in (("U1", 120e9), ("U2", 125e9), ("U3", 130e9), ("U4", 126e9))]
    symbols = pick_peers("ME.L", [me, *lines, *home, *us], fx=fx)["symbols"]
    assert symbols[-1] == "HOME.L" and len(symbols) == 4 and "HMB" not in symbols, symbols
    # A missing exchange rate is a failed fetch, not an empty market.
    try:
        pick_peers("ME.L", [me, *home, *us], fx={})
        raise AssertionError("missing FX was ignored")
    except peer_selection.PeerFetchError:
        pass
    # A venue without a cap borrows it from the same company's other line.
    india = dict(currency="INR", region="in", country="India")
    me = lender("ME.NS", 1e12, **india)
    pair = [lender("ONE.NS", None, longName="One Ltd", **dict(india, averageDailyVolume3Month=900)),
            lender("ONE.BO", 9e11, longName="One Ltd", **india)]
    more = [lender(f"P{i}.NS", 1e12, **india) for i in range(2)]
    assert "ONE.NS" in pick_peers("ME.NS", [me, *pair, *more], fx=fx)["symbols"]
    # Four-digit Hong Kong codes are ordinary listings.
    hong = dict(currency="USD", region="hk", country="China")
    book = [lender("0700.HK", 9e10, **hong), *(lender(f"09{i}9.HK", 9e10, **hong) for i in range(3))]
    assert len(pick_peers("0700.HK", book)["symbols"]) == 3


def test_curated_peers():
    berkshire = peer_company("BRK-B", 1.25e12, "Insurance - Diversified", "Financial Services", longName="Berkshire Hathaway Inc.")
    small = [peer_company(s, 40e9, "Insurance - Diversified", "Financial Services") for s in ("AIG", "HIG")]
    related = [peer_company(s, 135e9, "Insurance - Property & Casualty", "Financial Services") for s in ("CB", "PGR", "TRV")]
    for market in ([berkshire], [berkshire, *small, *related]):
        result = pick_peers("BRK-B", market)
        assert result["symbols"] == ["CB", "PGR", "UNP", "DUK"] and result["confidence"] == "curated"
        assert "Hand-picked" in result["reason"] and "insurance, rail and utility" in result["reason"]
    # Curated names never replace a working rule-based answer or hide an outage.
    rivals = [peer_company(s, 1e12, "Insurance - Diversified", "Financial Services") for s in ("R1", "R2")]
    assert pick_peers("BRK-B", [berkshire, *rivals])["symbols"] == ["R1", "R2"]
    for fail in (("screen",), ("R1", "R2")):
        try:
            pick_peers("BRK-B", [berkshire, *rivals], fail=fail)
            raise AssertionError("an outage was treated as no peers")
        except peer_selection.PeerFetchError:
            pass
    assert set(peer_selection.CURATED_PEERS) == {"BRK-A", "BRK-B"}
    assert not any(hasattr(fetch, name) for name in ("_INDUSTRY_PEERS", "_SECTOR_PEERS", "_MARKET_BENCHMARKS"))


def test_peer_fallbacks():
    from yfinance.exceptions import YFRateLimitError
    def record(symbol):
        if symbol == "FAIL":
            raise TimeoutError()
        if symbol == "EMPTY":
            raise fetch.UnusablePeer("has too few comparable ratios")
        return {"Ticker": symbol, "ROE (%)": 12, "Net Margin (%)": 9, "Trailing P/E": 20,
                "Rev Growth YoY (%)": 400 if symbol == "JUMP" else 10, "industry": "Other", "Debt / Equity": .1}
    def reset():
        fetch.resolve_peers_universal.clear()
        fetch._last_good.clear()
    choice = dict(symbols=["AAA", "BBB", "CCC"], reason="Chosen for the same industry.", confidence="normal")
    reset()
    try:
        with patch.object(fetch, "_peer_record", side_effect=record) as rows, \
                patch.object(fetch, "peer_profile", return_value={"longName": "Me"}), \
                patch.object(fetch, "select_peers", return_value=choice) as select:
            # Nothing saved: say so, flag a retry, and never cache the failure.
            select.side_effect = YFRateLimitError()
            for _ in range(2):
                issues = []
                frame, status = fetch.peers_table("ME", "", issues)
                assert frame.empty and status["incomplete"] and status["confidence"] == "unavailable"
                assert "does not mean the company has no peers" in status["reason"] and issues
            assert select.call_count == 2
            select.side_effect = None
            frame, status = fetch.peers_table("ME", "", [])
            assert frame["Ticker"].tolist() == choice["symbols"] and not status["incomplete"]
            assert status["reason"] == choice["reason"]
            fetch.peers_table("ME", "", [])
            assert select.call_count == 3  # The day-long cache answered.

            # After expiry, throttling reuses both the saved set and the saved rows.
            fetch.resolve_peers_universal.clear()
            select.side_effect, rows.side_effect = YFRateLimitError(), YFRateLimitError()
            frame, status = fetch.peers_table("ME", "", [])
            assert frame["Ticker"].tolist() == choice["symbols"] and status["incomplete"]
            assert "last saved peer set" in status["reason"] and status["confidence"] == "normal"
            rows.side_effect = record

            # Custom peers bypass selection. Each missing one gets its true reason.
            select.reset_mock()
            issues = []
            frame, status = fetch.peers_table("ME", "me, zz, FAIL, empty, jump, b=d!, zz", issues)
            problems = status["problems"]
            assert frame["Ticker"].tolist() == ["ZZ"] and set(problems) == {"FAIL", "EMPTY", "JUMP", "B=D!"}
            assert problems["FAIL"] == "Could not load data for 'FAIL'."
            assert "distorted" in problems["JUMP"] and "too few" in problems["EMPTY"]
            assert "not a valid ticker" in problems["B=D!"]
            assert str(problems).count("Could not load") == 1 and set(issues) == set(problems.values())
            assert fetch.peers_table("ME", "zz, YY", [])[0]["Ticker"].tolist() == ["ZZ", "YY"]
            assert fetch.parse_custom_peers("ME", " zz, me, YY, zz, , ") == ["ZZ", "YY"]
            select.assert_not_called()

        frame = pd.DataFrame([record(s) for s in ("AAA", "BBB", "CCC", "DDD")])
        data = dict(ticker="ME", industryKey="obscure", peers=frame, peers_resolved=True, comparison_metrics=record("ME"),
                    financials=[dict(equity=100, true_debt_to_equity=.1)])
        table, keys, winners = analyzer.rival_scorecard(data)
        assert len(table) == 5 and "too little" not in analyzer.peer_snapshot(table, keys)
        assert ui.rival_table(table, keys, winners).count('class="winner">0.1x') == 5
        assert "too little" in analyzer.peer_snapshot([{"Ticker": "ME"}], ["ROE (%)"])
        tied = [{"Debt / Equity": v} for v in (.11, .12, .2, -1)]
        best, _ = analyzer.compute_peer_winners_and_averages(tied[0], tied[1:])
        assert [analyzer.peer_is_winner(tied, best, "Debt / Equity", i) for i in range(4)] == [True, True, False, False]
    finally:
        reset()


def test_ampersand_tickers():
    for symbol in ("M&M.NS", "M&MFIN.NS", "J&KBANK.NS", "ARE&M.NS", "S&SPOWER.BO"):
        assert fetch.SYMBOL.fullmatch(symbol) and ui.sanitize_ticker(symbol.lower()) == symbol
    for invalid in ("&", "&M", "M&", "M&&M", "A&B=C", "ABC&FROM=X", "A" * 20 + "&" + "B" * 10):
        assert not ui.sanitize_ticker(invalid), invalid
    assert ui.build_peer_link("M&M.NS", "MSFT") == "/?ticker=M%26M.NS&from=MSFT"
    assert "M&amp;M.NS" in ui.rival_table([{"Ticker": "ME"}, {"Ticker": "M&M.NS"}], [], {})
    check_exports(dict(ticker="M&M.NS"))


def test_verdict_card_is_clean():
    data = analyzer.prepare_snapshot(dict(ticker="ME", name="Me", price=100, currency="USD", forward_eps=5,
        peers_resolved=True, peers=[{"Ticker": t, "Forward P/E": 40} for t in "AB"], analyst_targets={"mean": 90}))
    valuation = data["headline"]
    assert valuation["agreement_level"] == model.ESTIMATES_FAR_APART
    card = ui.scorecard_html(data)
    assert "far apart" not in card and "$200.00" not in card and "Verdict" in card
    # The individual estimates stay in the fair value breakdown.
    with patch.object(ui, "st") as display:
        ui.estimate_breakdown(valuation, lambda v: ui.starter_price(v, "USD"))
    assert "$200.00" in str(display.mock_calls) and "$90.00" in str(display.mock_calls)


def test_display_polish():
    parts = [dict(name=n, value=v, weight=w) for n, v, w in
             (("DCF", 169.5432, .4), ("Comps", 717.7588, .4), ("Consensus", 635.3254, .2))]
    valuation = dict(components=parts, blended_fair_value=sum(p["value"] * p["weight"] for p in parts))
    simple = analyzer.blend_lines(valuation, "USD", exact=False)
    assert "DCF 40%" in simple[0] and "Consensus 20%" in simple[0]
    assert "$169.54 " in simple[1] and simple[1].endswith("$635.33")

    # A gap under 10% of the peer median is not a weakness.
    base = dict(ticker="ME", name="Me", price=100, sector="Technology", peers_resolved=True,
                financials=[dict(equity=100)], peers=[{"Ticker": t, "Trailing P/E": 20} for t in "AB"])
    for pe, flagged in ((20.5, False), (21.9, False), (22.5, True)):
        weak = dict(analyzer.build_swot_analysis(dict(base, trailing_pe=pe))["weaknesses"])
        assert ("Premium to peers" in weak) == flagged, (pe, weak)

    # Rows with no reported value disappear. Partly reported rows stay.
    rows = [dict(fiscal_date="2025-12-31", revenue=9e9, ebitda=None, gross_profit=None),
            dict(fiscal_date="2024-12-31", revenue=8e9, ebitda=None, gross_profit=3e9)]
    data = dict(ticker="ME", currency="USD", financial_currency="USD", financials=rows)
    with patch.object(ui, "st") as display:
        ui.statement_cards(data, analyzer.statement_periods(data))
    markup = "".join(call.args[0] for call in display.html.call_args_list)
    assert "EBITDA" not in markup and "Gross profit" in markup and "N/A" in markup


def test_peer_editor():
    from streamlit.testing.v1 import AppTest
    def page():
        from unittest.mock import patch
        import streamlit as st
        import main
        custom = st.session_state.get("custom_peers_ME", [])
        with patch.object(main, "snapshot"):
            main.customize_peers("ME", [] if custom else st.session_state.get("auto", ["AAA", "BBB"]))
    app = AppTest.from_function(page).run()
    saved = lambda: app.session_state["custom_peers_ME"] if "custom_peers_ME" in app.session_state else []
    def press(label):
        next(b for b in app.button if b.label == label).click()
        app.run()
        assert not app.exception
    assert app.text_input[0].value == "AAA, BBB"
    press("Apply")
    assert not saved()  # The untouched automatic list stays automatic.
    app.text_input[0].input("aaa, ccc")
    press("Apply")
    assert saved() == ["AAA", "CCC"] and app.text_input[0].value == "AAA, CCC"
    app.text_input[0].input("A, B, C, D, E")
    press("Apply")
    assert app.warning and saved() == ["AAA", "CCC"]
    press("Reset")
    assert not saved() and app.text_input[0].value == "AAA, BBB"
    app.text_input[0].input("typo")
    press("Reset")  # Reset also clears unsaved typing.
    assert app.text_input[0].value == "AAA, BBB"
    app.session_state["auto"] = ["DDD"]
    app.run()
    assert app.text_input[0].value == "DDD"


def test_fund_sections():
    from streamlit.testing.v1 import AppTest
    def page():
        from unittest.mock import patch
        import pandas as pd
        import streamlit as st
        import main
        def payload(symbol, peers):
            return dict(ticker=symbol, name=symbol, price=100, currency="USD",
                        quoteType="ETF" if symbol == "FUND" else "CRYPTOCURRENCY")
        with patch.object(main, "snapshot", side_effect=payload), patch.object(main, "price_chart"), \
                patch.object(main, "dossier", return_value=b"%PDF"):
            main.main()
    app = AppTest.from_function(page, default_timeout=30)
    app.query_params["ticker"] = "FUND"
    app.run()
    assert not app.exception and app.session_state["fund_FUND"] is True
    text = " ".join(m.value for m in app.markdown)
    assert "trend for this fund" in text and "Test valuation" not in text
    assert "research_section" not in [w.key for w in app.get("button_group")]
    app.query_params["ticker"] = "COIN"
    app.run()
    assert not app.exception
    assert "research_section" in [w.key for w in app.get("button_group")]


def test_sticky_quote_bar():
    data = analyzer.prepare_snapshot(dict(ticker="ME", name="Me", price=100, currency="USD", analyst_targets={"mean": 150}))
    with patch.object(ui, "st") as display:
        ui.quote_bar(data, slot=display)
        ui.quote_bar(data, repeats=True, slot=display)
    plain, repeats = (call.args[0] for call in display.html.call_args_list)
    # Pages without a scorecard carry one hidden copy that phones pin beside the ticker.
    assert plain.count('quote-pinned" aria-hidden="true"') == 1 and "quote-pinned" not in repeats


def test_implied_growth():
    data = dict(price=100., free_cash_flow=120., shares_outstanding=12.,
                total_cash=30., total_debt=80., currency="USD", financial_currency="USD")
    data["price"] = model.run_forward_dcf(data, .085)["implied_price"]
    assert abs(model.solve_implied_growth_rate(data) - .085) < .005
    assert model.solve_implied_growth_rate(dict(data, free_cash_flow=-10)) is None
    assert model.solve_implied_growth_rate(dict(data, industry="Banks - Diversified")) is None
    assert model.solve_implied_growth_rate(dict(data, price=1e9)) is None
    _, wacc, terminal = model.default_dcf_rates(data)
    _, flows, _, residual = model.discounted_flows(120., .35, wacc, terminal)
    data["price"] = (flows + residual + 30 - 80) / 12
    assert abs(model.solve_implied_growth_rate(data) - .35) < .005


def test_smart_money_verdict():
    sale = dict(transactionCode="S", is_scheduled_10b5_1=False)
    insiders = [
        (dict(net_insider_usd=100), "bought", 1),
        (dict(net_insider_usd=-10, trades=[sale]), "without reporting", -1),
        (dict(net_insider_usd=-10, trades=[dict(sale, is_scheduled_10b5_1=True)]), "scheduled trading plans", 0),
        (dict(net_insider_usd=0, trades=[dict(transactionCode="A")]), "No open-market", 0),
        (dict(net_insider_usd=0, is_foreign_filer=True), "foreign company", 0),
        (dict(unavailable=True, net_insider_usd=50), "unavailable", 0),
        ({}, "unavailable", 0),
        (dict(net_insider_usd=math.nan), "unavailable", 0),
    ]
    funds = [
        (dict(sentiment_signal="Strong Foreign Buying"), "added", 1),
        (dict(sentiment_signal="Moderate Foreign Selling"), "trimmed", -1),
        (dict(sentiment_signal="Mixed / Rotating"), "mixed", 0),
        (dict(sentiment_signal="Neutral / Holding"), "no clear", 0),
        (dict(status="no_holders"), "no overseas", 0),
        (dict(status="error"), "unavailable", 0),
        ({}, "unavailable", 0),
        (dict(sentiment_signal=math.nan, net_fii_flow_usd=25), "unavailable", 0),
    ]
    for insider, lead, side in insiders:
        for fund, tail, move in funds:
            result = analyzer.build_smart_money_verdict(insider, fund)
            sentence = result["sentence"]
            assert result["headline"] and sentence.endswith(".") and sentence.count(".") == 1
            assert lead in sentence and tail in sentence
            assert not re.search(r"\b(nan|none)\b", str(result), re.I)
            expected = side + move
            assert result["tone"] == ("emerald" if expected > 0 else "rose" if expected < 0 else "gold")
    assert not ui.fund_split({})
    split = ui.fund_split(dict(funds_buying_count=167, funds_selling_count=237))
    assert "167 Buyers (41%)" in split and "237 Sellers (59%)" in split


def assert_signal_cards(cards):
    assert isinstance(cards, list) and len(cards) <= 3
    assert len({card["target_tab"] for card in cards}) == len(cards)
    for card in cards:
        assert set(card) == {"tag", "headline", "detail", "tone", "target_tab"}
        assert card["tone"] in {"emerald", "rose", "gold"}
        assert card["target_tab"] in range(1, 6)
        for key in ("tag", "headline", "detail"):
            assert card[key].strip() and not re.search(r"\b(nan|none)\b", card[key], re.I)


def test_proactive_signals():
    build = analyzer.build_proactive_signals
    assert not build(dict(upside=math.nan, free_cash_flow=None), {}, {}, {})
    assert not build(dict(upside=9.99, net_income=10, free_cash_flow=10), {}, {}, {})
    # Synthetic boundary cases independent of current market prices.
    for ticker, gap, cash in [("MSFT", 15, 130), ("AVGO", -15, 60), ("JPM", 0, None),
                              ("WMT", 10, 80), ("BE", -30, -20)]:
        metrics = dict(Ticker=ticker, upside=gap, net_income=100, free_cash_flow=cash)
        funds = dict(sentiment_signal="Strong Foreign Buying", net_fii_flow_usd=5e6)
        scan = dict(top_risks=[dict(topic="Supply chains", status="New")])
        cards = build(metrics, funds, {}, scan)
        assert_signal_cards(cards)
        assert len(cards) == (2 if ticker == "JPM" else 3)
        assert {4, 5} <= {card["target_tab"] for card in cards}
        assert_signal_cards(build(metrics, {}, dict(net_insider_usd=-2e6), {}))
    assert not build({}, {}, {}, dict(top_risks=[dict(topic="NaN", status="New")]))
    changes = [None, dict(topic="None", status="New"), dict(topic="Competition", status="Escalated")]
    cards = build({}, {}, {}, dict(top_risks=changes))
    assert_signal_cards(cards)
    assert len(cards) == 1 and cards[0]["target_tab"] == 4 and "Competition" in cards[0]["detail"]
    assert not build({}, dict(sentiment_signal="Strong Foreign Buying", net_fii_flow_usd=-5e6), {}, {})


def test_research_status():
    peers = ([{}, {"Trailing P/E": 20}, {"Trailing P/E": math.nan}], ["Trailing P/E"], {})
    with patch.object(ui.st, "html") as render:
        for scan, expected in [({}, "changes not scanned yet"), (dict(notice="No filing"), "unavailable"),
                               (dict(top_risks=[], risk_notice="Missing Item 1A"), "partially scanned"),
                               (dict(top_risks=[], top_opportunities=[]), "ready")]:
            ui.research_status(dict(price=100, financials=[{}]), scan, peers)
            html = render.call_args.args[0]
            assert f"Data loaded · 1 rival ranked · 10-K {expected}" in html
        failure = []
        fetch.safe("SEC EDGAR filings", lambda: 1 / 0, [], failure)
        for forms, issues, expected in [
                (["20-F", "6-K"], [], "files 20-F, not a 10-K"), ([], [], "no SEC filings found"),
                ([], failure, "SEC filings unavailable"), (["8-K", "10-K"], [], "10-K changes not scanned yet"),
                (["8-K"], [], "10-K changes not scanned yet")]:  # A busy filer's 10-K can fall off the recent list.
            ui.research_status(dict(price=100, filings=[dict(form=f) for f in forms], issues=issues), {}, peers)
            assert expected in render.call_args.args[0], render.call_args.args[0]
        ui.research_status({}, {}, peers)
        assert "Data unavailable" in render.call_args.args[0]


def test_session_notes():
    first, second = {}, {}
    with patch.object(ui.st, "session_state", first):
        ui.save_note("MSFT", "First")
        ui.save_note("BE", "Watch margins →")
        ui.save_note("MSFT", "")
        assert first["thesis_notes"] == {"BE": "Watch margins →"}
    with patch.object(ui.st, "session_state", second):
        assert second.get("thesis_notes", {}) == {}
    assert not hasattr(ui, "NOTES_PATH")


def test_pence_alignment():
    raw = dict(currency="GBp", currentPrice=537.0, targetMeanPrice=576.0, fiftyTwoWeekHigh=622.5,
               forwardEps=.345, dividendRate=.15, marketCap=33e9)
    out = fetch.pence_to_pounds(raw)
    assert out["currency"] == "GBP" and out["quoted_in_pence"]
    assert (out["currentPrice"], out["targetMeanPrice"], out["fiftyTwoWeekHigh"]) == (5.37, 5.76, 6.225)
    # Yahoo already reports these in pounds.
    assert (out["forwardEps"], out["dividendRate"], out["marketCap"]) == (.345, .15, 33e9)
    assert math.isclose(out["dividendRate"] / out["currentPrice"] * 100, 2.793, abs_tol=.001)
    assert raw["currentPrice"] == 537.0
    dollars = dict(currency="USD", currentPrice=10.0)
    assert fetch.pence_to_pounds(dollars) is dollars
    with patch.object(fetch, "yahoo_quote", return_value=raw):
        assert fetch.quote("TSCO.L", [])["currentPrice"] == 5.37


def test_unsupported_tickers():
    for kind in ("CRYPTOCURRENCY", "INDEX", "CURRENCY", "FUTURE"):
        assert fetch.unsupported_reason(dict(quoteType=kind, price=100.0)).startswith("Not supported")
    assert fetch.unsupported_reason(dict(quoteType=None, price=None)).startswith("Ticker not found")
    for kind in ("EQUITY", "ETF", "MUTUALFUND"):
        assert not fetch.unsupported_reason(dict(quoteType=kind, price=10.0))
    assert not fetch.unsupported_reason(dict(price=10.0))


def test_dcf_source_wording():
    dcf = dict(status="ok", base_fcf=4.7e9, discount_rate_wacc=9.0, projection_growth_rate=2.0, terminal_growth_rate=2.5)
    data = dict(currency="USD", sector="Industrials", fcf_from_quote=True, ttm_fcf=4.7e9, ttm_cfo=4.012e9,
                ttm_period_end="2026-09-30", financials=[],
                ttm_statement=dict(cfo=4.012e9, capex=-4.005e9, reported_fcf=7e6, fiscal_date="2026-09-30"))
    note = model.capex_note(data, dcf)
    assert "lower figure" not in note and "$4.7B" in note
    line = model.dcf_inputs_line(data, dcf)
    assert "period not stated" in line and "to 2026-09-30, a different source" in line
    assert "lower figure" in model.capex_note(data, dict(dcf, base_fcf=7e6))


def test_risk_heading():
    release = dict(source_label="Official SEC Earnings Release", has_qa=False)
    assert ui.risk_heading(release) == "Key risks from release"
    assert ui.risk_heading(dict(release, source_label=ui.earnings.TRANSCRIPT)) == "Key risks from transcript"
    assert ui.risk_heading(dict(source_label=ui.earnings.TRANSCRIPT, has_qa=True)) == "Risks and analyst pushback"


def test_walkthrough():
    row = dict(fiscal_date="2025-12-31", revenue=6863200000., operating_margin_pct=21.4,
               cfo=2e9, capex=500e6)
    data = dict(ticker="TEST", currency="USD", financial_currency="USD", financials=[row],
                price=100, shares_outstanding=1e8, total_cash=0, total_debt=0,
                forensics=dict(piotroski_criteria={}), issues=[])
    view = ui.display_table(ui.annual_statements(data)).set_index("Metric").iloc[:, 0]
    assert view["Revenue"] == "$6.9B" and view["Operating margin"] == "21.4%"
    assert view["Capital spending"] == "$500.0M"
    with patch.object(ui, "st") as st:
        ui.statement_cards(data, analyzer.statement_periods(data))
        markup = "".join(call.args[0] for call in st.html.call_args_list)
        assert 'class="summary"' in markup and "$6.9B" in markup and "Free cash flow" in markup
        years = [dict(row, assets=1e9, net_income=-1e8, shares=14.53e9), dict(shares=14.77e9)]
        ui.piotroski_card(fetch.forensic(years, None), "USD", years)
        tests = st.html.call_args.args[0]
        assert "-10.00% (target: &gt; 0%)" in tests
        assert "$2.0B (target: &gt; $0)" in tests
        assert "14.53B vs. 14.77B shares" in tests
        assert ui.share_comparison(25.42e6, 28e6) == "25.42M vs. 28.00M shares"
        assert ui.share_comparison(7.427e9, 7.434e9) == "7.427B vs. 7.434B shares"
        assert tests.count('class="health-test ') == 9
        assert all(f"<b>{status}</b>" in tests for status in ("PASS", "FAIL", "N/A"))
    empty = analyzer.scan(None, dict(data, business_summary="The company makes chairs."))
    assert empty["score"] is None
    assert analyzer.scan(None, dict(data, filing_excerpts={"Item 1": "growth"}))["score"] == 100
    with patch.object(ui, "st") as st, patch.object(ui, "financial_history", st.history), \
            patch.object(ui, "piotroski_card", st.checklist):
        ui.financials(data)
        # The chart stays open. The checklist waits inside a closed, labelled section.
        assert [call[0] for call in st.mock_calls if "__" not in call[0]] == ["container", "history", "expander", "checklist"]
        assert [(call.args[0], call.kwargs) for call in st.expander.call_args_list] == [
            ("Piotroski financial health checklist", {})]
    with patch.object(ui, "st") as st:
        st.session_state = {"TEST_forward_growth": -5.0}
        base = analyzer.prepare_snapshot(data, rates=model.default_dcf_rates(data))
        custom = analyzer.prepare_snapshot(base, rates=ui.valuation_inputs(base))
        assert custom["headline"]["fair"] != base["headline"]["fair"]
        for key in ("fair", "upside"):
            assert base["headline"][key] == analyzer.headline_valuation(data)[key]


def test_health_and_cash_coverage():
    prior = dict(assets=100, net_income=5, revenue=50, gross_profit=10, long_term_debt=20,
                 current_assets=30, current_liabilities=20, shares=10)
    latest = dict(prior, net_income=10, cfo=12, revenue=60, gross_profit=20,
                  long_term_debt=10, current_assets=40)
    def health(row):
        return fetch.forensic([row, prior], None)["financial_health"]

    full = health(latest)
    assert full["score"] == full["max_score"] == 9
    for field in latest:
        for missing in (None, math.nan):
            partial = health(dict(latest, **{field: missing}))
            assert partial["unavailable_tests"] and not partial["failed_tests"]
            assert partial["score"] == partial["max_score"] == 9 - len(partial["unavailable_tests"])
    assert health(dict(latest, cfo=0))["score"] == 7
    assert health({})["max_score"] == 0
    partial = fetch.forensic([dict(latest, current_assets=None, gross_profit=None), prior], None)
    assert partial["piotroski_assessed"] == 7
    assert analyzer.kpi_statuses(dict(partial, piotroski_passed=4), None)[0] == "Healthy"

    info = dict(freeCashflow=127006000000, operatingCashflow=140000000000)
    for row, expected in [({"Free Cash Flow": 0, "cfo": 10, "capex": -3}, 0),
                          ({"cfo": 10, "Capital Expenditures": -3}, 7),
                          ({"reported_fcf": math.nan}, info["freeCashflow"])]:
        metrics = analyzer.canonical_metrics(dict(financials=[row], info=info))
        assert metrics["free_cash_flow"] == metrics["current_fcf"] == expected
        assert metrics["cash_flow_strength"]
    assert analyzer.canonical_metrics(dict(info=dict(operatingCashflow=10)))["cash_flow_strength"] == "Positive OCF"
    assert analyzer.canonical_metrics({})["cash_flow_strength"] is None


def test_statement_periods():
    dates = ["2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31"]
    income = pd.DataFrame([[40, 30, 20, 10], [8, 3, 2, 1], [5, 4, 3, 2]],
                          index=["Total Revenue", "Operating Income", "Net Income"], columns=dates)
    cash = pd.DataFrame([[1, 2, 3, 4], [-1, -1, -1, -1]],
                        index=["Operating Cash Flow", "Capital Expenditure"], columns=dates[::-1])
    balance = pd.DataFrame([[90, 80, 70, 60]], index=["Total Assets"], columns=dates)
    rows = fetch.statement_records(income, cash, balance, quarterly=True)
    ttm = fetch.trailing_statement(rows)
    assert rows[0]["cfo"] == 4 and ttm["assets"] == 90
    assert ttm["revenue"] == 100 and ttm["net_income"] == 14 and model.free_cash_flow(ttm) == 6
    assert math.isclose(ttm["operating_margin_pct"], 14)
    data = dict(financials=[dict(fiscal_date="2025-12-31", revenue=80)],
                quarterly_financials=rows, ttm_statement=ttm, currency="USD")
    assert list(ui.display_table(ui.annual_statements(data))) == ["Metric", "FY 2025", "TTM (Q3 '26)"]
    assert list(analyzer.statement_periods(data, True)) == ["Q3 2026", "Q2 2026", "Q1 2026", "Q4 2025"]
    rows[1]["cfo"] = None
    assert fetch.trailing_statement(rows)["cfo"] is None
    assert fetch.trailing_statement(rows[:3]) is None
    notes = []
    gap = fetch.trailing_statement(rows[:3] + [dict(rows[-1], fiscal_date="2025-09-30")], notes=notes)
    assert gap["revenue"] == 100 and notes and "revenue" in notes[-1]
    # A missing CFO must not suppress revenue, balance snapshots or provider FCF.
    direct = [dict(fiscal_date=dates[0], revenue=112, reported_fcf=42)]
    mixed = fetch.trailing_statement(rows, direct, {"operatingCashflow": 55})
    assert mixed["revenue"] == 112 and mixed["cfo"] == 55 and mixed["net_income"] == 14
    assert fetch.statement_fcf(mixed) == 42 and mixed["assets"] == 90
    older = dict(rows[-1], fiscal_date="2025-09-30", cfo=11)
    assert fetch.trailing_statement(rows + [older])["cfo"] == 18
    sparse = fetch.statement_records(None, cash, balance.iloc[:, :1], quarterly=True)
    assert len(sparse) == 4 and fetch.trailing_statement(sparse)["cfo"] == 10
    quotes = fetch.trailing_statement([], info=dict(mostRecentQuarter=1790726400, totalRevenue=50,
                                                   netIncomeToCommon=10, freeCashflow=0, operatingCashflow=12))
    assert quotes["fiscal_date"] == dates[0] and quotes["revenue"] == 50 and quotes["net_income"] == 10
    assert fetch.statement_fcf(quotes) == 0 and quotes["cfo"] == 12
    data.update(quarterly_financials=rows[:3], ttm_statement=None)
    assert list(analyzer.statement_periods(data)) == ["FY 2025"]
    assert len(analyzer.statement_periods(data, True)) == 3


def test_earnings_summary():
    from io import BytesIO
    from reportlab.pdfgen.canvas import Canvas
    import earnings_summary as earnings

    text = ("Revenue increased 10% thanks to new customers. We expect next quarter sales of $15 million. "
            "Costs remain a headwind for the next quarter.")
    with patch.object(earnings, "gemini_api_key", return_value=""), patch.object(earnings, "gemini_json") as api:
        result = earnings.summarize_earnings_call("TEST", text, earnings.SEC_LABEL)
        assert "GEMINI_API_KEY" in result["error_message"] and "$15 million" in result["guidance"]
        assert result["takeaways"] and result["risks_and_qa"] and not result["tone"]
        api.assert_not_called()
    with patch.object(earnings, "gemini_api_key", return_value="test"), patch.object(
            earnings, "gemini_json", side_effect=RuntimeError("429")):
        result = earnings.summarize_earnings_call("TEST", text, earnings.TRANSCRIPT)
        assert "429" in result["error_message"] and result["source_label"] == earnings.TRANSCRIPT
    index = """<table><tr><td>2</td><td>Slides</td><td><a href="slides.htm">slides</a></td><td>EX-99.2</td></tr>
               <tr><td>3</td><td>Press release</td><td><a href="release.htm">release</a></td><td>EX-99.1</td></tr></table>"""
    assert earnings.release_exhibit(index, "folder/") == "folder/release.htm"
    assert earnings.release_text("<style>bad</style><p>Sales rose.</p>", "a.htm") == "Sales rose."
    assert len(earnings.source_excerpt("A" * 35000 + "Analyst questions")) <= 25000
    assert "Analyst questions" in earnings.source_excerpt("A" * 35000 + "Analyst questions")
    buffer = BytesIO()
    pdf = Canvas(buffer)
    pdf.drawString(50, 750, "Test management transcript")
    pdf.save()
    assert "Test management transcript" in earnings.pdf_text(buffer.getvalue())
    cache = {}
    with patch.object(earnings, "fetch_earnings_release") as fetch_release, patch.object(
            earnings, "summarize_earnings_call", return_value={"error_message": ""}) as summarize:
        key = ui.earnings_analysis("TEST", text, None, cache)
        assert ui.earnings_analysis("TEST", text, None, cache) == key
        summarize.assert_called_once_with("TEST", text, earnings.TRANSCRIPT)
        fetch_release.assert_not_called()
        assert ui.earnings_analysis("OTHER", text, None, cache) != key
        fetch_release.return_value = dict(text=text, filing_date="2026-10-10", url="https://www.sec.gov/")
        with patch.object(earnings, "sec_user_agent", return_value="configured"):
            for _ in range(2):
                assert ui.earnings_analysis("TEST", "", None, cache) == ("TEST", "2026-10-10")
        assert summarize.call_count == 3


def test_security_ranking():
    import json
    from pathlib import Path

    with patch.object(ui.st, "session_state", {}), patch.object(ui.st, "form") as form, \
            patch.object(ui.st, "selectbox", autospec=True) as picker:
        ui.live_search()
        form.assert_not_called()
        label, options = picker.call_args.args
        config = picker.call_args.kwargs
        assert label == "Security Search" and config["index"] is None and config["accept_new_options"]
        assert config["placeholder"] == "Search ticker or company name..."
        assert "AAPL — Apple Inc." in options and "NVDA — NVIDIA Corporation" in options
        with patch.object(ui, "select_ticker") as select, patch.object(ui, "verify_yahoo_symbol") as lookup:
            ui.st.session_state[config["key"]] = "JPM — JPMorgan Chase & Co."
            config["on_change"](*config["args"])
            select.assert_called_once_with("JPM")
            lookup.assert_not_called()

    universe = json.loads(Path(__file__).with_name("sec_companies.json").read_text())
    for ticker in "VRT GE F C V BA MU CAT ON MSFT ABBV NVDA BRK-B TSM".split():
        assert ui.search_securities(f"  {ticker.lower()} ", universe)[0] == ticker, ticker
    for name, ticker in [("Vertiv", "VRT"), ("AbbVie", "ABBV"), ("Microsoft", "MSFT")]:
        assert ui.search_securities(name, universe)[0] == ticker, name
    sample = {"Z": "Everforth", "X": "AVRT", "Y": "New VRT Corp",
              "VRTZZ": "A", "VRTB": "B", "VRTA": "C", "VRT": "Vertiv"}
    assert ui.search_securities("vrt", sample) == ["VRT", "VRTA", "VRTB", "VRTZZ", "Y", "X"]
    assert ui.search_securities("vrt", sample, 1) == ["VRT"]
    assert not ui.search_securities(" ", sample)


def test_report_guardrails():
    from io import BytesIO
    from pypdf import PdfReader

    assert ui.fmt(-.04, "%", 1, True) == ui.fmt(-.04, "%", 1) == analyzer.format_peer_ratio(-.04, "Net Margin (%)") == "0.0%"
    dates = pd.bdate_range("2024-01-01", periods=520)
    close = pd.Series(range(1, 521), index=dates, dtype=float)
    with patch.object(fetch.yf, "Ticker") as provider:
        provider.return_value.history.return_value = close.to_frame("Close")
        prices = fetch.price_action(fetch.history("DEMO", []), close)
        assert provider.return_value.history.call_args.kwargs["period"] == "2y"
    expected = close.rolling(200).mean().loc[dates[-1] - pd.DateOffset(years=1):]
    assert prices["history"]["SMA 200"].equals(expected) and expected.notna().all()

    def render(data):
        pages = PdfReader(BytesIO(analyzer.research_pdf(data))).pages
        assert len(pages) == 3
        content = [page.extract_text() for page in pages]
        assert all(f"Page {i} of 3" in text for i, text in enumerate(content, 1))
        text = " ".join(" ".join(content).split())
        assert not re.search(r"FY unkn|[+-]0\.0%|\$\s+\d", text)
        return text

    base = dict(ticker="DEMO", name="Example Inc.", currency="USD", price=100,
                peers=[{"Ticker": "OTHER", "Debt / Equity": 1, "Trailing P/E": 20, "EV/EBITDA": 10}])
    assert "FY N/A" in render(base)
    text = render(dict(base, forward_eps=15, peers=[{"Ticker": "OTHER", "Forward P/E": 20}], analyst_targets={"mean": 110}))
    assert text.count("Valuation estimates are widely split across methods") == 1 and "estimates are widely split" in text
    assert "Comps 60.00%" in text and "Comps $300.00" in text and "HOLD · Low conviction" in text
    assert " ".join(model.WEIGHTING_RULE.split()) in text
    assert all(ui.signed_percent(v) == "0.0%" for v in (-.04, 0, .04))
    assert ui.signed_percent(.06) == "+0.1%"
    reit = dict(base, industry="Retail REIT", price=115.27, dividend_rate=5.66,
                analyst_targets={"mean": 115.28}, financials=[dict(revenue=100, net_income=20)],
                peers_resolved=True, peers=[{"Ticker":"OTHER", "Net Margin (%)": 30}])
    text = render(reit)
    assert all(item in text for item in ("$115.27", "$5.66", "FFO/AFFO", "0.0%", "Strong net margin"))
    assert "Thinner profit margins" not in text
    adr = dict(base, financial_currency="EUR", market_cap=120, ttm_revenue=60,
               comparison_metrics={"P/S": .4})
    assert analyzer.rival_scorecard(adr)[0][0]["P/S"] is None
    assert analyzer.rival_scorecard(dict(adr, fx_to_quote_currency=.5))[0][0]["P/S"] == 4
    fallback = dict(base, comparison_metrics={"EV/EBITDA": 25, "P/S": 8},
                    peers=[{"Ticker": "A", "EV/EBITDA": 10, "P/S": 4}, {"Ticker": "B", "P/S": 6}])
    brief = analyzer._brief(fallback)
    assert "P/S" in brief["peers"][1] and "EV/EBITDA" not in brief["peers"][1]
    assert "Higher P/S than peers" in dict(brief["swot"]["weaknesses"])
    assert "EV/EBITDA" not in str(brief["swot"])
    trailing = dict(base, trailing_eps=3, analyst_targets={"mean": 20})
    assert model.compute_blended_fair_value(trailing)["components"][1]["value"] == 60
    for data, flagged in [(trailing, True), (dict(trailing, trailing_eps=3.01), False)]:
        blend = model.compute_blended_fair_value(data, None, flagged)
        assert blend["components"][1]["weight"] == 0 and blend["blended_fair_value"] == 20
    forward = dict(trailing, forward_eps=4, peers=[{"Forward P/E": 20}])
    assert model.compute_blended_fair_value(forward, None, True)["components"][1]["value"] == 80
    assert analyzer.fiscal({"fiscal_date": "unknown"}) == "FY N/A"
    for ratio in (1, 1.1, 1.2):
        stock = dict(base, financials=[dict(equity=100, true_debt_to_equity=ratio)],
                     trailing_pe=19, ev_ebitda=12)
        flags = dict(analyzer.build_swot_analysis(stock)["weaknesses"])
        assert ("Higher leverage" in flags) == (ratio > 1.1), flags
        assert "Premium to peers" not in flags and "Higher EV/EBITDA than peers" in flags
    assert "Deep drawdown" in dict(analyzer.build_swot_analysis(dict(base, price_action={"drawdown_pct": -35}))["weaknesses"])
    assert fetch.comparable_ev(dict(currency="USD", financialCurrency="EUR", enterpriseToEbitda=5)) is None
    assert fetch.comparable_ev(dict(currency="USD", financialCurrency="USD", enterpriseValue=10,
                                    ebitda=10, trailingPE=35), foreign=True) is None
    fund = dict(base, quoteType="ETF", dividend_rate=2, dividend_yield_pct=3, price_action=prices)
    text = render(fund)
    assert "Exchange-Traded Fund (ETF)" in text and "Composite N/A" in text and "2.00%" in text
    assert "individual equities" in text and all(word not in text for word in
            ("Peer comparison", "OTHER", "Strengths", "Weaknesses", "Executive thesis", "profitability"))


def test_one_cash_verdict():
    def snapshot(sector="Technology", net=100, cfo=150, capex=100):
        row = dict(fiscal_date="2025-12-31", revenue=1000, net_income=net, assets=1000,
                   equity=500, cfo=cfo, capex=capex)
        return analyzer.prepare_snapshot(dict(price=100, sector=sector, financials=[row] if net is not None else []))

    def labels(data):
        cards = analyzer.build_proactive_signals(data["canonical_metrics"], {}, {}, {})
        swot = analyzer.build_swot_analysis(data) if data["financials"] else {}
        return (data["canonical_metrics"]["cash_flow_strength"],
                [c["headline"] for c in cards if c["tag"] == "Cash flow"],
                [d["short_label"] for d in analyzer.build_top_drivers(data)
                 if "cash" in d["short_label"].lower() or d["short_label"] == "Losing money"],
                [lead for lead, _ in swot.get("strengths", []) + swot.get("weaknesses", [])
                 if lead in ("Cash shortfall", "Cash backs earnings")])

    backed = ("Cash-backed", "Profit backed by cash")
    for kwargs, strength, card, driver, swot in [
            (dict(), backed[0], ["Heavy capital spending"], [backed[1]], []),
            (dict(cfo=250), backed[0], ["Cash tops profit"], [backed[1]], ["Cash backs earnings"]),
            (dict(cfo=20, capex=10), "Accrual-heavy", ["Cash trails profit"], ["Cash trails profit"], []),
            (dict(cfo=20), "Negative FCF", ["Cash trails profit"], ["Cash shortfall"], ["Cash shortfall"]),
            (dict(net=-100, cfo=50, capex=10), "Net Loss", [], ["Losing money"], []),
            (dict(net=None), None, [], [], []),
            (dict(sector="Financial Services", cfo=-500), "Not used for financials", [], [], [])]:
        assert labels(snapshot(**kwargs)) == (strength, card, driver, swot), (kwargs, labels(snapshot(**kwargs)))
    bank = snapshot("Financial Services", cfo=-500)
    assert ui.kpi_statuses(dict(piotroski_assessed=0, piotroski_passed=0,
                                accrual_flag="Not used for financials"), None)[1] is None
    assert "more cash than it brings in" not in analyzer.build_executive_thesis(bank)["thesis_text"]


def test_conviction_spread_cap():
    data = analyzer.prepare_snapshot(dict(price=100, sector="Technology", analyst_targets={"mean": 150},
        financials=[dict(fiscal_date="2025-12-31", revenue=1000, net_income=200, assets=1000, equity=500)]))
    data["headline"].update(price=100, fair=150, upside=50, is_cashflow_outlier=False,
                            valuation_gap_pct=None, financial_health_ratio=None)
    data["canonical_metrics"].update({"current_net_margin": 20, "Rev Growth YoY (%)": 15})
    for agreement, expected in [("Estimates are close", "High conviction"),
                                ("Estimates differ a little", "High conviction"),
                                ("Estimates are far apart", "Moderate conviction")]:
        data["headline"]["agreement_level"] = agreement
        thesis = analyzer.build_executive_thesis(data)
        assert (thesis["stance"], thesis["conviction_label"]) == ("BUY", expected), (agreement, thesis)
    # The cap never raises a lower conviction.
    data["canonical_metrics"]["cash_flow_strength"] = "Accrual-heavy"
    assert analyzer.build_executive_thesis(data)["conviction_label"] == "Low conviction"
    # The wording comes from the blend's own 35% threshold.
    for consensus, expected in [(135, False), (200, True)]:
        blend = model.compute_blended_fair_value(dict(price=100, analyst_targets={"mean": consensus}), 100)
        assert (blend["agreement_level"] == model.ESTIMATES_FAR_APART) is expected, blend


def test_financial_conviction_ignores_cash_checks():
    criteria = {"Positive ROA": True, "Positive operating cash flow": False, "Improving ROA": False,
                "Cash flow exceeds net income": False, "Declining long-term debt / assets": True,
                "Improving current ratio": None, "No increase in annual shares": True,
                "Improving asset turnover": False}
    # 3 of 7 overall, 3 of 5 without the two cash checks.
    for sector, expected in [("Financial Services", "Moderate conviction"), ("Technology", "Low conviction")]:
        data = analyzer.prepare_snapshot(dict(price=100, sector=sector, analyst_targets={"mean": 100},
            forensics=dict(piotroski_passed=3, piotroski_assessed=7, piotroski_criteria=criteria)))
        data["headline"].update(price=100, fair=100, upside=0, is_cashflow_outlier=False,
                                valuation_gap_pct=None, financial_health_ratio=3 / 7)
        thesis = analyzer.build_executive_thesis(data)
        assert (thesis["stance"], thesis["conviction_label"]) == ("HOLD", expected), (sector, thesis)
        assert data["forensics"]["piotroski_passed"] == 3 and data["forensics"]["piotroski_assessed"] == 7
    # Weak non-cash checks still lower a financial company.
    data = analyzer.prepare_snapshot(dict(data, sector="Banks", headline=None,
        forensics=dict(piotroski_passed=1, piotroski_assessed=7,
                       piotroski_criteria=dict(criteria, **{"Declining long-term debt / assets": False,
                                                            "No increase in annual shares": False}))))
    assert analyzer.build_executive_thesis(data)["conviction_label"] == "Low conviction"


def test_peer_outlier_hygiene():
    def rows(key, *values):
        return [{"Ticker": f"P{i}", key: v} for i, v in enumerate(values)]

    for key, ceiling in {"Forward P/E": 100, "Trailing P/E": 100, "EV/EBITDA": 50,
                         "P/FCF": 100, "EV/Sales": 30}.items():
        kept, dropped = model.screen_peers(rows(key, 0, -3, None, ceiling, ceiling + .1), key)
        assert kept == [ceiling] and [v for _, v in dropped] == [0, -3, ceiling + .1]
        assert model.peer_values(rows(key, 10, ceiling + 1), key) == []
        assert model.peer_values(rows(key, 10, 12, ceiling + 1), key) == [10, 12]
        assert model.peer_values(rows(key, 10), key) == [10]
    # Survivors keep the 45x cap. Extremes are dropped instead of counting as 45x.
    found = {}
    peers = rows("Forward P/E", 20, 80, 101.5, 156.2)
    assert model.peer_fair_value(dict(peers=peers, forward_eps=2), excluded=found)[0] == 2 * (20 + 45)/2
    assert found == {"Forward P/E": [("P2", 101.5), ("P3", 156.2)]}
    blend = model.compute_blended_fair_value(dict(peers=peers, forward_eps=2, price=50))
    assert blend["peer_exclusions"] == found
    note = model.peer_exclusion_note(found, analyst=True)
    assert note.startswith("Excluded from peer median") and "P2 101.5×" in note and "above 100×" in note
    assert model.peer_exclusion_note(found).startswith("Left out")
    assert not model.peer_exclusion_note({})
    assert "for the Trailing P/E median, so it is" in model.peer_exclusion_note(found, ["Trailing P/E"])
    assert "Trailing P/E and EV/EBITDA medians, so they are" in model.peer_exclusion_note(found, ["Trailing P/E", "EV/EBITDA"])
    table = [{"Ticker": "A", "Trailing P/E": 20}, {"Ticker": "B", "Trailing P/E": 22},
             {"Ticker": "C", "Trailing P/E": 240}]
    _, medians = analyzer.compute_peer_winners_and_averages({}, table)
    assert medians["Trailing P/E"] == 21
    assert analyzer.compute_peer_winners_and_averages({}, table[1:])[1]["Trailing P/E"] is None


def test_capex_and_dcf_inputs():
    year = dict(cfo=100, capex=-40, fiscal_date="2025-12-31")
    data = dict(currency="USD", financials=[year]*3, ttm_fcf=20, ttm_period_end="2026-09-30",
                ttm_statement=dict(cfo=100, capex=-80))
    dcf = dict(status="ok", base_fcf=20, discount_rate_wacc=9.5, projection_growth_rate=15,
               terminal_growth_rate=2.5, normalized=False)
    note = model.capex_note(data, dcf)
    assert "80% of operating cash flow (3-year average 40%)" in note and "starts from this lower" in note
    assert "No DCF" in model.capex_note(data, {"status": "unavailable"})
    assert model.capex_intensity(dict(data, ttm_statement=dict(cfo=100, capex=-50)))["heavy"]
    assert not model.capex_note(dict(data, ttm_statement=dict(cfo=100, capex=-49)), dcf)
    assert not model.capex_intensity(dict(data, ttm_statement={}, financials=[]))
    for skipped in (dict(sector="Financial Services"), dict(quoteType="ETF")):
        assert not model.capex_note(dict(data, **skipped), dcf)
    line = model.dcf_inputs_line(data, dcf)
    assert "WACC 9.50%" in line and "Operating cash flow $100.00 − CapEx $80.00" in line
    quoted = model.dcf_inputs_line(dict(data, fcf_from_quote=True, ttm_fcf=30), dict(dcf, base_fcf=30))
    assert "Yahoo quote" in quoted and "− CapEx" not in quoted
    median = model.dcf_inputs_line(data, dict(dcf, normalized=True, base_fcf=60))
    assert "multi-year median" in median and "− CapEx" not in median
    assert not model.dcf_inputs_line(data, {"status": "unavailable"})


def offline():
    test_stance_sync()
    test_unusual_swings()
    test_price_risk_fallback()
    test_peer_outlier_hygiene()
    test_capex_and_dcf_inputs()
    test_financial_conviction_ignores_cash_checks()
    test_one_cash_verdict()
    test_conviction_spread_cap()
    test_report_guardrails()
    test_security_ranking()
    test_earnings_summary()
    test_statement_periods()
    test_health_and_cash_coverage()
    test_proactive_signals()
    test_research_status()
    test_session_notes()
    test_pence_alignment()
    test_unsupported_tickers()
    test_dcf_source_wording()
    test_risk_heading()
    test_walkthrough()
    test_bank_peers()
    test_forward_pe()
    test_smart_money_verdict()
    test_dollar_of_sales()
    test_implied_growth()
    test_peer_selection()
    test_peer_markets()
    test_curated_peers()
    test_peer_fallbacks()
    test_ampersand_tickers()
    test_verdict_card_is_clean()
    test_display_polish()
    test_peer_editor()
    test_fund_sections()
    test_sticky_quote_bar()
    test_active_filers()
    test_manager_display_and_export()
    test_canonical_peers()
    test_signed_flows_and_titles()
    test_peer_navigation()
    test_report_consistency()
    test_thesis_warnings()
    test_swot_and_thesis_by_type()
    test_thesis_wording()
    test_quote_failures()
    test_peer_burst()
    test_missing_yahoo_quote()
    test_risk_themes()
    test_valuation_context()
    test_size_and_rival_rules()
    test_blend_transparency()
    test_blended_fair_value()
    test_outlier_damping()
    test_cashflow_outliers()
    test_gap_and_gates()
    test_turnaround_breakout()
    test_high_growth()
    test_capex_fade()
    test_fair_value_models()
    test_scorecard()
    test_fair_value_rule()
    test_universal_guards()
    test_export_edges()
    test_annual_discovery()
    test_filing_brief()
    test_sparse_and_stress()
    test_peer_winners()
    check_search()
    for bad in (None, float("nan"), float("inf"), -float("inf")):
        assert model.fmt_currency(bad) == "N/A", "invalid currency"
    assert model.fmt_currency(-2) == "-$2.00" and ui.compact(-2e9, True) == "-$2.0B", "sign"
    for net, capex, label in [(10, -25, "Negative FCF"), (10, 20, "Negative FCF"),
                              (-5, 1, "Net Loss"), (10, -1, "Cash-backed"), (110, None, None)]:
        row = dict(fiscal_date="2025-12-31", revenue=100, gross_profit=60, operating_income=30,
                   net_income=net, assets=100, cfo=20, capex=capex, rd=5)
        fetch.income_breakdown(row)
        facts = fetch.forensic([row], 100)
        assert facts["accrual_flag"] == label, f"cash gate {label}"
        assert facts["piotroski_values"]["Cash flow exceeds net income"] == (20, net)
        data = dict(financials=[row], free_cash_flow=999, shares_outstanding=1, price=1,
                    total_cash=0, total_debt=0, currency="USD", financial_currency="USD")
        result = model.run_forward_dcf(data, .1, .095, .03)
        if label == "Negative FCF":
            with patch.object(ui, "st") as st:
                st.columns.return_value = [st.container() for _ in range(3)]
                ui.valuation_sensitivity(data, False)
                st.columns.assert_called_once_with(3)
                st.segmented_control.assert_not_called()
                st.slider.assert_not_called()
        assert (result["status"] == "ok") == (capex is not None and abs(capex) < 20), "stale FCF"
    with patch.object(risk_diff, "_history", return_value={"recent": {"form": ["20-F"]}}):
        assert "20-F" in risk_diff.compare_risk_factors("TSM", 1)["notice"], "foreign filing"


def check_filing_links(result):
    from urllib.parse import urlsplit
    for row in result["trades"] + result["notices"]:
        path = urlsplit(row["filing_url"]).path
        assert path.endswith((".htm", ".html")) or (
            path.endswith(".xml") and re.search(r"/xsl[^/]*/[^/]+[.]xml$", path)
        ), path


def check_insiders(ticker):
    result = tracker.insider_activity(ticker)
    assert not result.get("error") and not result["unavailable"], result.get("warnings")
    clean(result)
    check_filing_links(result)
    funds = ui.fii.get_fii_summary(ticker)
    verdict = analyzer.build_smart_money_verdict(result, funds)
    assert verdict["sentence"].count(".") == 1 and verdict["headline"]
    assert not re.search(r"\b(nan|none)\b", str(verdict), re.I)
    rows = result["trades"]
    for key, code in (("total_bought_usd", "P"), ("total_sold_usd", "S")):
        expected = math.fsum(r["total_value_usd"] for r in rows if r["transactionCode"] == code)
        assert math.isclose(result[key], expected, abs_tol=.005)
    assert math.isclose(result["net_activity_usd"], result["total_bought_usd"] - result["total_sold_usd"], abs_tol=.005)
    clean(model.fmt_currency(result["net_activity_usd"], compact=True))
    if ticker == "TSM":
        assert "20-F" in " ".join(result["warnings"])


def insider_fixtures():
    xml = "<ownershipDocument><aff10b5One>true</aff10b5One><reportingOwner/>"
    for code, price in zip("PSAFMGGA", [10, 30, 99, 99, 99, 99, 0, None]):
        cost = "" if price is None else f"<transactionPricePerShare><value>{price}</value></transactionPricePerShare>"
        xml += f"""<nonDerivativeTransaction>
        <transactionCoding><transactionCode>{code}</transactionCode></transactionCoding>
        <transactionAmounts><transactionShares><value>2</value></transactionShares>{cost}</transactionAmounts>
        </nonDerivativeTransaction>"""
    rows = tracker.parse_form4(xml + "</ownershipDocument>", "2026-12-01")
    assert all(r["is_routine"] and r["is_scheduled_10b5_1"] for r in rows[2:])
    assert all(r["total_value_usd"] == 0 for r in rows[-2:])
    result = tracker.summarize(rows)
    assert "scheduled trading plans" in analyzer.build_smart_money_verdict(result, {})["sentence"]
    assert result["net_activity_usd"] == -40 and result["buyers_count"] == result["sellers_count"] == 1
    clean([rows, result, model.fmt_currency(result["net_activity_usd"], compact=True)])
    recent = dict(form=["20-F", "144"], filingDate=[tracker.date.today().isoformat()] * 2,
                  accessionNumber=["1", "2"], primaryDocument=["annual.htm", "notice.xml"])
    with patch.object(tracker, "sec_cik", return_value=1), patch.object(
            tracker, "sec_json", return_value={"filings": {"recent": recent}}):
        foreign = tracker.insider_activity("TSM")
        check_filing_links(foreign)
        assert "20-F" in foreign["warnings"][0] and foreign["net_activity_usd"] == 0
        assert foreign["notices"][0]["label"] == "Proposed Sale (Form 144)"


    day = tracker.date.today().isoformat()
    recent = dict(form=["4", "4", "SC 13D"], filingDate=[day] * 3,
                  accessionNumber=["01-02", "03-04", "05-06"],
                  primaryDocument=["xslF345X05/a.xml", "b.xml", "xslOther/c.xml"])
    sample = xml.replace("<transactionCoding>", f"<transactionDate><value>{day}</value></transactionDate><transactionCoding>")
    with patch.object(tracker, "sec_cik", return_value=1), patch.object(
            tracker, "sec_json", return_value={"filings": {"recent": recent}}), patch.object(
            tracker, "sec_response") as fetch_xml:
        fetch_xml.return_value.content = (sample + "</ownershipDocument>").encode()
        result = tracker.insider_activity("TEST")
    base = "https://www.sec.gov/Archives/edgar/data/1/"
    assert {call.args[0] for call in fetch_xml.call_args_list} == {base+"0102/a.xml", base+"0304/b.xml"}
    assert {r["filing_url"] for r in result["trades"]} == {
        base+"0102/xslF345X05/a.xml", base+"0304/03-04-index.htm"}
    assert result["notices"][0]["filing_url"] == base+"0506/05-06-index.htm"
    check_filing_links(result)


def fii_fixtures():
    from io import BytesIO
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from zipfile import ZipFile
    import fii_tracker as fii
    from fii_classifier import classify_institution, US, SOVEREIGN_AND_GLOBAL_OVERRIDES

    for code in US:
        assert not classify_institution("1", code)["is_foreign"]
    for code in [f"A{i}" for i in range(10)] + ["B0", "Z4"]:
        result = classify_institution("1", code)
        assert (result["country_name"], result["region"]) == ("Canada", "North America")
    for code, country in zip("X0 I0 2M M0 U0 Q8 V8".split(),
                             ["United Kingdom", "France", "Germany", "Japan", "Singapore", "Norway", "Switzerland"]):
        assert classify_institution("1", code)["country_name"] == country
    for code in ("E9", "D0", "D8"):
        assert classify_institution("1", code)["is_offshore_fund"]
    assert classify_institution("1", None)["classification_source"] == "unknown"
    for cik in SOVEREIGN_AND_GLOBAL_OVERRIDES:
        info = classify_institution(cik, "NY")
        assert info["is_foreign"] and info["classification_source"] == "manual_override"
    assert classify_institution("0001374170", "NY")["country_name"] == "Norway"

    def archive(period, entries):
        stream = BytesIO()
        with ZipFile(stream, "w") as z:
            sub = "ACCESSION_NUMBER FILING_DATE SUBMISSIONTYPE CIK PERIODOFREPORT\n"
            cover = "ACCESSION_NUMBER FILINGMANAGER_NAME FILINGMANAGER_STATEORCOUNTRY AMENDMENTTYPE AMENDMENTNO\n"
            table = "ACCESSION_NUMBER NAMEOFISSUER CUSIP SSHPRNAMT VALUE PUTCALL FIGI\n"
            for i, (kind, rows) in enumerate(entries):
                sub += f"{i} 0{i+1}-AUG-2024 13F-HR{'/A' if i else ''} 123 {period}\n"
                cover += f"{i} Fund X0 {kind} {i}\n"
                for c, n, option in rows:
                    table += f"{i} Company {c} {n} {10*n} {option} FIGI{c}\n"
            for name, content in zip(["SUBMISSION", "COVERPAGE", "INFOTABLE"], [sub, cover, table]):
                z.writestr(name + ".tsv", content.replace(" ", "\t").replace("NEW\tHOLDINGS", "NEW HOLDINGS"))
        return stream.getvalue()

    first = archive("31-MAR-2024", [("", [("A", 99, "")]), ("RESTATEMENT", [("A", 2, ""), ("A", 3, ""),
                    ("A", 50, "PUT"), ("A", 50, "CALL")]), ("NEW HOLDINGS", [("B", 4, "")])])
    second = archive("30-JUN-2024", [("", [("B", 5, ""), ("C", 1, "")])])
    with TemporaryDirectory() as temp, patch.object(fii, "DB_PATH", Path(temp)/"test.db"), \
            patch.object(fii, "sec_response") as sec, patch("yfinance.Ticker") as stock, \
            patch.object(requests, "post") as post:
        from types import SimpleNamespace
        sec.side_effect = [SimpleNamespace(content=v) for v in
                           [b'<a href="13f2.zip"></a><a href="13f1.zip"></a>', first, second]]
        fii.ingest_13f_quarters(2)
        stock.return_value.isin = ""
        post.return_value.json.return_value = [{"data": [{"figi": "FIGIA"}]}]
        result = fii.get_fii_summary("abc", 100)
        assert result["history"][0]["ownership_percent"] == 5
        assert [r["fii_count"] for r in result["history"]] == [1, 0]
        assert [r["qoq_change_pp"] for r in result["history"]] == [None, -5]
        chart = ui.foreign_ownership_chart(result["history"])
        assert chart.data[0].marker.color[-1] == ui.THEME["text"]  # Neutral, whichever way the funds traded.
        assert list(chart.data[0].customdata[-1]) == ["-5.00 pp", "0"]
        assert chart.layout.yaxis.range == (0, 5 * 1.18)
        steady = [dict(quarter=q, ownership_percent=v) for q, v in (("2026Q2", 10.74), ("2026Q3", 10.13))]
        assert ui.foreign_ownership_chart(steady).layout.yaxis.range[0] == 0  # Small changes must look small.
        assert result["top_holders"][0]["action_type"] == "SOLD_OUT"
        assert result["fii_count"] == 0 and result["funds_selling_count"] == 1
        assert result["qoq_net_value_change_usd"] == -50
        assert ui.fii_move(-50) == "-$50.00" and "$-" not in ui.fii_move(-2e9)
        fii.get_fii_summary("ABC")
        assert post.call_count == 1
        for c, action in [("B", "ADDED"), ("C", "NEW")]:
            post.return_value.json.return_value = [{"data": [{"figi": "FIGI"+c}]}]
            assert fii.get_fii_summary(c)["top_holders"][0]["action_type"] == action

    # An original report mislabeled as an amendment still counts, and a withheld one is not a sale.
    with TemporaryDirectory() as temp, patch.object(fii, "DB_PATH", Path(temp)/"test.db"), \
            patch.object(fii, "_resolve", return_value="A"):
        periods, filings = set(), fii.defaultdict(dict)
        mislabeled = archive("30-JUN-2024", [("NEW HOLDINGS", [("A", 6, "")])])
        for content in (archive("31-MAR-2024", [("", [("A", 5, "")])]), mislabeled):
            with ZipFile(BytesIO(content)) as z:
                fii._read_archive(z, periods, filings, set())
        info = classify_institution("999", "Q8")
        filed = (fii._date("01-AUG-2024"), 0, "x")
        for quarter, shares in (("2024Q1", 50), ("2024Q2", 0)):
            filings["0000000999", quarter][filed] = (False, "Withheld Bank", info, {"A": ["Company", shares, shares]})
        with fii.closing(fii.sqlite3.connect(fii.DB_PATH)) as db:
            fii._save(db, periods, filings, set())
        result = fii.get_fii_summary("ABC", 100)
        assert [r["ownership_percent"] for r in result["history"]] == [5, 6]
        assert result["fii_ownership_percent"] == 6 and result["qoq_net_shares_change"] == 1
        # When the withheld holdings return, they are neither new buying nor part of the net flow.
        for quarter, shares in (("2024Q1", 0), ("2024Q2", 50)):
            filings["0000000999", quarter][filed] = (False, "Withheld Bank", info, {"A": ["Company", shares, shares]})
        with fii.closing(fii.sqlite3.connect(fii.DB_PATH)) as db:
            fii._save(db, periods, filings, set())
        result = fii.get_fii_summary("ABC", 100)
        assert result["qoq_net_shares_change"] == 1 and result["funds_buying_count"] == 1
        assert result["fii_ownership_percent"] == 56
        returned = next(h for h in result["top_holders"] if h["name"] == "Withheld Bank")
        assert returned["action_type"] is None and fii.holder_action(returned)[0] == "No comparison"
        filings["0000000999", "2024Q2"][filed] = (False, "Withheld Bank", info, {"A": ["Company", 0, 0]})
        filings["0000000123", "2024Q2"] = {filed: (False, "Fund", info, {"A": ["Company", 0, 0]})}
        with fii.closing(fii.sqlite3.connect(fii.DB_PATH)) as db:
            fii._save(db, periods, filings, set())
        assert fii.get_fii_summary("ABC", 100).get("history") == []


def run():
    rows = []
    for ticker in ["OFFLINE"] + ([] if "--offline" in sys.argv else (sys.argv[1:] or TICKERS)):
        try:
            if ticker == "OFFLINE":
                # A real key must never turn these into network calls, nor saved quotes change their results.
                # test_finnhub.py and test_yahoo_snapshot.py cover the fallbacks.
                with patch.object(fetch.finnhub, "api_key", return_value=""), patch.object(fetch, "snapshot_entry", return_value={}), \
                        patch("news_summary.gemini_api_key", return_value=""):
                    offline()
                insider_fixtures()
                fii_fixtures()
            else:
                if ticker in ("MSFT", "NVDA", "SPCX", "TSM", "AAPL", "JPM", "AVGO"):
                    check_insiders(ticker)
                try:
                    data = fetch.get_stock_data(ticker)
                except (requests.RequestException, ConnectionError, TimeoutError) as exc:
                    if ticker in PEER_ARCHETYPES:
                        raise
                    rows.append((ticker, "SKIP", f"WARNING {exc}"))
                    continue
                if not data["financials"] and not data["price"] and data["issues"]:
                    assert ticker not in PEER_ARCHETYPES, "cannot verify peers without live data"
                    rows.append((ticker, "SKIP", "WARNING no provider data"))
                    continue
                assert data["financials"], "missing annual statements"
                # The app reads the news points once and shares them with the PDF. Gemini may choose others if asked again.
                data["business_signals"] = analyzer.business_signals(data)
                check(data)
                v = analyzer.headline_valuation(data)
                snapshot = analyzer.prepare_snapshot(data)
                thesis = analyzer.build_executive_thesis(snapshot)
                assert thesis["upside_pct"] == v["upside"]
                if v["is_cashflow_outlier"]:
                    assert v["valuation_warning"] and thesis["conviction_label"] == "Low conviction"
                print(ticker, "anchors", v["components"], "blended_fair_value", ui.starter_price(v["estimated_fair_value"], data["currency"]),
                      "fair_value_upside", f"{v['upside']:+.2f}%" if v["upside"] is not None else "N/A",
                      "badge", analyzer.classify_valuation(v["upside"])["label"], "outlier", v["is_cashflow_outlier"],
                      "raw_dcf", v["raw_dcf_fair_value"], "valuation_method", v["valuation_method"], "DCF", v["dcf_fair_value"],
                      "rates", v["rates"], "base_fcf", v["dcf"].get("base_fcf"), "quote", data["price"], "FCF", data["free_cash_flow"],
                      "income", data["financials"][0].get("net_income"), flush=True)
                if ticker in ("MSFT", "COHR", "SPCX", "TSM", "JPM"):
                    scan = risk_diff.compare_risk_factors(ticker)
                    if ticker == "TSM":
                        assert "20-F" in scan.get("notice", "")
                        assert len(scan["filings"]) == 2 and all(f["form"] == "20-F" for f in scan["filings"])
                    elif ticker == "SPCX" and scan.get("notice"):
                        assert len(scan["filings"]) < 2, scan["notice"]
                        expected = "Only 1 annual 10-K" if scan["filings"] else "No annual 10-K"
                        assert scan["notice"].startswith(expected), scan["notice"]
                    else:
                        check_brief(scan)
                        assert scan["filings"][0]["period"] > scan["filings"][1]["period"]
                        if ticker == "JPM":
                            assert not scan["risk_notice"], scan["risk_notice"]
            rows.append((ticker, "PASS", ""))
        except Exception as exc:
            traceback.print_exc()
            rows.append((ticker, "FAIL", f"{type(exc).__name__} {exc}"))
    print("Ticker    Result  Details")
    for name, status, detail in rows:
        print(f"{name:9} {status:7} {detail}")
    return int(any(status == "FAIL" for _, status, _ in rows))


if __name__ == "__main__":
    sys.exit(run())
