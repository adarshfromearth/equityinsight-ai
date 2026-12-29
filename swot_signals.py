"""Rule-based weaknesses and threats that fill gaps left by the primary SWOT checks. No network access."""
from data_fetcher import statement_fcf, valid_peer_value
from dcf_model import HEAVY_CAPEX, capex_intensity, is_financial, number

ELEVATED_PE = 25
PREMIUM = 1.1  # Gaps under 10% are noise.
PEER_LAG = 3  # Percentage points below the peer median.


def skip_industrial(data):
    """Cash flow and leverage rules do not fit lenders, nor a company whose type is still unconfirmed."""
    from analyzer import sector_unconfirmed

    return is_financial(data.get("sector"), data.get("industry")) or sector_unconfirmed(data)


def is_reit(data):
    return "reit" in str(data.get("industry") or data.get("industryKey") or "").lower()


def is_bank(data):
    return "bank" in str(data.get("industry") or data.get("sector") or "").lower()


def same_currency(data):
    reporting = data.get("financial_currency")
    return not reporting or not data.get("currency") or reporting == data["currency"]


def net_debt_to_ebitda(data):
    """Negative when cash exceeds debt. None when a component is missing or EBITDA is not positive."""
    cash, debt = number(data.get("total_cash")), number(data.get("total_debt"))
    ebitda = number(data.get("ttm_ebitda"))
    if ebitda is None:
        ebitda = number(next(iter(data.get("financials") or []), {}).get("ebitda"))
    if None in (cash, debt) or not ebitda or ebitda <= 0:
        return None
    return (debt - cash) / ebitda


def equity_to_assets(row):
    equity, assets = number(row.get("equity")), number(row.get("assets"))
    return 100 * equity / assets if equity and assets and equity > 0 and assets > 0 else None


def payout_ratio(data):
    """Dividends over operating cash flow for REITs and over trailing earnings for everyone else."""
    rate = number(data.get("dividend_rate"))
    if not rate or rate <= 0 or not same_currency(data):
        return None
    if is_reit(data):
        cash = number(data.get("ttm_cfo"))
        if cash is None:
            cash = number(next(iter(data.get("financials") or []), {}).get("cfo"))
        shares = number(data.get("shares_outstanding"))
        return rate * shares / cash if cash and cash > 0 and shares else None
    eps = number(data.get("trailing_eps"))
    return rate / eps if eps and eps > 0 else None


def cash_runway(data, metrics):
    """Years of cash left at the current burn rate."""
    cash, fcf = number(data.get("total_cash")), number(metrics.get("current_fcf"))
    return cash / -fcf if cash is not None and cash >= 0 and fcf is not None and fcf < 0 else None


def dcf_value(data):
    parts = (data.get("headline") or {}).get("components") or []
    return next((p["value"] for p in parts if p["name"] == "DCF" and p.get("weight")), None)


def _has_market_data(data):
    return bool(data.get("financials")) or (number(data.get("price")) or 0) > 0


def _peer_pair(metrics, medians, key):
    value, typical = metrics.get(key), medians.get(key)
    return (number(value), typical) if typical is not None and valid_peer_value(value, key) else (None, None)


def fallback_weaknesses(data, metrics, medians, grades, taken=()):
    """Most serious first. `taken` holds leads the primary checks already raised."""
    financial = skip_industrial(data)
    reit = is_reit(data)
    years = data.get("financials") or []
    row, prior = (list(years[:2]) + [{}, {}])[:2]
    found = []

    def add(lead, detail):
        found.append((lead, detail))

    if is_bank(data):
        capital, before = equity_to_assets(row), equity_to_assets(prior)
        if capital is not None and before is not None and capital < before - .3:
            add("Thinner capital ratio", f"Equity slipped to {capital:.1f}% of assets from {before:.1f}%, leaving less room for loan losses.")
        elif capital is not None and capital < 10:
            add("Thin capital ratio", f"Equity funds only {capital:.1f}% of assets, so loan losses reach shareholders quickly.")

    spending = None if reit or financial else capex_intensity(data)
    if spending and spending["heavy"]:
        add("Heavy capital spending", f"CapEx takes {spending['share']:.0%} of operating cash flow, holding back free cash flow.")
    if not financial:
        now, before = (number(r.get("true_debt_to_equity")) if (number(r.get("equity")) or 0) > 0 else None for r in (row, prior))
        if None not in (now, before) and now >= .3 and now >= 1.15 * before and now - before >= .05:
            add("Rising leverage", f"Debt climbed to {now:.2f}x equity from {before:.2f}x a year earlier.")
        burden = net_debt_to_ebitda(data)
        if burden is not None and burden >= 3 and not {"Higher leverage", "Heavy borrowing"} & set(taken):
            add("Stretched balance sheet", f"Net debt equals {burden:.1f} years of EBITDA, which limits flexibility.")
    payout = payout_ratio(data)
    if payout is not None and payout >= .75:
        basis = "operating cash flow" if reit else "trailing earnings"
        add("Thin dividend coverage", f"The dividend uses {payout:.0%} of {basis}, leaving little to reinvest." if payout <= 1
            else f"The dividend costs {payout:.0%} of {basis}, more than the company brings in.")
    if not financial and not reit and "Cash shortfall" not in taken:
        fcf, profit = number(metrics.get("annual_fcf")), number(metrics.get("annual_net_income"))
        earlier = number(statement_fcf(prior)) if prior else None
        if not (spending and spending["heavy"]) and fcf and profit and 0 < fcf < .8 * profit:
            add("Low cash conversion", f"Annual free cash flow was only {fcf / profit:.0%} of net income.")
        elif fcf and earlier and earlier > 0 and 0 < fcf <= .9 * earlier:
            add("Falling free cash flow", f"Annual free cash flow dropped {1 - fcf / earlier:.0%} from the prior year.")

    # GAAP margins say little about REITs, and operating margin says little about lenders.
    if financial:
        value, typical = _peer_pair(metrics, medians, "ROE (%)")
        if value is not None and value <= typical - 1:
            add("Below-peer equity returns", f"ROE of {value:.1f}% trails the {typical:.1f}% peer median.")
    elif not reit and not {"Operating at a loss", "Annual net loss", "Thinner profit margins"} & set(taken):
        value, typical = _peer_pair(metrics, medians, "Operating Margin (%)")
        if value is not None and value <= typical - PEER_LAG:
            add("Below-peer operating margin", f"The {value:.1f}% operating margin trails the {typical:.1f}% peer median.")
    value, typical = _peer_pair(metrics, medians, "Rev Growth YoY (%)")
    if value is not None and value <= typical - PEER_LAG and "Falling revenue" not in taken:
        add("Slower growth than peers", f"Revenue growth of {value:.1f}% trails the {typical:.1f}% peer median.")

    price, cash_value = number(data.get("price")), dcf_value(data)
    if price and cash_value and price >= PREMIUM * cash_value and "Above fair value" not in taken:
        add("Premium to DCF value", f"The price sits {price / cash_value - 1:.0%} above what our cash-flow model alone supports.")
    multiple, past = number(metrics.get("Trailing P/E")), number(data.get("historical_pe"))
    if multiple and past and past > 0 and multiple >= PREMIUM * past and "Premium to peers" not in taken:
        add("Premium to history", f"Trailing P/E of {multiple:.1f}x exceeds the company’s own {past:.1f}x average.")

    shares, before = number(row.get("diluted_shares")), number(prior.get("diluted_shares"))
    # A jump above 50% is more likely a split than stock issuance.
    if shares and before and before > 0 and 1.02 <= shares / before <= 1.5:
        add("Shareholder dilution", f"Diluted shares grew {shares / before - 1:.1%} in a year, spreading profit more thinly.")
    fcf, cap = number(metrics.get("current_fcf")), number(data.get("market_cap"))
    if not financial and not reit and same_currency(data) and fcf and fcf > 0 and cap and cap > 0 and fcf / cap < .03:
        add("Low cash yield", f"Free cash flow equals just {fcf / cap:.1%} of market value.")
    dividend = number(data.get("dividend_yield_pct"))
    if dividend is not None and 0 < dividend < 1:
        add("Low dividend yield", f"A {dividend:.2f}% yield offers holders little income while they wait.")
    if found or taken or not _has_market_data(data):
        return found

    # Nothing stands out. Name the softest spot instead of claiming the evidence is missing.
    upside = number(metrics.get("upside"))
    if upside is not None and abs(upside) < 10:
        add("Limited valuation cushion", f"Price and fair value are only {abs(upside):.1f}% apart, so the margin of safety is thin.")
    if not dividend and years and not data.get("quote_unavailable"):
        add("No dividend support", "Returns depend on share price gains because the data shows no regular dividend.")
    weakest = min((g for g in grades.values() if g != "N/A"), key="FDCBA".index, default=None)
    if weakest in ("C", "D", "F"):
        name = next(name for name, grade in grades.items() if grade == weakest)
        add(f"Soft {name.lower()} score", f"{name} earns a {weakest}, the lowest of the scorecard factors.")
    if not found:
        add("Limited data coverage", "Missing ratios make the estimate harder to verify against the company’s results.")
    return found


_CYCLES = {
    "Energy": ("Commodity price swings", "Lower oil and gas prices would cut revenue and cash flow."),
    "Basic Materials": ("Commodity price swings", "Lower selling prices would cut revenue faster than costs."),
    "Consumer Cyclical": ("Cyclical demand", "Households can delay these purchases when budgets tighten."),
    "Industrials": ("Cyclical demand", "Customers can defer orders when the economy slows."),
    "Healthcare": ("Drug pricing pressure", "Payers and regulators could push for lower prices."),
    "Consumer Defensive": ("Input cost inflation", "Rising costs would squeeze margins if shoppers resist price increases."),
    "Real Estate": ("Tenant demand", "Vacancies or weaker rent renewals would reduce property income."),
}


def ratio_threats(data, metrics, medians, taken=()):
    """Threats the company's own figures, listing and sector support directly."""
    financial = skip_industrial(data)
    found = []

    def add(lead, detail):
        found.append((lead, detail))

    if is_reit(data):
        add("Interest rate sensitivity", "Higher rates would raise borrowing costs and weigh on property values.")
    elif data.get("sector") == "Utilities":
        add("Interest rate sensitivity", "Higher rates would raise the cost of funding grid and plant investment.")
    if not financial:
        income, runway = number(metrics.get("current_net_income")), cash_runway(data, metrics)
        if runway is not None and income is not None and income < 0:
            if runway <= 10:
                add("Funding needs", f"Cash covers about {runway:.1f} years at the current burn rate, so new capital may be needed.")
        elif number(metrics.get("current_fcf")) is not None and metrics["current_fcf"] < 0:
            add("Reliance on outside funding", "Negative free cash flow leaves investment dependent on debt or equity markets.")
        burden = net_debt_to_ebitda(data)
        if burden is not None and burden >= 2 and "Debt payments" not in taken:
            add("Refinancing pressure", f"Net debt is {burden:.1f}x EBITDA, so renewing it at higher rates would cost more.")
    pe, peers = number(metrics.get("Forward P/E")), medians.get("Forward P/E")
    rich = pe and peers and pe > PREMIUM * peers
    if pe and (pe >= ELEVATED_PE or (rich and pe >= 18)):
        against = f" against {peers:.1f}x for peers" if rich else ""
        add("Multiple compression", f"At {pe:.1f}x forward earnings{against}, slower growth could shrink the multiple.")
    elif not pe or pe < 0:
        sales = number(metrics.get("P/S"))
        if not financial and sales and sales >= 5:
            add("Multiple compression", f"At {sales:.1f}x sales without forward profit, a growth miss could hit the shares hard.")
    spending = None if is_reit(data) or financial else capex_intensity(data)
    if spending and spending["share"] >= HEAVY_CAPEX and not {"AI execution and costs", "Capacity buildout"} & set(taken):
        add("Investment payoff", f"With CapEx at {spending['share']:.0%} of operating cash flow, weak demand could strand new capacity.")
    if not same_currency(data):
        add("Currency translation", f"Results are reported in {data['financial_currency']} but shares trade in {data['currency']}, "
                                    "so exchange rates move value.")
    if "semiconductor" in str(data.get("industry") or "").lower():
        add("Chip demand cycles", "Customers cut orders quickly when inventories build up.")
    elif data.get("sector") in _CYCLES:
        add(*_CYCLES[data["sector"]])
    return found


def market_threats(data, metrics, medians, taken=()):
    """Broader exposures, used only when stronger evidence leaves room."""
    if not _has_market_data(data):
        return []
    financial = skip_industrial(data)
    found = []

    def add(lead, detail):
        found.append((lead, detail))

    if not financial and not is_reit(data):
        value, typical = _peer_pair(metrics, medians, "Operating Margin (%)")
        margin = number(metrics.get("Operating Margin (%)"))
        if margin is not None and 25 <= margin <= 100 and (typical is None or margin > typical):
            add("Competitive margin pressure", f"A {margin:.1f}% operating margin gives rivals room to undercut on price.")
        elif value is not None and value <= typical - PEER_LAG:
            add("Competitive margin pressure", f"Margins below the {typical:.1f}% peer median leave less room to absorb price cuts.")
    if data.get("currency") not in (None, "USD") and same_currency(data):
        add("Currency exposure", f"Moves in {data['currency']} change returns for investors based in other currencies.")
    if is_bank(data):
        add("Interest rate shifts", "A sharp move in rates could squeeze lending margins and bond values.")
    beta = number(data.get("beta"))
    if beta is not None and beta > PREMIUM:
        add("Market sensitivity", f"With a beta of {beta:.2f}, shares tend to fall more than the market in a selloff.")
    growth = number(metrics.get("Rev Growth YoY (%)"))
    add("Economic slowdown", f"Revenue growth of {growth:.1f}% could fade in a weaker economy." if growth and growth > 0
        else "A weaker economy could cut revenue while fixed costs stay in place.")
    return found
