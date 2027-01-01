"""Ten-year two-stage DCF. Rates are decimals and amounts use reporting currency."""
import re
from decimal import Decimal
from fractions import Fraction
from math import isfinite
from numbers import Real
from statistics import median

import pandas as pd


def number(value):
    try:
        result = float(value)
        return result if isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


def free_cash_flow(year):
    cfo, capex = number(year.get("cfo", year.get("operating_cash_flow"))), number(year.get("capex"))
    return number(cfo - abs(capex)) if cfo is not None and capex is not None else None


def annual_fcf(data):
    """Prefer the latest annual statement even if a cached quote contains a different FCF."""
    if "financials" in data:
        return free_cash_flow(next(iter(data["financials"] or []), {}))
    # Standalone model callers may supply just the normalized inputs.
    return number(data.get("free_cash_flow"))


def displayed_ttm(data):
    """The trailing statement to show, with every figure covering the same 12 months."""
    return data["ttm_aligned"] if "ttm_aligned" in data else data.get("ttm_statement")


def latest_quarters(frame):
    """Four distinct, consecutive reporting dates, newest first."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return []
    dates = pd.to_datetime(frame.columns, errors="coerce", utc=True)
    periods = sorted({date: i for i, date in enumerate(dates) if pd.notna(date)}.items(), reverse=True)[:4]
    if len(periods) != 4 or not all(75 <= (a[0]-b[0]).days <= 105 for a, b in zip(periods, periods[1:])):
        return []
    return periods


def signed_trailing_fcf(frame, info, annual):
    """Retain the sign of newer cash flow for the current profitability check."""
    cutoff = pd.to_datetime(annual.get("fiscal_date"), errors="coerce", utc=True)
    if annual and pd.isna(cutoff):
        return None

    def newer(date):
        return pd.notna(date) and (not annual or date > cutoff)

    periods = latest_quarters(frame)
    if periods and newer(periods[0][0]):
        flows = []
        for _, index in periods:
            q = frame.iloc[:, index]
            flow = number(q.get("Free Cash Flow"))
            if flow is None:
                flow = free_cash_flow(dict(cfo=q.get("Operating Cash Flow"), capex=q.get("Capital Expenditure")))
            if flow is None:
                break
            flows.append(flow)
        if len(flows) == 4:
            return sum(flows)
    date = pd.to_datetime(info.get("mostRecentQuarter"), unit="s", errors="coerce", utc=True)
    value = number(info.get("freeCashflow"))
    return value if newer(date) else None


def trailing_fcf(frame, info, annual):
    """Only positive newer flows replace the annual DCF base."""
    value = signed_trailing_fcf(frame, info, annual)
    return value if value and value > 0 else None


def forward_fcf(data):
    ttm = number(data.get("ttm_fcf"))
    return ttm if ttm and ttm > 0 else annual_fcf(data)


def current_fcf(data):
    """A nonpositive trailing flow still matters for cash coverage and growth eligibility."""
    value = number(data.get("signed_ttm_fcf", data.get("ttm_fcf")))
    return value if value is not None else forward_fcf(data)


def current_profitability(data):
    """Normalized TTM inputs without dates are assumed to have passed the fetcher's freshness check."""
    row = next(iter(data.get("financials") or []), {})
    annual = number(row.get("net_income", data.get("net_income")))
    income = number(data.get("ttm_net_income"))
    end = data.get("ttm_period_end")
    if end and row.get("fiscal_date"):
        cutoff = pd.to_datetime(row["fiscal_date"], utc=True, errors="coerce")
        if not (pd.to_datetime(end, utc=True, errors="coerce") > cutoff):
            income = None
    if income is None:
        return annual, number(row.get("revenue")), False
    return income, number(data.get("ttm_revenue")), True


def high_growth(data):
    income, _, _ = current_profitability(data)
    return ((income or 0) > 0
            and (current_fcf(data) or 0) > 0 and (number(data.get("rev_growth_yoy")) or 0) >= .25)


def market_value_usd(data):
    cap = number(data.get("market_cap_usd"))
    if cap is None and data.get("currency") in (None, "USD"):
        cap = number(data.get("market_cap"))
    return cap if cap and cap > 0 else None


def company_shares(data):
    """Shares across every class. Yahoo's sharesOutstanding can count only the quoted class.

    Market value over price covers all classes, but it can also include partners' units that
    the statements leave out, so the latest diluted share count decides between the two.
    """
    listed, cap, price = (number(data.get(k)) for k in ("shares_outstanding", "market_cap", "price"))
    if not all(x and x > 0 for x in (listed, cap, price)):
        return listed
    row = next(iter(data.get("financials") or []), {})
    diluted = number(row.get("diluted_shares")) or number(row.get("shares"))
    total = cap / price
    return total if diluted and total > 1.02 * listed and abs(total - diluted) < abs(listed - diluted) else listed


def growth_ceiling(data):
    cap = market_value_usd(data)
    if cap is None:
        return .15
    return .15 if cap > 500e9 else .18 if cap >= 10e9 else .22


def wacc_floor(data):
    cap = market_value_usd(data)
    floor = .075 if not cap or cap > 500e9 else .08 if cap >= 10e9 else .09 if cap >= 2e9 else .10
    return max(floor, .095) if high_growth(data) else floor


def bounded_rates(data, growth, wacc, terminal):
    return (min(growth, growth_ceiling(data)), min(.125, max(wacc_floor(data), wacc)),
            max(.025, min(.03, terminal)))


def growth_multiple(growth):
    """Convert the capped five-year growth rate to a forward P/E."""
    return max(14., min(25., growth * 100 * .85))


def growth_blend(data):
    return high_growth(data) and data.get("eps_basis") != "Trailing EPS" and (number(data.get("forward_eps")) or 0) > 0


def _finite(value):
    return isinstance(value, Real) and isfinite(value)


def _unavailable(message):
    return {"status": "unavailable", "message": message}


DEFAULT_DCF_RATES = (.10, .095, .025)


def earnings_weight(data):
    """Only positive earnings and positive but depressed cash flow qualify."""
    row = next(iter(data.get("financials") or []), {})
    income = number(row.get("net_income", data.get("net_income")))
    fcf = forward_fcf(data)
    if not income or income <= 0 or not fcf or fcf <= 0:
        return 0.
    conversion = fcf / income
    return .60 if conversion < .55 else .50 if conversion < .70 else 0.


def growth_outlook(data):
    """Forward EPS growth when available, else the latest reported growth."""
    eps, forward = number(data.get("trailing_eps")), number(data.get("forward_eps"))
    if (eps or 0) > 0 and (forward or 0) > 0 and data.get("eps_basis") != "Trailing EPS":
        return forward / eps - 1
    outlook = number(data.get("earnings_growth"))
    return outlook if outlook is not None else number(data.get("rev_growth_yoy"))


def default_dcf_rates(data):
    """Give equal weight to median historical growth and the available outlook."""
    years = (data.get("financials") or [])[:4]
    trends = []
    if len(years) >= 2:
        # The starting FCF already includes current investment. Avoid extrapolating
        # the same spending shock into growth and the normalized P/E cap.
        def cash_trend(row):
            return number(row.get("cfo", row.get("operating_cash_flow")))

        cash_metric = cash_trend if earnings_weight(data) else free_cash_flow
        for metric in (lambda r: number(r.get("revenue")), lambda r: number(r.get("net_income")), cash_metric):
            latest, oldest = metric(years[0]), metric(years[-1])
            if (latest or 0) > 0 and (oldest or 0) > 0:
                trends.append((latest / oldest)**(1 / (len(years)-1)) - 1)
    outlook = growth_outlook(data)
    if outlook is not None:
        trends = [median(trends), outlook] if trends else [outlook]
    growth = median(trends) if trends else DEFAULT_DCF_RATES[0]
    # Assumed CAPM inputs, not live yields. Size premiums apply only to USD caps.
    cap = number(data.get("market_cap"))
    beta = number(data.get("beta"))
    size = 0
    debt_weight = 0
    if cap and cap > 0:
        usd = market_value_usd(data)
        if usd:
            size = .015 if usd < 2e9 else .005 if usd < 10e9 else -.005 if usd > 500e9 else 0
        if data.get("currency") == data.get("financial_currency"):
            debt = max(0, number(data.get("total_debt")) or 0)
            debt_weight = debt / (cap + debt)
    equity_cost = .04 + .05 * (beta if beta is not None else 1) + size
    wacc = equity_cost * (1-debt_weight) + .05 * (1-.21) * debt_weight
    return round(min(growth_ceiling(data), max(-.05, growth)), 4), round(min(.115, max(wacc_floor(data), wacc)), 4), .025


def discounted_flows(base, growth, wacc, terminal):
    """Move from year-one growth to long-term growth in four equal steps."""
    rows = []
    fcf = base
    for year in range(1, 11):
        rate = growth + (terminal - growth) * (year - 1) / 4 if year < 5 else terminal
        fcf *= 1 + rate
        factor = (1+wacc)**(-year)
        rows.append((year, fcf, factor, fcf*factor, rate))
    tv = fcf * (1+terminal) / (wacc-terminal)
    return rows, sum(row[3] for row in rows), tv, tv * factor


def valuation_gap_pct(price, fair):
    """Return a fractional change using unrounded, positive per-share values."""
    price, fair = number(price), number(fair)
    if price is None or price <= 0 or fair is None or fair <= 0:
        return None
    # Subtract decimal quotes before conversion so 1.00 -> 1.15 is exactly at the cutoff.
    price, fair = Decimal(str(price)), Decimal(str(fair))
    return number((fair - price) / price)


def fair_value_upside(price, fair):
    gap = valuation_gap_pct(price, fair)
    return number(gap * 100) if gap is not None else None


def is_financial(sector, industry):
    sector = re.sub(r"[-_]+", " ", str(sector or "").lower().strip())
    return sector in {"financial services", "financials", "financial", "insurance", "insurers", "banking", "banks", "bank"} or bool(
        re.search(r"bank|insurance|\b(?:insurers?|capital markets|asset management|credit services)\b",
                  str(industry or "").replace("-", " "), re.I))


def solve_implied_growth_rate(data):
    """Invert standalone DCF at calibrated rates, independent of slider caps."""
    if is_financial(data.get("sector"), data.get("industry")):
        return None
    projection = (data.get("headline") or {}).get("dcf") or run_forward_dcf(data)
    base = projection.get("base_fcf")
    shares = company_shares(data)
    price, cash, debt = (data.get(key) for key in ("price", "total_cash", "total_debt"))
    if (not all(_finite(x) and x > 0 for x in (base, shares, price))
            or not all(_finite(x) and x >= 0 for x in (cash, debt))
            or not data.get("currency") or data["currency"] != data.get("financial_currency")):
        return None
    _, wacc, terminal = default_dcf_rates(data)
    target = price * shares + debt - cash

    def enterprise(growth):
        _, flows, _, residual = discounted_flows(base, growth, wacc, terminal)
        return flows + residual

    low, high = -.10, .45
    if not enterprise(low) <= target <= enterprise(high):
        return None
    for _ in range(32):
        mid = (low + high) / 2
        if enterprise(mid) < target:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def run_forward_dcf(data, fcf_growth=None, wacc=None, terminal_growth=None):
    """Keep input warnings even when other required DCF inputs are missing."""
    result = _forward_projection(data, fcf_growth, wacc, terminal_growth)
    if "valuation_warning" not in result:
        warning = valuation_warning(data, None)
        result.update(is_cashflow_outlier=bool(warning), valuation_warning=warning)
    return result


def _forward_projection(data, fcf_growth, wacc, terminal_growth):
    if None in (fcf_growth, wacc, terminal_growth):
        defaults = default_dcf_rates(data)
        fcf_growth, wacc, terminal_growth = (v if v is not None else default for v, default in
                                           zip((fcf_growth, wacc, terminal_growth), defaults))
    base_fcf = forward_fcf(data)
    shares = company_shares(data)
    price = data.get("price")
    cash, debt = data.get("total_cash"), data.get("total_debt")
    if not _finite(base_fcf) or base_fcf <= 0:
        return _unavailable("Forward DCF requires positive free cash flow. "
                            "Banks often do not report comparable free cash flow.")
    if not _finite(shares) or shares <= 0:
        return _unavailable("A positive shares outstanding count is required.")
    if not data.get("currency") or data.get("currency") != data.get("financial_currency"):
        return _unavailable("Quote and reporting currencies must be known and match.")
    if not _finite(price) or price <= 0:
        return _unavailable("A positive current share price is required.")
    if not all(_finite(x) and x >= 0 for x in (cash, debt)):
        return _unavailable("Cash and total debt are required for the equity value bridge.")
    if not all(_finite(x) and x > -1 for x in (fcf_growth, wacc, terminal_growth)):
        return _unavailable("Rates must be finite and greater than −100%.")
    fcf_growth, wacc, terminal_growth = bounded_rates(data, fcf_growth, wacc, terminal_growth)
    if wacc <= terminal_growth + .005:
        return _unavailable("WACC must exceed terminal growth by more than 0.5 percentage points.")

    try:
        def project(base):
            return _project(base, shares, price, cash, debt, fcf_growth, wacc, terminal_growth,
                            allow_zero=growth_blend(data) or bool(earnings_weight(data)))

        raw = project(base_fcf)
        gap = valuation_gap_pct(price, raw.get("implied_price"))
        warning = valuation_warning(data, gap)
        baseline = historical_fcf(data)
        result = raw
        if warning and baseline is not None and baseline < base_fcf:
            if baseline > 0:
                result = project(baseline)
            else:
                result = _unavailable("Historical median free cash flow is nonpositive. "
                                      "The raw DCF is excluded from fair value.")
        # The market multiple uses observed trailing cash flow, even when
        # the forecast uses a normalized baseline. Rates here are percentage points.
        cap = number(data.get("market_cap"))
        trailing = number(data.get("signed_ttm_fcf"))
        if trailing is None:
            trailing = number(data.get("ttm_fcf"))
        if trailing is None:
            # The projection skips a TTM ending on the latest fiscal year-end.
            statement = data.get("ttm_statement") or {}
            trailing = number(statement.get("reported_fcf"))
            if trailing is None:
                trailing = free_cash_flow(statement)
        multiple = number(cap / trailing) if cap and cap > 0 and trailing and trailing > 0 else None
        return dict(result, projection_growth_rate=fcf_growth * 100, discount_rate_wacc=wacc * 100,
                    terminal_growth_rate=terminal_growth * 100, implied_fcf_multiple=multiple,
                    base_fcf_display=fmt_signed_currency(result.get("base_fcf"), data["currency"]).lstrip("+"),
                    raw_base_fcf=base_fcf, raw_dcf_fair_value=raw.get("implied_price"),
                    raw_upside_pct=raw.get("upside_pct"),
                    median_3yr_fcf=baseline, normalized=result is not raw,
                    is_cashflow_outlier=bool(warning), valuation_warning=warning)
    except ArithmeticError:
        return _unavailable("Projection outside supported numeric range.")


def _project(base_fcf, shares, price, cash, debt, fcf_growth, wacc, terminal_growth, allow_zero=False):
    rows, pv_fcf_sum, tv_10, pv_tv = discounted_flows(base_fcf, fcf_growth, wacc, terminal_growth)
    enterprise_value = pv_fcf_sum + pv_tv
    equity_value = enterprise_value + cash - debt
    # Retain the signed bridge. A blend can include zero residual common equity.
    implied_price = max(0., equity_value / shares)
    if (not allow_zero and implied_price <= 0) or not all(isfinite(x) for x in (
            pv_fcf_sum, tv_10, pv_tv, enterprise_value, equity_value, implied_price,
            (implied_price / price - 1) * 100, *(v for row in rows for v in row))):
        return _unavailable("No positive finite equity valuation under these assumptions.")
    return {
        "status": "ok", "base_fcf": base_fcf, "pv_fcf_sum": pv_fcf_sum,
        "tv_10": tv_10, "pv_tv": pv_tv, "enterprise_value": enterprise_value,
        "total_cash": cash, "total_debt": debt, "equity_value": equity_value,
        "shares_outstanding": shares, "implied_price": implied_price,
        "current_price": price, "upside_pct": fair_value_upside(price, implied_price) if implied_price else -100.,
        "projections": pd.DataFrame(rows, columns=[
            "Year", "Projected FCF", "Discount Factor", "Present Value of FCF", "Growth"
        ]),
    }


def build_dcf_sensitivity_grid(data, fcf_growth, base_wacc, base_terminal_growth):
    """Return numeric 5×5 grids. None marks scenarios outside the DCF domain."""
    offsets = range(-2, 3)
    rates = [max(.04, base_wacc + i * .005) for i in offsets]
    growths = [max(.005, base_terminal_growth + i * .0025) for i in offsets]
    prices, upside = [], []
    floor = wacc_floor(data)
    for rate in rates:
        if rate < floor or rate > .125:
            prices.append([None] * len(growths))
            upside.append([None] * len(growths))
            continue
        row = [run_forward_dcf(data, fcf_growth, rate, g) if .025 <= g <= .03 else {} for g in growths]
        prices.append([result.get("implied_price") for result in row])
        upside.append([result.get("upside_pct") for result in row])
    return {
        "wacc_labels": [f"{rate:z.2%}" for rate in rates],
        "terminal_growth_labels": [f"{growth:z.2%}" for growth in growths],
        "implied_prices": prices,
        "upside_pct": upside,
    }


def fmt_currency(val, unit="$", *, compact=False, decimals=2, compact_digits=1):
    """Format finite monetary amounts, placing the sign before the currency."""
    value = number(val)
    if value is None:
        return "N/A"
    sign = "-" if value < 0 else ""
    magnitude = abs(value)
    if compact:
        for scale, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
            if magnitude >= scale:
                return f"{sign}{unit}{magnitude / scale:,.{compact_digits}f}{suffix}"
    return f"{sign}{unit}{magnitude:,.{decimals}f}"


def trend_amounts(values, unit=""):
    """Increase precision only when different observations would look identical."""
    amounts = [number(value) for value in values]
    for digits in (1, 2, 3, 4):
        labels = [fmt_currency(v, unit, compact=True, compact_digits=digits) for v in amounts]
        if len(set(labels)) == len(set(amounts)):
            break
    return labels


def fmt_signed_currency(value, currency="USD", *, billions=False):
    """Signed compact net flow, in the actual reporting currency."""
    value = number(value)
    unit = "$" if not currency or currency == "USD" else f"{currency} "
    if value is None:
        return "N/A"
    amount = fmt_currency(value / 1e9, unit) + "B" if billions else fmt_currency(value, unit, compact=True)
    return ("+" if value > 0 else "") + amount


OUTLIER = "The DCF model was excluded from fair value due to unusually high one-time cash flow."


def historical_fcf(data):
    """Median of up to three completed years preceding the projection period."""
    rows = data.get("financials") or []
    # A newer TTM includes the latest quarters. Annual-only inputs must exclude
    # the year being projected, as must a TTM ending on that fiscal date.
    if rows and (not (number(data.get("ttm_fcf")) or number(data.get("signed_ttm_fcf"))) or
                 (data.get("ttm_period_end") and data["ttm_period_end"] == rows[0].get("fiscal_date"))):
        rows = rows[1:]
    flows = []
    for row in rows[:3]:
        value = free_cash_flow(row)
        if value is None:
            value = number(row.get("reported_fcf", row.get("free_cash_flow")))
        if value is not None:
            flows.append(value)
    return median(flows) if len(flows) >= 2 else None


def valuation_warning(data, gap):
    """Check both cash inputs and the unrounded fractional valuation gap."""
    fcf = number(data.get("ttm_fcf"))
    if fcf is None:
        fcf = number(data.get("signed_ttm_fcf"))
    if fcf is None:
        fcf = current_fcf(data)
    revenue = number(data.get("ttm_revenue"))
    if revenue is None and not data.get("ttm_fcf") and not data.get("signed_ttm_fcf"):
        revenue = number(next(iter(data.get("financials") or []), {}).get("revenue"))
    baseline = historical_fcf(data)
    growth = number(data.get("rev_growth_yoy"))
    if growth is None:
        growth_pct = number((data.get("canonical_metrics") or data.get("comparison_metrics") or {}).get("Rev Growth YoY (%)"))
        growth = growth_pct / 100 if growth_pct is not None else None
    gap = number(gap)
    spike = fcf is not None and ((revenue is not None and fcf > 2 * revenue)
                                 or (baseline is not None and baseline > 0 and fcf > 3 * baseline))
    extreme = gap is not None and (abs(gap) > 1.5 or (growth is not None and growth < -.2 and gap > .5))
    if not spike and not extreme:
        return None
    quote, reporting = data.get("currency"), data.get("financial_currency")
    if quote and reporting and quote != reporting:
        return OUTLIER + " (reporting and quote currencies differ)"
    cap, price, shares = map(number, (data.get("market_cap"), data.get("price"), company_shares(data)))
    # A material discrepancy is a clue, not proof of an ADR conversion error.
    if all(x and x > 0 for x in (cap, price, shares)) and abs(price * shares / cap - 1) > .2:
        return OUTLIER + " (share count inconsistent with market cap)"
    return OUTLIER


def no_dcf_note(data):
    """Why a company has no DCF at all, as opposed to one left out for unusual cash flow."""
    quote, reporting = data.get("currency"), data.get("financial_currency")
    mismatch = quote and reporting and quote != reporting
    flow = forward_fcf(data)
    if is_financial(data.get("sector"), data.get("industry")):
        reason = "cash flow at financial firms includes lending and customer money" + (
            ", and reporting and quote currencies differ" if mismatch else "")
    elif mismatch:
        reason = "reporting and quote currencies differ"
    elif flow is not None and flow <= 0:
        reason = "free cash flow is not positive"
    else:
        reason = "some of the required figures are missing"
    return f"No DCF is available because {reason}. Fair value uses the other estimates."


def distorted_peer(row):
    return any(abs(number(row.get(key)) or 0) > limit for key, limit in (
        ("Net Margin (%)", 200), ("Rev Growth YoY (%)", 300), ("Revenue Growth (%)", 300)))


def clean_peers(frame):
    if frame.empty:
        return frame
    keep = [not distorted_peer(row) for row in frame.to_dict("records")]
    return frame.loc[keep]


# Above these, a multiple is treated as not meaningful and left out, not capped.
PEER_CEILINGS = {"Forward P/E": 100, "Trailing P/E": 100, "EV/EBITDA": 50, "P/FCF": 100, "EV/Sales": 30}
_PEER_ALIASES = {"P/E": "Trailing P/E", "EV / EBITDA": "EV/EBITDA"}


def screen_peers(rows, key):
    """Return usable peer values and (ticker, value) exclusions for one multiple."""
    ceiling = PEER_CEILINGS[_PEER_ALIASES.get(key, key)]
    kept, dropped = [], []
    for row in rows:
        value = number(row.get(key))
        if value is None:
            continue
        if 0 < value <= ceiling:
            kept.append(value)
        else:
            dropped.append((str(row.get("Ticker") or "Peer"), value))
    return kept, dropped


def peer_values(rows, key):
    """Values fit for a median. One survivor of a screen is too thin to stand alone."""
    kept, dropped = screen_peers(rows, key)
    return [] if dropped and len(kept) < 2 else kept


def peer_exclusion_note(exclusions, short=(), analyst=False):
    """Say which peers were left out of which multiple, and why."""
    if not exclusions:
        return ""
    groups = []
    for key, dropped in exclusions.items():
        ceiling = PEER_CEILINGS[_PEER_ALIASES.get(key, key)]
        for reason, matches in ((f"above {ceiling}×", lambda v: v > ceiling), ("zero or negative", lambda v: v <= 0)):
            names = ", ".join(f"{ticker} {value:z,.1f}×" for ticker, value in dropped if matches(value))
            if names:
                groups.append(f"{key} {reason}: {names}")
    lead = "Excluded from peer median" if analyst else "Left out of the rival comparison as not meaningful"
    note = f"{lead} · " + "; ".join(groups) + "."
    if short:
        many = len(short) > 1
        note += (f" Fewer than two usable rivals remain for the {' and '.join(short)} median{'s' if many else ''}, "
                 f"so {'they are' if many else 'it is'} not shown.")
    return note


HEAVY_CAPEX = .50


def _cash_and_capex(row):
    cfo = number(row.get("cfo", row.get("operating_cash_flow")))
    capex = number(row.get("capex"))
    return (cfo, abs(capex)) if cfo is not None and cfo > 0 and capex is not None else None


def capex_intensity(data):
    """Trailing CapEx as a share of operating cash flow. Banks and funds are skipped."""
    kind = str(data.get("quoteType") or "").upper()
    if (kind in {"ETF", "FUND", "MUTUALFUND", "TRUST", "UNITTRUST", "CLOSEDENDFUND"}
            or is_financial(data.get("sector"), data.get("industry"))):
        return None
    years = data.get("financials") or []
    pair = _cash_and_capex(data.get("ttm_statement") or {}) or _cash_and_capex(next(iter(years), {}))
    if not pair:
        return None
    history = [capex / cfo for cfo, capex in filter(None, map(_cash_and_capex, years[:3]))]
    share = pair[1] / pair[0]
    return dict(share=share, heavy=share >= HEAVY_CAPEX, cash_left=pair[0] - pair[1],
                average=sum(history) / len(history) if len(history) >= 2 else None)


def _money(value, currency):
    return fmt_signed_currency(value, currency).lstrip("+")


def capex_note(data, dcf):
    found = capex_intensity(data)
    if not found or not found["heavy"]:
        return ""
    average = f" (3-year average {found['average']:.0%})" if found["average"] is not None else ""
    if dcf.get("status") != "ok":
        effect = "No DCF is shown for this company."
    elif dcf.get("normalized"):
        effect = "The DCF uses the multi-year median instead."
    else:
        base, lower = number(dcf.get("base_fcf")), found["cash_left"]
        if base is not None and abs(base - lower) <= .01 * max(abs(base), abs(lower)):
            effect = "The DCF starts from this lower figure."
        else:
            effect = f"The DCF starts from a different figure, {_money(base, data.get('currency'))}."
    return (f"Heavy CapEx: {found['share']:.0%} of operating cash flow{average} is holding down "
            f"near-term free cash flow. {effect}")


def dcf_inputs_line(data, dcf):
    """The exact DCF inputs. Show OCF − CapEx only when it reproduces the base."""
    if dcf.get("status") != "ok":
        return ""
    base, currency = dcf["base_fcf"], data.get("currency")

    def money(value):
        return _money(value, currency)

    row = {}
    if dcf.get("normalized"):
        source = "multi-year median"
    elif number(data.get("ttm_fcf")) == base:
        row = data.get("ttm_statement") or {}
        end = data.get("fcf_period_end")
        if data.get("fcf_from_quote"):
            source = "trailing, Yahoo quote; period not stated"
        else:
            source = "trailing 12 months" + (f" to {end}" if end else "")
    else:
        row = next(iter(data.get("financials") or []), {})
        source = "latest fiscal year" + (f" to {row['fiscal_date']}" if row.get("fiscal_date") else "")
    line = (f"DCF inputs · Starting FCF {money(base)} ({source}) · WACC {dcf['discount_rate_wacc']:.2f}% · "
            f"Year-1 growth {dcf['projection_growth_rate']:.2f}% · Terminal growth {dcf['terminal_growth_rate']:.2f}%")
    pair = _cash_and_capex(row)
    if pair and abs(pair[0] - pair[1] - base) <= .01 * abs(base):
        line += f" · Operating cash flow {money(pair[0])} − CapEx {money(pair[1])}"
    latest = displayed_ttm(data) or {}
    shown = number(latest.get("reported_fcf"))
    if shown is not None and abs(shown - base) > .02 * max(abs(shown), abs(base)) and not dcf.get("normalized"):
        until = f" to {latest['fiscal_date']}" if latest.get("fiscal_date") else ""
        line += f" · The Financials tab shows trailing FCF of {money(shown)}{until}, a different source or period"
    return line


def fragile_earnings(data):
    """Use the existing 25% growth threshold, but check for losses instead."""
    metrics = data.get("comparison_metrics") or {}
    growth = number(data.get("rev_growth_yoy"))
    if growth is None:
        growth = (number(metrics.get("Rev Growth YoY (%)")) or 0) / 100
    if growth < .25:
        return False
    eps = number(data.get("trailing_eps"))
    if eps is not None:
        return eps <= 0
    income = current_profitability(data)[0]
    if income is None:
        income = number(metrics.get("Net Margin (%)"))
    return (income is not None and income <= 0
            and (number(data.get("trailing_pe")) or number(metrics.get("Trailing P/E")) or 0) <= 0)


def peer_fair_value(data, outlier=False, excluded=None):
    """Apply capped peer medians to the matching per-share financial measure."""
    peers = clean_peers(pd.DataFrame(data.get("peers")))

    minimum = 2 if fragile_earnings(data) else 1

    records = peers.to_dict("records")

    def multiple(key, cap, history, amount, floor=0):
        def bounded(value):
            return max(floor, min(value, cap))
        kept, dropped = screen_peers(records, key)
        # Report only exclusions that touch a method the company could actually use.
        if excluded is not None and dropped and amount and amount > 0:
            excluded[key] = dropped
        values = [bounded(x) for x in kept]
        if len(values) < (max(2, minimum) if dropped else minimum):
            return None
        benchmark = median(values)
        normal = number(data.get(history))
        if normal and normal > 0:
            return (benchmark + bounded(normal)) / 2
        return benchmark

    eps = number(data.get("forward_eps"))
    trailing = number(data.get("trailing_eps"))
    if data.get("eps_basis") == "Trailing EPS":
        trailing, eps = trailing if trailing is not None else eps, None
    for key, amount, label in [("Forward P/E", eps, "expected earnings"),
                               ("Trailing P/E", trailing, "last year’s earnings")]:
        pe = multiple(key, 45, "historical_pe", amount, 8)
        if pe and amount and amount > 0:
            note = f"{pe:.2f} times {label} per share"
            if (number(data.get("historical_pe")) or 0) > 0:
                note += ". We gave equal weight to rivals and the company’s past prices relative to profit."
            estimate = number(pe * amount)
            if key == "Trailing P/E":
                if outlier:
                    return None, "Trailing P/E excluded because earnings may include a one-time gain."
                consensus = number((data.get("analyst_targets") or {}).get("mean") or data.get("targetMeanPrice"))
                if consensus and consensus > 0 and estimate and estimate > 3 * consensus:
                    return None, "Trailing P/E excluded because its estimate exceeds three times consensus."
            return estimate, note
    shares = company_shares(data)
    reporting = data.get("financial_currency")
    fx = number(data.get("fx_to_quote_currency")) if reporting and reporting != data.get("currency") else 1
    if shares and shares > 0 and fx and fx > 0 and not is_financial(data.get("sector"), data.get("industry")):
        cash, debt = number(data.get("total_cash")), number(data.get("total_debt"))
        fcf = number(data.get("signed_ttm_fcf"))
        if fcf is None:
            fcf = number(data.get("ttm_fcf"))
        ebitda = number(data.get("ttm_ebitda", data.get("ebitda")))
        for key, amount, cap, history, label in [
            ("EV/EBITDA", ebitda, 35, "historical_ev_ebitda", "earnings before interest, taxes, depreciation and amortization"),
            ("P/FCF", None if outlier else fcf, 65, "historical_p_fcf", "free cash flow"),
            ("EV/Sales", number(data.get("ttm_revenue")), 20, "historical_ev_sales", "sales"),
        ]:
            factor = multiple(key, cap, history, amount)
            if not factor or not amount or amount <= 0:
                continue
            equity = factor * amount
            if key.startswith("EV/"):
                if cash is None or debt is None:
                    continue
                equity += cash - debt
                if equity <= 0:
                    continue
                label += ", adjusted for cash and debt"
            return number(equity / shares * fx), f"{factor:.2f} times {label}"
    if minimum == 2:
        return None, "Rapid growth and losses require at least two usable peer multiples."
    return None, "Not enough data to compare companies"


ESTIMATES_FAR_APART = "Estimates are far apart"

# (low, high, weight cap), most divergent first. Ratios compare a model with its reference.
DIVERGENCE_CAPS = ((.40, 2.5, Fraction(5, 100)), (.57, 1.75, Fraction(15, 100)))
WEIGHT_LIMIT = Fraction(60, 100)  # No model outweighs this while another is available.
SPLIT_LIMIT = 2.5  # Highest over lowest estimate. Two reduced models always exceed it.
PAIR_SPLIT_LIMIT = 1.75  # Stricter for two models, because no third one can show which is off.
SPLIT_NOTE = "Valuation estimates are widely split across methods. Treat fair value as a rough guide."
WEIGHTING_RULE = (
    "Missing, nonpositive and flagged DCF values are left out and the rest rescaled to 100%. "
    "Each of three estimates is compared with the median of the other two, never with the share price. "
    "Above 1.75x or below 0.57x it is capped at 15%, and above 2.5x or below 0.40x at 5%. "
    "When more than one crosses these limits, the most divergent is always capped and another is spared if within 0.57x to 1.75x of its nearest estimate. "
    "No estimate exceeds 60% when two or more are available. If two are reduced, the third takes 60% and they share 40% by base weight. "
    "A low DCF keeps its weight when heavy CapEx explains it. "
    "If the highest estimate is over 2.5x the lowest, or 1.75x with only two estimates, the stance is HOLD with low conviction.")
TERMINAL_SHARE_LIMIT = .80


def divergence_cap(ratio):
    """Return the weight cap for a model at this multiple of its reference, if any."""
    return next((cap for low, high, cap in DIVERGENCE_CAPS if ratio < low or ratio > high), None)


def damp_weights(values, base, explained_low=()):
    """Cap models that stand apart from the others, then hold every model to WEIGHT_LIMIT.

    Each of three models is judged against the median of the other two, whatever the share
    price. The most divergent model is always capped. It also drags the median the others are
    judged by, so another model is spared when it is close to its nearest neighbor. The middle
    model lies between the others, so it cannot be the outlier.
    With two models neither can be blamed. Models named in explained_low keep their weight
    when low. Weights are fractions summing to one.
    """
    total = sum(base.values())
    weights = {name: Fraction(units) / total for name, units in base.items()}
    capped, notes = {}, []
    if len(values) == 3:
        lowest, middle, _ = sorted(values, key=values.get)
        ratios = {name: values[name] / median(v for n, v in values.items() if n != name) for name in values}
        distance = {name: max(ratio, 1 / ratio) for name, ratio in ratios.items()}
        for name in values:
            others = [n for n in values if n != name]
            cap = divergence_cap(ratios[name])
            spared = distance[name] < max(distance.values()) and divergence_cap(values[name] / values[middle]) is None
            if name == middle or cap is None or spared:
                continue
            kept = name == lowest and name in explained_low
            if not kept:
                capped[name] = min(weights[name], cap)
            notes.append((name, others, cap, kept))

    def share(names, amount):
        """Split this amount over the named models by base weight."""
        units = sum(base[n] for n in names)
        weights.update({n: Fraction(base[n]) / units * amount for n in names})

    if capped:
        weights.update(capped)
        share([n for n in weights if n not in capped], 1 - sum(capped.values()))
    lead = max(weights, key=weights.get)
    if len(weights) > 1 and weights[lead] > WEIGHT_LIMIT:
        # The excess goes to the other sound model, or back to the reduced ones when there is none.
        rest = [n for n in weights if n != lead]
        takers = [n for n in rest if n not in capped] or rest
        weights[lead] = WEIGHT_LIMIT
        share(takers, 1 - WEIGHT_LIMIT - sum(weights[n] for n in rest if n not in takers))
    return weights, notes


def weight_note(weights, name, others, cap, kept):
    """One plain line on why a model has the weight it has."""
    labels = {"DCF": "the cash flow estimate", "Comps": "peers", "Consensus": "analyst targets"}
    against = " and ".join(labels[n] for n in others)
    weight = f"{float(weights[name]):.1%}".replace(".0%", "%")
    if kept:
        return f"{name} weight kept at {weight} — far below {against}, but heavy CapEx is holding down free cash flow"
    sharply = " sharply" if cap == DIVERGENCE_CAPS[0][2] else ""
    return f"{name} weight reduced to {weight} — diverges{sharply} from {against}"


def dcf_flags(data, dcf):
    """Assumption checks to show next to the DCF. They do not change its weight."""
    if dcf.get("status") != "ok":
        return []
    flags = []
    share = dcf["pv_tv"] / dcf["enterprise_value"]
    if share > TERMINAL_SHARE_LIMIT:
        flags.append(f"DCF check · {share:.0%} of business value comes from cash after year 10 (above {TERMINAL_SHARE_LIMIT:.0%})")
    growth, outlook = dcf["projection_growth_rate"] / 100, growth_outlook(data)
    if outlook is not None and growth - outlook >= .05 and growth > 1.5 * outlook:
        flags.append(f"DCF check · year-1 growth of {growth:.1%} is well above the {outlook:z.1%} growth outlook")
    return flags


CONSENSUS_GAP = .20  # Explain any larger difference from the average analyst target.


def gap_driver(data, name, part, consensus, dcf):
    """The assumption behind a model that sits far from the average analyst target."""
    if name == "Comps":
        found = re.match(r"([\d.]+) times (expected earnings|last year’s earnings) per share", part["note"])
        if not found:
            return "peer multiples"
        multiple = float(found[1])
        own = " (half from its own past P/E)" if "equal weight" in part["note"] else ""
        return (f"peer multiples: {multiple:.1f}x {found[2]}{own}, against "
                f"{multiple * consensus / part['value']:.1f}x in analyst targets")
    text = "DCF cash flow assumptions"
    if not dcf or dcf.get("status") != "ok":
        return text
    net_debt = (dcf["total_debt"] - dcf["total_cash"]) / dcf["enterprise_value"]
    capex = capex_intensity(data)
    if part["value"] < consensus and net_debt >= .5:
        return f"{text}: debt net of cash takes {net_debt:.0%} of business value"
    if part["value"] < consensus and capex and capex["heavy"]:
        return f"{text}: CapEx takes {capex['share']:.0%} of operating cash flow"
    if part["value"] < consensus and dcf.get("normalized"):
        return f"{text}: it starts from the multi-year median, not the latest cash flow"
    return (f"{text}: {dcf['projection_growth_rate']:.1f}% first-year growth moving to {dcf['terminal_growth_rate']:.1f}%, "
            f"discounted at {dcf['discount_rate_wacc']:.1f}%")


def compute_blended_fair_value(data, dcf_fair_value=None, is_cashflow_outlier=False, dcf=None):
    """Normalize 2:2:1 units over usable methods, excluding flagged cash flows."""
    price = number(data.get("price"))
    warning = valuation_warning(data, valuation_gap_pct(price, dcf_fair_value))
    outlier = bool(is_cashflow_outlier or data.get("is_cashflow_outlier") or warning)
    exclusions = {}
    comps, basis = peer_fair_value(data, outlier, exclusions)
    target = (data.get("analyst_targets") or {}).get("mean") or data.get("targetMeanPrice")
    reduce_comps = fragile_earnings(data) and comps and (number(target) or 0) > 0
    if reduce_comps:
        basis = basis.rstrip(".") + ". With rapid growth and losses, we weight peers and analysts equally."
    parts = []
    for name, amount, units, note in [
        ("DCF", dcf_fair_value, 0 if outlier else 2, "Cash estimate left out" if outlier else "Value from future cash"),
        ("Comps", comps, 1 if reduce_comps else 2, basis),
        ("Consensus", target, 1, "Average analyst target"),
    ]:
        value = number(amount)
        if not units or value is None or value <= 0:
            value, units = None, 0
        parts.append(dict(name=name, value=value, weight=units, note=note))
    active = [p for p in parts if p["weight"]]
    fair, weight_notes, split_note = None, [], None
    if active:
        capex = capex_intensity(data)
        weights, found = damp_weights({p["name"]: p["value"] for p in active}, {p["name"]: p["weight"] for p in active},
                                      ("DCF",) if capex and capex["heavy"] else ())
        weight_notes = [weight_note(weights, *item) for item in found]
        # Exact fractions keep badge boundaries stable across missing methods.
        fair = number(sum(Fraction(str(p["value"])) * weights[p["name"]] for p in active))
        for p in active:
            p["weight"] = float(weights[p["name"]])
    agreement = "Only one estimate available" if active else "No estimates available"
    if len(active) >= 2:
        low, *_, high = sorted(active, key=lambda p: p["value"])
        spread = (high["value"] - low["value"]) / fair
        if high["value"] > (PAIR_SPLIT_LIMIT if len(active) == 2 else SPLIT_LIMIT) * low["value"]:
            split_note = SPLIT_NOTE
        agreement = ("Estimates are close" if spread <= .15 else "Estimates differ a little" if spread <= .35
                     else ESTIMATES_FAR_APART)
    # Check the initial blend once. Keep the flag even if removing cash narrows the gap.
    # When estimates are widely split, a DCF below the blend is not the one lifting it.
    blameless = split_note and parts[0]["value"] and parts[0]["value"] < fair
    if not outlier and not blameless and valuation_warning(data, valuation_gap_pct(price, fair)):
        return compute_blended_fair_value(data, dcf_fair_value, True, dcf)
    consensus = parts[2]["value"]
    divergence = None
    if consensus and fair and abs(fair - consensus) > CONSENSUS_GAP * consensus:
        driver = max(active, key=lambda p: abs(p["weight"] * (p["value"] - consensus)))
        cause = gap_driver(data, driver["name"], driver, consensus, dcf)
        direction = "below" if fair < consensus else "above"
        divergence = (f"Fair value is {abs(fair - consensus) / consensus:z.1%} {direction} "
                      f"12-month analyst consensus, mainly due to {cause}.")
    return dict(peer_exclusions=exclusions, divergence_note=divergence, weight_notes=weight_notes, split_note=split_note, reduced_comps=bool(reduce_comps),
                is_cashflow_outlier=outlier, blended_fair_value=fair, components=parts, agreement_level=agreement,
                current_price=price, upside_pct=fair_value_upside(price, fair))
