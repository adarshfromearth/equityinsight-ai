"""Keyless market data acquisition and quantitative research."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
import json
import logging
from pathlib import Path
from statistics import median
import threading
import time
import os
import re

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

from dcf_model import PEER_CEILINGS, clean_peers, distorted_peer, is_financial, latest_quarters, signed_trailing_fcf, discounted_flows, free_cash_flow, number
import finnhub_quotes as finnhub
from peer_selection import CURATED_PEERS, select_peers

LOG = logging.getLogger(__name__)
# An ampersand is allowed inside a plain symbol (M&M.NS), never beside "=" as in a query string.
SYMBOL = re.compile(r"[A-Z0-9^][A-Z0-9.^=\-]{0,23}|(?=.{3,24}$)[A-Z0-9]+&[A-Z0-9]+(?:-[A-Z0-9]+)?(?:\.[A-Z]{1,3})?")
ROWS = {
    "revenue": (0, "Total Revenue", "Operating Revenue"),
    "net_income": (0, "Net Income", "Net Income Common Stockholders"),
    "cost_of_revenue": (0, "Cost Of Revenue", "Cost Of Goods Sold"),
    "sga_expense": (0, "Selling General And Administration", "Selling General And Administrative"),
    "gross_profit": (0, "Gross Profit"),
    "operating_income": (0, "Operating Income"),
    "ebitda": (0, "EBITDA"),
    "ebit": (0, "EBIT", "Operating Income"),
    "tax_provision": (0, "Tax Provision", "Income Tax Expense"),
    "pretax_income": (0, "Pretax Income", "Income Before Tax"),
    "tax_rate": (0, "Tax Rate For Calcs", "Effective Tax Rate"),
    "total_cash": (2, "Cash Cash Equivalents And Short Term Investments",
                   "Cash And Cash Equivalents", "Cash"),
    "rd": (0, "Research And Development"),
    "cfo": (1, "Operating Cash Flow", "Cash Flow From Continuing Operating Activities"),
    "capex": (1, "Capital Expenditure", "Capital Expenditures"),
    "reported_fcf": (1, "Free Cash Flow"),
    "assets": (2, "Total Assets"),
    "liabilities": (2, "Total Liabilities Net Minority Interest", "Total Liabilities"),
    "retained_earnings": (2, "Retained Earnings"),
    "current_assets": (2, "Current Assets"),
    "current_liabilities": (2, "Current Liabilities"),
    "long_term_debt": (2, "Long Term Debt", "Long Term Debt And Capital Lease Obligation"),
    "debt": (2, "Total Debt"),
    "equity": (2, "Stockholders Equity"),
    "diluted_shares": (0, "Diluted Average Shares", "Diluted Weighted Average Shares"),
    "shares": (2, "Ordinary Shares Number", "Share Issued"),
}


def ratio(numerator, denominator):
    return number(numerator / denominator) if numerator is not None and denominator is not None and denominator > 0 else None


def percent(value):
    return None if value is None else number(value * 100)


def first(*values):
    return next((value for value in values if value is not None), None)


def safe(label, action, default, issues):
    try:
        result = action()
        return default if result is None else result
    except Exception as exc:
        LOG.info("%s unavailable: %s", label, exc)
        issues.append(f"{label} unavailable")
        return default


def frame(value):
    return value.copy() if isinstance(value, pd.DataFrame) else pd.DataFrame()


def income_breakdown(year):
    """Reconcile each statement without treating undisclosed R&D as zero."""
    revenue, gross, cost = (year.get(k) for k in ("revenue", "gross_profit", "cost_of_revenue"))
    operating, net = year.get("operating_income"), year.get("net_income")
    rd = year.get("rd")
    year["research_development"] = rd
    if revenue is not None:
        if gross is not None:
            year["cost_of_revenue"] = revenue - gross
        elif cost is not None:
            gross = year["gross_profit"] = revenue - cost
    year["other_tax_interest"] = operating - net if None not in (operating, net) else None
    year["sga_is_residual"] = False
    if None not in (gross, operating):
        residual = gross - operating - (rd or 0)
        if rd is None or year.get("sga_expense") != residual:
            year["sga_expense"] = residual
            year["sga_is_residual"] = True


def statements(ticker, issues):
    tables = [safe(label, lambda attr=attr: getattr(ticker, attr), None, issues)
              for label, attr in (("Income statement", "income_stmt"),
                                  ("Cash flow", "cashflow"), ("Balance sheet", "balance_sheet"))]
    return statement_records(*tables)


def statement_records(income, cash, balance, quarterly=False, raw=False):
    """Align sources by period end, never by column position."""
    tables = [frame(t) for t in (income, cash, balance)]
    normalized = []
    for table in tables:
        table.columns = pd.to_datetime(table.columns, errors="coerce", utc=True).tz_localize(None).normalize()
        # yfinance's get_* methods use CamelCase, while properties use spaced labels.
        table.index = [str(k).replace(" ", "") for k in table.index]
        normalized.append(table.loc[~table.index.duplicated(), table.columns.notna() & ~table.columns.duplicated()])
    records = []
    dates = sorted(set().union(*(table.columns for table in normalized)), reverse=True)
    if not quarterly:
        dates = dates[:3]
    for date in dates:
        year = {"fiscal_date": date.date().isoformat()}
        for field, (index, *aliases) in ROWS.items():
            table = normalized[index]
            keys = [alias.replace(" ", "") for alias in aliases]
            year[field] = first(*(number(table.at[key, date]) for key in keys
                                  if key in table.index and date in table.columns))
        if not quarterly and "DilutedEPS" in normalized[0].index and date in normalized[0].columns:
            year["diluted_eps"] = number(normalized[0].at["DilutedEPS", date])
        if quarterly and all(year[field] is None for field in ROWS):
            continue
        if raw:
            records.append(year)
            continue
        balance = normalized[2]
        if year["liabilities"] is None and year["assets"] is not None and date in balance.columns:
            equity_label = "TotalEquityGrossMinorityInterest"
            total_equity = number(balance.at[equity_label, date]) if equity_label in balance.index else None
            if total_equity is not None:
                year["liabilities"] = year["assets"] - total_equity
        derive_statement(year)
        records.append(year)
    return records


def derive_statement(year):
    income_breakdown(year)
    tax = ratio(year["tax_provision"], year["pretax_income"])
    year["effective_tax_rate"] = first(tax, year.pop("tax_rate", None))
    ca, cl = year["current_assets"], year["current_liabilities"]
    year["working_capital"] = ca - cl if ca is not None and cl is not None else None
    year["true_debt_to_equity"] = ratio(year["debt"], year["equity"])
    year["operating_margin_pct"] = percent(ratio(year["operating_income"], year["revenue"]))
    year["rd_intensity_pct"] = percent(ratio(year["rd"], year["revenue"]))


def statement_fcf(row):
    """Display the provider's FCF even when one component is undisclosed."""
    return first(number(row.get("reported_fcf")), free_cash_flow(row))


def trailing_statement(quarters, direct=(), info=None, notes=None, aligned=False):
    """Resolve each historical metric independently, without modifying model inputs.

    Fields can then end on different dates, which the notes name. With aligned, a field that
    does not cover the same 12 months as the statement is left out instead.
    """
    info = info or {}
    notes = [] if notes is None else notes
    quarters = sorted(quarters, key=lambda q: q["fiscal_date"], reverse=True)
    quote_date = pd.to_datetime(info.get("mostRecentQuarter"), unit="s", errors="coerce", utc=True)
    dates = [r["fiscal_date"] for r in [*quarters, *direct]]
    if pd.notna(quote_date):
        dates.append(quote_date.date().isoformat())
    if not dates:
        return None
    end = max(dates)
    latest = next((r for r in direct if r["fiscal_date"] == end), {})
    snapshots = [field for field, (source, *_) in ROWS.items() if source == 2]
    balance = next((q for q in quarters if any(q.get(k) is not None for k in snapshots)), {})
    result = {"fiscal_date": end}
    irregular = []
    quote_fields = {"revenue": "totalRevenue", "net_income": "netIncomeToCommon",
                    "cfo": "operatingCashflow", "reported_fcf": "freeCashflow"}
    for field in ROWS:
        if field in snapshots:
            result[field] = balance.get(field)
            continue
        value = number(latest.get(field))
        if value is None and field != "tax_rate":
            pairs = [(q["fiscal_date"], statement_fcf(q) if field == "reported_fcf" else number(q.get(field)))
                     for q in quarters]
            valid = [(d, v) for d, v in pairs if v is not None][:4]
            if len(valid) == 4:
                dates_used = [pd.Timestamp(d) for d, _ in valid]
                if valid[0][0] != end or any(not 75 <= (a-b).days <= 105
                                              for a, b in zip(dates_used, dates_used[1:])):
                    irregular.append(field.replace("_", " "))
                if not (aligned and field.replace("_", " ") in irregular):
                    value = sum(v for _, v in valid)
                    if field == "diluted_shares":
                        value /= 4
        if value is None and field in quote_fields:
            value = number(info.get(quote_fields[field]))
        result[field] = value
    if not any(result[k] is not None for k in ROWS if k not in snapshots and k != "tax_rate"):
        return None
    if balance and balance["fiscal_date"] != end:
        notes.append("Balance sheet as of " + balance["fiscal_date"])
    if irregular and not aligned:
        notes.append("Latest four available quarters differ from the TTM window for " + ", ".join(irregular))
    derive_statement(result)
    return result


def aligned_statement(quarters, direct=(), info=None, notes=None):
    """The newest trailing 12 months in which sales, profit and cash flow all end together.

    Yahoo can publish a quarter's revenue weeks before its profit and cash flow. Dividing one
    window's profit by another's revenue gives a false margin, so the column waits for both.
    """
    info, notes = info or {}, [] if notes is None else notes
    quote_date = pd.to_datetime(info.get("mostRecentQuarter"), unit="s", errors="coerce")
    ends = {row["fiscal_date"] for row in [*quarters, *direct]}

    def near(end):
        # The quote can name the exact fiscal close where statements use the month end.
        return pd.notna(quote_date) and abs((quote_date - pd.Timestamp(end)).days) <= 15

    if pd.notna(quote_date) and not any(map(near, ends)):
        ends.add(quote_date.date().isoformat())
    best, most = None, -1
    for end in sorted(ends, reverse=True):
        found = []
        quote = dict(info, mostRecentQuarter=pd.Timestamp(end, tz="UTC").timestamp()) if near(end) else {}
        row = trailing_statement([q for q in quarters if q["fiscal_date"] <= end],
                                 [r for r in direct if r["fiscal_date"] <= end], quote, found, aligned=True)
        filled = sum(row[key] is not None for key in ("revenue", "operating_income", "net_income", "cfo")) if row else -1
        if filled > most:
            best, most, kept = row, filled, found
    if best:
        notes.extend(kept)
        if best["fiscal_date"] != max(ends):
            notes.append(f"Newer results to {max(ends)} are incomplete, so TTM ends where sales, profit and cash flow are all available")
    return best


def fallback_trailing_fcf(statement, info, annual):
    """Trailing FCF when four dated quarters are incomplete, as (value, came from the quote).

    Yahoo's quoted freeCashflow is its own measure, not operating cash flow less CapEx, so the
    statements come first. Fiscal and calendar period ends can differ by days, so dates this
    close to the annual report describe the same year and the annual figure stands.
    """
    fiscal = pd.to_datetime(annual.get("fiscal_date"), errors="coerce", utc=True)

    def newer(date):
        return pd.isna(fiscal) or free_cash_flow(annual) is None or (pd.notna(date) and (date - fiscal).days > 45)

    statement = statement or {}
    flow = free_cash_flow(statement)
    if flow is not None:
        return (flow if newer(pd.to_datetime(statement.get("fiscal_date"), errors="coerce", utc=True)) else None), False
    if not newer(pd.to_datetime(info.get("mostRecentQuarter"), unit="s", errors="coerce", utc=True)):
        return None, False
    quoted, cfo = signed_trailing_fcf(None, info, annual), number(info.get("operatingCashflow"))
    if quoted is None or (cfo is not None and quoted > cfo):  # CapEx cannot add cash.
        return None, False
    return quoted, True


def resolve_statement_history(ticker, income, cash, balance, info, issues):
    quarters = statement_records(income, cash, balance, quarterly=True)
    trailing_income_frame = safe("Trailing income", lambda: ticker.get_income_stmt(freq="trailing"), None, issues)
    trailing_cash_frame = safe("Trailing cash flow", lambda: ticker.get_cash_flow(freq="trailing"), None, issues)
    direct = statement_records(trailing_income_frame, trailing_cash_frame, None, quarterly=True, raw=True)
    notes = []
    # The models keep reading ttm_statement. Only ttm_aligned is displayed.
    return dict(quarterly_financials=quarters, ttm_statement=trailing_statement(quarters, direct, info),
                ttm_aligned=aligned_statement(quarters, direct, info, notes), period_notes=notes)


def resolve_cash_flows(data):
    """Resolve headline flows without changing the annual DCF inputs."""
    row = next(iter(data.get("financials") or []), {})
    info = data.get("info") or {}
    metrics = data.get("metrics") or data.get("comparison_metrics") or {}
    cfo = first(number(row.get("cfo")), number(row.get("Operating Cash Flow")))
    capex = first(number(row.get("capex")), number(row.get("Capital Expenditure")),
                  number(row.get("Capital Expenditures")))
    annual = first(number(row.get("reported_fcf")), number(row.get("Free Cash Flow")),
                   number(row.get("free_cash_flow")), free_cash_flow(dict(cfo=cfo, capex=capex)))
    trailing = first(number(data.get("signed_ttm_fcf")), number(data.get("ttm_fcf")))
    if data.get("fcf_from_quote"):
        trailing = None
    fcf = first(trailing, annual,
                number(info.get("freeCashflow")), number(data.get("free_cash_flow")),
                number(metrics.get("current_fcf")), number(metrics.get("free_cash_flow")),
                number(metrics.get("freeCashflow")))
    operating = first(cfo if trailing is None else None, number(data.get("ttm_cfo")),
                      number(info.get("operatingCashflow")),
                      number(data.get("operating_cash_flow")), number(metrics.get("operating_cash_flow")),
                      number(metrics.get("operatingCashflow")))
    return fcf, operating


def financial_health(criteria):
    passed = [name for name, result in criteria.items() if result is True]
    failed = [name for name, result in criteria.items() if result is False]
    missing = [name for name, result in criteria.items() if result is None]
    return dict(score=len(passed), max_score=len(passed) + len(failed),
                passed_tests=passed, failed_tests=failed, unavailable_tests=missing)


def forensic(years, market_cap, sector=None, industry=None):
    latest, prior = (years + [{}, {}])[:2]
    a = lambda key: number(latest.get(key))
    b = lambda key: number(prior.get(key))

    def compare(left, right, predicate):
        return left, right, predicate(left, right) if left is not None and right is not None else None

    def pair(n, d):
        return ratio(a(n), a(d)), ratio(b(n), b(d))

    greater = lambda x, y: x > y
    comparisons = {
        "Positive ROA": compare(ratio(a("net_income"), a("assets")), 0, greater),
        "Positive operating cash flow": compare(a("cfo"), 0, greater),
        "Improving ROA": compare(*pair("net_income", "assets"), greater),
        "Cash flow exceeds net income": compare(a("cfo"), a("net_income"), greater),
        "Declining long-term debt / assets": compare(*pair("long_term_debt", "assets"), lambda x, y: x < y),
        "Improving current ratio": compare(*pair("current_assets", "current_liabilities"), greater),
        "No increase in annual shares": compare(a("shares"), b("shares"), lambda x, y: x <= y if min(x, y) > 0 else None),
        "Expanding gross margin": compare(*pair("gross_profit", "revenue"), greater),
        "Improving asset turnover": compare(*pair("revenue", "assets"), greater),
    }
    criteria = {key: result for key, (_, _, result) in comparisons.items()}
    excluded = is_financial(sector, industry)
    z = None
    if not excluded:
        terms = [ratio(a("working_capital"), a("assets")), ratio(a("retained_earnings"), a("assets")),
                 ratio(a("ebit"), a("assets")), ratio(market_cap, a("liabilities")),
                 ratio(a("revenue"), a("assets"))]
        if None not in terms:
            z = sum(weight * term for weight, term in zip((1.2, 1.4, 3.3, .6, 1), terms))
    zone = ("N/A (Sector Excluded)" if excluded else None if z is None else
            "Safe" if z > 2.99 else "Distress" if z < 1.81 else "Grey Zone")
    accrual = ratio(a("net_income") - a("cfo"), a("assets")) if a("net_income") is not None and a("cfo") is not None else None
    fcf, income = free_cash_flow(latest), number(a("net_income"))
    if fcf is not None and fcf <= 0:
        label = "Negative FCF"
    elif income is not None and income < 0:
        label = "Net Loss"
    elif None in (fcf, income, accrual):
        label = None
    else:
        label = "Cash-backed" if accrual <= .05 else "Accrual-heavy"
    health = financial_health(criteria)
    return {
        "financial_health": health,
        "piotroski_values": {key: (left, right) for key, (left, right, _) in comparisons.items()},
        "piotroski_score": health["score"] if health["max_score"] else None,
        "piotroski_passed": health["score"],
        "piotroski_assessed": health["max_score"], "piotroski_criteria": criteria, "altman_z": z,
        "altman_zone": zone,
        "accrual_ratio": accrual,
        "accrual_flag": label,
    }


NONPOSITIVE_FCF = "N/A (Negative Base FCF)"
FCF_NOTE = "Free cash flow is zero or negative, so the model has no positive starting value to grow."


def reverse_dcf(fcf, market_cap, wacc=.10, terminal_growth=.03):
    fcf, market_cap = number(fcf), number(market_cap)
    wacc, terminal_growth = number(wacc), number(terminal_growth)
    if fcf is None:
        return "N/A (Missing FCF)"
    if fcf <= 0:
        return NONPOSITIVE_FCF
    if market_cap is None or market_cap <= 0:
        return "N/A (Missing Market Cap)"
    if (number(wacc) is None or number(terminal_growth) is None
            or not wacc > terminal_growth > -1):
        return "N/A (Invalid Discount Assumptions)"

    def value(growth):
        _, pv, _, terminal = discounted_flows(fcf, growth, wacc, terminal_growth)
        return pv + terminal

    low, high = -.30, .60
    if not value(low) <= market_cap <= value(high):
        return "N/A (Outside -30% to +60%)"
    for _ in range(60):
        mid = (low + high) / 2
        if value(mid) < market_cap:
            low = mid
        else:
            high = mid
    return (low + high) / 2


@st.cache_data(ttl=3600, max_entries=256, show_spinner=False)
def earnings_dates(ticker):
    today = date.today()
    result = {}
    try:
        company = yf.Ticker(ticker)  # An ISIN-shaped symbol makes this constructor call Yahoo.
        dates = company.get_earnings_dates(limit=12)
        if dates is not None:
            for stamp, row in dates.sort_index().iterrows():
                day = stamp.date()
                actual = number(row.get("Reported EPS"))
                if day <= today and actual is not None:
                    result.setdefault("reported_dates", []).append(day.isoformat())
                    estimate = number(row.get("EPS Estimate"))
                    surprise = number(row.get("Surprise(%)")) if estimate is None else actual - estimate
                    if surprise is not None:
                        result.setdefault("surprises", {})[day.isoformat()] = (surprise > 0) - (surprise < 0)
                    result.update(last=day.isoformat(), actual=actual, estimate=estimate)
                elif day > today:
                    result.setdefault("next", day.isoformat())
    except Exception as exc:
        LOG.info("Yahoo earnings history unavailable for %s (%s)", ticker, type(exc).__name__)
    if "next" not in result:
        try:
            upcoming = [d for d in yf.Ticker(ticker).calendar.get("Earnings Date", []) if d > today]
            if upcoming:
                result["next"] = min(upcoming).isoformat()
        except Exception as exc:
            LOG.info("Yahoo calendar unavailable for %s (%s)", ticker, type(exc).__name__)
    return result


def yahoo_history(symbol):
    return yf.Ticker(symbol).history(period="2y", auto_adjust=True, timeout=12)


def history(symbol, issues, *, include_volume=False):
    table = frame(safe(f"{symbol} history", lambda: yahoo_history(symbol), None, issues))
    close = pd.to_numeric(table.get("Close", pd.Series(dtype=float)), errors="coerce").dropna()
    close = close[close > 0].sort_index()
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    close = close[~close.index.duplicated(keep="last")]
    if not include_volume:
        return close
    volume = pd.to_numeric(table.get("Volume", pd.Series(dtype=float)), errors="coerce")
    volume.index = pd.DatetimeIndex(volume.index).tz_localize(None).normalize()
    return close, volume[~volume.index.duplicated(keep="last")].reindex(close.index)


def price_action(close, spy):
    prices = close.rename("Close").to_frame()
    for window in (50, 200):
        prices[f"SMA {window}"] = close.rolling(window).mean()
    if not prices.empty and isinstance(prices.index, pd.DatetimeIndex):
        prices = prices.loc[prices.index[-1] - pd.DateOffset(years=1):]
        close = prices["Close"]
    changes = close.diff().dropna()
    rsi = None
    if len(changes) >= 14:
        gains, losses = changes.clip(lower=0), -changes.clip(upper=0)
        average_gain, average_loss = gains.iloc[:14].mean(), losses.iloc[:14].mean()
        for gain, loss in zip(gains.iloc[14:], losses.iloc[14:]):
            average_gain = (13 * average_gain + gain) / 14
            average_loss = (13 * average_loss + loss) / 14
        rsi = 100 - 100 / (1 + average_gain / average_loss) if average_loss else (100.0 if average_gain else 50.0)
    # Align window endpoints for different exchange calendars without requiring identical daily sessions.
    aligned = pd.concat([close.rename("stock"), spy.rename("spy")], axis=1, join="inner").dropna()
    alpha = None
    if len(aligned) >= 2 and (aligned.index[-1] - aligned.index[0]).days >= 330:
        returns = aligned.iloc[-1] / aligned.iloc[0] - 1
        alpha = number((returns["stock"] - returns["spy"]) * 100)
    annual_return = None
    if len(close) >= 2 and (close.index[-1] - close.index[0]).days >= 360 and close.iloc[0] > 0:
        annual_return = number((close.iloc[-1] / close.iloc[0] - 1) * 100)
    latest = prices.iloc[-1] if not prices.empty else {}
    return {"history": prices, "sma50": number(latest.get("SMA 50")),
            "sma200": number(latest.get("SMA 200")), "adjusted_close": number(latest.get("Close")),
            "return_1y_pct": annual_return, "rsi14": number(rsi), "alpha_pct": alpha,
            "drawdown_pct": number((close.iloc[-1] / close.max() - 1) * 100) if len(close) else None}


_sec_lock = threading.Lock()
_next_sec_request = 0.0
_sec_retry_from = 0.0
SEC_RETRY_SECONDS = 2   # The longest wait before the single retry, whatever Retry-After asks for.
SEC_RETRY_COOLDOWN = 30  # After a failed retry, requests fail at once so a page of filings cannot queue up waits.


def sec_user_agent():
    try:
        value = st.secrets.get("SEC_USER_AGENT")
    except (FileNotFoundError, KeyError):
        value = None
    return str(value or "").strip() or os.environ.get("SEC_USER_AGENT", "").strip()


def _sec_get(url, header):
    # Share a conservative request budget across Streamlit sessions and workers.
    global _next_sec_request
    with _sec_lock:
        time.sleep(max(0, _next_sec_request - time.monotonic()))
        _next_sec_request = time.monotonic() + 0.15
    return requests.get(url, headers={"User-Agent": header}, timeout=(5, 10))


def sec_response(url):
    """One request, plus a single short retry when EDGAR is rate limiting (429) or overloaded (503)."""
    global _sec_retry_from
    header = sec_user_agent()
    if not header:
        raise requests.RequestException("Add SEC_USER_AGENT to .streamlit/secrets.toml for SEC filings.")
    response = _sec_get(url, header)
    if response.status_code in (429, 503) and time.monotonic() >= _sec_retry_from:
        asked = number(response.headers.get("Retry-After"))  # A date or a missing header means one second.
        time.sleep(min(SEC_RETRY_SECONDS, max(0, 1 if asked is None else asked)))
        response = _sec_get(url, header)
        if response.status_code in (429, 503):
            _sec_retry_from = time.monotonic() + SEC_RETRY_COOLDOWN
    response.raise_for_status()
    return response


# Whole SEC files can be large, so keep few of them.
@st.cache_data(ttl=3600, max_entries=32, show_spinner=False)
def sec_json(url):
    return sec_response(url).json()


# Also supplies the quick picks when EDGAR is unavailable.
_MAJOR_COMPANIES = {
    "SPCX": "Space Exploration Technologies Corp.", "TSM": "Taiwan Semiconductor Manufacturing Co.",
    "BA": "Boeing Co.",
    "MSFT": "Microsoft Corporation", "NVDA": "NVIDIA Corporation",
    "ABBV": "AbbVie Inc.", "JPM": "JPMorgan Chase & Co.",
    "WMT": "Walmart Inc.", "AAPL": "Apple Inc.", "AMZN": "Amazon.com, Inc.",
    "GOOGL": "Alphabet Inc.", "GOOG": "Alphabet Inc.", "META": "Meta Platforms, Inc.",
    "BRK-B": "Berkshire Hathaway Inc.", "TSLA": "Tesla, Inc.", "AVGO": "Broadcom Inc.",
    "LLY": "Eli Lilly and Company", "V": "Visa Inc.", "MA": "Mastercard Incorporated",
    "UNH": "UnitedHealth Group Incorporated", "XOM": "Exxon Mobil Corporation",
    "JNJ": "Johnson & Johnson", "COST": "Costco Wholesale Corporation",
    "HD": "Home Depot, Inc.", "PG": "Procter & Gamble Company", "BAC": "Bank of America Corporation",
    "KO": "Coca-Cola Company", "PEP": "PepsiCo, Inc.", "NFLX": "Netflix, Inc.",
    "AMD": "Advanced Micro Devices, Inc.", "CRM": "Salesforce, Inc.", "ORCL": "Oracle Corporation",
    "GS": "Goldman Sachs Group, Inc.", "DIS": "Walt Disney Company", "IBM": "International Business Machines Corporation",
}


def _company_name(value):
    words = re.sub(r"[^\w]+", " ", value.casefold().replace("&", " and ")).strip()
    return re.sub(r"(?:\s+(?:incorporated|inc|corp|corporation|limited|ltd|plc|co|company))+$", "", words)


POPULAR_TICKERS = ("MSFT", "NVDA", "AAPL", "SPCX", "ABBV", "JPM", "GOOGL", "AMZN", "META", "TSLA", "COST")


@st.cache_data(ttl=86400, max_entries=1, show_spinner=False)
def _sec_directory():
    rows = sec_json("https://www.sec.gov/files/company_tickers.json")
    companies, ciks = {}, {}
    for row in rows.values():
        ticker = str(row.get("ticker") or "").strip().upper()
        title = " ".join(str(row.get("title") or "").split())
        if title and SYMBOL.fullmatch(ticker):
            companies.setdefault(ticker, title)
            if row.get("cik_str") is not None:
                ciks.setdefault(ticker, int(row["cik_str"]))
    if not companies:
        raise ValueError("SEC returned no usable company tickers")
    return companies, ciks


# Retry outages after five minutes without shortening the successful SEC cache.
@st.cache_data(ttl=300, max_entries=1, show_spinner=False)
def get_company_directory():
    """Return pinned symbols first, then the rest in ticker order."""
    try:
        companies, _ = _sec_directory()
        source = "SEC"
    except (requests.RequestException, ValueError, AttributeError, TypeError) as exc:
        LOG.warning("SEC company directory unavailable (%s): %s", type(exc).__name__, exc)
        source = "offline SEC snapshot"
        try:
            companies = json.loads(Path(__file__).with_name("sec_companies.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            LOG.warning("Offline SEC snapshot unavailable: %s", error)
            companies, source = _MAJOR_COMPANIES.copy(), "curated list"
    for symbol in POPULAR_TICKERS:
        companies.setdefault(symbol, _MAJOR_COMPANIES[symbol])
    ordered = {symbol: companies[symbol] for symbol in POPULAR_TICKERS}
    ordered.update(sorted(companies.items()))
    print(f"Security Search: loaded {len(ordered):,} tickers from {source}", flush=True)
    return ordered


@st.cache_data(ttl=3600, max_entries=256, show_spinner=False)
def verify_yahoo_symbol(query):
    """Look up the requested symbol directly, independent of Yahoo search rankings."""
    try:
        metadata = yf.Ticker(query).get_history_metadata()
        return (metadata.get("symbol") or "").strip().upper() == query
    except Exception as exc:
        LOG.warning("Ticker lookup unavailable for %s: %s", query, exc)
        return False


@st.cache_data(ttl=3600, max_entries=256, show_spinner=False)
def _search_equity(query):
    try:
        quotes = yf.Search(query, max_results=5).quotes
        for quote in quotes or []:
            symbol = str(quote.get("symbol") or "").strip().upper()
            if quote.get("quoteType") == "EQUITY" and symbol == query and SYMBOL.fullmatch(symbol):
                return symbol
    except Exception as exc:
        LOG.warning("Company search unavailable: %s", exc)
    return ""


COMMON_ALIASES = {
    "spacex": "SPCX", "google": "GOOGL", "alphabet": "GOOGL", "facebook": "META",
    "jp morgan": "JPM", "jpmorgan": "JPM", "berkshire": "BRK-B", "coca cola": "KO",
    "coke": "KO", "tsmc": "TSM", "taiwan semiconductor": "TSM", "amd": "AMD",
    "boeing": "BA", "amazon": "AMZN", "microsoft": "MSFT", "apple": "AAPL",
    "nvidia": "NVDA", "tesla": "TSLA",
}


def _search_key(text):
    return "".join(c for c in text.casefold() if c.isalnum())




def _search_index(universe):
    return tuple((symbol, _search_key(symbol), _search_key(title))
                 for symbol, title in universe.items())


@st.cache_resource(ttl=86400, show_spinner=False)
def _live_directory():
    universe = get_company_directory()
    return universe, _search_index(universe)


def _rank_matches(raw, universe, index):
    key = _search_key(raw)
    if not key or len(raw) > 200:
        return {}
    ranked = {}

    def offer(symbol, tier, quality, length):
        score = (tier, quality, symbol not in _MAJOR_COMPANIES, length, symbol)
        if symbol not in ranked or score < ranked[symbol]:
            ranked[symbol] = score

    for alias, symbol in COMMON_ALIASES.items():
        name = _search_key(alias)
        if symbol in universe and name.startswith(key):
            offer(symbol, 2, name != key, len(name))

    for symbol, ticker, name in index:
        if ticker == key:
            offer(symbol, 1, symbol != raw.upper(), len(symbol))
        elif ticker.startswith(key):
            offer(symbol, 3, 0, len(symbol))
        if key in name:
            exact = name == key or _search_key(_company_name(universe[symbol])) == key
            offer(symbol, 4, 0 if exact else 1 if name.startswith(key) else 2, len(name))

    return ranked


def search_ticker_suggestions(searchterm: str) -> list[tuple[str, str]]:
    """Return display labels and symbols in server rank order, including alternatives."""
    raw = (searchterm or "").strip()
    universe, index = _live_directory()
    symbols = POPULAR_TICKERS
    if raw:
        ranked = _rank_matches(raw, universe, index)
        symbols = sorted(ranked, key=ranked.get)[:8]
    return [(f"{symbol} · {universe[symbol]}", symbol) for symbol in symbols if symbol in universe]


def resolve_ticker_query(query, universe):
    """Rank a ticker-to-title mapping. Return a symbol or up to five (symbol, title) choices."""
    raw = (query or "").strip()
    if raw.upper() in universe:
        return raw.upper(), []
    ranked = _rank_matches(raw, universe, _search_index(universe))
    if not ranked:
        return None, []
    choices = sorted(ranked, key=ranked.get)[:5]
    best = choices[0]
    tier, quality = ranked[best][:2]
    unique_exact_name = quality == 0 and all(ranked[s][:2] != (4, 0) for s in choices[1:])
    if tier < 4 or len(choices) == 1 or unique_exact_name:
        return best, []
    return None, [(s, universe[s]) for s in choices]


def search_companies(query):
    """Also accept exact non-SEC equity symbols, never a provider's fuzzy first hit."""
    raw = (query or "").partition(" · ")[0].strip()
    symbol, choices = resolve_ticker_query(raw, get_company_directory())
    if symbol or choices or not SYMBOL.fullmatch(raw.upper()):
        return symbol, choices
    return _search_equity(raw.upper()) or None, []


def resolve_ticker(query: str) -> str:
    """Preserve the single-symbol interface for callers without a suggestion UI."""
    symbol, _ = search_companies(query)
    return symbol or ""


def sec_symbols():
    return _sec_directory()[1]


def business_overview(text):
    """Keep the opening two sentences without splitting corporate suffixes or initials."""
    clean = " ".join(str(text or "").split())
    parts = re.split(r"(?<!\bInc\.)(?<!\bLtd\.)(?<!\bCorp\.)(?<!\bCo\.)(?<!\b[A-Z]\.)(?<=[.!?])\s+(?=[A-Z0-9])", clean, maxsplit=2)
    return " ".join(parts[:2])


def filing_title(form):
    code = str(form).strip().removeprefix("Form ")
    labels = {"10-K": "Annual Report", "10-Q": "Quarterly Report", "8-K": "Current Report",
              "20-F": "Foreign Issuer Annual Report", "40-F": "Canadian Issuer Annual Report",
              "6-K": "Foreign Issuer Report"}
    return f"Form {code} — {labels[code]}" if code in labels else f"Form {code}"


def sec_cik(symbol):
    cik = {"MSFT": 789019, "NVDA": 1045810}.get(symbol)
    if cik is None:
        cik = sec_symbols().get(symbol.replace(".", "-"))
    return cik


def filings(symbol):
    cik = sec_cik(symbol)
    if cik is None:
        return []
    recent = sec_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")["filings"]["recent"]
    rows = []
    descriptions = recent.get("primaryDocDescription") or []
    for index, (form, date, accession, document) in enumerate(zip(
        recent["form"], recent["filingDate"], recent["accessionNumber"], recent["primaryDocument"],
    )):
        if form not in {"10-K", "10-Q", "8-K", "20-F", "40-F", "6-K"}:
            continue
        description = descriptions[index] if index < len(descriptions) else None
        rows.append({"form": form, "filingDate": date, "date": date, "description": description or form, "title": filing_title(form),
                     "url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{document}"})
    return rows


def mapping(value):
    return value if isinstance(value, dict) else {}


class QuoteError(RuntimeError):
    """Yahoo refused or returned an incomplete quote. Worth retrying later."""


class QuoteNotFound(LookupError):
    """Yahoo does not know the symbol. Retrying cannot help."""


class _YahooErrors(logging.Handler):
    """yfinance logs a refused quote and returns a near-empty record. Keep the reason for the calling thread."""
    seen = threading.local()

    def emit(self, record):
        self.seen.text = record.getMessage()


_YAHOO_LOG = logging.getLogger("yfinance")
for _handler in [h for h in _YAHOO_LOG.handlers if type(h).__name__ == "_YahooErrors"]:
    _YAHOO_LOG.removeHandler(_handler)  # Streamlit can reload this module in the same process.
_YAHOO_LOG.addHandler(_YahooErrors(level=logging.ERROR))

_QUOTE_SLOTS = threading.BoundedSemaphore(2)  # Yahoo throttles bursts, so the whole app shares two slots.
QUOTE_BACKOFF = (0, 1, 3)  # Seconds before each attempt.
QUOTE_COOLDOWN = 60
SAVED_QUOTE_SECONDS = 86400


@st.cache_data(ttl=3600, max_entries=512, show_spinner=False)
def yahoo_quote(symbol):
    """One attempt. A refused or empty response raises, so only real quotes are ever cached."""
    _YahooErrors.seen.text = ""
    with _QUOTE_SLOTS:
        info = mapping(yf.Ticker(symbol).info)
    problem = getattr(_YahooErrors.seen, "text", "")
    missing = "404" in problem[:20]
    named = bool(info.get("longName") or info.get("shortName"))
    if missing and not named:
        raise QuoteNotFound(problem)
    if not named or (problem and not missing):
        raise QuoteError(problem or "Yahoo returned no company details")
    return info


def yahoo_error(exc):
    """Short single-line reason that is safe to log."""
    text = re.sub(r"(crumb=)[^&\s]+", r"\1…", " ".join(str(exc).split()))
    return f"{type(exc).__name__}: {text[:300]}"


@st.cache_resource(show_spinner=False)
def company_basics():
    """Name, sector, industry and currencies for large listings. Refreshed by build_company_basics.py."""
    try:
        return json.loads(Path(__file__).with_name("company_basics.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        LOG.warning("Saved company details unavailable: %s", exc)
        return {}


def basic_details(symbol):
    row = company_basics().get(symbol)
    if not row:
        return {}
    keys = ("longName", "sector", "industry", "currency", "financialCurrency")
    return dict({k: v for k, v in zip(keys, row) if v}, quoteType="EQUITY")


CHART_FIELDS = ("currency", "longName", "shortName", "fullExchangeName", "regularMarketPrice", "regularMarketChangePercent",
                "regularMarketDayHigh", "regularMarketDayLow", "fiftyTwoWeekHigh", "fiftyTwoWeekLow")


def chart_quote(symbol):
    """Price, currency and name from the chart endpoint, which often works while quotes are refused."""
    try:
        # The metadata object only looks like a dict, and some of its other keys fetch more data.
        meta = yf.Ticker(symbol).get_history_metadata()
        found = {k: v for k in CHART_FIELDS if (v := meta.get(k)) is not None}
        kind = meta.get("instrumentType")
    except Exception as exc:
        LOG.info("Chart details unavailable for %s: %s", symbol, yahoo_error(exc))
        return {}
    if found.get("regularMarketPrice"):
        found["currentPrice"] = found["regularMarketPrice"]
    if kind:
        found["quoteType"] = kind
    return found


PENCE = {"GBp", "GBX"}
# Yahoo quotes these in pence. Per-share earnings, dividends and market cap already arrive in pounds.
_PENCE_FIELDS = ("currentPrice", "regularMarketPrice", "previousClose", "regularMarketPreviousClose", "open",
                 "regularMarketOpen", "dayHigh", "dayLow", "regularMarketDayHigh", "regularMarketDayLow",
                 "fiftyTwoWeekHigh", "fiftyTwoWeekLow", "fiftyDayAverage", "twoHundredDayAverage",
                 "targetMeanPrice", "targetMedianPrice", "targetHighPrice", "targetLowPrice", "bid", "ask")


def pence_to_pounds(info):
    """Return a London quote in pounds. Other quotes pass through unchanged."""
    if info.get("currency") not in PENCE:
        return info
    out = dict(info, currency="GBP", quoted_in_pence=True)
    for key in _PENCE_FIELDS:
        value = number(out.get(key))
        if value is not None:
            out[key] = value / 100
    return out


SNAPSHOT_PATH = Path(__file__).with_name("data") / "yahoo_snapshot.json"
SNAPSHOT_SECONDS = 7 * 86400
SNAPSHOT_TIME = "%Y-%m-%dT%H:%M:%SZ"
SNAPSHOT_MAX_MOVE = 1.4  # A larger price move suggests a split, so the saved per-share figures no longer apply.


def quote_complete(info):
    """Whether a quote has a price and currency, plus a market value for a company."""
    price = first(number(info.get("currentPrice")), number(info.get("regularMarketPrice")))
    return bool(price and price > 0 and info.get("currency")
                and (info.get("quoteType") != "EQUITY" or (number(info.get("marketCap")) or 0) > 0))


@st.cache_resource(max_entries=1, show_spinner=False)
def _snapshot_tickers(path, modified):
    """The saved file. Its modified time is part of the cache key, so a daily refresh is picked up."""
    try:
        return mapping(json.loads(Path(path).read_text(encoding="utf-8")).get("tickers"))
    except (OSError, ValueError, AttributeError) as exc:
        LOG.warning("Yahoo snapshot unavailable: %s", exc)
        return {}


def snapshot_entry(symbol):
    """Complete data under 7 days old from build_yahoo_snapshot.py, with its age reference "at", or {}."""
    try:
        entry = mapping(_snapshot_tickers(str(SNAPSHOT_PATH), SNAPSHOT_PATH.stat().st_mtime_ns).get(symbol))
        at = datetime.strptime(entry["fetched_at"], SNAPSHOT_TIME).replace(tzinfo=timezone.utc).timestamp()
    except (OSError, KeyError, TypeError, ValueError):
        return {}
    if time.time() - at >= SNAPSHOT_SECONDS or not quote_complete(mapping(entry.get("info"))):
        return {}
    return dict(entry, at=at)


def snapshot_quote(entry, chart=None):
    """The saved quote with the current chart price when there is one, or {} when the two do not fit together."""
    if not entry:
        return {}
    info, chart = entry["info"], chart or {}
    live = number(chart.get("currentPrice"))
    if live and live > 0 and chart.get("currency") == info["currency"]:
        saved = first(number(info.get("currentPrice")), number(info.get("regularMarketPrice")))
        if not 1 / SNAPSHOT_MAX_MOVE <= live / saved <= SNAPSHOT_MAX_MOVE:
            return {}
        # The saved close and time belong to an earlier session.
        info = {k: v for k, v in info.items() if k not in ("previousClose", "regularMarketPreviousClose",
                                                           "regularMarketChangePercent", "regularMarketTime")}
        info.update(chart)
    return pence_to_pounds(dict(info, quote_source="snapshot", quote_snapshot_date=entry["fetched_at"][:10]))


def quote(symbol, issues):
    """Yahoo's quote, or else the saved snapshot, Finnhub's, or basic details marked quote_unavailable.

    A quote this process loaded after the snapshot was taken replaces it.
    """
    memory = _last_good()
    saved, failures, now = memory["quotes"], memory["failures"], time.time()
    with _memory_lock:  # Other threads add failures, and a dict cannot change size during a loop.
        recent = list(failures.values())
    if now - failures.get(symbol, 0) < QUOTE_COOLDOWN:
        delays = ()  # This symbol just failed. Do not ask again on every rerun.
    elif any(now - at < QUOTE_COOLDOWN for at in recent):
        delays = (0,)  # Yahoo is refusing other symbols, so skip the retries.
    else:
        delays = QUOTE_BACKOFF
    for attempt, delay in enumerate(delays, 1):
        time.sleep(delay)
        try:
            info = yahoo_quote(symbol)
        except QuoteNotFound as exc:
            LOG.info("Yahoo has no quote for %s (%s)", symbol, yahoo_error(exc))
            break
        except Exception as exc:
            LOG.warning("Yahoo quote for %s did not load (attempt %d of %d), using saved details if needed. %s",
                        symbol, attempt, len(delays), yahoo_error(exc))
            _remember(failures, symbol, time.time())
        else:
            failures.pop(symbol, None)
            if not quote_complete(info) and snapshot_entry(symbol):
                LOG.warning("Yahoo quote for %s is incomplete, using the saved snapshot", symbol)
                yahoo_quote.clear(symbol)  # Ask again next time instead of reusing the thin answer.
                break
            _remember(saved, symbol, (time.time(), dict(info)))  # Callers add fields to the quote they receive.
            return pence_to_pounds(info)
    issues.append(f"{symbol} quote details unavailable")
    chart, entry = chart_quote(symbol), snapshot_entry(symbol)
    stored = snapshot_quote(entry, chart)
    live = {} if stored else finnhub.price_fields(symbol)
    at, info = saved.get(symbol, (0, None))
    if info and now - at < SAVED_QUOTE_SECONDS and not (stored and entry["at"] > at):
        # The previous close is from an earlier session, so today's change comes from the live sources.
        kept = {k: v for k, v in info.items() if k not in ("previousClose", "regularMarketPreviousClose",
                                                           "regularMarketChangePercent")}
        return pence_to_pounds({**kept, **chart, **live, "quote_saved": True})
    if stored:
        return stored
    basics = {**basic_details(symbol), **chart, **live}
    if live:
        if "." not in symbol:
            basics.setdefault("currency", "USD")  # A symbol without a market suffix trades in the US.
        if details := finnhub.company_fields(symbol, basics):
            return pence_to_pounds({**basics, **details})
    return pence_to_pounds(dict(basics, quote_unavailable=True))


UNSUPPORTED_KINDS = {"CRYPTOCURRENCY": "Cryptocurrencies", "INDEX": "Market indices",
                     "CURRENCY": "Currency pairs", "FUTURE": "Futures contracts", "OPTION": "Options"}


def unsupported_reason(data):
    """Explain why a symbol has no company research, or return an empty string."""
    kind = str(data.get("quoteType") or "").upper()
    if kind in UNSUPPORTED_KINDS:
        return (f"Not supported: {UNSUPPORTED_KINDS[kind].lower()} have no company financials. "
                "Search for a listed company or fund.")
    if kind in ("", "NONE") and number(data.get("price")) is None:
        return "Ticker not found, or its data is temporarily unavailable. Check the symbol and try again."
    return ""


def statement_fx_rate(statement, quote_currency, issues):
    """Quote units per statement unit. Never assume parity for a failed pair."""
    if not statement or not quote_currency:
        return None
    if statement == quote_currency:
        return 1.0
    units = {"GBp": ("GBP", 100), "ZAc": ("ZAR", 100), "ILA": ("ILS", 100)}
    base, base_scale = units.get(statement, (statement, 1))
    target, target_scale = units.get(quote_currency, (quote_currency, 1))
    rate = 1.0
    if base != target:
        pair = f"{base}{target}=X"
        info = quote(pair, issues)
        rate = first(number(info.get("regularMarketPrice")), number(info.get("currentPrice")))
        if rate is None or rate <= 0:
            issues.append(f"No usable FX rate for {pair}")
            return None
    return rate * target_scale / base_scale


def industry_rank(active, candidate):
    """Exact provider classification first, then explicitly related sub-industries."""
    def labels(info):
        return {re.sub("[^a-z0-9]", "", str(info.get(k) or "").lower())
                for k in ("industryKey", "industry", "Industry")} - {"", "na", "none", "unknown", "nan"}
    own, other = labels(active), labels(candidate)
    if own & other:
        return 0
    for group in ({"grocerystores", "discountstores"}, {"banksregional", "banksdiversified"},
                  {"softwareapplication", "softwareinfrastructure"},
                  {"insurancepropertycasualty", "insurancediversified"}):
        if own & group and other & group:
            return 1
    return None


def forward_pe_multiple(reported, price, forward_eps):
    """Only a missing provider multiple permits a price/forecast fallback."""
    value = number(reported)
    if value is None:
        price, eps = number(price), number(forward_eps)
        if price and price > 0 and eps and eps > 0:
            value = number(price / eps)
    return value if valid_peer_value(value, "Forward P/E") else None


def price_to_book(reported, cap, equity, currency=None, reporting=None):
    if valid_peer_value(reported, "Price / Book"):
        return number(reported)
    if currency and reporting and currency != reporting:
        return None
    cap, equity = number(cap), number(equity)
    if cap and cap > 0 and equity and equity > 0:
        derived = cap / equity
        if valid_peer_value(derived, "Price / Book"):
            return derived
    return None


def fund_label(data):
    kind = str(data.get("quoteType") or (data.get("info") or {}).get("quoteType") or "").upper()
    if kind == "ETF":
        return "Exchange-Traded Fund (ETF)"
    if kind in {"FUND", "MUTUALFUND", "TRUST", "UNITTRUST", "CLOSEDENDFUND"}:
        return "Investment fund or trust"
    return ""


FUND_NOTICE = ("DCF, corporate SWOT and earnings workflows apply to individual equities. "
               "Individual-stock peer multiples do not apply to this fund.")


def comparable_ev(info, foreign=False):
    trading = info.get("currency")
    reporting = info.get("financialCurrency") or info.get("financial_currency") or info.get("reporting_currency")
    if foreign or (reporting and trading != reporting) or (
            info.get("enterpriseValueCurrency") and info.get("ebitdaCurrency")
            and info["enterpriseValueCurrency"] != info["ebitdaCurrency"]):
        ev_unit = info.get("enterpriseValueCurrency") or trading
        earnings_unit = info.get("ebitdaCurrency") or reporting
        ev, earnings = number(info.get("enterpriseValue")), number(info.get("ebitda"))
        if not ev_unit or ev_unit != earnings_unit or not ev or not earnings or min(ev, earnings) <= 0:
            return None
        multiple = number(ev / earnings)
        pe = number(info.get("trailingPE") or info.get("trailing_pe"))
        if pe and pe > 0 and (not multiple or not .1 <= multiple / pe <= 10):
            return None
        return multiple
    return number(info.get("enterpriseToEbitda"))


def converted_price_sales(cap, sales, fx):
    """FX is trading-currency units per reporting-currency unit."""
    cap, sales, fx = map(number, (cap, sales, fx))
    if None in (cap, sales, fx) or min(cap, sales, fx) <= 0:
        return None
    multiple = ratio(cap, sales * fx)
    return multiple if valid_peer_value(multiple, "P/S") else None


def comparison_metrics(info, equity=None):
    price_sales = number(info.get("priceToSalesTrailing12Months"))
    if info.get("financialCurrency") and info["financialCurrency"] != info.get("currency"):
        price_sales = converted_price_sales(info.get("marketCap"), info.get("totalRevenue"),
                                            info.get("fx_to_quote_currency"))
    # Yahoo returns debt/equity in percentage points and margins as fractions.
    financial = is_financial(info.get("sector") or info.get("sectorKey"), info.get("industry") or info.get("industryKey"))
    return {
        "Trailing P/E": number(info.get("trailingPE")),
        "Forward P/E": forward_pe_multiple(info.get("forwardPE"),
                                           first(number(info.get("currentPrice")), number(info.get("regularMarketPrice"))),
                                           info.get("forwardEps")),
        "EV/EBITDA": None if financial else comparable_ev(info),
        "P/S": price_sales,
        "Operating Margin (%)": None if financial else percent(number(info.get("operatingMargins"))),
        "Net Margin (%)": percent(number(info.get("profitMargins"))),
        "Rev Growth YoY (%)": percent(number(info.get("revenueGrowth"))),
        "ROE (%)": percent(number(info.get("returnOnEquity"))),
        "ROA (%)": percent(number(info.get("returnOnAssets"))),
        "Price / Book": price_to_book(info.get("priceToBook"), info.get("marketCap"),
                                      first(equity, info.get("totalStockholderEquity")),
                                      info.get("currency"), info.get("financialCurrency")),
        "Debt / Equity": None if financial else ratio(number(info.get("debtToEquity")), 100),
    }


def valid_peer_value(value, column):
    v = number(value)
    if v is None:
        return False
    if column == "ROA (%)":
        return -50 <= v <= 50
    if column == "Price / Book":
        return .05 <= v < 50
    if column in {"ROE (%)", "ROE"}:
        return -100 <= v <= 150
    if column.startswith(("Rev Growth", "Revenue Growth")):
        return v <= 150
    if column in {"EV/EBITDA", "EV / EBITDA"}:
        return 1 <= v < 150
    if column == "P/S":
        return 0 < v < 100
    if column.endswith("P/E"):
        return 0 < v < 250
    return column != "Debt / Equity" or v >= 0


def peer_ratio_count(row):
    """Count eligible comparison cells, counting the multiple column only once."""
    keys = ("Rev Growth YoY (%)", "Operating Margin (%)", "Net Margin (%)",
            "ROE (%)", "Trailing P/E", "Debt / Equity")
    if row.get("financial_institution"):
        keys = ("Rev Growth YoY (%)", "ROA (%)", "Net Margin (%)", "ROE (%)", "Trailing P/E", "Price / Book")
    return sum(valid_peer_value(row.get(k), k) for k in keys) + any(
        valid_peer_value(row.get(k), k) for k in ("EV/EBITDA", "P/S"))


def peer_profile(symbol):
    """Like quote(), but makes one attempt and raises on failure, so a peer is never judged on saved details."""
    return pence_to_pounds(yahoo_quote(symbol))


def finnhub_peer(symbol):
    """Finnhub's figures for a peer Yahoo refused, or an empty dict."""
    known = {"currency": "USD", **basic_details(symbol), **finnhub.price_fields(symbol)}
    details = finnhub.company_fields(symbol, known, peer=True) if known.get("currentPrice") else {}
    return pence_to_pounds({**known, **details}) if details else {}


def snapshot_peer_set(symbol):
    """The peers saved with a fresh snapshot, or None."""
    entry = snapshot_entry(symbol)
    choice = mapping(entry.get("peers"))
    if not choice.get("symbols"):
        return None
    return dict(symbols=list(choice["symbols"]), confidence=choice.get("confidence"), reason=(
        f"{choice.get('reason', '')} Yahoo's peer search is unavailable, so this is the set saved on "
        f"{str(choice.get('selected_at') or entry['fetched_at'])[:10]}.").strip())


def finnhub_peer_set(symbol):
    """Up to four same-industry names, large saved listings first. None when fewer than two exist."""
    if symbol in CURATED_PEERS and finnhub.api_key():
        curated, reason = CURATED_PEERS[symbol]
        return dict(symbols=list(curated), confidence="curated", reason=reason)
    symbols, names = [], {(basic_details(symbol).get("longName") or symbol)}
    ranked = sorted(finnhub.peer_symbols(symbol), key=lambda s: not basic_details(s))
    for peer in ranked:
        row = basic_details(peer)
        name = row.get("longName") or peer
        same = row.get("currency") == row.get("financialCurrency")
        if SYMBOL.fullmatch(peer) and same and name not in names:
            names.add(name)
            symbols.append(peer)
    if len(symbols) < 2:
        return None
    return dict(symbols=symbols[:4], confidence="low", reason=(
        "Yahoo's peer search is unavailable, so these come from Finnhub's industry list. Low confidence: sizes may differ widely."))


class UnusablePeer(ValueError):
    """The peer loaded, but its figures cannot support a comparison."""


@st.cache_data(ttl=43200, max_entries=512, show_spinner=False)
def _peer_record(peer):
    """Reuse validated annual statements for discovery and final rendering."""
    issues = []
    try:
        other = peer_profile(peer)
        if not quote_complete(other):
            other = snapshot_quote(snapshot_entry(peer)) or other
    except Exception:
        other = snapshot_quote(snapshot_entry(peer)) or finnhub_peer(peer)
        if not other:
            raise
    price = first(number(other.get("currentPrice")), number(other.get("regularMarketPrice")))
    target = number(other.get("targetMeanPrice"))
    upside = (target / price - 1) * 100 if price and price > 0 and target and target > 0 else None
    years = safe("Peer annual statements", lambda: statements(yf.Ticker(peer), issues), [], issues)
    latest = next(iter(years), {})
    if other.get("financialCurrency") and other["financialCurrency"] != other.get("currency"):
        other = dict(other, fx_to_quote_currency=statement_fx_rate(other["financialCurrency"], other.get("currency"), issues))
    metrics = comparison_metrics(other, latest.get("equity"))
    fcf = number(other.get("freeCashflow"))
    if other.get("currency") == other.get("financialCurrency") and fcf and fcf > 0:
        metrics["P/FCF"] = ratio(number(other.get("marketCap")), fcf)
    # Yahoo divides a value in the trading currency by sales in the reporting currency.
    same_money = other.get("currency") == (other.get("financialCurrency") or other.get("currency"))
    metrics["EV/Sales"] = number(other.get("enterpriseToRevenue")) if same_money else None
    financial = is_financial(other.get("sector") or other.get("sectorKey"),
                             other.get("industry") or other.get("industryKey"))
    metrics.update(annual_ratios(latest, financial))
    metrics["financial_institution"] = financial
    if peer_ratio_count(metrics) < 3:
        # Exceptions aren't cached, so transient provider failures can recover.
        raise UnusablePeer("has too few comparable ratios")
    return {"Ticker": peer, "Company": other.get("longName") or other.get("shortName") or peer,
            "industry": other.get("industry"), "industryKey": other.get("industryKey"),
            "Price ($)": price, "Currency": other.get("currency"), **metrics, "Target Upside (%)": upside}


@st.cache_resource(show_spinner=False)
def _last_good():
    """Latest successful quotes, peer sets and rows. Outlives the timed caches until the app restarts."""
    return {"sets": {}, "rows": {}, "quotes": {}, "failures": {}}


LAST_GOOD_LIMIT = 256
_memory_lock = threading.Lock()


def _remember(store, key, value):
    """Save as the newest entry and drop the oldest past the limit, so memory stays bounded."""
    with _memory_lock:
        store.pop(key, None)
        store[key] = value
        while len(store) > LAST_GOOD_LIMIT:
            del store[next(iter(store))]


def _load_peer(symbol):
    """Return (row, problem, stale). Keep the last good row when a refresh fails."""
    saved = _last_good()["rows"]
    try:
        row = _peer_record(symbol)
        if peer_ratio_count(row) < 3:
            raise UnusablePeer("has too few comparable ratios")
        if distorted_peer(row):
            raise UnusablePeer("was left out because its margin or growth figures are distorted")
    except UnusablePeer as exc:
        return None, f"{symbol} {exc}.", False
    except Exception as exc:
        LOG.warning("Peer %s did not load. %s", symbol, yahoo_error(exc))
        if symbol in saved:
            return saved[symbol], None, True
        return None, f"Could not load data for '{symbol}'.", True
    _remember(saved, symbol, row)
    return row, None, False


def _load_peers(symbols):
    with ThreadPoolExecutor(max_workers=2) as pool:
        return dict(zip(symbols, pool.map(_load_peer, symbols)))


def _screen(query, size):
    result = yf.screen(query, size=size, sortField="intradaymarketcap", sortAsc=False)
    return result["quotes"]


def _eligible(profile):
    metrics = comparison_metrics(profile)
    metrics["financial_institution"] = is_financial(profile.get("sector"), profile.get("industry"))
    return peer_ratio_count(metrics) >= 3 and not distorted_peer(metrics)


@st.cache_data(ttl=86400, max_entries=1024, show_spinner=False)
def resolve_peers_universal(ticker: str) -> dict:
    """Choose peers once a day. Failures raise, so they are never cached as an answer."""
    return select_peers(ticker, peer_profile(ticker), screen=_screen, load=peer_profile, eligible=_eligible,
                        fx_to_usd=lambda currency: statement_fx_rate(currency, "USD", []))


RETRY_SECONDS = 120


def parse_custom_peers(ticker, text):
    active = ticker.strip().upper()
    symbols = (part.strip().upper() for part in text.split(","))
    return list(dict.fromkeys(s for s in symbols if s and s != active))


def peers_table(symbol, custom, issues):
    """Return the peer rows and how they were chosen."""
    requested = parse_custom_peers(symbol, custom)
    status = dict(reason="", confidence="custom", problems={}, incomplete=False)
    if requested:
        # A manual list is an override, even when only one symbol was supplied.
        valid = [s for s in requested if SYMBOL.fullmatch(s)]
        status["problems"] = {s: f"'{s}' is not a valid ticker." for s in requested if s not in valid}
        status["reason"] = "You chose these peers. Reset restores the automatic selection."
        symbols = valid
    else:
        saved = _last_good()["sets"]
        try:
            choice = resolve_peers_universal(symbol)
            _remember(saved, symbol, choice)
        except Exception as exc:
            LOG.warning("Peer selection for %s will be retried. %s", symbol, yahoo_error(exc))
            status["incomplete"] = True
            choice = saved.get(symbol)
            kept = choice is not None
            choice = choice or snapshot_peer_set(symbol) or finnhub_peer_set(symbol)
            if choice is None:
                issues.append("Peer data temporarily unavailable")
                status.update(confidence="unavailable", reason=(
                    "Peer data is temporarily unavailable, so the estimate excludes peers for now. "
                    "This does not mean the company has no peers. Try again in a few minutes."))
                return pd.DataFrame(), status
        status.update(reason=choice["reason"], confidence=choice["confidence"])
        symbols = choice["symbols"]
        if status["incomplete"] and kept:
            status["reason"] += " Yahoo is unavailable, so this is the last saved peer set."
    loaded = _load_peers(symbols)
    status["problems"].update({s: problem for s, (_, problem, _) in loaded.items() if problem})
    status["incomplete"] |= any(stale for *_, stale in loaded.values())
    issues.extend(status["problems"][s] for s in (requested or symbols) if s in status["problems"])
    return pd.DataFrame([row for row, *_ in loaded.values() if row]), status


def annual_ratios(row, financial):
    revenue = number(row.get("revenue"))
    def margin(value):
        return percent(ratio(number(value), revenue)) if revenue and revenue > 0 else None
    return {"Gross Margin (%)": None if financial else margin(row.get("gross_profit")),
            "Operating Margin (%)": None if financial else margin(row.get("operating_income")),
            "Net Margin (%)": margin(row.get("net_income")),
            "FCF Margin (%)": None if financial else margin(free_cash_flow(row)),
            "Debt / Equity": None if financial else number(row.get("true_debt_to_equity"))}


def company_news(rows, symbol, name):
    """Match a company name or a standalone ticker, including cashtags."""
    base = re.sub(r"(?i)(?:[,\s]+(?:corporation|corp|incorporated|inc|limited|ltd|plc|company|co)\.?)+$", "", str(name or "").strip())
    patterns = []
    if symbol:
        # Short tickers like A and IT are also common English words.
        token = re.escape(str(symbol).upper())
        patterns.append(re.compile(rf"(?i)(?<!\w){token}(?!\w)" if len(symbol) > 2
                                   else rf"(?:\$|\(|:){token}(?!\w)"))
    if base and base.casefold() != str(symbol).casefold():
        patterns.append(re.compile(rf"(?<!\w){re.escape(base)}(?!\w)", re.I))
    return [row for row in rows if any(pattern.search(row.get(field) or "")
            for pattern in patterns for field in ("title", "summary"))]


def headlines(raw):
    if not isinstance(raw, list):
        return []
    rows = []
    for item in raw:
        item = mapping(item)
        content = mapping(item.get("content")) or item
        summary = str(content.get("summary") or content.get("description") or item.get("summary") or "").strip()
        title = str(content.get("title") or item.get("title") or "").strip()
        if title or summary:
            rows.append({"title": title, "summary": summary,
                         "source": mapping(content.get("provider")).get("displayName") or content.get("publisher") or item.get("publisher"),
                         "published": content.get("pubDate") or content.get("displayTime") or item.get("providerPublishTime"),
                         "url": mapping(content.get("canonicalUrl")).get("url") or content.get("link")})
    return rows


def trailing_income(frame, info, annual):
    """Prefer consecutive quarters. Never mix annual sales into a trailing margin."""
    periods = latest_quarters(frame)
    quote_end = pd.to_datetime(info.get("mostRecentQuarter"), unit="s", utc=True, errors="coerce")
    cutoff = pd.to_datetime(annual.get("fiscal_date"), utc=True, errors="coerce")
    end = periods[0][0] if periods else quote_end
    if pd.notna(quote_end) and (pd.isna(end) or quote_end > end):
        end, periods = quote_end, []
    if annual and (pd.isna(cutoff) or pd.isna(end) or end <= cutoff):
        return {}

    def total(field, quote_key):
        if periods:
            for alias in ROWS[field][1:]:
                if alias in frame.index:
                    values = [number(frame.iloc[:, i].get(alias)) for _, i in periods]
                    if None not in values:
                        return sum(values)
        if pd.isna(quote_end) or quote_end == end:
            return number(info.get(quote_key))
        return None

    return dict(ttm_net_income=total("net_income", "netIncomeToCommon"),
                ttm_revenue=total("revenue", "totalRevenue"),
                ttm_period_end=end.date().isoformat() if pd.notna(end) else None)


def analyst_consensus(info):
    """Read the existing Yahoo quote without a separate price-target request."""
    targets = {}
    for key in ("low", "mean", "median", "high"):
        value = number(info.get(f"target{key.title()}Price"))
        targets[key] = value if value is not None and value > 0 else None
    count = number(info.get("numberOfAnalystOpinions"))
    targets["count"] = int(count) if count and count > 0 and count.is_integer() else None
    return targets


def historical_multiples(years, prices):
    """Match year-end closes to the same fiscal year's earnings and cash flows.

    A year with almost no profit gives a meaningless multiple, so it meets the same ceilings as peers.
    """
    if prices.empty or "Close" not in prices:
        return {}
    close = prices["Close"].dropna().sort_index()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    samples = {}
    for row in years[:3]:
        date = pd.to_datetime(row.get("fiscal_date"), errors="coerce")
        shares = first(number(row.get("diluted_shares")), number(row.get("shares")))
        if pd.isna(date) or not shares or shares <= 0:
            continue
        window = close.loc[date - pd.Timedelta(days=7):date]
        if window.empty or not (number(window.iloc[-1]) or 0) > 0:
            continue
        cap = float(window.iloc[-1]) * shares
        cash, debt = number(row.get("total_cash")), number(row.get("debt"))
        ev = cap + debt - cash if None not in (cash, debt) else None
        for key, peer_key, numerator, denominator in [
            ("historical_pe", "Trailing P/E", cap, row.get("net_income")),
            ("historical_p_fcf", "P/FCF", cap, statement_fcf(row)),
            ("historical_ev_ebitda", "EV/EBITDA", ev, row.get("ebitda")),
            ("historical_ev_sales", "EV/Sales", ev, row.get("revenue")),
        ]:
            value = ratio(numerator, number(denominator))
            if value and 0 < value <= PEER_CEILINGS[peer_key]:
                samples.setdefault(key, []).append(value)
    return {key: median(values) for key, values in samples.items() if len(values) >= 2}


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def yahoo_snapshot(symbol):
    """Fetch annual history and the latest trailing income and cash flows."""
    issues = []
    try:
        ticker = yf.Ticker(symbol)
    except Exception as exc:
        # An ISIN is looked up at once. Without an answer, report it like any other unknown ticker.
        LOG.warning("Ticker %s could not be resolved. %s", symbol, yahoo_error(exc))
        none = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        prices = dict(price_action(none, none), spy_close=none)
        return {"quote_unavailable": True}, prices, [], {}, {}, analyst_consensus({}), [], [f"{symbol} lookup unavailable"]
    with ThreadPoolExecutor(max_workers=2) as executor:
        benchmark = executor.submit(history, "SPY", issues)
        info = quote(symbol, issues)
        close, volume = history(symbol, issues, include_volume=True)
    spy = benchmark.result()
    pence = bool(info.get("quoted_in_pence"))
    if pence:
        close = close / 100
    prices = price_action(close, spy)
    prices["history"]["Volume"] = volume
    prices["spy_close"] = spy.loc[spy.index[-1] - pd.DateOffset(years=1):] if len(spy) else spy
    if fund_label(info):
        return info, prices, [], {}, {}, analyst_consensus({}), [], issues
    years = safe("Annual financial statement normalization", lambda: statements(ticker, issues), [], issues)
    if len(years) >= 2 and info.get("currency") == info.get("financialCurrency"):
        past = safe("Historical prices", lambda: ticker.history(period="5y", auto_adjust=False, timeout=12),
                    pd.DataFrame(), issues)
        if pence and not past.empty:
            past = past.copy()
            for column in ("Close", "Adj Close"):
                if column in past:
                    past[column] = past[column] / 100
        info["normal_multiples"] = safe("Historical multiples", lambda: historical_multiples(years, past), {}, issues)
    quarters = safe("Quarterly cash flow", lambda: ticker.quarterly_cashflow, None, issues)
    income = safe("Quarterly income statement", lambda: ticker.quarterly_income_stmt, None, issues)
    annual = years[0] if years else {}
    balance = safe("Quarterly balance sheet", lambda: ticker.quarterly_balance_sheet, None, issues)
    history_periods = resolve_statement_history(ticker, income, quarters, balance, info, issues)
    info.update(trailing_income(income, info, annual))
    if isinstance(quarters, pd.DataFrame) and "Capital Expenditures" in quarters.index:
        quarters = quarters.copy()
        plural = quarters.loc["Capital Expenditures"]
        quarters.loc["Capital Expenditure"] = (quarters.loc["Capital Expenditure"].fillna(plural)
                                               if "Capital Expenditure" in quarters.index else plural)
    flow = signed_trailing_fcf(quarters, {}, annual)
    spans = latest_quarters(quarters)
    info["fcf_period_end"] = spans[0][0].date().isoformat() if flow is not None and spans else None
    info["fcf_from_quote"] = False
    if flow is None:
        statement = history_periods.get("ttm_statement") or {}
        flow, info["fcf_from_quote"] = fallback_trailing_fcf(statement, info, annual)
        if flow is not None and not info["fcf_from_quote"]:
            info["ttm_cfo"] = statement["cfo"]
    info["signed_ttm_fcf"] = flow
    info["ttm_fcf"] = flow if flow and flow > 0 else None
    periods = latest_quarters(quarters)
    if periods and periods[0][0].date().isoformat() == info.get("ttm_period_end"):
        flows = [number(quarters.iloc[:, i].get("Operating Cash Flow")) for _, i in periods]
        if None not in flows:
            info["ttm_cfo"] = sum(flows)
    ownership = {}
    for key, attr in (("institutions", "institutional_holders"), ("funds", "mutualfund_holders"),
                      ("insiders", "insider_transactions"), ("ratings", "upgrades_downgrades")):
        ownership[key] = frame(safe(attr.replace("_", " "), lambda attr=attr: getattr(ticker, attr), None, issues))
    major = safe("Major holders", lambda: ticker.major_holders, None, [])
    summary = compact_ownership(major, ownership["institutions"], ownership["funds"])
    saved = snapshot_entry(symbol).get("ownership") or {}
    for kind in ("institutions", "funds"):
        if ownership[kind].empty and saved.get(kind):
            ownership[kind] = pd.DataFrame(saved[kind])
            summary[kind] = saved[kind]
            summary["saved_at"] = saved.get("saved_at")
    if "held" not in summary and "held" in saved:
        summary.update(held=saved["held"], saved_at=saved.get("saved_at"))
    ownership["ownership_summary"] = summary
    if pence:
        for column in ("currentPriceTarget", "priorPriceTarget"):
            if column in ownership["ratings"]:
                ownership["ratings"] = ownership["ratings"].assign(
                    **{column: pd.to_numeric(ownership["ratings"][column], errors="coerce") / 100})
    targets = analyst_consensus(info)
    name = info.get("longName") or info.get("shortName")
    news = company_news(headlines(safe("Yahoo ticker news", lambda: ticker.news, [], [])), symbol, name)
    if not news:
        raw = safe("News", lambda: yf.Search(symbol, news_count=15, timeout=8).news, [], issues)
        news = company_news(headlines(raw), symbol, name)
    return info, prices, years, history_periods, ownership, targets, news, issues


def normalize_stock_payload(data: dict) -> dict:
    """Keep the DataFrame contract for tabular feeds, including empty feeds."""
    out = dict(data)
    out["industry"] = out.get("industry") or out.get("industryKey")
    out["sector"] = out.get("sector") or out.get("sectorKey")
    for key in ("comparison_metrics", "valuation", "analyst_targets", "forensics", "price_action"):
        out[key] = dict(out.get(key) or {})
    for key in ("financials", "quarterly_financials", "news", "issues", "filings"):
        out[key] = list(out.get(key) or [])
    for key in ("peers", "institutions", "funds", "ratings", "insiders"):
        if not isinstance(out.get(key), pd.DataFrame):
            out[key] = pd.DataFrame(out.get(key))
    if fund_label(out):
        out["peers"] = pd.DataFrame()
    foreign = any(str(f.get("form", "")).startswith("20-F") for f in out["filings"])
    reporting = out.get("financial_currency") or out.get("reporting_currency")
    trading = out.get("currency") or out.get("trading_currency")
    if reporting and reporting != trading:
        sales = first(number(out.get("ttm_revenue")), number((out.get("info") or {}).get("totalRevenue")))
        out["comparison_metrics"]["P/S"] = converted_price_sales(
            out.get("market_cap"), sales, out.get("fx_to_quote_currency"))
    if foreign or (reporting and reporting != trading):
        out["comparison_metrics"]["EV/EBITDA"] = out["ev_ebitda"] = comparable_ev(out, foreign)
    rate, price = number(out.get("dividend_rate")), number(out.get("price"))
    if rate is not None and price and price > 0:
        shown_price = round(price, 2)
        out["dividend_yield_pct"] = 100 * round(rate, 2) / shown_price if shown_price else None
    elif fund_label(out):
        out["dividend_yield_pct"] = None
    peers = out["peers"] = clean_peers(out["peers"])
    if not out.get("peers_resolved") and (out["industry"] or {"industry", "industryKey", "Industry"}.intersection(peers.columns)):
        ranks = [industry_rank(out, peer) for peer in peers.to_dict("records")]
        best = min((r for r in ranks if r is not None), default=None)
        out["peers"] = peers.iloc[[i for i, rank in enumerate(ranks) if best is not None and rank == best]]
    prices = out["price_action"]
    prices["history"] = pd.DataFrame(prices.get("history"))
    for key in ("rsi14", "drawdown_pct"):
        prices.setdefault(key, None)
    facts = out["forensics"]
    for key, value in forensic(out["financials"], out.get("market_cap"), out["sector"], out["industry"]).items():
        facts.setdefault(key, value)
    if not facts.get("piotroski_criteria"):
        facts["piotroski_criteria"] = {}
    for key in ("price", "currency", "market_cap", "trailing_pe", "forward_pe", "ev_ebitda",
                "business_summary", "reverse_dcf"):
        out.setdefault(key, None)
    out["ticker"] = out.get("ticker") or "Unknown"
    out["name"] = out.get("name") or out["ticker"]
    out.setdefault("wacc", .10)
    out.setdefault("terminal_growth", .03)
    return out


def get_stock_data(ticker_symbol, custom_peers="", wacc=.10, terminal_growth=.03):
    """Return raw source tables, normalized financials, diagnostics and coverage notes."""
    symbol = ticker_symbol.strip().upper()
    if not SYMBOL.fullmatch(symbol):
        raise ValueError("Enter a Yahoo Finance ticker such as MSFT, 7203.T, or BRK-B.")
    info, prices, years, history_periods, ownership, targets, news, issues = yahoo_snapshot(symbol)
    source = info.get("quote_source") or (None if info.get("quote_unavailable") else "yahoo")
    fallback = source == "finnhub" and not info.get("quote_unavailable")
    stored = source == "snapshot"
    quote_gap = bool(info.get("quote_unavailable") or info.get("quote_saved") or fallback or stored)
    if quote_gap:
        yahoo_snapshot.clear(symbol)  # Let the next load try Yahoo again.
    fund = fund_label(info)
    unsupported = bool(unsupported_reason({"quoteType": info.get("quoteType"), "price": first(
        number(info.get("currentPrice")), number(info.get("regularMarketPrice")), prices["adjusted_close"])}))
    sec_issues = []
    sec, calendar = [], {}
    if not fund and not unsupported:
        with ThreadPoolExecutor(max_workers=2) as executor:
            dates = executor.submit(earnings_dates, symbol)
            sec = safe("SEC EDGAR filings", lambda: filings(symbol), [], sec_issues)
            calendar = dates.result()
    issues = [*issues, *sec_issues]
    prices = prices.copy()

    latest = years[0] if years else {}
    comparison = comparison_metrics(info, latest.get("equity"))
    fcf = free_cash_flow(latest)  # Same annual CFO less absolute CapEx as Tab 1.
    market_cap = number(info.get("marketCap"))
    quote_price = first(number(info.get("currentPrice")), number(info.get("regularMarketPrice")))
    price = first(quote_price, prices["adjusted_close"])
    previous = first(number(info.get("regularMarketPreviousClose")), number(info.get("previousClose")))
    daily_change = None
    if quote_price and quote_price > 0:
        daily_change = (number((quote_price / previous - 1) * 100) if previous and previous > 0
                        else number(info.get("regularMarketChangePercent")))
    currency = info.get("currency")
    financial_currency = info.get("financialCurrency")
    usd_rate = statement_fx_rate(currency, "USD", issues) if market_cap else None

    # Balance-sheet amounts stay in financial_currency, just like FCF.
    def balance_input(key, field, positive=False):
        for raw in [info.get(key)] + [year.get(field) for year in years]:
            value = number(raw)
            if value is not None and (value > 0 if positive else value >= 0):
                return value
        return None

    shares = balance_input("sharesOutstanding", "shares", positive=True)
    if shares is None and (market_cap or 0) > 0 and (price or 0) > 0:
        shares = number(market_cap / price)
    # The quote can be in minor units or a different currency than the financials.
    comparable = not (currency and financial_currency and currency != financial_currency)
    results = forensic(years, market_cap if comparable else None, info.get("sector") or info.get("sectorKey"),
                       info.get("industry") or info.get("industryKey"))
    growth = reverse_dcf(fcf, market_cap, wacc, terminal_growth) if comparable or (fcf is not None and fcf <= 0) else "N/A (Currency Mismatch)"
    peers, peer_status = ((pd.DataFrame(), {}) if fund or unsupported
                          else peers_table(symbol, custom_peers, issues))
    eps = number(info.get("forwardEps"))
    trailing_eps = number(info.get("trailingEps"))
    for label, available in (("Annual financials", years), ("Price history", not prices["history"].empty),
                             ("SEC filing coverage", sec), ("Peer comparison", len(peers))):
        if not available and (not fund or label == "Price history"):
            issues.append(f"No {label.lower()} returned")
    # Preserve missing observations as nulls, including SMA warm-up periods.
    def nullable(table):
        clean = table.replace([float("inf"), -float("inf")], None)
        return clean.astype(object).where(clean.notna(), None)

    prices["history"] = nullable(prices["history"])
    peers = nullable(peers)
    ownership = {key: nullable(table) if isinstance(table, pd.DataFrame) else table for key, table in ownership.items()}
    return normalize_stock_payload({
        "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "ticker": symbol, "quoteType": info.get("quoteType"), "name": info.get("longName") or info.get("shortName") or symbol,
        "exchange": info.get("fullExchangeName") or info.get("exchange"), "regularMarketTime": info.get("regularMarketTime"),
        "sector": info.get("sector") or info.get("sectorKey"), "industry": info.get("industry") or info.get("industryKey"),
        "employees": number(info.get("fullTimeEmployees")),
        "hq": ", ".join(filter(None, (info.get("city"), info.get("state") or info.get("country")))),
        "business_summary": business_overview(info.get("longBusinessSummary")),
        "business_profile": info.get("longBusinessSummary") or "", "price": price,
        "currency": currency, "financial_currency": financial_currency,
        "fx_to_quote_currency": statement_fx_rate(financial_currency, currency, issues),
        "shares_outstanding": shares,
        "total_cash": balance_input("totalCash", "total_cash"),
        "total_debt": balance_input("totalDebt", "debt"),
        "market_cap_usd": number(market_cap * usd_rate) if market_cap and usd_rate else None,
        "ttm_ebitda": number(info.get("ebitda")),
        **{key: info.get(key) for key in ("enterpriseValue", "ebitda", "enterpriseValueCurrency", "ebitdaCurrency")},
        **(info.get("normal_multiples") or {}),
        "market_cap": market_cap, "trailing_pe": number(info.get("trailingPE")),
        "reported_forward_pe": number(info.get("forwardPE")),
        "forward_pe": forward_pe_multiple(info.get("forwardPE"), price, eps),
        "roa": number(info.get("returnOnAssets")),
        "price_to_book": comparison["Price / Book"],
        "dividend_rate": first(number(info.get("dividendRate")), number(info.get("trailingAnnualDividendRate"))),
        "trailing_dividend_yield": number(info.get("trailingAnnualDividendYield")),
        "dividend_yield_pct": number(info.get("dividendYield")),
        "industryKey": info.get("industryKey"),
        "beta": number(info.get("beta")), "trailing_eps": trailing_eps,
        "info": {k: info.get(k) for k in ("freeCashflow", "operatingCashflow", "totalRevenue")},
        "ttm_fcf": info.get("ttm_fcf"), "ttm_cfo": info.get("ttm_cfo"),
        "fcf_from_quote": info.get("fcf_from_quote"),
        "fcf_period_end": info.get("fcf_period_end"),
        "signed_ttm_fcf": info.get("signed_ttm_fcf"),
        "ttm_net_income": info.get("ttm_net_income"), "ttm_revenue": info.get("ttm_revenue"),
        "ttm_period_end": info.get("ttm_period_end"),
        "rev_growth_yoy": number(info.get("revenueGrowth")),
        "earnings_growth": number(info.get("earningsGrowth")),
        "forward_eps": first(eps, trailing_eps),
        "eps_basis": "Forward EPS" if eps is not None else "Trailing EPS" if trailing_eps is not None else None,
        "change_1d_pct": daily_change,
        "fifty_two_week_high": number(info.get("fiftyTwoWeekHigh")),
        "fifty_two_week_low": number(info.get("fiftyTwoWeekLow")),
        "short_percent_of_float": number(info.get("shortPercentOfFloat")),
        "comparison_metrics": {**comparison, **annual_ratios(latest, is_financial(
            info.get("sector") or info.get("sectorKey"), info.get("industry") or info.get("industryKey")))},
        "ev_ebitda": comparison["EV/EBITDA"],
        "recommendation": info.get("recommendationKey"), "analyst_count": targets["count"],
        **history_periods,
        "financials": years, "forensics": results, "cash_flow_label": results["accrual_flag"], "free_cash_flow": fcf,
        "reverse_dcf": growth, "wacc": wacc, "terminal_growth": terminal_growth,
        "earnings_calendar": calendar,
        "price_action": prices, "peers": peers, "peers_resolved": True, "peer_note": peer_status.get("reason", ""),
        "peer_confidence": peer_status.get("confidence"), "peer_problems": peer_status.get("problems", {}),
        "quote_source": source, "quote_snapshot_date": info.get("quote_snapshot_date"),
        "retry_at": time.time() + (finnhub.QUOTE_SECONDS if fallback or stored else RETRY_SECONDS) if quote_gap or peer_status.get("incomplete") else None,
        "quote_unavailable": bool(info.get("quote_unavailable")), "quote_saved": bool(info.get("quote_saved")),
        "sectorKey": info.get("sectorKey"), "filings": sec, "news": news,
        "analyst_targets": targets,
        **ownership, "issues": sorted(set(issues)),
    })


def compact_ownership(major, institutions, funds):
    """Keep Yahoo fractions as fractions. Funds may overlap with their managers."""
    result = {}
    if isinstance(major, pd.DataFrame) and "Value" in major:
        held = number(major["Value"].get("institutionsPercentHeld"))
        if held is not None and held >= 0:
            result["held"] = held
    for key, table in (("institutions", institutions), ("funds", funds)):
        rows = []
        for row in frame(table).to_dict("records"):
            name = row.get("Holder")
            stake = number(row.get("pctHeld", row.get("% Out")))
            if isinstance(name, str) and name.strip() and stake is not None and stake >= 0:
                rows.append({"Holder": name.strip(), "pctHeld": stake})
        if rows:
            result[key] = sorted(rows, key=lambda r: -r["pctHeld"])[:5]
    return result
