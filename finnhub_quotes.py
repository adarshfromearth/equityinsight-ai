"""Finnhub REST fallback for company details when Yahoo Finance refuses a quote.

Every public function returns an empty value on failure, so callers keep their own fallback.
Only successful responses are cached.
"""
from collections import deque
import logging
import os
import re
import threading
import time

import requests
import streamlit as st

from dcf_model import number

LOG = logging.getLogger(__name__)
BASE = "https://finnhub.io/api/v1"
CALLS_PER_MINUTE = 55  # The free plan allows 60.
CALL_SPACING = .05     # The free plan allows 30 a second.
QUOTE_SECONDS, DETAIL_SECONDS = 900, 43200

_lock = threading.Lock()
_calls = deque()
_state = {"next": 0.0, "blocked_until": 0.0}


class FinnhubError(RuntimeError):
    """No usable answer. Raised so that a failure is never cached."""


def api_key():
    try:
        key = st.secrets.get("FINNHUB_API_KEY")
    except (FileNotFoundError, KeyError):
        key = None
    return str(key or "").strip() or (os.getenv("FINNHUB_API_KEY") or "").strip()


def _take_slot():
    """Stay inside the plan limits. A full minute fails at once instead of making the page wait."""
    with _lock:
        now = time.monotonic()
        while _calls and now - _calls[0] >= 60:
            _calls.popleft()
        if now < _state["blocked_until"] or len(_calls) >= CALLS_PER_MINUTE:
            raise FinnhubError("rate limit reached, waiting before the next call")
        _calls.append(now)
        start = max(now, _state["next"])
        _state["next"] = start + CALL_SPACING
    time.sleep(start - now)


def _get(path, **params):
    key = api_key()
    if not key:
        raise FinnhubError("no API key")
    _take_slot()
    try:
        response = requests.get(f"{BASE}/{path}", params=params, headers={"X-Finnhub-Token": key}, timeout=(5, 10))
    except requests.RequestException as exc:
        raise FinnhubError(type(exc).__name__) from None
    if response.status_code == 429:
        with _lock:
            _state["blocked_until"] = time.monotonic() + 60
    if response.status_code != 200:
        raise FinnhubError(f"HTTP {response.status_code}")
    try:
        return response.json()
    except ValueError:
        raise FinnhubError("unreadable response") from None


def _symbol(symbol):
    """Finnhub writes share classes with a dot (BRK.B), Yahoo with a dash."""
    return re.sub(r"^([A-Z]+)-([A-Z])$", r"\1.\2", symbol)


@st.cache_data(ttl=QUOTE_SECONDS, max_entries=512, show_spinner=False)
def _quote(symbol):
    row = _get("quote", symbol=symbol)
    # An unknown symbol returns zeros with HTTP 200.
    if not isinstance(row, dict) or not (number(row.get("c")) or 0) > 0:
        raise FinnhubError("no quote")
    return row


@st.cache_data(ttl=DETAIL_SECONDS, max_entries=512, show_spinner=False)
def _profile(symbol):
    row = _get("stock/profile2", symbol=symbol)
    if not isinstance(row, dict) or not row.get("name"):
        raise FinnhubError("no profile")
    return row


@st.cache_data(ttl=DETAIL_SECONDS, max_entries=512, show_spinner=False)
def _metrics(symbol):
    row = _get("stock/metric", symbol=symbol, metric="all")
    metric = row.get("metric") if isinstance(row, dict) else None
    if not isinstance(metric, dict) or not any(number(v) is not None for v in metric.values()):
        raise FinnhubError("no metrics")
    return metric


@st.cache_data(ttl=DETAIL_SECONDS, max_entries=256, show_spinner=False)
def _peers(symbol):
    rows = _get("stock/peers", symbol=symbol)
    if not isinstance(rows, list) or not rows:
        raise FinnhubError("no peers")
    return rows


def _attempt(action, symbol, default):
    # Currency pairs, futures and indices are not company quotes.
    if not api_key() or re.search(r"[=^]", symbol):
        return default
    try:
        return action(_symbol(symbol))
    except FinnhubError as exc:
        LOG.warning("Finnhub %s for %s did not load. %s", action.__name__.strip("_"), symbol, exc)
        return default


def price_fields(symbol):
    """Live price under Yahoo's field names."""
    row = _attempt(_quote, symbol, {})
    if not row:
        return {}
    fields = dict(currentPrice="c", regularMarketPrice="c", regularMarketPreviousClose="pc", previousClose="pc",
                  regularMarketChangePercent="dp", regularMarketDayHigh="h", regularMarketDayLow="l",
                  regularMarketOpen="o", regularMarketTime="t")
    found = {name: value for name, key in fields.items() if (value := number(row.get(key))) is not None}
    if not found.get("regularMarketTime"):
        found.pop("regularMarketTime", None)
    return dict(found, quote_source="finnhub")


# Finnhub industry -> Yahoo sector, matched on the first pattern found.
_SECTORS = tuple((re.compile(pattern, re.I), sector) for pattern, sector in (
    (r"bank|insurance|financial", "Financial Services"),
    (r"semiconductor|technology|software|electronic equipment", "Technology"),
    (r"media|communication", "Communication Services"),
    (r"pharma|biotech|health|life sciences", "Healthcare"),
    (r"real estate", "Real Estate"), (r"utilit", "Utilities"), (r"energy|oil|gas", "Energy"),
    (r"food|beverage|tobacco|consumer products|household", "Consumer Defensive"),
    (r"retail|auto|hotel|leisure|textile|apparel|consumer|distributors$", "Consumer Cyclical"),
    (r"chemical|metal|mining|paper|packaging", "Basic Materials"),
    (r"aerospace|airline|machinery|electrical|building|construction|road|rail|marine|logistics|transport"
     r"|commercial|professional|trading|industrial", "Industrials")))


def _sector(industry):
    return next((sector for pattern, sector in _SECTORS if pattern.search(industry or "")), None)


def _pick(metric, *keys):
    return next((v for key in keys if (v := number(metric.get(key))) is not None), None)


def company_fields(symbol, known, *, peer=False):
    """Company details under Yahoo's field names, or {} when they are too thin or cannot be trusted.

    known holds the live price plus any saved name, sector and currencies. Peers with saved details
    skip the profile call. A company that reports in another currency is refused, because Finnhub
    does not say which currency its per-share and market value figures use.
    """
    price, trading = number(known.get("currentPrice")), known.get("currency")
    reporting = known.get("financialCurrency")
    if not price or price <= 0 or not trading:
        return {}

    def unit(currency):
        return "GBP" if currency in ("GBp", "GBX") else currency
    if reporting and unit(reporting) != unit(trading):
        return {}
    profile = {}
    if not (peer and known.get("longName") and reporting):
        profile = _attempt(_profile, symbol, {})
        if not profile or unit(profile.get("currency")) != unit(trading):
            return {}
    metric = _attempt(_metrics, symbol, {})
    cap = _pick(profile, "marketCapitalization") or _pick(metric, "marketCapitalization")
    if not metric or not cap or cap <= 0:
        return {}
    cap *= 1e6  # Finnhub reports millions.
    share_price = price / 100 if trading in ("GBp", "GBX") else price
    shares = _pick(profile, "shareOutstanding")
    shares = shares * 1e6 if shares and shares > 0 else None
    if not shares or abs(shares * share_price / cap - 1) > .2:
        shares = cap / share_price  # Counts can be in another share class.

    eps, pe = _pick(metric, "epsTTM", "epsInclExtraItemsTTM", "epsBasicExclExtraItemsTTM"), _pick(
        metric, "peTTM", "peInclExtraTTM", "peBasicExclExtraTTM")
    if pe and pe > 0 and (not eps or abs(eps * pe / share_price - 1) > .3):
        eps = share_price / pe  # Earnings can also be in another share class.
    high, low = _pick(metric, "52WeekHigh"), _pick(metric, "52WeekLow")
    if not high or not low or not low / 1.25 <= price <= high * 1.25:
        # BRK.B is answered with the range of BRK.A. No range is better than another share class's.
        high, low = known.get("fiftyTwoWeekHigh"), known.get("fiftyTwoWeekLow")
    dividend_yield = _pick(metric, "currentDividendYieldTTM", "dividendYieldIndicatedAnnual")
    debt = _pick(metric, "totalDebt/totalEquityQuarterly", "totalDebt/totalEquityAnnual")

    def fraction(*keys):
        value = _pick(metric, *keys)
        return None if value is None else value / 100
    industry = known.get("industry") or profile.get("finnhubIndustry")
    fields = dict(
        longName=known.get("longName") or profile.get("name"), quoteType=known.get("quoteType") or "EQUITY",
        fullExchangeName=known.get("fullExchangeName") or profile.get("exchange"),
        industry=industry, sector=known.get("sector") or _sector(industry),
        financialCurrency=reporting or unit(trading), marketCap=cap, sharesOutstanding=shares,
        beta=_pick(metric, "beta"), trailingEps=eps, trailingPE=share_price / eps if eps and eps > 0 else None,
        fiftyTwoWeekHigh=high, fiftyTwoWeekLow=low,
        # forwardPE is left out: Finnhub's uses a nearer year than Yahoo's, so the two do not compare.
        priceToBook=_pick(metric, "pb", "pbQuarterly", "pbAnnual"), priceToSalesTrailing12Months=_pick(metric, "psTTM"),
        profitMargins=fraction("netProfitMarginTTM"), operatingMargins=fraction("operatingMarginTTM"),
        returnOnEquity=fraction("roeTTM"), returnOnAssets=fraction("roaTTM"),
        # Yahoo's growth fields compare the latest quarter with a year earlier.
        revenueGrowth=fraction("revenueGrowthQuarterlyYoy", "revenueGrowthTTMYoy"),
        earningsGrowth=fraction("epsGrowthQuarterlyYoy", "epsGrowthTTMYoy"),
        debtToEquity=debt * 100 if debt is not None else None,
        dividendRate=_pick(metric, "dividendIndicatedAnnual", "dividendPerShareTTM", "dividendPerShareAnnual"),
        dividendYield=dividend_yield,
        trailingAnnualDividendYield=dividend_yield / 100 if dividend_yield is not None else None)
    return {key: value for key, value in fields.items() if value is not None}


def peer_symbols(symbol):
    """Same-industry US listings in Yahoo's symbol style, without the company itself."""
    rows = _attempt(_peers, symbol, [])
    names = [re.sub(r"\.([A-Z])$", r"-\1", str(row).strip().upper()) for row in rows]
    return list(dict.fromkeys(name for name in names if name and name != symbol))
