"""Refresh data/yahoo_snapshot.json, the full Yahoo data used when live quotes are refused.

Runs every weekday in GitHub Actions. By hand: python build_yahoo_snapshot.py [TICKER ...]
Each entry holds the raw Yahoo quote, its UTC fetch time and, for the core tickers, the chosen peers.
An entry changes only when its new fetch passes the health check.
"""
from datetime import datetime, timedelta, timezone
import json
import math
import os
import random
import sys
import threading
import time

import data_fetcher as fetch
from peer_selection import select_peers

PATH = fetch.SNAPSHOT_PATH
CORE = """MSFT AAPL NVDA ABBV JPM ADBE SNDK BRK-B HSBA.L RIVN GOOGL AMZN META TSLA AVGO LLY V MA WMT COST XOM UNH JNJ PG HD
NFLX ORCL BAC KO PEP CVX MRK CRM AMD CSCO MCD IBM GE CAT QCOM GS PLTR INTC TSM SPCX""".split()
PAUSE = (1.5, 2.5)       # Seconds before every request.
RETRY_PAUSE = 60         # Seconds before one more try at the core tickers that failed.
MAX_FAILURES = 6         # Consecutive refusals that mean Yahoo is throttling this machine.
PEER_SETS_PER_RUN = 10   # Choosing peers takes many requests, so existing sets are renewed in turn.
UNUSED_DAYS = 30         # Drop former peers after this long.

FIELDS = """quoteType longName shortName currency financialCurrency exchange fullExchangeName regularMarketTime
currentPrice regularMarketPrice previousClose regularMarketPreviousClose regularMarketChangePercent regularMarketDayHigh
regularMarketDayLow fiftyTwoWeekHigh fiftyTwoWeekLow sector sectorKey industry industryKey city state country
fullTimeEmployees longBusinessSummary marketCap sharesOutstanding enterpriseValue enterpriseValueCurrency
enterpriseToEbitda enterpriseToRevenue ebitda ebitdaCurrency totalRevenue freeCashflow operatingCashflow totalCash totalDebt
totalStockholderEquity mostRecentQuarter trailingPE forwardPE trailingEps forwardEps priceToBook priceToSalesTrailing12Months
debtToEquity operatingMargins profitMargins returnOnEquity returnOnAssets revenueGrowth earningsGrowth dividendRate
dividendYield trailingAnnualDividendRate trailingAnnualDividendYield beta shortPercentOfFloat targetLowPrice targetMeanPrice
targetMedianPrice targetHighPrice numberOfAnalystOpinions recommendationKey""".split()
# These arrive in Yahoo's detail modules and vanish together when only part of a quote loads.
DETAILS = ("forwardEps", "targetMeanPrice", "totalRevenue", "sector")


class RateLimited(RuntimeError):
    """Yahoo keeps refusing, so stop asking. The name also tells select_peers to give up."""


def utc_now():
    return datetime.now(timezone.utc).strftime(fetch.SNAPSHOT_TIME)


def trim(info):
    """The fields the app reads, without empty or non-finite values."""
    return {k: v for k in FIELDS if (v := info.get(k)) not in (None, "")
            and not (isinstance(v, float) and not math.isfinite(v))}


def healthy(info, old):
    """A complete quote that has not lost the details its saved version already has."""
    if not fetch.quote_complete(info):
        return False
    lost = [k for k in DETAILS if k in old and k not in info]
    return len(lost) < 2


class Yahoo:
    """One spaced request at a time. Each successful quote is fetched once per run."""

    def __init__(self):
        self.quotes, self.failures, self.lock = {}, 0, threading.Lock()

    def _ask(self, action):
        if self.failures >= MAX_FAILURES:
            raise RateLimited("Yahoo is refusing requests")
        time.sleep(random.uniform(*PAUSE))
        try:
            result = action()
        except fetch.QuoteNotFound:
            raise
        except Exception:
            self.failures += 1
            raise
        self.failures = 0
        return result

    def quote(self, symbol):
        """Return (UTC fetch time, raw quote)."""
        with self.lock:
            if symbol not in self.quotes:
                info = self._ask(lambda: fetch.yahoo_quote(symbol))
                self.quotes[symbol] = (utc_now(), info)
            return self.quotes[symbol]

    def profile(self, symbol):
        return fetch.pence_to_pounds(self.quote(symbol)[1])

    def screen(self, query, size):
        with self.lock:
            return self._ask(lambda: fetch._screen(query, size))

    def fx_to_usd(self, currency):
        return self.quote(f"{currency}USD=X")[1].get("regularMarketPrice")


def update_quote(tickers, symbol, yahoo):
    """Store a healthy quote and return True. Anything else leaves the saved entry alone."""
    try:
        stamp, raw = yahoo.quote(symbol)
    except Exception as exc:
        print(f"{symbol}: kept as it was. {fetch.yahoo_error(exc)}", flush=True)
        return False
    info, entry = trim(raw), tickers.get(symbol) or {}
    if not healthy(info, entry.get("info") or {}):
        yahoo.quotes.pop(symbol, None)  # A second pass should ask again.
        fetch.yahoo_quote.clear(symbol)
        print(f"{symbol}: kept as it was. The new quote is incomplete.", flush=True)
        return False
    tickers[symbol] = {**entry, "fetched_at": stamp, "info": info}
    return True


def update_peers(tickers, symbol, yahoo):
    """Choose peers with the app's own rules. A failed or empty choice leaves the saved set alone."""
    try:
        choice = select_peers(symbol, yahoo.profile(symbol), screen=yahoo.screen, load=yahoo.profile,
                              eligible=fetch._eligible, fx_to_usd=yahoo.fx_to_usd)
    except Exception as exc:
        print(f"{symbol}: peers kept as they were. {fetch.yahoo_error(exc)}", flush=True)
        return
    if choice["symbols"]:
        tickers[symbol]["peers"] = dict(choice, selected_at=utc_now())
        print(f"{symbol}: peers {', '.join(choice['symbols'])}", flush=True)


def fx_pairs(info):
    """Rates the app needs for this company."""
    major = {"GBp": "GBP", "GBX": "GBP", "ZAc": "ZAR", "ILA": "ILS"}
    trading, reporting = (major.get(info.get(k), info.get(k)) for k in ("currency", "financialCurrency"))
    pairs = {(reporting, trading), (trading, "USD")}
    return {f"{a}{b}=X" for a, b in pairs if a and b and a != b}


def update_ownership(entry, symbol, yahoo):
    """Store the holder summary. A reply that lost a part leaves the saved one alone."""
    def read():
        ticker = fetch.yf.Ticker(symbol)
        return fetch.compact_ownership(ticker.major_holders, ticker.institutional_holders,
                                       ticker.mutualfund_holders)
    try:
        summary = yahoo._ask(read)
    except Exception as exc:
        print(f"{symbol}: ownership unchanged. {fetch.yahoo_error(exc)}", flush=True)
        return
    if summary and set(entry.get("ownership") or {}) - {"saved_at"} <= set(summary):
        entry["ownership"] = dict(summary, saved_at=utc_now())


def refresh(tickers, core, yahoo):
    """Update tickers in place. Return the core symbols whose quotes were renewed."""
    done = {s for s in core if update_quote(tickers, s, yahoo)}
    if missed := [s for s in core if s not in done]:
        print(f"Trying {len(missed)} again after a pause.", flush=True)
        time.sleep(RETRY_PAUSE)
        yahoo.failures = 0
        done |= {s for s in missed if update_quote(tickers, s, yahoo)}

    def chosen_at(symbol):
        return (tickers[symbol].get("peers") or {}).get("selected_at", "")
    ready = sorted((s for s in core if s in done), key=chosen_at)
    new = [s for s in ready if not chosen_at(s)]
    for symbol in new + ready[len(new):][:PEER_SETS_PER_RUN]:
        update_peers(tickers, symbol, yahoo)

    peers = {p for s in core for p in ((tickers.get(s) or {}).get("peers") or {}).get("symbols", ())}
    for symbol in sorted(peers - set(core)):
        update_quote(tickers, symbol, yahoo)
    needed = {pair for s in peers | set(core) if s in tickers for pair in fx_pairs(tickers[s]["info"])}
    for pair in sorted(needed):
        update_quote(tickers, pair, yahoo)
    for symbol in sorted(done):
        update_ownership(tickers[symbol], symbol, yahoo)
    return done


def load():
    """Saved entries. An unreadable file stops the run, so good data is never replaced by accident."""
    if not PATH.exists():
        return {}
    return json.loads(PATH.read_text(encoding="utf-8"))["tickers"]


def save(tickers):
    """One ticker per line keeps daily diffs small. The rename means readers never see half a file."""
    rows = ",\n".join(f"{json.dumps(k)}: {json.dumps(v, ensure_ascii=False, allow_nan=False, sort_keys=True)}"
                      for k, v in sorted(tickers.items()))
    PATH.parent.mkdir(exist_ok=True)
    draft = PATH.with_suffix(".tmp")
    draft.write_text('{"tickers": {\n' + rows + "\n}}\n", encoding="utf-8")
    os.replace(draft, PATH)


def main(requested=()):
    core = [s.upper() for s in requested] or CORE
    tickers, yahoo = load(), Yahoo()
    done = refresh(tickers, core, yahoo)
    if not done:
        print("No quote loaded, so the saved file was left unchanged.")
        return 1
    oldest = (datetime.now(timezone.utc) - timedelta(days=UNUSED_DAYS)).strftime(fetch.SNAPSHOT_TIME)
    tickers = {s: entry for s, entry in tickers.items() if s in CORE or entry["fetched_at"] >= oldest}
    save(tickers)
    print(f"Renewed {len(done)} of {len(core)} core tickers. The file holds {len(tickers)} symbols.")
    if missed := [s for s in core if s not in done]:
        print(f"::warning::Yahoo quotes not renewed: {', '.join(missed)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
