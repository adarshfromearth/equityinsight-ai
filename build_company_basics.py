"""Refresh company_basics.json, the offline fallback used when Yahoo's quote endpoint fails.

Run by hand every few months: python build_company_basics.py
Each entry is [name, sector, industry, trading currency, reporting currency].
"""
import json
from pathlib import Path
import re
import time

import yfinance as yf
from yfinance import EquityQuery as Q

PATH = Path(__file__).with_name("company_basics.json")
US = ("NMS", "NYQ", "NGM", "NCM", "ASE")
# Region groups with a minimum market cap in local currency, all roughly $20B.
ABROAD = (("gb fr nl de es it ch be fi ie", 18e9), ("ca au sg", 28e9), ("hk", 150e9), ("jp", 3e12), ("in", 1.7e12),
          ("kr", 28e12), ("tw", 650e9), ("se dk no", 200e9), ("br", 100e9))
# Listings on these venues are often thinly traded copies of a foreign share.
MIN_VOLUME = 50_000


def bigger(*tests, floor):
    return Q("and", [*tests, Q("gt", ["intradaymarketcap", floor])])


def market():
    """Large listings worldwide in one query."""
    return Q("or", [bigger(Q("is-in", ["exchange", *US]), floor=5e9),
                    *(bigger(Q("is-in", ["region", *regions.split(), regions.split()[0]]), floor=floor)
                      for regions, floor in ABROAD)])


def build():
    sectors = Q("eq", ["region", "us"]).valid_values["industry"]
    rows = {}
    for sector, industries in sectors.items():
        for industry in sorted(industries):
            query = Q("and", [Q("eq", ["industry", industry]), market()])
            for offset in range(0, 1000, 250):
                quotes = yf.screen(query, size=250, offset=offset, sortField="intradaymarketcap", sortAsc=False)["quotes"]
                for q in quotes:
                    symbol, name = q.get("symbol"), q.get("longName") or q.get("shortName")
                    if (q.get("quoteType") != "EQUITY" or not symbol or not name or not q.get("currency")
                            or re.search(r"-P[A-Z]?$|^0[A-Z0-9]{3}\.L$|\.(?:IL|XC|NE)$", symbol)
                            or ("." in symbol and (q.get("averageDailyVolume3Month") or 0) < MIN_VOLUME)):
                        continue
                    rows[symbol] = [name, sector, industry.replace("—", " - "), q["currency"],
                                    q.get("financialCurrency")]
                time.sleep(.3)
                if len(quotes) < 250:
                    break
    return rows


if __name__ == "__main__":
    companies = build()
    if len(companies) < 1000:
        raise SystemExit(f"Only {len(companies)} companies returned, so the saved file was left unchanged.")
    PATH.write_text("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}"
                                       for k, v in sorted(companies.items())) + "\n}\n", encoding="utf-8")
    print(f"Saved {len(companies)} companies")
