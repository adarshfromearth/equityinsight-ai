"""Issuer-side EDGAR ownership reports. Count each XML transaction once."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from decimal import Decimal
from xml.etree import ElementTree as ET

import requests
import streamlit as st

from data_fetcher import sec_cik, sec_json, sec_response
from dcf_model import fmt_currency, number

MARKET = {"P": "OPEN_MARKET_BUY", "S": "OPEN_MARKET_SELL"}
ROUTINE = {"A": "Award", "F": "Tax withholding", "M": "Option exercise", "G": "Gift"}
NOTICES = {"144": "Proposed Sale (Form 144)", "144/A": "Proposed Sale (Form 144)",
           "SC 13D": "Ownership disclosure", "SC 13D/A": "Ownership update",
           "SCHEDULE 13D": "Ownership disclosure", "SCHEDULE 13D/A": "Ownership update"}


def _true(node, path):
    return node.findtext(path, "").strip().lower() in ("1", "true")


def _role(owner):
    rel = owner.find("reportingOwnerRelationship")
    if rel is None:
        return "Insider"
    if _true(rel, "isOfficer"):
        title = rel.findtext("officerTitle", "").upper()
        for short, long in (("CEO", "CHIEF EXECUTIVE"), ("CFO", "CHIEF FINANCIAL"),
                            ("COO", "CHIEF OPERATING"), ("CTO", "CHIEF TECHNOLOGY")):
            if short in title or long in title:
                return short
        return "Executive"
    if _true(rel, "isDirector"):
        return "Director"
    if _true(rel, "isTenPercentOwner"):
        return "Major Shareholder (>10%)"
    return "Insider"


def _day(value):
    """The calendar day. EDGAR allows a timezone suffix such as 2026-12-10-05:00. Unreadable dates become ""."""
    try:
        return date.fromisoformat(value.strip()[:10]).isoformat()
    except ValueError:
        return ""  # Outside every date range, so the trade is left out.


def parse_form4(xml, filing_date, filing_url=""):
    root = ET.fromstring(xml)
    for node in root.iter():
        node.tag = node.tag.split("}")[-1]
    if root.tag != "ownershipDocument":
        raise ValueError("Expected raw ownership XML")
    owners = root.findall("reportingOwner")
    names = [o.findtext("reportingOwnerId/rptOwnerName", "").strip() or "Unknown" for o in owners]
    ids = [o.findtext("reportingOwnerId/rptOwnerCik", "").strip() or name.casefold()
           for o, name in zip(owners, names)]
    rows = []
    for tx in root.iter("nonDerivativeTransaction"):
        code = tx.findtext("transactionCoding/transactionCode", "").strip()
        shares = number(tx.findtext("transactionAmounts/transactionShares/value")) or 0
        price = number(tx.findtext("transactionAmounts/transactionPricePerShare/value")) or 0
        value = Decimal(str(shares)) * Decimal(str(price))
        rows.append(dict(filer_name=", ".join(names) or "Unknown", owner_ids=ids,
                         filer_role=" / ".join(dict.fromkeys(map(_role, owners))) or "Insider",
                         transactionCode=code, classification=MARKET.get(code, "OTHER"),
                         is_routine=code in ROUTINE, shares=shares, price_per_share=price,
                         trade_date=_day(tx.findtext("transactionDate/value", "")),
                         filing_date=filing_date, filing_url=filing_url, total_value_usd=number(value) or 0,
                         is_scheduled_10b5_1=_true(root, "aff10b5One")))
    return rows


def open_market_trades(rows):
    """Only SEC purchase and sale codes qualify, even when routine flags are absent."""
    return [row for row in rows if row.get("transactionCode") in MARKET and not row.get("is_routine", False)]


def group_trades(rows):
    """Group for display only, keeping the original rows for accounting."""
    groups = {}
    for row in rows:
        key = (row["filer_name"], row.get("action_type") or row.get("transactionCode"),
               row["trade_date"], row["is_scheduled_10b5_1"])
        groups.setdefault(key, []).append(row)
    result = []
    for trades in groups.values():
        item = dict(trades[0], count=len(trades))
        for field in ("shares", "total_value_usd"):
            item[field] = float(sum(Decimal(str(r[field])) for r in trades))
        item["filing_urls"] = list(dict.fromkeys(r["filing_url"] for r in trades))
        if len(trades) > 1:
            item.pop("price_per_share", None)
        result.append(item)
    return result


def summarize(rows):
    rows = open_market_trades(rows)
    sides = {code: [r for r in rows if r["transactionCode"] == code] for code in MARKET}
    buys, sales = sides.values()
    bought, sold = [sum((Decimal(str(r["total_value_usd"])) for r in side), Decimal(0))
                    for side in (buys, sales)]

    def people(side):
        return {owner for r in side for owner in r["owner_ids"]}

    parts = []
    for side, verb, amount in ((buys, "bought", bought), (sales, "sold", sold)):
        if side:
            parts.append(f"{verb} {fmt_currency(amount, compact=True) if amount else 'shares at an undisclosed price'}")
    summary = "No open-market insider buys or sells were reported in the last 90 days."
    if parts:
        scheduled = sum(r["is_scheduled_10b5_1"] for r in buys + sales)
        count = len(people(buys + sales))
        subject = f"{count} insider" + ("s" if count != 1 else "")
        note = f" ({scheduled} trades in filings marked 10b5-1)" if scheduled else ""
        summary = f"Over the last 90 days, {subject} {' and '.join(parts)} on the open market{note}."
    net = float(bought - sold)
    return dict(total_bought_usd=float(bought), total_sold_usd=float(sold),
                net_insider_usd=net, net_activity_usd=net, buyers_count=len(people(buys)),
                sellers_count=len(people(sales)), sales_count=len(sales),
                scheduled_sales_count=sum(bool(r["is_scheduled_10b5_1"]) for r in sales),
                plain_english_summary=summary)


@st.cache_data(ttl=3600, max_entries=512, show_spinner=False)
def _read(raw_xml_url, filed, filing_url):
    return parse_form4(sec_response(raw_xml_url).content, filed, filing_url)


def _load(item):
    try:
        return _read(*item)
    except (requests.RequestException, ET.ParseError, ValueError):
        return None


def insider_activity(ticker, today=None):
    today = today or date.today()
    start, end = (today - timedelta(days=89)).isoformat(), today.isoformat()
    try:
        cik = sec_cik(ticker.strip().upper())
        if not cik:
            return {"error": "No SEC company identifier was found for this ticker."}
        # sec_json shares the one-hour submissions cache with the filing trail.
        recent = sec_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")["filings"]["recent"]
        forms = recent["form"]
        entries = zip(recent["filingDate"], forms, recent["accessionNumber"], recent["primaryDocument"])
    except (requests.RequestException, AttributeError, KeyError, ValueError, TypeError):
        return {"error": "SEC filings are temporarily unavailable. Please try again later.", "temporary": True}

    filings, notices, warnings = [], [], []
    annual = next((f for f in forms if f in ("20-F", "10-K")), "")
    if annual == "20-F":
        warnings.append("This foreign company files a 20-F. Form 4 coverage can vary, so missing reports do not mean nobody traded.")
    for filed, form, accession, doc in sorted(entries, reverse=True):
        if not start <= filed <= end:
            continue
        base = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/"
        filing_url = base + accession + "-index.htm"
        if form == "4":
            raw_xml_url = base + doc.rsplit("/", 1)[-1]
            if doc.startswith("xsl") and "/" in doc:
                filing_url = base + doc
            filings.append((raw_xml_url, filed, filing_url))
        elif form in NOTICES:
            notices.append(dict(label=NOTICES[form], date=filed, filing_url=filing_url))
    if len(filings) > 40:
        warnings.append(f"Showing the latest 40 of {len(filings)} Form 4 filings. Totals cover this sample.")
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_load, filings[:40]))
    failed = results.count(None)
    if failed:
        warnings.append(f"Could not read {failed} of {len(results)} filings. Coverage is incomplete.")
    for batch in results:
        rows.extend(r for r in batch or [] if start <= r["trade_date"] <= end)
    if any(r["transactionCode"] in MARKET and not r["total_value_usd"] for r in rows):
        warnings.append("Trades without a reported value are excluded from dollar totals.")
    metrics = summarize(rows)
    if (failed or len(filings) > 40) and not any(r["transactionCode"] in MARKET for r in rows):
        metrics["plain_english_summary"] = "No open-market trades could be confirmed from the filings reviewed."
    return dict(**metrics, trades=sorted(rows, key=lambda r: -r["total_value_usd"]),
                notices=notices, warnings=warnings, is_foreign_filer=annual == "20-F",
                unavailable=bool(results and failed == len(results)))
