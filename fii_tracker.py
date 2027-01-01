"""Local quarterly 13F snapshots. Run python fii_tracker.py --quarters 4."""
import argparse
import csv
import io
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin
from zipfile import ZipFile

import requests
from bs4 import BeautifulSoup

from data_fetcher import sec_response, number
from display_text import is_missing
from fii_classifier import classify_institution

DB_PATH = Path(__file__).with_name("fii_data.db")
INDEX = "https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets"
SCHEMA = """
CREATE TABLE IF NOT EXISTS institutions(
 cik TEXT PRIMARY KEY, name TEXT, is_foreign INTEGER, country_code TEXT, country_name TEXT,
 region TEXT, is_offshore_fund INTEGER, classification_source TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS fii_holdings(
 institution_cik TEXT, cusip TEXT, report_quarter TEXT, filing_date TEXT, issuer_name TEXT,
 shares_held INTEGER, market_value_usd INTEGER, shares_change_qoq INTEGER, percent_change_qoq REAL,
 action_type TEXT CHECK(action_type IN ('NEW','ADDED','UNCHANGED','TRIMMED','SOLD_OUT')),
 PRIMARY KEY(institution_cik,cusip,report_quarter));
CREATE INDEX IF NOT EXISTS by_security ON fii_holdings(cusip,report_quarter);
CREATE INDEX IF NOT EXISTS by_period ON fii_holdings(report_quarter);
CREATE TABLE IF NOT EXISTS ticker_cusip_map(ticker TEXT PRIMARY KEY,cusip TEXT,updated_at TEXT);
CREATE TABLE IF NOT EXISTS reports(cik TEXT,quarter TEXT,filed TEXT,PRIMARY KEY(cik,quarter));
CREATE TABLE IF NOT EXISTS identifiers(figi TEXT,cusip TEXT,PRIMARY KEY(figi,cusip));
"""


def clean_institution_name(name):
    """Keep the legal name intact, dropping trailing SEC jurisdiction tags."""
    if is_missing(name):
        return "N/A"
    text = " ".join(str(name).split())
    text = text.rstrip(" /\\")
    while match := re.search(r"[/\\] *(?:CAN|FI|JAPAN|TA|BD)$", text, flags=re.I):
        text = text[:match.start()].rstrip(" /\\")
    return text.strip() or "N/A"


def _date(value):
    return datetime.strptime(value.strip(), "%d-%b-%Y" if value[2] == "-" else "%Y-%m-%d").date()


def _previous(q):
    return f"{int(q[:4])-1}Q4" if q.endswith("1") else q[:-1] + str(int(q[-1])-1)


def _rows(z, name):
    path = next(n for n in z.namelist() if Path(n).name.upper() == name + ".TSV")
    with io.TextIOWrapper(z.open(path), encoding="utf-8-sig", errors="replace") as stream:
        yield from csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)


def _records(z, name):
    rows = _rows(z, name)
    keys = next(rows)
    return (dict(zip(keys, row)) for row in rows if row)


def _read_archive(z, periods, filings, identifiers):
    covers = {r["ACCESSION_NUMBER"]: r for r in _records(z, "COVERPAGE")}
    submissions = []
    for r in _records(z, "SUBMISSION"):
        if r["SUBMISSIONTYPE"] not in ("13F-HR", "13F-HR/A"):
            continue
        acc = r["ACCESSION_NUMBER"]
        cover = covers[acc]
        end = _date(r.get("PERIODOFREPORT") or cover["REPORTCALENDARORQUARTER"])
        submissions.append((f"{end.year}Q{(end.month+2)//3}", r, cover))
    # SEC publishes filing windows. Late reports can refer to much older quarters.
    periods.add(Counter(q for q, _, _ in submissions).most_common(1)[0][0])
    selected = {}
    for q, r, cover in submissions:
        if q not in periods:
            continue
        cik = r["CIK"].zfill(10)
        name = cover["FILINGMANAGER_NAME"]
        info = classify_institution(cik, cover["FILINGMANAGER_STATEORCOUNTRY"], name)
        if not info["is_foreign"]:
            continue
        # Some original reports carry an amendment label by mistake, so trust the form type.
        amend = cover.get("AMENDMENTTYPE", "").upper().strip() if r["SUBMISSIONTYPE"] == "13F-HR/A" else ""
        acc = r["ACCESSION_NUMBER"]
        filed = _date(r["FILING_DATE"])
        key = (filed, int(cover.get("AMENDMENTNO") or 0), acc)
        positions = {}
        filings[cik, q][key] = (amend == "NEW HOLDINGS", name, info, positions)
        selected[acc] = (positions, 1000 if filed.isoformat() < "2023-01-03" else 1)

    rows = _rows(z, "INFOTABLE")
    header = next(rows)
    index = header.index("ACCESSION_NUMBER")
    for row in rows:
        if not row or row[index] not in selected:
            continue
        r = dict(zip(header, row))
        if r.get("PUTCALL", "").strip() or r.get("SSHPRNAMTTYPE", "SH").upper() == "PRN":
            continue
        positions, scale = selected[row[index]]
        cusip = r["CUSIP"].strip().upper()
        if not cusip:
            continue
        if r.get("FIGI"):
            identifiers.add((r["FIGI"], cusip))
        item = positions.setdefault(cusip, [r["NAMEOFISSUER"], 0, 0])
        item[1] += int(r["SSHPRNAMT"])
        item[2] += int(r["VALUE"]) * scale


def _save(db, periods, filings, identifiers):
    db.executescript(SCHEMA)
    with db:
        db.executemany("INSERT OR IGNORE INTO identifiers VALUES (?,?)", identifiers)
        for q in sorted(periods):
            db.execute("DELETE FROM fii_holdings WHERE report_quarter=?", (q,))
            db.execute("DELETE FROM reports WHERE quarter=?", (q,))
            for (cik, quarter), versions in filings.items():
                if quarter != q:
                    continue
                merged = None
                for (date, _, _), (additive, name, info, positions) in sorted(versions.items()):
                    if not additive:
                        merged = {}
                    if merged is None:
                        continue
                    for cusip, (issuer, shares, value) in positions.items():
                        item = merged.setdefault(cusip, [issuer, 0, 0])
                        item[1] += shares
                        item[2] += value
                if merged is None:
                    continue
                db.execute("""INSERT OR REPLACE INTO institutions VALUES
                    (:cik,:name,:is_foreign,:country_code,:country_name,:region,
                     :is_offshore_fund,:classification_source,CURRENT_TIMESTAMP)""",
                           dict(info, cik=cik, name=name))
                db.execute("INSERT INTO reports VALUES (?,?,?)", (cik, q, date.isoformat()))
                db.executemany("INSERT INTO fii_holdings VALUES (?,?,?,?,?,?,?,NULL,NULL,NULL)",
                               ((cik, c, q, date.isoformat(), *p) for c, p in merged.items() if p[1] > 0))
        # Recompute adjacent comparisons even when backfilling older history.
        db.execute("DELETE FROM fii_holdings WHERE action_type='SOLD_OUT'")
        for q, in db.execute("SELECT DISTINCT quarter FROM reports").fetchall():
            prev = _previous(q)
            db.execute("""WITH active_filers AS (
                    SELECT DISTINCT institution_cik FROM fii_holdings
                    WHERE report_quarter=? AND shares_held>0)
                INSERT OR IGNORE INTO fii_holdings
                SELECT p.institution_cik,p.cusip,?,r.filed,p.issuer_name,0,0,NULL,NULL,NULL
                FROM fii_holdings p JOIN reports r ON r.cik=p.institution_cik AND r.quarter=?
                JOIN active_filers a ON a.institution_cik=p.institution_cik
                WHERE p.report_quarter=? AND p.shares_held>0""", (q, q, q, prev))
            db.execute("""UPDATE fii_holdings AS h SET
                (shares_change_qoq,percent_change_qoq,action_type)=(
                SELECT h.shares_held-coalesce(p.shares_held,0),
                       100.0*(h.shares_held-p.shares_held)/nullif(p.shares_held,0),
                       CASE WHEN h.shares_held=0 THEN 'SOLD_OUT'
                            WHEN coalesce(p.shares_held,0)=0 THEN 'NEW'
                            WHEN h.shares_held>p.shares_held THEN 'ADDED'
                            WHEN h.shares_held<p.shares_held THEN 'TRIMMED'
                            ELSE 'UNCHANGED' END
                FROM reports r LEFT JOIN fii_holdings p ON p.institution_cik=r.cik
                  AND p.report_quarter=r.quarter AND p.cusip=h.cusip
                WHERE r.cik=h.institution_cik AND r.quarter=?)
                WHERE h.report_quarter=?""", (prev, q))


def ingest_13f_quarters(num_quarters=4):
    page = BeautifulSoup(sec_response(INDEX).content, "html.parser")
    urls = list(dict.fromkeys(urljoin(INDEX, a["href"]) for a in page.select('a[href$=".zip"]')
                              if "13f" in a["href"].lower()))
    if not 1 <= num_quarters <= len(urls):
        raise ValueError(f"Requested {num_quarters} archives, found {len(urls)}")
    periods, filings, identifiers = set(), defaultdict(dict), set()
    for url in reversed(urls[:num_quarters]):
        with ZipFile(io.BytesIO(sec_response(url).content)) as z:
            _read_archive(z, periods, filings, identifiers)
    if not filings:
        raise ValueError("No foreign filings found")
    with closing(sqlite3.connect(DB_PATH)) as db:
        _save(db, periods, filings, identifiers)
    return sorted(periods)


def _resolve(db, ticker):
    cached = db.execute("SELECT cusip FROM ticker_cusip_map WHERE ticker=?", (ticker,)).fetchone()
    if cached:
        return cached[0]
    # OpenFIGI returns FIGIs, not proprietary identifiers. Crosswalk against
    # optional SEC FIGIs or validate the North American ISIN in the same batch.
    import yfinance as yf
    missed = None
    try:
        isin = yf.Ticker(ticker).isin or ""
    except Exception as exc:  # Yahoo's rate limit and curl_cffi errors are not requests exceptions.
        isin, missed = "", exc
    jobs = [dict(idType="TICKER", idValue=ticker, exchCode="US", marketSecDes="Equity")]
    if len(isin) == 12 and isin[:2] in ("US", "CA"):
        jobs.append(dict(idType="ID_ISIN", idValue=isin, exchCode="US"))
    response = requests.post("https://api.openfigi.com/v3/mapping", json=jobs, timeout=12)
    response.raise_for_status()

    def ids(result):
        return {row[k] for row in result.get("data") or []
                for k in ("figi", "compositeFIGI", "shareClassFIGI") if row.get(k)}

    results = response.json()
    if not isinstance(results, list) or not results or not all(isinstance(r, dict) for r in results):
        raise ValueError("Unexpected OpenFIGI reply")
    figis = ids(results[0])
    candidates = {c for figi in figis for c, in db.execute(
        "SELECT cusip FROM identifiers WHERE figi=?", (figi,))}
    if len(jobs) == 2 and len(results) == 2 and figis & ids(results[1]):
        candidates.add(isin[2:-1])
    if len(candidates) != 1:
        if missed:  # Half the evidence is missing, so this is an outage rather than an unknown security.
            raise ValueError("ISIN lookup unavailable") from missed
        return None
    cusip = candidates.pop()
    with db:
        db.execute("INSERT OR IGNORE INTO ticker_cusip_map VALUES (?,?,CURRENT_TIMESTAMP)", (ticker, cusip))
    return cusip


def reconcile_flow(holders, q, totals):
    buys = sum(h["action_type"] in ("NEW", "ADDED") for h in holders)
    sells = sum(h["action_type"] in ("TRIMMED", "SOLD_OUT") for h in holders)
    active = sum(h["shares_held"] > 0 for h in holders)
    compared = sum(h["action_type"] is not None for h in holders)
    # Breadth of reported share changes, independent of price movement.
    score = (buys - sells) / max(1, compared)
    signal = ("Strong Foreign Buying" if score >= .3 else "Heavy Foreign Selling" if score <= -.3
              else "Moderate Foreign Buying" if score > .05 else "Moderate Foreign Selling" if score < -.05
              else "Neutral / Holding")
    if not compared:
        return buys, sells, None, "Comparison unavailable", (
            f"In {q}, {active} foreign managers held shares, with no comparable prior reports.")
    net = sum(h["shares_change_qoq"] for h in holders if h.get("shares_change_qoq") is not None)
    shares, value = totals.get(q, (0, 0))
    # After a complete exit only the previous quarter has an implied price.
    if not shares:
        shares, value = totals.get(_previous(q), (0, 0))
    change = net * value / shares if shares > 0 and value > 0 else None
    conflict = (buys - sells) * net < 0
    if conflict:
        signal = "Mixed / Rotating"
    elif not net:
        signal = "Neutral / Holding"
    direction = "added" if net > 0 else "sold"
    movement = f"they {direction} {abs(net):,} shares on net" if net else "net share flow was flat"
    summary = (f"In {q}, {buys} foreign managers bought and {sells} sold, "
               f"{'but' if conflict else 'and'} {movement}.")
    return buys, sells, change, signal, summary


def current_holders(summary):
    """A confirmed exit affects flows but is not a current stake."""
    rows = [h for h in summary.get("top_holders") or [] if h.get("action_type") != "SOLD_OUT"
            and ("shares_held" not in h or (number(h["shares_held"]) or 0) > 0)]
    return sorted(rows, key=lambda h: -(number(h.get("market_value_usd")) or 0))


def holder_action(row):
    action = row.get("action_type")
    label, color = {"ADDED": ("Added", "emerald"), "NEW": ("New Position", "blue"),
                    "UNCHANGED": ("No Change", "muted"), "TRIMMED": ("Trimmed", "rose"),
                    "SOLD_OUT": ("Sold Out", "rose")}.get(action, ("No comparison", "muted"))
    pct = number(row.get("percent_change_qoq"))
    if action in ("ADDED", "TRIMMED") and pct is not None:
        if abs(pct) < .5:
            return "No Change", "muted"
        label += f" {pct:+.1f}%" if abs(pct) < 1 else f" {pct:+.0f}%"
    return label, color


def _quarter_holders(db, cusip, q):
    """Derive comparisons from actual positions, including for pre-gate databases."""
    previous = _previous(q)
    active_filers_in_q = {r[0] for r in db.execute(
        "SELECT DISTINCT institution_cik FROM fii_holdings WHERE report_quarter=? AND shares_held>0", (q,))}
    # A withheld report has no visible holdings, so its fund's next report is not all new buying.
    prior_filers = {r[0] for r in db.execute(
        "SELECT DISTINCT institution_cik FROM fii_holdings WHERE report_quarter=? AND shares_held>0", (previous,))}
    positions = {q: {}, previous: {}}
    for row in db.execute("""SELECT h.*,i.name,i.country_name FROM fii_holdings h
            JOIN institutions i ON i.cik=h.institution_cik
            WHERE cusip=? AND report_quarter IN (?,?) AND shares_held>0""", (cusip, q, previous)):
        positions[row["report_quarter"]][row["institution_cik"]] = dict(row)
    current, prior = positions[q], positions[previous]
    holders = []
    for cik in (current.keys() | prior.keys()) & active_filers_in_q:
        old = prior.get(cik)
        h = current.get(cik)
        if h is None:
            h = dict(old, report_quarter=q, filing_date=None, shares_held=0, market_value_usd=0)
        before = old["shares_held"] if old else 0
        delta = h["shares_held"] - before if old or cik in prior_filers else None
        pct = 100 * delta / before if before else None
        action = (None if delta is None else "SOLD_OUT" if not h["shares_held"] else
                  "NEW" if not before else "ADDED" if delta > 0 else "TRIMMED" if delta < 0 else "UNCHANGED")
        h.update(name=clean_institution_name(h["name"]), shares_change_qoq=delta,
                 percent_change_qoq=pct, action_type=action)
        holders.append(h)
    holders.sort(key=lambda h: (-h["market_value_usd"], h["name"], h["institution_cik"]))
    eligible = [prior[cik] for cik in prior.keys() & active_filers_in_q]
    return holders, (sum(h["shares_held"] for h in eligible), sum(h["market_value_usd"] for h in eligible))


def get_fii_summary(ticker, shares_outstanding=None):
    if not Path(DB_PATH).exists():
        return {"status": "empty"}
    with closing(sqlite3.connect(DB_PATH)) as db:
        db.row_factory = sqlite3.Row
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='reports'").fetchone():
            return {"status": "empty"}
        quarters = [r[0] for r in db.execute("SELECT DISTINCT quarter FROM reports ORDER BY quarter DESC LIMIT 8")]
        if not quarters:
            return {"status": "empty"}
        cusip = _resolve(db, ticker.strip().upper())
        if not cusip:
            return {"status": "unresolved"}
        q = quarters[0]
        holders, eligible_prior = _quarter_holders(db, cusip, q)
        totals = {}
        for period, shares, value in db.execute("""
            SELECT report_quarter,sum(shares_held),sum(market_value_usd)
            FROM fii_holdings WHERE cusip=? GROUP BY report_quarter""", (cusip,)):
            totals[period] = (shares, value)
        # A late or withheld report must not look like a sale, so the trend follows only
        # managers with public holdings in every quarter shown.
        marks = ",".join("?" * len(quarters))
        steady, trend = f"""SELECT institution_cik FROM fii_holdings WHERE shares_held>0 AND report_quarter IN ({marks})
            GROUP BY institution_cik HAVING count(DISTINCT report_quarter)=?""", {}
        comparable = db.execute(f"SELECT count(*) FROM ({steady})", (*quarters, len(quarters))).fetchone()[0]
        for period, shares, count in db.execute(f"""
            SELECT report_quarter,sum(shares_held),count(DISTINCT CASE WHEN shares_held > 0 THEN institution_cik END)
            FROM fii_holdings WHERE cusip=? AND institution_cik IN ({steady}) GROUP BY report_quarter""",
                                                (cusip, *quarters, len(quarters))):
            trend[period] = (shares, count)

    def pct(shares):
        return 100 * shares / shares_outstanding if shares_outstanding and shares_outstanding > 0 else None

    history = []
    for period in reversed(quarters if comparable else []):
        shares, count = trend.get(period, (0, 0))
        owned = pct(shares)
        prior = _previous(period)
        before = pct(trend.get(prior, (0, 0))[0]) if prior in quarters else None
        history.append(dict(quarter=period, ownership_percent=owned, fii_count=count,
                            qoq_change_pp=owned - before if before is not None else None))
    for h in holders:
        h["ownership_percent"] = pct(h["shares_held"])
    value = totals.get(q, (0, 0))[1]
    active = sum(h["shares_held"] > 0 for h in holders)
    # Use only comparable managers for the exit price.
    buys, sells, change, signal, summary = reconcile_flow(holders, q, {q: totals.get(q, (0, 0)),
                                                                     _previous(q): eligible_prior})
    changes = [h["shares_change_qoq"] for h in holders if h["shares_change_qoq"] is not None]
    return dict(status="ok" if holders else "no_holders", quarter=q, fii_ownership_percent=pct(totals.get(q, (0, 0))[0]),
                total_fii_value_usd=value, fii_count=active, total_fii_holders=active,
                qoq_net_shares_change=sum(changes) if changes else None, funds_buying_count=buys, funds_selling_count=sells,
                net_fii_flow_usd=change, qoq_net_value_change_usd=change, history=history, top_holders=holders,
                sentiment_signal=signal, plain_english_summary=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quarters", type=int, default=4)
    print("Loaded", *ingest_13f_quarters(parser.parse_args().quarters))
