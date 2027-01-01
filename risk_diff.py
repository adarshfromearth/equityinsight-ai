"""On-demand comparison of public EDGAR business, risk and MD&A disclosures."""
from collections import Counter
import re
from urllib.parse import unquote

from bs4 import BeautifulSoup
import requests
import streamlit as st

from data_fetcher import sec_cik, sec_json, sec_response


@st.cache_data(ttl=86400, max_entries=32, show_spinner=False)
def _history(cik):
    return sec_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")["filings"]


_BASE = {"10-K", "10-KT"}
_FOREIGN = {"20-F", "40-F"}
_ARCHIVE_LIMIT = 5


def _annual_rows(block):
    """Read by original index, even when an optional SEC column is absent."""
    def field(name, i):
        values = block.get(name) or []
        return str(values[i] or "").strip() if i < len(values) else ""

    annual_forms = _BASE | _FOREIGN | {"10-K/A"}
    for i, form in enumerate(block["form"]):
        if form in annual_forms:
            yield dict(form=form, filingDate=field("filingDate", i), reportDate=field("reportDate", i),
                       primaryDocument=field("primaryDocument", i), accessionNumber=field("accessionNumber", i))


def _periods(rows, forms):
    # A 52/53-week fiscal calendar can end in January and again in December.
    # Use the full period end when present. Fall back to filing year only for
    # rows without a report date, and never let an amendment displace a base.
    candidates = sorted((r for r in rows if r["form"] in forms),
                        key=lambda r: r["filingDate"], reverse=True)
    candidates.sort(key=lambda r: (r["form"] == "10-K/A", not r["reportDate"]))
    selected = {}
    filing_years = set()
    for row in candidates:
        period = row["reportDate"] or row["filingDate"]
        year = row["filingDate"][:4]
        if not row["reportDate"] and year in filing_years:
            continue
        selected.setdefault(period, row)
        filing_years.add(year)
    return [selected[d] for d in sorted(selected, reverse=True)[:2]]


def _facts_rows(cik):
    # Some issuers publish more than five archive files between annual reports.
    # Use the latest accounting period per accession, never comparative prior-year values.
    facts = sec_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")["facts"]
    annual = {}
    for taxonomy in ("us-gaap", "ifrs-full"):
        for concept in ("Assets", "LiabilitiesAndStockholdersEquity", "NetIncomeLoss", "ProfitLoss"):
            for unit in facts.get(taxonomy, {}).get(concept, {}).get("units", {}).values():
                for fact in unit:
                    if fact.get("form") not in _BASE | _FOREIGN or not fact.get("end"):
                        continue
                    acc = fact["accn"]
                    if acc not in annual or fact["end"] > annual[acc]["reportDate"]:
                        annual[acc] = dict(form=fact["form"], filingDate=fact["filed"], reportDate=fact["end"],
                                           accessionNumber=acc, primaryDocument="")
    return annual.values()


def _html_name(path):
    name = unquote(str(path or "")).split("#", 1)[0].rsplit("/", 1)[-1].split("?", 1)[0].strip()
    if re.fullmatch(r"[\w.-]+\.html?", name, re.I) and not re.fullmatch(r"R\d+\.html?|.*-index\.html?", name, re.I):
        return name
    return ""


def _document(row, cik):
    acc = row["accessionNumber"].replace("-", "")
    if not acc.isdigit():
        return None
    folder = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/"
    name = _html_name(row["primaryDocument"])
    if not name:
        items = sec_json(folder + "index.json")["directory"]["item"]
        candidates = [(int(item.get("size") or 0), doc) for item in items
                      if (doc := _html_name(item.get("name")))]
        if not candidates:
            return None
        name = max(candidates)[1]
    return dict(form=row["form"], date=row["filingDate"], period=row["reportDate"] or row["filingDate"],
                url=folder + name)


def _domestic_rows(cik, wanted):
    """Annual rows from recent filings, then older archives until enough 10-K periods appear."""
    history = _history(cik)
    rows = list(_annual_rows(history["recent"]))
    archives = history.get("files") or []
    for entry in archives[:_ARCHIVE_LIMIT]:
        if len(_periods(rows, _BASE)) >= wanted:
            break
        name = entry["name"]
        if not re.fullmatch(r"[\w.-]+\.json", name, re.I):
            raise ValueError("Invalid SEC archive name")
        rows.extend(_annual_rows(sec_json("https://data.sec.gov/submissions/" + name)))
    return rows, archives


def _filings(cik):
    rows, archives = _domestic_rows(cik, 2)

    capped = len(archives) > _ARCHIVE_LIMIT and len(_periods(rows, _BASE)) < 2
    if capped:
        seen = {r["accessionNumber"] for r in rows}
        rows.extend(r for r in _facts_rows(cik) if r["accessionNumber"] not in seen)
    domestic = _periods(rows, _BASE | {"10-K/A"})
    selected = domestic or _periods(rows, _FOREIGN)
    filings = [doc for row in selected if (doc := _document(row, cik))]
    if selected and not domestic:
        forms = " and ".join(dict.fromkeys("Form " + r["form"] for r in selected))
        return filings, f"This foreign issuer files {forms}. The comparison covers U.S. Form 10-K disclosures."
    if len(filings) == 2:
        return filings, ""
    if len(filings) < len(selected):
        return filings, "An annual filing was found, but its SEC folder has no usable HTML report."
    if capped:
        return filings, "Fewer than two annual 10-K periods were found in recent filings, five archives and SEC Company Facts."
    if filings:
        return filings, "Only 1 annual 10-K period is on file with the SEC. A year-over-year comparison is not yet available."
    return [], "No annual 10-K, 10-KT, 20-F or 40-F reports were found in the SEC filing history."


_START = re.compile(r"(?im)^item\s*1\s*a\b[\s.:–—-]*risk\s+factors\b[.:]?")
_END = re.compile(r"(?im)^item\s*(?:1\s*b|2)\b(?=[ .:–—-]*(?:unresolved|properties|$))")


_BUSINESS = re.compile(r"(?im)^item\s*1\b[\s.:–—-]*business\b[.:]?")
_MDA = re.compile(r"(?im)^item\s*7\b[\s.:–—-]*(?:management[’']?s\s+discussion(?:\s+and\s+analysis(?:\s+of\s+financial\s+condition\s+and\s+results\s+of\s+operations)?)?|md&a)\b[.:]?")
_MDA_END = re.compile(r"(?im)^item\s*(?:7\s*a|8)\b(?=[ .:–—-]*(?:quantitative|financial|$))")
_BOUNDS = {"1": (_BUSINESS, _START), "1A": (_START, _END), "7": (_MDA, _MDA_END)}


def _body(html_text):
    # Exclude the large machine-readable header before building the document tree.
    html_text = re.sub(r"<ix:header\b.*?</ix:header>", "", html_text, flags=re.I | re.S)
    soup = BeautifulSoup(html_text, "html.parser")
    for link in soup.find_all("a", href=True):
        if re.fullmatch(r"(?:item\s*(?:1[ab]|2)\.?\s*)?(?:risk factors|unresolved staff comments|properties)?",
                        " ".join(link.stripped_strings), re.I):
            link.decompose()
    for tag in soup.find_all(["script", "style", "ix:header", "ix:hidden", "xbrli:context",
                               "xbrli:unit", "noscript", "footer", "header"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.I)):
        tag.decompose()
    for tag in soup.find_all(["p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "td"]):
        tag.insert_before("\n")
        tag.insert_after("\n")
    lines = (" ".join(line.split()) for line in soup.get_text().replace("\xad", "").splitlines())
    body = "\n".join(line for line in lines if line and not re.fullmatch(
        r"\d{1,4}|[•●▪]|item 1b, 1c|table of contents|part i(?:\s*item 1a)?|.{0,65}form 10-k\s*[|•]?\s*\d*", line, re.I))
    return body


def _section(body, item):
    opening, closing = _BOUNDS[item]
    sections = []
    starts = list(opening.finditer(body))
    for i, start in enumerate(starts):
        end = closing.search(body, start.end())
        if end and (i + 1 == len(starts) or end.start() < starts[i + 1].start()):
            sections.append(body[start.end():end.start()].strip())
    if not sections:
        return []
    section = max(sections, key=len)
    paragraphs = []
    for line in section.splitlines():
        if re.fullmatch(r"(?:item\s*(?:1a?|7)\.?|part ii)", line, re.I):
            continue
        if paragraphs and re.match("[a-z]", line) and not re.search(r"[.!?]$", paragraphs[-1]):
            paragraphs[-1] += " " + line
        else:
            paragraphs.append(line)
    return _announcements(paragraphs) if item == "7" else paragraphs


def _announcements(lines):
    # Keep short product names with the disclosure that identifies them as launches.
    result = []
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if re.search(r"announcements? during|new product.*following:", line, re.I):
            group = [line]
            while i < len(lines) and re.match(r"^(?:•|\w+ Quarter \d{4}:)", lines[i], re.I):
                group.append(lines[i])
                i += 1
            line = " ".join(group)
        result.append(line)
    return result


def extract_item_1(html_text):
    return _section(_body(html_text), "1")


def extract_item_1a(html_text):
    return _section(_body(html_text), "1A")


def extract_item_7(html_text):
    return [p for p in _section(_body(html_text), "7") if _topics(p, INITIATIVES)]


@st.cache_data(ttl=86400, max_entries=32, show_spinner=False)
def _read(url):
    body = _body(sec_response(url).content.decode("utf-8", "replace"))
    # Match against the full prior text, including paragraphs that gained a topic.
    return {item: _section(body, item) for item in _BOUNDS}


TOPICS = {
    "Tariffs": r"tariff|trade (?:war|restriction|policy)|import dut",
    "Geopolitics": r"geopolitic|armed conflict|sanction|export control",
    "Customer concentration": r"(?:customer concentration|(?:key|major|largest|single|few|one|limited number of) customers?|customers? .{0,40}(?:account|represent))",
    "Workforce": r"labor shortage|wage inflation|labor dispute",
    "Supply chain": r"supply|suppliers?|logistics|shortage|component availability",
    "Margins": r"pricing|price pressure|margin|cost pressure",
    "Liquidity": r"liquidity|cash flow|working capital",
    "Debt": r"debt|borrowing|credit (?:rating|agreement|facility)|refinanc|interest rate",
    "M&A": r"acqui(?:re|sition)|merger|divest",
    "Regulation": r"regulat|antitrust|litigat|investigation|enforcement|legislat|compliance",
    "Cybersecurity": r"cyber|ransomware|data breach|information security",
    "Energy": r"electri(?:cal|city)|power supply|energy costs?",
    "AI": r"ai\b|artificial intelligence|compute|machine learning|gpu",
    "Infrastructure": r"datacenter|data center|capital expenditure|capacity",
    "R&D": r"research and development|r&d\b",
    "Competition": r"compet|market share",
    "Demand": r"demand|order cancellations?",
    "Products": r"new products?|product development|product defects?",
}
INITIATIVES = {
    "R&D": r"r\s*&\s*d\b|research (?:and|&) development",
    "Partnerships": r"partnership|partnered|strategic (?:alliance|agreement)|joint venture|collaborat",
    "M&A": TOPICS["M&A"],
    "New products": r"new (?:products?|services?|offerings?|features?)|launch|rollout|unveil|introduc(?:ed|ing|tion of)|product announcements?",
    "Expansion": r"capex|capital expenditures?|capacity|new (?:markets?|facilit|plant)|data ?centers?|expansion",
    "AI": TOPICS["AI"],
    "Cloud": r"cloud\b",
}

_NOISE = re.compile(
    r"table of contents|^page\s+\d+|^item\s+\d|^part [ivx]+\b|form 10-k\s*\||"
    r"executive officers?|president and|managing director|joined (?:the company|us) in|principal financial officer|chief .{0,35}officer|vice president|served as|held (?:various|senior)|"
    r"(?:prior to joining|board of directors|appointed as|earned (?:a|his|her)|age[d]? \d{2}\b)|"
    r"(?:income|deferred|effective) tax|tax (?:rate|expense|provision|benefit)|"
    r"footnote|accounting (?:polic|standard|guidance|pronouncement)|financial statements|"
    r"^(?:note \d+|the following table|in millions|years? ended)|section 404|"
    r"forward.looking|safe harbor|actual results (?:may|could) differ|"
    r"(?:stock|share|market) price.{0,65}(?:volatil|fluctuat)|volatil.{0,60}(?:stock|share) price|"
    r"price of (?:our )?(?:common )?stock|(?:stock|securities) markets? (?:generally|have experienced)",
    re.I)
_FIGURE = re.compile(r"[$€£]\s*\d|\d[\d,.]*\s*(?:%|percent|million|billion|customers?|clients?)|"
                     r"\b(?:by|until|before|through|deadline of) (?:fiscal )?(?:20\d\d|[A-Z][a-z]+ \d)", re.I)
_POSSIBLE = re.compile(r"\b(?:may|might|could) (?:also |potentially |be )?(\w+)", re.I)
_ACTUAL = re.compile(r"\b(?:has|have|had|is|are|was|were) (?:already |been |now |currently )?"
                     r"(experienc|fac|incurr|suffer|encounter|impact|disrupt|increas|declin|result|affect|los|delay|restrict)\w+", re.I)


def _escalation(sentence, possible):
    """Require a shared event, not just a modal somewhere in the prior paragraph."""
    verbs = {v.lower() for v in _ACTUAL.findall(sentence)}
    if not verbs or re.search(r"\b(?:not|never)\b", sentence, re.I):
        return ""
    def event(text):
        return {w[:5] for w in _words(text) if len(w) > 3 and w not in
                {"have", "were", "could", "might", "been", "already", "currently", "potentially"}}
    current = event(sentence)
    for old, paragraph in possible:
        if not any(word.lower().startswith(v) for word in _POSSIBLE.findall(old) for v in verbs):
            continue
        prior = event(old)
        if len(current & prior) >= 2 and len(current & prior) / len(current | prior) >= .65:
            return paragraph
    return ""


def _topics(text, patterns):
    return [name for name, pattern in patterns.items() if re.search(r"\b(?:" + pattern + ")", text, re.I)]


DATES = re.compile(r"\b(?:19|20)\d\d\b|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b", re.I)


def _words(text):
    return re.findall(r"\w+", DATES.sub("", re.sub(r"\bfy\s*\d{2,4}\b", "", text.lower())))


def _sentences(text):
    return re.split(r"(?<!\b[A-Z]\.)(?<!Inc\.)(?<!Corp\.)(?<=[.!?])\s+(?=[A-Z0-9“])", text)


def _initiative_signal(sentence):
    """Prioritize concrete actions over recurring spending and sales commentary."""
    if not _topics(sentence, INITIATIVES) or re.search(
            r"\b(?:originally established|subject to|unable to|revenue .*increased|expenses include payroll|"
            r"assist customers|expenses (?:also )?include|gross margin percentage decreased|this risk|could (?:increase|limit|result|adversely)|adversely affect|depends heavily|"
            r"total employees|recruiting and retaining)", sentence, re.I):
        return 0
    if re.search(r"\b(?:extended (?:this|our|the) partnership|significant announcements|will provide expanded)", sentence, re.I):
        return 4
    if re.search(r"\b(?:acquired|acquisition of|launch|announc|unveil|partnered|partnership|joint venture|will provide|"
                 r"introduc(?:ed|ing)|expand|competitive advantage|capacity expansion|rollout)", sentence, re.I):
        return 3
    if re.search(r"^(?:operating expenses|gross margin|cost of revenue|.{1,40} gross margin)", sentence, re.I):
        return 0
    if re.search(r"\b(?:invest|build|deployed|developing a new|new (?:product|service)|"
                 r"capital expenditure|capex|r&d|research and development|collaborat|differentiat)", sentence, re.I):
        return 2
    return 0


def _diff(latest, prior, item="1A"):
    changes = []
    risk = item == "1A"
    possible = [(s, p) for p in prior for s in _sentences(p) if risk and _POSSIBLE.search(s)]
    matched_prior = set()
    for current, previous, removed in ((latest, prior, False), (prior, latest, True)):
        if removed and not risk:
            break
        candidates = [set(_words(p)) for p in previous]
        known = {tuple(_words(s)) for p in previous for s in _sentences(p)}
        for paragraph in dict.fromkeys(current):
            words = set(_words(paragraph))
            if len(words) < 3 or _NOISE.search(paragraph) or (removed and paragraph in matched_prior):
                continue
            inserted = [s for s in _sentences(paragraph) if tuple(_words(s)) not in known]
            if not inserted:
                continue
            score, index = max(((len(words & other) / len(words | other), i)
                                for i, other in enumerate(candidates)), default=(0, None))
            if removed and score >= .55:
                continue
            matches = []
            for sentence in inserted:
                topics = _topics(sentence, TOPICS if risk else INITIATIVES)
                escalation = _escalation(sentence, possible) if risk and not removed else ""
                signal = 0 if risk else _initiative_signal(sentence)
                if not risk and not signal:
                    continue
                if not topics and not escalation and not (risk and _FIGURE.search(sentence) and _POSSIBLE.search(sentence)):
                    continue
                if risk and re.search(r"undrawn capacity|available credit under", sentence, re.I):
                    continue
                if not risk and re.search(r"^operating expenses|^the increase was primarily", sentence, re.I):
                    continue
                quantified = bool(_FIGURE.search(sentence))
                if score > .85 and not escalation and not quantified:
                    continue
                weight = 6 * bool(escalation) + 3 * quantified + min(3, len(topics)) + signal
                if risk and re.search(r"tariff|export control|supply chain|breach|default|shortage|constraint", sentence, re.I):
                    weight += 1
                matches.append((weight, sentence, topics, escalation))
            if not matches:
                continue
            weight, excerpt, topics, escalation = max(matches, key=lambda m: m[0])
            kind = "removed" if removed else "modified" if escalation or score >= .55 else "new"
            before = paragraph if removed else escalation or (previous[index] if kind == "modified" else "")
            if before and not removed:
                matched_prior.add(before)
            status = "Removed" if removed else "Escalated" if escalation else "New" if kind == "new" else "Expanded"
            changes.append(dict(kind=kind, status=status, score=score, topics=topics[:3] or ["Operations"],
                before=before, after="" if removed else paragraph, inserted=[] if removed else inserted,
                rank=(not removed, weight, 1-score), item=item, excerpt=excerpt))
    return sorted(changes, key=lambda x: x["rank"], reverse=True)


def _condense(change, topic, risk):
    """Prefer a short, self-contained factual clause. Preserve modal language."""
    from textwrap import shorten
    text = re.sub(r"^[•▪●\s]+|^(?:In addition|Furthermore|Moreover|Additionally),\s*", "", change["excerpt"])
    text = re.sub(r"\s*\(“[^”]+”\)", "", text)
    text = re.sub(r"research and development", "R&D", text, flags=re.I)
    text = re.sub(r"\b(?:we|our|us)\b", lambda m: {"we": "they", "our": "their", "us": "them"}[m[0].lower()],
                  text, flags=re.I)
    text = re.sub(r"^(?:During|In) fiscal \d{4}, ", "", text)
    text = text[:1].upper() + text[1:]
    status = change["status"]
    label = topic if topic.isupper() else topic.lower()
    title = ("Management reports actual effects from " if status == "Escalated" else
             "New filing highlights risks around " if risk and status == "New" else
             "Management expands its warning about " if risk else
             "Management outlines new plans for " if status == "New" else
             "Management adds detail on plans for ") + label
    # Condense long enumerations without changing a forecast into a certainty.
    modal = re.search(r" (could|may|might|would) (increase|reduce|delay|limit|raise|disrupt|affect) ", text)
    if modal and text[:modal.start()].count(",") >= 3 and not text.startswith(("If ", "When ")):
        subject = text.split(",")[0]
        if len(subject.split()) <= 5:
            text = subject + " and other pressures" + text[modal.start():]
    if risk and status != "Escalated":
        if modal:
            effect = re.split(r"[,.;]", modal.string[modal.end():])[0]
            candidate = f"{topic} pressures {modal[1]} {modal[2]} {effect}"
            if 5 <= len(candidate.split()) <= 9:
                title = candidate
        elif re.search(r"could result in shortages and higher costs", text, re.I):
            title = f"{topic} could worsen shortages and raise costs"
        elif re.search(r"export controls.*charges for excess or obsolete inventory", text, re.I):
            title = "Export controls could trigger inventory charges"
        elif re.search(r"contract manufacturers.*reduced control over delivery", text, re.I):
            title = "Outsourcing limits control over delivery schedules"
        elif re.search(r"capacity constraints.*may modify.*pricing", text, re.I):
            title = "Capacity limits could prompt pricing changes"
    if risk and re.search(r"capacity constraints?", text, re.I) and topic == "Energy":
        title = "Energy demand puts pressure on capacity"
    if re.search(r"R&D expenses increased", text, re.I):
        title = "Management increases spending on research and development"
        text = re.split(r" to support product development|, as well as", text)[0]
    if re.search(r"extended this partnership", text, re.I):
        title = "Management extends an existing strategic partnership"
        text = re.sub(r" and continue to .*? to (advance|develop|build|support) ", r" to \1 ", text)
    if re.search(r"announced the expansion of", text, re.I):
        title = "Management announces plans to expand capacity"
        text = re.split(r", (?:entered|signed|announced)", text)[0]
    if len(text) > 215 and text.startswith("If "):
        text = re.sub(r" (?:after|before) they .{35,}?, ", ", ", text, count=1)
    if len(text) > 215 and " risks including " in text:
        start, risks = text.split(" risks including ", 1)
        text = start + " risks including " + risks.split(",")[0]
    if len(text) > 215:
        text = re.split(r", (?:including|which|such as|any of which|as well as|and may) ", text)[0]
    if len(text) > 215:
        text = text.split(" and for ")[0]
    if len(text) > 215 and ", " in text[95:210]:
        text = text[:210].rsplit(", ", 1)[0]
    return title, shorten(text.rstrip(".") + ".", 220, placeholder="…")


def _cards(changes):
    cards = []
    seen = set()
    for change in changes:
        topic = change["topics"][0]
        if not change["after"] or topic in seen:
            continue
        status = change["status"]
        risk = change["item"] == "1A"
        title, summary = _condense(change, topic, risk)
        cards.append(dict(headline=title, summary=summary,
                          status=status, topic=topic, item=change["item"],
                          full_excerpt=change["after"], prior_excerpt=change["before"]))
        seen.add(topic)
        if len(cards) == 3:
            break
    return cards


def _takeaway(risks, bets):
    def label(card):
        name = card["topic"]
        return name if name.isupper() else name.lower()

    clauses = []
    if risks:
        verb = "reports actual impacts from" if risks[0]["status"] == "Escalated" else "flags exposure to"
        subject = {"Workforce": "workforce constraints", "Margins": "margin pressure",
                   "Supply chain": "supply chain disruptions"}.get(risks[0]["topic"], label(risks[0]))
        clauses.append(f"{verb} {subject}")
    if bets:
        clauses.append("highlights " + label(bets[0]) + " in its investment plans")
    return "Management " + " and ".join(clauses) + "." if clauses else "No material new disclosures stood out in the sections compared."


def compare_risk_factors(ticker, cik=None):
    pair = []
    try:
        identifier = int(cik or sec_cik(ticker.strip().upper()) or 0)
        if not identifier:
            return {"notice": "We couldn’t find this ticker in the SEC directory."}
        pair, notice = _filings(identifier)
        if notice or len(pair) < 2:
            return {"notice": notice, "filings": pair}
        sections = [_read(f["url"]) for f in pair]
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status == 429 or (status == 403 and "request rate threshold exceeded" in exc.response.text.lower()):
            notice = "SEC EDGAR temporarily rate-limited the request. Please retry in a moment."
        elif status == 403:
            notice = "SEC EDGAR denied access (HTTP 403). Check the SEC User-Agent and retry later."
        elif status is None:
            notice = "The SEC EDGAR request failed. Please retry later."
        else:
            notice = f"SEC EDGAR returned HTTP {status}. Please retry later."
        return {"notice": notice, "filings": pair}
    except (requests.Timeout, requests.ConnectionError):
        return {"notice": "The connection to SEC EDGAR failed or timed out. Please retry in a moment.", "filings": pair}
    except (requests.RequestException, AttributeError, ValueError, KeyError, TypeError, IndexError):
        return {"notice": "SEC EDGAR returned unreadable filing data. Please retry later.", "filings": pair}
    available = {item for item in _BOUNDS if all(
        any(len(p.split()) >= 3 for p in section[item]) for section in sections)}
    if not available:
        return {"notice": "We couldn’t locate comparable sections in both reports.", "filings": pair}

    def compare(item):
        return _diff(sections[0][item], sections[1][item], item) if item in available else []

    changes = compare("1A")
    bets = sorted(compare("1") + compare("7"), key=lambda c: c["rank"], reverse=True)
    # Segment commentary often repeats the same investment with different dollar amounts.
    distinct = []
    unique_bets = []
    for change in bets:
        words = set(_words(change["excerpt"]))
        if words and not any(len(words & other) / len(words | other) >= .65 for other in distinct):
            distinct.append(words)
            unique_bets.append(change)
    risks, opportunities = _cards(changes), _cards(unique_bets)
    missing = ["Item " + item for item in ("1", "7") if item not in available]
    bet_topics = Counter(t for c in bets for t in c["topics"])
    emphasis = " and ".join(t for t, _ in bet_topics.most_common(2))
    counts = {k: sum(c["kind"] == k for c in changes) for k in ("new", "modified", "removed")}
    headline = _takeaway(risks, opportunities)
    return dict(top_risks=risks, top_opportunities=opportunities, takeaway=headline,
                filings=pair, counts=counts, headline=headline, changes=changes,
                risk_notice="" if "1A" in available else "Item 1A wasn’t available in both filings.",
                initiative_notice=("Couldn’t compare " + " or ".join(missing) + " across both reports.") if missing else "",
                initiatives_available=len(missing) < 2, initiatives=bets,
                initiative_headline=(f"Management highlighted {emphasis} in new or expanded disclosures."
                                     if bets else "No substantial initiative changes found in the available sections."),
                new_opportunities=[c for c in bets if c["kind"] == "new"],
                expanded_initiatives=[c for c in bets if c["kind"] == "modified"],
                **{k: [c for c in changes if c["kind"] == k] for k in counts})


# Each theme lists its pattern, typical share of risk paragraphs, label and consequence.
# Typical shares are rounded medians across 18 large 10-K filings, with a 2% floor, so boilerplate ranks low.
RISK_THEMES = (
    (r"ai\b|artificial intelligence|machine learning", .04, "AI execution and costs",
     "AI costs could outrun the returns"),
    (r"data ?cent(?:er|re)s?|capacity|infrastructure", .06, "Capacity buildout",
     "delays or idle capacity could hurt returns"),
    (r"export (?:control|restriction|licen)|sanctions", .03, "Export restrictions",
     "new limits could close off markets"),
    (r"tariff|import dut|trade (?:war|restriction|polic|barrier)", .04, "Tariff exposure",
     "higher import costs could squeeze margins"),
    (r"geopolit|armed conflict|political (?:instability|unrest)", .03, "Geopolitical exposure",
     "conflict could disrupt sales or production"),
    (r"(?:limited|small) number of customers|(?:largest|major) customers?|customer concentration", .02,
     "Customer concentration", "losing a major account would dent revenue"),
    (r"supply chain|suppliers?|(?:single|sole).source", .10, "Supply disruptions",
     "shortages could delay sales and raise costs"),
    (r"cyber|ransomware|data breach|security (?:breach|vulnerabilit|incident)|unauthorized access", .08,
     "Data security", "a breach could disrupt service and cost customers"),
    (r"compet(?:e|itors?|ition|itive)\b", .15, "Competitive pressure", "rivals could take share or force price cuts"),
    (r"regulat(?:ions?|ory|ors?)\b|legislat", .30, "Regulatory changes", "new rules could raise costs or limit products"),
    (r"litigation|lawsuits?|legal proceedings?|antitrust", .10, "Legal and antitrust exposure",
     "adverse rulings could bring fines or force changes"),
    (r"patents?\b|intellectual property|loss of exclusivity", .05, "Patent and IP disputes",
     "lost protection could open the door to rivals"),
    (r"reimbursement|drug pric|medicare|clinical trial", .02, "Drug approval and pricing",
     "trial setbacks or lower prices could cut sales"),
    (r"exchange rates?|foreign currenc|currency fluctuat", .02, "Currency swings", "exchange rates could reduce reported profit"),
    (r"credit (?:loss|risk|quality)|loan loss|delinquen|charge-off", .02, "Credit losses",
     "more missed payments would reduce earnings"),
    (r"interest rates?", .03, "Interest rate shifts", "rate moves could raise costs or squeeze income"),
    (r"indebtedness|refinanc|covenants?|credit ratings?", .03, "Refinancing pressure", "costlier debt could limit cash for investment"),
    (r"catastroph|hurricane|reinsur", .02, "Catastrophe losses", "severe events could wipe out underwriting profit"),
    (r"climate|greenhouse|emissions?\b", .03, "Climate and emissions rules", "compliance or severe weather could raise costs"),
    (r"tenants?\b|clients?\b.{0,30}(?:lease|rent)|occupancy|vacanc", .02, "Tenant demand", "vacancies would reduce property income"),
    (r"commodity|raw materials?|oil and (?:natural )?gas prices|input costs?", .02, "Commodity costs",
     "price swings could squeeze margins"),
    (r"consumer (?:spending|demand|confidence)|economic (?:downturn|slowdown)|recession", .04, "Consumer demand",
     "weaker spending could cut sales"),
    (r"additional (?:capital|financing|funding)|history of (?:net )?losses|raise capital", .02, "Funding needs",
     "raising capital could dilute shareholders"),
    (r"labor\b|unions?\b|key personnel|skilled", .04, "Labor and hiring", "shortages or disputes could raise costs"),
)
_THREAT = re.compile(r"\b(?:could|may|might|would|adverse|harm|risk)", re.I)


def rank_risk_themes(paragraphs, limit=2):
    """Themes the filing stresses more than a typical 10-K does, as (label, sentence) pairs."""
    risks = [p for p in paragraphs if len(p.split()) >= 12 and _THREAT.search(p)]
    if len(risks) < 10:
        return []
    ranked = []
    for pattern, typical, label, effect in RISK_THEMES:
        hits = sum(bool(re.search(r"\b(?:" + pattern + ")", p, re.I)) for p in risks)
        share = hits / len(risks)
        if hits >= 3 and share >= .05:
            # The constant keeps rare topics from ranking first on a handful of mentions.
            ranked.append((share / (typical + .04), label,
                           f"The 10-K raises this in {share:.0%} of its risk paragraphs, and {effect}."))
    ranked.sort(key=lambda r: -r[0])
    return [(label, sentence) for _, label, sentence in ranked[:limit]]


def risk_factor_themes(ticker):
    """Structured themes from Item 1A of the latest 10-K. Empty for companies that do not file one."""
    try:
        cik = int(sec_cik(ticker.strip().upper()) or 0)
        latest = _periods(_domestic_rows(cik, 1)[0], _BASE)[:1] if cik else []
        filing = _document(latest[0], cik) if latest else None
        return rank_risk_themes(_read(filing["url"])["1A"]) if filing else []
    except (requests.RequestException, AttributeError, ValueError, KeyError, TypeError, IndexError):
        return []
