"""Rule-based peer selection: gather listings, gate them, score them, then widen in steps.

Market data arrives through the callables passed to select_peers. A provider failure
is raised as PeerFetchError, so it can never be mistaken for "no peers exist".
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import logging
import math
import re
from statistics import median

from yfinance import EquityQuery

from dcf_model import number

LOG = logging.getLogger(__name__)
TARGET, ENOUGH, MINIMUM = 4, 3, 2
WEIGHTS = {"business": .40, "size": .25, "profile": .25, "description": .10}
HOME_BONUS = .05
SAME, RELATED, SECTOR = 1, .75, .25
PLATFORM_FLOOR = 1e12
US_EXCHANGES = ("NMS", "NYQ", "NGM", "NCM", "ASE")

# Industries, never tickers. Related names must be close in size (5x).
RELATED_INDUSTRIES = (
    {"softwareinfrastructure", "softwareapplication"},
    {"banksregional", "banksdiversified"},
    {"insurancepropertycasualty", "insurancediversified"},
    {"grocerystores", "discountstores"},
    {"oilgasrefiningmarketing", "oilgasintegrated"},
    {"drugmanufacturersgeneral", "biotechnology"},
    {"aerospacedefense", "specialtyindustrialmachinery"},
)
# These count as related only when both companies are worth more than $1T.
PLATFORMS = {"softwareinfrastructure", "softwareapplication", "internetcontentinformation",
             "internetretail", "consumerelectronics"}

# Used only when the rules find fewer than two peers. Every entry needs a reason.
CURATED_PEERS = {
    "BRK-B": (("CB", "PGR", "UNP", "DUK"),
              "Hand-picked because the rules find no comparable conglomerate. "
              "These mirror Berkshire's insurance, rail and utility businesses."),
}
CURATED_PEERS["BRK-A"] = CURATED_PEERS["BRK-B"]

# Yahoo suffix -> (screener region, countries whose companies have their primary listing there).
_MARKETS = {}
for _suffixes, _region, _countries in (
        ("L", "gb", "United Kingdom|Jersey|Guernsey|Isle of Man"), ("NS BO", "in", "India"), ("T", "jp", "Japan"),
        ("HK", "hk", "Hong Kong|China|Macau"), ("TO V", "ca", "Canada"), ("PA", "fr", "France"), ("DE", "de", "Germany"),
        ("AS", "nl", "Netherlands"), ("SW", "ch", "Switzerland"), ("AX", "au", "Australia"),
        ("KS KQ", "kr", "South Korea"), ("SA", "br", "Brazil"), ("MI", "it", "Italy"), ("MC", "es", "Spain"),
        ("ST", "se", "Sweden"), ("CO", "dk", "Denmark"), ("OL", "no", "Norway"), ("HE", "fi", "Finland"),
        ("BR", "be", "Belgium"), ("LS", "pt", "Portugal"), ("IR", "ie", "Ireland"), ("VI", "at", "Austria"),
        ("WA", "pl", "Poland"), ("AT", "gr", "Greece"), ("SI", "sg", "Singapore"), ("TW TWO", "tw", "Taiwan"),
        ("SS SZ", "cn", "China"), ("NZ", "nz", "New Zealand"), ("JK", "id", "Indonesia"), ("KL", "my", "Malaysia"),
        ("BK", "th", "Thailand"), ("MX", "mx", "Mexico"), ("JO", "za", "South Africa"), ("TA", "il", "Israel"),
        ("SR", "sr", "Saudi Arabia"), ("IS", "tr", "Turkey|Türkiye"), ("VN", "vn", "Vietnam")):
    for _suffix in _suffixes.split():
        _MARKETS[_suffix] = (_region, set(_countries.split("|")), set(_suffixes.split()))


class PeerFetchError(RuntimeError):
    """Peer data could not be fetched. This says nothing about whether peers exist."""


def _tag(value):
    return re.sub("[^a-z]", "", str(value or "").lower())


def _industry_tag(info):
    return _tag(info.get("industry")) or _tag(info.get("industryKey"))


def _suffix(symbol):
    return symbol.rsplit(".", 1)[1] if "." in symbol else ""


def _values(field):
    groups = EquityQuery("eq", ["region", "us"]).valid_values[field]
    values = set().union(*groups.values()) if isinstance(groups, dict) else groups
    return {_tag(value): value for value in values}


def identity(info):
    """Company name without legal forms or share classes, so dual listings collapse."""
    name = re.sub(r"[^a-z0-9 ]", " ", str(info.get("longName") or info.get("shortName") or "").lower())
    name = re.sub(r"\b(class [abc]|inc|corp|corporation|co|company|plc|ltd|limited|holdings?|group|sa|ag|nv|se|the|adr|ads)\b",
                  " ", name)
    return " ".join(name.split())


def business_kind(info):
    """Banks, insurers, REITs, other financials and operating companies never mix."""
    industry = _industry_tag(info)
    for kind, pattern in (("bank", "bank"), ("insurer", "insurance"), ("reit", "reit"),
                          ("financial", "capitalmarkets|assetmanagement|creditservices|financial")):
        if re.search(pattern, industry):
            return kind
    return "financial" if "financ" in _tag(info.get("sector")) else "operating"


def relatedness(subject, other, subject_cap, other_cap):
    a, b = _industry_tag(subject), _industry_tag(other)
    if a and a == b:
        return SAME
    if any({a, b} <= group for group in RELATED_INDUSTRIES):
        return RELATED
    if {a, b} <= PLATFORMS and min(subject_cap or 0, other_cap or 0) > PLATFORM_FLOOR:
        return RELATED
    sector = _tag(subject.get("sector"))
    return SECTOR if sector and sector == _tag(other.get("sector")) else 0


def usd_cap(info, fx_to_usd):
    """Market cap in USD. Yahoo quotes pence prices but reports those caps in pounds."""
    cap = number(info.get("marketCap"))
    major = {"GBp": "GBP", "GBX": "GBP", "ZAc": "ZAR", "ILA": "ILS"}
    currency = major.get(info.get("currency"), info.get("currency"))
    if not cap or cap <= 0 or not currency:
        return None
    rate = 1 if currency == "USD" else number(fx_to_usd(currency))
    if not rate or rate <= 0:
        raise PeerFetchError(f"No {currency}/USD rate")
    return cap * rate


def one_listing_each(quotes, home=()):
    """Collapse share classes and venues: home market first, then the most traded line."""
    groups = defaultdict(list)
    for quote in quotes:
        groups[identity(quote) or quote["symbol"]].append(quote)
    chosen = {}
    for name, lines in groups.items():
        best = max(lines, key=lambda q: (_suffix(q["symbol"]) in home, number(q.get("averageDailyVolume3Month")) or 0,
                                         q["symbol"]))
        # Yahoo sometimes omits the cap on one venue. Borrow it from the same currency only.
        if not number(best.get("marketCap")):
            cap = next((q["marketCap"] for q in lines if number(q.get("marketCap"))
                        and q.get("currency") == best.get("currency")), None)
            best = dict(best, marketCap=cap)
        chosen[name] = best
    return chosen


_STOP = set("""the and of in to for an its is as with through by on or it was that from company companies inc corp
corporation ltd limited plc also operates operate segments segment provides provide offers offer services service products
product based headquartered founded incorporated formerly known name changed under brand brands various other including
include includes such well related worldwide international internationally united states america north europe asia rest
world global customers solutions business businesses new york california""".split())


def _terms(info):
    skip = _STOP | set(identity(info).split())
    words = [w for w in re.findall("[a-z]{3,}", str(info.get("longBusinessSummary") or "").lower()) if w not in skip]
    return Counter(words + [f"{a}_{b}" for a, b in zip(words, words[1:])])


def _description_scores(subject, others):
    """TF-IDF cosine. It is a weak signal, hence the smallest weight."""
    documents = [_terms(info) for info in (subject, *others)]
    seen = Counter(word for document in documents for word in document)
    vectors = [{w: (1 + math.log(n)) * math.log((1 + len(documents)) / (1 + seen[w])) for w, n in document.items()}
               for document in documents]
    norms = [math.sqrt(sum(v * v for v in vector.values())) or 1 for vector in vectors]
    return [min(1, sum(v * vector.get(w, 0) for w, v in vectors[0].items()) / norms[0] / norm / .15)
            for vector, norm in zip(vectors[1:], norms[1:])]


def _closeness(a, b, span):
    a, b = number(a), number(b)
    return None if a is None or b is None else max(0, 1 - abs(a - b) / span)


def _score(subject, cap, kind, countries, pool):
    rows = []
    texts = _description_scores(subject, [info for _, info, _ in pool])
    field, span = ("operatingMargins", .30) if kind in ("operating", "reit") else ("returnOnEquity", .15)
    for (symbol, info, other_cap), text in zip(pool, texts):
        margin = _closeness(info.get(field), subject.get(field), span)
        growth = _closeness(info.get("revenueGrowth"), subject.get("revenueGrowth"), .30)
        known = [v for v in (margin, growth) if v is not None]
        ratio = other_cap / cap if cap and other_cap else None
        parts = dict(business=relatedness(subject, info, cap, other_cap), description=text,
                     size=max(0, 1 - abs(math.log(ratio)) / math.log(25)) if ratio else 0,
                     profile=sum(known) / len(known) if known else 0)
        home = bool(info.get("country")) and info["country"] in countries
        rows.append(dict(symbol=symbol, ratio=ratio, margin=margin, home=home, **parts,
                         score=sum(WEIGHTS[k] * parts[k] for k in WEIGHTS) + HOME_BONUS * home))
    return sorted(rows, key=lambda row: (-row["score"], row["symbol"]))


def _within(row, factor):
    return row["ratio"] is not None and 1 / factor <= row["ratio"] <= factor


def _direct(rows, factor):
    """Same industry inside the band. Related industries never stretch past 5x."""
    return [r for r in rows if (r["business"] == SAME and _within(r, factor))
            or (r["business"] == RELATED and _within(r, 5))]


def climb(rows):
    """Widen 5x, 10x, 25x until three direct peers are found."""
    for factor in (5, 10, 25):
        picks = _direct(rows, factor)
        if len(picks) >= ENOUGH:
            break
    # Peers already found in a tighter band keep their place ahead of stretched ones.
    picks.sort(key=lambda r: next(f for f in (5, 10, 25) if _within(r, f)))
    picks = picks[:TARGET]
    if picks and not any(r["home"] for r in picks):
        local = next((r for r in _direct(rows, 10) if r["home"]), None)
        if local:
            picks = picks[:TARGET - 1] + [local]
    return picks, factor


def _size_phrase(ratios):
    low, high = min(ratios), max(ratios)

    def show(value):
        return f"{value:.0f}" if value >= 10 else f"{value:.1f}" if value >= .1 else f"{value:.2f}"
    return f"{show(low)}x" if show(low) == show(high) else f"{show(low)}–{show(high)}x"


def describe(ticker, picks, factor, filler):
    direct = [r for r in picks if r["business"] >= RELATED]
    business = ("the broader sector" if not direct else
                "the same industry" if all(r["business"] == SAME for r in direct) else "related business")
    if filler and direct:
        business += " plus sector names"
    margins = [r["margin"] for r in picks if r["margin"] is not None]
    size = f"{_size_phrase([r['ratio'] for r in picks])} {ticker}'s size"
    text = f"Chosen for {business}" + (f", {size} and similar margins." if margins and median(margins) >= .5
                                      else f" and {size}.")
    if filler or factor == 25:
        wide = any(not _within(r, 10) for r in picks)
        text += f" Low confidence: {'sizes differ widely' if wide else 'few direct peers exist'}."
    return text


def select_peers(ticker, info, *, screen, load, fx_to_usd, eligible):
    """Return dict(symbols, reason, confidence), or raise PeerFetchError.

    screen(query, size) returns quotes, load(symbol) a company profile and eligible(profile)
    whether it has enough undistorted ratios. The first two must raise when a fetch fails.
    """
    if not info:
        raise PeerFetchError(f"No profile for {ticker}")
    region, countries, venues = _MARKETS.get(_suffix(ticker), (None, set(), set()))
    countries = {info["country"]} if info.get("country") else countries
    price, shares = (number(info.get(k)) for k in ("currentPrice", "sharesOutstanding"))
    if not number(info.get("marketCap")) and price and shares and info.get("currency") not in ("ZAc", "ILA"):
        info = dict(info, marketCap=price * shares)
    cap, kind = usd_cap(info, fx_to_usd), business_kind(info)
    own, failed, profiles = identity(info), [], {}
    industries, sectors = _values("industry"), _values("sector")
    industry = _industry_tag(info)
    related = {industry}.union(*(group for group in RELATED_INDUSTRIES if industry in group))
    names = [industries[key] for key in sorted(related) if key in industries]
    sector = sectors.get(_tag(info.get("sector")))

    def query(field, values, *extra):
        return EquityQuery("and", [EquityQuery("is-in", [field, *values]), *extra])

    def us(field, values, low=None, high=None):
        bounds = [EquityQuery(op, ["intradaymarketcap", bound]) for op, bound in (("gt", low), ("lt", high)) if bound]
        return attempt(query(field, values, EquityQuery("is-in", ["exchange", *US_EXCHANGES]), *bounds))

    def local(field, values):
        if not region:
            return []
        quotes = attempt(query(field, values, EquityQuery("eq", ["region", region])))
        # London lists foreign companies under codes such as 0Q1F.L.
        return [q for q in quotes if _suffix(q["symbol"]) in venues and not re.match(r"0[A-Z0-9]{3}\.L$", q["symbol"])]

    def attempt(request):
        try:
            return [q for q in screen(request, 250) if q.get("quoteType") == "EQUITY" and q.get("symbol")
                    and not re.search(r"-P[A-Z]?$", q["symbol"])]
        except Exception as exc:
            raise PeerFetchError(f"Screener: {type(exc).__name__}") from exc

    def fetch(symbol):
        if symbol in profiles:
            return
        try:
            profiles[symbol] = load(symbol)
        except Exception as exc:
            if "RateLimit" in type(exc).__name__:
                raise PeerFetchError("Yahoo is limiting requests") from exc
            profiles[symbol] = None
        if not profiles[symbol]:
            failed.append(symbol)
            if len(failed) >= 3 and not any(profiles.values()):
                raise PeerFetchError("Yahoo is refusing company profiles")

    def primary(symbol):
        profile = profiles.get(symbol)
        return bool(profile) and (not _suffix(symbol) or profile.get("country") in _MARKETS[_suffix(symbol)][1])

    def gather(quotes, limit):
        """Verify primary listings while filling the shortlist, so secondary lines never use a slot."""
        lines = []
        for name, quote in one_listing_each(quotes, venues).items():
            size = usd_cap(quote, fx_to_usd)
            if name != own and quote["symbol"] != ticker and size and (not cap or cap / 25 <= size <= cap * 25):
                lines.append((abs(math.log(size / cap)) if cap else -size, quote["symbol"], size))
        lines.sort()
        found = []
        with ThreadPoolExecutor(max_workers=2) as executor:
            for start in range(0, min(len(lines), limit * 2), 8):
                batch = lines[start:start + 8]
                list(executor.map(fetch, [symbol for _, symbol, _ in batch]))
                found += [(symbol, size) for _, symbol, size in batch if primary(symbol)]
                if len(found) >= limit:
                    break
        return found[:limit]

    def pool(candidates):
        rows, seen = [], {own}
        for symbol, size in candidates:
            profile = profiles[symbol]
            earnings = number(profile.get("forwardPE"))
            if (identity(profile) in seen or business_kind(profile) != kind
                    or not earnings or not 0 < earnings <= 100 or not eligible(profile)):
                continue
            seen.add(identity(profile))
            rows.append((symbol, profile, size))
        return _score(info, cap, kind, countries, rows)

    candidates, picks, factor, filler = [], [], 5, False
    if names:
        at_home = local("industry", names)
        quotes = us("industry", names, cap / 5, cap * 5) if cap else us("industry", names)
        if cap and len(one_listing_each(quotes)) < 8:
            quotes = us("industry", names, cap / 25, cap * 25)
        # Fill the shortlist from each market separately, so one cannot crowd out the other.
        candidates = gather(at_home, 16) + gather(quotes, 24)
        if industry in PLATFORMS and (cap or 0) > PLATFORM_FLOOR:
            candidates += gather(us("industry", [industries[k] for k in sorted(PLATFORMS) if k in industries],
                                    PLATFORM_FLOOR), 12)
        if cap:
            picks, factor = climb(pool(candidates))
    if cap and len(picks) < MINIMUM and sector:
        candidates += gather(local("sector", [sector]), 12) + gather(us("sector", [sector], cap / 5, cap * 5), 16)
        chosen = {r["symbol"] for r in picks}
        extra = [r for r in pool(candidates) if r["business"] == SECTOR and _within(r, 5) and r["symbol"] not in chosen]
        filler = bool(extra)
        picks += extra[:ENOUGH - len(picks)]
    if len(picks) >= MINIMUM:
        return dict(symbols=[r["symbol"] for r in picks], reason=describe(ticker, picks, factor, filler),
                    confidence="low" if filler or factor == 25 else "normal")
    if failed:
        # Some candidates never loaded, so "no peers" would be a guess.
        raise PeerFetchError(f"{len(failed)} candidate profiles failed")
    if not cap and ticker not in CURATED_PEERS:
        return dict(symbols=[], confidence="none",
                    reason=f"Yahoo reports no market cap for {ticker}, so peers of similar size cannot be chosen.")
    if ticker in CURATED_PEERS:
        symbols, reason = CURATED_PEERS[ticker]
        return dict(symbols=list(symbols), reason=reason, confidence="curated")
    if picks:
        return dict(symbols=[picks[0]["symbol"]], confidence="low",
                    reason=f"Only one comparable company passed the size, business and data checks for {ticker}. Low confidence.")
    return dict(symbols=[], confidence="none",
                reason=f"No listed company passed the size, business and data checks for {ticker}.")
