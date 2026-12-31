"""Plain-English wording for the default Executive Thesis. No figures, no network access, no ticker names."""
import re

from dcf_model import ESTIMATES_FAR_APART, is_financial, number

# First match wins. Each sentence says what the business does and how it earns money.
_BUSINESSES = (
    (r"software - infrastructure", "It sells software and cloud services that organizations build into their daily work, which tends to keep customers coming back."),
    (r"software", "It sells software and online services that become part of its customers’ routines, which tends to keep them coming back."),
    (r"consumer electronics", "It sells everyday devices along with the services people use on them, so loyal customers often buy again."),
    (r"semiconductor equipment", "It makes the machines that chipmakers need to build their products, so its orders follow their spending plans."),
    (r"semiconductors", "It supplies computer chips, the building blocks of modern technology, in a market that grows over time but swings between booms and slumps."),
    (r"computer hardware|solar|business equipment|communication equipment|electronic components|electronics|scientific", "It makes the equipment and parts that modern technology runs on, so demand rises and falls with its customers’ budgets."),
    (r"information technology services|consulting", "It helps other organizations run and modernize their technology and operations, work that often comes back year after year."),
    (r"internet content|advertising", "It attracts large audiences and earns much of its money from the businesses that want to reach them."),
    (r"internet retail", "It runs online shopping platforms, where a wide choice and quick delivery keep shoppers returning."),
    (r"entertainment|broadcasting|publishing|gaming & multimedia", "It earns money from content that people watch, read or play, so it needs a steady run of hits."),
    (r"telecom", "It provides the phone and internet connections people pay for every month, which makes income fairly steady."),
    (r"banks", "It earns money by taking deposits, making loans and charging fees for everyday banking."),
    (r"insurance brokers", "It earns fees for helping customers find insurance, without carrying the cost of claims itself."),
    (r"insurance - diversified", "It collects insurance premiums up front and puts that money to work in investments and other businesses, so careful judgment matters most."),
    (r"insurance", "It collects insurance premiums up front, invests that money and pays claims later, so careful judgment of risk matters most."),
    (r"credit services", "It earns money when people and businesses pay by card or borrow, so it does best when spending is healthy."),
    (r"asset management", "It earns fees for looking after other people’s investments, so its income rises and falls with the markets."),
    (r"capital markets|stock exchanges|financial data", "It earns fees when companies and investors trade, raise money or need market information."),
    (r"mortgage finance|reit - mortgage", "It earns money from home and property loans, so interest rates shape its results."),
    (r"reit", "It owns property and passes most of the rent it collects on to shareholders."),
    (r"real estate", "It earns money from developing, managing or selling property, so its results follow the property market."),
    (r"biotechnology", "It develops new medicines, where one successful treatment can change its future and one failed trial can set it back."),
    (r"drug manufacturers", "It develops and sells medicines, using today’s successful drugs to pay for the search for new ones."),
    (r"healthcare plans", "It sells health insurance, so it does well when premiums stay ahead of medical bills."),
    (r"medical|diagnostics|health information", "It supplies the products and services that doctors, hospitals and patients depend on in good times and bad."),
    (r"pharmaceutical retailers", "It runs pharmacies, where regular prescriptions bring customers back through the door."),
    (r"auto manufacturers|recreational vehicles", "It designs, builds and sells vehicles, an expensive business where selling enough of them makes all the difference."),
    (r"auto parts|auto & truck", "It earns money from selling and supplying vehicles and parts, so it depends on how much people drive and buy."),
    (r"footwear|apparel|luxury|textile", "It sells clothing, shoes or accessories, where a brand people want is what allows it to charge more."),
    (r"restaurants", "It earns money from restaurants, where a familiar name and good value keep diners coming back."),
    (r"home improvement|specialty retail|department stores", "It runs stores and websites that depend on shoppers feeling comfortable enough to spend."),
    (r"discount stores|grocery|food distribution", "It sells everyday essentials in huge quantities, so shoppers keep coming even when money is tight."),
    (r"travel|lodging|airlines|resorts|gambling|leisure|airports", "It earns money when people travel and enjoy their free time, so it does best when households feel confident."),
    (r"residential construction|furnishings|building", "It serves people and companies that build and improve homes and buildings, so it follows the housing and construction cycle."),
    (r"tobacco|beverages|packaged foods|confectioners|household|personal products", "It sells familiar products that people buy again and again, which helps keep sales steady in weaker times."),
    (r"farm products|agricultural", "It supplies farmers and food producers, so its results move with crop prices and the weather."),
    (r"oil & gas midstream", "It moves and stores oil and gas, earning fees that depend more on volume than on energy prices."),
    (r"oil & gas|coal|uranium", "It supplies energy, so its profits rise and fall with prices it cannot control."),
    (r"gold|silver|copper|aluminum|steel|metals|mining", "It produces metals, so its profits rise and fall with prices it cannot control."),
    (r"chemicals|paper|packaging|lumber", "It makes materials that other industries turn into finished products, so it follows the wider economy."),
    (r"aerospace", "It builds aircraft, engines or defense equipment, often under long contracts that give a clear view of future work."),
    (r"railroads|trucking|freight|marine shipping", "It moves goods for other businesses, so it is busiest when the economy is growing."),
    (r"waste|pollution", "It handles waste, a service communities and businesses need whatever the economy is doing."),
    (r"utilities.*(?:renewable|independent)", "It generates and sells electricity, a business that needs a lot of money up front and pays back slowly."),
    (r"utilities", "It provides essential services such as power, gas or water, so demand is steady while regulators limit what it can charge."),
    (r"conglomerates", "It owns a mix of different businesses, so strength in one can make up for weakness in another."),
    (r"machinery|electrical equipment|engineering|industrial|tools|metal fabrication|security|rental|infrastructure operations",
     "It supplies equipment and services that other businesses need to build and operate, so it does best when they are expanding."),
    (r"business services|staffing|education|personal services", "It provides services that people and organizations pay for regularly, so keeping customers happy is what matters most."),
)
_SECTORS = {
    "Technology": "It sells technology that people and businesses rely on, in a market where staying ahead takes constant investment.",
    "Financial Services": "It earns money from financial services, so trust and careful judgment of risk matter most.",
    "Healthcare": "It works in healthcare, where demand holds up in good times and bad.",
    "Energy": "It supplies energy, so its profits rise and fall with prices it cannot control.",
    "Utilities": "It provides essential services, so demand is steady while regulators limit what it can charge.",
    "Real Estate": "It earns money from property, so its results follow the property market.",
    "Consumer Defensive": "It sells everyday products that people keep buying even when money is tight.",
    "Consumer Cyclical": "It sells things people buy when they feel confident about spending.",
    "Communication Services": "It earns money by connecting people and holding their attention.",
    "Industrials": "It supplies other businesses, so it does best when they are expanding.",
    "Basic Materials": "It produces raw materials, so its profits follow prices it cannot control.",
}

# Completes "The main risk is that ...". Keys are the SWOT threat headings, including every 10-K theme.
RISKS = {
    "AI execution and costs": "its investments in artificial intelligence take longer to pay off than investors hope",
    "Capacity buildout": "it builds more than customers end up needing, or that new sites arrive late",
    "Export restrictions": "new trade limits cut it off from important markets",
    "Tariff exposure": "import taxes raise its costs and customers refuse to pay more",
    "Geopolitical exposure": "political conflict disrupts its sales or production",
    "Customer concentration": "it loses one of the few large customers it depends on",
    "Supply disruptions": "shortages or delays leave it unable to make and sell enough",
    "Data security": "a serious cyberattack interrupts its service and damages customer trust",
    "Competitive pressure": "rivals win over its customers or force it to cut prices",
    "Regulatory changes": "new rules raise its costs or limit what it can sell",
    "Legal and antitrust exposure": "court rulings or regulators force it to pay fines or change how it does business",
    "Patent and IP disputes": "it loses the legal protection that keeps cheaper rivals away",
    "Patent expiry": "cheaper copies take sales from its established products",
    "Drug approval and pricing": "a treatment fails in testing or has to be sold for less than planned",
    "Currency swings": "exchange rates shrink what it earns abroad",
    "Credit losses": "more borrowers fall behind on their loans, which would eat into profits",
    "Interest rate shifts": "a sharp move in interest rates squeezes what it earns",
    "Refinancing pressure": "replacing its debt becomes more expensive and leaves less money for growth",
    "Catastrophe losses": "a run of major disasters leads to unusually large insurance claims",
    "Climate and emissions rules": "tougher climate rules or severe weather raise its costs",
    "Tenant demand": "tenants leave or push for lower rents",
    "Commodity costs": "the materials it relies on become more expensive",
    "Consumer demand": "shoppers cut back and sales slow",
    "Funding needs": "it runs short of cash and has to raise more, leaving today’s shareholders with a smaller slice",
    "Labor and hiring": "worker shortages or disputes raise its costs",
    "Unusual cash flow": "a recent boost to its cash turns out to be temporary",
    "Higher claims": "insurance claims come in higher than it planned for",
    "Funding costs": "it has to pay savers more, leaving less profit on each loan",
    "Regulatory costs": "new financial rules raise its costs",
    "Debt payments": "paying down its large debts leaves too little for new investment",
    "Interest rate sensitivity": "higher interest rates raise its borrowing costs and lower the value of what it owns",
    "Reliance on outside funding": "it spends more than it brings in and depends on lenders or new investors to cover the gap",
    "Multiple compression": "high expectations are already built into the price, so even a small disappointment could hurt the shares",
    "Investment payoff": "its heavy spending on new projects does not bring in enough new business",
    "Currency translation": "it earns money in one currency while its shares trade in another, so exchange rates can move the price",
    "Currency exposure": "currency moves change what overseas investors get back",
    "Chip demand cycles": "customers cut orders quickly when they have too many chips in stock",
    "Commodity price swings": "a drop in the prices it sells at takes profits down with it",
    "Cyclical demand": "customers put off buying when the economy slows",
    "Drug pricing pressure": "governments and insurers push for lower prices",
    "Input cost inflation": "rising costs eat into profits if shoppers refuse to pay more",
    "Competitive margin pressure": "its healthy profits tempt rivals to compete with lower prices",
    "Market sensitivity": "the shares tend to fall harder than most when the market drops",
    "Economic slowdown": "a weaker economy slows sales while many of its costs stay the same",
    "Sharp price swings": "the shares can fall steeply when markets turn nervous",
    "Weak share performance": "investors stay away until results improve",
    "Downside risk": "some professional analysts see the shares falling from here",
    "Insider sales": "company insiders have been selling more shares than they buy",
    "Foreign fund outflows": "overseas funds keep selling their shares",
}


def short_name(name):
    """Everyday company name: drop legal endings, keep everything else."""
    text = re.sub(r"\.{2,}$", ".", " ".join(str(name or "").split()))
    ending = (r"[\s,]+(?:&\s+co|and\s+company|inc|incorporated|corp|corporation|company|co|plc|ltd|limited|holdings?|"
              r"s\.?a|a\.?g|n\.?v|s\.?e|s\.?p\.?a|ab|asa|oyj)\.?$")
    while (shorter := re.sub(ending, "", text, flags=re.I)) != text and shorter:
        text = shorter
    text = re.sub(r"^The\s+", "", text)
    return text if text and text != "Unknown" else "this company"


def business_sentence(data):
    industry = str(data.get("industry") or data.get("industryKey") or "").lower().replace("—", " - ")
    if industry:
        for pattern, sentence in _BUSINESSES:
            if re.search(pattern, industry):
                return sentence
    return _SECTORS.get(data.get("sector"), "")


def _results(data, metrics, financial, held):
    """How sales and profit are going, and what that means for an owner."""
    growth, margin = number(metrics.get("Rev Growth YoY (%)")), number(metrics.get("current_net_margin"))
    if margin is None:
        margin = number(metrics.get("Net Margin (%)"))
    returns = number(metrics.get("ROE (%)"))
    plain = held or "reit" in str(data.get("industry") or "").lower()
    noun, verb = ("Income", "is") if financial or plain else ("Sales", "are")
    fcf = number(metrics.get("current_fcf"))
    overspending = not financial and not held and fcf is not None and fcf < 0
    sales = ("" if growth is None else f"{noun} {verb} growing quickly" if growth >= 15 else
             f"{noun} {verb} growing at a healthy pace" if growth >= 5 else f"{noun} {verb} growing slowly" if growth >= .5 else
             f"{noun} {verb} roughly flat" if growth > -.5 else f"{noun} {verb} slipping" if growth > -10 else
             f"{noun} {verb} falling sharply")
    growing = growth is not None and growth >= .5
    if margin is not None and margin < 0:
        profit, good = "it is not making a profit", False
    elif financial and returns is not None:
        profit, good = (("it earns strong returns on shareholders’ money", True) if returns >= 15 else
                        ("it earns solid returns on shareholders’ money", True) if returns >= 10 else
                        ("its returns on shareholders’ money are modest", False))
    elif margin is not None:
        profit, good = (("it keeps an unusually large share of each sale as profit", True) if margin >= 20 and not financial and not plain else
                        ("it is comfortably profitable", True) if margin >= 10 else
                        ("it makes a modest profit on what it sells", True) if margin >= 4 else
                        ("it keeps very little of each sale as profit", False))
    else:
        profit, good = "", None
    if not sales and not profit:
        return ""
    if good is None or overspending:
        meaning = ""
    elif not good:
        meaning = "so it has less room for mistakes"
    elif margin is not None and margin < 10 and not financial:
        meaning = "which leaves a reasonable cushion but not a large one"
    elif margin is not None and margin >= 20 and growing and not financial and not plain:
        meaning = "a sign that customers value what it offers"
    else:
        meaning = "which gives it room to invest and to ride out a bad year"
    joiner = " and " if good is None or growing == good else ", but "
    text = joiner.join(filter(None, (sales, profit)))
    text = text[:1].upper() + text[1:] + (f", {meaning}" if meaning else "") + "."
    annual, current = number(metrics.get("Net Margin (%)")), number(metrics.get("current_net_income"))
    if metrics.get("profit_period") == "TTM" and annual is not None and current is not None and annual * current < 0:
        text += " It has recently returned to profit." if current > 0 else " It was profitable last year but has since slipped to a loss."
    if overspending:
        text += " It is " + ("also " if not good else "") + "spending more cash than it brings in, which leaves less to fall back on."
    return text


_QUALITY = {"A": "a strong business", "B": "a solid business", "C": "a business with mixed results",
            "D": "a business with weak results", "F": "a business with weak results"}


def write_thesis(data, *, stance, conviction, verdict, quality, risk_level, outlier, loss, threats, held=False, mismatch=False, split=False, upside=None):
    """One paragraph: the view and why, the business, how it is doing, the main risk and the takeaway."""
    metrics, valuation = data.get("canonical_metrics") or {}, data.get("headline") or {}
    financial = is_financial(data.get("sector"), data.get("industry"))
    name = short_name(data.get("name") or (data.get("info") or {}).get("longName") or data.get("ticker"))
    kind = "a business that is still losing money" if loss else _QUALITY.get(quality, "a business")
    good = not loss and quality in ("A", "B")
    unknown = verdict == "UNAVAILABLE"
    if unknown:
        reason = ("live company details are temporarily unavailable" if data.get("quote_unavailable") else
                  "some of the figures we need are missing")
        opening = f"We rate {name} a HOLD for now, because {reason} and we cannot yet say whether the shares are cheap or expensive."
        takeaway = ("the business looks sound, but wait for a clear view of the price before deciding." if good else
                    "wait for a fuller picture before deciding.")
    elif mismatch:
        opening = f"We rate {name} a HOLD for now, because its latest price does not line up with its past prices, which can happen after a share split or spin-off."
        takeaway = "wait for the price records to settle before deciding."
    elif outlier:
        opening = f"We rate {name} a HOLD for now, because its recent figures look unusual and we cannot put a dependable value on the shares."
        takeaway = "wait for another set of results to show what is normal before acting on the price."
    elif split:
        opening = f"We rate {name} a HOLD for now, because our ways of valuing the shares give very different answers."
        takeaway = "treat our fair value as a rough guide, and wait for the estimates to come closer together before acting on the price."
    elif stance == "BUY":
        opening = (f"We rate {name} a BUY because it is {kind}, and its shares are trading at a discount to what we think they are worth."
                   if good else f"We rate {name} a BUY because its shares are trading at a discount to what we think they are worth, "
                                "even though its recent results are not the strongest.")
        takeaway = ("the price looks attractive, but the evidence is mixed, so patience matters." if conviction == "Low conviction" else
                    "you get a business that is doing well at an attractive price, which offers some protection if things go less smoothly." if good else
                    "the lower price helps make up for uneven results, as long as the business keeps moving in the right direction.")
    elif stance == "SELL" and verdict == "CAUTION":
        opening = f"We rate {name} a SELL because its shares cost noticeably more than we think {'this good business is' if good else 'the business is'} worth."
        takeaway = ("this is a good company at the wrong price, and a cheaper entry point would change our view." if good else
                    "the price asks you to pay for improvements that have not happened yet.")
    elif stance == "SELL":
        opening = f"We rate {name} a SELL because it is {kind}, and the price does not make up for that."
        takeaway = "there are not enough signs of a turnaround to justify owning the shares today."
    elif verdict == "CAUTION":
        opening = f"We rate {name} a HOLD because it is {kind}, but its shares already look expensive."
        takeaway = ("a company worth keeping if you own it, but new buyers may do better waiting for a lower price." if good else
                    "there is no rush to buy while the price is this full.")
    elif verdict == "ATTRACTIVE":
        opening = f"We rate {name} a HOLD because its shares look cheap, but {'the company is still losing money' if loss else 'the business still has something to prove'}."
        takeaway = "the low price is tempting, but wait for signs that results are improving."
    else:
        opening = f"We rate {name} a HOLD because it is {kind} and its shares look fairly priced."
        takeaway = ("a good company to own, but not a bargain today, so new buyers can afford to wait for a better price." if good else
                    "the price is reasonable, but better results are needed before the shares become exciting.")
    sentences = [opening, business_sentence(data), _results(data, metrics, financial, held)]
    if threats:
        lead, detail = threats[0]
        risk = RISKS.get(lead)
        filed = ", which the company itself stresses in its annual report," if str(detail).startswith("The 10-K") else ""
        if risk:
            sentences.append(f"The main risk{filed} is that {risk}.")
    fair, high = number(valuation.get("fair")), number(data.get("fifty_two_week_high"))
    unsettled = unknown or outlier or split  # The opening already explains the doubt.
    if not unsettled and upside is not None and upside > 100:
        sentences.append("Our estimate is more than double today’s price. Gaps that large are rarely certain, so treat it as a rough guide.")
    elif not unsettled and valuation.get("agreement_level") == ESTIMATES_FAR_APART:
        sentences.append("Estimates of its worth vary widely, so treat this as a guide, not a precise call.")
    elif not unsettled and fair and high and fair > high and verdict == "ATTRACTIVE":
        sentences.append("Our estimate is higher than the shares have traded in the past year, so getting there may take time and steady results.")
    elif risk_level == "High":
        sentences.append("Expect a bumpy ride, because the shares move more than most.")
    if data.get("quote_source") == "finnhub":
        sentences.append("This view relies on backup quote data, so we cap our conviction at Low.")
    sentences.append(f"Bottom line: {takeaway}")
    return " ".join(filter(None, sentences))
