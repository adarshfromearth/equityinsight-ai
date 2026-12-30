"""PDF presentation adapter for the same immutable executive snapshot."""
from datetime import datetime
from io import BytesIO
from math import ceil, floor, log10
from statistics import median
from textwrap import shorten
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo

import re

import pandas as pd

from display_text import signed_percent, reit_note

from data_fetcher import fund_label, FUND_NOTICE
from scorecard import fair_value_rule, price_returns, factor_columns, LABELS, NOTE, scorecard
from analyzer import (blend_lines, classify_valuation, peer_is_winner, report_text, starter_price, format_peer_ratio, sales_margin, fiscal,
                      fmt_signed_currency, number, held_share)
from dcf_model import fmt_currency, trend_amounts, peer_values
from fii_tracker import clean_institution_name, holder_action

# Paper version of the dashboard palette: charcoal ink, neutral hairlines, darker tones for text on white.
INK, MUTED, LINE, RULE, WHITE = "19191B", "5C5C62", "DCDCE0", "47474B", "FFFFFF"
STEEL, POSITIVE, NEGATIVE = "66707E", "0B7A53", "B4232F"
GOLD, GOLD_ON_WHITE = "E5B966", "8A6414"  # Logo and fair value only.
CARD_TEXT, CARD_MUTED = "EDEDED", "A1A1A6"
LEFT, WIDTH, TOP, BOTTOM = 38, 536, 98, 738
PEER_LABELS = {"Rev Growth YoY (%)": "Rev growth", "Operating Margin (%)": "Op. margin",
               "Net Margin (%)": "Net margin", "Trailing P/E": "P/E", "ROE (%)": "ROE",
               "Debt / Equity": "Debt/equity"}


def _price_ticks(low, high):
    """Choose round grid lines around the padded price bounds."""
    interval = (high - low) / 5
    scale = 10 ** floor(log10(interval))
    step = min((n * scale for n in (1, 2, 2.5, 5, 10)), key=lambda v: abs(v - interval))
    decimals = max(0, -floor(log10(step))) + int(step == 2.5 * scale and scale <= 1)
    ticks = range(floor(low / step), ceil(high / step) + 1)
    return [(i * step, f"{i * step:,.{decimals}f}") for i in ticks]


def _as_of(data):
    quote = pd.to_datetime(data.get("regularMarketTime"), unit="s", errors="coerce", utc=True)
    if pd.notna(quote):
        return quote.strftime("%d %b %Y")
    history = (data.get("price_action") or {}).get("history")
    if isinstance(history, pd.DataFrame) and isinstance(history.index, pd.DatetimeIndex):
        latest = history.index.max()
        if pd.notna(latest):
            return latest.strftime("%d %b %Y")
    fetched = pd.to_datetime(data.get("fetched_at"), errors="coerce", utc=True)
    return fetched.strftime("%d %b %Y") if pd.notna(fetched) else "N/A"


def pdf(b):
    from branding import LOGO_PNG
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.colors import HexColor
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph
    from PIL import Image
    out = BytesIO()
    c = Canvas(out, pagesize=(612, 792))
    d = b["data"]
    fund = fund_label(d)
    company = str(d["name"]).strip()
    if company.endswith(".."):
        company = company.rstrip(".")
    title = f'{company} ({d["ticker"]}) · EquityInsight AI Report'
    c.setTitle(report_text(title))

    def color(code):
        return HexColor("#" + code)

    measuring = False

    def box(x, y, width, height, fill):
        if measuring:
            return
        c.setFillColor(color(fill))
        c.rect(x, 792-y-height, width, height, stroke=0, fill=1)

    def rule(y, x=LEFT, width=WIDTH, ink=LINE, weight=.6):
        if measuring:
            return
        c.setStrokeColor(color(ink))
        c.setLineWidth(weight)
        c.line(x, 792-y, x+width, 792-y)

    def text(x, y, w, h, value, size=10, bold=False, ink=INK, center=False, right=False, lead=None, exact=False):
        """Fit wrapped text inside its reserved area, draw it, and return its bottom edge."""
        content = escape(value if exact else report_text(value))
        # Strip provider whitespace, then draw standalone prices as one PDF text run.
        content = re.sub(r"([$£€¥₹₩])\s+(?=\d)", r"\1", content)
        if re.fullmatch(r"[+−-]?(?:[A-Z]{0,2}[$£€¥₹₩]|[A-Za-z]{3} +)[\d,.]+[KMBT]?", content):
            font = "Helvetica-Bold" if bold else "Helvetica"
            size = min(size, w / c.stringWidth(content, font, 1), h / 1.24)
            if measuring:
                return y + size*1.24
            c.setFont(font, size)
            c.setFillColor(color(ink))
            offset = w if right else w / 2 if center else 0
            draw = c.drawRightString if right else c.drawCentredString if center else c.drawString
            draw(x + offset, 792-y-size, content)
            return y + size*1.24
        if re.search(r"[$£€¥₹₩]", content):
            # Even embedded prices must fit the available line width.
            font = "Helvetica-Bold" if bold else "Helvetica"
            for amount in re.findall(r"[-+]?(?:[A-Z]{0,2}[$£€¥₹₩])[\d,.]+[KMBT]?", content):
                size = min(size, w / c.stringWidth(amount, font, 1))
            content = re.sub(r"[-+]?[A-Z]{0,2}[$£€¥₹₩][\d,.]+[KMBT]?", r"<nobr>\g<0></nobr>", content)
        if lead:
            content = f"<b>{escape(lead)}</b> — {content}"
        while True:
            style = ParagraphStyle("brief", fontName="Helvetica-Bold" if bold else "Helvetica",
                                   fontSize=size, leading=size*1.24, textColor=color(ink),
                                   alignment=2 if right else 1 if center else 0)
            p = Paragraph(content, style)
            _, height = p.wrap(w, h)
            if height <= h:
                break
            size *= .94
        if not measuring:
            p.drawOn(c, x, 792-y-height)
        return y + height

    def heading(y, value):
        return text(LEFT, y, WIDTH, 18, value, 13, True) + 6

    def note(y, value, ink=MUTED):
        return text(LEFT, y, WIDTH, 24, value, 8, ink=ink)

    def facts(y, fields, x=LEFT, width=WIDTH, size=11):
        """Draw a row of labelled figures in equal columns."""
        column = width / len(fields)
        bottom = y
        for i, (label, value) in enumerate(fields):
            left = x + column*i
            text(left, y, column-12, 11, label, 8, ink=MUTED)
            bottom = max(bottom, text(left, y+12, column-12, size*1.3, value, size, True))
        return bottom

    def flow(sections, sizes=(10, 9.5, 9, 8.5, 8, 7.5), roomy=0):
        """Give sections their natural height and share the page's spare space between them."""
        nonlocal measuring, body
        for body in sizes:
            measuring = True
            heights = [draw(0) for draw in sections]
            measuring = False
            gap = (BOTTOM - TOP - sum(heights)) / max(1, len(sections)-1)
            if gap >= (roomy if body > 10 else 14):
                break
        y = TOP
        for draw, height in zip(sections, heights):
            draw(y)
            y += height + min(48, gap)

    body = 10
    # Gold on white needs a darker shade than the dashboard's gold on charcoal.
    with Image.open(BytesIO(LOGO_PNG)) as source:
        mark = Image.new("RGBA", source.size, "#" + GOLD_ON_WHITE)
        mark.putalpha(source.convert("RGBA").getchannel("A"))
    logo = ImageReader(mark)

    generated = datetime.now(ZoneInfo("America/New_York")).strftime("%d %b %Y  %H:%M %Z")

    sources = {"finnhub": "Yahoo Finance · Finnhub", "snapshot": f"Yahoo snapshot {d.get('quote_snapshot_date')}"}.get(
        d.get("quote_source"), "Yahoo Finance")

    def banner(page, total):
        rule(23, ink=INK, weight=1)
        c.drawImage(logo, 38, 792-61, 26, 23, preserveAspectRatio=True, mask="auto")
        text(69, 43, 106, 16, "EquityInsight AI", 12, True)
        box(178, 34, .6, 36, LINE)
        text(189, 31, 385, 15, title, 11, True)
        text(189, 47, 218, 12, fund or f'{d.get("exchange") or "N/A"}  ·  {d.get("sector") or "N/A"}', 8.5, ink=MUTED)
        text(189, 60, 218, 12, (d.get("exchange") or d["ticker"]) if fund else d.get("industry"), 8.5, ink=MUTED)
        text(409, 47, 165, 12, "Generated " + generated, 8.5, ink=MUTED, right=True)
        text(409, 60, 165, 12, "Data as of " + _as_of(d), 8.5, True, right=True)
        rule(80)
        rule(748)
        text(38, 757, 160, 13, f"Sources: {sources} · SEC EDGAR", 8, ink=MUTED)
        text(193, 757, 226, 13, "For informational purposes only — not investment advice", 8, ink=MUTED, center=True)
        text(484, 757, 90, 13, f"Page {page} of {total}", 8, True, right=True)

    rule_marks = fair_value_rule(d)
    # The rule deepens the page 1 panel. Everything below moves down and the price chart absorbs it.
    card = scorecard(d)
    lift = 12 if card["stance_label"] else 0
    drop = (36 if rule_marks else 0) + lift

    def value_rule(y):
        def mark(key, x, y):
            c.setFillColor(color(GOLD if key == "fair" else CARD_TEXT))
            if key == "price":
                c.rect(x-1.1, 792-y-5, 2.2, 10, stroke=0, fill=1)
                return
            path = c.beginPath()
            path.moveTo(x, 792-y+4)
            for dx, dy in ((4, 0), (0, -4), (-4, 0)):
                path.lineTo(x+dx, 792-y+dy)
            path.close()
            c.drawPath(path, stroke=0, fill=1)

        box(50, y, 512, .6, RULE)
        x = 50
        for key, label in (("price", "Today's price"), ("fair", "Estimated fair value")):
            item = rule_marks[key]
            label += " not available" if item is None else f" ({item['note']})" if item["note"] else ""
            if item:
                mark(key, x+4, y+11)
                x += 13
            text(x, y+6, 240, 11, label, 8, ink=CARD_MUTED)
            x += c.stringWidth(label, "Helvetica", 8) + 18
        left, right, line = 130, 482, y+25
        text(50, line-5, 66, 11, starter_price(rule_marks["low"], currency), 8, ink=CARD_TEXT)
        text(496, line-5, 66, 11, starter_price(rule_marks["high"], currency), 8, ink=CARD_TEXT, right=True)
        box(left, line-.6, right-left, 1.2, CARD_MUTED)
        for edge in (left, right):
            box(edge-.3, line-3, .6, 6, CARD_MUTED)
        for key in ("price", "fair"):
            if item := rule_marks[key]:
                mark(key, left + (right-left)*item["position"] + 8*item["side"], line)

    def summary():
        # The charcoal panel mirrors the dashboard scorecard.
        box(LEFT, 92, WIDTH, 112+drop, INK)
        text(50, 102, 140, 14, "EXECUTIVE SUMMARY", 8.5, True, CARD_MUTED)
        grade, risk = card["composite"], card["risk"]
        text(235, 101, 195, 15, f"Composite    {grade}  {LABELS.get(grade, '')}", 10, True, CARD_TEXT, right=True)
        text(440, 102, 122, 14, f"Price risk    {risk}", 9, True, {"Low": "34D399", "High": "F87171"}.get(risk, CARD_TEXT), right=True)
        badge = classify_valuation(b["valuation"]["upside"])
        for i, (label, display) in enumerate(card["quote"].items()):
            x = 50 + 132*i
            text(x, 121, 118, 12, label, 8, ink=CARD_MUTED)
            ink = CARD_TEXT
            if display == "N/A":
                ink = CARD_MUTED
            elif label == "Estimated Fair Value":
                ink = GOLD
            elif label in ("Fair Value Upside", "Verdict"):
                ink = badge["color"][1:]
            text(x, 133, 118, 21, display, 14, True, ink)
        if card["stance_label"]:
            text(50, 151, 512, 11, card["stance_label"], 8.5, ink=CARD_TEXT, right=True)
        box(50, 162+lift, 512, .6, RULE)
        beta = number(d.get("beta"))
        cap = fmt_currency(d.get("market_cap"), "$" if d.get("currency") == "USD" else (d.get("currency") or "") + " ", compact=True)
        bounds = [number(d.get("fifty_two_week_" + key)) for key in ("low", "high")]
        span = " – ".join(starter_price(v, d.get("currency")) for v in bounds) if None not in bounds else "N/A"
        for x, label, value in [(50, "Market Cap", cap), (182, "Beta · price risk uses " + ("volatility" if "volatility" in card["risk_basis"] else "price range") if card["risk_basis"] else "Beta", f"{beta:.2f}" if beta is not None else "N/A"),
                                (314, "52W Range", span)]:
            text(x, 169+lift, 120, 11, label, 8, ink=CARD_MUTED)
            text(x, 181+lift, 248 if x == 314 else 120, 16, value, 11, True, CARD_TEXT)
        if rule_marks:
            value_rule(202+lift)
        width = WIDTH / 5
        for i, (name, grade) in enumerate(factor_columns(card)):
            x = LEFT + i*width
            label = LABELS.get(grade, "")
            tone = {"Positive": POSITIVE, "Weak": NEGATIVE}.get(label, INK if label else MUTED)
            text(x, 212+drop, width-8, 12, name, 8, ink=MUTED)
            text(x, 224+drop, width-8, 15, f"{grade}  {label}", 10.5, True, tone)
            if i:
                box(x-10, 213+drop, .6, 24, LINE)
        rule(245+drop)
        text(LEFT, 251+drop, WIDTH, 12, NOTE, 8, ink=MUTED)
        if fund:
            text(LEFT, 263+drop, WIDTH, 14, "Only momentum and stability apply to funds. No composite grade is assigned.", 8.5, True)
            market_snapshot()
            return
        weights, inputs = blend_lines(b["valuation"], d.get("currency"))
        text(LEFT, 263+drop, WIDTH, 12, weights, 8.5, True, exact=True)
        text(LEFT, 275+drop, WIDTH, 12, inputs, 8.5, True, exact=True)
        notes = b["valuation"]["weight_notes"]
        if notes:
            more = "  (more on page 3)" if len(notes) > 1 else ""
            text(LEFT, 287+drop, WIDTH, 12, notes[0] + more, 8, ink=MUTED)
        market_snapshot()

    calendar = d.get("earnings_calendar") or {}
    currency = d.get("currency")

    def figure(right, y, value, size=9, bold=False, ink=INK, mixed=False):
        """Right-align one figure. Mixed columns reserve the width of % so decimal points line up."""
        value = report_text(value)
        if mixed and value.endswith("x"):
            font = "Helvetica-Bold" if bold else "Helvetica"
            right -= c.stringWidth("%", font, size) - c.stringWidth("x", font, size)
        text(right-120, y, 120, 13, value, size, bold, ink, right=True)

    def table(top, headings, rows, widths, height=18, left=LEFT, strong=1, marks=()):
        """Hairline table: labels flush left, figures flush right. Return the bottom edge."""
        total = sum(widths)
        for i, row in enumerate([headings, *rows]):
            y = top + i*height
            x = left
            for j, (value, w) in enumerate(zip(row, widths)):
                bold = not i or j == strong or (i-1, j) in marks
                ink = POSITIVE if (i-1, j) in marks else INK if i else MUTED
                if j:
                    size = 9 if i else 8.5
                    mixed = i and any(str(line[j]).endswith("%") for line in rows)
                    if len(value) > 24 or c.stringWidth(value, "Helvetica-Bold", size) > w-6:
                        text(x+6, y+(height-12)/2, w-6, 13, value, size, bold, ink, right=True)
                    else:
                        figure(x+w, y+(height-11)/2, value, size, bold, ink, mixed)
                else:
                    text(x, y+(height-11)/2, w-6, 13, value, 9 if i else 8.5, bold, ink)
                x += w
            rule(y+height, left, total, LINE if i else RULE)
        return top + (len(rows)+1)*height

    def market_snapshot():
        action = d["price_action"]
        history = action["history"]
        peers = b["peers"][0][1:]
        metrics = b["canonical_metrics"]
        rows = []
        for label, key in [("Revenue growth YoY", "Rev Growth YoY (%)"), ("Net margin", "Net Margin (%)"),
                           ("Return on equity", "ROE (%)"), ("Trailing P/E", "Trailing P/E"),
                           ("Forward P/E", "Forward P/E")]:
            values = (peer_values(peers, key) if "P/E" in key
                      else [v for row in peers if (v := number(row.get(key))) is not None])
            rows.append((label, format_peer_ratio(metrics.get(key), key),
                         format_peer_ratio(median(values) if values else None, key)))

        heading(303+drop, "Key metrics")
        if fund:
            table(323+drop, ["Fund snapshot", d["ticker"]], fund_rows(), [156, 100])
        else:
            table(323+drop, ["Fundamentals", d["ticker"], "Peer median"], rows, [118, 66, 72])
        spy = action.get("spy_close")
        def performance(series):
            return [signed_percent(v) if v is not None else "N/A" for v in price_returns(series)]

        returns = zip(("1 month", "6 months", "1 year", "vs. 200D MA", "vs. 1Y high"),
                      performance(history.get("Close")), performance(spy))
        table(323+drop, ["Price", d["ticker"], "S&P 500*"], list(returns), [118, 66, 72], left=318)
        text(LEFT, 437+drop, WIDTH, 14, "* SPY tracks the S&P 500. Returns use adjusted closes." + ("" if fund else " Peer medians exclude missing values and P/E at or below 0 or above 100×."), 8, ink=MUTED)
        heading(470+drop, "Price & volume  ·  1 year")
        price_chart(history)

    def price_chart(history):
        if "Close" not in history or not isinstance(history.index, pd.DatetimeIndex):
            text(38, 560, 536, 20, "Price history unavailable", 11, ink=MUTED, center=True)
            return
        frame = history.sort_index().apply(pd.to_numeric, errors="coerce")
        frame = frame.loc[frame["Close"] > 0]
        if not frame.empty:
            frame = frame.loc[frame.index[-1] - pd.DateOffset(years=1):]
        if len(frame) < 2:
            text(38, 560, 536, 20, "Insufficient price history", 11, ink=MUTED, center=True)
            return
        closes = frame["Close"]
        average = frame.get("SMA 200", pd.Series(index=frame.index, dtype=float))
        volume = frame.get("Volume", pd.Series(index=frame.index, dtype=float))
        peak = number(volume.max())
        values = pd.concat([closes, average]).dropna()
        lo, hi = values.min(), values.max()
        pad = max((hi-lo)*.08, hi*.01)
        ticks = _price_ticks(max(0, lo-pad), hi+pad)
        lo, hi = ticks[0][0], ticks[-1][0]
        left, right = 86, 572
        step = (right-left)/(len(frame)-1)

        def y(value):
            return 792-650 + (146-drop)*(value-lo)/(hi-lo)

        prefix = "$" if currency == "USD" else ""
        for v, label in ticks:
            rule(792-y(v), left, right-left, weight=.45)
            text(38, 792-y(v)-5, 41, 11, prefix + label, 8, ink=MUTED, right=True)

        for series, ink, stroke, dash in ((average, STEEL, 1.1, (4, 3)), (closes, INK, 1.2, ())):
            c.setStrokeColor(color(ink))
            c.setLineWidth(stroke)
            c.setDash(*dash)
            path = c.beginPath()
            start = True
            for i, v in enumerate(series):
                if pd.isna(v):
                    start = True
                    continue
                (path.moveTo if start else path.lineTo)(left+i*step, y(v))
                start = False
            c.drawPath(path)
        c.setDash()

        events = set(calendar.get("reported_dates") or [])
        surprises = calendar.get("surprises") or {}
        marked = False
        for i, (stamp, close) in enumerate(closes.items()):
            x = left+i*step
            if stamp.date().isoformat() in events:
                marked = True
                outcome = surprises.get(stamp.date().isoformat())
                c.setFillColor(color({1: POSITIVE, -1: NEGATIVE}.get(outcome, INK)))
                c.setStrokeColor(color(WHITE))
                c.setLineWidth(.8)
                c.circle(x, y(close), 4.5, stroke=1, fill=1)
                text(x-4, 792-y(close)-3.4, 8, 8, "E", 5.5, True, WHITE, True)
            v = number(volume.iloc[i])
            if peak and peak > 0 and v and v > 0:
                height = 47*v/peak
                w = min(4, step*.78)
                box(x-w/2, 710-height, w, height, "A9AEB6")
        rule(710, left, right-left)
        text(38, 668, 41, 12, "Volume", 8, ink=MUTED, right=True)
        text(38, 679, 41, 12, fmt_currency(peak, "", compact=True), 8, ink=MUTED, right=True)
        for j in range(5):
            i = round(j*(len(frame)-1)/4)
            text(min(526, left+i*step-24), 716, 48, 13, frame.index[i].strftime("%b %y"), 8, ink=MUTED, center=True)
        # Legend, right to left.
        entries = [(f"Adj. close ({currency or 'N/A'})", INK, ()),
                   ("200-day MA" if average.notna().any() else "200-day MA N/A", STEEL, (4, 3))]
        if not fund:
            entries.append(("E  Earnings release" if marked else "Earnings dates N/A", None, ()))
        x = LEFT + WIDTH
        for label, ink, dash in reversed(entries):
            w = c.stringWidth(label, "Helvetica", 8.5) + 2
            text(x-w, 475+drop, w, 13, label, 8.5, right=True)
            x -= w + 4
            if ink:
                c.setDash(*dash)
                rule(481+drop, x-16, 16, ink, 1.2)
                c.setDash()
                x -= 16
            x -= 16

    def results(y):
        y = heading(y, "Revenue & EPS trajectory")
        years = list(reversed(d["financials"][:4]))
        revenues = trend_amounts(row.get("revenue") for row in years)
        eps = []
        estimated = False
        for row in years:
            income, shares = number(row.get("net_income")), number(row.get("diluted_shares"))
            value = number(row.get("diluted_eps"))
            if value is None and income is not None and shares and shares > 0:
                value = income / shares
                estimated = True
            eps.append(fmt_currency(value, "") + ("*" if value is not None and number(row.get("diluted_eps")) is None else ""))
        unit = d.get("financial_currency") or currency or "N/A"
        if years:
            y = table(y, [f"Annual results ({unit})", *map(fiscal, years)],
                      [["Revenue", *revenues], ["Diluted EPS", *eps]], [152]+[384/len(years)]*len(years), strong=None)
        else:
            y = text(LEFT, y, WIDTH, 16, "Annual results unavailable", 9, ink=MUTED)
        basis = "* Estimated from net income and diluted shares." if estimated else "EPS is reported per diluted share."
        return note(y+5, basis + " B = billion, M = million.")

    def consensus(y):
        y = heading(y, "Analyst consensus & forecast range")
        targets = d["analyst_targets"]
        amounts = [number(targets.get(k)) for k in ("low", "mean", "median", "high")]
        price = number(d.get("price"))
        changes = [signed_percent(100 * (v/price-1)) if v is not None and price and price > 0 else "N/A" for v in amounts]
        y = table(y, ["Analyst targets", "Low", "Mean", "Median", "High"],
                  [["Price target", *[starter_price(v, currency) for v in amounts]], ["vs. current price", *changes]],
                  [152, 96, 96, 96, 96], strong=None)
        estimate = d.get("forward_eps") if d.get("eps_basis") == "Forward EPS" else None
        rating = str(d.get("recommendation") or "N/A").replace("_", " ").title()
        return facts(y+7, [("Consensus", rating), ("Analysts", str(targets.get("count") or "N/A")),
                           ("Forward EPS", starter_price(estimate, currency))], size=10)

    def ratios(y):
        row = next(iter(d["financials"]), {})
        y = heading(y, "Core ratios & % of revenue breakdown  ·  " + fiscal(row))
        breakdown = [(label, sales_margin(row, number(row.get(key)))) for label, key in [
            ("Cost of revenue", "cost_of_revenue"), ("Research and development", "rd"),
            ("Other operating costs" if row.get("sga_is_residual") else "Selling and administration", "sga_expense"),
            ("Other, tax and interest", "other_tax_interest"), ("Net margin", "net_income")]]
        breakdown[-1] = ("Net margin", b["canonical_metrics"].get("Net Margin (%)"))
        for i, pairs in enumerate((b["core"], breakdown)):
            x = LEFT + 280*i
            rule(y, x, 256, RULE)
            for j, (label, v) in enumerate(pairs):
                top = y + j*17
                text(x, top+3, 180, 13, label, 9)
                figure(x+256, top+3, format_peer_ratio(v, label), 9, True, mixed=True)
                rule(top+17, x, 256)
        y = note(y + 5*17 + 5, "Annual margins · Trailing ROE · Forward P/E uses expected earnings · N/A means unavailable or inapplicable.")
        return note(y, "ROE and Debt / Equity show N/A when book equity is negative, zero or unavailable.")

    def peer_table(y):
        y = heading(y, "Peer comparison")
        rows, keys, best = b["peers"]
        lines = [[peer.get("Ticker", "N/A"), *(format_peer_ratio(peer.get(key), key) for key in keys)] for peer in rows]
        marks = {(i, j) for i in range(len(rows)) for j, key in enumerate(keys, 1) if peer_is_winner(rows, best, key, i)}
        first = 74 if keys else WIDTH
        y = table(y, ["Ticker", *(PEER_LABELS.get(key, key) for key in keys)], lines,
                  [first] + [(WIDTH-first)/max(1, len(keys))]*len(keys), strong=None, marks=marks)
        y = note(y+5, "Green marks column leaders. Only positive multiples qualify. Growth is quarterly year over year. P/E is trailing."
                 if len(rows) > 1 else "No comparable peer data available.")
        return note(y, line) if (line := reit_note(d)) else y

    def business(y):
        y = heading(y, "Business summary")
        profile = d.get("business_summary") or d.get("business_profile") or "Business summary unavailable."
        return text(LEFT, y, WIDTH, 64, shorten(report_text(profile), 400, placeholder="…"), body)

    def pitch(y):
        y = heading(y, f"Executive thesis  ·  {b['thesis']['stance']}  ·  {b['thesis']['conviction_label']}")
        return text(LEFT, y, WIDTH, 90, b["thesis"]["thesis_text"], body)

    def swot(y):
        # Two independent columns, as on the dashboard, so each group is only as tall as its points.
        y = heading(y, "Key risks & opportunities")
        bottoms = []
        for i, keys in enumerate((("strengths", "opportunities"), ("weaknesses", "threats"))):
            x, top = LEFT + 280*i, y
            tone = NEGATIVE if i else POSITIVE
            for key in keys:
                bullets = b["swot"].get(key) or []
                rule(top, x, 256)
                text(x, top+7, 90, 14, key.title(), body, True, tone)
                if not bullets:
                    top = text(x+90, top+7, 166, 14, "Insufficient evidence", body, ink=MUTED, right=True) + 8
                    continue
                top += 7 + body*1.24 + 4
                for lead, line in bullets:
                    box(x, top+body*.5, 3, 3, tone)
                    top = text(x+10, top, 246, 60, line, body-.5, lead=lead) + 5
                top += 4
            bottoms.append(top)
        y = max(bottoms)
        rule(y)
        y = dividends(y+10) + 10
        rule(y)
        return y

    def dividends(y):
        yield_pct = number(d.get("dividend_yield_pct"))
        return facts(y, [("Annual dividend", starter_price(d.get("dividend_rate"), currency)),
                         ("Dividend yield", f"{yield_pct:z.2f}%" if yield_pct is not None else "N/A"),
                         ("Next earnings (est.)", calendar.get("next") or "N/A")])

    def smart_money(y):
        y = heading(y, "Smart money snapshot")
        held = b["ownership"].get("held")
        funds = ((f"{b['quarter']} foreign funds", b["signal"]) if held is None else
                 ("Institutional ownership", held_share(held) + " of shares"))
        y = facts(y, [("90-day insider activity", fmt_signed_currency(b["net"])), funds,
                      ("Net flow", fmt_signed_currency(b["flow"]))])
        notes = list(b["warnings"])
        if b["holders"]:
            top = b["holders"][0]
            notes.insert(0, f'Largest foreign stake · {clean_institution_name(top.get("name"))} · {holder_action(top)[0]}')
        elif top := (b["ownership"].get("institutions") or b["ownership"].get("funds")):
            saved = b["ownership"].get("saved_at")
            notes.insert(0, f'Largest reported holder · {clean_institution_name(top[0]["Holder"])} · {top[0]["pctHeld"]:.2%}'
                            + (f" · Yahoo snapshot {saved[:10]}" if saved else ""))
        return text(LEFT, y+6, WIDTH, 24, "   ".join(notes), 9) if notes else y

    def filings(y):
        y = heading(y, "SEC filings")
        if not b["citations"]:
            return text(LEFT, y, WIDTH, 25, "No individual SEC filing links available for this snapshot.", 9, ink=MUTED)
        for i, filing in enumerate(b["citations"]):
            x = LEFT + i*179
            label = " ".join(report_text(f'SEC.gov · {filing.get("form", "10-K")} · {filing.get("date", "")}').split())
            size = min(9, 169 / c.stringWidth(label, "Helvetica", 1))
            if not measuring:
                c.setFillColor(color(INK))
                c.setFont("Helvetica", size)
                c.drawString(x, 792-y-9, label)
                c.linkURL(filing["url"], (x, 792-y-14, x+173, 792-y+1), relative=0)
            rule(y+11, x, c.stringWidth(label, "Helvetica", size), STEEL, .5)
        return y + 13

    def methodology(y):
        y = heading(y, "Methodology Note")
        valuation = b["valuation"]
        method = ("Rapid growth and losses reduce the peer weight to match consensus. "
                  if valuation["reduced_comps"] else
                  "Base weights are 40% discounted cash flow (DCF), 40% peer multiples and 20% analyst consensus. ")
        y = text(LEFT, y, WIDTH, 46, method +
                 "We exclude missing or nonpositive values and flagged DCF estimates, then rescale eligible weights to 100%. "
                 "An estimate above 1.75x or below 0.57x its reference is capped at 15%, and above 2.5x or below 0.40x at 5%. "
                 "The reference is the median of the other estimates, plus the price when fewer than three remain. "
                 "A low DCF keeps its weight when heavy CapEx explains it.", 9)
        raw = valuation.get("raw_dcf_fair_value")
        excluded = ([f"DCF excluded at 0% — raw estimate {starter_price(raw, d.get('currency'))}"]
                    if raw is not None and not valuation["components"][0]["value"] else [])
        for line in excluded + valuation["weight_notes"] + valuation["dcf_flags"]:
            y = text(LEFT, y+2, WIDTH, 14, line, 9)
        if valuation["divergence_note"]:
            y = text(LEFT, y+4, WIDTH, 14, valuation["divergence_note"], 9, True)
        return note(y+5, "These quantitative estimates rely on third-party data. Market quotes may be delayed and SEC 13F "
                    "holdings reflect past quarters. Estimates are uncertain and do not guarantee future returns.")

    def financials():
        flow([results, consensus, ratios, peer_table, business])

    def thesis():
        flow([pitch, swot, smart_money, filings, methodology], sizes=(11, 10.5, 10, 9.5, 9, 8.5, 8, 7.5), roomy=28)

    # Each renderer owns a full sheet. The snapshot caps peers at four and citations at three.
    def fund_rows():
        return [("Current price", starter_price(d.get("price"), currency)),
                ("Annual dividend", starter_price(d.get("dividend_rate"), currency)),
                ("Dividend yield", pct(d.get("dividend_yield_pct"))),
                ("50-day average", starter_price(d["price_action"].get("sma50"), currency)),
                ("200-day average", starter_price(d["price_action"].get("sma200"), currency))]

    def pct(value):
        return f"{value:z.2f}%" if number(value) is not None else "N/A"

    def fund_page(title, sections):
        """Label column on the left, figures and copy on the right, one hairline per section."""
        def intro(y):
            y = text(LEFT, y, WIDTH, 22, title, 15, True)
            return text(LEFT, y+3, WIDTH, 14, fund + "  ·  " + d["ticker"], 9, ink=MUTED)

        def section(label, figures, copy):
            def draw(y):
                rule(y)
                text(LEFT, y+16, 150, 32, label, 11, True)
                top = y + 16
                if figures:
                    top = facts(top, figures, 206, 368, 14) + 12
                return text(206, top, 368, 124, copy, 11) if copy else top - 12
            return draw

        flow([intro, *(section(*item) for item in sections)])

    def fund_profile():
        profile = d.get("business_profile") or d.get("business_summary") or "Fund objective unavailable."
        rows = dict(fund_rows())
        fund_page("Fund profile & distributions", [
            ("Investment objective", (), shorten(report_text(profile), 450, placeholder="…")),
            ("Annual distributions", [("Annual dividend per share", rows["Annual dividend"]), ("Current price", rows["Current price"]),
                                      ("Yield", rows["Dividend yield"])], ""),
            ("How yield is calculated", (), "Annual dividend per share divided by the current share price gives the displayed yield. Distributions can change, and this figure excludes changes in the share price."),
            ("Benchmark selection", (), "Individual-stock peer multiples do not apply. Compare funds with similar investment objectives, index exposure and distribution policies. The S&P 500 on page 1 is a broad market reference.")])

    def fund_risk():
        rows = dict(fund_rows())
        action = d["price_action"]
        fund_page("Fund analysis & risk", [
            ("Scope of analysis", (), FUND_NOTICE),
            ("Price trend", [("50-day average", rows["50-day average"]), ("200-day average", rows["200-day average"])],
             "These averages use adjusted closing prices. The longer average responds more slowly to recent price changes."),
            ("Market exposure", [("One-year return", pct(action.get("return_1y_pct"))),
                                 ("Change from the one-year high", pct(action.get("drawdown_pct")))],
             "Review the largest holdings and sector weights to identify concentrated exposure."),
            ("Methodology Note", (), "Momentum uses adjusted returns and the gap to the 200-day average. Stability considers beta and the 52-week range. A composite requires three factors. Quotes may be delayed and historical returns do not predict future results.")])

    sheets = (summary, fund_profile, fund_risk) if fund else (summary, financials, thesis)
    for page, draw in enumerate(sheets, 1):
        banner(page, len(sheets))
        draw()
        c.showPage()
    c.save()
    return out.getvalue()
