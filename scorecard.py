"""Read-only scorecard for prepared EquityInsight snapshots."""
from bisect import bisect_right
from statistics import mean, median

import pandas as pd

from display_text import signed_percent

from data_fetcher import fund_label
from analyzer import classify_valuation, starter_price
from dcf_model import clean_peers, number, peer_values

FACTOR_ORDER = ("Growth", "Quality", "Valuation", "Momentum", "Stability")
LETTERS = ("F", "D", "C", "B", "A")
LABELS = dict(A="Positive", B="Positive", C="Neutral", D="Weak", F="Weak")
NOTE = "Equal weights within each factor and across factors. Composite requires 3 factors. N/A means insufficient data."


def _change(current, base):
    if current is not None and base is not None and base > 0:
        return number(100 * (current / base - 1))


def _letter(points):
    return LETTERS[int(mean(points) + .5)] if points else "N/A"


def price_returns(series):
    """Percentage points, using the same adjusted sessions as the report."""
    prices = pd.to_numeric(series, errors="coerce").dropna() if isinstance(series, pd.Series) else pd.Series(dtype=float)
    prices = prices[(prices > 0) & (prices < float("inf"))]
    if prices.empty:
        return (None,) * 5
    bases = [prices.iloc[-n-1] if len(prices) > n else None for n in (21, 126)]
    bases.extend([prices.iloc[0] if len(prices) >= 240 else None,
                  prices.tail(200).mean() if len(prices) >= 200 else None, prices.max()])
    return tuple(_change(prices.iloc[-1], base) for base in bases)


def fair_value_rule(data):
    """Place the prepared price and fair value on the 52-week range. Nothing is estimated here."""
    metrics = data.get("canonical_metrics") or {}
    low, high = (number(data.get("fifty_two_week_" + key)) for key in ("low", "high"))
    if low is None or high is None or not 0 < low < high:
        return None

    def marker(key):
        value = number(metrics.get(key))
        if value is None or value <= 0:
            return None
        # The scale stays fixed at the 52-week range. Values beyond it are flagged, not plotted to scale.
        side = -1 if value < low else 1 if value > high else 0
        return dict(value=value, side=side, position=min(1, max(0, (value - low) / (high - low))),
                    note={-1: "below 52W low", 1: "above 52W high"}.get(side, ""))

    price, fair = marker("current_price"), marker("estimated_fair_value")
    if price is None and fair is None:
        return None
    return dict(low=low, high=high, price=price, fair=fair)


def factor_columns(card):
    for name in FACTOR_ORDER:
        yield name, card["factors"][name]


def scorecard(data):
    metrics = data.get("canonical_metrics") or {}
    action = data.get("price_action") or {}
    history = action.get("history")
    month, half_year, _, trend, _ = price_returns(history.get("Close") if isinstance(history, pd.DataFrame) else None)
    records = clean_peers(pd.DataFrame(data.get("peers"))).to_dict("records")
    multiples = peer_values(records, "Forward P/E")
    pe = number(metrics.get("Forward P/E"))
    discount = _change(pe, median(multiples)) if multiples and pe and pe > 0 else None
    upside = number(metrics.get("upside"))
    beta = number(data.get("beta"))
    high = number(data.get("fifty_two_week_high"))
    low = number(data.get("fifty_two_week_low"))
    span = _change(low, high) if low and high and 0 < low <= high else None
    risk = "N/A"
    if beta is not None:
        band = 0 if beta < .85 else 1 if beta <= 1.35 else 2
        risk = ("Low", "Medium", "High")[min(2, band + int(span is not None and span <= -65))]

    forward_eps = None if data.get("eps_basis") == "Trailing EPS" else number(data.get("forward_eps"))
    # Each tuple gives the inclusive minimum for D, C, B, A. Higher is better.
    growth = (-10, 0, 8, 20)
    value = (-20, -5, 5, 20)
    inputs = {
        "Growth": [
            ("Revenue YoY", metrics.get("Rev Growth YoY (%)"), growth),
            ("Forward vs trailing EPS", _change(forward_eps, number(data.get("trailing_eps"))), growth)],
        "Quality": [
            ("Gross margin", metrics.get("Gross Margin (%)"), (10, 25, 40, 60)),
            ("Net margin", metrics.get("Net Margin (%)"), (0, 5, 12, 20)),
            ("ROE", metrics.get("ROE (%)"), (0, 8, 15, 25))],
        "Valuation": [
            ("Fair value upside", upside, value),
            ("Forward P/E discount to peer median", -discount if discount is not None else None, value)],
        "Momentum": [
            ("21-session return", month, (-10, -3, 3, 10)),
            ("126-session return", half_year, value),
            ("Close vs 200-day average", trend, value)],
        "Stability": [
            ("Negative beta", -beta if beta is not None else None, (-1.8, -1.35, -1, -.75)),
            ("52W low vs high", span, (-60, -45, -30, -20))],
    }
    if fund_label(data):
        for key in ("Growth", "Quality", "Valuation"):
            inputs[key] = []
    factors, details, scores = {}, [], []
    for name, rows in inputs.items():
        points = []
        for label, raw, thresholds in rows:
            observed = number(raw)
            if observed is not None:
                points.append(bisect_right(thresholds, observed))
            details.append((name, label, observed, thresholds))
        grade = _letter(points)
        factors[name] = grade
        if points:
            scores.append(LETTERS.index(grade))

    currency = data.get("currency")
    quote = {
        "Current Share Price": starter_price(metrics.get("current_price"), currency),
        "Estimated Fair Value": starter_price(metrics.get("estimated_fair_value"), currency),
        "Fair Value Upside": signed_percent(upside) if upside is not None else "N/A",
        "Verdict": classify_valuation(upside)["label"],
    }
    return dict(quote=quote, factors=factors, composite=_letter(scores) if len(scores) >= 3 else "N/A", risk=risk, details=details)
