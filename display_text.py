"""Scalar missing-value handling shared by the dashboard and document exporters."""
import math
from numbers import Real

import pandas as pd


def is_missing(value):
    if isinstance(value, str):
        return value.strip().casefold() in {"nan", "none", "null", "inf", "-inf", "+inf", "infinity", "-infinity", "+infinity"}
    if isinstance(value, Real):
        return not math.isfinite(value)
    return pd.api.types.is_scalar(value) and bool(pd.isna(value))


def signed_percent(points, decimals=1):
    """Display percentage points with a sign only for nonzero rounded values."""
    value = f"{points:z.{decimals}f}"
    return ("" if value.startswith("-") or float(value) == 0 else "+") + value + "%"


def reit_note(data):
    if "reit" in str(data.get("industry") or data.get("industryKey") or "").lower():
        return "For REITs, real estate depreciation makes GAAP P/E and net margin less representative than FFO/AFFO."
    return ""
