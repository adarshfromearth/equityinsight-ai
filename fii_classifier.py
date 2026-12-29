"""Classify the reporting manager, not the underlying beneficiaries."""
from __future__ import annotations

US = set("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC PR GU VI AS MP US".split())
REGIONS = {
    "North America": dict.fromkeys("A0 A1 A2 A3 A4 A5 A6 A7 A8 A9 B0 Z4".split(), "Canada"),
    "Europe": {"X0": "United Kingdom", "I0": "France", "2M": "Germany", "Q8": "Norway",
               "V8": "Switzerland", "G7": "Denmark", "H9": "Finland", "L2": "Ireland",
               "L6": "Italy", "N4": "Luxembourg", "P7": "Netherlands", "U3": "Spain", "V7": "Sweden"},
    "Asia": {"M5": "South Korea", "M0": "Japan", "U0": "Singapore", "F4": "China", "K3": "Hong Kong",
             "K7": "India", "F5": "Taiwan", "L3": "Israel", "C0": "United Arab Emirates", "T0": "Saudi Arabia"},
    "Oceania": {"C3": "Australia"},
    "Offshore": {"E9": "Cayman Islands", "D0": "Bermuda", "D8": "British Virgin Islands",
                 },
    "South America": {"D5": "Brazil"},
}
COUNTRIES = {code: (country, region) for region, group in REGIONS.items() for code, country in group.items()}
SOVEREIGN_AND_GLOBAL_OVERRIDES = {
    "0001374170": "Q8",  # Norges Bank
    "0000936828": "U0",  # GIC
    "0001021944": "U0",  # Temasek
    "0001767640": "T0",  # Public Investment Fund
    "0001088875": "X0",  # Baillie Gifford
    "0001330387": "I0",  # Amundi
}


def classify_institution(cik: str, state_or_country: str | None, name: str = "") -> dict:
    override = SOVEREIGN_AND_GLOBAL_OVERRIDES.get(str(cik).strip().zfill(10))
    code = override or (state_or_country or "").strip().upper()
    domestic = code in US
    country, region = COUNTRIES.get(code, ("United States", "North America") if domestic else ("Unknown", "Unknown"))
    return dict(is_foreign=code in COUNTRIES, country_code=code, country_name=country,
                region=region, is_offshore_fund=region == "Offshore",
                classification_source="manual_override" if override else
                "sec_address" if domestic or code in COUNTRIES else "unknown")
