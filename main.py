"""Streamlit presentation, local PDF extraction and downloadable research memo."""
import re
from inspect import signature
from contextlib import contextmanager
from functools import lru_cache
import json
import hashlib
import logging
import math
import time
from urllib.parse import quote
from pathlib import Path
from urllib.parse import urlencode
from statistics import median
from datetime import date, datetime
from zoneinfo import ZoneInfo
import requests
import earnings_summary as earnings
import fii_tracker as fii
import insider_tracker as insiders
from string import Template
import pandas as pd
import plotly.graph_objects as go
from data_fetcher import unsupported_reason, fund_label, FUND_NOTICE, business_overview, SYMBOL, normalize_stock_payload, parse_custom_peers
import streamlit as st
from news_summary import summarize_news_articles, translate_10k_changes, polish_executive_thesis, thesis_facts

from html import escape
from display_text import is_missing, signed_percent, reit_note
from decimal import Decimal

from branding import LOGO_PNG, LOGO_URI

st.set_page_config(page_icon=LOGO_PNG, page_title="EquityInsight AI", layout="wide", initial_sidebar_state="collapsed")

from scorecard import fair_value_rule, factor_columns, LABELS, NOTE, scorecard
from analyzer import classify_valuation, fiscal, VALUATION_THRESHOLD
from analyzer import blend_lines, build_proactive_signals, build_smart_money_verdict, prepare_snapshot, format_company_title, valid_peer_value, _entry_targets
from dcf_model import displayed_ttm, fmt_signed_currency, trend_amounts
from dcf_model import capex_note, dcf_inputs_line, peer_exclusion_note, screen_peers, ESTIMATES_FAR_APART, WEIGHTING_RULE
from analyzer import build_dollar_of_sales_breakdown, starter_price, kpi_statuses, build_executive_thesis, sales_margin, core_ratio_values, reporting_year, CASH_NOT_USED
from analyzer import rival_scorecard, peer_is_winner, peer_snapshot, MULTIPLES, format_peer_ratio
from analyzer import THIN_FALLBACK, statement_periods, quarter_label, SAFETY_LABEL, SAFETY_MATH, SAFETY_HELP, safety_price
from analyzer import build_top_drivers, recent_activity, disclosures, build_swot_analysis
from analyzer import business_quality, business_signals, held_share, thesis_stance, with_ownership
from data_fetcher import statement_fcf, verify_yahoo_symbol
from analyzer import generate_hybrid_report, research_pdf
from dcf_model import forward_fcf, growth_ceiling, wacc_floor, default_dcf_rates, fmt_currency, solve_implied_growth_rate, build_dcf_sensitivity_grid, run_forward_dcf
from data_fetcher import _MAJOR_COMPANIES, get_stock_data, is_financial, number

LOG = logging.getLogger(__name__)

THEME = {
    "canvas": "#141415",
    # Cards sit one slate step above the page, so sections read as surfaces without extra boxes.
    # .streamlit/config.toml repeats card and line for Streamlit's own widgets.
    "card": "#1B1F26",
    "card_hover": "#262C35",
    "line": "#303743",
    "line_strong": "#4C5666",
    # Gold is the only accent: primary actions, the selected tab or ticker, the logo and the fair value marker.
    "action": "#E5B966",
    "gold": "#E5B966",
    "emerald": "#34D399",
    "rose": "#F87171",
    # Softer versions for SWOT text. At least 6.9:1 against both the page and the cards.
    "emerald_soft": "#5FC9A0",
    "rose_soft": "#EB8F8F",
    "steel": "#8E98A6",
    "text": "#EDEDED",
    "muted": "#A1A1A6",
}
CHART_FONT = "IBM Plex Sans, sans-serif"


def tone_color(tone):
    """Color for good, bad and neutral states. Neutral stays grey."""
    return THEME[tone if tone in ("emerald", "rose") else "muted"]


def valuation_color(upside):
    """Green or red for a clear gap to fair value. A fair price stays neutral, never gold."""
    tone = classify_valuation(upside)["tone"]
    return THEME["text" if tone == "gold" else tone]


def call_color(upside, split):
    """The upside color beside the stance. Split estimates force a HOLD, so green or red would suggest a call we do not make."""
    return THEME["muted"] if split else valuation_color(upside)


def agreement_text(valuation, money):
    """How well the models agree. When they are far apart, the actual range says more than the label."""
    values = [part["value"] for part in valuation["components"] if part["weight"]]
    if valuation["agreement_level"] == ESTIMATES_FAR_APART and len(values) >= 2:
        return f"Models range from {money(min(values))} to {money(max(values))}"
    return valuation["agreement_level"] or ""


STYLE = Template("""
<style>
@import url("https://fonts.googleapis.com/css2?family=IBM+Plex+Serif:wght@400&display=swap");
:root { $tokens }
.stElementContainer:has([data-testid="stMarkdownContainer"] > style:only-child) {display:none}
.stApp {
 --hairline:1px solid var(--line);
 background:var(--canvas);color:var(--text)}
.stApp,[data-testid="stPopoverBody"],[data-testid="stTooltipContent"] {font-variant-numeric:tabular-nums}
[data-testid="stHeader"] {background:${canvas}f2}
.block-container {padding-top:4.5rem;max-width:1320px}

/* Type: see UI_GUIDELINES.md. The Overview block below holds this page to four sizes and two weights. */
.stApp :is(h1,h2,h3,h4) {color:var(--text);letter-spacing:0;font-weight:600}
.stApp :is(h2,h3) {font-size:20px;line-height:28px}
.stApp :is(h4,h5) {font-size:16px;line-height:24px}
.stApp :is(strong,b,th) {font-weight:600}
.stApp small {font-size:12px;line-height:16px}
.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stCaptionContainer"] * {opacity:1}
.stApp [data-testid="stCaptionContainer"],.thesis small,.stApp [data-testid="stMetricLabel"] {color:var(--muted)}
.stApp button p {color:inherit;font-weight:500}

/* Header */
.stApp .eyebrow {color:var(--muted);font-size:12px;line-height:16px;text-wrap:balance}
.stApp h1.brand-title {
 margin:0;padding:4px 0 8px;
 font-size:20px;line-height:28px;color:var(--text);white-space:nowrap}
.stApp .brand-title img {height:28px;width:auto;margin:0 12px 0 0;vertical-align:middle;padding:0;border:0;background:none}
.st-key-brand_header [data-testid="stHeaderActionElements"] {display:none}
.stApp .st-key-brand_header {padding-bottom:8px;border-bottom:var(--hairline)}

/* Controls */
.stApp button[kind="secondary"] {background:var(--card_hover);border:var(--hairline);border-radius:8px;color:var(--text)}
.stApp button[kind="secondary"]:enabled:hover {border-color:var(--line_strong);color:var(--text)}
.stApp .st-key-ownership_reports button {border-radius:8px}
.stApp button[kind="primary"] {background:var(--action);border:1px solid var(--action);border-radius:8px;color:var(--canvas)}
.stApp button[kind="primary"]:enabled:hover {background:#EFCB87;border-color:#EFCB87;color:var(--canvas)}
.stApp button:focus {box-shadow:none!important;outline:none!important}
.stApp button:focus-visible {outline:2px solid var(--action)!important;outline-offset:2px}

/* Cards */
.thesis,.report-summary,.ownership-summary,
[data-testid="stMetric"],
.stApp [data-testid="stExpander"] > details {
 background:var(--card);border:var(--hairline);border-radius:12px}
.thesis,.report-summary,.ownership-summary {
 padding:16px 20px;font-size:16px;line-height:24px;overflow-wrap:anywhere}
.report-summary small,.ownership-summary small,.thesis small {font-size:12px;line-height:16px}
.stApp :is([data-testid="stMetric"],.ei-card,.ratio-strip) {transition:border-color 180ms ease}
.stApp :is([data-testid="stMetric"],.ei-card,.ratio-strip):hover {
 border-color:var(--line_strong)}
.tag {display:inline-block;border-radius:4px;padding:0 8px;font-size:12px;line-height:20px;font-weight:500;
 white-space:nowrap;background:var(--card_hover)}

.figure-row {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px 24px;font-size:14px;line-height:20px}
.figure {font-size:14px;line-height:20px}
.figure p {margin:4px 0 0}
:is(.figure-row,.figure) small {display:block;color:var(--muted);font-size:12px;line-height:16px}
:is(.figure-row,.figure) strong {display:block}
.figure-row strong,.figure strong {font-size:20px;line-height:28px;font-weight:600}
.earnings-summary {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:24px;border-top:var(--hairline);padding-top:16px}
.earnings-summary>small {grid-column:1/-1}
.earnings-summary :is(p,ul) {margin:0}
.earnings-summary ul {padding-left:16px}
.earnings-summary li {margin:0}
.earnings-summary li+li {margin-top:4px}
.earnings-summary>small,.earnings-summary>small a,.filing-links,.filing-links a {color:var(--muted)}
.stApp :is(.earnings-summary,.brief-column,.risk-box) h4 {margin:0 0 4px;padding:0;font-size:14px;line-height:20px;font-weight:600}
:is(.earnings-summary,.brief-card,.risk-box) small,.filing-links {font-size:12px;line-height:16px}
.filing-takeaway {margin-bottom:4px;font-size:14px;line-height:20px}
.filing-links a {white-space:nowrap}
.brief-card {padding:12px 0;font-size:14px;line-height:20px}
.brief-card+.brief-card,.risk-box+.risk-box {border-top:var(--hairline)}
.brief-card small {display:block;color:var(--muted)}
.brief-card p {margin:4px 0 0}
.risk-scroll {max-height:480px;overflow-y:auto;padding-right:16px}
.risk-scroll:focus-visible {outline:2px solid var(--action);outline-offset:4px}
.risk-box {padding:16px 0;font-size:14px;line-height:20px;overflow-wrap:anywhere}
.risk-box:first-child {padding-top:0}
.risk-box small {display:block;margin-bottom:4px;color:var(--muted)}
.risk-grid {display:grid;grid-auto-flow:column;grid-auto-columns:minmax(0,1fr);gap:24px}
@media(max-width:767px){.figure-row,.earnings-summary {grid-template-columns:minmax(0,1fr);gap:16px}
.risk-grid {grid-auto-flow:row;gap:16px}
.st-key-pillar_filing_changes [data-testid="stHorizontalBlock"] {gap:16px}}

/* Sales and ratios */
.sales-card,.stApp .st-key-financial_trend {background:var(--card);border:var(--hairline);border-radius:12px;padding:16px}
.sales-card p {margin:4px 0 0;font-size:14px;line-height:20px}
.sales-bar {margin-top:16px;display:flex;height:20px;border-radius:4px;overflow:hidden}
.sales-bar span {box-sizing:border-box}
.sales-bar span:not(:last-child) {border-right:2px solid var(--canvas)}
.sales-bar:empty,.sales-key:empty {display:none}
.sales-key {display:flex;flex-wrap:wrap;gap:8px 24px;margin-top:16px;color:var(--muted);font-size:14px}
.sales-key i {display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:8px}
.ratio-help {cursor:help;color:var(--steel);display:inline-block;font-size:12px;line-height:16px;padding:0 4px}
.ratio-help span {display:none;position:absolute;left:0;bottom:95%;width:min(385px,80vw);padding:12px;background:var(--card_hover);
 color:var(--text);border:1px solid var(--line_strong);border-radius:8px;font-size:14px;line-height:20px;text-align:left;z-index:5}
.ratio-strip div {position:relative}
.ratio-strip div:nth-last-child(-n+2) .ratio-help span {left:auto;right:0}
.ratio-help span small {display:block;margin-top:4px;color:var(--muted);font-size:12px;line-height:16px}
.ratio-strip div:hover .ratio-help span,.ratio-help:focus span {display:block}
@media(max-width:750px){.ratio-strip div:nth-child(even) .ratio-help span{left:auto;right:0}.ratio-strip div:last-child .ratio-help span{left:0;right:auto}}
.ratio-strip {display:grid;grid-template-columns:repeat(5,1fr);background:var(--card);border:var(--hairline);border-radius:12px}
.ratio-strip div {padding:16px;color:var(--muted);font-size:14px}
.ratio-strip div+div {border-left:var(--hairline)}
.ratio-strip b {display:block;color:var(--text);font-size:20px;line-height:28px;margin-top:4px}
@media(max-width:750px){.ratio-strip{grid-template-columns:repeat(2,1fr)}.ratio-strip div+div {border-left:0}}

/* News */
.st-key-overview_news .news-item {padding:12px 0;font-size:14px;line-height:20px;overflow-wrap:anywhere}
.st-key-overview_news .news-item:not(:last-child) {border-bottom:var(--hairline)}
.st-key-overview_news .news-item a {font:inherit;color:inherit;text-decoration:none}
.st-key-overview_news .news-item a:is(:hover,:focus-visible) {text-decoration:underline;text-underline-offset:3px}
.st-key-overview_news .news-item small {display:block;margin-top:4px;font-size:12px;line-height:16px;font-weight:400;color:var(--muted)}
.st-key-overview_news .news-summary {
 padding-bottom:12px;border-bottom:var(--hairline);overflow-wrap:anywhere;font-size:14px;line-height:20px}
.st-key-overview_news .news-summary li {font-size:14px;line-height:20px}

/* Tables */
.rival-wrap {overflow-x:auto}
.rival-wrap table {width:100%;border-collapse:separate;border-spacing:0;text-align:right;font-size:14px}
.rival-wrap :is(th,td) {padding:12px 8px;border:0;border-bottom:var(--hairline);text-align:right;vertical-align:middle}
.rival-wrap th {color:var(--muted);font-size:12px;font-weight:400}
.rival-wrap tbody th {color:var(--text);font-size:14px;font-weight:600}
.rival-wrap tr>:first-child {text-align:left;position:sticky;left:0;background:var(--card)}
.rival-wrap .active>*,.rival-wrap tr.active>:first-child {background:color-mix(in srgb,var(--gold) 10%,var(--card))}
.rival-wrap tbody .active>th {color:var(--gold)}
.rival-wrap span {white-space:nowrap}
.rival-wrap a.peer-ticker-link {color:var(--text);text-decoration:none;white-space:nowrap}
.rival-wrap .peer-link-arrow {padding-left:4px;color:var(--muted)}
.rival-wrap a.peer-ticker-link:is(:hover,:focus-visible) {text-decoration:underline;text-underline-offset:3px}
.rival-wrap .winner {font-weight:600}
a.peer-back {display:inline-block;background:var(--card);color:var(--text);border:var(--hairline);
 border-radius:8px;padding:4px 12px;font-size:14px;text-decoration:none}
a.peer-back:is(:hover,:focus-visible) {border-color:var(--line_strong)}
:is(.moves,.fii) {width:100%;border-collapse:separate;border-spacing:0;font-size:14px;line-height:20px}
:is(.moves,.fii) :is(td,th) {padding:12px 8px;text-align:left;border:0;border-bottom:var(--hairline)}
:is(.moves,.fii) tr>:first-child {padding-left:0}
:is(.moves,.fii) tr>:last-child {padding-right:0}
:is(.moves,.fii) tbody tr:last-child td {border-bottom:0}
:is(.moves,.fii) td {vertical-align:top}
:is(.moves,.fii) th {color:var(--muted);font-size:12px;font-weight:400}
:is(.moves,.fii) small {display:block;color:var(--muted);font-size:12px;line-height:16px}
.filing-notices {font-size:14px;line-height:20px}
.filing-notices a {color:var(--text)}
:is(.moves,.fii) .num {text-align:right}
:is(.moves,.fii) th {vertical-align:bottom;line-height:16px}
:is(.moves,.fii) .num+:not(.num) {padding-left:16px}
.st-key-pillar_ownership .ownership-summary {margin-bottom:8px}
.moves td:first-child a {color:var(--text)}
:is(.rival-wrap,.moves,.fii) tbody tr:hover>* {background:var(--card_hover)}

.statement {overflow-x:auto;padding-bottom:16px}
.statement table {width:100%;border-spacing:0;border-collapse:separate;font-size:14px}
.statement tr {--surface:var(--card)}
.statement tr.summary {font-weight:600}
.statement tbody tr:hover {--surface:var(--card_hover)}
.statement tr>* {background:var(--surface);border:0;padding:8px;line-height:20px;text-align:right;
 min-width:88px;white-space:nowrap;font-weight:inherit}
.statement tbody tr>* {border-top:var(--hairline)}
.statement thead th {color:var(--muted);font-size:12px;font-weight:400}
.statement thead .rolling {color:var(--text)}
.statement tr>:first-child {position:sticky;left:0;text-align:left;white-space:normal;
 min-width:min(200px,32vw);padding-left:0}
.statement tr>:last-child {padding-right:0}
@media(max-width:767px){.statement.newest-last {direction:rtl} .statement table {direction:ltr}
.statement tr>:first-child {box-shadow:1px 0 var(--line)}}
.health-test {display:grid;grid-template-columns:48px 1fr auto;gap:12px;align-items:center;
 padding:8px 0;font-size:14px;line-height:20px;--ink:var(--muted)}
.health-test+.health-test {border-top:var(--hairline)}
.health-test.pass {--ink:var(--emerald)}
.health-test.fail {--ink:var(--rose)}
.health-test b {color:var(--ink);font-size:12px}
.health-test span {color:var(--muted);text-align:right}
@media(max-width:650px){.health-test {grid-template-columns:48px 1fr;gap:4px 12px;align-items:start}
.health-test span {grid-column:2;text-align:left}}

/* Metrics */
[data-testid="stMetric"] {padding:16px 20px}
[data-testid="stMetricLabel"] p {font-size:14px}
.stApp [data-testid="stMetricValue"] {font-size:24px;font-weight:600;line-height:32px;color:var(--tone,var(--text))}
[data-testid="stMetricValue"] div,[data-testid="stMetric"] p {white-space:normal;overflow-wrap:anywhere}
[data-testid="stMetricDelta"] {font-size:12px}
[class*="st-key-tone_muted_"] {--tone:var(--muted)}
[class*="st-key-tone_emerald_"] {--tone:var(--emerald)}
[class*="st-key-tone_rose_"] {--tone:var(--rose)}
.stApp .st-key-plain_kpis [data-testid="stMetricValue"] {color:var(--text)}
.stApp :is(.st-key-plain_kpis,.st-key-entry_price) [data-testid="stMetricDelta"] {
 color:var(--tone,var(--muted));background:var(--card_hover);border-radius:4px;padding:0 8px;line-height:20px}
:is(.st-key-plain_kpis,.st-key-entry_price) [data-testid="stMetricDelta"] svg {display:none}
.stApp [class*="st-key-tone_"] [data-testid="stCaptionContainer"] p {color:var(--tone,var(--muted))}
.st-key-telemetry {container-type:inline-size}
.st-key-telemetry [data-testid="stHorizontalBlock"] {
 display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:8px;overflow:visible}
.st-key-telemetry [data-testid="stColumn"] {width:100%;min-width:0}
.st-key-telemetry [data-testid="stMetric"] {padding:12px;overflow:visible}
.st-key-telemetry [data-testid="stMetricLabel"] p {font-size:12px;white-space:nowrap}
.stApp .st-key-telemetry [data-testid="stMetricValue"] {font-size:20px;line-height:28px}
@container (max-width: 1000px) {
 .st-key-telemetry [data-testid="stHorizontalBlock"] {grid-template-columns:repeat(3,minmax(0,1fr))}}
@container (max-width: 510px) {
 .st-key-telemetry [data-testid="stHorizontalBlock"] {grid-template-columns:repeat(2,minmax(0,1fr))}}
@container (max-width: 275px) {
 .st-key-telemetry [data-testid="stHorizontalBlock"] {grid-template-columns:1fr}}

/* Popovers behind each headline figure */
.stApp [data-testid="stPopover"] button {background:transparent}
[data-testid="stPopoverBody"]:has(:is(.kpi-rows,.kpi-tests,.estimate-context)) {
 background:var(--card);color:var(--text);width:min(28rem,90vw);max-height:70vh;overflow:auto}
[data-testid="stPopoverBody"]:has(.estimate-context) [data-testid="stVerticalBlock"] {gap:8px}
.estimate-context {font-size:14px;line-height:20px;overflow-wrap:anywhere}
.estimate-context h5 {color:var(--text);font-size:14px;margin:0 0 8px;padding:0}
.estimate-context dl {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px 12px;margin:0 0 12px;padding:0}
.estimate-context :is(dt,dd) {margin:0;padding:0}
.estimate-context dt {font-size:12px;font-weight:400;line-height:16px;color:var(--muted)}
.estimate-context dd {font-weight:600}
.estimate-context details {color:var(--muted);font-size:12px;margin:0 0 8px}
.estimate-context summary {cursor:pointer}
@media(min-width:540px) {
 .estimate-context dl {grid-template-columns:repeat(3,minmax(0,1fr))}
}
.estimate-context aside {color:var(--muted);border-top:var(--hairline);padding-top:8px;margin-top:8px;font-size:12px}
.kpi-rows>div {display:flex;justify-content:space-between;gap:16px;padding:8px 0;border-bottom:var(--hairline);font-size:14px;line-height:20px}
.kpi-rows b {text-align:right}
ul.kpi-tests {margin:4px 0;padding-left:16px}
ul.kpi-tests li {font-size:14px;line-height:20px}

/* Company header and scorecard */
.quote-bar {position:relative;display:flex;align-items:flex-start;justify-content:space-between;gap:4px 24px;
 color:var(--muted);font-size:14px;line-height:20px}
.quote-name {min-width:0;transform-origin:0 0}
.quote-name strong {display:block;font-size:24px;line-height:32px;font-weight:600;color:var(--text);overflow-wrap:anywhere}
.quote-meta {display:flex;flex-wrap:wrap;gap:4px 12px;margin-top:4px}
.quote-meta span+span {border-left:var(--hairline);padding-left:12px}
.quote-ticker {position:absolute;left:0;top:0;font-size:16px;line-height:32px;font-weight:600;color:var(--text);opacity:0}
.quote-figures {display:flex;align-items:center;gap:12px;flex:none;line-height:32px;white-space:nowrap}
.quote-figures b {font-size:16px;font-weight:600;color:var(--tone,var(--text))}
.quote-figures .tag {color:var(--tone,var(--text))}
.quote-bar .quote-pinned {display:none}
@media(max-width:767px) {
 .quote-bar:not(.quote-repeats) {flex-wrap:wrap}
 .quote-figures .quote-wide {display:none}
 .quote-repeats .quote-figures {position:absolute;right:0;top:0}
}

/* Fair value rule: a fixed 52-week scale. Markers beyond it sit in the end gutters. */
.value-rule {color:var(--muted);font-size:12px;line-height:16px}
.ei-card .value-rule {padding:12px 16px 16px;border-top:var(--hairline)}
.rule-key,.rule-ends {display:flex;flex-wrap:wrap;justify-content:space-between;gap:4px 24px}
.rule-key {justify-content:flex-start}
.rule-ends {margin-inline:20px}
.rule-key b {color:var(--text);font-weight:600}
.rule-key i {display:inline-block;margin-right:8px;vertical-align:-2px}
.rule-track {position:relative;height:2px;margin:16px 20px 12px;border-radius:1px;background:var(--line_strong)}
.rule-track::before,.rule-track::after {content:"";position:absolute;top:-3px;width:1px;height:8px;background:var(--line_strong)}
.rule-track::before {left:0}
.rule-track::after {right:0}
.rule-track i {position:absolute;top:50%;z-index:1;translate:-50% -50%}
.rule-price {width:3px;height:14px;border-radius:1px;background:var(--text)}
.rule-fair {width:8px;height:8px;rotate:45deg;background:var(--gold)}
.rule-key .rule-fair {vertical-align:1px;margin:0 10px 0 2px}
.ei-card {background:var(--card);border:var(--hairline);border-radius:12px;color:var(--text);font-size:14px;line-height:20px}
.ei-card .ei-head {display:flex;align-items:center;flex-wrap:wrap;gap:4px 24px;padding:12px 16px;color:var(--muted)}
.ei-card .ei-head strong {color:var(--text);font-size:14px;line-height:20px;margin-right:auto}
.ei-card .ei-head b {color:var(--tone,var(--text));margin-left:4px}
.ei-card .ei-grid {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;padding:16px;border-top:var(--hairline)}
.ei-card .ei-grid:first-child {border-top:0}
.ei-card .ei-grid>div {min-width:0;overflow-wrap:anywhere}
.ei-card .ei-factors {grid-template-columns:repeat(5,minmax(0,1fr))}
.ei-card small {display:block;color:var(--muted);font-size:12px;line-height:16px;margin-bottom:4px}
.ei-card .ei-quote {grid-template-columns:repeat(3,minmax(0,1fr)) minmax(0,1.4fr)}
.ei-card .ei-quote strong {display:block;font-size:20px;line-height:32px;color:var(--tone,var(--text))}
.ei-card .ei-quote>div:first-child strong {font-size:28px}
/* The dot sits in a 16px gutter. When the conviction wraps, its dot lands left of the clip edge and disappears. */
.ei-call {display:block;margin-left:-16px;text-indent:16px;clip-path:inset(0 0 0 16px)}
.ei-conviction {display:inline-block;text-indent:0;white-space:nowrap;font-size:14px;line-height:20px}
.ei-conviction span {display:inline-block;width:16px;text-align:center}
.ei-card .ei-range {margin:4px 0 0}
.pillar-title {display:block;font-size:20px;line-height:28px;font-weight:600;margin:4px 0}
.ei-card details {padding:12px 16px;border-top:var(--hairline);color:var(--muted);font-size:12px;line-height:16px;overflow:auto}
.ei-card summary {cursor:pointer}
.ei-card details table {margin:8px 0}
.ei-card td,.ei-card th {padding:4px 8px;text-align:right}
.ei-card td:first-child {text-align:left}
@media(max-width:850px) {
 .ei-card .ei-grid {grid-template-columns:repeat(2,minmax(0,1fr));padding:16px}
 .ei-card .ei-head {padding:12px 16px}
 .ei-card .ei-head strong {flex-basis:100%}
}
.grade {white-space:nowrap}
.grade b {display:inline-block;min-width:16px;color:var(--tone,var(--text))}

.stApp h3.module-heading {margin:0;padding:0;font-size:14px;line-height:20px}
.stApp [data-testid="stExpander"] > details > summary {padding:12px 16px;cursor:pointer;border-radius:12px;background:transparent}
.stApp [data-testid="stExpander"] summary p {
 font-size:14px;font-weight:500;line-height:20px;white-space:normal;overflow-wrap:anywhere;color:var(--text)}
.stApp [data-testid="stExpander"] > details > summary:hover {background:var(--card_hover)}
.stApp [data-testid="stExpander"] summary:focus-visible {outline:2px solid var(--action);outline-offset:2px}
.stApp [data-testid="stExpander"] details[open] > :not(summary) {min-width:0;max-width:100%}

/* Risks and opportunities share one surface so short lists leave no empty boxes. */
.case-panel {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0 32px}
.case-group {padding:12px 0;font-size:14px;line-height:20px;overflow-wrap:anywhere}
.case-group+.case-group {border-top:var(--hairline)}
.case-bull {--tone:var(--emerald_soft)}
.case-bear {--tone:var(--rose_soft)}
.case-group>strong,.case-group li>b {color:var(--tone)}
.case-group>small {margin-left:8px;font-size:14px;color:var(--muted)}
.case-group ul {padding-left:16px;margin:8px 0 0}
.case-group li {margin:4px 0}
.case-group li::marker {color:var(--tone)}
@media(max-width:767px) {
 .case-panel {grid-template-columns:minmax(0,1fr)}
 .case-column+.case-column {border-top:var(--hairline)}
}

/* Section navigation */
.st-key-research_sections {container-type:inline-size}
.st-key-research_sections [data-testid="stButtonGroup"] {
 background:var(--card);border:var(--hairline);border-radius:12px;padding:4px;overflow-x:auto}
.st-key-research_sections [role="radiogroup"] {position:relative;display:flex;flex-flow:row nowrap;width:100%;gap:4px}
/* One underline slides between the five equal-width tabs. */
.st-key-research_sections [role="radiogroup"]::after {
 content:"";position:absolute;z-index:3;left:0;bottom:0;width:calc((100% - 16px) / 5);height:2px;border-radius:1px;pointer-events:none;
 background:linear-gradient(var(--action),var(--action)) center / calc(100% - 32px) 100% no-repeat;
 transform:translateX(calc(var(--tab,0) * (100% + 4px)));transition:transform 260ms ease-in-out}
$tab_positions
.st-key-research_sections [role="radiogroup"] button {
 flex:1 1 0;width:auto;min-width:0;height:36px;min-height:36px;padding:0 8px;white-space:nowrap;
 border:0;border-radius:8px;background:transparent;color:var(--muted);justify-content:center}
.st-key-research_sections button p {font-size:14px;line-height:20px;font-weight:400;color:inherit}
.st-key-research_sections [role="radiogroup"] button:hover {color:var(--text)}
.st-key-research_sections [role="radiogroup"] button:is([kind="segmented_controlActive"],[aria-checked="true"],[aria-pressed="true"]) {
 background:var(--card_hover);color:var(--text)}
.st-key-research_sections [role="radiogroup"] button {transition:color 180ms ease,background-color 180ms ease}
@container (max-width:980px) {
 .st-key-research_sections [role="radiogroup"] button {padding-inline:4px}
 .st-key-research_sections button span:has(> [data-testid="stIconMaterial"]) {display:none}
}
@container (max-width:670px) {
 /* Wrap to a second row so every section stays visible. */
 .st-key-research_sections [role="radiogroup"] {flex-wrap:wrap}
 .st-key-research_sections [role="radiogroup"] button {position:relative;flex:1 0 auto;padding-inline:8px}
 /* Wrapped tabs differ in width, so each one sweeps its own underline. */
 .st-key-research_sections [role="radiogroup"]::after {display:none}
 .st-key-research_sections [role="radiogroup"] button::after {
  content:"";position:absolute;inset:auto 16px 0;height:2px;border-radius:1px;background:var(--action);
  transform:scaleX(0);transition:transform 260ms ease-in-out}
 .st-key-research_sections [role="radiogroup"] button:is([kind="segmented_controlActive"],[aria-checked="true"],[aria-pressed="true"])::after {
  transform:scaleX(1)}
}
[class*="st-key-section_heading_"] {padding:12px 0 8px}
[class*="st-key-section_heading_"] p {margin:0;line-height:28px;color:var(--muted);font-size:14px}
[class*="st-key-section_heading_"] strong {color:var(--text);font-size:20px;margin-right:12px}

/* Security search */
.stApp .st-key-command_dock {position:relative;z-index:30;
 background:var(--card);border:var(--hairline);border-radius:12px;padding:12px;gap:0}
.stApp .st-key-command_dock button[kind] {height:44px;min-height:44px;padding:0 8px}
.stApp .st-key-command_dock button[kind="secondary"] {background:transparent;color:var(--muted)}
.stApp .st-key-command_dock button[kind="primary"] {
 background:var(--card_hover);border-color:var(--line_strong);color:var(--text)}
.st-key-command_dock [data-testid="stHorizontalBlock"] {align-items:flex-start;gap:8px}
@media(max-width:820px){
 .st-key-command_dock [data-testid="stHorizontalBlock"] {flex-wrap:wrap}
 .st-key-command_dock [data-testid="stColumn"] {flex:1 1 0%;min-width:0;width:auto}
 .st-key-command_dock [data-testid="stColumn"]:first-child {flex:0 0 100%;width:100%}
}
.st-key-security_field :is([role="group"], [data-baseweb="select"] > div) {
 background:var(--canvas);border:1px solid var(--line_strong);border-radius:8px;min-height:44px}
.st-key-security_field :is([role="group"], [data-baseweb="select"] > div):focus-within {border-color:var(--action)}
.st-key-security_field input {font-size:16px;color:var(--text)}
.st-key-recent_trail {margin-top:8px;flex-wrap:wrap}
.stApp .st-key-command_dock .st-key-recent_trail button[kind] {
 min-height:24px;height:24px;padding:0 8px;background:transparent;border:var(--hairline);color:var(--muted)}
.stApp .st-key-command_dock .st-key-recent_trail button[kind]:hover {color:var(--text);border-color:var(--line_strong)}
.st-key-recent_trail button p,.trail-label,.research-status,.saved-note {font-size:12px;line-height:16px;color:var(--muted)}
.saved-note {color:var(--emerald)}

/* Drivers and signals */
.key-drivers {display:flex;align-items:baseline;flex-wrap:wrap;gap:4px 24px;font-size:14px;line-height:20px}
.key-drivers span {position:relative;cursor:help}
.key-drivers span b {color:var(--tone)}
.key-drivers span:is(:hover,:focus)::after {content:attr(data-detail);position:absolute;
 bottom:calc(100% + 8px);left:0;z-index:20;background:var(--card_hover);color:var(--text);border:1px solid var(--line_strong);
 padding:8px 12px;border-radius:8px;font-size:12px;line-height:16px;width:max-content;
 max-width:min(310px,75vw);white-space:normal;pointer-events:none}
.key-drivers span:last-child::after {left:auto;right:0}
@media(max-width:760px) {
 .key-drivers strong {width:100%}
 .key-drivers span:is(:hover,:focus)::after {left:0;right:auto;max-width:100%}
}
.signal-title {font-size:14px;line-height:20px;font-weight:600}
.signal-copy small {display:block;color:var(--muted);font-size:12px;line-height:16px}
.signal-copy strong {display:block;font-size:14px;line-height:20px;margin:4px 0}
.signal-copy div {font-size:14px;line-height:20px;color:var(--muted)}
.stApp .st-key-signals button[kind] {color:var(--text);min-height:32px;padding:0;margin-top:4px}
.st-key-signals button p {font-size:14px}
@media(max-width:900px){
 .st-key-signals [data-testid="stHorizontalBlock"] {flex-direction:column}
 .st-key-signals [data-testid="stColumn"] {width:100%;flex:auto}
}
[class*="st-key-foreign_history_"] [data-testid="stElementContainer"] {overflow-x:auto}
[class*="st-key-foreign_history_"] [data-testid="stFullScreenFrame"] {min-width:var(--history-width)}
$history_widths

/* Every tab is one calm column. See UI_GUIDELINES.md.
   Pillars are flat sections split by a divider, and an expander is the only box around its content. */
.stApp $calm {gap:24px}
$calm > :is([class*="st-key-pillar_"],.stLayoutWrapper:has(> [class*="st-key-pillar_"])) {margin-top:8px}
.stApp [class*="st-key-pillar_"] {border-top:var(--hairline);padding-top:24px}
.stApp :is(.st-key-pillar_details,.st-key-pillar_context,.st-key-pillar_ownership) {gap:8px}
.stApp .st-key-page_footer {margin-top:8px;border-top:var(--hairline);padding-top:16px;gap:4px}
$calm :is([class*="st-key-pillar_"],[data-testid="stExpander"])
 :is(.ownership-summary,.report-summary,.thesis,.ei-card,.ratio-strip,[data-testid="stMetric"]) {
 background:none;border:0;border-radius:0;padding:0}
$calm .ratio-strip {gap:16px}
$calm .ratio-strip div {padding:0;border:0}
$calm [data-testid="stExpander"] .ei-card :is(.ei-grid,details) {padding:0;border:0}
$calm [data-testid="stExpander"] .ei-card details {margin-top:16px}
$calm [data-testid="stExpander"] .ei-factors {grid-template-columns:repeat(6,minmax(0,1fr))}
/* The one editorial passage: serif, larger and brighter, with a gold rule instead of a card. */
$calm .st-key-overview_thesis .report-summary {
 max-width:920px;padding:0 0 0 16px;background:none;border:0;border-left:2px solid var(--gold);border-radius:0}
.stApp $calm .st-key-overview_thesis .report-summary p {
 font-family:"IBM Plex Serif",Georgia,serif;font-size:17px;line-height:28px;color:#F7F7F5}
$calm .report-summary p {margin:0}
$calm .report-summary small {display:block;margin-top:8px}
$calm .st-key-pillar_matrix h3 {padding:0 0 12px}
$calm .case-column:first-child .case-group:first-child {padding-top:0}
$calm .case-column:last-child .case-group:last-child {padding-bottom:0}
@media(min-width:768px) {$calm .case-column .case-group:first-child {padding-top:0}}
$calm [data-testid="stHtml"] > small {display:block}
.st-key-forensic_metrics [data-testid="stHorizontalBlock"] {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px}
.st-key-forensic_metrics [data-testid="stColumn"] {width:100%;min-width:0}
.st-key-forensic_metrics [data-testid="stVerticalBlock"] {gap:4px}
.stApp h3.pillar-title {margin:0;padding:0}
.estimate-head {display:flex;flex-direction:column;gap:4px;padding:16px}
.ei-card .estimate-head small {margin:0}
.estimate-head strong {font-size:28px;line-height:32px;font-weight:600}
.blend {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}
.blend small {display:block;margin-bottom:4px;color:var(--muted)}
.blend strong {display:block;font-size:20px;line-height:28px;overflow-wrap:anywhere}
.stApp .st-key-pillar_blend {gap:12px}
.stApp .st-key-financial_sections {gap:8px}
.stApp .st-key-pillar_peers {gap:8px}
.market-note {font-size:14px;line-height:20px}
.health-groups {display:flex;flex-wrap:wrap;gap:4px 24px;font-size:14px;line-height:20px;color:var(--muted)}

/* Type: 28 hero, 20 title, 14 body, 12 caption. Weights 400 and 600. */
.stApp $calm
 :is(p,li,dd,label,.ownership-summary,.report-summary,.thesis,.quote-ticker,.quote-figures b) {font-size:14px;line-height:20px}
.stApp $calm [data-testid="stCaptionContainer"] :is(p,a) {font-size:12px;line-height:16px}
/* Popovers open outside .stApp, and only the Overview uses them. */
body [data-testid="stPopoverBody"] :is(p,li,dd,h5,strong,b,button,[data-testid="stHtml"],[data-testid="stText"]) {font-size:14px;line-height:20px}
body [data-testid="stPopoverBody"] :is(strong,b,dd,h5,button p) {font-weight:600}
body [data-testid="stPopoverBody"] :is([data-testid="stCaptionContainer"] p,small) {font-size:12px;line-height:16px}
.stApp $calm .quote-name strong {font-size:20px;line-height:28px}
.stApp $calm :is(.quote-ticker,.quote-figures) {line-height:28px}
.stApp $calm [data-testid="stMetricValue"],
.stApp $calm [data-testid="stMetricValue"] p {font-size:20px;line-height:28px}
.stApp $calm [data-testid="stMetricLabel"] p {font-size:12px;line-height:16px}
.stApp :is($calm,.st-key-command_dock,.st-key-brand_header) button p,
.st-key-research_sections button:is([kind="segmented_controlActive"],[aria-checked="true"],[aria-pressed="true"]) p,
.stApp $calm [data-testid="stExpander"] summary p,
$calm .tag {font-weight:600}
$calm .ei-card summary {font-weight:400}
/* Phones zoom the page when a focused field is smaller than 16px. */
@media(min-width:768px) {.st-key-security_field input {font-size:14px}}
@media(max-width:767px) {
 $calm [data-testid="stExpander"] .ei-factors {grid-template-columns:repeat(2,minmax(0,1fr))}
 $calm [data-testid="stExpander"] [data-testid="stColumn"] {flex:1 1 100%;min-width:100%}
 $calm .st-key-forensic_metrics [data-testid="stHorizontalBlock"] {grid-template-columns:repeat(2,minmax(0,1fr))}
 $calm [data-testid="stExpander"] :is(.st-key-forensic_metrics,.st-key-telemetry) [data-testid="stColumn"] {min-width:0}
 .st-key-pillar_assumptions [data-testid="stHorizontalBlock"] {gap:8px}
 $calm .ei-card :is(td,th) {padding:4px}
 $calm .ei-card :is(td,th):first-child {padding-left:0}
}

/* Scrollbars */
html,.stApp [data-testid="stMain"] {scroll-behavior:smooth}
::-webkit-scrollbar {width:8px;height:8px}
::-webkit-scrollbar-track,::-webkit-scrollbar-corner {background:var(--canvas)}
::-webkit-scrollbar-thumb {background:var(--line_strong);border-radius:8px}
@supports not selector(::-webkit-scrollbar) {
 * {scrollbar-width:thin;scrollbar-color:var(--line_strong) var(--canvas)}
}

/* Entrances and loading feedback. Animate inside floating panels to preserve their positioning transforms. */
@keyframes menuPop {
 from {opacity:0;transform:translateY(-4px) scale(.97)}
 to {opacity:1;transform:translateY(0) scale(1)}
}
@keyframes contentReveal {
 from {opacity:0;transform:translateY(4px)}
 to {opacity:1;transform:translateY(0)}
}
@keyframes researchShimmer {
 from {background-position:100% 0}
 to {background-position:0 0}
}
[class*="st-key-section_body_"] [data-testid="stSpinner"] {border-radius:8px;background-color:var(--card)}
@media (prefers-reduced-motion:no-preference) {
 [data-testid="stPopoverBody"] > [data-testid="stVerticalBlock"],
 [data-testid="stSelectboxVirtualDropdown"] [role="listbox"],
 [data-baseweb="popover"]:not(:has([data-testid="stPopoverBody"])) [role="listbox"] {
  transform-origin:top left;animation:menuPop 160ms cubic-bezier(0.22, 1, 0.36, 1)}
 :is([data-baseweb="popover"],[data-testid="stSelectboxVirtualDropdown"])[data-placement^="top"] [role="listbox"] {
  transform-origin:bottom left}
 [class*="st-key-section_heading_"],
 [class*="st-key-section_body_"] :is([data-testid="stVegaLiteChart"],[data-testid="stPlotlyChart"],
  [data-testid="stArrowVegaLiteChart"],[data-testid="stImage"]),
 [data-baseweb="tab-panel"]:not([hidden]),.st-key-plain_kpis,
 .st-key-telemetry,.ratio-strip,[data-testid="stHtml"]:has(.brief-card,.risk-box,.ownership-summary,.report-summary) {
  animation:contentReveal 220ms ease-out}
 [class*="st-key-section_body_"] :is([data-testid="stSpinner"],[data-testid="stSkeleton"]) {
  background:linear-gradient(100deg,$card 35%,$card_hover 50%,$card 65%) 100% 0 / 300% 100%;
  animation:contentReveal 220ms ease-out,researchShimmer 1.8s linear infinite}
 /* Streamlit already animates expander height, so only fade the contents. Native details get the height glide here. */
 .stApp [data-testid="stExpander"] details[open] > :not(summary) {animation:fadeIn 260ms ease-out}
 .stApp [data-testid="stExpander"] details {transition:border-color 180ms ease}
 :is(.ei-card,.estimate-context) details {interpolate-size:allow-keywords}
 :is(.ei-card,.estimate-context) details::details-content {
  block-size:0;opacity:0;overflow:clip;
  transition:block-size 260ms ease-in-out,opacity 260ms ease-in-out,content-visibility 260ms allow-discrete}
 :is(.ei-card,.estimate-context) details[open]::details-content {block-size:auto;opacity:1}
}
@keyframes fadeIn {from {opacity:0} to {opacity:1}}

/* Sticky quote bar. Only paint changes on scroll: resizing it would move the page under the reader. */
.stElementContainer:has(> [data-testid="stHtml"] > .quote-bar) {z-index:25}
@media (min-width:768px) {
 .stElementContainer:has(> [data-testid="stHtml"] > .quote-bar) {position:sticky;top:60px;background:var(--canvas)}
}
@media (prefers-reduced-motion:no-preference) {
 @supports (animation-timeline:view()) and (timeline-scope:--a) {
  [data-testid="stMainBlockContainer"] {timeline-scope:--section-exit}
  [class*="st-key-section_heading_"] {view-timeline:--section-exit block;view-timeline-inset:60px 0px}
  /* Tabs have no section heading, so the bar condenses as they scroll away. Fund pages have one. */
  [data-testid="stMainBlockContainer"]:not(:has([class*="st-key-section_heading_"])) .st-key-research_sections {
   view-timeline:--section-exit block;view-timeline-inset:36px 0px}
  .stElementContainer:has(> [data-testid="stHtml"] > .quote-bar) {
   position:sticky;top:60px;background:none;pointer-events:none}
  .quote-bar::before {
   content:"";position:absolute;inset:-6px -12px auto;height:44px;background:var(--canvas);
   border-bottom:var(--hairline);opacity:0}
  .quote-bar > * {z-index:1}
  .quote-figures {position:relative}
  .quote-bar::before,.quote-ticker,.quote-repeats .quote-figures {animation:fadeIn linear both}
  .quote-name {animation:condense linear both}
  .quote-bar::before,.quote-ticker,.quote-repeats .quote-figures,.quote-name {
   animation-timeline:--section-exit;animation-range:exit 0% exit 100%}
  /* On phones the figures wrap below the name. Swap them for a copy that fits the one-line bar. */
  @media (max-width:767px) {
   .quote-bar:not(.quote-repeats) .quote-figures {animation:condense linear both}
   .quote-bar .quote-pinned.quote-figures {display:flex;position:absolute;right:0;top:0;animation:fadeIn linear both}
   .quote-bar:not(.quote-repeats) .quote-figures,.quote-bar .quote-pinned.quote-figures {
    animation-timeline:--section-exit;animation-range:exit 0% exit 100%}
  }
 }
}
@keyframes condense {
 60% {opacity:0}
 to {opacity:0;transform:scale(.667);visibility:hidden}
}
@media (prefers-reduced-motion:reduce) {
 html,.stApp [data-testid="stMain"] {scroll-behavior:auto}
 .stApp *,.stApp *::before,.stApp *::after {animation:none!important;transition:none!important}
 .stApp details::details-content {transition:none!important}
}
</style>
""").substitute(
    THEME, calm='[class*="st-key-section_body_"]', history_widths="\n".join(f".st-key-foreign_history_{n} {{--history-width:{80 + n * 52}px}}" for n in range(1, 9)),
    tab_positions="\n".join(
        f'.st-key-research_sections [role="radiogroup"]:has(> button:nth-of-type({n + 1}):is([kind="segmented_controlActive"],'
        f'[aria-checked="true"],[aria-pressed="true"]))::after {{--tab:{n}}}' for n in range(1, 5)),
    tokens=" ".join(f"--{key}:{value};" for key, value in THEME.items()),
)


def report_failure(name, exc):
    """Keep the details in the log. Tests replace this to raise, so a caught crash still fails them."""
    LOG.error("%s did not load", name, exc_info=exc)


@contextmanager
def section_guard(name):
    """Show a short notice instead of losing the page. Streamlit's rerun and stop signals pass through."""
    try:
        yield
    except Exception as exc:
        report_failure(name, exc)
        st.warning(f"{name} could not be shown right now. Please try again in a few minutes.")


@st.cache_data(ttl=3600, max_entries=64, show_spinner=False)
def snapshot(symbol, peers):
    """Cache quotes, screened peers and the resolved annual, quarterly and trailing history together."""
    return get_stock_data(symbol, peers)


@st.cache_data(ttl=3600, max_entries=32, show_spinner=False)
def dossier(data, *, report_date=None, **context):
    """Cache the three-page report by snapshot and Eastern report date."""
    return research_pdf(data, **context)


def pdf_button(data, report_date, context=None, **options):
    """The PDF is built on every load, so a failure must cost only the button."""
    try:
        content = dossier(data, report_date=report_date, **context or {})
    except Exception as exc:
        report_failure("The PDF report", exc)
        st.caption("PDF unavailable right now. The rest of the report is unaffected.")
        return
    st.download_button("Export PDF Report", data=content, key="pack_pdf", mime="application/pdf",
                       file_name=f"{data['ticker']}_EquityInsight_AI_Report_{report_date.isoformat()}.pdf", **options)


def fmt(value, suffix="", decimals=2, signed=False):
    value = number(value)
    if value is None:
        return "N/A"
    sign = "+" if signed and (suffix != "%" or round(value, decimals)) else ""
    return f"{value:{sign}z,.{decimals}f}{suffix}"


def compact(value, money=False):
    n = number(value)
    if n is None:
        return "—"
    return fmt_currency(n, "$" if money else "", compact=True, decimals=2 if money else 0)


def display_table(data):
    labels = {"GradeDate": "Date", "ToGrade": "New Rating", "FromGrade": "Prior Rating",
              "priceTargetAction": "Target Action", "currentPriceTarget": "New Target",
              "priorPriceTarget": "Prior Target", "date": "Filing Date", "title": "Description",
              "pctHeld": "Held", "pctChange": "Change", "pct_change": "Change",
              "% Change": "Change", "Price ($)": "Price", "url": "Link", "URL": "Link",
              "Operating Margin (%)": "Operating Margin FY", "Rev Growth YoY (%)": "Quarterly Revenue Growth YoY",
              "Ebit": "EBIT", "Rd": "R&D", "Cfo": "Operating Cash Flow", "ROE (%)": "ROE", "ROA (%)": "ROA (%)", "EV/EBITDA": "EV/EBITDA", "Text": "Details"}
    out = pd.DataFrame(index=data.index)
    for key, series in data.items():
        label = key if key.startswith(("FY ", "TTM (")) else labels.get(key, re.sub(r"(?<=[a-z])(?=[A-Z])", " ", key.replace("_", " ")).title())
        if label in ("Link", "Transaction") and not series.fillna("").astype(str).str.strip().any():
            continue
        if "Date" in label:
            series = pd.to_datetime(series, errors="coerce").dt.strftime("%Y-%m-%d")
        elif label == "Effective Tax Rate":
            series = series.map(lambda v: fmt(float(v)*100, "%", 2) if number(v) is not None else "—")
        elif label in ("Value", "Price", "New Target", "Prior Target"):
            series = series.map(lambda v: compact(v, True))
        elif label == "Free Cash Flow":
            series = series.map(fmt_signed_currency)
        elif label == "Shares":
            series = series.map(compact)
        elif label in ("Held", "Change"):
            def percent(v):
                if number(v) is None:
                    return "—"
                if label == "Held":
                    return f"{float(v):z.2%}"
                return signed_percent(100 * float(v), 2)
            series = series.map(percent)
        elif key in MULTIPLES or key == "Debt / Equity" or key.endswith("(%)"):
            series = series.map(lambda v: format_peer_ratio(v, key))
        elif key.endswith(" Pct"):
            label = label.replace(" Pct", " (%)").replace("Rd ", "R&D ")
            series = series.map(lambda v: fmt(v, "%", 2))
        elif label in ("True Debt To Equity",):
            series = series.map(lambda v: fmt(v, "x", 1))
        elif label == "Ownership":
            series = series.replace({"D": "Direct", "I": "Indirect"})
        elif label == "Action":
            series = series.replace({"main": "Maintained", "up": "Upgraded", "down": "Downgraded",
                                     "init": "Initiated", "reit": "Reiterated"})
        elif "Fiscal Date" in data and (series.isna().all() or pd.api.types.is_numeric_dtype(series)):
            series = series.map(lambda v: compact(v, money="Shares" not in label))
        out[label] = series
    return out.astype("string").fillna("—")


def table(data, empty="Source data unavailable.", link=None, *, hide_empty=False):
    if data.empty:
        st.caption(empty)
        return
    view = display_table(data)
    if hide_empty:
        view = view.loc[:, ~view.isin(["N/A", "—", ""]).all()]
        if view.empty:
            st.caption(empty)
            return
    config = {c: st.column_config.Column(width="medium") for c in view
              if c in ("Company", "Holder", "Insider", "Details", "Position", "Firm")}
    if "Description" in view:
        config["Description"] = st.column_config.Column(width="large")
    if "Link" in view:
        config["Link"] = st.column_config.LinkColumn(display_text=link or "Open")
    st.dataframe(view, width="stretch", hide_index=True, column_config=config,
                 height=38 + 35 * min(9, len(view)))


def chart(fig, title=None, y_title=None, *, title_size=16):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=THEME["muted"], family=CHART_FONT, size=12),
                      hoverlabel=dict(bgcolor=THEME["card_hover"], bordercolor=THEME["line_strong"], font_color=THEME["text"]))
    if title:
        fig.update_layout(title=dict(text=title, font=dict(color=THEME["text"], size=title_size)), yaxis_title=y_title,
                          height=365, margin=dict(t=58, b=70, l=55, r=30),
                          legend=dict(orientation="h", y=-.19))
    fig.update_xaxes(gridcolor=THEME["line"], zerolinecolor=THEME["line_strong"])
    fig.update_yaxes(gridcolor=THEME["line"], zerolinecolor=THEME["line_strong"])
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def sanitize_ticker(value):
    symbol = value.strip().upper() if isinstance(value, str) else ""
    return symbol if SYMBOL.fullmatch(symbol) and re.search("[A-Z0-9]", symbol) else ""


def build_peer_link(peer_ticker, active_ticker):
    peer, source = sanitize_ticker(peer_ticker), sanitize_ticker(active_ticker)
    if not peer or peer == source:
        return ""
    params = {"ticker": peer}
    if source:
        params["from"] = source
    return "/?" + urlencode(params)


def _write_ticker_query(symbol, source=""):
    params = st.query_params.to_dict()
    normalized = {**params, "ticker": symbol}
    if source:
        normalized["from"] = source
    else:
        normalized.pop("from", None)
    if normalized != params:
        st.query_params.from_dict(normalized)
    st.session_state["last_query_ticker"] = symbol


def select_ticker(symbol, *, source=""):
    symbol = sanitize_ticker(symbol)
    if symbol:
        previous = st.session_state.get("active_ticker") or sanitize_ticker(source)
        if previous != symbol:
            trail = st.session_state.get("recent_tickers", [])
            st.session_state["recent_tickers"] = [t for t in dict.fromkeys([*trail, previous])
                                                  if t and t != symbol][-5:]
            explore_tab(1)
        st.session_state["active_ticker"] = symbol
        _write_ticker_query(symbol, source)
    st.session_state.pop("search_query", None)
    st.session_state.pop("security_error", None)
    st.session_state["security_field"] = None
    st.session_state["search"] = symbol


def sync_ticker_query():
    qp_ticker = sanitize_ticker(st.query_params.get("ticker", ""))
    qp_from = sanitize_ticker(st.query_params.get("from", ""))
    active = qp_ticker or st.session_state.setdefault("active_ticker", "MSFT")
    if not qp_ticker or qp_from == active:
        qp_from = ""
    if qp_ticker and qp_ticker != st.session_state.get("last_query_ticker"):
        select_ticker(qp_ticker, source=qp_from)
    else:
        _write_ticker_query(active, qp_from)
    return qp_from


@st.cache_data(ttl=86400, max_entries=1, show_spinner=False)
def _security_index():
    for name in ("search_stocks.json", "sec_companies.json"):
        try:
            if index := _normalize_directory(json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))):
                return index
        except (OSError, ValueError, AttributeError) as exc:
            LOG.warning("Search list %s unavailable: %s", name, exc)
    return _normalize_directory(_MAJOR_COMPANIES)


def _normalize_directory(universe):
    return {ticker.strip().upper(): (name, name.strip().upper())
            for ticker, name in universe.items()}


def search_securities(query, universe=None, limit=7):
    """Return ranked symbols. Cache the app directory without hashing it per keystroke."""
    q = query.strip().upper()
    if not q or limit <= 0:
        return []
    index = _security_index() if universe is None else _normalize_directory(universe)
    boundary = re.compile(r"(?<!\w)" + re.escape(q))
    ranked = []
    for ticker, (_, name) in index.items():
        if ticker.startswith(q):
            score = (0 if ticker == q else 1, len(ticker), ticker)
        elif q in name:
            score = (2 if name.startswith(q) else 3, not boundary.search(name))
        else:
            continue
        ranked.append((score, ticker))
    # Stable ties preserve the curated order (e.g. MSFT before MCHP).
    ranked.sort(key=lambda item: item[0])
    return [ticker for _, ticker in ranked[:limit]]


def submit_search(value):
    q = value.partition(" — ")[0].strip().upper()
    if not q:
        return False
    index = _security_index()
    symbol = sanitize_ticker(q)
    if symbol and (symbol in index or verify_yahoo_symbol(symbol)):
        select_ticker(symbol)
        return True
    # Only resolve unambiguous company names automatically.
    names = [ticker for ticker, (_, name) in index.items()
             if name == q or name.startswith(q + " ")]
    if len(names) == 1:
        select_ticker(names[0])
        return True
    return False


def _commit_security(key):
    value = st.session_state.get(key)
    st.session_state.pop("security_error", None)
    if value and not submit_search(value):
        st.session_state["security_error"] = "Could not verify this ticker. Check the symbol or try again."


def live_search():
    # Keep Security Search outside st.form so selection and Enter commit immediately.
    key = "security_field"
    labels = [f"{symbol} — {name}" for symbol, (name, _) in _security_index().items()]
    # Streamlit 1.50 on Python 3.9 has native filtering but no filter_mode argument.
    filtering = {"filter_mode": "contains"} if "filter_mode" in signature(st.selectbox).parameters else {}
    st.selectbox(
        "Security Search", labels, index=None, key=key, label_visibility="collapsed",
        placeholder="Search ticker or company name...", accept_new_options=True,
        on_change=_commit_security, args=(key,), **filtering,
    )
    if st.session_state.get("security_error"):
        st.caption(st.session_state["security_error"])


def landing():
    active = st.session_state["active_ticker"]
    with st.container(key="brand_header"):
        title, mode = st.columns([3, 2], vertical_alignment="center")
        title.markdown(f"""
<div class="eyebrow">Quantamental research · Filings &amp; valuation</div>
<h1 class="brand-title"><img src="{LOGO_URI}" alt="">EquityInsight AI</h1>
""", unsafe_allow_html=True)
        with mode:
            analyst = st.segmented_control("Mode", ["Simple Mode", "Analyst Mode"], default="Simple Mode",
                                           label_visibility="collapsed", width="stretch") == "Analyst Mode"
    with st.container(key="command_dock", gap=None):
        search, *pills = st.columns([6, 1, 1, 1, 1], vertical_alignment="top")
        with search:
            live_search()
        for pill, symbol in zip(pills, ("MSFT", "NVDA", "ABBV", "JPM")):
            pill.button(symbol, type="primary" if active == symbol else "secondary",
                        width="stretch", on_click=select_ticker, args=(symbol,))
        recent_trail(active)
    return analyst


def shares(data, budget):
    price = number(data["price"])
    if data["currency"] != "USD" or not price or price <= 0:
        return "N/A"
    return f"{int(Decimal(budget) // Decimal(str(price))):,}"


METRIC_GUIDE = {
    "Trailing P/E": ("×", 2, "Share price divided by the last 12 months of earnings—shows what investors currently pay for each $1 of past profit."),
    "Forward P/E": ("×", 2, "Share price divided by Wall Street's next-12-month earnings estimate—reflects what investors pay for expected future profit."),
    "EV/EBITDA": ("×", 2, "Total business value (including debt, minus cash) divided by operating cash profit—useful for comparing companies with different debt levels."),
    "FCF Yield": ("%", 2, "Free cash flow as a percentage of the stock's price—higher means more cash per dollar paid."),
    "ROIC": ("%", 1, "How efficiently management turns invested cash into profit."),
    "Altman Z-Score": ("", 2, "Financial distress safety score—above 3.0 generally signals low bankruptcy risk."),
    "Price / Book": ("×", 2, "Share price divided by net balance-sheet assets per share—the standard valuation yardstick for banks and financial institutions."),
    "ROE": ("%", 1, "Net profit divided by shareholders' equity—shows how efficiently a bank or financial firm generates profits from shareholder capital."),
    "Net Margin": ("%", 1, "Percentage of total revenue kept as bottom-line profit after all expenses and taxes."),
    "Dividend Yield": ("%", 2, "Annual cash dividend per share divided by the current stock price—shows the yearly cash payout rate."),
}


HEALTH_TESTS = {
    "Positive ROA": "The company earned a profit on its assets.",
    "Positive operating cash flow": "Operations generated cash.",
    "Improving ROA": "Profit per dollar of assets rose.",
    "Cash flow exceeds net income": "Operations generated more cash than reported profit.",
    "Declining long-term debt / assets": "Long-term borrowing fell relative to assets.",
    "Improving current ratio": "Short-term assets covered more of short-term liabilities.",
    "No increase in annual shares": "Share count stayed flat or fell, limiting dilution.",
    "Expanding gross margin": "More revenue remained after direct costs.",
    "Improving asset turnover": "Sales per dollar of assets rose.",
}
MISSING_KPI = "Data unavailable in latest filing"


def kpi_rows(rows):
    body = "".join(f'<div><span>{escape(label)}</span><b>{escape(value)}</b></div>'
                   for label, value in rows)
    st.html(f'<section class="kpi-rows">{body}</section>')


def health_details(facts, badge):
    checks = facts.get("piotroski_criteria") or {}
    passed, total = facts.get("piotroski_passed"), facts.get("piotroski_assessed")
    if total and passed is not None:
        st.write(f"**{badge}** · {passed} of {total} assessed tests passed ({passed / total:z.1%}).")
        st.caption("Strong starts at 8/9, Healthy at 5/9 and Watch at 3/9 of assessed tests. Below that is Weak.")
    else:
        st.caption(MISSING_KPI)
    st.caption("We skip checks when information is missing.")
    for title, result, tone in (("Passed", True, "emerald"), ("Failed", False, "rose"),
                                ("Skipped / unavailable", None, "muted")):
        names = [name for name in dict.fromkeys([*HEALTH_TESTS, *checks]) if checks.get(name) is result]
        lines = "".join(f"<li>{escape(HEALTH_TESTS.get(name, name))}</li>"
                        for name in names)
        st.html(f'<b style="color:{THEME[tone]}">{title} ({len(names)})</b><ul class="kpi-tests">{lines}</ul>')


def cash_label(strength):
    return {"Accrual-heavy": "Cash trails profit", "Cash-backed": "Profit backed by cash",
            "Negative FCF": "Cash shortfall", "Positive FCF": "Cash left over",
            "Zero FCF": "No cash left over", "Net Loss": "Losing money"}.get(strength, strength)


def cash_details(metrics, strength, money):
    if strength == CASH_NOT_USED:
        st.write(metrics.get("cash_reason"))
        return
    cfo = number(metrics.get("operating_cash_flow"))
    fcf = number(metrics.get("current_fcf"))
    income = number(metrics.get("current_net_income"))
    capex = number(metrics.get("reported_capex"))
    implied = capex is None
    if implied and None not in (cfo, fcf):
        capex = cfo - fcf
    elif capex is not None:
        capex = abs(capex)
    difference = fcf - income if None not in (fcf, income) else None
    rows = [("Operating cash flow", money(cfo)), ("Estimated long-term spending" if implied else "Long-term spending", money(capex)),
            ("Free cash flow", money(fcf)), ("Net income", money(income)),
            ("Cash left over minus profit", money(difference))]
    if income and income > 0 and fcf is not None:
        rows.append(("Cash left over per dollar of profit", fmt(fcf / income, "×")))
    if number(metrics.get("fcf_margin")) is not None:
        rows.append(("Share of sales left as cash", fmt(metrics["fcf_margin"], "%", 1)))
    kpi_rows(rows)
    st.write(f"**{cash_label(strength)}** · {metrics.get('cash_reason') or MISSING_KPI}")
    note = "We estimated spending from the difference between operating and free cash flow. " if implied else ""
    st.caption(f"{note}Cash flow · {metrics.get('cash_period') or 'N/A'} · Net income · {metrics.get('profit_period') or 'N/A'}")


def valuation_note(valuation, money):
    warning = valuation.get("valuation_warning")
    if not warning:
        return
    dcf = valuation.get("dcf") or {}
    details = []
    if valuation.get("raw_dcf_fair_value") is not None:
        raw = "Original cash estimate per share " + money(valuation["raw_dcf_fair_value"])
        if dcf.get("raw_upside_pct") is not None:
            raw += f" ({signed_percent(dcf['raw_upside_pct'])})"
        details.append(raw)
    if dcf.get("normalized"):
        details.append("Typical yearly free cash flow " + money(dcf["median_3yr_fcf"]))
        details.append("Adjusted cash estimate " + money(dcf["implied_price"])
                       if dcf.get("implied_price") is not None else dcf["message"])
    st.html(f'<small style="color:{THEME["text"]}">{escape(warning)}<br>{escape(" · ".join(details))}</small>')


def upside_details(valuation, money, split=False):
    badge = classify_valuation(valuation.get("upside"))
    valuation_note(valuation, money)
    st.html(f'<strong style="color:{call_color(valuation.get("upside"), split)}">{badge["label"]}</strong>')
    price, fair = number(valuation.get("price")), number(valuation.get("fair"))
    st.caption("How far our estimate is above or below today’s price.")
    if price and price > 0 and fair is not None:
        change = fair - price
        st.text(f"({money(fair)} − {money(price)}) / {money(price)} = {signed_percent(100 * (change / price))}")
        st.write(f"{money(abs(change))} {'downside' if change < 0 else 'upside'} per share")
    else:
        st.caption(MISSING_KPI)
    limit = VALUATION_THRESHOLD
    kpi_rows([(classify_valuation(limit)["label"], f"+{limit:g}% or higher"),
              (classify_valuation(0)["label"], f"Between −{limit:g}% and +{limit:g}%"),
              (classify_valuation(-limit)["label"], f"−{limit:g}% or lower")])


def estimate_details(valuation, money):
    estimate_breakdown(valuation, money)
    dcf = valuation.get("dcf") or {}
    sections = []
    if dcf.get("status") == "ok":
        rows = [("Discount rate", fmt(dcf["discount_rate_wacc"], "%", 2)),
                ("Cash growth in year 1", fmt(dcf["projection_growth_rate"], "%", 2)),
                ("Yearly growth from year 5", fmt(dcf["terminal_growth_rate"], "%", 2)),
                ("Typical yearly free cash flow" if dcf.get("normalized") else "Starting free cash flow", dcf["base_fcf_display"])]
        if dcf.get("implied_fcf_multiple") is not None:
            rows.append(("Price as a multiple of free cash flow", fmt(dcf["implied_fcf_multiple"], "×", 1)))
        rows.append(("Cash estimate vs. price", fmt(dcf["upside_pct"], "%", 1, True)))
        cells = "".join(f"<div><dt>{label}</dt><dd>{escape(value)}</dd></div>" for label, value in rows)
        sections.append(f"<h5>How we estimated future cash</h5><dl>{cells}</dl>")
        sections.append(f'<details><summary>Cash after year 10</summary>Year 10 {escape(money(dcf["tv_10"]))}'
                        f' · Today {escape(money(dcf["pv_tv"]))}</details>')
    sections.append("<h5>Wall Street estimates</h5>")
    consensus = valuation.get("analyst_consensus") or {}
    def quote(value):
        return escape(starter_price(value, valuation.get("currency") or "USD"))

    mean, low, high, count, change = (number(consensus.get(key)) for key in
                                      ("mean", "low", "high", "count", "upside_pct"))
    if mean is None or mean <= 0:
        sections.append("No analyst target available")
    else:
        target = f'Avg. 12-month target <b>{quote(mean)}</b>'
        if change is not None:
            color = valuation_color(change)
            target += f' <b style="color:{color}">({signed_percent(change)})</b>'
        sections.append(target)
        coverage = []
        if count and count > 0:
            coverage.append(f"{count:.0f} analyst{'s' if count != 1 else ''}")
        if low and high and 0 < low <= high:
            coverage.append(f"Range {quote(low)} – {quote(high)}")
        if coverage:
            sections.append(f'<div style="color:{THEME["muted"]}">{" · ".join(coverage)}</div>')
    if valuation.get("is_premium_multiple_divergence"):
        sections.append(f'<aside>{escape(valuation["premium_multiple_note"])}</aside>')
    st.html(f'<section class="estimate-context">{"".join(sections)}</section>')


def estimate_breakdown(valuation, money):
    valuation_note(valuation, money)
    parts = valuation["components"]
    names = {"DCF": "Future cash", "Comps": "Rivals", "Consensus": "Analysts"}

    def weight_label(part):
        weight = f"{part['weight']:z.2%}".replace(".00%", "%")
        return f"{weight} {names[part['name']]}"

    st.write(" · ".join(map(weight_label, parts)))
    kpi_rows([(names[p["name"]], money(p["value"])) for p in parts])
    for note in filter(None, [valuation.get("split_note"), *valuation.get("weight_notes", []), *valuation.get("dcf_flags", [])]):
        st.caption(note)
    st.caption(_currency_text(agreement_text(valuation, money)))
    st.caption("Peer comparison · " + parts[1]["note"])
    if not valuation.get("valuation_warning"):
        st.caption("Future cash alone, before adjustments · " + money(valuation.get("raw_dcf_fair_value")))


def popover_money(currency):
    return lambda amount: dcf_money(amount, currency or "USD", True) if number(amount) is not None else MISSING_KPI


def valuation_popovers(valuation, currency, stance_label="", split=False):
    """Keep the working behind the scorecard's fair value and upside next to those figures."""
    money = popover_money(currency)
    _, basis = fair_value_card(valuation, currency)
    with st.container(horizontal=True, gap="small"):
        with st.popover("Fair value details"):
            st.caption(basis)
            estimate_details(valuation, money)
        with st.popover("Upside details"):
            upside_details(valuation, money, split)
            if stance_label:
                st.caption(stance_label)


def kpi_popovers(cards, facts, metrics, valuation, strength, currency):
    health = kpi_statuses(facts, valuation.get("upside"))[0]
    a, b = cards
    with a.popover("Details"):
        health_details(facts, health)
    with b.popover("Details"):
        cash_details(metrics, strength, popover_money(currency))


def quality_tones(facts):
    health = kpi_statuses(facts, None)[0]
    return (
        {"Strong": "emerald", "Healthy": "emerald", "Weak": "rose"}.get(health, "text"),
        {"Negative FCF": "rose", "Net Loss": "rose", "Cash-backed": "emerald", "Accrual-heavy": "rose"}.get(facts["accrual_flag"], "text"),
        {"Safe": "emerald", "Distress": "rose"}.get(facts.get("altman_zone"), "text"),
    )


def render_top_drivers(data):
    tones = {"positive": ("emerald", "+"), "caution": ("rose", "−"), "neutral": ("muted", "•")}
    items = []
    for signal in build_top_drivers(data):
        tone, mark = tones[signal["polarity"]]
        items.append(
            f'<span tabindex="0" style="--tone:{THEME[tone]}" '
            f'data-detail="{escape(signal["detail"])}" aria-label="{escape(signal["detail"])}">'
            f'<b>{mark}</b> {escape(signal["short_label"])}</span>'
        )
    if items:
        st.html('<div class="key-drivers">' + "".join(items) + "</div>")


def share_price_context(data):
    """The latest move and 52-week range shown under the scorecard price."""
    price = number(data.get("price"))
    if price is None or price <= 0:
        return ""
    currency = data.get("currency")
    change = number(data.get("change_1d_pct"))
    period = "1D"
    if change is None:
        change = number((data.get("price_action") or {}).get("return_1y_pct"))
        period = "1Y"
    lines = ""
    if change is not None:
        change = round(change, 2) or 0.0
        tone = THEME["emerald" if change > 0 else "rose" if change < 0 else "muted"]
        lines = (f'<small class="ei-range"><span style="color:{tone}">{signed_percent(change, 2)}</span>'
                 f' {period}</small>')
    low = number(data.get("fifty_two_week_low"))
    high = number(data.get("fifty_two_week_high"))
    # The fair value rule labels both ends of the range whenever it can be drawn.
    if low is not None and high is not None and 0 < low <= high and fair_value_rule(data) is None:
        lines += (f'<small class="ei-range">52W range {escape(starter_price(low, currency))}'
                  f' – {escape(starter_price(high, currency))}</small>')
    return lines


def fair_value_card(valuation, currency):
    value = starter_price(valuation["fair"], currency)
    if valuation["fair"] is None:
        return value, "Valuation unavailable"
    return value, "Future cash · Rivals · Analysts"


def header_archetype(label, sector):
    label = " ".join(str(label or "").split())
    normalized_sector = " ".join(str(sector or "").split()).casefold()
    return "" if label.casefold() in {"insufficient evidence", normalized_sector} else label


def ai_badge(source, label="Gemini Summary"):
    if source not in ("ai", "gemini"):
        return ""
    # Streamlit sanitizes raw SVG elements in st.html.
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 12 12" fill="{THEME["muted"]}">'
           '<path d="M6 0 Q6.8 5.2 12 6 Q6.8 6.8 6 12 Q5.2 6.8 0 6 Q5.2 5.2 6 0Z"/></svg>')
    return (f'<span style="display:inline-flex;align-items:center;gap:4px;vertical-align:middle;'
            f'white-space:nowrap;color:{THEME["muted"]}">'
            f'<img src="data:image/svg+xml,{quote(svg)}" width="12" height="12" alt="">'
            f'{escape(label)}</span> · ')


def executive_thesis(data, swot=None):
    thesis = build_executive_thesis(data, swot)
    ticker, stance = data["ticker"], thesis["stance"]
    cache = st.session_state.setdefault("executive_theses", {})
    key = (ticker, stance)
    # A rate override or quote refresh may change the numbers without changing stance.
    facts = thesis_facts(ticker, thesis, data["canonical_metrics"])
    fingerprint = hashlib.sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest()
    cached = cache.get(key)
    if not isinstance(cached, dict) or cached.get("pitch_inputs") != fingerprint:
        cache.pop(key, None)
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.html('<h3 class="pillar-title">Executive thesis</h3>', width="content")
        action = st.empty()
    card = st.empty()
    status = st.empty()
    result = cache.get(key)
    polished = result is not None and result["source"] == "ai"
    if not polished and action.button("Sharpen Thesis with AI", icon=":material/auto_awesome:", key=f"sharpen_thesis_{ticker}_{stance}",
                                      type="tertiary", width="content"):
        with st.spinner("Sharpening thesis..."):
            result = polish_executive_thesis(ticker, thesis, data["canonical_metrics"])
            cache[key] = dict(result, pitch_inputs=fingerprint)
    text = escape(result["text"] if result and result["source"] == "ai" else thesis["thesis_text"])
    badge = ""
    if result and result["source"] == "ai":
        action.empty()
        badge = ai_badge(result["source"], "AI Polished · Powered by Gemini")
    elif result:
        status.caption(f"AI polish unavailable: {result['error_message']}")
    # The verdict card already carries the stance, conviction and valuation. The footer carries the disclaimer.
    note = f'<small style="color:{THEME["muted"]}">{badge.removesuffix(" · ")}</small>' if badge else ""
    card.html(f'<div class="report-summary"><p>{text}</p>{note}</div>')


def verdict_card(data):
    """Pillar 1: the stance, what the shares are worth and the gap. The thesis below it says why."""
    view, card = thesis_stance(data), scorecard(data)
    quote, upside = card["quote"], view["upside"]
    stance = {"BUY": THEME["emerald"], "SELL": THEME["rose"]}.get(view["stance"], THEME["text"])
    fair = quote["Estimated Fair Value"]
    conviction = escape(view["conviction_label"])
    # Split estimates read as one badge, so the HOLD is never seen without its low conviction.
    call = (f'<span class="ei-call">{view["stance"]}<span class="ei-conviction"><span> · </span>{conviction}</span></span>', "") if view["split"] else (
        view["stance"], f'<small class="ei-range">{conviction}</small>')
    cells = [
        ("Stance", call[0], stance, call[1]),
        ("Estimated fair value", escape(fair), THEME["muted" if fair == "N/A" else "text"], ""),
        ("Upside" if upside is None or upside >= 0 else "Downside", escape(quote["Fair Value Upside"]), call_color(upside, view["split"]),
         "" if upside is None else f'<span class="tag">{escape(quote["Verdict"])}</span>'),
        ("Current share price", escape(quote["Current Share Price"]), THEME["text"], share_price_context(data)),
    ]
    grid = "".join(f'<div><small>{label}</small><strong style="--tone:{tone}">{value}</strong>{note}</div>'
                   for label, value, tone, note in cells)
    return f"""
    <section class="ei-card" aria-label="Verdict and valuation">
      <div class="ei-grid ei-quote">{grid}</div>{value_rule_html(data, amounts=False)}
    </section>"""


def quality_card(data):
    """Pillar 2: the takeaway above the compact ratio strip."""
    headline, sentence = business_quality(data)
    st.html(f"""<section class="ownership-summary" aria-label="Business quality">
        <strong class="pillar-title" role="heading" aria-level="3">{escape(headline)}</strong>
        {escape(sentence)}</section>""")
    core_ratios(data, reporting_year(data))


def smart_money_card(insider, funds):
    """Pillar 4: the insider and institutional signal in one sentence."""
    verdict = build_smart_money_verdict(insider, funds)
    accent = THEME[verdict["tone"]] if verdict["tone"] in ("emerald", "rose") else THEME["text"]
    st.html(f"""<section class="ownership-summary">
        <small style="color:{THEME['muted']}">Smart money verdict</small>
        <strong class="pillar-title" style="color:{accent}">{escape(verdict["headline"])}</strong>
        {escape(verdict["sentence"])}</section>""")


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def cached_business_signals(symbol, name, news, peers, filing_excerpts):
    """Read the sources and ask Gemini once an hour, not on every click. Failures are remembered too."""
    try:
        release = earnings.fetch_earnings_release(symbol)["text"]
    except Exception:
        release = ""  # Foreign filers have none, and SEC outages must not empty the matrix.
    return business_signals(dict(ticker=symbol, name=name, news=news, peers=peers, earnings_release=release,
                                 filing_excerpts=filing_excerpts))


def quote_bar(data, details=(), *, repeats=False, slot=st):
    """Company title that condenses to ticker, price, upside and verdict once the page scrolls.

    Set repeats when the scorecard sits directly below, so the figures wait until it scrolls away.
    """
    card = scorecard(data)
    quote = card["quote"]
    price, upside, verdict = (quote[key] for key in ("Current Share Price", "Fair Value Upside", "Verdict"))
    figures = "" if price == "N/A" else f"<b>{escape(price)}</b>"
    if upside != "N/A":
        color = call_color(data["canonical_metrics"].get("upside"), card["split"])
        # The longer HOLD badge needs the verdict's space on phones.
        tag = "tag quote-wide" if card["split"] else "tag"
        figures += f'<b style="--tone:{color}">{escape(upside)}</b><span class="{tag}">{escape(verdict)}</span>'
        if card["stance_label"]:
            call = f'{card["stance"]} · {card["conviction_label"]}' if card["split"] else card["stance"]
            figures += f'<span class="tag" title="{escape(card["stance_label"])}">{escape(call)}</span>'
    if data.get("quote_source") == "finnhub":
        details = (*details, "Quote: Finnhub")
    elif data.get("quote_source") == "snapshot":
        details = (*details, f"Quote: Snapshot ({data['quote_snapshot_date']})")
    meta = "".join(f"<span>{escape(item)}</span>" for item in details if item)
    pinned = "" if repeats else f'<div class="quote-figures quote-pinned" aria-hidden="true">{figures}</div>'
    slot.html(f"""
        <div class="quote-bar{' quote-repeats' if repeats else ''}">
          <div class="quote-name">
            <strong role="heading" aria-level="2">{escape(format_company_title(data['name'], data['ticker']))}</strong>
            <div class="quote-meta">{meta}</div>
          </div>
          <span class="quote-ticker" aria-hidden="true">{escape(data['ticker'])}</span>
          <div class="quote-figures">{figures}</div>
          {pinned}
        </div>""")


def range_gap(value, low, high):
    """How far a value sits outside the 52-week range, such as "12.4% above 52W high"."""
    edge, side = (high, "above 52W high") if value > high else (low, "below 52W low")
    gap = 100 * abs(value / edge - 1)
    return f"{'under 0.1' if gap < .05 else f'{gap:,.1f}'}% {side}"


def value_rule_html(data, label="Estimated fair value", *, amounts=True):
    """Today's price and fair value on the 52-week range, or nothing without a usable range.

    Clear amounts when the same figures sit directly above, so the key only names the markers.
    """
    rule = fair_value_rule(data)
    if rule is None:
        return ""
    currency = data.get("currency")
    low, high = (starter_price(rule[key], currency) for key in ("low", "high"))
    keys, marks, spoken = "", "", [f"52-week range {low} to {high}"]
    for key, name in (("price", "Today’s price"), ("fair", label)):
        mark = rule[key]
        if mark is None:
            keys += f"<span>{escape(name)} not available</span>"
            spoken.append(f"{name} not available")
            continue
        amount = starter_price(mark["value"], currency)
        text = mark["note"]
        if text and key == "fair":
            text = range_gap(mark["value"], rule["low"], rule["high"])
        note = f" · {text}" if text else ""
        left = f"calc({100 * mark['position']:.2f}% + {12 * mark['side']}px)"
        shown = f" <b>{escape(amount)}</b>" if amounts else ""
        keys += (f'<span class="{"rule-gold" if key == "fair" else ""}"><i class="rule-{key}"></i>'
                 f'{escape(name)}{shown}{note}</span>')
        marks += f'<i class="rule-{key}" style="left:{left}"></i>'
        spoken.append(f"{name} {amount}" + (f", {text}" if text else ""))
    return f"""
      <div class="value-rule" role="img" aria-label="{escape('. '.join(spoken))}">
        <div class="rule-key">{keys}</div>
        <div class="rule-track">{marks}</div>
        <div class="rule-ends"><span>52W low {escape(low)}</span><span>52W high {escape(high)}</span></div>
      </div>"""


def scorecard_html(data, *, quote=True):
    """Grades and how they are worked out. Clear quote when the verdict card already shows the price figures."""
    card = scorecard(data)
    palette = {"Positive": THEME["emerald"], "Weak": THEME["rose"]}

    def grade_badge(grade):
        label = LABELS.get(grade, "")
        color = palette.get(label, THEME["text"])
        return f'<span class="grade" style="--tone:{color}"><b>{grade}</b> {label}</span>'

    risk = card["risk"]
    risk_color = {"Low": THEME["emerald"], "High": THEME["rose"]}.get(risk, THEME["text"])
    factors = "".join(f'<div><small>{name}</small>{grade_badge(grade)}</div>'
                      for name, grade in factor_columns(card))
    verdict = valuation_color((data.get("canonical_metrics") or {}).get("upside"))
    tones = {"Current Share Price": THEME["text"], "Estimated Fair Value": THEME["text"]}
    if card["quote"]["Estimated Fair Value"] == "N/A":
        tones["Estimated Fair Value"] = THEME["muted"]
    context = {"Current Share Price": share_price_context(data)}
    if card["stance_label"]:
        context["Verdict"] = f'<small class="ei-range">{escape(card["stance_label"])}</small>'
    figures = "".join(f'<div><small>{label}</small><strong style="--tone:{tones.get(label, verdict)}">{escape(value)}</strong>'
                      f'{context.get(label, "")}</div>' for label, value in card["quote"].items())
    head = f"""
      <div class="ei-head"><strong>Executive scorecard</strong>
        <div>Composite {grade_badge(card['composite'])}</div>
        <div>Price risk <b style="--tone:{risk_color}">{risk}</b></div>
      </div>
      <div class="ei-grid ei-quote">{figures}</div>{value_rule_html(data)}"""
    if not quote:
        head = ""
        factors += f'<div><small>Price risk</small><b style="color:{risk_color}">{risk}</b></div>'
    rows = ""
    for factor, label, observed, thresholds in card["details"]:
        unit = "" if label == "Negative beta" else "%"
        reading = "N/A" if observed is None else f"{observed:z.2f}{unit}"
        limits = "".join(f"<td>{n}{unit}</td>" for n in thresholds)
        rows += f"<tr><td>{factor} · {label}</td><td>{reading}</td>{limits}</tr>"
    return f"""
    <section class="ei-card" aria-label="Executive Scorecard">{head}
      <div class="ei-grid ei-factors">{factors}</div>
      <details><summary>How grades and price risk are calculated</summary>
        {NOTE} We score F, D, C, B and A from 0 to 4 and round each average to the nearest grade, with ties up.
        The table shows minimums for each grade. Below D earns F. Stability reverses beta so lower beta scores higher.
        <table><thead><tr><th>Input</th><th>Observed</th><th>D</th><th>C</th><th>B</th><th>A</th></tr></thead>
        <tbody>{rows}</tbody></table>
        Beta below 0.85 means Low risk, 0.85 through 1.35 means Medium and above 1.35 means High.
        A 52-week low at least 65% below the high raises risk one level, capped at High.
        When beta is missing, annualized volatility below 25% means Low, 25% through 45% means Medium and above 45% means High.
        Without enough daily prices we use the 52-week range. N/A means there is not enough price history. {escape(card['risk_basis'])}
      </details>
    </section>"""


def executive(data, report, analyst, fii_summary=None, insider_filings=None):
    """Four pillars that answer "should I care, and why?", then the working behind them in closed sections."""
    data = prepare_snapshot(data)
    valuation, metrics = data["headline"], data["canonical_metrics"]
    price, _, fair, _, _, _, note = _entry_targets(data, valuation)
    valid = price and price > 0 and fair and fair > 0
    label = header_archetype(report.get("archetype"), data.get("sector"))
    ticker = data["ticker"]
    quote_bar(data, (data.get("sector"), label), repeats=True)

    with st.container(key="overview_verdict", gap="small"):
        st.html(verdict_card(data))
        # Filled once the news and filings are read, because the thesis names their main risk.
        thesis = st.container(key="overview_thesis", gap="small")
        toolbar = st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center")
    with st.container(key="pillar_quality", gap="small"):
        quality_card(data)
    matrix = st.container(key="pillar_matrix", gap="small")
    with matrix, st.spinner("Reading recent news and filings…"):
        scan, peers = st.session_state.get(f"annual_scan_{ticker}"), rival_scorecard(data)
        funds = fii_summary if fii_summary is not None else cached_fii(ticker, data.get("shares_outstanding"))
        insider = insider_filings() if insider_filings else cached_insider_filings(ticker, date.today())
        rivals = [{key: row.get(key) for key in ("Ticker", "Company")} for row in data["peers"].to_dict("records")]
        # The PDF reads the same points from the snapshot.
        data["business_signals"] = cached_business_signals(ticker, data.get("name"), data.get("news") or [], rivals,
                                                           data.get("filing_excerpts") or {})
        context = dict(peer_summary=peers, risk_diff_result=scan, insider_summary=insider, fii_summary=funds,
                       risk_themes=cached_risk_themes(ticker))
        swot = build_swot_analysis(data, **context)
    with thesis:
        executive_thesis(data, swot)
        with st.expander("My note · This session only"):
            thesis_note(ticker)
    with matrix:
        case_cards(swot)
        signal_note(data["business_signals"])
    with st.container(key="pillar_money", gap="small"):
        smart_money_card(insider, with_ownership(funds, data))

    with toolbar:
        research_status(data, scan or {}, peers)
        with st.popover("Export Report", icon=":material/download:"):
            report_date = datetime.now(ZoneInfo("America/New_York")).date()
            pdf_button(data, report_date, context, type="secondary", icon=":material/download:",
                       help="Downloads a formatted executive PDF briefing with risks, consensus, and valuation.",
                       width="content", on_click="ignore")

    with st.container(key="pillar_details", gap="small"):
        st.html('<h3 class="module-heading">Details behind the verdict</h3>')
        with st.expander(module_label("Scorecard and fair value workings", f"Composite {scorecard(data)['composite']}")):
            st.html(scorecard_html(data, quote=False))
            valuation_popovers(valuation, data.get("currency"), metrics["stance_label"], thesis_stance(data)["split"])
        with st.expander("Financial health and cash flow"):
            health_cards(data, report, analyst)
            health_groups(data["forensics"])
        if analyst:
            with st.expander("Price chart and forensic scorecard"):
                forensic_view(data, analyst)
                st.write(report["summary"])
                st.write(report["timing"])

    summary = business_overview(data.get("business_summary") or data.get("business_profile"))
    if len(summary) > 360:
        summary = summary[:359].rsplit(" ", 1)[0].rstrip(",.") + "…"
    metadata = (("Sector", data.get("sector")), ("Industry", data.get("industry")),
                ("Employees", fmt(data.get("employees"), decimals=0)), ("HQ", data.get("hq")))
    strip = " · ".join(f"<b>{key}</b> {escape(value or 'N/A')}" for key, value in metadata)
    details = f'<section class="thesis">{escape(summary or "Business overview unavailable.")}<br><small>{strip}</small>'
    if not valid:
        details += f"<br><small>{escape(note)}</small>"
    return details + "</section>"


def signal_note(signals):
    """Say where the qualitative points come from and which words are ours."""
    if signals["points"]:
        badge = ai_badge(signals["source"], "Selected by Gemini")
        st.html(f'<small style="color:{THEME["muted"]}">{badge}Points ending in “Watch…” quote news or '
                'filings. The “Watch” notes are ours.</small>')


def health_cards(data, report, analyst):
    valuation, metrics = data["headline"], data["canonical_metrics"]
    f = dict(data["forensics"], accrual_flag=metrics["cash_flow_strength"])
    health_tone, cash_tone, zone_tone = quality_tones(f)
    if analyst:
        with st.container(key="telemetry"):
            for col, (label, value) in zip(st.columns(6), report["analyst_metrics"].items()):
                suffix, decimals, help_text = METRIC_GUIDE[label]
                if label == "Altman Z-Score":
                    col = col.container(key=f"tone_{zone_tone}_telemetry")
                col.metric(label, fmt(value, suffix, decimals), help=help_text)
    health = f"{f['piotroski_passed']} / {f['piotroski_assessed']}" if f["piotroski_assessed"] else "N/A"
    if analyst:
        health_tag = None
        kpis = st.container(horizontal=True, gap="small")
    else:
        health_tag = kpi_statuses(f, valuation["upside"])[0]
        kpis = st.container(key="plain_kpis", horizontal=True, gap="small")
    a = kpis.container(key=f"tone_{health_tone}_health", gap="small")
    a.metric("Financial Health", health,
             delta=health_tag, delta_color="off")
    strength = f["accrual_flag"] or "N/A"
    if not analyst and strength == "Accrual-heavy":
        strength = "Cash trails profit"
    b = kpis.container(key=f"tone_{cash_tone}_cash", gap="small")
    b.metric("Cash Flow Strength", cash_label(strength))
    kpi_popovers((a, b), f, metrics, valuation, strength, data.get("currency"))


def dcf_money(value, currency, abbreviated=False):
    return fmt_currency(value, "$" if currency == "USD" else (currency or "") + " ", compact=abbreviated)


def dcf_sensitivity(data, growth, wacc, terminal, analyst):
    grid = build_dcf_sensitivity_grid(data, growth, wacc, terminal)
    prices = grid["implied_prices"]
    if not analyst:
        prices = [[v if v is not None and v > 0 else None for v in row] for row in prices]
    labels = [[dcf_money(value, data["currency"]) if value is not None else "N/A"
               for value in row] for row in prices]
    st.markdown("**How rates change the estimated share price**")
    st.caption(f"Growth starts at {growth:z.1%} and reaches the long-term rate in year 5. The center uses your settings. "
               "N/A means the rate is outside the allowed range. "
               "Green means above the current price and rose means below it.")
    fig = go.Figure(go.Heatmap(
        x=grid["terminal_growth_labels"], y=grid["wacc_labels"],
        z=prices, zmid=data["price"], customdata=grid["upside_pct"],
        colorscale=[[0, THEME["rose"]], [.5, "#D4D4D8"], [1, THEME["emerald"]]],
        text=labels, texttemplate="%{text}", textfont=dict(color=THEME["canvas"], size=12),
        hovertemplate=("Required return %{y} · Yearly growth from year 5 %{x}<br>Implied price %{text}"
                       "<br>Upside / downside %{customdata:+.2f}%<extra></extra>"),
        hoverongaps=False, showscale=False, xgap=3, ygap=3,
    ))
    for i, row in enumerate(prices):
        for j, value in enumerate(row):
            if value is None:
                fig.add_annotation(x=grid["terminal_growth_labels"][j], y=grid["wacc_labels"][i],
                                   text="N/A", showarrow=False)
    fig.update_layout(
        paper_bgcolor=THEME["card"], plot_bgcolor=THEME["card"],
        font=dict(color=THEME["muted"], family=CHART_FONT, size=12),
        hoverlabel=dict(bgcolor=THEME["card_hover"], font_color=THEME["text"]),
        xaxis=dict(title="Long-term growth", type="category", fixedrange=True),
        yaxis=dict(title=dict(text="Required return", standoff=4), type="category", autorange="reversed", fixedrange=True),
        height=380, margin=dict(l=64, r=4, t=12, b=70),
    )
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
    st.caption(f"First-year growth is capped at {growth_ceiling(data):z.0%} and moves in four equal steps to the long-term rate by year 5. "
               "We work out what future cash is worth today, add cash on hand, subtract debt and divide by the number of shares. "
               "A higher required return lowers the estimate. Smaller or riskier companies usually need a higher return.")


def analyst_safety(fair, currency):
    st.container(key="entry_price").metric(
        SAFETY_LABEL, starter_price(safety_price(fair), currency), help=SAFETY_HELP,
        delta=SAFETY_MATH if fair is not None else None, delta_color="off")


def preset_rates(data):
    growth, wacc, terminal = default_dcf_rates(data)
    return {
        "Conservative": (growth - .03, wacc + .01, terminal),
        "Base Case": (growth, wacc, terminal),
        "Optimistic": (min(growth_ceiling(data), growth + .03),
                       max(wacc_floor(data), wacc - .005), terminal),
    }


def apply_preset(prefix, presets):
    selected = st.session_state[prefix + "preset"] or "Base Case"
    for key, rate in zip(("growth", "wacc", "terminal"), presets[selected]):
        st.session_state[prefix + key] = round(rate * 100, 8)


def comparison_card(valuation, currency, label="Estimated fair value", rule="", split=False):
    """The estimate and its gap to today's price, above the 52-week rule. The quote bar carries the price."""
    gap = valuation["valuation_gap_pct"]
    change = ""
    if gap is not None:
        direction = "upside" if gap > 0 else "downside" if gap < 0 else "at fair value"
        change = f'<b style="color:{call_color(valuation["upside"], split)}">{signed_percent(100 * gap)} {direction}</b>'
    st.html(f"""
    <section class="ei-card" aria-label="{escape(label)}">
      <div class="estimate-head"><small>{escape(label)}</small>
        <strong>{escape(starter_price(valuation["fair"], currency))}</strong>{change}
        <small>{escape(agreement_text(valuation, lambda value: starter_price(value, currency)))}</small></div>{rule}
    </section>""")


def blend_html(valuation, currency, analyst):
    """Each model's value with its weight, in the wording and precision of blend_lines."""
    weights, inputs = blend_lines(valuation, currency, exact=analyst)
    weights = weights.removeprefix("Effective weights").strip().split("   /   ")
    inputs = inputs.removeprefix("Inputs").strip().split("   ·   ")
    cells = ""
    for weight, value in zip(weights, inputs):
        name, _, share = weight.partition(" ")
        cells += f'<div><small>{escape(name)} · {escape(share)} weight</small><strong>{escape(value.partition(" ")[2])}</strong></div>'
    return f'<div class="blend">{cells}</div>'


def valuation_sensitivity(data, analyst):
    rates = valuation_inputs(data) if data.get("ticker") else None
    data = prepare_snapshot(data, rates=rates)
    valuation = data["headline"]
    currency = data.get("currency")
    result = valuation["dcf"]
    custom = rates is not None and any(abs(a - b) > 1e-8 for a, b in zip(rates, default_dcf_rates(data)))
    label = "Your custom estimate" if custom else "Estimated fair value"
    financial = is_financial(data.get("sector"), data.get("industry"))
    # Keep the controls available if a manual rate temporarily wipes out equity.
    adjustable = result["status"] == "ok" or not (financial or run_forward_dcf(data)["status"] != "ok")
    with st.container(key="valuation_estimate", gap="small"):
        valuation_note(valuation, lambda value: starter_price(value, currency))
        rule = value_rule_html(data, label, amounts=False)
        if valuation["fair"] is not None:
            comparison_card(valuation, currency, label, rule, thesis_stance(data)["split"])
        elif rule:
            st.html(f'<section class="ei-card">{rule}</section>')
        if valuation["fair"] is None and not adjustable:
            st.info("There is not enough information to estimate a fair price.")
    if adjustable:
        with st.container(key="pillar_assumptions", gap="small"):
            assumption_controls(data, valuation, currency)
    with st.container(key="pillar_blend", gap="small"):
        st.html('<h3 class="pillar-title">How the estimate is built</h3>')
        st.html(blend_html(valuation, currency, analyst))
        if valuation["split_note"]:
            st.markdown(valuation["split_note"])
        if valuation["divergence_note"]:
            st.markdown(_currency_text(valuation["divergence_note"]))
        notes = [capex_note(data, result), *valuation["weight_notes"], *valuation["dcf_flags"]]
        if valuation["reduced_comps"] or not valuation["components"][1]["value"]:
            notes.append(valuation["components"][1]["note"])
        if analyst:
            base = "peers and analysts weighted equally" if valuation["reduced_comps"] else "40% DCF, 40% Comps and 20% Consensus"
            notes.append(f"Weights start from {base}. {WEIGHTING_RULE}")
        for note in filter(None, notes):
            st.caption(_currency_text(note))
        if not adjustable:
            if financial:
                reason = "For financial firms, lending and borrowing are part of daily business, so we use earnings instead of cash flow."
            elif (forward_fcf(data) or 0) <= 0:
                reason = "Without positive free cash flow to project, we use expected earnings instead."
            else:
                reason = result["message"] + " We use earnings when available."
            st.caption(reason + " These scenarios are separate from the blended fair value.")
            with st.container(key="case_metrics"):
                for col, case in zip(st.columns(3), ("Bear", "Base", "Bull")):
                    col.metric(case, starter_price(valuation["cases"].get(case), currency))
            return
        with st.expander("10-year math and advanced settings"):
            growth, wacc, terminal = valuation["rates"]
            st.slider("Long-term growth", 2.5, 3., step=.05, format="%.2f%%", key=data["ticker"] + "_forward_terminal")
            if result["status"] != "ok":
                st.info(result["message"])
                return
            st.caption(_currency_text(dcf_inputs_line(data, result)))
            analyst_safety(valuation["fair"], currency)
            projection_details(data, result, analyst, growth, wacc, terminal)


def assumption_controls(data, valuation, currency):
    """Presets and sliders. The estimate they change sits directly above."""
    prefix, result = data["ticker"] + "_forward_", valuation["dcf"]
    presets = preset_rates(data)
    active = next((name for name, rates in presets.items()
                   if all(abs(a-b) < 1e-8 for a, b in zip(rates, valuation["rates"]))), None)
    st.html('<h3 class="pillar-title">Test the assumptions</h3>')
    st.session_state[prefix + "preset"] = active
    st.segmented_control("Choose assumptions", list(presets), key=prefix + "preset",
                         on_change=apply_preset, args=(prefix, presets), width="stretch",
                         label_visibility="collapsed")
    for key, rate in zip(("growth", "wacc", "terminal"), valuation["rates"]):
        st.session_state[prefix + key] = round(rate * 100, 8)
    left, right = st.columns(2, gap="large")
    with left:
        st.slider("Cash growth in year 1", -8., round(growth_ceiling(data)*100, 2),
                  step=.01, format="%.2f%%", key=prefix + "growth")
        st.caption("Growth moves toward the long-term rate each year until year 5.")
    with right:
        st.slider("Your target return (risk level)", round(wacc_floor(data)*100, 2), 12.5,
                  step=.01, format="%.2f%%", key=prefix + "wacc")
        st.caption("Higher target return = you demand a cheaper price today.")
    if result["status"] != "ok" or valuation["fair"] is None:
        st.info(result.get("message") or "No fair value available for these settings.")

    implied = solve_implied_growth_rate(data)
    if implied is None:
        message = "Today’s price falls outside the model’s −10% to +45% annual growth range."
    else:
        trend = "shrink" if implied < 0 else "grow"
        message = f"The base cash-flow model implies cash profits would {trend} about {abs(implied):z.1%} in year 1."
    st.html(f'<div class="market-note"><b>What the market is pricing in</b> · {message}</div>')


def projection_details(data, result, analyst, growth, wacc, terminal):
    currency = data["currency"]
    st.markdown(f"**What belongs to shareholders** · {currency}")
    kpi_rows([(label, dcf_money(result[key], currency, abbreviated=True)) for label, key in (
        ("Business value", "enterprise_value"), ("+ Cash", "total_cash"),
        ("− Total debt", "total_debt"), ("= Value for shareholders", "equity_value"))])

    st.markdown("**10-year projected cash flow**")
    with st.container():
        frame = result["projections"].copy()
        for column in ("Projected FCF", "Present Value of FCF"):
            frame[column] = frame[column].map(lambda v: fmt_signed_currency(v, currency))
        frame["Growth"] = frame["Growth"].map("{:z.2%}".format)
        frame["Discount Factor"] = frame["Discount Factor"].map("{:.4f}".format)
        frame = frame.rename(columns={"Projected FCF": "Expected free cash flow",
                                      "Present Value of FCF": "Value today", "Discount Factor": "Share worth today"})
        st.dataframe(frame, hide_index=True, width="stretch")
    dcf_sensitivity(data, growth, wacc, terminal, analyst)


def _currency_text(value):
    return re.sub(r"(?<!\\)\$", lambda _: r"\$", str(value))


REVENUE_BAR = "#6F8299"
# One muted hue per cost. Profit stays the lightest, so a thin margin is easy to find.
SALES_COLORS = {
    "Making the product": "#3F74BF", "Research & new products": "#C08A3E",
    "Running the business": "#3AA38A", "Taxes, interest & other": "#A8669A",
    "Operating costs & taxes": "#3F74BF", "Profit kept": THEME["text"],
}


def sales_card(data):
    result = build_dollar_of_sales_breakdown(data)
    mode = result["mode"]
    name = escape(str(data.get("name") or data.get("ticker") or "The company"))
    if mode == "unavailable":
        st.caption("The latest annual figures are incomplete, so a sales breakdown isn’t available.")
        return
    parts = []
    if mode == "loss":
        spent, loss = result["spent_per_dollar"], result["loss_per_dollar"]
        summary = (f"For every $1.00 in sales, {name} spent ${spent:.2f} and lost ${loss:.2f}."
                   if loss else f"{name} broke even, spending $1.00 for every $1.00 in sales.")
        parts = [("Sales", 1 / spent, "$1.00", REVENUE_BAR)]
        if loss:
            parts.append(("Loss", loss / spent, f"${loss:.2f}", THEME["rose"]))
    elif mode == "excess":
        summary = (f'{name} reported ${result["profit_kept"]:.2f} of net income per $1.00 in sales. '
                   'Profit exceeded sales, so it cannot be shown as a share of sales.')
    else:
        segments = result["segments"]
        # Preserve rounded net profit and reconcile fractional cents across costs.
        cents = [round(s["amount"] * 100) for s in segments]
        while sum(cents) != 100:
            step = 1 if sum(cents) < 100 else -1
            index = max(range(len(cents) - 1),
                        key=lambda i: step * (100 * segments[i]["amount"] - cents[i]))
            cents[index] += step
        for segment, value in zip(segments, cents):
            label = segment["label"]
            amount = f"${value / 100:.2f}" if value else "under $0.01"
            parts.append((label, segment["amount"], amount, SALES_COLORS[label]))
        summary = ""  # The key below already gives every share, profit included.

    bars, legend = [], []
    for label, fraction, amount, color in parts:
        bars.append(f'<span style="width:{fraction*100:z.8f}%;background:{color}"></span>')
        text = color if label == "Loss" else "var(--text)"
        legend.append(f'<span><i style="background:{color}"></i>{escape(label)} · '
                      f'<b style="color:{text}">{amount}</b></span>')
    st.html(f"""
        <section class="sales-card">
          <h3 class="pillar-title">Where every $1.00 of sales goes</h3>
          {f"<p>{summary}</p>" if summary else ""}
          <div class="sales-bar" aria-hidden="true">{''.join(bars)}</div>
          <div class="sales-key">{''.join(legend)}</div>
        </section>""")


def ratio_tooltip(label, value):
    """Return the per-dollar meaning and a rough benchmark for the same card."""
    value = number(value)
    if value is None or (label == "Forward P/E" and value <= 0):
        return ("Data unavailable in the latest filing.",)

    multiple = label in ("Debt / Equity", "Forward P/E")
    amount = abs(value) if multiple else abs(value) / 100
    dollars = "under $0.01" if 0 < amount < .005 else fmt_currency(amount)
    if label == "Operating Margin":
        verb = "Loses" if value < 0 else "Keeps"
        return (f"{verb} {dollars} per $1 of sales after operating costs.",
                "Above 15% is strong and below 5% is thin.")
    if label == "FCF Margin":
        verb = "Burns" if value < 0 else "Generates"
        return (f"{verb} {dollars} in free cash per $1 of sales.",
                "Above 10% is strong and below 5% is thin.")
    if label == "ROE":
        verb = "Loses" if value < 0 else "Earns"
        return (f"{verb} {dollars} per $1 of shareholder equity.",
                "Strong above 15%, weak below 10% (debt can boost ROE).")
    if label == "Debt / Equity":
        if value < 0:
            return ("Negative equity makes this ratio hard to interpret.",)
        return (f"Uses {dollars} of debt per $1 of equity.",
                "Conservative <1.0x, heavy >2.0x (banks run higher).")
    if label == "Forward P/E":
        return (f"Shares cost {dollars} per $1 of expected earnings.",
                "Cheap below 15x, pricey above 25x for similar growth.")


def core_ratios(data, row):
    ratios = core_ratio_values(data, row)
    cells = []
    for label, value in ratios:
        value = number(value)
        color = THEME["muted" if value is None else "rose" if value < 0 else "text"]
        display = format_peer_ratio(value, label)
        lines = [escape(line) for line in ratio_tooltip(label, value)]
        tip = " ".join(lines)
        if label == "ROE":
            tip, lines = tip + " Uses the last 12 months.", [*lines, "Uses the last 12 months."]
        content = lines[0] + "".join(f"<small>{line}</small>" for line in lines[1:])
        cells.append(f'<div>{label} <span class="ratio-help" tabindex="0" aria-label="{tip}">?'
                     f'<span role="tooltip">{content}</span></span><b style="color:{color}">{display}</b></div>')
    st.markdown("**Core ratios** · " + fiscal(row))
    st.html('<div class="ratio-strip">' + "".join(cells) + '</div>')


def period_controls(data):
    quarters = data.get("quarterly_financials") or []
    annual = data.get("financials") or []
    mode = st.segmented_control("Reporting period", ["Annual", "Quarterly"],
                                default="Annual" if annual or displayed_ttm(data) or not quarters else "Quarterly",
                                disabled=not quarters, label_visibility="collapsed",
                                key=f"period_{data['ticker']}")
    quarterly = mode == "Quarterly"
    periods = statement_periods(data, quarterly)
    if quarterly and quarters:
        latest = quarters[0]
        caption = f"Calendar quarters through {quarter_label(latest)} ({latest['fiscal_date']})"
    elif any(label.startswith("TTM") for label in periods):
        latest = displayed_ttm(data)
        caption = f"Completed fiscal years + rolling TTM through {quarter_label(latest)} ({latest['fiscal_date']})"
        if data.get("period_notes"):
            caption += " · " + " · ".join(data["period_notes"])
    elif annual:
        caption = f"Completed fiscal years through {annual[0].get('fiscal_date') or 'unknown date'} · Current TTM unavailable"
        if quarters:
            caption += f" · Latest quarter {quarters[0]['fiscal_date']}"
    else:
        caption = ""
    return periods, caption


@st.fragment
@section_guard("Financial history")  # A fragment reruns alone, outside the page's own guard.
def financial_history(data):
    """The trend chart and the full statements. One period control drives both."""
    currency = data.get("financial_currency") or data.get("currency")
    with st.container(key="financial_trend", gap="small"):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.html('<h3 class="pillar-title">Revenue and profit</h3>', width="content")
            periods, caption = period_controls(data)
        if periods:
            trend_charts(periods, currency)
        else:
            st.caption("No financial statements available.")
        if caption:
            st.caption(caption)
    if periods:
        with st.expander("Financial statements"):
            statement_cards(data, periods)


def money_axis(values, unit):
    """Round axis ticks labelled in the same T, B and M units as the figures."""
    values = [v for v in values if v is not None]
    low, high = min(0, *values), max(0, *values)
    if low == high:
        return {}
    rough = (high - low) / 4
    scale = 10 ** math.floor(math.log10(rough))
    step = next(n * scale for n in (1, 2, 2.5, 5, 10) if n * scale >= rough * .999)
    ticks = [i * step for i in range(math.floor(low / step), math.ceil(high / step) + 1)]
    labels = [re.sub(r"\.0+(?=[A-Z]?$)", "", fmt_currency(v, unit, compact=True)) for v in ticks]
    return dict(tickmode="array", tickvals=ticks, ticktext=labels)


def trend_charts(periods, currency):
    dates = list(reversed(periods))
    years = [periods[label] for label in dates]
    unit = "$" if currency == "USD" else (currency or "") + " "
    fig, plotted = go.Figure(), []
    for name, key in (("Revenue", "revenue"), ("Net profit", "net_income")):
        values = [number(y.get(key)) for y in years]
        if all(v is None for v in values):
            continue
        plotted += values
        # Green is a profit and rose a loss. The sign in the label says the same.
        colors = [THEME["rose"] if v is not None and v < 0 else THEME["emerald"] for v in values]
        labels = trend_amounts(values, unit)
        fig.add_bar(x=dates, y=values, name=name,
                    marker_color=REVENUE_BAR if name == "Revenue" else colors,
                    text=[label if label != "N/A" else "" for label in labels],
                    textposition="outside", cliponaxis=False, textfont_color=THEME["text"],
                    hovertemplate="%{text}<extra>%{fullData.name}</extra>")
    if fig.data:
        fig.update_xaxes(type="category", showgrid=False, tickangle=0, tickvals=dates,
                         ticktext=[label.replace(" (", "<br>(") for label in dates])
        fig.update_yaxes(**money_axis(plotted, unit))
        # Hide bar labels that would shrink below caption size on phones. The tooltip and statements keep them.
        fig.update_layout(height=320, bargap=.36, bargroupgap=.08, margin=dict(t=24, b=40, l=56, r=4),
                          legend=dict(orientation="h", y=-.2), hovermode="x unified",
                          uniformtext=dict(minsize=12, mode="hide"))
        chart(fig)


def case_cards(groups):
    st.subheader("Key risks & opportunities")
    columns = {"bull": "", "bear": ""}
    for key, points in groups.items():
        tone = "bull" if key in ("strengths", "opportunities") else "bear"
        items = "".join(f"<li><b>{escape(lead)}</b> — {escape(body)}</li>" for lead, body in points)
        body = f"<ul>{items}</ul>" if items else "<small>Insufficient evidence</small>"
        empty = "" if items else " case-empty"
        columns[tone] += f'<article class="case-group case-{tone}{empty}"><strong>{key.title()}</strong>{body}</article>'
    st.html('<div class="case-panel">' + "".join(
        f'<div class="case-column">{groups_html}</div>' for groups_html in columns.values()) + '</div>')


def module_label(title, preview):
    if is_missing(preview) or str(preview).strip().lower() in ("", "n/a", "unknown", "—"):
        return title
    return _currency_text(f"{title} · {str(preview).strip()}")


def news_age(published):
    unit = "s" if isinstance(published, (int, float)) else None
    stamp = pd.to_datetime(published, unit=unit, utc=True, errors="coerce")
    if pd.isna(stamp):
        return "Date unavailable"
    seconds = (pd.Timestamp.now(tz="UTC") - stamp).total_seconds()
    for interval, label in ((86400, "d"), (3600, "h"), (60, "m")):
        if seconds >= interval:
            return f"{int(seconds // interval)}{label} ago"
    return "Just now"


def news_table(rows):
    lines = []
    for row in rows:
        title = escape(row.get("title") or row.get("summary") or "Headline unavailable")
        url = row.get("url")
        if isinstance(url, str) and url.lower().startswith(("https://", "http://")):
            title = f'<a href="{escape(url)}" target="_blank" rel="noopener noreferrer">{title}</a>'
        source = escape(str(row.get("source") or "Source unavailable"))
        lines.append(f'<div class="news-item">{title}<small>{source} · {news_age(row.get("published"))}</small></div>')
    st.html("".join(lines))


def latest_news(ticker, rows):
    with st.container(key="overview_news", gap="small"):
        if not rows:
            st.caption("No recent headlines available.")
            return
        summarize = st.button("Summarize key takeaways", icon=":material/auto_awesome:")
        news_takeaways(ticker, rows[:3], summarize)
        news_table(rows[:4])
        if len(rows) > 4:
            with st.expander("View more headlines"):
                news_table(rows[4:])


def news_takeaways(ticker, rows, summarize):
    cache = st.session_state.setdefault("news_summaries_v2", {})
    key = (ticker, tuple(row.get("url") or "" for row in rows))
    if summarize and key not in cache:
        with st.spinner("Summarizing the latest news..."):
            cache[key] = summarize_news_articles(ticker, rows)
    if key not in cache:
        return
    result = cache[key]
    tone, bullets = result["tone"], result["bullets"]
    if not bullets:
        st.caption("No readable article text or previews available.")
        return
    color = tone_color({"Positive": "emerald", "Negative": "rose"}.get(tone))
    coverage = escape(result["coverage_note"])
    items = "".join(f"<li>{escape(line)}</li>" for line in bullets)
    st.html(f"""
        <div class="news-summary">
          <strong>Overall News Tone</strong>
          <span class="tag" style="color:{color};margin-left:8px">{tone}</span>
          <ul style="padding-left:16px;margin:12px 0">{items}</ul>
          <small style="color:{THEME['muted']}">{ai_badge(result.get("source"))}{coverage}</small>
        </div>""")


def business_modules(data, report, details, analyst):
    signal = report["street_vs_insider"]
    target = number(signal.get("mean_target"))
    average = f'Avg {starter_price(target, data.get("currency"))}' if target and target > 0 else None
    with st.expander(module_label("Wall Street targets and insider activity", average)):
        _street_cards(data, signal, analyst)
    with st.expander("Company overview and growth outlook"):
        if details:  # Empty when the executive summary failed to load.
            st.html(details)
        business_model(report)


def financials(data):
    with st.container(key="financial_sections", gap="small"):
        financial_history(data)
        with st.expander("Piotroski financial health checklist"):
            piotroski_card(data["forensics"], data.get("financial_currency") or data.get("currency"),
                           data.get("financials") or [])
        if data["issues"]:
            st.caption(_currency_text("Data coverage · " + " · ".join(data["issues"])))


def sales_and_ownership(data, report, analyst, fii_summary):
    sales_card(data)
    year = reporting_year(data)
    if year is not next(iter(data["financials"]), year):
        st.caption(f"Based on {fiscal(year)}, the latest complete annual report.")
    with st.container(key="pillar_ownership", gap="small"):
        with section_guard("Insider and fund activity"):
            stakeholder_moves(data["ticker"], analyst, with_ownership(fii_summary, data))
        holders = len(data["institutions"]) + len(data["funds"])
        with st.expander(module_label("Institutional and fund holders", f"{holders} records" if holders else None)):
            ownership(data, report)


def business_model(report):
    insights = report["qualitative_story"]
    model = insights["business_model"]
    future = insights["future_opportunities"]
    earns, growth = st.columns(2, gap="medium")
    with earns:
        st.markdown("**How it makes money**")
        st.markdown(_currency_text(model["headline"]))
        for label, key in [("What customers pay for", "revenue_engine"), ("Staying power", "competitive_moat")]:
            st.markdown(_currency_text(f"- **{label}** — {model[key]}"))
    with growth:
        st.markdown("**What could drive growth**")
        for item in future["items"]:
            st.markdown(_currency_text(f"- **{item['title']}** — {item['detail']}"))
        st.markdown(_currency_text(f"- **Watch for** — {future['key_watchout']}"))


def health_groups(facts):
    """How the financial health tests split by topic, as one plain line."""
    checks = list(facts["piotroski_criteria"].values())
    groups = []
    for title, group in (("Profitability", checks[:4]), ("Cash and debt", checks[4:7]),
                         ("Efficiency", checks[7:])):
        passed = group.count(True)
        if None in group:
            status, color = "Incomplete", THEME["muted"]
        elif passed == len(group):
            status, color = "Strong", THEME["emerald"]
        elif passed:
            status, color = "Mixed", THEME["text"]
        else:
            status, color = "Weak", THEME["rose"]
        groups.append(f'<span>{title} <b style="color:{color}">{status}</b></span>')
    st.html(f'<div class="health-groups">{"".join(groups)}</div>')


def price_chart(data):
    prices = data["price_action"]["history"]
    if prices.empty:
        st.caption("Daily prices unavailable.")
    else:
        fig = go.Figure()
        for key, color, dash in (("Close", THEME["text"], "solid"), ("SMA 50", THEME["steel"], "solid"),
                                 ("SMA 200", THEME["steel"], "dash")):
            fig.add_scatter(x=prices.index, y=prices[key], name=key, mode="lines", line=dict(color=color, dash=dash))
        chart(fig, "1-year adjusted price, SMA 50 and SMA 200", data["currency"], title_size=14)


def forensic_view(data, analyst):
    price_chart(data)
    f = data["forensics"]
    latest = data["financials"][0] if data["financials"] else {}
    st.caption(" · ".join([
        f"Market cap {fmt(data['market_cap'], decimals=0)} {data['currency'] or ''}".strip(),
        f"RSI 14 {fmt(data['price_action']['rsi14'], decimals=1)}",
        f"52-week drawdown {fmt(data['price_action']['drawdown_pct'], '%', 1)}",
    ]))
    zone = f["altman_zone"]
    altman = zone if zone == "N/A (Sector Excluded)" else fmt(f["altman_z"])
    values = [
        ("Altman Z-Score", altman, None if altman == zone else zone or "Unavailable",
         "Estimates financial distress risk for eligible companies.",
         "Z = 1.2 × working capital/assets + 1.4 × retained earnings/assets + 3.3 × EBIT/assets "
         "+ 0.6 × market equity/liabilities + revenue/assets. Financial companies are excluded."),
        ("Accrual quality", fmt(f["accrual_ratio"]), f["accrual_flag"] or "Unavailable",
         "Shows how much reported profit is supported by operating cash flow.",
         "Accruals = (net income − operating cash flow) ÷ total assets."),
        ("True debt-to-equity", fmt(latest.get("true_debt_to_equity"), "×"), None,
         "Compares what the company owes in debt with shareholders’ equity.",
         "Total debt ÷ stockholders’ equity."),
        ("R&D intensity", fmt(latest.get("rd_intensity_pct"), "%"), "Latest fiscal year",
         "Shows how much of each revenue dollar goes to research and development.",
         "Research and development expense ÷ revenue × 100."),
    ]
    _, cash_tone, zone_tone = quality_tones(f)
    tones = {"Altman Z-Score": zone_tone, "Accrual quality": cash_tone}
    with st.container(key="forensic_metrics"):
        for card, (label, value, detail, beginner_help, analyst_help) in zip(st.columns(len(values)), values):
            if label in tones:
                card = card.container(key=f"tone_{tones[label]}_detail_{label.split()[0]}")
            with card:
                st.metric(label, value, help=analyst_help if analyst else beginner_help)
                if detail:
                    st.caption(_currency_text(detail))


def _street_cards(data, signal, analyst):
    st.markdown(_currency_text(signal["takeaway"]))
    street, insider = st.columns(2, gap="medium")
    with street:
        upside = signal["upside_pct"]
        st.metric("Average price target", compact(signal["mean_target"], True))
        low, high = signal["target_range"]
        revisions = (f"{signal['upgrade_count']} upgrades · {signal['downgrade_count']} downgrades"
                     if signal["ratings_available"] else "None reported")
        kpi_rows([("Target vs. current price", "N/A" if upside is None else signed_percent(upside)),
                  ("Target range", f"{compact(low, True)} to {compact(high, True)}"),
                  ("Analysts covering the stock", fmt(signal["analyst_count"], decimals=0)),
                  ("Rating changes", revisions)])
    with insider:
        net = signal["net_open_market_value"]
        label = "Net insider buying" if net and net > 0 else "Net insider selling" if net else "Net insider activity"
        st.metric(label, fmt_signed_currency(net) if net is not None and signal["buy_count"] + signal["sell_count"] else "—")
        kpi_rows([("Named insiders", f"{signal['buyer_count']} buyers · {signal['seller_count']} sellers"),
                  ("Open-market buys", f"{signal['buy_count']} ({compact(signal['buy_value'], True)})"),
                  ("Open-market sales", f"{signal['sell_count']} ({compact(signal['sell_value'], True)})"),
                  ("Grants, exercises, conversions and tax withholding", str(signal["routine_count"]))])
        st.markdown(_currency_text(f"**Trade spotlight** · {signal['top_move']}"))
    median = (data.get("analyst_targets") or {}).get("median")
    st.markdown("**Analyst rating revisions**")
    table(recent_activity(data, "ratings"), "No recent analyst revisions available.")
    st.caption(_currency_text(f"Trades and rating changes cover the last 180 days. Median target {compact(median, True)} "
                              f"in {data.get('currency') or 'an unknown currency'}."))


def rival_table(rows, columns, winners):
    source = rows[0].get("Ticker") if rows else None
    labels = {"Rev Growth YoY (%)": "Rev Growth (YoY %)", "Trailing P/E": "P/E Ratio",
              "EV/EBITDA": "EV / EBITDA"}
    headers = "".join(f'<th scope="col">{labels.get(key, key)}</th>' for key in columns)
    lines = []
    for index, row in enumerate(rows):
        cells = []
        for key in columns:
            text = format_peer_ratio(row.get(key), key)
            style = "winner" if peer_is_winner(rows, winners, key, index) else ""
            cells.append(f'<td><span class="{style}">{text}</span></td>')
        active = "active" if index == 0 else ""
        ticker = row.get("Ticker")
        label = escape(str(ticker or "N/A"))
        href = build_peer_link(ticker, source)
        if href:
            label = (f'<a class="peer-ticker-link" href="{escape(href)}" target="_self" '
                     f'title="Open {label} research brief">{label}<span class="peer-link-arrow">↗</span></a>')
        lines.append(f'<tr class="{active}"><th scope="row">{label}</th>{"".join(cells)}</tr>')
    return (f'<div class="rival-wrap"><table><thead><tr><th>Ticker</th>{headers}</tr></thead>'
            f'<tbody>{"".join(lines)}</tbody></table></div>')


def customize_peers(ticker, automatic=()):
    """Edit the current peers in place, whether they were chosen by the rules or by the user."""
    key, input_key, shown_key = f"custom_peers_{ticker}", f"peer_input_{ticker}", f"peer_shown_{ticker}"
    custom = st.session_state.get(key, [])
    current = list(custom or automatic)
    # Streamlit forbids writing a widget key after rendering it, so refresh the field first.
    if input_key not in st.session_state or st.session_state.get(shown_key) != current:
        st.session_state[input_key] = ", ".join(current)
        st.session_state[shown_key] = current
    with st.form(key=f"peer_form_{ticker}", enter_to_submit=True, border=False):
        field, left, right = st.columns([4, 1, 1], vertical_alignment="bottom")
        text = field.text_input("Up to four tickers, separated by commas", key=input_key,
                                help="Your list replaces the automatic peers. Reset restores them.")
        apply = left.form_submit_button("Apply", width="stretch")
        reset = right.form_submit_button("Reset", width="stretch")
    if apply or reset:
        selected = [] if reset else parse_custom_peers(ticker, text or "")
        if len(selected) > 4:
            st.warning("Choose up to four peers. The previous selection is still active.")
            return
        if not custom and selected == current:
            return  # Applying the untouched automatic list should not turn it into a manual one.
        st.session_state[key] = selected
        st.session_state.pop(shown_key, None)
        if selected:
            # Allow an explicit retry after a partial or failed fetch.
            snapshot.clear(ticker, ",".join(selected))
        st.rerun()


def peer_screen_note(data, rows, columns, analyst):
    """Combine the exclusions behind the table medians and the rivals estimate."""
    exclusions, short = dict((data.get("headline") or {}).get("peer_exclusions") or {}), []
    for key in ("Trailing P/E", "EV/EBITDA"):
        if key in columns:
            kept, dropped = screen_peers(rows[1:], key)
            if dropped:
                exclusions[key] = dropped
                if len(kept) < 2:
                    short.append(key)
    return peer_exclusion_note(exclusions, short, analyst)


def peer_comparison(data, report, analyst):
    with st.container(key="pillar_peers", gap="small"):
        _peer_sections(data, report, analyst)


def _peer_sections(data, report, analyst):
    rows, columns, winners = rival_scorecard(data)
    st.html('<h3 class="pillar-title">Peer snapshot</h3>')
    st.markdown(_currency_text(peer_snapshot(rows, columns)))
    custom = st.session_state.get(f"custom_peers_{data['ticker']}", [])
    if custom:
        loaded = [r["Ticker"] for r in rows[1:]]
        if loaded:
            st.caption(f"Showing custom peers: {', '.join(loaded)}")
        problems = data.get("peer_problems") or {}
        for symbol in custom:
            if symbol not in loaded:
                st.warning(problems.get(symbol) or f"Could not load data for '{symbol}'.")
    if data.get("peer_note") and data.get("peer_confidence") != "unavailable":
        st.caption(data["peer_note"] + ("" if custom else " Edit peers below."))
    with st.expander("Peer comparison table"):
        st.html(rival_table(rows, columns, winners))
        st.caption("Select a ticker to open its brief · Bold marks the best values · "
                   "Growth is the latest quarter vs. a year earlier · P/E is trailing")
        if note := peer_screen_note(data, rows, columns, analyst):
            st.caption(note)
        if note := reit_note(data):
            st.caption(note)
    with st.expander("Edit peers"):
        customize_peers(data["ticker"], [] if custom else [r["Ticker"] for r in rows[1:]])
    with st.expander("Peer scorecard"):
        table(pd.DataFrame(report["qualitative_story"]["peer_takeaway"]["scorecard_rows"]), hide_empty=True)
        fig = go.Figure()
        off_scale = []
        bank = is_financial(data.get("sector"), data.get("industry"))
        axis = "ROA (%)" if bank else "Operating Margin (%)"
        for row in rows:
            x, y = number(row.get(axis)), number(row.get("Forward P/E"))
            if not valid_peer_value(x, axis):
                continue
            if x is not None and y is not None and y > 0:
                ticker = row.get("Ticker") or "N/A"
                if y > 65:
                    off_scale.append(f"{ticker} {y:.1f}x")
                active = ticker == data["ticker"]
                color = THEME["gold" if active else "steel"]
                fig.add_scatter(x=[x], y=[min(y, 65)], name=ticker, mode="markers+text",
                                text=[f"<b>{ticker}</b>" if active else ticker], textposition="bottom center" if y > 55 else "top center",
                                cliponaxis=False, marker_size=20 if active else 10, zorder=int(active), showlegend=False,
                                hovertemplate=f"{ticker} · {y:.1f}x P/E<extra></extra>",
                                marker_color=color, textfont_color=color, marker_symbol="triangle-up" if y > 65 else "circle")
        if fig.data:
            xs = [trace.x[0] for trace in fig.data]
            pad = max(1, (max(xs) - min(xs)) * .2)
            fig.update_xaxes(title=axis, automargin=True,
                             range=[min(xs) - pad, max(xs) + pad])
            fig.update_yaxes(range=[min(0, min(t.y[0] for t in fig.data) - 3), 65], ticksuffix="x")
            basis = "return on assets" if bank else "annual margins"
            chart(fig, f"{data['ticker']} vs. peers · {basis}", "Forward P/E", title_size=14)
            if off_scale:
                st.caption("Above 65x · " + " · ".join(off_scale))
        else:
            st.caption("Peer comparison unavailable.")
        if report["quadrant"] != "Unclassified":
            st.markdown(f"**Position among peers** · {report['quadrant']}")
        details = data["peers"].drop(columns=["industryKey", "financial_institution"], errors="ignore")
        if bank:
            details = details.drop(columns=["Operating Margin (%)", "Debt / Equity"], errors="ignore")
        table(details, hide_empty=True)


def ownership(data, report):
    st.markdown(_currency_text(report["street_divergence"]))
    st.markdown("**Institutions (13F)**")
    institutions = data["institutions"]
    change = next((c for c in institutions if c.lower() in {"pctchange", "pct_change", "% change"}), None)
    if change:
        institutions = institutions.sort_values(change, ascending=False, key=lambda col: pd.to_numeric(col, errors="coerce"))
    table(institutions)
    st.markdown("**Mutual funds**")
    table(data["funds"])


def annual_links(filings):
    return " · ".join(
        f'<a href="{escape(f["url"])}" target="_blank" rel="noopener" title="Filed {escape(f["date"])}">'
        f'{escape(f.get("form", "10-K"))} · {escape(f["period"])}</a>' for f in filings)


def filing_translation(ticker, result):
    from risk_diff import _cards

    risks, bets = result["top_risks"], result["top_opportunities"]
    if not risks and not bets:
        return risks, bets
    # Prefer new disclosures, filling any remaining slots with expanded risks.
    ranked = sorted(result["changes"], key=lambda change: change["kind"] != "new")
    selected = _cards(ranked)
    texts = [[card["full_excerpt"] for card in group] for group in (selected, bets)]
    scan = json.dumps([[f["url"] for f in result["filings"]], texts])
    key = (ticker, hashlib.sha256(scan.encode()).hexdigest())
    cache = st.session_state.setdefault("filing_translations", {})
    if st.button("Translate to plain English", icon=":material/auto_awesome:", type="secondary") and (
            cache.get(key, {}).get("source", "fallback") == "fallback"):  # A failed try can be repeated.
        with st.spinner("Translating filing jargon..."):
            cache[key] = translate_10k_changes(ticker, *texts)
    if key not in cache:
        return risks, bets
    translation = cache[key]
    if st.toggle("Show original cards", key=f"original_{ticker}_{key[1]}"):
        return risks, bets
    form = result["filings"][0].get("form", "10-K")
    source = translation["source"]
    if source in ("ai", "gemini"):
        st.caption(f"AI translation of SEC {form} excerpts · Verify in original filing")
    else:
        st.caption("First sentences from SEC excerpts (AI unavailable) · Verify in original filing")
    return ([card | point for card, point in zip(selected, translation["risk_points"])],
            [card | point for card, point in zip(bets, translation["opportunity_points"])])


def risk_heading(result):
    """Only promise analyst pushback when the source holds real Q&A."""
    if result.get("has_qa"):
        return "Risks and analyst pushback"
    return "Key risks from transcript" if result.get("source_label") == earnings.TRANSCRIPT else "Key risks from release"


def earnings_card(result):
    if result["error_message"]:
        st.warning(result["error_message"])

    def bullets(items):
        return "<ul>" + "".join(f"<li>{escape(item)}</li>" for item in items) + "</ul>" if items else (
            "<p>No specific points identified in the supplied text.</p>")

    source = f"Source: {escape(result['source_label'])}"
    if result.get("url"):
        source += (f" · Filed {escape(result['filing_date'])} · "
                   f'<a href="{escape(result["url"])}" target="_blank" rel="noopener noreferrer">'
                   'Verify in original filing</a>')
    if result.get("excerpted"):
        source += " · Selected excerpts from a long source"
    st.html(f"""
    <section class="earnings-summary" aria-label="Management summary">
      <div><h4>Management tone <span class="tag">{escape(result["tone"] or "Source excerpts")}</span></h4>
        <p>{escape(result["tone_reason"])}</p></div>
      <div><h4>Forward guidance</h4><p>{escape(result["guidance"])}</p></div>
      <div><h4>Key takeaways</h4>{bullets(result["takeaways"])}</div>
      <div><h4>{escape(risk_heading(result))}</h4>{bullets(result["risks_and_qa"])}</div>
      <small>{ai_badge(result.get("source"))}{source}</small>
    </section>""")


def earnings_metrics(dates, currency):
    actual, estimate = dates.get("actual"), dates.get("estimate")
    outcome = ""
    if None not in (actual, estimate):
        label, tone = ("Beat", "emerald") if actual > estimate else (
            ("Miss", "rose") if actual < estimate else ("In line", "muted"))
        outcome = f'<b style="color:{tone_color(tone)}">{label}</b>'
    st.html(f"""
    <div class="figure-row">
      <div><small>Last reported</small><strong>{escape(dates.get("last", "Unavailable"))}</strong></div>
      <div><small>EPS · actual vs. estimate</small><strong>{escape(starter_price(actual, currency))} vs.
      {escape(starter_price(estimate, currency))}</strong>{outcome}</div>
      <div><small>Next earnings · estimated</small><strong>{escape(dates.get("next", "Unavailable"))}</strong></div>
    </div>""")


def earnings_analysis(ticker, pasted, upload, cache):
    if pasted and upload is not None:
        raise ValueError("Choose one transcript source. Clear the pasted text or remove the file.")
    if pasted or upload is not None:
        if upload is not None and upload.size > 20 * 1024 * 1024:
            raise ValueError("Upload a file under 20 MB.")
        raw = pasted.encode() if pasted else upload.getvalue()
        key = (ticker, hashlib.sha256(raw).hexdigest())
        if key in cache and not cache[key]["error_message"]:
            return key
        if upload is not None and upload.name.lower().endswith(".pdf"):
            text = earnings.pdf_text(raw)
        else:
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise ValueError("Save the transcript as UTF-8 text or paste it directly.") from exc
        if not text.strip():
            raise ValueError("No readable text found. Paste the transcript or run OCR on scanned pages.")
        label, metadata = earnings.TRANSCRIPT, {}
    else:
        if not earnings.sec_user_agent():
            raise ValueError(earnings.SETUP)
        try:
            release = earnings.fetch_earnings_release(ticker)
        except (requests.RequestException, KeyError, TypeError) as exc:
            raise ValueError("SEC EDGAR could not load the release. Try again later or supply a transcript.") from exc
        key = (ticker, release["filing_date"])
        text, label = release["text"], earnings.SEC_LABEL
        metadata = dict(url=release["url"], filing_date=release["filing_date"])
    if key not in cache or cache[key]["error_message"]:
        summary = earnings.summarize_earnings_call(ticker, text, label)
        has_qa = label == earnings.TRANSCRIPT and bool(re.search(r"\banalysts?\b|question[- ]and[- ]answer|\bQ&A\b", text, re.I))
        cache[key] = dict(summary, **metadata, excerpted=len(text) > 25000, has_qa=has_qa)
    return key


@st.fragment
@section_guard("Latest earnings")
def earnings_panel(ticker, currency):
    cache = st.session_state.setdefault("earnings_summaries", {})
    selected = f"earnings_selected_{ticker}"
    calendar = f"earnings_calendar_{ticker}"
    def clear_selection():
        st.session_state.pop(selected, None)

    with st.container(key="earnings_brief", gap="small"):
        st.html('<h3 class="pillar-title">Latest earnings</h3>')
        st.caption("Summarizes the latest SEC earnings release, with the report date, EPS against estimates and the next earnings date. "
                   "Add the call transcript to include analyst Q&A.")
        if not earnings.sec_user_agent():
            st.caption(earnings.SETUP)
        # The button and its result sit above the optional transcript, which has to be read first.
        action, output = st.container(), st.container(gap="small")
        with st.expander("Add a call transcript"):
            st.caption("On submission, up to 25,000 characters go to Gemini when configured. Long calls use excerpts including late Q&A.")
            pasted = st.text_area("Paste the text", height=160, on_change=clear_selection, key=f"earnings_paste_{ticker}").strip()
            upload = st.file_uploader("Or upload a TXT or text-based PDF", type=["txt", "pdf"], max_upload_size=20,
                                      on_change=clear_selection, key=f"earnings_file_{ticker}")
        if action.button("Summarize latest earnings", icon=":material/auto_awesome:", type="primary", key=f"earnings_run_{ticker}"):
            st.session_state.pop(selected, None)
            with output, st.spinner("Analyzing management commentary..."):
                st.session_state[calendar] = earnings.earnings_dates(ticker)
                try:
                    st.session_state[selected] = earnings_analysis(ticker, pasted, upload, cache)
                except ValueError as exc:
                    st.warning(str(exc))
        with output:
            if calendar in st.session_state:
                earnings_metrics(st.session_state[calendar], currency)
            if result := cache.get(st.session_state.get(selected)):
                earnings_card(result)


def risk_detector(ticker, analyst):
    from risk_diff import compare_risk_factors

    with st.container(key="pillar_filing_changes", gap="small"):
        key = f"annual_scan_{ticker}"
        result = st.session_state.get(key)
        st.html('<h3 class="pillar-title">What changed in the annual report</h3>')
        if not result or result.get("notice") or "top_risks" not in result:
            if result and result.get("notice"):
                st.markdown(_currency_text(result["notice"]))
                if result.get("filings"):
                    st.html(f'<div class="filing-links">SEC.gov · {annual_links(result["filings"])}</div>')
            else:
                st.caption("Compares the latest two official 10-K filings to find newly added risks (Item 1A) "
                           "and new R&D or strategic bets (Items 1 and 7).")
            if st.button("Scan latest two 10-Ks", key=f"scan_{ticker}"):
                with st.spinner("Scanning latest two SEC 10-K filings..."):
                    st.session_state[key] = compare_risk_factors(ticker)
                # Rebuild the PDF above the tabs with the current ticker's scan.
                st.rerun()
            return

        st.html(f'<div class="filing-takeaway">{escape(result["takeaway"])}</div>'
                f'<div class="filing-links">SEC.gov · {annual_links(result["filings"])}</div>')
        risks, bets = filing_translation(ticker, result)
        left, right = st.columns(2, gap="large")
        with left:
            _brief_column("Top risks · Item 1A", risks, result["risk_notice"])
        with right:
            _brief_column("Opportunities and new bets · Items 1 and 7", bets, result["initiative_notice"])
        with st.expander("All changes with SEC excerpts"):
            st.caption("New refers to the disclosure. A removed paragraph does not establish that a risk ended.")
            excerpts = []
            for change in result["changes"] + result["initiatives"]:
                title = f'Item {change["item"]} · {change["status"]} · {change["topics"][0]}'
                # A new or removed paragraph has one side, so it takes the full width.
                sides = [(label, change[key]) for label, key in (("Before", "before"), ("After", "after")) if change[key]]
                body = "".join(f"<div><small>{label}</small>{escape(text)}</div>" for label, text in sides)
                excerpts.append(f'<div class="risk-box"><h4>{escape(title)}</h4>'
                                f'<div class="risk-grid">{body}</div></div>')
            if excerpts:
                st.html('<div class="risk-scroll" role="region" tabindex="0" aria-label="Before and after filing excerpts">'
                        + "".join(excerpts) + "</div>")
            else:
                st.caption("No material changes detected.")


def _brief_column(title, cards, notice):
    parts = [f"<h4>{escape(title)}</h4>"]
    for card in cards:
        parts.append(f'<article class="brief-card"><strong>{escape(card["headline"])}</strong>'
                     f'<small>{escape(card["status"])} · {escape(card["topic"])}</small>'
                     f'<p>{escape(card["summary"])}</p></article>')
    st.html(f'<div class="brief-column">{"".join(parts)}</div>')
    if notice or not cards:
        st.caption(notice or "No material new or expanded disclosures found.")


def annual_statements(data, periods=None):
    currency = data.get("financial_currency") or data.get("currency")
    columns = {}
    periods = statement_periods(data) if periods is None else periods
    labels = list(periods)
    if labels and not labels[0].startswith("Q"):
        labels.reverse()
    for period in labels:
        row = periods[period]
        values = {}
        for key, value in row.items():
            if key in ("fiscal_date", "research_development", "sga_is_residual", "reported_fcf"):
                continue
            label = {"cfo": "Operating cash flow", "rd": "R&D", "rd_intensity_pct": "R&D intensity",
                     "ebit": "EBIT", "capex": "Capital spending", "sga_expense": "SG&A"}.get(
                         key, key.removesuffix("_pct").replace("_", " ").capitalize())
            if key.endswith("_pct"):
                values[label] = fmt(value, "%", 1)
            elif key == "effective_tax_rate":
                values[label] = fmt(number(value) * 100 if number(value) is not None else None, "%", 1)
            elif key == "true_debt_to_equity":
                values[label] = fmt(value, "×")
            elif key.endswith("shares"):
                values[label] = compact(value)
            else:
                values[label] = dcf_money(value, currency, True)
        values["Free cash flow"] = dcf_money(statement_fcf(row), currency, True)
        columns[period] = values
    return pd.DataFrame(columns).rename_axis("Metric").reset_index()


STATEMENTS = {
    "Income statement": ("Revenue", "Cost of revenue", "Gross profit", "R&D", "R&D intensity", "SG&A",
                         "Operating income", "Operating margin", "Ebitda", "EBIT", "Pretax income",
                         "Tax provision", "Effective tax rate", "Other tax interest", "Net income", "Diluted shares"),
    "Balance sheet": ("Total cash", "Current assets", "Assets", "Current liabilities", "Long term debt",
                      "Debt", "Liabilities", "Retained earnings", "Equity", "Working capital",
                      "True debt to equity", "Shares"),
    "Cash flow": ("Operating cash flow", "Capital spending", "Free cash flow"),
}
SUMMARY_ROWS = {"Revenue", "Gross profit", "Operating income", "Net income", "Assets", "Liabilities",
                "Equity", "Operating cash flow", "Free cash flow"}


def statement_cards(data, periods):
    frame = annual_statements(data, periods).set_index("Metric").fillna("N/A")
    currency = data.get("financial_currency") or data.get("currency") or "Reported currency"
    dates = sorted(row["fiscal_date"] for row in periods.values() if row.get("fiscal_date"))
    span = " – ".join(dict.fromkeys(dates[:1] + dates[-1:])) or "Dates unavailable"
    headers = "".join(f'<th scope="col" class="{"rolling" if col.startswith("TTM") else "fiscal"}">{escape(col)}</th>'
                      for col in frame.columns)
    labels = {"Revenue": "Total revenue", "Ebitda": "EBITDA", "Assets": "Total assets",
              "Liabilities": "Total liabilities", "Other tax interest": "Other, tax & interest",
              "True debt to equity": "Debt / equity", "Long term debt": "Long-term debt"}
    st.caption(f"{currency} · T = trillions, B = billions, M = millions, K = thousands · Period end dates {span}")
    # Phones start the scroll at the newest period, which is last unless the columns are quarters.
    order = "" if frame.columns.empty or frame.columns[0].startswith("Q") else " newest-last"
    for title, metrics in STATEMENTS.items():
        st.markdown(f"**{title}**")
        rows = []
        for metric in metrics:
            if metric not in frame.index or (frame.loc[metric] == "N/A").all():
                continue
            cells = "".join(f"<td>{escape(str(value))}</td>" for value in frame.loc[metric])
            style = "summary" if metric in SUMMARY_ROWS else ""
            rows.append(f'<tr class="{style}"><th scope="row">{escape(labels.get(metric, metric))}</th>{cells}</tr>')
        if rows:
            st.html(f'<div class="statement{order}" tabindex="0"><table aria-label="{title}"><thead><tr>'
                    f'<th scope="col">Line item</th>{headers}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')
        else:
            st.caption("No reported figures for these periods.")


HEALTH_QUESTIONS = {
    "Positive ROA": "Did assets generate a profit?",
    "Positive operating cash flow": "Did operations generate cash?",
    "Improving ROA": "Did profit per dollar of assets rise?",
    "Cash flow exceeds net income": "Did operating cash flow exceed profit?",
    "Declining long-term debt / assets": "Did long-term debt fall relative to assets?",
    "Improving current ratio": "Did coverage of short-term bills improve?",
    "No increase in annual shares": "Did the share count stay flat or fall?",
    "Expanding gross margin": "Did more revenue remain after direct costs?",
    "Improving asset turnover": "Did sales per dollar of assets rise?",
}


def share_comparison(current, prior):
    # Use a common unit and preserve small changes that affect the test result.
    for scale, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if min(current, prior) >= scale:
            for digits in (2, 3, 4):
                left, right = (f"{v / scale:.{digits}f}" for v in (current, prior))
                if left != right or current == prior:
                    return f"{left}{suffix} vs. {right}{suffix} shares"
    return f"{current:,.0f} vs. {prior:,.0f} shares"


def health_value(test, value, currency):
    if test == "Cash flow exceeds net income":
        return dcf_money(value, currency, True)
    if test in ("Improving current ratio", "Improving asset turnover"):
        return f"{value:.3f}×"
    return f"{value:z.2%}"


def piotroski_card(facts, currency, years):
    st.markdown("Nine yes-or-no checks on profits, cash flow, debt and efficiency. They show whether the business is getting "
                "stronger or weaker over time. Higher scores mean healthier fundamentals.")
    dates = [str(row.get("fiscal_date") or "N/A") for row in years[:2]]
    if dates:
        st.caption("Fiscal years ending " + " vs. ".join(dates) + " · Annual tests only")
    rows = []
    for test, label in HEALTH_QUESTIONS.items():
        result = facts["piotroski_criteria"].get(test)
        status = "N/A" if result is None else "PASS" if result else "FAIL"
        values = facts.get("piotroski_values", {}).get(test)
        detail = "Unavailable"
        if result is not None and values and None not in values:
            actual, benchmark = values
            if test == "No increase in annual shares":
                detail = share_comparison(actual, benchmark)
            elif test == "Positive ROA":
                detail = f"{actual:z.2%} (target: > {benchmark:z.0%})"
            elif test == "Positive operating cash flow":
                unit = "$" if currency == "USD" else (currency or "") + " "
                target = fmt_currency(benchmark, unit, decimals=0).strip()
                detail = f"{dcf_money(actual, currency, True)} (target: > {target})"
            else:
                detail = " vs. ".join(health_value(test, v, currency) for v in values)
        rows.append(f'<div class="health-test {status.lower() if result is not None else "missing"}">'
                    f'<b>{status}</b><div>{escape(label)}</div><span>{escape(detail)}</span></div>')
    st.html(f'<div class="health-list">{"".join(rows)}</div>')


def filing_trail(data, analyst):
    with st.expander("Recent SEC filings"):
        filings = pd.DataFrame(data["filings"])
        if filings.empty:
            st.caption("No matching SEC filings returned.")
        else:
            filings = filings.sort_values("date", ascending=False).drop_duplicates("url").drop_duplicates(["form", "date", "description"])
            table(filings[["date", "form", "title", "url"]], link="View on SEC.gov")


def tone_text(label, tone="muted"):
    return f'<b style="color:{tone_color(tone)}">{escape(label)}</b>'


def trade_table(rows):
    lines = []
    today = date.today()
    for row in rows:
        code = row["transactionCode"]
        action = {"P": ("Bought", "emerald"), "S": ("Sold", "rose")}.get(
            code, (insiders.ROUTINE.get(code, "Code " + code), "muted"))
        tags, notes = tone_text(*action), []
        if row.get("count", 1) > 1:
            tags += f' ({row["count"]} trades)'
        extra = " ".join(f'<a href="{escape(url)}" target="_blank" rel="noopener noreferrer">[{i}]</a>'
                         for i, url in enumerate(row.get("filing_urls", [])[1:], 2))
        if row["is_scheduled_10b5_1"]:
            notes.append("Scheduled (10b5-1)")
        role = row["filer_role"].replace("Major Shareholder (>10%)", ">10% Owner")
        day = date.fromisoformat(row["trade_date"])
        age = (today - day).days
        relative = {0: "Today", 1: "Yesterday"}.get(age, f"{age} days ago")
        amount = fmt_currency(row["total_value_usd"], compact=True) if row["total_value_usd"] else "—"
        lines.append(f"""<tr><td><a target="_blank" rel="noopener noreferrer"
            href="{escape(row['filing_url'])}">{escape(row['filer_name'])}</a> {extra}<small>{escape(role)}</small></td>
            <td>{tags}<small>{" · ".join(notes)}</small></td><td class="num">{amount}</td>
            <td>{day:%b} {day.day}<small>{relative}</small></td></tr>""")
    st.html(f"""<div style="overflow-x:auto"><table class="moves">
        <thead><tr><th>Who</th><th>Action</th><th class="num">Value</th><th>Date</th></tr></thead>
        <tbody>{''.join(lines)}</tbody></table></div>""")


@st.cache_data(ttl=3600, max_entries=256, show_spinner="Reading 10-K risk factors...")
def cached_risk_themes(symbol):
    from risk_diff import risk_factor_themes
    return risk_factor_themes(symbol)


class _NotCached(Exception):
    """Carries a temporary failure out of a cached function, because exceptions are never cached."""


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def _insider_filings(symbol, today):
    result = insiders.insider_activity(symbol, today)
    if result.get("temporary") or result.get("unavailable"):
        raise _NotCached(result)
    return result


def cached_insider_filings(symbol, today):
    """Cache real answers for an hour. An outage is asked about again on the next load."""
    try:
        return _insider_filings(symbol, today)
    except _NotCached as exc:
        return exc.args[0]


def filing_notices(notices):
    st.html('<div class="filing-notices">' + "".join(
        f'<div>{escape(n["label"])} · <a target="_blank" rel="noopener noreferrer" '
        f'href="{escape(n["filing_url"])}">{escape(n["date"])}</a></div>' for n in notices) + "</div>")


def insider_panel(symbol, analyst, data):
    st.caption("Open-market buys and sells by executives, directors and >10% owners, from official SEC filings.")
    if data.get("error"):
        st.warning(data["error"])
        return
    for warning in data["warnings"]:
        st.info(warning)
    net = data.get("net_insider_usd", data.get("net_activity_usd"))
    color = THEME["emerald" if net > 0 else "rose" if net < 0 else "text"]
    amount = "Unavailable" if data["unavailable"] else fmt_signed_currency(net)
    st.html(f"""<div class="figure"><small>90-day net activity</small>
        <strong style="color:{color}">{amount}</strong><p>{escape(data['plain_english_summary'])}</p></div>""")
    routine = st.toggle("Show routine trades (grants, exercises, tax withholding)", value=False)
    rows = insiders.group_trades(data["trades"] if routine else insiders.open_market_trades(data["trades"]))
    if rows:
        if not analyst and len(rows) > 8 and not st.checkbox(f"Show all {len(rows)} rows", key=f"all_moves_{symbol}"):
            rows = rows[:8]
        trade_table(rows)
        st.caption("Select a name to read the filing. A dash means no trade value was reported.")
    else:
        st.caption("No trades to display with these filters.")
    proposed = [n for n in data["notices"] if n["label"].startswith("Proposed")]
    ownership_notices = [n for n in data["notices"] if n not in proposed]
    if ownership_notices:
        st.markdown("**Ownership notices**")
        filing_notices(ownership_notices)
    if proposed and st.toggle("Show proposed sales", key=f"proposed_{symbol}"):
        filing_notices(proposed)
        st.caption("These filings are excluded from net activity. A proposed sale may never happen.")
    st.markdown("**How to read this**")
    st.caption("Executives often schedule sales under 10b5-1 plans to diversify or pay taxes. The label applies to the filing as a whole. "
               "A cash purchase can signal stronger conviction because the insider spends their own money. "
               "Net activity subtracts sales from purchases. Grants, tax withholding, exercises, gifts and proposed sales stay out.")


def fii_move(delta):
    if delta is None:
        return "Unavailable"
    return fmt_signed_currency(delta)


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def _fii_summary(symbol, shares):
    return fii.get_fii_summary(symbol, shares)


def cached_fii(symbol, shares):
    """Cache quarterly ownership, active manager counts and adjacent-quarter changes, but never an error."""
    try:
        return _fii_summary(symbol, shares)
    except Exception as exc:  # Yahoo, OpenFIGI and SQLite each raise their own types.
        LOG.warning("Foreign fund data for %s did not load (%s)", symbol, type(exc).__name__)
        return {"status": "error"}


def fund_split(data):
    buyers = int(number(data.get("funds_buying_count")) or 0)
    sellers = int(number(data.get("funds_selling_count")) or 0)
    total = buyers + sellers
    if not total:
        return ""
    share = 100 * buyers / total
    return f"""
        <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;margin:12px 0 8px;font-weight:600">
          <span style="color:{THEME["emerald"]}">{buyers:,} Buyers ({round(share)}%)</span>
          <span style="color:{THEME["rose"]}">{sellers:,} Sellers ({100-round(share)}%)</span>
        </div>
        <div style="height:8px;border-radius:4px;background:{THEME["rose"]};overflow:hidden">
          <div style="height:100%;background:{THEME["emerald"]};width:{share}%"></div>
        </div>"""


def foreign_ownership_chart(history):
    """Ownership by quarter. The latest bar is brighter, not green or red: the fund signal can differ from the change."""
    values = [row["ownership_percent"] for row in history]
    hover = []
    for row in history:
        change = row.get("qoq_change_pp")
        count = row.get("fii_count")
        hover.append([f"{change:+.2f} pp" if change is not None else "Unavailable",
                      f"{count:,}" if count is not None else "Unavailable"])
    fig = go.Figure(go.Bar(
        x=[r["quarter"] for r in history], y=values, customdata=hover,
        marker_color=[REVENUE_BAR] * (len(values) - 1) + [THEME["text"]],
        texttemplate="%{y:.2f}%", textposition="outside", cliponaxis=False,
        textfont=dict(color=THEME["text"], size=12),
        hovertemplate=("<b>%{x}</b><br>Foreign ownership · %{y:.2f}%"
                       "<br>QoQ change · %{customdata[0]}<br>Active funds · %{customdata[1]}<extra></extra>")))
    fig.update_layout(
        height=300, bargap=.38, font_family=CHART_FONT, margin=dict(l=40, r=4, t=24, b=32),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(bgcolor=THEME["card_hover"], bordercolor=THEME["line_strong"], font_color=THEME["text"]),
        xaxis=dict(type="category", automargin=True, tickfont=dict(size=12, color=THEME["muted"])),
        yaxis=dict(automargin=True, ticksuffix="%", showgrid=True, gridcolor=THEME["line"],
                   tickfont=dict(size=12, color=THEME["muted"]), range=[0, max(values) * 1.18 or 1]))
    return fig


def holder_panel(summary):
    """Yahoo's current holders, for when no quarterly 13F comparison is available."""
    held = summary.get("held")
    saved = summary.get("saved_at")
    if held is not None:
        st.html(f"""<div class="figure"><small>Institutional ownership</small><strong>{escape(held_share(held))}</strong>
            <small>Of shares, held by institutions worldwide</small></div>""")
    for title, key in (("Top institutional holders", "institutions"), ("Top mutual funds and ETFs", "funds")):
        rows = summary.get(key) or []
        if not rows:
            continue
        st.markdown(f"**{title}**")
        lines = ""
        for row in rows:
            share = "&lt;0.01%" if row["pctHeld"] < .0001 else f"{row['pctHeld']:.2%}"
            lines += (f'<tr><td>{escape(fii.clean_institution_name(row["Holder"]))}</td>'
                      f'<td class="num">{share}</td></tr>')
        st.html(f"""<div style="overflow-x:auto"><table class="fii"><thead><tr><th>Holder</th>
            <th class="num">Company owned</th></tr></thead><tbody>{lines}</tbody></table></div>""")
    st.caption(("Yahoo Finance snapshot saved on " + saved[:10] if saved else "Source: Yahoo Finance")
               + " · All institutions, not only foreign ones · Funds can also be counted under their manager · "
               "Quarter-to-quarter buying and selling is not available here.")


def fii_panel(symbol, data):
    if data.get("ownership_summary"):
        holder_panel(data["ownership_summary"])
        return
    st.caption("How major overseas funds, pension plans and sovereign wealth funds are trading this stock.")
    if data.get("status") == "error":
        st.warning("Couldn’t retrieve this stock’s quarterly data. Please try again shortly.")
        return
    if data.get("status", "empty") == "empty":
        st.info("Yahoo Finance and SEC data list no institutional holders for this ticker right now. "
                "Coverage is thinner outside the U.S.")
        return
    if data["status"] == "unresolved":
        st.info("We couldn’t match this ticker to a unique SEC security identifier.")
        return
    if data["status"] == "no_holders":
        st.info(f"No foreign managers reported a position in {data['quarter']}. This is common for smaller U.S. companies.")
        return

    def percent(value):
        return "Unavailable" if value is None else f"{value:z.2f}%"

    signal = data["sentiment_signal"]
    color = THEME["emerald" if "Buying" in signal else "rose" if "Selling" in signal else "text"]
    st.html(f"""<div class="figure"><strong style="color:{color}">{escape(signal)}</strong>
        <p>{escape(data['plain_english_summary'])}</p>{fund_split(data)}</div>""")
    cards = [
        ("Foreign ownership", percent(data["fii_ownership_percent"]), "Of all company shares"),
        ("Last quarter's move", fii_move(data.get("net_fii_flow_usd", data.get("qoq_net_value_change_usd"))), "Estimated value of net shares traded"),
        ("Active global funds", f"{data['fii_count']:,}", "Overseas institutions holding shares"),
    ]
    st.html('<div class="figure-row">' + "".join(
        f"<div><small>{escape(title)}</small><strong>{escape(value)}</strong><small>{escape(caption)}</small></div>"
        for title, value, caption in cards) + "</div>")
    st.caption("The signal compares how many managers increased or reduced their holdings.")
    st.markdown("**Foreign ownership by quarter**")
    if data["fii_ownership_percent"] is None:
        st.caption("Shares outstanding are unavailable for this stock.")
    elif not data["history"]:
        st.caption("No fund has public holdings in every quarter, so there is no trend to compare.")
    else:
        history = data["history"]
        fig = foreign_ownership_chart(history)
        with st.container(key=f"foreign_history_{len(history)}"):
            st.plotly_chart(fig, theme=None, config={"displayModeBar": False})
        st.caption("Counts only funds with public holdings in every quarter shown, so a late or withheld report does not look like a sale. "
                   "Bars can sit below the ownership figure above. "
                   "Estimates use today’s shares outstanding for all quarters. Changes are in percentage points (pp).")
    st.markdown("**Top foreign holders**")
    rows = data["top_holders"]
    if len(rows) > 5 and not st.toggle("Show all foreign funds", key=f"fii_all_{symbol}"):
        rows = rows[:5]
    lines = []
    for row in rows:
        lines.append(f"""<tr><td>{escape(fii.clean_institution_name(row['name']))}<small>{escape(row['country_name'])}</small></td>
            <td class="num">{fmt_currency(row['market_value_usd'], compact=True)}</td>
            <td class="num">{percent(row['ownership_percent'])}</td><td>{tone_text(*fii.holder_action(row))}</td></tr>""")
    st.html(f"""<div style="overflow-x:auto">
        <table class="fii"><thead><tr><th>Institution</th>
        <th class="num">Stake</th><th class="num">Company owned</th><th>Last quarter</th></tr></thead>
        <tbody>{''.join(lines)}</tbody></table></div>""")
    st.markdown("**How to read this**")
    st.caption("Changes in overseas managers' stakes can show shifts in demand. Manager location only estimates foreign ownership. "
               "SEC Form 13F shows quarterly positions for managers with \\$100M+ in covered securities, and reports arrive with a delay.")


def stakeholder_moves(symbol, analyst, fii_summary):
    with st.spinner("Reading SEC ownership reports…"):
        insider = cached_insider_filings(symbol, date.today())
    smart_money_card(insider, fii_summary)
    with st.expander("Insider trades and fund activity"):
        choices = ["Insiders · last 90 days", "Funds · quarterly"]
        selected = st.pills("Ownership reports", choices, key="ownership_reports", default=choices[0], label_visibility="collapsed")
        if selected == choices[1]:
            fii_panel(symbol, fii_summary)
        else:
            insider_panel(symbol, analyst, insider)


def valuation_inputs(data):
    """Read Tab 2 controls without writing them into the shared snapshot."""
    prefix = data.get("ticker", "") + "_forward_"
    growth, wacc, terminal = (st.session_state.get(prefix + key, rate*100) / 100
                              for key, rate in zip(("growth", "wacc", "terminal"), default_dcf_rates(data)))
    return min(growth, growth_ceiling(data)), max(wacc, wacc_floor(data)), terminal


def save_note(symbol, text):
    """Keep notes inside this browser session, so visitors never see each other's."""
    notes = st.session_state.setdefault("thesis_notes", {})
    if text.strip():
        notes[symbol] = text.strip()
    else:
        notes.pop(symbol, None)


def thesis_note(symbol):
    key = f"note_{symbol}"
    st.session_state.setdefault(key, st.session_state.get("thesis_notes", {}).get(symbol, ""))
    with st.form(f"thesis_{symbol}", border=False):
        text = st.text_area("My note", key=key, label_visibility="collapsed", max_chars=800, height=105,
                            placeholder="What would change my view?")
        with st.container(horizontal=True, vertical_alignment="center"):
            if st.form_submit_button("Save note"):
                save_note(symbol, text)
                st.session_state["saved_note"] = symbol
                st.rerun()
            if st.session_state.pop("saved_note", None) == symbol:
                st.html('<span class="saved-note">✓ Saved for this session</span>')


def recent_trail(active):
    trail = st.session_state.setdefault("recent_tickers", [])
    if trail:
        with st.container(key="recent_trail", horizontal=True, vertical_alignment="center", gap="small"):
            st.html('<span class="trail-label">Recent trail:</span>', width="content")
            for index, symbol in enumerate(trail):
                if index:
                    st.html('<span class="trail-label">→</span>', width="content")
                # Use the existing query writer without reloading the session.
                st.button(symbol, key=f"trail_{symbol}", on_click=select_ticker,
                          args=(symbol,), kwargs={"source": active})


def explore_tab(target):
    # Signals use the original five destinations. Valuation and peers now share a section.
    st.session_state["research_section"] = {
        1: "Overview", 2: "Valuation & Peers", 3: "Valuation & Peers",
        4: "Filings & Earnings", 5: "Sales & Ownership",
    }[target]


def signal_strip(cards):
    if not cards:
        return
    with st.container(key="signals", gap="small"):
        st.html('<div class="signal-title">Worth noticing</div>')
        for col, card in zip(st.columns(len(cards), gap="small"), cards):
            target = card["target_tab"]
            with col.container(key=f"signal_{card['tone']}_{target}", gap=None):
                st.html(f"""<div class="signal-copy">
                    <small>{escape(card['tag'])}</small>
                    <strong>{escape(card['headline'])}</strong>
                    <div>{escape(card['detail'])}</div></div>""")
                st.button("Explore →", key=f"explore_{target}", type="tertiary",
                          help=card["headline"], on_click=explore_tab, args=(target,))


def research_status(data, scan, peers):
    rows, columns, _ = peers
    ranked = sum(any(valid_peer_value(row.get(key), key) for key in columns) for row in rows[1:])
    quote = (number(data.get("price")) or 0) > 0
    statements = bool(data.get("financials"))
    available = quote and statements
    state = "Data loaded" if available else "Partial data" if quote or statements else "Data unavailable"
    filings = scan.get("filings") or []
    form = filings[0].get("form", "10-K") if filings else "10-K"
    if not scan:
        status = "changes not scanned yet"
    elif scan.get("notice") or "top_risks" not in scan:
        status = "unavailable"
    elif scan.get("risk_notice") or scan.get("initiative_notice"):
        status = "partially scanned"
    else:
        status = "ready"
    color = THEME["emerald" if available else "muted"]
    annual = {f.get("form") for f in data.get("filings") or []}
    coverage = f"{form} {status}"
    if not scan and "filings" in data and "10-K" not in annual:
        # Only 10-K filers can be scanned, so don't imply that one is waiting.
        # Heavy filers can push a 10-K off the recent list, so other forms alone prove nothing.
        foreign = next((f for f in ("20-F", "40-F") if f in annual), None)
        failed = any("SEC EDGAR filings" in str(issue) for issue in data.get("issues") or [])
        if foreign:
            coverage = f"files {foreign}, not a 10-K"
        elif not annual:
            coverage = "SEC filings unavailable" if failed else "no SEC filings found"
    st.html(f'<div class="research-status"><span style="color:{color}">●</span> {escape(state)} · '
            f'{ranked} rival{"s" if ranked != 1 else ""} ranked · {escape(coverage)}</div>')


def keep_section_selected():
    # Streamlit versions without required=True let users toggle off the current option.
    if st.session_state.research_section is None:
        st.session_state.research_section = st.session_state.last_section


def main():
    qp_from = sync_ticker_query()
    st.markdown(STYLE, unsafe_allow_html=True)
    analyst = landing()
    symbol = st.session_state["active_ticker"]
    st.session_state.setdefault("research_section", "Overview")
    sections = {
        "Overview": "dashboard",
        "Financials": "bar_chart",
        "Valuation & Peers": "balance",
        "Filings & Earnings": "description",
        "Sales & Ownership": "donut_large",
    }
    if st.session_state.get(f"fund_{symbol}"):
        # Funds have a single page, so section tabs would only repeat it.
        with st.container(key="section_heading_dashboard"):
            st.markdown("**Overview** Price, dividend yield and trend for this fund.")
        with st.container(key="section_body_dashboard", gap="small"):
            guarded_section("Overview", symbol, analyst, qp_from)
        return
    with st.container(key="research_sections", gap="small"):
        supported = signature(st.segmented_control).parameters
        options = {k: v for k, v in {"size": "large", "required": True}.items() if k in supported}
        section = st.segmented_control(
            "Research sections", list(sections), key="research_section", on_change=keep_section_selected,
            format_func=lambda name: f":material/{sections[name]}: {name}",
            width="stretch", label_visibility="collapsed", **options,
        )
        st.session_state["last_section"] = section
        icon = sections[section]
    # Clear the prior section before a slow provider can leave stale cards under the new title.
    body = st.empty()
    with body.container(key=f"section_body_{icon}", gap="small"):
        guarded_section(section, symbol, analyst, qp_from)


def guarded_section(section, symbol, analyst, qp_from):
    """Last resort for errors outside a panel, such as while loading or valuing the company."""
    try:
        render_section(section, symbol, analyst, qp_from)
    except Exception as exc:
        report_failure(f"{section} for {symbol}", exc)
        st.warning(f"{section} could not be shown for {symbol} right now. Please try again in a few minutes.")
        page_footer({})


ISSUES_URL = "https://github.com/adarshfromearth/equityinsight-ai/issues"


def page_footer(data):
    """Sources, disclaimer and contact. Every page that ends early must call this too."""
    with st.container(key="page_footer", gap="small"):
        for line in disclosures(data):
            st.caption(line)
        st.caption(f"Questions or problems? [Open an issue on GitHub]({ISSUES_URL}).")


def render_section(section, symbol, analyst, qp_from):
    custom_peers = st.session_state.get(f"custom_peers_{symbol}", [])
    with st.spinner("Loading custom peers..." if custom_peers else f"Loading {symbol} research…"):
        request = (symbol, ",".join(custom_peers))
        payload = snapshot(*request)
        if payload.get("retry_at") and time.time() >= payload["retry_at"]:
            # A failed quote or peer fetch should not stay on screen for the full hour.
            snapshot.clear(*request)
            payload = snapshot(*request)
        data = normalize_stock_payload(payload)
        result = st.session_state.get(f"annual_scan_{symbol}") or {}
        data["filing_excerpts"] = {
            f"Item {change['item']} · {index}": change["after"]
            for index, change in enumerate(result.get("changes", []) + result.get("initiatives", []), 1)
            if change.get("after")
        }
    if reason := unsupported_reason(data):
        st.warning(reason)
        page_footer(data)
        return
    fund, fund_key = bool(fund_label(data)), f"fund_{symbol}"
    if fund != bool(st.session_state.get(fund_key)):
        # The tabs are drawn before the data loads. Redraw them once the security type is known.
        st.session_state[fund_key] = fund
        st.rerun()
    if data.get("quote_unavailable"):
        st.info("Quote data temporarily unavailable. Yahoo Finance is not returning full company details right now, so fair "
                "value, peers and some checks are on hold. Reported financials are unaffected. Try again in a few minutes.")
    elif data.get("quote_saved"):
        st.caption("Yahoo Finance is not returning fresh company details, so some figures come from an earlier load today."
                   + (" The price comes from Finnhub." if data.get("quote_source") == "finnhub" else ""))
    elif data.get("quote_source") == "snapshot":
        st.caption("Yahoo Finance is not returning live company details, so analyst targets, estimates and ratios come from the "
                   f"Yahoo snapshot saved on {data['quote_snapshot_date']}. The price is newer when Yahoo's chart data loads.")
    elif data.get("quote_source") == "finnhub":
        st.caption("Yahoo Finance is unavailable, so the quote and ratios come from Finnhub. Analyst targets are not included, "
                   "so fair value may differ from usual.")
    if data.get("peer_confidence") == "unavailable" and not data.get("quote_unavailable"):
        # The headline estimate appears in every section, so the gap must too.
        st.warning(data["peer_note"])
    with st.spinner(f"Loading {symbol} research…"):
        if fund_label(data):
            data = prepare_snapshot(data)
            quote_bar(data, (fund_label(data),), repeats=True)
            st.html(scorecard_html(data))
            st.info(FUND_NOTICE)
            st.caption(f"Annual dividend {starter_price(data.get('dividend_rate'), data.get('currency'))} · "
                       f"Dividend yield {fmt(data.get('dividend_yield_pct'), '%')}")
            price_chart(data)
            today = datetime.now(ZoneInfo("America/New_York")).date()
            pdf_button(data, today)
            page_footer(data)
            return
        # Reserve the title's place above the peer controls. Its figures need the prepared snapshot.
        slot = st.empty() if section != "Overview" else None
        data = prepare_snapshot(data, rates=default_dcf_rates(data))
        if data["headline"].get("thin_fallback"):
            st.info(THIN_FALLBACK)
        if section in ("Overview", "Valuation & Peers", "Sales & Ownership"):
            report = generate_hybrid_report(symbol, data)
    if section in ("Overview", "Sales & Ownership"):
        fii_summary = cached_fii(symbol, data.get("shares_outstanding"))
    if qp_from:
        # Same-tab page navigation resets the scroll position and opens Tab 1.
        st.html(f'<a class="peer-back" href="{escape(build_peer_link(qp_from, None))}" '
                f'target="_self">← Back to {qp_from}</a>')
    if section != "Overview":
        # Match the scenario on screen when the valuation sliders have moved.
        rates = valuation_inputs(data) if section == "Valuation & Peers" else data["dcf_rates"]
        custom = any(abs(a - b) > 1e-8 for a, b in zip(rates, data["dcf_rates"]))
        quote_bar(prepare_snapshot(data, rates=rates) if custom else data,
                  (data.get("sector"), "Your custom estimate" if custom else ""), slot=slot)
    # One lookup per run, because a failed one is not cached.
    insider_filings = lru_cache(lambda: cached_insider_filings(symbol, date.today()))
    if section == "Overview":
        details = ""
        with section_guard("The executive summary"):
            details = executive(data, report, analyst, fii_summary, insider_filings)
        with st.container(key="pillar_context", gap="small"):
            st.html('<h3 class="module-heading">News, targets and background</h3>')
            with section_guard("Latest news"), st.expander(
                    module_label("Latest news and catalysts", f"{len(data['news'])} headlines" if data["news"] else None)):
                latest_news(symbol, data["news"])
            with section_guard("Key drivers and signals"), st.expander("Key drivers and signals"):
                render_top_drivers(data)
                signal_strip(build_proactive_signals(data["canonical_metrics"], fii_summary, insider_filings(), result))
            with section_guard("Targets and company background"):
                business_modules(data, report, details, analyst)
    elif section == "Financials":
        with section_guard("Financials"):
            financials(data)
    elif section == "Valuation & Peers":
        with section_guard("Valuation"):
            valuation_sensitivity(data, analyst)
        with section_guard("Peer comparison"):
            peer_comparison(data, report, analyst)
    elif section == "Filings & Earnings":
        earnings_panel(symbol, data.get("currency"))
        with section_guard("Annual report changes"):
            risk_detector(symbol, analyst)
        with section_guard("Recent SEC filings"):
            filing_trail(data, analyst)
    elif section == "Sales & Ownership":
        with section_guard("Sales and ownership"):
            sales_and_ownership(data, report, analyst, fii_summary)
    page_footer(data)


if __name__ == "__main__":
    main()
