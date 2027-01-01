# EquityInsight AI

EquityInsight AI is a Python and Streamlit research terminal for listed equities. It uses Yahoo Finance through `yfinance`, the SEC EDGAR public submissions API, and deterministic local text analysis. It requires internet access for market data and filings. No paid subscription or account is needed for market data. SEC filings need a `SEC_USER_AGENT` contact string. Two API keys are optional: `GEMINI_API_KEY` for AI summaries and `FINNHUB_API_KEY` for backup quotes.

## Run locally

Target Python **3.12.14** and Streamlit **1.69.0**. Select `.venv/bin/python` in your editor. If the environment uses an older interpreter, move it aside before creating a fresh one. If `python3.12` is outside your PATH, use its absolute path below.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run main.py
```

Open the local URL printed by Streamlit. Search by company name or symbol in Security Search, or type a custom ticker such as `7203.T` and press Enter. Streamlit filters ticker and company labels locally from `search_stocks.json` as you type. Choose a suggestion or press Enter to submit a custom ticker. Advanced assumptions let you replace the sector peers and change the WACC. Upload a text-based 10-K or earnings-call PDF to add page citations to the audit and downloadable research memo.

Set `SEC_USER_AGENT` to an application name and monitored contact email in `.streamlit/secrets.toml` or the environment. Streamlit secrets take priority.

`GEMINI_API_KEY` is optional and goes in the same place. It enables AI news summaries, thesis polishing, filing explanations and the choice of news points in the risks and opportunities matrix, where Gemini may only quote its sources; without it, the app still runs.

`FINNHUB_API_KEY` is optional and goes in the same place. When Yahoo refuses a quote and no fresh snapshot covers the ticker, the app uses Finnhub for the price, company details, ratios and an industry peer list. Without it, the app shows saved company details and puts fair value on hold.

`data/yahoo_snapshot.json` holds full Yahoo quotes, analyst targets and peers for about 45 core tickers and their peers, plus the top holders of each core ticker. The app uses an entry for up to 7 days when live Yahoo data fails. The `Refresh Yahoo snapshot` GitHub Action renews it on weekdays at 22:00 UTC. To renew it by hand, run `python build_yahoo_snapshot.py`, or add tickers to renew only those.

`fii_data.db` is excluded from the repository, so a fresh clone and the hosted app show Yahoo Finance's top holders and institutional share instead. For the quarterly 13F comparison of foreign funds, build the database locally with `python fii_tracker.py --quarters 4` (this needs `SEC_USER_AGENT`).

The earnings panel requests the latest 8-K Item 2.02 exhibit only on submission and caches it for six hours. A pasted or uploaded transcript replaces the exhibit. With `GEMINI_API_KEY` configured, up to 25,000 characters of the selected source go to Gemini. Otherwise the app selects excerpts locally. Market data is cached for one hour. PDF extraction runs in the Streamlit process, with a 20 MB and 350-page limit. Scanned pages require OCR before upload. For confidential files, use a local instance you control.

## Research methodology

| Area | Calculation and interpretation |
| --- | --- |
| Annual financials | Up to three fiscal periods aligned by statement date. Operating margin and R&D intensity use annual revenue. Core ratios use the newest year with an income statement, cash flow statement and balance sheet, and show that year. A newer year with only revenue and EPS is skipped until the full report arrives. The trailing 12-month column covers one period throughout, so it waits for a quarter’s profit and cash flow before adding its revenue. True debt-to-equity uses total debt divided by positive stockholders’ equity. When the reported liabilities row is missing, liabilities can be derived from assets less total equity including minority interests. |
| Piotroski | Nine binary checks use annual ROA, cash flow, leverage, liquidity, shares, gross margin, and asset turnover. A complete score requires all nine tests. Missing criteria appear as unavailable. Year-end shares are a proxy for net issuance and can be affected by splits and buybacks. |
| Altman and accruals | The original public-manufacturer Z formula uses the 1.81 and 2.99 thresholds. Its usefulness varies by industry, particularly for financial firms. Accruals use (net income − operating cash flow) ÷ assets, with 0.05 marking the cash-backed threshold. |
| Estimated fair value | The default blend uses 40% ten-year DCF, 40% ranked peer multiples and 20% Yahoo mean analyst target. Missing methods receive zero weight and the rest scale to 100%. With no eligible methods, fair value is unavailable. Cash-flow outliers exclude both DCF and P/FCF. Per-share values count every share class. When fair value is over 20% from the average analyst target, the app names the assumption behind the gap. |
| Outlier weights | With three methods, each is compared with the median of the other two, never with the share price. Above 1.75× or below 0.57× it is capped at 15%, and above 2.5× or below 0.40× at 5%. When more than one crosses these limits, the most divergent is always capped and another is spared if it is within 0.57×–1.75× of its nearest estimate. No method exceeds 60% when two or more are available. If two are reduced, the third takes 60% and they share 40% by base weight. A low DCF keeps its weight when heavy CapEx explains it. |
| Future cash | First-year growth is capped at 22% below $10B in market value, 18% from $10B through $500B, and 15% above $500B or when size is unknown. Non-US market values are converted to dollars. Growth moves in four equal steps to 2.5%–3% in year 5 and stays there. The discount rate reflects size, debt and share price risk. Trailing free cash flow is operating cash flow less CapEx from the statements. Yahoo’s quoted figure is a last resort and is ignored when it exceeds operating cash flow. |
| Rival comparisons | Use forward P/E, trailing P/E, EV/EBITDA, P/FCF and EV/Sales in that order. Financial firms use only earnings. Limit positive P/E ratios to 8–45× before taking the median. The other caps are 35×, 65× and 20× respectively. When at least two of the last three fiscal years have matching prices and financial data, average the rival median with the company’s historical median. Historical P/E uses reported earnings. Past years above the peer ceilings, such as 100× earnings, are left out. |
| Unusual cash flow | Exclude the cash forecast and cash-based comparisons if free cash flow exceeds twice sales or three times the positive median of at least two prior years. Also check for a price gap over 150% or upside above 50% while sales fall more than 20%. Keep the warning after recalculating. |
| Agreement | Divide the range of active estimates by blended fair value. Up to 15% indicates tight agreement and over 35% indicates a wide spread. When the highest estimate is over 2.5× the lowest, or 1.75× with only two estimates, the stance is HOLD with low conviction. |
| Rating | The badge uses blended upside with cutoffs at ±10%. Positive FCF and at least 65% of assessed Piotroski checks passed protect against SELL above −25% upside. Outliers, fewer than 45% of checks passed, weak cash flow, negative ROE or a revenue decline of at least 10% limit conviction to Low. |
| Reverse DCF | The ten-year cash forecast reaches long-term growth by year 5. The model searches for first-year growth from −30% to +60% so discounted cash flows and terminal value equal market cap. WACC defaults to 10% and terminal growth to 3%. This equity-value diagnostic follows the requested simplified model. Currency mismatches, nonpositive FCF, and out-of-range solutions produce an unavailable status with a reason. |
| Price action | Adjusted closes drive 50-day and 200-day SMAs, Wilder’s 14-day RSI, and drawdown from the highest adjusted close. SPY-relative return is a percentage-point spread over overlapping trading dates, in each security’s quote currency. |
| Peers and Street | Peer values come from Yahoo Finance quote fundamentals. Provider-reported margins are compared with the subject’s latest annual margin. The quadrant uses the sign of the spread to the peer median and a 1× debt-to-equity threshold. Prices display in their original currencies. Target upside is the mean target divided by current price minus one. |
| Ownership | Institutional position changes and insider purchase/sale descriptions come from Yahoo Finance’s holdings and transaction snapshots. Direction compares the count of increases and decreases, or purchases and sales. Reported changes can lag and do not measure aggregate dollar flows. |
| Language and credibility | A compact Loughran–McDonald-inspired finance lexicon subset counts positive, risk, and litigation terms. Sentiment is 100 × (positive − negative) ÷ all matched sentiment terms. Strategic themes use app-defined phrases. The credibility rules compare three complete fiscal years of R&D intensity and operating margin with recurring strategic mentions. A verdict reflects these signals and provides no attribution of spend to a specific initiative. |

Yahoo coverage varies by ticker and exchange. SEC EDGAR covers registered filers and can include 20-F, 40-F, and 6-K for foreign issuers. The language audit uses available filing descriptions, business summaries, headlines, and uploaded PDF text. Missing or sparse disclosures reduce coverage.

Sources and access policies are documented by [Yahoo Finance](https://finance.yahoo.com/), [yfinance](https://github.com/ranaroussi/yfinance), and the [SEC EDGAR APIs](https://www.sec.gov/search-filings/edgar-application-programming-interfaces).

## Contact and disclaimer

Report problems or ask questions on [GitHub Issues](https://github.com/adarshfromearth/equityinsight-ai/issues).

EquityInsight AI is for informational and research purposes only. It is not investment advice.

## Files

- `requirements.txt` lists dependency minimums.
- `data_fetcher.py` retrieves and normalizes market, financial, and filing data and computes quantitative metrics.
- `analyzer.py` builds the deterministic language audit, peer and Street analysis, and investment thesis.
- `main.py` serves the three-tier dashboard and handles PDF reading and memo export.
- `README.md` documents setup, calculations, and coverage.

## Headless smoke check

```sh
python - <<'PY'
from math import isclose
from dcf_model import discounted_flows
from analyzer import generate_hybrid_report
from data_fetcher import get_stock_data

for symbol in ("MSFT", "NVDA"):
    data = get_stock_data(symbol)
    report = generate_hybrid_report(symbol, data, {1: "AI presents opportunities and litigation risks."})
    metrics = data["forensics"]
    assert len(data["financials"]) == 3 and metrics["piotroski_assessed"] == 9
    assert metrics["altman_z"] is not None and metrics["accrual_ratio"] is not None
    assert len(data["peers"]) >= 3 and len(data["filings"]) > 0
    assert report["sentiment"]["citations"][0]["Source"] == "[Page 1]"
    g, w, t = data["reverse_dcf"], data["wacc"], data["terminal_growth"]
    assert isinstance(g, float), g
    _, flows, _, residual = discounted_flows(data["free_cash_flow"], g, w, t)
    value = flows + residual
    assert isclose(value, data["market_cap"], rel_tol=1e-9)
    print(symbol, metrics["piotroski_score"], metrics["altman_z"], report["credibility"]["verdict"])
PY
```

The live smoke check depends on current data availability and a solution within the specified growth bounds. The dashboard displays source coverage when data is missing.
