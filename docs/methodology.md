# Methodology

## Inputs and timing

The research universe is a pinned November 2026 constituent snapshot with 503 tickers and 500 distinct SEC CIKs. Both years use that snapshot. This introduces survivorship and membership bias, including when evaluating older releases by companies that joined the index later.

FirstRate Data supplies vendor-paired announced EPS and analyst consensus. Two one-year extracts cover 2024-11-30 through 2026-11-29 inclusive. The first year fits the model and the second evaluates it chronologically. The files have release dates and lack consensus timestamps, revision history, per-event EPS basis and an authoritative fiscal period key. The vendor documents its estimates as pre-release. The source cannot establish the information set at a fixed horizon, such as seven days before release. Input SHA-256 hashes are recorded in the aggregate report.

Each event joins by ticker to CIK, then to a unique fiscal end in an original SEC 10-K or 10-Q accepted zero to 30 calendar days after release. The fiscal end must precede release by one to 120 days. Ambiguous releases, duplicate issuer-quarters and unmatched events are dropped. This is retrospective sample selection. The later filing supplies the fiscal key for evaluation only. See `match_coverage` in the report for losses.

Each event uses the latest original 10-K accepted before the release date in US Eastern time, with a fiscal end no later than the event's. Same-day annual filings are excluded. Prior earnings controls use the prior included release. Vendor revisions to earlier EPS are unobservable. The preceding year's release sample is only used for training and lagged controls.

## Features

| Block | Inputs |
|---|---|
| Earnings and context | Consensus EPS, sector, release calendar quarter, prior consensus and signed and absolute surprise |
| Annual filing | Filing age and length, log assets and revenue, net and operating margin, capex and operating cash flow over sales, liabilities over assets, diluted EPS |
| Generic AI | AI-related sentences per 10,000 words |
| Specific AI | Co-occurrence density for deployment, use and productivity, spending, monetization, and workforce |

Annual financials come from consolidated Inline XBRL facts on the same original 10-K. The parser checks fiscal dates, duration, dimensions and declared units. Features with missing or ambiguous facts remain missing and their availability flags enter the controls. For text, the parser drops scripts and hidden Inline XBRL. The extraction scans the visible filing as a whole. Each AI-related sentence is counted once per family when a dictionary term appears within 180 characters of its first AI term. One sentence may count toward multiple families. The dictionary and original filing identifiers allow inspection without sending filing text to a model.

These measures quantify disclosure language. They can capture product sales, customer mentions, aspirations or boilerplate, including by AI vendors. They do not quantify dollars spent, seat counts, hours saved or operational deployment.

## Evaluation

The baseline is raw consensus. The paired models add a ridge prediction of actual EPS minus consensus to each event's consensus. The controls model uses the first two blocks of features above and shared missingness flags. The next model adds generic AI density and the last adds all five specific families. The model uses log-transformed text densities, a fixed ridge penalty of 10, training-only control medians and training-only standardization. All models score the same release rows. Standalone family and drop-one comparisons are exploratory and unadjusted for multiple comparisons.

Headline error is mean absolute error (MAE) in EPS. The report also gives median absolute error and mean absolute error divided by the larger of absolute consensus and one dollar. Positive paired improvement means the richer model lowered error. The issuer-weighted estimate assigns each issuer equal weight. Its percentile bootstrap resamples issuers with their full groups of events and conditions on the fitted models and observed quarters. It omits training uncertainty and common time shocks. An issuer leave-one-out range and release-quarter and sector breakdowns provide additional diagnostics.

The main run removes a short set of split and scaling discrepancies confirmed against issuer sources after inspecting large residuals. Because this audit is retrospective, the untouched data and a separate 97.5th-percentile training-residual clipping run are both reported. The clipping run uses the same holdout labels as the main run. These alternatives leave the specifications otherwise intact. [Quality exclusions](../results/quality-exclusions.json)

The EPS basis audit deterministically samples up to four matched holdout 10-Q releases per sector. It compares the vendor actual with a unique consolidated GAAP diluted EPS fact over the fiscal quarter within half a cent. Equal values do not identify the estimate basis. Differing values can reflect valid adjustments or data errors. [Aggregate basis audit](../results/basis-audit.json)

## Reproduction

Use Python 3.12–3.14 and [uv](https://docs.astral.sh/uv/). Run from the repo root. Use an identifying HTTP user agent with your contact address for SEC requests. An empty cache requires roughly 2,000 SEC and mirror requests, paced at four per second, and several gigabytes of disk. Cached files are reused. Keep the vendor extracts and local panels under ignored paths.

```sh
uv sync --locked --extra plots
uv run --locked python scripts/fetch_inputs.py
uv run --locked python -m earnings_forecasts.edgar data/constituents.csv data/annual-disclosures.json --annual-history 2024-11-30 2026-11-30 --user-agent "Research project analyst@example.com"
uv run --locked python -m earnings_forecasts.event_study --earnings data/firstrate-2025.csv data/firstrate-2026.csv --universe data/constituents.csv --disclosures data/annual-disclosures.json --exclusions results/quality-exclusions.json --output out/report.json
uv run --locked python -m earnings_forecasts.basis_audit --earnings data/firstrate-2025.csv data/firstrate-2026.csv --universe data/constituents.csv --output out/basis-audit.json --user-agent "Research project analyst@example.com"
uv run --locked python scripts/render_figures.py out/report.json out/figures
```

A fresh fetch can differ as the vendor and SEC metadata feeds are live. Compare the reported input digests and coverage before comparing scores. The repo includes the derived outputs from the recorded run. The separate date-stamped replay evaluator is available via `uv run --locked python -m earnings_forecasts --help` for inputs with explicit consensus timestamps.

## Data sources

- Analyst consensus and vendor-reported EPS supplied by FirstRate Data. The public demo extracts stay local and this repo publishes derived research. [Dataset documentation](https://firstratedata.com/fundamental-data/earnings/) · [License](https://firstratedata.com/about/license)
- SEC submissions metadata and original filings. The filing parser can read originals delivered by the public SEC API EDGAR mirror. [SEC API documentation](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) · [Filing mirror](https://sec-api.io/docs/edgar-file-and-sec-filings-download-api)
- Pinned constituent mapping and sectors. [Dataset snapshot](https://github.com/datasets/s-and-p-500-companies/tree/acefec7a862a61373ec91c7ca335b01926f70ff2)
