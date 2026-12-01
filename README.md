# AI disclosures and earnings forecast errors

Do annual filings that discuss AI deployment, usage, spending, monetization or workforce changes help explain where analyst EPS forecasts miss?

**Analyst consensus had the lowest error in the main run.** Across 1,837 earnings releases from 476 issuers, consensus had a mean absolute error of **$0.421 per share**, compared with **$0.488** for the model with all five AI disclosure features.

![Mean absolute EPS error for consensus, the controls model, and two models that add AI language.](results/figures/benchmark.png)

## Findings

- **Specific AI language added 0.42 cents of error per share** relative to the model with controls and generic AI mentions. The equal-issuer estimate was 0.37 cents worse, with a 95% issuer-bootstrap interval of 0.01 to 0.73 cents worse. Median error also rose from 18.40 to 19.05 cents.
- **The AI result depends on data quality and model sensitivity.** Leaving the four known data errors in the feed flipped the incremental AI result from a 0.42-cent loss to a 0.46-cent gain while pushing the full model's MAE to $1.569. Clipping the training residuals made financial controls useful ($0.398 MAE versus $0.421 for consensus). Specific AI language still added 0.08 cents of error, with the issuer interval crossing zero.
- **The standalone gains were small.** Monetization and use/productivity language improved MAE by 0.03 and 0.02 cents per share, respectively. Those exploratory comparisons are too small to establish a repeatable forecasting signal.

## Research design

| | |
|---|---|
| **Universe** | 500 issuers from a pinned S&P 500 constituent snapshot |
| **Training** | 1,804 releases from December 2024 through November 2025 |
| **Holdout** | December 2025 through November 2026 earnings releases |
| **Outcome** | Reported EPS minus FirstRate Data's pre-release analyst consensus |
| **Controls** | Sector, release quarter, consensus, prior surprises and as-filed annual financials |
| **AI inputs** | Generic mentions and five types of AI-related language in original 10-Ks |

Each model sees the same releases. The correction models fit a ridge regression to prior-year forecast errors and add the predicted residual to consensus. Annual filings must have been accepted before the release date. The richer model tests whether specific disclosures add value beyond financial controls and generic AI mentions. [Full methodology](docs/methodology.md) · [Machine-readable results](results/report.json)

![Paired changes in EPS forecast error by AI feature family and by holdout release quarter.](results/figures/signal-breakdown.png)

## EPS basis audit

A single issuer shows why the EPS basis matters. Tesla published both GAAP and adjusted consensus before its Q3 2026 release.

| Tesla Q3 2026 | Consensus | Actual | Surprise |
|---|---:|---:|---:|
| GAAP diluted EPS | $0.23 | $0.22 | −$0.01 |
| Adjusted diluted EPS | $0.45 | $0.48 | +$0.03 |

Comparing Tesla's GAAP actual to its adjusted consensus produces a $0.23 miss. This example uses issuer-published figures. [Tesla consensus](https://ir.tesla.com/press-release/earnings-consensus-third-quarter-2026) · [SEC earnings release](https://www.sec.gov/Archives/edgar/data/1318605/000162828026066738/exhibit9914.htm)

Across 44 sampled holdout releases, 13 vendor actuals matched as-filed GAAP diluted EPS, 26 differed, and five lacked a unique extractable GAAP fact. Differences can reflect normal EPS adjustments as well as errors. The primary benchmark uses vendor-paired EPS and removes four documented split or scaling discrepancies after inspecting large residuals. [Basis audit](results/basis-audit.json) · [Exclusion evidence](results/quality-exclusions.json)

**Scope.** The vendor supplies release dates and a pre-release consensus without a snapshot timestamp. The result is a release-event benchmark. The 10-K features measure language about AI. Direct spending and usage, a common EPS basis, and fixed-horizon forecast vintages are outside the observed data.

## Run locally

With Python 3.12–3.14 and uv installed, the tests and figure rendering work without the raw research data.

```sh
uv sync --locked --extra plots
uv run --locked python -m unittest discover -s tests -v
uv run --locked --extra plots python scripts/render_figures.py results/report.json out/figures
```

To rebuild the benchmark, follow the download and SEC ingestion commands in [Methodology](docs/methodology.md#reproduction). FirstRate Data supplies the earnings inputs under a license that permits derived research. The repo contains the code, derived results and figures. [FirstRate Data license](https://firstratedata.com/about/license)
