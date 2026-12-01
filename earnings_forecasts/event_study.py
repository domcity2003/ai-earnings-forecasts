"""Build and evaluate the FirstRate and EDGAR earnings-event research panel."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date, datetime, timedelta
from hashlib import sha256
from math import log1p
from pathlib import Path

from .edgar import EASTERN, SIGNALS, Filing, periodic_filings
from .event_evaluate import evaluate_events
from .firstrate import FirstRate, FirstRateRow, load_firstrate
from .fundamentals import extract_facts


START = date(2024, 11, 30)
HOLDOUT = date(2025, 11, 30)
END = date(2026, 11, 30)
CONTROLS = (
    "release_calendar_quarter", "last_surprise_eps", "last_absolute_surprise_eps",
    "last_consensus_eps", "filing_age_days", "log_filing_words", "log_assets", "log_revenue",
    "net_margin", "operating_margin", "capex_to_sales", "operating_cash_to_sales",
    "liabilities_to_assets", "annual_diluted_eps",
)


def match_period(release_date: date, filings: list[Filing]) -> tuple[Filing | None, str]:
    """Require a unique fiscal end among original filings issued within 30 days."""
    eligible = [
        filing for filing in filings
        if 0 <= (filing.accepted_at.astimezone(EASTERN).date() - release_date).days <= 30
        and 0 < (release_date - filing.period_end).days <= 120
    ]
    if not eligible:
        return None, "no_nearby_periodic_filing"
    if len({filing.period_end for filing in eligible}) != 1:
        return None, "ambiguous_fiscal_period"
    return min(eligible, key=lambda filing: filing.accepted_at), "matched"


def map_events(feed: FirstRate, cache: Path) -> tuple[list[tuple[FirstRateRow, Filing]], dict]:
    filings = {}
    accepted = []
    coverage: dict[str, Counter] = defaultdict(Counter)
    for event in feed.rows:
        bucket = "training" if event.release_date < HOLDOUT else "holdout"
        coverage[bucket]["vendor_pairs"] += 1
        if event.issuer not in filings:
            path = cache / "submissions" / f"{event.issuer}.json"
            filings[event.issuer] = periodic_filings(json.loads(path.read_bytes())) if path.is_file() else None
        candidates = filings[event.issuer]
        if candidates is None:
            coverage[bucket]["missing_sec_metadata"] += 1
            continue
        fiscal, reason = match_period(event.release_date, candidates)
        if fiscal is None:
            coverage[bucket][reason] += 1
            continue
        accepted.append((event, fiscal))
    multiplicity = Counter((event.issuer, filing.period_end) for event, filing in accepted)
    unique = []
    for event, filing in accepted:
        bucket = "training" if event.release_date < HOLDOUT else "holdout"
        if multiplicity[event.issuer, filing.period_end] > 1:
            coverage[bucket]["duplicate_issuer_quarter"] += 1
            continue
        coverage[bucket]["matched_fiscal_period"] += 1
        if filing.accepted_at.astimezone(EASTERN).date() == event.release_date:
            coverage[bucket]["periodic_filing_same_day"] += 1
        unique.append((event, filing))
    return sorted(unique, key=lambda pair: (pair[0].release_date, pair[0].issuer)), {
        period: dict(values) for period, values in coverage.items()
    }


def attach_filing_controls(row: dict, filing: dict, facts: dict) -> None:
    revenue, assets = facts.get("revenue"), facts.get("assets")
    row["log_assets"] = log1p(assets) if assets and assets > 0 else None
    row["log_revenue"] = log1p(revenue) if revenue and revenue > 0 else None
    for control, fact in (
        ("net_margin", "net_income"), ("operating_margin", "operating_income"),
        ("capex_to_sales", "capex"), ("operating_cash_to_sales", "operating_cash"),
    ):
        if revenue and revenue > 0 and fact in facts:
            row[control] = facts[fact] / revenue
    if assets and assets > 0 and "liabilities" in facts:
        row["liabilities_to_assets"] = facts["liabilities"] / assets
    row["annual_diluted_eps"] = facts.get("eps")
    row["log_filing_words"] = log1p(filing["words"])
    row["filing_source"] = filing["source"]
    row["filing_document_sha256"] = filing["document_sha256"]
    row["generic_ai_mentions"] = 10_000 * filing["counts"]["mentions"] / filing["words"]
    row["ai_features"] = {
        name: 10_000 * filing["counts"][name] / filing["words"] for name in SIGNALS
    }


def build_events(events: list[tuple[FirstRateRow, Filing]], disclosures: list[dict], cache: Path) -> list[dict]:
    by_issuer: dict[str, list[tuple[date, dict]]] = defaultdict(list)
    for filing in disclosures:
        if "accepted_at" in filing:
            available = datetime.fromisoformat(filing["accepted_at"]).astimezone(EASTERN).date()
            by_issuer[filing["cik"]].append((available, filing))
    rows = []
    annual_facts: dict[str, dict] = {}
    for event, period in events:
        row = {
            "cik": event.issuer, "ticker": event.ticker, "sector": event.sector,
            "fiscal_end": period.period_end.isoformat(), "period_source": period.source,
            "release_date": event.release_date.isoformat(), "feature_cutoff": event.release_date.isoformat(),
            "consensus": event.consensus, "eps_actual": event.actual,
            "release_calendar_quarter": (event.release_date.month - 1) // 3 + 1,
        }
        available_filing = max(
            ((available, filing) for available, filing in by_issuer[event.issuer]
             if available < event.release_date and date.fromisoformat(filing["period_end"]) <= period.period_end),
            key=lambda candidate: (candidate[1]["period_end"], candidate[0]), default=None,
        )
        if available_filing:
            available, filing = available_filing
            row["filing_available_date"] = available.isoformat()
            row["filing_age_days"] = (event.release_date - available).days
            row["filing_status"] = filing["status"]
            if filing["status"] == "observed":
                accession = filing["accession"]
                if accession not in annual_facts:
                    original = cache / "filings" / event.issuer / f"{accession}.html"
                    payload = original.read_bytes()
                    if sha256(payload).hexdigest() != filing["document_sha256"]:
                        raise ValueError(f"Filing content changed after collection for {accession}")
                    annual_facts[accession] = extract_facts(
                        payload.decode("utf-8", errors="replace"),
                        date.fromisoformat(filing["period_end"]), annual=True,
                    )
                attach_filing_controls(row, filing, annual_facts[accession])
        else:
            row["filing_status"] = "no_prior_annual_filing"
        rows.append(row)
    return rows


def with_earnings_history(rows: list[dict]) -> list[dict]:
    prior = {}
    result = []
    for row in sorted(rows, key=lambda event: (event["release_date"], event["cik"])):
        enriched = row.copy()
        previous = prior.get(row["cik"])
        if previous and previous["release_date"] < row["release_date"]:
            enriched["last_consensus_eps"] = previous["consensus"]
            enriched["last_surprise_eps"] = previous["eps_actual"] - previous["consensus"]
            enriched["last_absolute_surprise_eps"] = abs(enriched["last_surprise_eps"])
        prior[row["cik"]] = row
        result.append(enriched)
    return result


def _summary(report: dict) -> dict:
    return {key: report[key] for key in (
        "training_rows", "rows", "training_residual_clip_eps", "scores",
        "ai_improvement_beyond_generic_mentions_eps", "ai_issuer_weighted_improvement_eps",
        "issuer_bootstrap_95pct_interval",
    )}


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False, default=lambda item: item.isoformat()) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--earnings", type=Path, nargs="+", required=True)
    parser.add_argument("--universe", type=Path, required=True)
    parser.add_argument("--disclosures", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/edgar"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclusions", type=Path, help="documented issuer/date quality exclusions")
    parser.add_argument("--panel", type=Path, help="local research panel with vendor EPS")
    args = parser.parse_args()
    paths = [*args.earnings, args.universe, args.disclosures, args.output]
    if args.exclusions:
        paths.append(args.exclusions)
    if args.panel:
        paths.append(args.panel)
    if len({path.resolve() for path in paths}) != len(paths):
        parser.error("input and output files must be distinct")
    feed = load_firstrate(args.earnings, args.universe, window_start=START, window_end=END - timedelta(days=1))
    pairs, match_coverage = map_events(feed, args.cache)
    disclosure_bytes = args.disclosures.read_bytes()
    exclusion_bytes = args.exclusions.read_bytes() if args.exclusions else b"[]"
    original = build_events(pairs, json.loads(disclosure_bytes), args.cache)
    exclusions = json.loads(exclusion_bytes)
    excluded_keys = {(row["cik"], row["release_date"]) for row in exclusions}
    rows = with_earnings_history([
        row for row in original if (row["cik"], row["release_date"]) not in excluded_keys
    ])
    evaluation = {
        "holdout_start": HOLDOUT, "holdout_end": END, "control_columns": CONTROLS,
        "ai_columns": tuple(SIGNALS),
    }
    report = evaluate_events(rows, **evaluation)
    del report["predictions"]
    sensitivity = evaluate_events(rows, **evaluation, residual_clip_quantile=0.975)
    report.update({
        "sources": [asdict(source) for source in feed.sources],
        "annual_disclosures_sha256": sha256(disclosure_bytes).hexdigest(),
        "quality_exclusions_sha256": sha256(exclusion_bytes).hexdigest(),
        "consensus_timing": feed.consensus_timing,
        "eps_basis": feed.eps_basis,
        "vendor_coverage": feed.coverage,
        "match_coverage": match_coverage,
        "documented_quality_exclusions": len(original) - len(rows),
        "clipped_training_sensitivity": _summary(sensitivity),
        "unfiltered_sensitivity": _summary(
            evaluate_events(with_earnings_history(original), **evaluation)
        ) if len(original) != len(rows) else None,
        "holdout_filing_status": dict(Counter(
            row["filing_status"] for row in rows if HOLDOUT.isoformat() <= row["release_date"]
        )),
    })
    _write_json(args.output, report)
    if args.panel:
        _write_json(args.panel, rows)
    print(f"Training {report['training_rows']} releases; evaluated {report['rows']} holdout releases.")


if __name__ == "__main__":
    main()
