"""Sample vendor-reported EPS against as-filed quarterly GAAP diluted EPS."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
from math import isclose
from pathlib import Path

from .edgar import NETWORK_ERRORS, EdgarClient
from .event_study import END, HOLDOUT, START, _write_json, map_events
from .firstrate import load_firstrate
from .fundamentals import extract_facts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--earnings", type=Path, nargs="+", required=True)
    parser.add_argument("--universe", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/edgar"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--user-agent", required=True)
    args = parser.parse_args()
    if args.output.resolve() in {path.resolve() for path in (*args.earnings, args.universe)}:
        parser.error("input and output files must be distinct")
    feed = load_firstrate(
        args.earnings, args.universe, window_start=START, window_end=END - timedelta(days=1),
    )
    events, _ = map_events(feed, args.cache)
    strata = defaultdict(list)
    for event, filing in events:
        if HOLDOUT <= event.release_date < END and filing.form == "10-Q":
            strata[event.sector].append((event, filing))
    sample = []
    for sector in sorted(strata):
        order = sorted(strata[sector], key=lambda item: sha256(
            f"{item[0].issuer}/{item[0].release_date}".encode()
        ).digest())
        sample.extend(order[:4])
    client = EdgarClient(args.cache, args.user_agent)

    def classify(item: tuple) -> tuple[str, str]:
        event, filing = item
        try:
            payload = client.filing_html(filing)
            gaap = extract_facts(payload.decode("utf-8", errors="replace"), filing.period_end, annual=False)
        except (*NETWORK_ERRORS, ValueError):
            return event.sector, "not_readable"
        if "eps" not in gaap:
            return event.sector, "no_unique_gaap_fact"
        status = "equals_gaap" if isclose(event.actual, gaap["eps"], rel_tol=0, abs_tol=0.005) else "differs_from_gaap"
        return event.sector, status

    with ThreadPoolExecutor(max_workers=6) as executor:
        counts = Counter()
        by_sector = defaultdict(Counter)
        for sector, status in executor.map(classify, sample):
            counts[status] += 1
            by_sector[sector][status] += 1
    _write_json(args.output, {
        "design": "Hash-selected sample of up to four matched holdout 10-Q events per sector",
        "sampled_rows": len(sample),
        "tolerance_eps": 0.005,
        "classification": dict(counts),
        "by_sector": {name: dict(counts) for name, counts in by_sector.items()},
        "interpretation": (
            "Numerical agreement with an as-filed GAAP diluted actual is a reconciliation check. "
            "It does not establish the estimate's accounting or share basis."
        ),
    })
    print(f"Sampled {len(sample)} events. {dict(counts)}")


if __name__ == "__main__":
    main()
