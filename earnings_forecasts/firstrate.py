"""Normalize FirstRate's date-range earnings export against a pinned symbol universe."""

import csv
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from hashlib import sha256
from io import StringIO
from math import isfinite
from pathlib import Path


EPS_BASIS = "Unverified vendor EPS accounting and share basis"
CONSENSUS_TIMING = "Vendor pre-release consensus without an observed-at timestamp"
_EARNINGS_COLUMNS = {"ticker", "date", "eps_estimate", "eps_reported", "release_time"}
_CONSTITUENT_COLUMNS = {"Symbol", "CIK", "GICS Sector"}
_SESSIONS = {
    "": None, "before_open": "before_open", "after_close": "after_close",
    "BMO": "before_open", "AMC": "after_close", "in_hours": "in_hours",
}


@dataclass(frozen=True)
class FirstRateSource:
    file: str
    sha256: str
    first_report_date: date | None = None
    last_report_date: date | None = None


@dataclass(frozen=True)
class FirstRateRow:
    issuer: str
    ticker: str
    sector: str
    release_date: date
    release_time: str | None
    consensus: float
    actual: float
    source: str


@dataclass(frozen=True)
class FirstRate:
    rows: tuple[FirstRateRow, ...]
    sources: tuple[FirstRateSource, ...]
    coverage: dict[str, int]
    first_report_date: date
    last_report_date: date
    eps_basis: str = EPS_BASIS
    consensus_timing: str = CONSENSUS_TIMING


@dataclass(frozen=True)
class _Earnings:
    consensus: float | None
    actual: float | None
    release_time: str | None


def _read(path: Path, expected: set[str]) -> tuple[bytes, csv.DictReader]:
    contents = path.read_bytes()
    reader = csv.DictReader(StringIO(contents.decode("utf-8-sig"), newline=""))
    columns = reader.fieldnames or []
    if len(columns) != len(set(columns)) or not expected <= set(columns):
        raise ValueError(f"Unexpected columns in {path.name}")
    return contents, reader


def _constituents(path: Path) -> tuple[dict[str, tuple[str, str]], FirstRateSource]:
    contents, reader = _read(path, _CONSTITUENT_COLUMNS)
    symbols = {}
    for row in reader:
        symbol, cik, sector = (row[key].strip() for key in ("Symbol", "CIK", "GICS Sector"))
        if not symbol or not sector or symbol in symbols:
            raise ValueError(f"Invalid or duplicate constituent ticker {symbol!r}")
        if not cik.isascii() or not cik.isdecimal() or not 0 < int(cik) < 10**10:
            raise ValueError(f"Invalid constituent CIK {cik!r} for {symbol}")
        symbols[symbol] = (f"{int(cik):010d}", sector)
    if not symbols:
        raise ValueError("Constituent list is empty")
    return symbols, FirstRateSource(path.name, sha256(contents).hexdigest())


def _eps(value: str) -> float | None:
    if value == "":
        return None
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"FirstRate EPS must be finite, received {value!r}")
    return result


def load_firstrate(
    earnings_paths: Iterable[Path],
    constituents_path: Path,
    *,
    window_start: date,
    window_end: date,
) -> FirstRate:
    """Read the inclusive release-date window, keeping an exact symbol match for each CIK.

    For a CIK with more than one listing, keep the lexicographically first symbol
    in the pinned universe regardless of forecast availability. The vendor supplies
    neither fiscal period ends nor snapshot timestamps, so those are not inferred.
    The first and last observed vendor dates must be within a week of the window
    endpoints to allow weekends and holidays while catching truncated downloads.
    """
    paths = sorted(earnings_paths, key=lambda path: path.name)
    if window_end < window_start or not paths:
        raise ValueError("Require a valid date window and at least one earnings CSV")
    if len({path.name for path in paths}) != len(paths):
        raise ValueError("Earnings CSV file names must be unique for provenance")

    symbols, constituent_source = _constituents(constituents_path)
    canonical = {}
    for ticker in sorted(symbols):
        canonical.setdefault(symbols[ticker][0], ticker)

    coverage: Counter[str] = Counter({
        "constituent_tickers": len(symbols), "constituent_issuers": len(canonical),
    })
    sources = [constituent_source]
    events: dict[tuple[str, date], dict[_Earnings, str]] = defaultdict(dict)
    observed_dates: set[date] = set()
    for path in paths:
        contents, reader = _read(path, _EARNINGS_COLUMNS)
        file_dates: set[date] = set()
        for row in reader:
            reported = date.fromisoformat(row["date"])
            file_dates.add(reported)
            if not window_start <= reported <= window_end:
                coverage["outside_window"] += 1
                continue
            observed_dates.add(reported)
            coverage["vendor_rows_in_window"] += 1
            ticker = row["ticker"]
            if ticker not in symbols:
                coverage["outside_constituents"] += 1
                continue
            issuer, _ = symbols[ticker]
            if canonical[issuer] != ticker:
                coverage["noncanonical_share_class"] += 1
                continue
            session = row["release_time"]
            if session not in _SESSIONS:
                raise ValueError(f"Unknown FirstRate release time {session!r}")
            event = _Earnings(
                _eps(row["eps_estimate"]), _eps(row["eps_reported"]), _SESSIONS[session],
            )
            candidates = events[ticker, reported]
            if event in candidates:
                coverage["duplicate_vendor_rows"] += 1
            candidates.setdefault(event, path.name)
        if not file_dates:
            raise ValueError(f"No release dates in {path.name}")
        sources.append(FirstRateSource(
            path.name, sha256(contents).hexdigest(), min(file_dates), max(file_dates),
        ))

    if not observed_dates:
        raise ValueError("No vendor release dates in the requested window")
    first_date, last_date = min(observed_dates), max(observed_dates)
    tolerance = timedelta(days=7)
    if first_date - window_start > tolerance or window_end - last_date > tolerance:
        raise ValueError(
            f"Vendor release dates do not span the requested window: {first_date} to {last_date}"
        )

    rows = []
    for (ticker, reported), candidates in sorted(events.items()):
        if len(candidates) != 1:
            coverage["conflicting_ticker_dates"] += 1
            continue
        (event, source), = candidates.items()
        if event.consensus is None or event.actual is None:
            coverage["missing_eps_pair"] += 1
            continue
        issuer, sector = symbols[ticker]
        rows.append(FirstRateRow(
            issuer, ticker, sector, reported, event.release_time, event.consensus, event.actual,
            source,
        ))
    coverage["included"] = len(rows)
    coverage["included_issuers"] = len({row.issuer for row in rows})
    return FirstRate(
        tuple(sorted(rows, key=lambda row: (row.release_date, row.issuer))),
        tuple(sources), dict(sorted(coverage.items())), first_date, last_date,
    )
