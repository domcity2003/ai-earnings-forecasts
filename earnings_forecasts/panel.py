"""Build issuer-quarter observations using only records available before each cutoff."""

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from math import isfinite
from typing import Callable, Iterable


@dataclass(frozen=True, order=True)
class Quarter:
    issuer: str
    fiscal_end: date


@dataclass(frozen=True)
class EPSBasis:
    currency: str
    measure: str
    share_basis: str


@dataclass(frozen=True)
class Release:
    quarter: Quarter
    announced_at: datetime
    actual: float
    basis: EPSBasis
    source: str


@dataclass(frozen=True)
class Estimate:
    quarter: Quarter
    available_at: datetime
    consensus: float
    basis: EPSBasis
    source: str


@dataclass(frozen=True)
class Evidence:
    source: str
    quote: str


@dataclass(frozen=True)
class Features:
    quarter: Quarter
    available_at: datetime
    values: dict[str, float]
    source: str
    evidence: tuple[Evidence, ...] = ()


@dataclass(frozen=True)
class Observation:
    release: Release
    cutoff: datetime
    estimate: Estimate
    controls: Features
    ai: Features | None
    prior_estimate: Estimate | None = None


def _time_index[T: (Estimate, Features)](
    records: Iterable[T], validate: Callable[[T], None]
) -> dict[Quarter, tuple[list[datetime], list[T]]]:
    groups: dict[Quarter, list[T]] = defaultdict(list)
    for record in records:
        _validate_record(record.quarter, record.available_at, record.source)
        validate(record)
        groups[record.quarter].append(record)

    result = {}
    for quarter, group in groups.items():
        ordered = sorted(group, key=lambda record: record.available_at)
        times = [record.available_at for record in ordered]
        if len(times) != len(set(times)):
            raise ValueError(f"duplicate snapshot time for {quarter}")
        result[quarter] = (times, ordered)
    return result


def _before[T](
    index: dict[Quarter, tuple[list[datetime], list[T]]], quarter: Quarter, cutoff: datetime
) -> T | None:
    if quarter not in index:
        return None
    times, records = index[quarter]
    position = bisect_left(times, cutoff)
    return records[position - 1] if position else None


def _validate_record(quarter: Quarter, timestamp: datetime, source: str) -> None:
    if timestamp.utcoffset() is None:
        raise ValueError(f"timestamp needs UTC offset for {quarter}")
    if not quarter.issuer.strip() or not source.strip():
        raise ValueError("issuer and source are required")


def _validate_eps(amount: float, basis: EPSBasis) -> None:
    if not isfinite(amount) or not all(
        part.strip() for part in (basis.currency, basis.measure, basis.share_basis)
    ):
        raise ValueError("EPS requires a finite amount and complete accounting basis")


def _validate_features(
    record: Features, columns: tuple[str, ...], *, allow_partial: bool = False
) -> None:
    keys, expected = set(record.values), set(columns)
    valid_keys = (bool(keys) and keys <= expected) if allow_partial else keys == expected
    if not valid_keys or not all(map(isfinite, record.values.values())):
        raise ValueError(f"invalid feature schema or nonfinite value for {record.quarter}")
    if any(not item.source.strip() or not item.quote.strip() for item in record.evidence):
        raise ValueError(f"evidence requires a source and quote for {record.quarter}")


def build_panel(
    releases: Iterable[Release],
    estimates: Iterable[Estimate],
    controls: Iterable[Features],
    ai: Iterable[Features],
    *,
    control_columns: tuple[str, ...],
    ai_columns: tuple[str, ...],
    horizon_days: int,
    prior_horizon_days: int | None = None,
    allow_partial_ai: bool = False,
) -> tuple[list[Observation], dict[str, int]]:
    """Return common evaluation rows and first-failure coverage counts."""
    columns = control_columns + ai_columns
    if horizon_days < 1 or not control_columns or not ai_columns or len(set(columns)) != len(columns):
        raise ValueError("require positive horizon and unique, nonempty feature blocks")
    if prior_horizon_days is not None and prior_horizon_days <= horizon_days:
        raise ValueError("prior estimate horizon must exceed the forecast horizon")

    estimate_index = _time_index(estimates, lambda row: _validate_eps(row.consensus, row.basis))
    control_index = _time_index(controls, lambda row: _validate_features(row, control_columns))
    ai_index = _time_index(
        ai, lambda row: _validate_features(row, ai_columns, allow_partial=allow_partial_ai)
    )
    coverage: Counter[str] = Counter()
    seen = set()
    panel = []
    for release in releases:
        quarter = release.quarter
        _validate_record(quarter, release.announced_at, release.source)
        _validate_eps(release.actual, release.basis)
        if quarter in seen:
            raise ValueError(f"duplicate release for {quarter}")
        seen.add(quarter)
        coverage["releases"] += 1
        announced = release.announced_at.astimezone(UTC)
        cutoff = announced - timedelta(days=horizon_days)
        estimate = _before(estimate_index, quarter, cutoff)
        if estimate is None:
            coverage["missing_pre_cutoff_estimate"] += 1
            continue
        if estimate.basis != release.basis:
            coverage["eps_basis_mismatch"] += 1
            continue
        prior = None
        if prior_horizon_days is not None:
            prior = _before(estimate_index, quarter, announced - timedelta(days=prior_horizon_days))
            if prior is None:
                coverage["missing_prior_estimate"] += 1
                continue
            if prior.basis != estimate.basis:
                coverage["prior_eps_basis_mismatch"] += 1
                continue
        control = _before(control_index, quarter, cutoff)
        if control is None:
            coverage["missing_pre_cutoff_controls"] += 1
            continue
        evidence = _before(ai_index, quarter, cutoff)
        coverage["included"] += 1
        if evidence is None:
            coverage["included_without_ai_coverage"] += 1
        panel.append(Observation(release, cutoff, estimate, control, evidence, prior))

    return sorted(panel, key=lambda row: (row.release.announced_at, row.release.quarter)), dict(coverage)
