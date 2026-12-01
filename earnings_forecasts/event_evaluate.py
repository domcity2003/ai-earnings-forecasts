"""Compare forecasts against vendor pre-release EPS consensus on a later event holdout."""

from collections.abc import Sequence
from datetime import date, datetime
from numbers import Real

import numpy as np

from .evaluate import Array, _issuer_interval, _ridge


def _date(value: object, name: str) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    raise ValueError(f"{name} must be an ISO calendar date")


def _cik(value: object) -> str:
    digits = str(value)
    if not digits.isascii() or not digits.isdecimal() or not 0 < int(digits) < 10**10:
        raise ValueError(f"expected a nonzero SEC CIK, received {value!r}")
    return f"{int(digits):010d}"


def _number(value: object, name: str, *, nullable: bool = False) -> float:
    if value is None and nullable:
        return np.nan
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _rate(value: object, name: str) -> float:
    number = _number(value, name, nullable=True)
    if number < 0:
        raise ValueError(f"{name} must be nonnegative")
    return number


def _impute_controls(controls: Array, training: np.ndarray) -> Array:
    medians = []
    for column in controls[training].T:
        available = column[~np.isnan(column)]
        medians.append(np.median(available) if available.size else 0.0)
    return np.where(np.isnan(controls), np.asarray(medians), controls)


def _scores(errors: Array, scale: Array) -> dict:
    return {
        "mae_eps": float(errors.mean()),
        "median_absolute_error_eps": float(np.median(errors)),
        "mean_scaled_absolute_error": float(np.mean(errors / scale)),
    }


def _event_keys(rows: Sequence[dict]) -> tuple[list[str], list[date], list[date], list[date]]:
    issuers = [_cik(row["cik"]) for row in rows]
    fiscal_ends = [_date(row["fiscal_end"], "fiscal_end") for row in rows]
    releases = [_date(row["release_date"], "release_date") for row in rows]
    cutoffs = [_date(row["feature_cutoff"], "feature_cutoff") for row in rows]
    keys = set()
    for row, cik, fiscal_end, release, cutoff in zip(
        rows, issuers, fiscal_ends, releases, cutoffs, strict=True,
    ):
        key = (cik, fiscal_end)
        if key in keys:
            raise ValueError(f"duplicate issuer fiscal period {cik} {fiscal_end}")
        keys.add(key)
        if fiscal_end > release or cutoff > release:
            raise ValueError(f"invalid fiscal period or feature cutoff for {cik} {fiscal_end}")
        availability = row.get("filing_available_date")
        if availability is not None and _date(availability, "filing_available_date") >= cutoff:
            raise ValueError(
                f"filing must be available before feature cutoff for {cik} {fiscal_end}"
            )
    return issuers, fiscal_ends, releases, cutoffs


def evaluate_events(
    rows: Sequence[dict],
    *,
    holdout_start: date,
    holdout_end: date,
    control_columns: Sequence[str],
    ai_columns: Sequence[str],
    penalty: float = 10.0,
    residual_clip_quantile: float | None = None,
) -> dict:
    """Fit on earlier release dates and score the half-open holdout date range.

    The caller supplies vendor-paired EPS and features audited for the exclusive
    filing cutoff. A pre-release consensus can postdate that filing cutoff.
    """
    start = _date(holdout_start, "holdout_start")
    end = _date(holdout_end, "holdout_end")
    if start >= end:
        raise ValueError("holdout_start must precede exclusive holdout_end")
    if _number(penalty, "ridge penalty") <= 0:
        raise ValueError("ridge penalty must be positive")
    if len(set(control_columns)) != len(control_columns):
        raise ValueError("control columns require unique names")
    if not ai_columns or len(set(ai_columns)) != len(ai_columns):
        raise ValueError("AI columns require unique family names")

    issuers, fiscal_ends, releases, cutoffs = _event_keys(rows)
    training = np.array([day < start for day in releases], dtype=bool)
    holdout = np.array([start <= day < end for day in releases], dtype=bool)
    training_indices = np.flatnonzero(training)
    holdout_indices = np.flatnonzero(holdout)
    if training_indices.size < 2 or not holdout_indices.size:
        raise ValueError("event evaluation requires two training rows and at least one holdout row")
    held_issuers = np.array(issuers)[holdout]
    sectors = np.array([row.get("sector") or "Unclassified" for row in rows], dtype=str)
    consensus = np.array([_number(row["consensus"], "consensus") for row in rows])
    actual = np.array([_number(row["eps_actual"], "eps_actual") for row in rows])
    controls = np.array([
        [_number(row.get(key), key, nullable=True) for key in control_columns] for row in rows
    ])
    ai = np.array([
        [_rate((row.get("ai_features") or {}).get(key), key) for key in ai_columns]
        for row in rows
    ])
    generic = np.array([
        _rate(row.get("generic_ai_mentions"), "generic_ai_mentions") for row in rows
    ])
    known_controls, known_ai, known_generic = ~np.isnan(controls), ~np.isnan(ai), ~np.isnan(generic)
    controls_matrix = np.column_stack((
        consensus, _impute_controls(controls, training),
        sectors[:, np.newaxis] == np.unique(sectors[training]),
        known_controls, known_ai, known_generic,
    ))
    generic_term = np.log1p(np.nan_to_num(generic, nan=0.0))
    reference = np.column_stack((controls_matrix, generic_term))
    ai_terms = np.log1p(np.nan_to_num(ai, nan=0.0))
    training_target = actual[training] - consensus[training]
    clip = None
    if residual_clip_quantile is not None:
        if not 0 < residual_clip_quantile < 1:
            raise ValueError("residual clipping quantile must lie between zero and one")
        clip = float(np.quantile(np.abs(training_target), residual_clip_quantile))
        training_target = np.clip(training_target, -clip, clip)

    def fit(design: Array) -> Array:
        return consensus[holdout] + _ridge(
            design[training], training_target, design[holdout], penalty,
        )

    forecasts = {
        "consensus": consensus[holdout],
        "controls": fit(controls_matrix),
        "controls_plus_generic_mentions": fit(reference),
        "controls_plus_generic_mentions_plus_ai": fit(np.column_stack((reference, ai_terms))),
    }
    held_actual = actual[holdout]
    errors = {name: np.abs(held_actual - predicted) for name, predicted in forecasts.items()}
    reference_error = errors["controls_plus_generic_mentions"]
    full_error = errors["controls_plus_generic_mentions_plus_ai"]
    gain = reference_error - full_error
    scale = np.maximum(np.abs(consensus[holdout]), 1.0)
    unique_held_issuers = np.unique(held_issuers)
    issuer_masks = [held_issuers == cik for cik in unique_held_issuers]
    issuer_gains = np.array([gain[mask].mean() for mask in issuer_masks])
    consensus_gain = errors["consensus"] - full_error
    issuer_consensus_gains = np.array([consensus_gain[mask].mean() for mask in issuer_masks])
    leave_one = None
    if issuer_gains.size > 1:
        remaining = (issuer_gains.sum() - issuer_gains) / (issuer_gains.size - 1)
        leave_one = [float(remaining.min()), float(remaining.max())]

    def partition(labels: np.ndarray) -> dict:
        result = {}
        for label in np.unique(labels):
            mask = labels == label
            result[label] = {
                "rows": int(mask.sum()),
                "issuers": int(np.unique(held_issuers[mask]).size),
                "scores": {
                    name: _scores(error[mask], scale[mask]) for name, error in errors.items()
                },
                "ai_mae_improvement_eps": float(gain[mask].mean()),
            }
        return result

    families = {}
    for index, key in enumerate(ai_columns):
        standalone = fit(np.column_stack((reference, ai_terms[:, index])))
        remaining_terms = ai_terms[:, np.arange(len(ai_columns)) != index]
        reduced = fit(np.column_stack((reference, remaining_terms)))
        families[key] = {
            "covered_rows": int(known_ai[holdout, index].sum()),
            "positive_count_rows": int((ai[holdout, index] > 0).sum()),
            "cohort_rows": int(holdout_indices.size),
            "standalone_mae_improvement_eps": float((
                reference_error - np.abs(held_actual - standalone)
            ).mean()),
            "drop_family_mae_increase_eps": float((
                np.abs(held_actual - reduced) - full_error
            ).mean()),
        }

    quarters = np.array([
        f"{releases[index].year}-Q{(releases[index].month - 1) // 3 + 1}"
        for index in holdout_indices
    ])
    return {
        "design": "chronological_pre_release_event_benchmark",
        "limitations": (
            "EPS consensus uses the vendor's pre-release event benchmark at date precision. "
            "The filing cutoff constrains disclosure features only. These scores depend on "
            "the selection and basis alignment of the supplied events."
        ),
        "holdout_start": start.isoformat(),
        "holdout_end_exclusive": end.isoformat(),
        "last_training_release_date": max(releases[i] for i in training_indices).isoformat(),
        "training_rows": int(training_indices.size),
        "training_issuers": len({issuers[i] for i in training_indices}),
        "rows": int(holdout_indices.size),
        "issuers": int(unique_held_issuers.size),
        "ridge_penalty": float(penalty),
        "training_residual_clip_eps": clip,
        "scores": {name: _scores(error, scale) for name, error in errors.items()},
        "ai_improvement_beyond_generic_mentions_eps": float(gain.mean()),
        "ai_issuer_weighted_improvement_eps": float(issuer_gains.mean()),
        "issuer_bootstrap_95pct_interval": _issuer_interval(issuer_gains),
        "full_model_vs_consensus": {
            "mae_improvement_eps": float(consensus_gain.mean()),
            "issuer_weighted_improvement_eps": float(issuer_consensus_gains.mean()),
            "issuer_bootstrap_95pct_interval": _issuer_interval(issuer_consensus_gains),
        },
        "issuer_bootstrap_limitations": (
            "Resamples holdout issuers with their paired errors, conditional on the fitted models "
            "and observed quarters. It does not capture common shocks or training uncertainty."
        ),
        "ai_leave_one_issuer_range_eps": leave_one,
        "generic_mentions_covered_rows": int(known_generic[holdout].sum()),
        "control_covered_rows": {
            key: int(known_controls[holdout, index].sum())
            for index, key in enumerate(control_columns)
        },
        "signal_families": families,
        "by_quarter": partition(quarters),
        "by_sector": partition(sectors[holdout]),
        "predictions": [
            {
                "cik": issuers[index],
                "sector": str(sectors[index]),
                "fiscal_end": fiscal_ends[index].isoformat(),
                "release_date": releases[index].isoformat(),
                "feature_cutoff": cutoffs[index].isoformat(),
                "actual_eps": float(actual[index]),
                "forecast_eps": {
                    name: float(values[position]) for name, values in forecasts.items()
                },
            }
            for position, index in enumerate(holdout_indices)
        ],
    }
