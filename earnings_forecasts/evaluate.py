"""Compare paired forecasts on a chronological holdout."""

from collections import defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from .panel import Observation

Array = NDArray[np.float64]


def _ridge_terms(train: Array, target: Array, test: Array, penalty: float) -> Array:
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0] = 1
    train = (train - mean) / scale
    test = (test - mean) / scale
    intercept = target.mean()
    gram = train.T @ train + penalty * np.eye(train.shape[1])
    coefficients = np.linalg.solve(gram, train.T @ (target - intercept))
    return test * coefficients


def _ridge(train: Array, target: Array, test: Array, penalty: float) -> Array:
    return target.mean() + _ridge_terms(train, target, test, penalty).sum(axis=1)


def _matrix(
    rows: Sequence[Observation], controls: tuple[str, ...], ai: tuple[str, ...],
    *, feature_coverage: bool,
) -> Array:
    coverage_columns = ai if feature_coverage else ()
    return np.array(
        [
            [
                row.estimate.consensus,
                float(row.ai is not None),
                *(row.controls.values[name] for name in controls),
                *(float(row.ai is not None and name in row.ai.values) for name in coverage_columns),
                *(row.ai.values.get(name, 0.0) if row.ai is not None else 0.0 for name in ai),
            ]
            for row in rows
        ],
        dtype=np.float64,
    )


def _target(rows: Sequence[Observation]) -> Array:
    return np.array([row.release.actual - row.estimate.consensus for row in rows])


def _issuer_interval(issuer_means: Array) -> list[float] | None:
    if len(issuer_means) < 2:
        return None
    rng = np.random.default_rng(0)
    draws = [rng.choice(issuer_means, size=len(issuer_means)).mean() for _ in range(2000)]
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def evaluate(
    panel: Sequence[Observation],
    *,
    test_start: datetime,
    test_end: datetime,
    control_columns: tuple[str, ...],
    ai_columns: tuple[str, ...],
    penalty: float = 10.0,
    families: dict[str, tuple[str, ...]] | None = None,
) -> dict:
    if test_start.utcoffset() is None or test_end.utcoffset() is None or test_start >= test_end:
        raise ValueError("holdout requires increasing timestamp bounds with UTC offsets")
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("ridge penalty must be finite and positive")
    test = [row for row in panel if test_start <= row.release.announced_at < test_end]
    if not test:
        raise ValueError("no eligible holdout rows")
    fit_before = min(row.cutoff for row in test)
    train = [row for row in panel if row.release.announced_at < fit_before]
    if len(train) < 2:
        raise ValueError("need at least two releases known before the first holdout cutoff")
    if {row.release.basis.currency for row in train + test} != {"USD"}:
        raise ValueError("this study pools USD EPS only")

    if families is not None:
        members = [name for features in families.values() for name in features]
        if (sorted(members) != sorted(ai_columns)
                or any(not family.strip() or not features for family, features in families.items())):
            raise ValueError("each AI feature must belong to exactly one named, nonempty family")
    train_matrix = _matrix(train, control_columns, ai_columns, feature_coverage=families is not None)
    test_matrix = _matrix(test, control_columns, ai_columns, feature_coverage=families is not None)
    train_target, actual = _target(train), _target(test)
    control_width = train_matrix.shape[1] - len(ai_columns)
    controls_prediction = _ridge(
        train_matrix[:, :control_width], train_target, test_matrix[:, :control_width], penalty
    )
    full_terms = _ridge_terms(train_matrix, train_target, test_matrix, penalty)
    ai_prediction = train_target.mean() + full_terms.sum(axis=1)
    errors = {
        "consensus": np.abs(actual),
        "controls": np.abs(actual - controls_prediction),
        "controls_plus_ai": np.abs(actual - ai_prediction),
    }
    gain = errors["controls"] - errors["controls_plus_ai"]
    feature_ablation = {}
    for index, feature in enumerate(ai_columns, start=control_width):
        kept = np.arange(train_matrix.shape[1]) != index
        reduced = _ridge(train_matrix[:, kept], train_target, test_matrix[:, kept], penalty)
        feature_ablation[feature] = float(
            (np.abs(actual - reduced) - errors["controls_plus_ai"]).mean()
        )
    groups = defaultdict(list)
    issuers = defaultdict(list)
    predictions = []
    for index, row in enumerate(test):
        quarter = row.release.quarter
        released = row.release.announced_at.astimezone(UTC)
        groups[f"{released.year}-Q{(released.month - 1) // 3 + 1}"].append(index)
        issuers[quarter.issuer].append(gain[index])
        predictions.append(
            {
                "issuer": quarter.issuer,
                "fiscal_end": quarter.fiscal_end.isoformat(),
                "release_at": released.isoformat(),
                "cutoff": row.cutoff.isoformat(),
                "actual_eps": row.release.actual,
                "consensus_eps": row.estimate.consensus,
                "prior_consensus_eps": row.prior_estimate.consensus if row.prior_estimate else None,
                "prior_consensus_available_at": (
                    row.prior_estimate.available_at.isoformat() if row.prior_estimate else None
                ),
                "prior_consensus_source": row.prior_estimate.source if row.prior_estimate else None,
                "controls_eps": float(row.estimate.consensus + controls_prediction[index]),
                "controls_plus_ai_eps": float(row.estimate.consensus + ai_prediction[index]),
                "ai_adjustment_eps": float(ai_prediction[index] - controls_prediction[index]),
                "ai_terms_eps": {
                    name: float(term)
                    for name, term in zip(ai_columns, full_terms[index, control_width:], strict=True)
                },
                "ai_features": row.ai.values if row.ai else None,
                "ai_evidence": [asdict(item) for item in row.ai.evidence] if row.ai else [],
                "release_source": row.release.source,
                "estimate_source": row.estimate.source,
                "estimate_available_at": row.estimate.available_at.isoformat(),
                "control_source": row.controls.source,
                "control_features": row.controls.values,
                "control_evidence": [asdict(item) for item in row.controls.evidence],
                "controls_available_at": row.controls.available_at.isoformat(),
                "ai_source": row.ai.source if row.ai else None,
                "ai_available_at": row.ai.available_at.isoformat() if row.ai else None,
            }
        )
    issuer_means = np.array([np.mean(values) for values in issuers.values()])
    result = {
        "fit_labels_available_before": fit_before.isoformat(),
        "training_rows": len(train),
        "test_rows": len(test),
        "test_issuers": len(issuers),
        "test_rows_with_ai_coverage": sum(row.ai is not None for row in test),
        "ridge_penalty": penalty,
        "mae_usd_per_share": {name: float(values.mean()) for name, values in errors.items()},
        "mae_increase_without_ai_feature": feature_ablation,
        "issuer_weighted_ai_mae_improvement": float(issuer_means.mean()),
        "issuer_bootstrap_95pct_interval": _issuer_interval(issuer_means),
        "quarters": {
            quarter: {
                "rows": len(indices),
                "mae_usd_per_share": {
                    name: float(values[indices].mean()) for name, values in errors.items()
                },
            }
            for quarter, indices in sorted(groups.items())
        },
        "predictions": predictions,
    }
    if families is not None:
        model_columns = np.arange(test_matrix.shape[1])
        column_index = {name: index for index, name in enumerate(ai_columns, start=control_width)}

        def model_error(mask: NDArray[np.bool_]) -> Array:
            return np.abs(actual - _ridge(
                train_matrix[:, mask], train_target, test_matrix[:, mask], penalty
            ))

        result["signal_families"] = {}
        for name, features in families.items():
            included = np.isin(model_columns, [column_index[feature] for feature in features])
            standalone_gain = errors["controls"] - model_error(
                (model_columns < control_width) | included
            )
            drop_gain = model_error(~included) - errors["controls_plus_ai"]
            result["signal_families"][name] = _family_summary(
                features, test, groups, standalone_gain, drop_gain,
            )
    return result


def _family_summary(
    features: tuple[str, ...], test: Sequence[Observation], quarters: dict[str, list[int]],
    standalone_gain: Array, drop_gain: Array,
) -> dict:
    by_issuer = defaultdict(list)
    covered = []
    covered_issuers = set()
    for row, gain in zip(test, standalone_gain, strict=True):
        issuer = row.release.quarter.issuer
        by_issuer[issuer].append(gain)
        observed = row.ai is not None and any(name in row.ai.values for name in features)
        covered.append(observed)
        if observed:
            covered_issuers.add(issuer)
    issuer_means = np.array([np.mean(values) for values in by_issuer.values()])
    return {
        "features": list(features),
        "cohort_rows": len(test),
        "covered_rows": sum(covered),
        "covered_issuers": len(covered_issuers),
        "standalone_mae_improvement_eps": float(standalone_gain.mean()),
        "drop_family_mae_increase_eps": float(drop_gain.mean()),
        "issuer_weighted_standalone_improvement_eps": float(issuer_means.mean()),
        "issuer_bootstrap_95pct_interval_eps": _issuer_interval(issuer_means),
        "quarters": {
            quarter: {
                "rows": len(indices),
                "covered_rows": sum(covered[index] for index in indices),
                "standalone_mae_improvement_eps": float(standalone_gain[indices].mean()),
            }
            for quarter, indices in sorted(quarters.items())
        },
    }
