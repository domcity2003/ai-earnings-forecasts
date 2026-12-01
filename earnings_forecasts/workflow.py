"""Prespecified test of scaled internal AI deployment and operating-cost exposure."""

from dataclasses import replace
from datetime import datetime
from statistics import mean, median

from .panel import Observation

STUDY = "workflow_deployment"
EXPOSURE = "workflow_cost_share_of_revenue"
REVISION = "consensus_revision_eps"
AI_INPUTS = ("production_deployment", "quantified_scale")
INTERACTION = "quantified_scale_x_cost_exposure"


def prepare_workflow_study(
    panel: list[Observation], control_columns: tuple[str, ...], ai_columns: tuple[str, ...]
) -> tuple[list[Observation], tuple[str, ...], tuple[str, ...]]:
    if EXPOSURE not in control_columns or REVISION in control_columns or INTERACTION in control_columns:
        raise ValueError(f"workflow controls must include {EXPOSURE} and reserve derived columns")
    if ai_columns != AI_INPUTS or any(name in control_columns for name in AI_INPUTS):
        raise ValueError(f"workflow AI columns must be {AI_INPUTS}")

    prepared = []
    for row in panel:
        quarter = row.release.quarter
        if row.prior_estimate is None:
            raise ValueError(f"workflow study requires two consensus horizons for {quarter}")
        exposure = row.controls.values[EXPOSURE]
        if exposure < 0 or not row.controls.evidence:
            raise ValueError(f"workflow cost exposure must be nonnegative and sourced for {quarter}")
        revision = row.estimate.consensus - row.prior_estimate.consensus
        controls = replace(row.controls, values={**row.controls.values, REVISION: revision})
        ai = row.ai
        if ai is not None:
            deployment, scale = (ai.values[name] for name in AI_INPUTS)
            if deployment not in (0, 1) or scale not in (0, 1) or scale > deployment:
                raise ValueError(f"workflow labels require a scaled production deployment for {quarter}")
            if deployment and not ai.evidence:
                raise ValueError(f"production deployment needs a source quote for {quarter}")
            ai = replace(ai, values={**ai.values, INTERACTION: scale * exposure})
        prepared.append(replace(row, controls=controls, ai=ai))
    return prepared, (*control_columns, REVISION), (*ai_columns, INTERACTION)


def summarize_workflow(panel: list[Observation], results: dict) -> dict:
    fit_before = datetime.fromisoformat(results["fit_labels_available_before"])
    cutoff = median(
        row.controls.values[EXPOSURE] for row in panel if row.release.announced_at < fit_before
    )
    cohorts: dict[str, list[dict]] = {
        "disclosure_unavailable": [],
        "no_documented_deployment": [],
        "deployment_without_quantified_scale": [],
        "scaled_at_or_below_median_exposure": [],
        "scaled_above_median_exposure": [],
    }
    for row in results["predictions"]:
        ai = row["ai_features"]
        if ai is None:
            cohort = "disclosure_unavailable"
        elif not ai["production_deployment"]:
            cohort = "no_documented_deployment"
        elif not ai["quantified_scale"]:
            cohort = "deployment_without_quantified_scale"
        elif row["control_features"][EXPOSURE] <= cutoff:
            cohort = "scaled_at_or_below_median_exposure"
        else:
            cohort = "scaled_above_median_exposure"
        cohorts[cohort].append(row)

    summaries = {}
    for name, rows in cohorts.items():
        summaries[name] = {
            "rows": len(rows),
            "issuers": len({row["issuer"] for row in rows}),
            "controls_mean_signed_error_eps": (
                mean(row["actual_eps"] - row["controls_eps"] for row in rows) if rows else None
            ),
            "mean_absolute_error_improvement_eps": (
                mean(abs(row["actual_eps"] - row["controls_eps"])
                     - abs(row["actual_eps"] - row["controls_plus_ai_eps"]) for row in rows)
                if rows else None
            ),
        }
    return {"training_median_cost_share": cutoff, "cohorts": summaries}
