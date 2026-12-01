"""Run the same evaluation entry point for a normalized data export or the demo."""

import argparse
import json
from datetime import date, datetime
from pathlib import Path

from .demo import broad_demo_input, demo_input, workflow_demo_input
from .evaluate import evaluate
from .panel import EPSBasis, Estimate, Evidence, Features, Quarter, Release, build_panel
from .replay import render_replay
from .workflow import STUDY, prepare_workflow_study, summarize_workflow


def _quarter(row: dict) -> Quarter:
    return Quarter(row["issuer"], date.fromisoformat(row["fiscal_end"]))


def _features(row: dict) -> Features:
    return Features(
        _quarter(row), datetime.fromisoformat(row["available_at"]), row["values"], row["source"],
        tuple(Evidence(**item) for item in row.get("evidence", ())),
    )


def run(document: dict, test_start: datetime, test_end: datetime, horizon_days: int) -> dict:
    if document["estimate_timing"] != "point_in_time":
        raise ValueError("fixed-horizon evaluation requires point-in-time estimates")
    study = document.get("study", "eps_disclosure")
    if study not in ("eps_disclosure", STUDY):
        raise ValueError(f"unknown study {study!r}")
    if study == STUDY and horizon_days != 7:
        raise ValueError("workflow study fixes the primary forecast horizon at seven days")
    controls = tuple(document["control_columns"])
    ai = tuple(document["ai_columns"])
    families = None
    if "ai_families" in document:
        raw_families = document["ai_families"]
        if study == STUDY or not isinstance(raw_families, dict) or any(
            not isinstance(features, list) or any(not isinstance(name, str) for name in features)
            for features in raw_families.values()
        ):
            raise ValueError("ai_families requires a mapping of names to feature lists in the broad study")
        families = {name: tuple(features) for name, features in raw_families.items()}
    releases = (
        Release(
            _quarter(row), datetime.fromisoformat(row["announced_at"]), row["actual"],
            EPSBasis(**row["basis"]), row["source"],
        )
        for row in document["releases"]
    )
    estimates = (
        Estimate(
            _quarter(row), datetime.fromisoformat(row["available_at"]), row["consensus"],
            EPSBasis(**row["basis"]), row["source"],
        )
        for row in document["estimates"]
    )
    panel, coverage = build_panel(
        releases, estimates, map(_features, document["controls"]), map(_features, document["ai"]),
        control_columns=controls, ai_columns=ai, horizon_days=horizon_days,
        prior_horizon_days=30 if study == STUDY else None,
        allow_partial_ai=families is not None,
    )
    if study == STUDY:
        panel, controls, ai = prepare_workflow_study(panel, controls, ai)
    results = evaluate(
        panel, test_start=test_start, test_end=test_end, control_columns=controls, ai_columns=ai,
        families=families,
    )
    if study == STUDY:
        results["workflow_cohorts"] = summarize_workflow(panel, results)
    return {
        "dataset": document["dataset"],
        "study": study,
        "horizon_days": horizon_days,
        "holdout_start": test_start.isoformat(),
        "holdout_end_exclusive": test_end.isoformat(),
        "coverage_all_input_periods": coverage,
        "control_columns": controls,
        "ai_columns": ai,
        **results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="small synthetic fixture")
    source.add_argument("--broad-demo", action="store_true", help="500-issuer synthetic fixture")
    source.add_argument("--workflow-demo", action="store_true", help="synthetic workflow fixture")
    source.add_argument("--input", type=Path, help="normalized JSON data")
    parser.add_argument("--horizon-days", type=int, default=7)
    parser.add_argument("--test-start", default="2025-11-30T06:00:00Z")
    parser.add_argument("--test-end", default="2026-11-30T06:00:00Z")
    parser.add_argument("--output", type=Path, help="save the report, including row-level forecasts")
    parser.add_argument("--html", type=Path, help="save a standalone earnings replay")
    args = parser.parse_args()
    paths = [path.resolve() for path in (args.input, args.output, args.html) if path is not None]
    if len(paths) != len(set(paths)):
        parser.error("input and output paths must be distinct")
    try:
        if args.demo:
            document = demo_input()
        elif args.broad_demo:
            document = broad_demo_input()
        elif args.workflow_demo:
            document = workflow_demo_input()
        else:
            document = json.loads(args.input.read_text(encoding="utf-8"))
        result = run(
            document, datetime.fromisoformat(args.test_start),
            datetime.fromisoformat(args.test_end), args.horizon_days,
        )
        if args.output:
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                   encoding="utf-8")
        if args.html:
            args.html.write_text(render_replay(result), encoding="utf-8")
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    del result["predictions"]
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
