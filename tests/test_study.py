from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from unittest import TestCase

from earnings_forecasts.__main__ import run
from earnings_forecasts.demo import broad_demo_input, demo_input, workflow_demo_input
from earnings_forecasts.evaluate import evaluate
from earnings_forecasts.panel import EPSBasis, Estimate, Features, Quarter, Release, build_panel
from earnings_forecasts.workflow import EXPOSURE, INTERACTION, REVISION

BASIS = EPSBasis("USD", "GAAP diluted", "as reported")
CONTROL = ("margin",)
AI = ("production",)
START = datetime(2025, 11, 30, 6, tzinfo=UTC)
END = datetime(2026, 11, 30, 6, tzinfo=UTC)


def records(issuer="123", release_at=START):
    quarter = Quarter(issuer, (release_at - timedelta(days=30)).date())
    available_at = release_at - timedelta(days=8)
    return (
        Release(quarter, release_at, 1.25, BASIS, "actual"),
        Estimate(quarter, available_at, 1.0, BASIS, "consensus"),
        Features(quarter, available_at, {"margin": 0.25}, "control"),
        Features(quarter, available_at, {"production": 0}, "filing"),
    )


def panel(releases, estimates, controls, ai):
    return build_panel(
        releases, estimates, controls, ai, control_columns=CONTROL, ai_columns=AI, horizon_days=7,
    )


class PanelTests(TestCase):
    def test_latest_strictly_before_cutoff(self):
        release, estimate, control, ai = records()
        cutoff = release.announced_at - timedelta(days=7)
        exact = replace(estimate, available_at=cutoff, consensus=9)
        late = replace(ai, available_at=cutoff + timedelta(days=1), values={"production": 1})
        rows, coverage = panel([release], [exact, estimate], [control], [late, ai])
        self.assertEqual(coverage["included"], 1)
        self.assertEqual(rows[0].estimate, estimate)
        self.assertEqual(rows[0].ai, ai)

    def test_missing_coverage_is_not_zero_disclosure(self):
        release, estimate, control, ai = records()
        rows, coverage = panel([release], [estimate], [control], [])
        self.assertIsNone(rows[0].ai)
        self.assertEqual(coverage["included_without_ai_coverage"], 1)
        rows, _ = panel([release], [estimate], [control], [ai])
        self.assertEqual(rows[0].ai.values["production"], 0)

    def test_excise_basis_mismatch(self):
        release, estimate, control, ai = records()
        different_basis = replace(estimate, basis=replace(BASIS, measure="Adjusted diluted"))
        rows, coverage = panel([release], [different_basis], [control], [ai])
        self.assertEqual(rows, [])
        self.assertEqual(coverage["eps_basis_mismatch"], 1)

    def test_duplicate_snapshot_and_release_are_errors(self):
        release, estimate, control, ai = records()
        with self.assertRaisesRegex(ValueError, "duplicate snapshot"):
            panel([release], [estimate, estimate], [control], [ai])
        with self.assertRaisesRegex(ValueError, "duplicate release"):
            panel([release, release], [estimate], [control], [ai])

    def test_timezone_free_snapshot_is_an_error(self):
        release, estimate, control, ai = records()
        with self.assertRaisesRegex(ValueError, "UTC offset"):
            panel(
                [release], [replace(estimate, available_at=estimate.available_at.replace(tzinfo=None))],
                [control], [ai],
            )


class StudyTests(TestCase):
    def test_broad_comparison_uses_paired_rows_and_distinguishes_coverage_from_zero(self):
        document = broad_demo_input()
        report = run(document, START, END, 7)
        self.assertEqual((report["test_issuers"], report["test_rows"]), (500, 2000))
        families = report["signal_families"]
        spending = families["AI spending"]
        values = [row["ai_features"] or {} for row in report["predictions"]]
        self.assertTrue(any(row.get("disclosed_ai_spending") == 0 for row in values))
        self.assertEqual(
            spending["covered_rows"], sum("disclosed_ai_spending" in row for row in values)
        )
        self.assertTrue(all(row["cohort_rows"] == 2000 for row in families.values()))
        self.assertGreater(
            families["Usage and productivity"]["standalone_mae_improvement_eps"],
            families["AI mentions"]["standalone_mae_improvement_eps"],
        )

    def test_ai_families_must_partition_features(self):
        document = demo_input()
        document["ai_families"] = {"Incomplete": ["production_use"]}
        with self.assertRaisesRegex(ValueError, "exactly one"):
            run(document, START, END, 7)

    def test_train_excludes_label_unavailable_at_first_test_cutoff(self):
        records_by_type = zip(
            records("1", START - timedelta(days=100)),
            records("2", START - timedelta(days=10)),
            records("3", START - timedelta(days=7)),
            records("4", START),
            records("5", END),
        )
        rows, _ = panel(*records_by_type)
        result = evaluate(
            rows, test_start=START, test_end=END, control_columns=CONTROL, ai_columns=AI,
        )
        self.assertEqual(result["training_rows"], 2)
        self.assertEqual(result["test_rows"], 1)
        self.assertEqual(result["predictions"][0]["issuer"], "4")

    def test_demo_and_unverified_feed(self):
        document = demo_input()
        result = run(document, START, END, 7)
        self.assertEqual(result["test_rows"], 120)
        self.assertEqual(result["test_issuers"], 30)
        self.assertEqual(len(result["quarters"]), 4)
        self.assertEqual(result["predictions"][0]["fiscal_end"], date(2025, 12, 31).isoformat())
        errors = result["mae_usd_per_share"]
        self.assertLess(errors["controls_plus_ai"], errors["controls"])
        self.assertGreater(result["mae_increase_without_ai_feature"]["production_use"], 0)
        with self.assertRaisesRegex(ValueError, "point-in-time"):
            run({**document, "estimate_timing": "revisable"}, START, END, 7)

    def test_workflow_study_uses_cutoff_matched_revision_and_evidence(self):
        report = run(workflow_demo_input(), START, END, 7)
        self.assertEqual(report["test_rows"], 120)
        self.assertEqual(sum(item["rows"] for item in report["workflow_cohorts"]["cohorts"].values()),
                         120)
        self.assertGreater(report["mae_increase_without_ai_feature"][INTERACTION], 0)
        scaled = next(row for row in report["predictions"]
                      if row["ai_features"] and row["ai_features"]["quantified_scale"])
        self.assertAlmostEqual(
            scaled["control_features"][REVISION],
            scaled["consensus_eps"] - scaled["prior_consensus_eps"],
        )
        self.assertEqual(scaled["ai_features"][INTERACTION], scaled["control_features"][EXPOSURE])
        self.assertIn("support requests", scaled["ai_evidence"][0]["quote"])
        self.assertAlmostEqual(
            scaled["ai_adjustment_eps"], scaled["controls_plus_ai_eps"] - scaled["controls_eps"]
        )
        self.assertTrue(scaled["control_evidence"])

    def test_workflow_excludes_revisions_at_the_30_day_cutoff(self):
        document = workflow_demo_input()
        release = next(row for row in document["releases"]
                       if datetime.fromisoformat(row["announced_at"]) >= START)
        cutoff = datetime.fromisoformat(release["announced_at"]) - timedelta(days=30)
        early = next(row for row in document["estimates"]
                     if row["issuer"] == release["issuer"] and row["fiscal_end"] == release["fiscal_end"]
                     and row["source"] == "synthetic:prior-estimate")
        early["available_at"] = cutoff.isoformat()
        report = run(document, START, END, 7)
        self.assertEqual(report["test_rows"], 119)
        self.assertEqual(report["coverage_all_input_periods"]["missing_prior_estimate"], 1)

    def test_workflow_rejects_unsourced_positive_deployment(self):
        document = workflow_demo_input()
        positive = next(row for row in document["ai"] if row["values"]["production_deployment"])
        positive.pop("evidence")
        with self.assertRaisesRegex(ValueError, "source quote"):
            run(document, START, END, 7)
