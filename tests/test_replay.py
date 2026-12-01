from datetime import UTC, datetime
from unittest import TestCase

from earnings_forecasts.__main__ import run
from earnings_forecasts.demo import demo_input
from earnings_forecasts.replay import render_replay


class ReplayTests(TestCase):
    @classmethod
    def setUpClass(cls):
        start = datetime(2025, 11, 30, 6, tzinfo=UTC)
        end = datetime(2026, 11, 30, 6, tzinfo=UTC)
        cls.report = run(demo_input(), start, end, 7)

    def test_offline_report_renders_summary_and_each_release(self):
        document = render_replay(self.report)
        self.assertTrue(document.startswith("<!doctype html>"))
        self.assertIn("Synthetic demonstration", document)
        self.assertIn("Holdout forecast error", document)
        self.assertIn("Release quarters", document)
        self.assertIn("AI model change vs. controls", document)
        self.assertIn("AI input coverage unavailable.", document)
        self.assertIn('id="release-search"', document)
        self.assertNotIn('<script src=', document)
        self.assertEqual(document.count('<details data-key='), self.report["test_rows"])

    def test_release_provenance_and_evidence_are_escaped(self):
        untrusted = '<img src=x onerror="example()"> & </script>'
        prediction = {
            **self.report["predictions"][0],
            "issuer": untrusted,
            "ai_features": {},
            "ai_terms_eps": {untrusted: 0.0123},
            "ai_evidence": [{"source": untrusted, "quote": untrusted}],
            "prior_consensus_eps": 1.2345,
            "prior_consensus_source": untrusted,
            "prior_consensus_available_at": "2026-01-01T00:00:00+00:00",
            "ai_adjustment_eps": -0.1234,
            "control_features": {"workflow_cost_share_of_revenue": 0.1234},
            "control_evidence": [{"source": "filing", "quote": "Costs were <5% & revised."}],
        }
        document = render_replay({**self.report, "dataset": untrusted, "predictions": [prediction]})
        escaped = '&lt;img src=x onerror=&quot;example()&quot;&gt; &amp; &lt;/script&gt;'
        self.assertNotIn(untrusted, document)
        self.assertIn(f'<blockquote>{escaped}</blockquote>', document)
        self.assertIn(f'<figcaption class="provenance">{escaped}</figcaption>', document)
        self.assertIn("Prior consensus snapshot</dt><dd>1.2345", document)
        self.assertIn(f"{escaped} · 2026-01-01T00:00:00+00:00", document)
        self.assertIn("AI model change vs. controls</dt><dd>-0.1234", document)
        self.assertIn(f"<dt>{escaped}</dt><dd>+0.0123", document)
        self.assertIn("Share of revenue</dt><dd>12.34%", document)
        self.assertIn("<blockquote>Costs were &lt;5% &amp; revised.</blockquote>", document)
        self.assertNotIn("Synthetic demonstration", document)

    def test_optional_workflow_cohorts_show_empty_rows_without_numeric_claims(self):
        workflow_cohorts = {
            "training_median_cost_share": 0.31,
            "cohorts": {
                "scaled_at_or_below_median_exposure": {
                    "rows": 0,
                    "issuers": 0,
                    "controls_mean_signed_error_eps": None,
                    "mean_absolute_error_improvement_eps": None,
                },
            },
        }
        document = render_replay({**self.report, "workflow_cohorts": workflow_cohorts})
        self.assertIn("training was 31.0% of revenue", document)
        self.assertIn("Quantified scale, cost exposure at or below median</th>", document)
        self.assertIn("<td>0</td><td>0</td><td>—</td><td>—</td>", document)

    def test_signal_families_show_coverage_and_paired_comparisons(self):
        report = {
            **self.report,
            "signal_families": {
                "Spending & revenue": {
                    "covered_rows": 35,
                    "cohort_rows": 30,
                    "standalone_mae_improvement_eps": 0.0123,
                    "drop_family_mae_increase_eps": -0.0045,
                },
            },
        }
        document = render_replay(report)
        self.assertIn("AI signal families", document)
        self.assertIn("the same paired releases", document)
        self.assertIn("Spending &amp; revenue</th>", document)
        self.assertIn("<td>35</td><td>30</td><td>+0.0123</td><td>-0.0045</td>", document)
        self.assertNotIn("AI signal families", render_replay({**report, "signal_families": {}}))
