import json
from datetime import date
from unittest import TestCase

from earnings_forecasts.event_evaluate import evaluate_events


def event_rows():
    calendar = (
        ("2025-09-30", "2025-11-02"),
        ("2025-10-31", "2025-11-30"),
        ("2026-03-31", "2026-04-27"),
        ("2026-09-30", "2026-11-30"),
    )
    return [
        {
            "cik": str(index),
            "sector": ("Industrials", "Technology")[index % 2],
            "fiscal_end": fiscal_end,
            "release_date": release,
            "feature_cutoff": release,
            "filing_available_date": fiscal_end,
            "consensus": 1.0,
            "eps_actual": 1.0 + index % 3,
            "n_ests": None if index % 4 == 0 else 10,
            "generic_ai_mentions": 3,
            "ai_features": {"product": index % 3, "spending": None},
        }
        for fiscal_end, release in calendar
        for index in range(1, 19)
    ]


def score(rows):
    return evaluate_events(
        rows,
        holdout_start=date(2025, 11, 30),
        holdout_end=date(2026, 11, 30),
        control_columns=("n_ests",),
        ai_columns=("product", "spending"),
    )


class EventEvaluationTests(TestCase):
    def test_holdout_rows_are_paired_and_segmented(self):
        result = score(event_rows())
        self.assertEqual(result["training_rows"], 18)
        self.assertEqual(result["last_training_release_date"], "2025-11-02")
        self.assertEqual(result["rows"], 36)
        self.assertEqual(result["issuers"], 18)
        self.assertEqual(set(result["by_quarter"]), {"2025-Q4", "2026-Q2"})
        self.assertEqual(set(result["by_sector"]), {"Industrials", "Technology"})
        self.assertEqual(result["control_covered_rows"]["n_ests"], 28)
        self.assertEqual(result["signal_families"]["spending"]["covered_rows"], 0)
        self.assertEqual(result["signal_families"]["product"]["positive_count_rows"], 24)
        self.assertEqual(result["signal_families"]["product"]["cohort_rows"], 36)
        self.assertGreater(result["ai_improvement_beyond_generic_mentions_eps"], 0.0)
        self.assertEqual(len(result["issuer_bootstrap_95pct_interval"]), 2)
        json.dumps(result, allow_nan=False)

    def test_holdout_labels_and_post_window_data_cannot_change_predictions(self):
        rows = event_rows()
        original = score(rows)
        for row in rows:
            if row["release_date"] >= "2025-11-30":
                row["eps_actual"] = -5000.0
            if row["release_date"] >= "2026-11-30":
                row["n_ests"] = 10000
                row["ai_features"] = {"product": 90000}
        revised = score(rows)
        self.assertEqual(
            [row["forecast_eps"] for row in original["predictions"]],
            [row["forecast_eps"] for row in revised["predictions"]],
        )
        self.assertNotEqual(original["scores"], revised["scores"])

    def test_filing_cutoff_and_issuer_period_identity(self):
        rows = event_rows()
        with self.assertRaisesRegex(ValueError, "duplicate issuer fiscal period"):
            score([*rows, {**rows[0], "cik": "0000000001"}])
        rows[0]["filing_available_date"] = rows[0]["feature_cutoff"]
        with self.assertRaisesRegex(ValueError, "filing must be available before feature cutoff"):
            score(rows)
