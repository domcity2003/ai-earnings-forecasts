import csv
from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from earnings_forecasts.firstrate import load_firstrate


START = date(2026, 10, 1)
END = date(2026, 10, 31)


class FirstRateTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.constituents = self.root / "constituents.csv"
        self.constituents.write_text(
            "Symbol,CIK,GICS Sector\nAAA.B,12,Industrials\nAAA.A,00012,Industrials\n"
            "BBB,34,Technology\nCCC,56,Energy\n",
        )

    def events(self, filename, rows):
        file = self.root / filename
        with file.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("ticker", "date", "eps_estimate", "eps_reported", "release_time"))
            writer.writerows(rows)
        return file

    def test_exact_matches_share_classes_conflicts_and_provenance(self):
        first = self.events("a.csv", [
            ("AAA.A", "2026-10-02", "0", "0.15", "before_open"),
            ("AAA.B", "2026-10-02", "4", "5", "before_open"),
            ("AAA-A", "2026-10-02", "4", "5", "before_open"),
            ("BBB", "2026-10-12", "-0.15", "0", "after_close"),
            ("CCC", "2026-10-13", "0.2", "", ""),
        ])
        second = self.events("b.csv", [
            ("AAA.A", "2026-10-02", "0.0", "0.15", "BMO"),
            ("BBB", "2026-10-12", "-0.20", "0", "after_close"),
            ("BBB", "2026-10-30", "-0.15", "0", ""),
        ])
        data = load_firstrate(
            [second, first], self.constituents, window_start=START, window_end=END,
        )
        self.assertEqual(dict(data.coverage), {
            "conflicting_ticker_dates": 1, "constituent_issuers": 3, "constituent_tickers": 4,
            "duplicate_vendor_rows": 1, "included": 2, "included_issuers": 2,
            "missing_eps_pair": 1, "noncanonical_share_class": 1, "outside_constituents": 1,
            "vendor_rows_in_window": 8,
        })
        a, b = data.rows
        self.assertEqual(
            (a.ticker, a.issuer, a.consensus, a.source), ("AAA.A", "0000000012", 0, "a.csv"),
        )
        self.assertEqual((b.ticker, b.actual, b.release_time), ("BBB", 0, None))
        self.assertEqual(data.sources[1].sha256, sha256(first.read_bytes()).hexdigest())
        self.assertEqual(data.sources[2].last_report_date, date(2026, 10, 30))
        self.assertIn("Unverified", data.eps_basis)
        self.assertIn("without an observed-at timestamp", data.consensus_timing)

    def test_truncated_end_is_rejected(self):
        first = self.events("early.csv", [("BBB", "2026-10-02", "-0.15", "0", "")])
        with self.assertRaisesRegex(ValueError, "do not span the requested window"):
            load_firstrate([first], self.constituents, window_start=START, window_end=END)

    def test_malformed_basis_is_not_coerced_into_an_eps(self):
        first = self.events("nonfinite.csv", [("BBB", "2026-10-02", "nan", "0", "")])
        with self.assertRaisesRegex(ValueError, "EPS must be finite"):
            load_firstrate([first], self.constituents, window_start=START, window_end=END)
