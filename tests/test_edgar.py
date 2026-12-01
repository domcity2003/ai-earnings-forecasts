import unittest
from datetime import date
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from earnings_forecasts.edgar import EdgarClient, describe_filing, select_filing


class FilingTests(unittest.TestCase):
    def test_cutoff_uses_eastern_date_and_excludes_amendments(self):
        document = {"cik": "42", "filings": {"recent": {
            "form": ["10-Q", "10-Q/A", "10-Q"],
            "reportDate": ["2026-06-30"] * 3,
            "acceptanceDateTime": [
                "2026-07-30T01:15:00Z", "2026-07-29T19:00:00Z", "2026-07-30T04:01:00Z",
            ],
            "accessionNumber": ["0000000042-26-000001", "amendment", "after"],
            "primaryDocument": ["one.htm", "two.htm", "three.htm"],
        }}}
        filing = select_filing(document, date(2026, 7, 30))
        self.assertEqual(filing.cik, "0000000042")
        self.assertEqual(filing.accession, "0000000042-26-000001")
        self.assertTrue(filing.source.endswith("/42/000000004226000001/one.htm"))
        self.assertIsNone(select_filing(document, date(2026, 7, 29)))

    def test_sentence_counts_exclude_hidden_content_and_unrelated_sentence(self):
        html = (
            "<p>" + "Ordinary filing text. " * 200 + "</p>"
            "<ix:header><ix:hidden>We deployed an artificial intelligence system."
            "</ix:hidden></ix:header>"
            "<p>We deployed a generative <b>AI</b> system in a claims workflow.</p>"
            "<p>AI could create business risks. Capital expenditures grew this quarter.</p>"
        )
        result = describe_filing(html)
        self.assertEqual(result["counts"], {
            "mentions": 2, "deployment": 1, "usage": 1,
            "spending": 0, "monetization": 0, "workforce": 0,
        })
        self.assertIn("claims workflow", result["evidence"]["deployment"])

    def test_error_pages_are_unobserved(self):
        with self.assertRaises(ValueError):
            describe_filing("<p>Access denied.</p>")

    def test_transient_connection_reset_is_retried_then_cached(self):
        with TemporaryDirectory() as directory:
            client = EdgarClient(Path(directory), "Test", min_interval=0)
            with patch("earnings_forecasts.edgar.time.sleep"), patch(
                "earnings_forecasts.edgar.urlopen",
                side_effect=[ConnectionResetError(), BytesIO(b"filing")],
            ) as request:
                self.assertEqual(client.fetch("https://example.com", "sample"), b"filing")
                self.assertEqual(client.fetch("https://example.com", "sample"), b"filing")
                self.assertEqual(request.call_count, 2)
