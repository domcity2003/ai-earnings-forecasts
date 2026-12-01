import unittest
from datetime import date, datetime

from earnings_forecasts.edgar import Filing
from earnings_forecasts.event_study import match_period, with_earnings_history
from earnings_forecasts.fundamentals import extract_facts


class EventStudyTests(unittest.TestCase):
    def test_fiscal_match_rejects_ambiguous_and_early_filings(self):
        release = date(2026, 7, 1)
        same_eastern_day = Filing(
            "1", "1", "one.html", "10-Q",
            datetime.fromisoformat("2026-07-02T02:00:00+00:00"), date(2026, 6, 30),
        )
        wrong_day = Filing(
            "1", "2", "two.html", "10-K",
            datetime.fromisoformat("2026-07-01T02:00:00+00:00"), date(2026, 5, 31),
        )
        ambiguous = Filing(
            "1", "3", "three.html", "10-K",
            datetime.fromisoformat("2026-07-01T23:00:00+00:00"), date(2026, 5, 31),
        )
        self.assertEqual(match_period(release, [same_eastern_day, wrong_day]),
                         (same_eastern_day, "matched"))
        self.assertEqual(match_period(release, [same_eastern_day, ambiguous]),
                         (None, "ambiguous_fiscal_period"))

    def test_prior_earnings_are_as_of_release(self):
        early = {"cik": "1", "release_date": "2025-05-01", "consensus": 3, "eps_actual": 2}
        later = {"cik": "1", "release_date": "2025-08-01", "consensus": 4, "eps_actual": 6}
        first, second = with_earnings_history([later, early])
        self.assertNotIn("last_surprise_eps", first)
        self.assertEqual(second["last_consensus_eps"], 3)
        self.assertEqual(second["last_surprise_eps"], -1)
        self.assertEqual(second["last_absolute_surprise_eps"], 1)
        self.assertNotIn("last_surprise_eps", later)

    def test_xbrl_units_duration_sign_and_ambiguity(self):
        html = """
        <xbrli:context id="quarter">
          <xbrli:startDate>2026-04-01</xbrli:startDate><xbrli:endDate>2026-06-30</xbrli:endDate>
        </xbrli:context>
        <xbrli:context id="segment">
          <xbrli:segment/><xbrli:startDate>2026-04-01</xbrli:startDate>
          <xbrli:endDate>2026-06-30</xbrli:endDate>
        </xbrli:context>
        <xbrli:unit id="usd">
          <xbrli:measure>iso4217:USD</xbrli:measure>
        </xbrli:unit>
        <xbrli:unit id="eps">
          <xbrli:measure>iso4217:USD</xbrli:measure><xbrli:measure>xbrli:shares</xbrli:measure>
        </xbrli:unit>
        <ix:nonFraction name="us-gaap:EarningsPerShareDiluted" contextRef="quarter"
          unitRef="eps" sign="-" scale="-2">125</ix:nonFraction>
        <ix:nonFraction name="us-gaap:EarningsPerShareDiluted" contextRef="quarter"
          unitRef="usd">9</ix:nonFraction>
        <ix:nonFraction name="us-gaap:EarningsPerShareDiluted" contextRef="segment"
          unitRef="eps">8</ix:nonFraction>
        """
        fiscal_end = date(2026, 6, 30)
        self.assertEqual(extract_facts(html, fiscal_end, annual=False), {"eps": -1.25})
        self.assertEqual(extract_facts(html, fiscal_end, annual=True), {})
        duplicate = """<ix:nonFraction name="us-gaap:EarningsPerShareDiluted"
          contextRef="quarter" unitRef="eps">4</ix:nonFraction>"""
        self.assertEqual(extract_facts(html + duplicate, fiscal_end, annual=False), {})
