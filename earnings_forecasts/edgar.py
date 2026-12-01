"""Collect and describe the latest periodic filing available at an earnings cutoff."""

import csv
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from hashlib import sha256
from html.parser import HTMLParser
from http.client import IncompleteRead
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo


AI = re.compile(
    r"(?i:\bartificial intelligence\b|\bgenerative ai\b|\bmachine learning\b|"
    r"\blarge language models?\b)|\bAI\b(?!\s*\d)",
)
SIGNALS = {
    "deployment": re.compile(r"\b(?:deploy\w*|implement\w*|integrat\w*|roll(?:ed|ing)? out)\b", re.I),
    "usage": re.compile(
        r"\b(?:productivity|time savings|hours saved|adoption|active users|workflows?)\b", re.I
    ),
    "spending": re.compile(
        r"\b(?:spend\w*|capex|capital expenditures?|invest(?:ment|ments|ing|ed))\b", re.I
    ),
    "monetization": re.compile(
        r"\b(?:revenue|sales|paid seats?|subscriptions?|monetiz\w*|paying customers?)\b", re.I
    ),
    "workforce": re.compile(r"\b(?:headcount|hiring|layoffs?|reskill\w*|workforce)\b", re.I),
}
PERIODIC_FORMS = {"10-K", "10-Q"}
EASTERN = ZoneInfo("America/New_York")
NETWORK_ERRORS = (URLError, TimeoutError, ConnectionError, IncompleteRead)


@dataclass(frozen=True)
class Filing:
    cik: str
    accession: str
    document: str
    form: str
    accepted_at: datetime
    period_end: date

    @property
    def archive_path(self) -> str:
        return f"{int(self.cik)}/{self.accession.replace('-', '')}/{quote(self.document, safe='')}"

    @property
    def source(self) -> str:
        return f"https://www.sec.gov/Archives/edgar/data/{self.archive_path}"


def periodic_filings(submissions: dict, forms: set[str] = PERIODIC_FORMS) -> list[Filing]:
    recent = submissions["filings"]["recent"]
    cik = str(int(submissions["cik"])).zfill(10)
    filings = []
    for index, form in enumerate(recent["form"]):
        if form not in forms or not recent["reportDate"][index]:
            continue
        accepted = datetime.fromisoformat(recent["acceptanceDateTime"][index])
        if accepted.tzinfo is None:
            raise ValueError("SEC acceptance time has no timezone")
        filings.append(Filing(
            cik, recent["accessionNumber"][index], recent["primaryDocument"][index], form,
            accepted, date.fromisoformat(recent["reportDate"][index]),
        ))
    return filings


def select_filing(submissions: dict, cutoff: date) -> Filing | None:
    """Use midnight Eastern as the conservative cutoff for date-only releases."""
    candidates = (
        filing for filing in periodic_filings(submissions)
        if filing.accepted_at.astimezone(EASTERN).date() < cutoff and filing.period_end < cutoff
    )
    return max(candidates, key=lambda filing: (filing.period_end, filing.accepted_at), default=None)


class FilingText(HTMLParser):
    """Preserve paragraph boundaries while omitting hidden inline XBRL and scripts."""

    BLOCKS = {"br", "div", "li", "p", "tr", "h1", "h2", "h3", "h4"}
    SKIP = {"head", "ix:header", "ix:hidden", "script", "style"}

    def __init__(self) -> None:
        super().__init__()
        self.skip: list[str] = []
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.SKIP:
            self.skip.append(tag)
        if not self.skip and tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self.skip:
            if tag == self.skip[-1]:
                self.skip.pop()
            return
        if tag in self.BLOCKS:
            self.parts.append("\n")
        elif tag == "td":
            self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.parts.append(data.replace("\r", " ").replace("\n", " "))


def describe_filing(html: str) -> dict:
    parser = FilingText()
    parser.feed(html)
    parser.close()
    paragraphs = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    words = 0
    matches = dict.fromkeys(("mentions", *SIGNALS), 0)
    evidence = {}
    for paragraph in paragraphs:
        words += len(paragraph.split())
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", paragraph):
            match = AI.search(sentence)
            if match is None:
                continue
            matches["mentions"] += 1
            context = sentence[max(0, match.start() - 180):match.end() + 180]
            for name, pattern in SIGNALS.items():
                if pattern.search(context):
                    matches[name] += 1
                    evidence.setdefault(name, context)
            evidence.setdefault("mentions", context)
    if words < 500:
        raise ValueError("filing extraction yielded fewer than 500 words")
    return {"words": words, "counts": matches, "evidence": evidence}


class EdgarClient:
    def __init__(self, cache: Path, user_agent: str, *, min_interval: float = 0.25) -> None:
        self.cache = cache
        self.user_agent = user_agent
        self.min_interval = min_interval
        self._lock = Lock()
        self._last_request = 0.0

    def fetch(self, url: str, name: str) -> bytes:
        path = self.cache / name
        if path.exists():
            return path.read_bytes()
        for attempt in range(3):
            with self._lock:
                time.sleep(max(0.0, self.min_interval - (time.monotonic() - self._last_request)))
                self._last_request = time.monotonic()
            try:
                request = Request(url, headers={"User-Agent": self.user_agent})
                with urlopen(request, timeout=35) as response:
                    payload = response.read()
                if not payload:
                    raise ValueError("empty response")
                path.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
                    temp = Path(temporary.name)
                    temporary.write(payload)
                try:
                    temp.replace(path)
                finally:
                    temp.unlink(missing_ok=True)
                return payload
            except HTTPError as error:
                if error.code not in {429, 500, 502, 503, 504} or attempt == 2:
                    raise
            except NETWORK_ERRORS:
                if attempt == 2:
                    raise
            time.sleep(2 ** attempt)
        raise RuntimeError("request exhausted retries")

    def submissions(self, cik: str) -> dict:
        return json.loads(self.fetch(
            f"https://data.sec.gov/submissions/CIK{cik}.json", f"submissions/{cik}.json"
        ))

    def filing_html(self, filing: Filing) -> bytes:
        return self.fetch(
            f"https://edgar-mirror.sec-api.io/{filing.archive_path}",
            f"filings/{filing.cik}/{filing.accession}.html",
        )

    def describe(self, filing: Filing) -> dict:
        row = {
            "cik": filing.cik, "source": filing.source, "accession": filing.accession,
            "form": filing.form, "accepted_at": filing.accepted_at.isoformat(),
            "period_end": filing.period_end.isoformat(),
        }
        try:
            html = self.filing_html(filing)
            return {
                **row, "status": "observed", "document_sha256": sha256(html).hexdigest(),
                **describe_filing(html.decode("utf-8", errors="replace")),
            }
        except HTTPError as error:
            return {**row, "status": "fetch_failed", "reason": f"HTTP {error.code}"}
        except NETWORK_ERRORS as error:
            return {**row, "status": "fetch_failed", "reason": str(error)}
        except (ValueError, KeyError) as error:
            return {**row, "status": "invalid_document", "reason": str(error)}

    def observe(self, cik: str, cutoff: date) -> dict:
        row = {"cik": cik, "cutoff_date": cutoff.isoformat()}
        try:
            filing = select_filing(self.submissions(cik), cutoff)
        except NETWORK_ERRORS:
            return {**row, "status": "submissions_unavailable"}
        if filing is None:
            return {**row, "status": "no_eligible_filing"}
        return {
            **row, **self.describe(filing),
            "filing_age_days": (cutoff - filing.accepted_at.astimezone(EASTERN).date()).days,
        }

    def annual_history(self, cik: str, start: date, end: date) -> list[dict]:
        try:
            filings = periodic_filings(self.submissions(cik), {"10-K"})
        except NETWORK_ERRORS:
            return [{"cik": cik, "status": "submissions_unavailable"}]
        prior = [filing for filing in filings if filing.accepted_at.astimezone(EASTERN).date() < start]
        active = [
            filing for filing in filings if start <= filing.accepted_at.astimezone(EASTERN).date() < end
        ]
        if prior:
            active.append(max(prior, key=lambda filing: (filing.period_end, filing.accepted_at)))
        if not active:
            return [{"cik": cik, "status": "no_eligible_filing"}]
        return [self.describe(filing) for filing in sorted(active, key=lambda filing: filing.accepted_at)]


def collect(client: EdgarClient, jobs: list[tuple[str, date]]) -> list[dict]:
    if len({cik for cik, _ in jobs}) != len(jobs):
        raise ValueError("collection requires one job per issuer")
    with ThreadPoolExecutor(max_workers=6) as executor:
        return list(executor.map(lambda job: client.observe(*job), jobs))


def load_universe(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        entries = {}
        for row in csv.DictReader(stream):
            cik = str(int(row["CIK"])).zfill(10)
            company = {"ticker": row["Symbol"], "company": row["Security"], "sector": row["GICS Sector"]}
            existing = entries.setdefault(cik, company)
            if existing["sector"] != company["sector"]:
                raise ValueError(f"inconsistent sector for CIK {cik}")
    return dict(sorted(entries.items()))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="constituent CSV with --as-of, otherwise release calendar JSON")
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("data/edgar"))
    parser.add_argument("--user-agent", required=True, help="HTTP user agent identifying your project")
    parser.add_argument("--horizon-days", type=int, default=7)
    parser.add_argument("--as-of", type=date.fromisoformat, help="use a common observation date")
    parser.add_argument("--annual-history", type=date.fromisoformat, nargs=2, metavar=("START", "END"),
                        help="collect original 10-Ks covering the start through exclusive end date")
    args = parser.parse_args()
    if args.horizon_days < 1:
        parser.error("horizon days must be positive")
    if args.output.resolve() == args.input.resolve():
        parser.error("input and output must be distinct")
    if args.as_of and args.annual_history:
        parser.error("choose either --as-of or --annual-history")
    universe = load_universe(args.input) if args.as_of or args.annual_history else {}
    client = EdgarClient(args.cache, args.user_agent)
    if args.annual_history:
        start, end = args.annual_history
        if start >= end:
            parser.error("annual history end must follow start")
        with ThreadPoolExecutor(max_workers=6) as executor:
            rows = [
                row for history in executor.map(lambda cik: client.annual_history(cik, start, end), universe)
                for row in history
            ]
    elif args.as_of:
        jobs = [(cik, args.as_of) for cik in universe]
        rows = collect(client, jobs)
    else:
        records = json.loads(args.input.read_text(encoding="utf-8"))["companies"]
        jobs = [
            (str(int(row["cik"])).zfill(10), date.fromisoformat(row["date"]) - timedelta(days=args.horizon_days))
            for row in records if row.get("cik") and row.get("date") and row.get("eps_actual") is not None
        ]
        rows = collect(client, jobs)
    for row in rows:
        row.update(universe.get(row["cik"], {}))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(dict(Counter(row["status"] for row in rows)))


if __name__ == "__main__":
    main()
