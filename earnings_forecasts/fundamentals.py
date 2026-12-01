"""Read as-filed US GAAP facts from undimensioned inline XBRL contexts."""

import re
from collections import defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation
from html import unescape


def _element(name: str) -> re.Pattern:
    return re.compile(rf"<{name}\b([^>]*)>(.*?)</{name}\s*>", re.IGNORECASE | re.DOTALL)


CONTEXT = _element("xbrli:context")
UNIT = _element("xbrli:unit")
MEASURE = _element("xbrli:measure")
FACT = _element("ix:nonfraction")
START = _element("xbrli:startDate")
END = _element("xbrli:endDate")
INSTANT = _element("xbrli:instant")
DIMENSIONS = re.compile(r"<(?:xbrli:segment|xbrli:scenario)\b", re.IGNORECASE)
ATTRIBUTE = re.compile(r"""([\w:-]+)\s*=\s*(["'])(.*?)\2""", re.DOTALL)
TAGS = re.compile(r"<[^>]*>")
NUMBER = re.compile(r"\d+(?:\.\d+)?")

CONCEPTS = {
    "assets": ("Assets",),
    "liabilities": ("Liabilities",),
    "revenue": ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"),
    "operating_income": ("OperatingIncomeLoss",),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "capex": ("PaymentsToAcquirePropertyPlantAndEquipment",),
    "operating_cash": ("NetCashProvidedByUsedInOperatingActivities",),
    "eps": ("EarningsPerShareDiluted",),
}
WANTED = {tag for tags in CONCEPTS.values() for tag in tags}


def _attributes(value: str) -> dict[str, str]:
    return {match[1].lower(): match[3] for match in ATTRIBUTE.finditer(value)}


def _contexts(html: str, fiscal_end: date, annual: bool) -> dict[str, str]:
    result = {}
    for match in CONTEXT.finditer(html):
        content = match[2]
        if DIMENSIONS.search(content) or fiscal_end.isoformat() not in content:
            continue
        attrs = _attributes(match[1])
        instant, start, end = INSTANT.search(content), START.search(content), END.search(content)
        if instant and instant[2].strip() == fiscal_end.isoformat():
            result[attrs["id"]] = "instant"
        elif start and end and end[2].strip() == fiscal_end.isoformat():
            duration = (fiscal_end - date.fromisoformat(start[2].strip())).days + 1
            shortest, longest = (330, 400) if annual else (75, 105)
            if shortest <= duration <= longest:
                result[attrs["id"]] = "duration"
    return result


def extract_facts(html: str, fiscal_end: date, *, annual: bool) -> dict[str, float]:
    contexts = _contexts(html, fiscal_end, annual)
    units = {
        _attributes(match[1])["id"]: tuple(measure[2].strip() for measure in MEASURE.finditer(match[2]))
        for match in UNIT.finditer(html)
    }
    facts: dict[str, set[Decimal]] = defaultdict(set)
    for match in FACT.finditer(html):
        attrs = _attributes(match[1])
        namespace, _, tag = attrs.get("name", "").partition(":")
        if namespace != "us-gaap" or tag not in WANTED:
            continue
        expected_context = "instant" if tag in {"Assets", "Liabilities"} else "duration"
        expected_units = ("iso4217:USD", "xbrli:shares") if tag == "EarningsPerShareDiluted" else ("iso4217:USD",)
        if contexts.get(attrs.get("contextref")) != expected_context:
            continue
        if units.get(attrs.get("unitref")) != expected_units:
            continue
        if attrs.get("xsi:nil") == "true":
            continue
        text = unescape(TAGS.sub("", match[2])).strip().replace(",", "").replace(" ", "")
        numeric_format = attrs.get("format", "").rsplit(":", 1)[-1].lower()
        if numeric_format in {"zerodash", "zero-dash", "fixed-zero"} and text in ("-", "—", "–", "0"):
            text = "0"
        if (not NUMBER.fullmatch(text) or attrs.get("sign", "-") != "-"
                or numeric_format in {"num-comma-decimal", "numcommadecimal"}):
            continue
        try:
            sign = -1 if "sign" in attrs else 1
            value = Decimal(text).scaleb(int(attrs.get("scale", "0"))) * sign
        except (InvalidOperation, ValueError):
            continue
        facts[tag].add(value)
    result = {}
    for name, tags in CONCEPTS.items():
        for tag in tags:
            values = facts.get(tag)
            if values:
                if len(values) == 1:
                    result[name] = float(next(iter(values)))
                break
    return result
