"""Deterministic fabricated inputs for the end-to-end smoke test."""

from datetime import UTC, datetime, timedelta
from random import Random

from .workflow import AI_INPUTS, EXPOSURE, STUDY


def demo_input(issuer_count: int = 30) -> dict:
    rng = Random(41)
    document = {
        "dataset": "synthetic-demo",
        "estimate_timing": "point_in_time",
        "control_columns": ["prior_margin", "estimate_count"],
        "ai_columns": ["production_use", "quantified_result"],
        "releases": [],
        "estimates": [],
        "controls": [],
        "ai": [],
    }
    basis = {"currency": "USD", "measure": "GAAP diluted", "share_basis": "as reported"}
    for year in range(2024, 2027):
        for month in (2, 5, 8, 11):
            announcement = datetime(year, month, 15, 21, tzinfo=UTC)
            previous_month = announcement.replace(day=1) - timedelta(days=1)
            fiscal_end = (previous_month.replace(day=1) - timedelta(days=1)).date().isoformat()
            available = (announcement - timedelta(days=10)).isoformat()
            for issuer in range(issuer_count):
                key = {"issuer": f"DEMO-{issuer:02}", "fiscal_end": fiscal_end}
                consensus = round(rng.uniform(-0.4, 3), 2)
                margin = round(rng.uniform(-0.2, 0.5), 2)
                adoption = rng.randrange(2)
                quantified = adoption * rng.randrange(2)
                actual = round(consensus + 0.3 * margin + 0.15 * adoption
                               + 0.12 * quantified + rng.gauss(0, 0.07), 2)
                document["releases"].append({
                    **key, "announced_at": announcement.isoformat(), "actual": actual,
                    "basis": basis, "source": "synthetic:release",
                })
                snapshot = {**key, "available_at": available}
                document["estimates"].append({
                    **snapshot, "consensus": consensus, "basis": basis,
                    "source": "synthetic:estimate",
                })
                document["controls"].append({
                    **snapshot, "values": {"prior_margin": margin, "estimate_count": 3 + issuer},
                    "source": "synthetic:controls",
                })
                if issuer % 7 != 0:
                    document["ai"].append({
                        **snapshot, "values": {"production_use": adoption,
                                               "quantified_result": quantified},
                        "source": "synthetic:disclosure",
                    })
    return document


def broad_demo_input() -> dict:
    document = demo_input(issuer_count=500)
    rng = Random(187)
    families = {
        "Deployment": ["production_use"],
        "Usage and productivity": ["quantified_usage", "reported_savings"],
        "AI spending": ["disclosed_ai_spending"],
        "AI monetization": ["paid_ai_revenue"],
        "Organization changes": ["implemented_workforce_change"],
        "AI mentions": ["generic_mentions"],
    }
    document["ai_families"] = families
    document["ai_columns"] = [feature for features in families.values() for feature in features]
    document["control_columns"] += ["prior_growth", "estimate_dispersion", "eps_revision"]
    document["ai"] = []
    for release, estimate, controls in zip(
        document["releases"], document["estimates"], document["controls"], strict=True,
    ):
        deployment = rng.randrange(2)
        usage = deployment * rng.randrange(2)
        savings = usage * rng.randrange(2)
        spending = rng.randrange(2)
        monetization = rng.randrange(2)
        workforce = deployment * rng.randrange(2)
        growth = round(rng.uniform(-0.25, 0.4), 3)
        revision = round(rng.uniform(-0.2, 0.2), 2)
        controls["values"].update(
            prior_growth=growth, estimate_dispersion=round(rng.uniform(0.01, 0.4), 2),
            eps_revision=revision,
        )
        release["actual"] = round(
            estimate["consensus"] + 0.35 * controls["values"]["prior_margin"]
            + 0.24 * growth + 0.45 * revision + 0.04 * deployment + 0.14 * usage
            + 0.11 * savings - 0.1 * spending + 0.07 * monetization + 0.04 * workforce
            + rng.gauss(0, 0.09), 2,
        )
        candidates = (
            (deployment, 0.91), (usage, 0.77), (savings, 0.39), (spending, 0.44),
            (monetization, 0.68), (workforce, 0.82), (rng.randrange(8), 0.95),
        )
        observed = {
            column: value for column, (value, probability) in zip(
                document["ai_columns"], candidates, strict=True
            ) if rng.random() < probability
        }
        if observed:
            document["ai"].append({
                "issuer": estimate["issuer"],
                "fiscal_end": estimate["fiscal_end"],
                "available_at": estimate["available_at"],
                "values": observed,
                "source": "synthetic:disclosure",
            })
    return document


def workflow_demo_input() -> dict:
    document = demo_input()
    document["study"] = STUDY
    document["control_columns"].append(EXPOSURE)
    document["ai_columns"] = list(AI_INPUTS)
    rng = Random(42)

    def key(row):
        return row["issuer"], row["fiscal_end"]

    releases = {key(row): row for row in document["releases"]}
    estimates = {key(row): row for row in document["estimates"]}
    controls = {key(row): row for row in document["controls"]}
    for row in document["controls"]:
        exposure = round(rng.uniform(0.01, 0.22), 4)
        row["values"][EXPOSURE] = exposure
        row["evidence"] = [{
            "source": "synthetic:cost-disclosure",
            "quote": f"Support operations cost {exposure:.2%} of revenue.",
        }]
    for estimate in estimates.values():
        release = releases[key(estimate)]
        revision = round(rng.uniform(-0.12, 0.12), 2)
        prior_at = datetime.fromisoformat(estimate["available_at"]) - timedelta(days=25)
        document["estimates"].append({
            **estimate,
            "available_at": prior_at.isoformat(),
            "consensus": round(estimate["consensus"] - revision, 2),
            "source": "synthetic:prior-estimate",
        })
        release["actual"] = round(release["actual"] + 0.5 * revision, 2)
    for row in document["ai"]:
        deployment = row["values"]["production_use"]
        scaled = row["values"]["quantified_result"]
        row["values"] = dict(zip(AI_INPUTS, (deployment, scaled), strict=True))
        if deployment:
            quote = "We deployed an AI assistant in our customer support workflow."
            if scaled:
                quote += " It handled 35% of support requests during the quarter."
            row["evidence"] = [{"source": row["source"], "quote": quote}]
        release = releases[key(row)]
        exposure = controls[key(row)]["values"][EXPOSURE]
        release["actual"] = round(release["actual"] + 2.2 * scaled * exposure, 2)
    return document
