"""Render an offline, inspectable earnings forecast report."""

from html import escape


_MODELS = (
    ("consensus", "Analyst consensus"),
    ("controls", "Consensus + controls"),
    ("controls_plus_ai", "Consensus + controls + AI"),
)

_COHORTS = {
    "disclosure_unavailable": "Disclosure unavailable",
    "no_documented_deployment": "No documented deployment",
    "deployment_without_quantified_scale": "Deployment without quantified scale",
    "scaled_at_or_below_median_exposure": "Quantified scale, cost exposure at or below median",
    "scaled_above_median_exposure": "Quantified scale, cost exposure above median",
}

_STYLE = """
:root { color-scheme: dark; --bg:#111516; --panel:#171d1f; --line:#354044;
  --text:#edf1ef; --muted:#a9b7b8; --accent:#a1e6ca; --down:#ffb0a2; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font:15px/1.55 system-ui,sans-serif; }
main { max-width:1160px; margin:auto; padding:52px 32px 72px; }
h1,h2,h3,p { margin:0; }
h1 { font-size:clamp(2.15rem,5vw,4.25rem); letter-spacing:-.05em; line-height:1.04; }
h2 { font-size:1.4rem; letter-spacing:-.025em; }
h3 { font-size:.94rem; }
header p, .explanation { color:var(--muted); margin-top:9px; }
section { margin-top:32px; }
.notice { margin-bottom:15px; border-left:3px solid #f1d19a; padding:5px 12px;
  color:#f1d19a; font-weight:650; }
.scope { display:flex; flex-wrap:wrap; gap:8px 25px; margin:15px 0 24px; color:var(--muted); }
.scope strong { color:var(--text); }
.metrics { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; }
.metric { border:1px solid var(--line); padding:14px 15px; background:var(--panel); }
.metric strong { display:block; margin:5px 0; font:600 1.6rem ui-monospace,monospace; }
.metric small, .column-label { color:var(--muted); }
.positive { color:var(--accent); }
.negative { color:var(--down); }
details { border:1px solid var(--line); background:var(--panel); }
details + details { margin-top:5px; }
summary { cursor:pointer; padding:9px 14px; }
summary:hover { background:#20282b; }
summary:focus-visible, input:focus-visible, select:focus-visible {
  outline:2px solid var(--accent); outline-offset:2px;
}
.quarter-table { width:100%; border-collapse:collapse; text-align:right; }
.quarter-table th, .quarter-table td { padding:7px 14px; border-top:1px solid var(--line); }
.quarter-table th:first-child { text-align:left; }
.number, time { font-variant-numeric:tabular-nums; }
label { color:var(--muted); }
input,select { width:100%; min-height:36px; padding:6px 8px; border:1px solid var(--line);
  border-radius:0; background:var(--panel); color:var(--text); font:inherit; }
.filters { display:grid; grid-template-columns:2fr 1fr auto; gap:12px; align-items:end;
  margin:12px 0 10px; }
.filters p { padding-bottom:6px; color:var(--muted); }
.scroll { overflow-x:auto; }
.releases { min-width:730px; }
.release-columns { display:grid;
  grid-template-columns:1.05fr 1.1fr repeat(5,minmax(88px,1fr)); align-items:center;
  gap:12px; width:100%; min-width:0; padding:8px 13px 8px 25px; }
.release-columns > span:nth-child(n+3) { text-align:right; }
summary .release-columns { display:inline-grid; width:calc(100% - 18px); padding:0 0 0 5px; }
.detail { border-top:1px solid var(--line); padding:14px 18px 18px; }
.detail .columns { display:grid; grid-template-columns:1fr 1.12fr; gap:14px 28px; }
.detail h3 { margin-top:13px; }
dl { margin:5px 0 0; }
.detail dl > div { display:grid; grid-template-columns:1fr 1.15fr; gap:10px; padding:3px 0; }
dt { color:var(--muted); }
dd { margin:0; overflow-wrap:anywhere; }
.provenance { color:var(--muted); display:block; font-size:.8em; }
figure { margin:8px 0 0; border-left:2px solid var(--line); padding-left:10px; }
blockquote { margin:0; white-space:pre-wrap; overflow-wrap:anywhere; }
figcaption { margin-top:3px; overflow-wrap:anywhere; }
[hidden] { display:none !important; }
@media (max-width:760px) {
  main { padding:28px 16px 44px; }
  .metrics { grid-template-columns:repeat(2,minmax(0,1fr)); }
  .filters { grid-template-columns:1fr 1fr; }
  .filters p { grid-column:1 / -1; }
  .detail .columns { grid-template-columns:1fr; }
  .releases, .release-columns { min-width:0; }
  .release-columns { grid-template-columns:repeat(3,minmax(0,1fr)); }
  .release-columns > span:nth-child(n+3) { text-align:left; }
  .release-columns > span:nth-child(n+4) { display:none; }
  .release-columns > span:last-child { display:block; text-align:right; }
}
"""

_FILTER_SCRIPT = """
const search = document.querySelector('#release-search');
const mode = document.querySelector('#release-mode');
const counter = document.querySelector('#release-count');
const rows = [...document.querySelectorAll('details[data-outcome]')];
function filterReleases() {
  const query = search.value.trim().toLowerCase();
  let visible = 0;
  for (const row of rows) {
    const matches = row.dataset.key.toLowerCase().includes(query);
    row.hidden = !matches || (mode.value !== 'all' && row.dataset.outcome !== mode.value);
    visible += Number(!row.hidden);
  }
  counter.textContent = `${visible} of ${rows.length} releases`;
}
search.addEventListener('input', filterReleases);
mode.addEventListener('change', filterReleases);
document.querySelector('#release-filters').hidden = false;
filterReleases();
"""


def _text(value: object) -> str:
    return "—" if value is None else escape(str(value))


def _eps(value: float | None, *, signed: bool = False) -> str:
    return "—" if value is None else format(value, "+.4f" if signed else ".4f")


def _direction(value: float) -> str:
    if value > 0:
        return "positive"
    if value < 0:
        return "negative"
    return ""


def _entry(label: str, value_html: str) -> str:
    return f"<div><dt>{_text(label)}</dt><dd>{value_html}</dd></div>"


def _source(source: object, timestamp: object = None) -> str:
    parts = " · ".join(_text(item) for item in (source, timestamp) if item is not None)
    return f'<span class="provenance">{parts}</span>' if parts else ""


def _evidence(entries: list[dict]) -> str:
    return "".join(
        f'<figure><blockquote>{_text(entry["quote"])}</blockquote>'
        f'<figcaption class="provenance">{_text(entry["source"])}</figcaption></figure>'
        for entry in entries
    ) or '<p class="explanation">No evidence excerpts attached.</p>'


def _metrics(report: dict) -> str:
    errors = report["mae_usd_per_share"]
    gain = report["issuer_weighted_ai_mae_improvement"]
    interval = report["issuer_bootstrap_95pct_interval"]
    cards = [
        f'<div class="metric"><h3>{label}</h3><strong>{_eps(errors[key])}</strong>'
        '<small>Mean absolute error</small></div>'
        for key, label in _MODELS
    ]
    limits = (
        f"95% interval {_eps(interval[0], signed=True)} to {_eps(interval[1], signed=True)}"
        if interval is not None
        else "95% interval unavailable"
    )
    cards.append(
        '<div class="metric"><h3>AI improvement</h3>'
        f'<strong class="{_direction(gain)}">{_eps(gain, signed=True)}</strong>'
        f"<small>Issuer-weighted · {limits}</small></div>"
    )
    return "".join(cards)


def _quarters(report: dict) -> str:
    rows = []
    for quarter, summary in report["quarters"].items():
        errors = summary["mae_usd_per_share"]
        gain = errors["controls"] - errors["controls_plus_ai"]
        error_cells = "".join(f"<td>{_eps(errors[key])}</td>" for key, _ in _MODELS)
        rows.append(
            f'<tr><th scope="row">{_text(quarter)}</th><td>{_text(summary["rows"])}</td>'
            f'{error_cells}<td class="{_direction(gain)}">{_eps(gain, signed=True)}</td></tr>'
        )
    return "".join(rows)


def _cohorts(study: dict | None) -> str:
    if study is None:
        return ""
    rows = []
    for key, values in study["cohorts"].items():
        label = _COHORTS.get(key, key)
        bias = _eps(values["controls_mean_signed_error_eps"], signed=True)
        gain = _eps(values["mean_absolute_error_improvement_eps"], signed=True)
        rows.append(
            f'<tr><th scope="row">{_text(label)}</th><td>{_text(values["rows"])}</td>'
            f'<td>{_text(values["issuers"])}</td><td>{bias}</td><td>{gain}</td></tr>'
        )
    threshold = format(study["training_median_cost_share"], ".1%")
    return f"""<section aria-labelledby="cohort-heading">
<h2 id="cohort-heading">Deployment and workflow cost exposure</h2>
<p class="explanation">The median workflow cost share in training was {threshold} of revenue.
Controls forecast error is actual minus forecast. Both error columns use USD per share.</p>
<div class="scroll"><table class="quarter-table number">
<thead><tr><th scope="col">Cohort</th><th scope="col">Releases</th><th scope="col">Issuers</th>
<th scope="col">Mean controls forecast error</th><th scope="col">AI improvement</th></tr></thead>
<tbody>{''.join(rows)}</tbody>
</table></div>
</section>"""


def _signal_families(families: dict | None) -> str:
    if not families:
        return ""
    rows = []
    ranked = sorted(
        families.items(), key=lambda item: (-item[1]["standalone_mae_improvement_eps"], item[0])
    )
    for family, stats in ranked:
        standalone = stats["standalone_mae_improvement_eps"]
        drop_family = stats["drop_family_mae_increase_eps"]
        rows.append(
            f'<tr><th scope="row">{_text(family)}</th>'
            f'<td>{_text(stats["covered_rows"])}</td><td>{_text(stats["cohort_rows"])}</td>'
            f'<td>{_eps(standalone, signed=True)}</td><td>{_eps(drop_family, signed=True)}</td></tr>'
        )
    return f"""<section aria-labelledby="family-heading">
<h2 id="family-heading">AI signal families</h2>
<p class="explanation">Both error comparisons use the same paired releases and report USD per share.
Adding a family is measured against controls alone. Removing a family is measured against the model
with all families. Positive values favor including the family.</p>
<div class="scroll"><table class="quarter-table number">
<thead><tr><th scope="col">Signal family</th><th scope="col">Covered releases</th>
<th scope="col">Paired releases</th><th scope="col">Error reduction when added</th>
<th scope="col">Error increase when removed</th></tr></thead>
<tbody>{''.join(rows)}</tbody>
</table></div>
</section>"""


def _release(row: dict) -> str:
    actual = row["actual_eps"]
    baseline = row["controls_eps"]
    ai = row["controls_plus_ai_eps"]
    gain = abs(actual - baseline) - abs(actual - ai)
    direction = _direction(gain)
    adjustment = row.get("ai_adjustment_eps", ai - baseline)
    timing = (
        _entry("Forecast cutoff", _text(row["cutoff"]))
        + _entry("Release time", _text(row["release_at"]))
    )
    forecasts = "".join((
        _entry("Reported EPS", _eps(actual) + _source(row["release_source"], row["release_at"])),
        _entry(
            "Analyst consensus",
            _eps(row["consensus_eps"])
            + _source(row["estimate_source"], row["estimate_available_at"]),
        ),
        _entry(
            "Prior consensus snapshot",
            _eps(row.get("prior_consensus_eps"))
            + _source(row.get("prior_consensus_source"), row.get("prior_consensus_available_at")),
        ),
        _entry(
            "Consensus + controls",
            _eps(baseline) + _source(row["control_source"], row["controls_available_at"]),
        ),
        _entry("Consensus + controls + AI", _eps(ai)),
        _entry("AI model change vs. controls", _eps(adjustment, signed=True)),
        _entry("Absolute error reduction", _eps(gain, signed=True)),
    ))
    inputs = row.get("ai_features")
    if inputs is None and row["ai_source"] is None:
        coverage = "AI input coverage unavailable."
    else:
        coverage = "AI inputs available." + _source(row["ai_source"], row["ai_available_at"])
    features = "".join(_entry(key, _text(value)) for key, value in (inputs or {}).items())
    coefficients = "".join(
        _entry(key, _eps(value, signed=True))
        for key, value in row.get("ai_terms_eps", {}).items()
    )
    terms = (
        '<h3>AI terms in the full model</h3><p class="explanation">USD per share. '
        'The controls model is fit separately.</p>'
        f"<dl>{coefficients}</dl>" if coefficients else ""
    )
    quotes = _evidence(row.get("ai_evidence", []))
    control_evidence = row.get("control_evidence", [])
    cost_share = row.get("control_features", {}).get("workflow_cost_share_of_revenue")
    exposure = (
        '<h3>Workflow cost exposure</h3>'
        f'<dl>{_entry("Share of revenue", format(cost_share, ".2%"))}</dl>'
        if cost_share is not None else ""
    )
    if control_evidence:
        exposure += f'<h3>Control evidence</h3>{_evidence(control_evidence)}'
    issuer = _text(row["issuer"])
    end = _text(row["fiscal_end"])
    return (
        f'<details data-key="{issuer} {end}" data-outcome="{direction or "even"}">'
        f'<summary><span class="release-columns number"><span>{issuer}</span><span>{end}</span>'
        f'<span>{_eps(row["consensus_eps"])}</span><span>{_eps(baseline)}</span>'
        f'<span>{_eps(ai)}</span><span>{_eps(actual)}</span>'
        f'<span class="{direction}">{_eps(gain, signed=True)}</span></span></summary>'
        '<div class="detail"><div class="columns"><div>'
        f'<h3>Forecast</h3><dl>{forecasts}</dl><h3>Timing</h3><dl>{timing}</dl>{exposure}</div>'
        f'<div><h3>AI inputs</h3><p class="explanation">{coverage}</p><dl>{features}</dl>{terms}'
        f'<h3>Evidence excerpts</h3>{quotes}</div></div></div></details>'
    )


def render_replay(report: dict) -> str:
    """Render the evaluation result as one self-contained HTML document."""
    synthetic = str(report["dataset"]).casefold().startswith("synthetic")
    notice = (
        '<p class="notice">Synthetic demonstration · simulated inputs and outcomes</p>'
        if synthetic else ""
    )
    releases = "".join(_release(row) for row in report["predictions"])
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI disclosures and earnings forecasts</title>
<style>{_STYLE}</style>
</head>
<body>
<main>
<header>
{notice}
<h1>AI disclosures and earnings forecasts</h1>
<p>Forecasts {_text(report['horizon_days'])} days before the actual announcement.
Holdout {_text(report['holdout_start'])} through {_text(report['holdout_end_exclusive'])}
(exclusive).</p>
</header>
<p class="scope">
<span>Dataset <strong>{_text(report['dataset'])}</strong></span>
<span><strong>{_text(report['test_issuers'])}</strong> issuers</span>
<span><strong>{_text(report['test_rows'])}</strong> releases</span>
<span><strong>{_text(report['test_rows_with_ai_coverage'])}</strong> with AI input coverage</span>
<span><strong>{_text(report['training_rows'])}</strong> training releases</span>
</p>
<section aria-labelledby="summary-heading">
<h2 id="summary-heading">Holdout forecast error</h2>
<p class="explanation">USD per share. Positive improvement means the AI model reduced error.</p>
<div class="metrics">{_metrics(report)}</div>
</section>
{_signal_families(report.get('signal_families'))}
<section aria-labelledby="quarter-heading">
<h2 id="quarter-heading">Release quarters</h2>
<div class="scroll"><table class="quarter-table number">
<thead><tr><th scope="col">Quarter</th><th scope="col">Releases</th>
<th scope="col">Consensus</th><th scope="col">Controls</th><th scope="col">Controls + AI</th>
<th scope="col">AI improvement</th></tr></thead>
<tbody>{_quarters(report)}</tbody>
</table></div>
</section>
{_cohorts(report.get('workflow_cohorts'))}
<section aria-labelledby="release-heading">
<h2 id="release-heading">Earnings releases</h2>
<p class="explanation">Open a release to see the forecasts and the evidence available at cutoff.</p>
<div class="filters" id="release-filters" hidden>
<label>Issuer or fiscal period<input id="release-search" type="search" autocomplete="off"></label>
<label>AI model result<select id="release-mode">
<option value="all">All releases</option><option value="positive">Reduced error</option>
<option value="negative">Increased error</option><option value="even">Unchanged error</option>
</select></label>
<p id="release-count" aria-live="polite"></p>
</div>
<div class="scroll"><div class="releases">
<div class="release-columns column-label"><span>Issuer</span><span>Fiscal period end</span>
<span>Consensus</span><span>Controls</span><span>Controls + AI</span><span>Actual</span>
<span>AI improvement</span></div>
{releases}
</div></div>
</section>
</main>
<script>{_FILTER_SCRIPT}</script>
</body>
</html>
"""
