"""Render publishable figures from the aggregate research report."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


INK, MUTED, GRID = "#14253a", "#53667b", "#dde5ef"
BLUE, TEAL, RUST = "#3e6a9d", "#008274", "#a34b2f"
REFERENCE = "controls_plus_generic_mentions"
FULL = "controls_plus_generic_mentions_plus_ai"
MODEL_LABELS = {
    "consensus": "Analyst consensus",
    "controls": "Consensus + controls",
    REFERENCE: "+ Generic AI mentions",
    FULL: "+ Specific AI language",
}
FAMILY_LABELS = {
    "deployment": "Deployment",
    "usage": "Use and productivity",
    "spending": "Spending",
    "monetization": "Monetization",
    "workforce": "Workforce",
}


def setup() -> None:
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": INK, "font.family": "DejaVu Sans",
        "font.size": 12, "axes.axisbelow": True,
    })


def save(figure, directory: Path, name: str) -> None:
    figure.savefig(directory / name, dpi=170, facecolor="white", metadata={
        "Software": "AI earnings forecasts research",
    })
    plt.close(figure)


def benchmark(report: dict, directory: Path) -> None:
    figure, ax = plt.subplots(figsize=(10.4, 4.3))
    figure.subplots_adjust(left=0.29, right=0.95, top=0.73, bottom=0.20)
    figure.text(0.04, 0.92, "Earnings forecast error on the 12-month holdout",
                fontsize=21, fontweight="bold")
    figure.text(0.04, 0.83, f"{report['rows']:,} releases across {report['issuers']} issuers",
                color=MUTED)
    values = [report["scores"][name]["mae_eps"] for name in MODEL_LABELS]
    bars = ax.barh(list(MODEL_LABELS.values()), values, color=[BLUE, "#7293b5", "#9ab4cd", TEAL],
                   height=0.59)
    ax.bar_label(bars, labels=[f"${value:.4f}" for value in values], padding=7, color=INK)
    ax.set_xlim(0, 1.20 * max(values))
    ax.invert_yaxis()
    ax.set_xlabel("Mean absolute error in USD per share   •   Lower is better")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(axis="both", length=0)
    ax.grid(axis="x", color=GRID)
    figure.text(0.04, 0.049, "Same issuers and earnings releases for every model. EPS supplied by FirstRate Data.",
                color=MUTED, fontsize=9)
    save(figure, directory, "benchmark.png")


def breakdown(report: dict, directory: Path) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.0, 5.1), gridspec_kw={"wspace": 0.53})
    figure.subplots_adjust(left=0.16, right=0.96, top=0.68, bottom=0.20)
    figure.text(0.035, 0.92, "Where specific AI language changed forecast error",
                fontsize=21, fontweight="bold")
    figure.text(0.035, 0.84, "Paired improvement over controls plus generic AI mentions, in cents per share",
                color=MUTED)

    def change_chart(ax, labels, amounts, title):
        scale = max(abs(value) for value in amounts) or 1.0
        bars = ax.barh(labels, amounts, color=[TEAL if value >= 0 else RUST for value in amounts],
                       height=0.57)
        ax.bar_label(bars, labels=[f"{value:+.2f}" for value in amounts], padding=4, color=INK, fontsize=10)
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.set_xlim(min(0, min(amounts)) - scale * 0.34, max(0, max(amounts)) + scale * 0.34)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", color=INK, fontweight="bold", pad=13)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(axis="both", length=0)
        ax.tick_params(axis="y", labelsize=10)
        ax.grid(axis="x", color=GRID)

    family = report["signal_families"]
    names = sorted(family, key=lambda name: family[name]["standalone_mae_improvement_eps"], reverse=True)
    change_chart(left, [FAMILY_LABELS[name] for name in names],
                 [100 * family[name]["standalone_mae_improvement_eps"] for name in names],
                 "One signal family at a time")
    quarters = report["by_quarter"]
    change_chart(right, [f"{name}  ·  {quarter['rows']} rows" for name, quarter in quarters.items()],
                 [100 * quarter["ai_mae_improvement_eps"] for quarter in quarters.values()],
                 "All families by release quarter")
    figure.text(0.035, 0.062, "Positive values indicate lower absolute error. Small quarters can move sharply.",
                color=MUTED, fontsize=10)
    save(figure, directory, "signal-breakdown.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_bytes())
    args.directory.mkdir(parents=True, exist_ok=True)
    setup()
    benchmark(report, args.directory)
    breakdown(report, args.directory)


if __name__ == "__main__":
    main()
