"""Compare the magnitudes of polynomial coefficients across PySR, SINDy and SVISE."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from experiments.analysis.terms import LABELS as TERM_LABELS
from experiments.analysis.terms import comparison
from experiments.paths import OUTPUT, REFERENCE

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 18,
        "font.family": "sans-serif",
        "axes.labelsize": 20,
        "axes.titlesize": 21,
        "xtick.labelsize": 18,
        "ytick.labelsize": 17,
        "legend.fontsize": 17,
        "figure.dpi": 150,
        "axes.linewidth": 2.0,
    }
)
# Colour / marker palette – cycled automatically
_COLORS = ["#2ca089", "#e07b39", "#6a5acd", "#d94f70", "#3b9dd4", "#8abe5a"]
_MARKERS = ["D", "o", "s", "^", "v", "P"]


def plot_comparison(models, term_labels, output_path):
    """Plot coefficient means with std error bars for all models, log-scaled."""
    n_terms = len(term_labels)
    n_models = len(models)
    x = np.arange(n_terms)

    fig, ax = plt.subplots(figsize=(12, 7.25))

    width = 0.20
    offsets = np.linspace(-(n_models - 1) * width / 2, (n_models - 1) * width / 2, n_models)

    for i, model in enumerate(models):
        means = np.array(model["mean"], dtype=float)
        stds = np.array(model["std"], dtype=float)
        color = _COLORS[i % len(_COLORS)]
        marker = _MARKERS[i % len(_MARKERS)]

        # Mask out coefficients that the model does not include (mean=0 and std=0)
        present = np.isfinite(means) & (means > 0)
        stds = np.nan_to_num(stds, nan=0.0)
        pos = x[present] + offsets[i]
        m = means[present]
        s = stds[present]

        # Clamp lower error to avoid negative values on log scale
        lower_err = np.where(m - s > 0, s, m - 1e-10)
        lower_err = np.maximum(0, lower_err)
        upper_err = s

        # Guard zeros for log scale
        safe_m = np.maximum(1e-14, m)

        ax.errorbar(
            pos,
            safe_m,
            yerr=[lower_err, upper_err],
            fmt="none",
            ecolor=color,
            elinewidth=2.5,
            capsize=4,
            alpha=0.85,
        )
        ax.scatter(
            pos,
            safe_m,
            color=color,
            marker=marker,
            s=80,
            zorder=5,
            label=model["label"],
            edgecolors="white",
            linewidths=0.5,
        )

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(term_labels)
    ax.set_xlabel("Feature Candidates")
    ax.set_ylabel("Coefficient Value")
    ax.set_title("Equation Coefficients – Model Comparison", pad=60)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=n_models, frameon=True)
    ax.grid(True, which="major", axis="y", linestyle="--", alpha=0.4)
    ax.grid(True, which="minor", axis="y", linestyle=":", alpha=0.2)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Plot saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--csv", type=Path, default=REFERENCE / "empirical" / "coefficients.csv")
    inputs.add_argument(
        "--from-run", help="Recompute from a SINDy/SVISE run and the PySR coefficient table"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    filename = "coefficients_recomputed.pdf" if args.from_run else "coefficients.pdf"
    args.output = args.output or OUTPUT / "figures" / filename
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.from_run:
        table = comparison(OUTPUT / "empirical", args.from_run)
        table.to_csv(args.output.with_suffix(".csv"), index=False)
    else:
        table = pd.read_csv(args.csv, dtype={"term": str})
    models = []
    for label, rows in table.groupby("method", sort=False):
        values = rows.set_index("term").loc[TERM_LABELS]
        models.append(dict(label=label, mean=values["mean"].to_list(), std=values["std"].to_list()))
    plot_comparison(models, TERM_LABELS, args.output)


if __name__ == "__main__":
    main()
