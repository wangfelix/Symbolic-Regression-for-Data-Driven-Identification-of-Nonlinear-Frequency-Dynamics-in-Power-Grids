"""Translate three model-specific coefficient tables into the plotting schema."""

import argparse

import numpy as np
import pandas as pd

from experiments.paths import OUTPUT
from experiments.pysr.equations import COEF_KEYS, COEF_LABELS, coefficient_table
from experiments.svise.physical import coefficients

# The original wide summaries use these ASCII labels in PolynomialLibrary order.
KEYS = [
    "const",
    "theta",
    "omega",
    "theta^2",
    "theta_omega",
    "omega^2",
    "theta^3",
    "theta^2_omega",
    "theta_omega^2",
    "omega^3",
]
LABELS = ["1", "θ", "ω", "θ²", "θω", "ω²", "θ³", "θ²ω", "θω²", "ω³"]


def sindy_stats(table):
    """Use absolute coefficients on rows with a finite training score."""
    from experiments.sindy.model import coefficient_names, polynomial_degree

    columns = coefficient_names(polynomial_degree(table.columns))
    values = table[columns].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(pd.to_numeric(table["Sim_RMSE_Omega"], errors="coerce"))
    magnitudes = values.loc[valid].abs().replace(np.inf, np.nan).dropna()
    if magnitudes.empty:
        raise ValueError("No complete SINDy coefficients with a finite training score.")
    magnitudes = magnitudes.reindex(columns=coefficient_names(3), fill_value=0.0)
    return magnitudes.mean().to_numpy(), magnitudes.std().to_numpy()


def svise_stats(table):
    """Use absolute physical coefficients for all parseable equations."""
    parsed = table["Eq_Omega_Physical"].map(coefficients).dropna()
    if parsed.empty:
        raise ValueError("No usable physical SVISE equations.")
    magnitudes = np.abs(np.asarray(parsed.to_list()))
    return magnitudes.mean(axis=0), magnitudes.std(axis=0)


def pysr_stats(table):
    """Missing terms are absent. The historical standard deviation uses signed values."""
    values = table[COEF_KEYS].replace([np.inf, -np.inf], np.nan)
    values = values.rename(columns=dict(zip(COEF_KEYS, COEF_LABELS, strict=True)))[LABELS]
    return values.abs().mean().to_numpy(), values.std().to_numpy()


def comparison(directory, run):
    frames = []
    for label, fn in (("SVISE", svise_stats), ("PySR", pysr_stats), ("SINDy", sindy_stats)):
        path = (
            coefficient_table(directory / "pysr")
            if label == "PySR"
            else directory / label.lower() / run / "all_chunks_combined.csv"
        )
        means, stds = fn(pd.read_csv(path))
        frames.append(pd.DataFrame(dict(method=label, term=LABELS, mean=means, std=stds)))
    return pd.concat(frames, ignore_index=True)


def write_window_stats(method, calculate):
    """Write the one-row summary expected by the individual plotting commands."""
    parser = argparse.ArgumentParser(description=f"Summarize empirical {method} coefficients.")
    parser.add_argument("--run-name", default="paper")
    args = parser.parse_args()
    directory = OUTPUT / "empirical" / method.lower() / args.run_name
    means, stds = calculate(pd.read_csv(directory / "all_chunks_combined.csv"))
    rows = pd.DataFrame(dict(mean=means, std=stds), index=KEYS)
    summary = {f"{key}_{metric}": row[metric] for key, row in rows.iterrows() for metric in rows}
    destination = directory / "omega_coefficient_stats.csv"
    pd.DataFrame([summary]).to_csv(destination, index=False, float_format="%.6f")
    print(rows.to_string())
    print(f"Saved {destination}")
