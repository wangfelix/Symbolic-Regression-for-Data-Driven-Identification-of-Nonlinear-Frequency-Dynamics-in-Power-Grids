"""Expand synthetic PySR equations and report both recovery and simulation statistics."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.pysr.equations import COEF_KEYS, recompute
from experiments.pysr.synthetic import add_trace_options, results_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_trace_options(parser)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    directory = results_dir(args)
    directory.mkdir(parents=True, exist_ok=True)
    df = recompute(pd.read_csv(args.csv or directory / "results_all_combined.csv"))
    df.to_csv(directory / "results_recomputed_coefs.csv", index=False)

    # These are the synthetic script's limits, distinct from the empirical divergence rule.
    ok = df.sim_ok.astype(str).str.strip().str.lower().eq("true")
    valid = ok & df.rmse_omega.le(1.0) & df.rmse_theta.le(10.0)
    scores = df.loc[valid, ["rmse_omega", "rmse_theta"]].copy()
    scores["rmse_total"] = np.sqrt((scores.rmse_omega**2 + scores.rmse_theta**2) / 2)
    print(f"Completed simulations {ok.sum()}/{len(df)}.")
    print(f"Passing both RMSE limits (ω ≤ 1 rad/s, θ ≤ 10 rad): {valid.sum()}/{len(df)}.")
    if not scores.empty:
        print(scores.agg(["mean", "std", "median", "min", "max"]))
        if "complexity" in df:
            print(df.loc[valid, "complexity"].value_counts().head(10))
    else:
        print("No simulation passed both limits. No RMSE summary is available.")
    table = df[COEF_KEYS]
    stats = pd.DataFrame(
        dict(
            mean=table.mean(),
            mean_absolute=table.abs().mean(),
            std=table.std(),
            present=table.count(),
        )
    )
    stats.to_csv(directory / "coefficient_stats.csv", index_label="term")
    print("Coefficient statistics across identified equations, omitting absent terms")
    print(stats)


if __name__ == "__main__":
    main()
