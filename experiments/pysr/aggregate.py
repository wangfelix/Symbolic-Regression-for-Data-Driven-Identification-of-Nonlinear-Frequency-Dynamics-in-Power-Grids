"""Combine PySR window tables or compare the settings in a tuning run."""

import argparse
import json
from pathlib import Path

import pandas as pd

from experiments.paths import OUTPUT
from experiments.pysr.synthetic import add_trace_options, results_dir


def collect(directory, pattern):
    files = sorted(directory.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No {pattern} tables in {directory}")
    return pd.concat([pd.read_csv(path) for path in files], ignore_index=True)


def combine(directory, destination):
    df = collect(directory, "results_chunks_*.csv")
    # Overlapping ranges can arise when individual jobs are restarted.
    if df.groupby("chunk_id").t_start.nunique().gt(1).any():
        raise ValueError("Found multiple start times for a chunk. Separate the datasets.")
    rows = len(df)
    df = df.sort_values("loss", kind="stable").drop_duplicates("chunk_id").sort_values("chunk_id")
    destination.parent.mkdir(exist_ok=True, parents=True)
    df.to_csv(destination, index=False)
    print(f"Saved {len(df)} distinct windows from {rows} input rows to {destination}")
    if not df.empty:
        missing = int(df.chunk_id.max() - df.chunk_id.min() + 1 - len(df))
        print(f"Missing IDs within the observed range: {missing}")


def combine_tuning(directory):
    df = collect(directory, "hp_tuning_*.csv").sort_values(["Mean_RMSE", "Combo_Index"])
    df.to_csv(directory / "all_results.csv", index=False)
    valid = df[df.Mean_RMSE.notna() & df.Num_Success.gt(0)]
    if valid.empty:
        raise ValueError(f"No successful PySR configurations in {directory}")
    best = valid.iloc[0]
    params = best.drop(["Combo_Index", "Mean_RMSE", "Num_Success", "Num_Total"]).to_dict()
    record = dict(
        best_hyperparams=params,
        mean_rmse=float(best.Mean_RMSE),
        combo_index=int(best.Combo_Index),
        num_success=int(best.Num_Success),
        num_total=int(best.Num_Total),
        n_combos_evaluated=len(df),
    )
    (directory / "best_hyperparams_final.json").write_text(json.dumps(record, indent=2) + "\n")
    print(
        f"Saved {len(df)} configurations in {directory}. Best combination {record['combo_index']}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    add_trace_options(parser)
    parser.add_argument("--input-dir", type=Path, help="Override the per-chunk input directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--tuning", type=Path, help="Instead combine a directory of tuning CSV files"
    )
    args = parser.parse_args()
    if args.tuning:
        combine_tuning(args.tuning)
        return
    if not args.synthetic and (args.noisy or args.minutes != 5):
        parser.error("--noisy and hourly windows require --synthetic")
    directory = results_dir(args) if args.synthetic else OUTPUT / "empirical" / "pysr"
    combine(
        args.input_dir or directory / "chunks",
        args.output or directory / "results_all_combined.csv",
    )


if __name__ == "__main__":
    main()
