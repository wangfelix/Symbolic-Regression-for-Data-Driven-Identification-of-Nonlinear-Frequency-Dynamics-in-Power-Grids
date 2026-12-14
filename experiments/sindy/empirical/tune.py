"""
SINDy Hyperparameter Tuning on 9:00-10:00 5-Minute Chunks

Exhaustive grid search over sigma, degree, and STLSQ threshold.
Each SLURM array task evaluates one hyperparameter combination
across all valid 9:00-10:00 chunks.

Usage:
    python -m experiments.sindy.empirical.tune --combo-index 0
    python -m experiments.sindy.empirical.tune --combo-index 0 --run-name study
    python -m experiments.sindy.empirical.tune  # evaluate all combos sequentially
"""

import argparse
import csv
import datetime
import os

import numpy as np

from experiments.empirical.data import get_valid_chunks_9_to_10, load_data, prepare_data
from experiments.paths import output_path
from experiments.results import write_summary
from experiments.search import generate_all_combos
from experiments.sindy.model import evaluate_hyperparams

# HYPERPARAMETER SEARCH SPACE

HYPERPARAMETER_SPACE = {
    "sigma": [0, 5, 10, 15],
    "degree": [1, 2, 3],
    "threshold": [1e-10, 1e-5, 1e-3, 1e-2, 1e-1],
}

# Total: 4 * 3 * 5 = 60 combinations


def main():
    parser = argparse.ArgumentParser(description="SINDy hyperparameter tuning on 9:00-10:00 chunks")
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=300,
        help="Maximum number of 9:00-10:00 chunks to use (default: 300)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for chunk sampling (default: 42)"
    )
    parser.add_argument(
        "--combo-index",
        type=int,
        default=None,
        help="Specific combo index to evaluate (for SLURM arrays)",
    )
    parser.add_argument("--run-name", type=str, default=None, help="Custom name for the run folder")
    args = parser.parse_args()

    start_time = datetime.datetime.now()
    timestamp = start_time.strftime("%Y%m%d_%H%M%S")

    # Load data
    data = load_data()
    chunks = get_valid_chunks_9_to_10(data, max_chunks=args.max_chunks, seed=args.seed)

    # Generate all combos (exhaustive — only 70 total)
    all_combos = generate_all_combos(HYPERPARAMETER_SPACE)
    n_combos = len(all_combos)
    if args.combo_index is not None and not 0 <= args.combo_index < n_combos:
        parser.error(f"--combo-index must be between 0 and {n_combos - 1}")
    n_chunks = len(chunks)

    print(f"\n{'=' * 60}")
    print("SINDy HYPERPARAMETER TUNING — EXHAUSTIVE GRID SEARCH")
    print(f"{'=' * 60}")
    print(f"Search space: {n_combos} combinations")
    print(f"  sigma:     {HYPERPARAMETER_SPACE['sigma']}")
    print(f"  degree:    {HYPERPARAMETER_SPACE['degree']}")
    print(f"  threshold: {HYPERPARAMETER_SPACE['threshold']}")
    print(f"Chunks per combination: {n_chunks}")
    if args.combo_index is not None:
        print(f"Evaluating combo index: {args.combo_index}")
    print(f"{'=' * 60}\n")

    # Output directory
    if args.run_name:
        results_dir = output_path("empirical", "sindy", "tuning", args.run_name)
    else:
        results_dir = output_path("empirical", "sindy", "tuning", f"run_{timestamp}")

    os.makedirs(results_dir, exist_ok=True)

    # CSV file
    if args.combo_index is not None:
        csv_path = os.path.join(results_dir, f"hp_tuning_combo_{args.combo_index:03d}.csv")
    else:
        csv_path = os.path.join(results_dir, f"hp_tuning_{timestamp}.csv")

    hp_keys = list(HYPERPARAMETER_SPACE.keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["Combo_Index"]
            + [k.title() for k in hp_keys]
            + [
                "Mean_RMSE_Omega",
                "Median_RMSE_Omega",
                "Std_RMSE_Omega",
                "Mean_RMSE_Theta",
                "Mean_RMSE_Total",
                "Num_Success",
                "Num_Total",
            ]
        )

    best_mean_rmse = float("inf")
    best_combo = None
    best_combo_idx = -1

    for combo_idx, hyperparams in enumerate(all_combos):
        if args.combo_index is not None and combo_idx != args.combo_index:
            continue

        print(f"\n{'=' * 60}")
        print(
            f"Combo {combo_idx}/{n_combos}: sigma={hyperparams['sigma']}, "
            f"degree={hyperparams['degree']}, threshold={hyperparams['threshold']:.1e}"
        )
        print(f"{'=' * 60}")

        results = evaluate_hyperparams(chunks, hyperparams, prepare_data)

        print(
            f"  => Mean RMSE omega: {results['mean_rmse_omega']:.6f} +/- {results['std_rmse_omega']:.6f}"
        )
        print(f"     Median RMSE omega: {results['median_rmse_omega']:.6f}")
        print(f"     Success: {results['n_success']}/{results['n_total']}")

        # Write to CSV
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            row = [combo_idx]
            for k in hp_keys:
                v = hyperparams[k]
                if isinstance(v, float):
                    row.append(f"{v:.1e}")
                else:
                    row.append(v)
            row += [
                f"{results['mean_rmse_omega']:.6f}"
                if not np.isnan(results["mean_rmse_omega"])
                else "nan",
                f"{results['median_rmse_omega']:.6f}"
                if not np.isnan(results["median_rmse_omega"])
                else "nan",
                f"{results['std_rmse_omega']:.6f}"
                if not np.isnan(results["std_rmse_omega"])
                else "nan",
                f"{results['mean_rmse_theta']:.6f}"
                if not np.isnan(results["mean_rmse_theta"])
                else "nan",
                f"{results['mean_rmse_total']:.6f}"
                if not np.isnan(results["mean_rmse_total"])
                else "nan",
                results["n_success"],
                results["n_total"],
            ]
            writer.writerow(row)

        # Track best
        if not np.isnan(results["mean_rmse_omega"]) and results["mean_rmse_omega"] < best_mean_rmse:
            best_mean_rmse = results["mean_rmse_omega"]
            best_combo = hyperparams.copy()
            best_combo_idx = combo_idx

    # Save combo-level JSON summary
    elapsed = (datetime.datetime.now() - start_time).total_seconds() / 60

    if args.combo_index is not None and best_combo is not None:
        combo_json_path = os.path.join(results_dir, f"combo_{args.combo_index:03d}.json")
        with open(combo_json_path, "w") as f:
            write_summary(
                {
                    "combo_index": args.combo_index,
                    "hyperparams": best_combo,
                    "mean_rmse_omega": best_mean_rmse,
                    "n_chunks": n_chunks,
                    "elapsed_minutes": elapsed,
                    "timestamp": timestamp,
                },
                f,
                indent=4,
            )
        print(f"\nCombo JSON saved to: {combo_json_path}")

    # Final summary
    print(f"\n{'=' * 60}")
    print("SINDy HP TUNING COMPLETE")
    print(f"{'=' * 60}")
    print(f"Results saved to: {csv_path}")
    print(f"Elapsed: {elapsed:.1f} minutes")

    if best_combo is not None:
        print(f"\nBest combination (combo #{best_combo_idx}):")
        for k, v in best_combo.items():
            print(f"  {k}: {v}")
        print(f"  Mean RMSE omega: {best_mean_rmse:.6f}")

        if args.combo_index is None:
            best_json_path = os.path.join(results_dir, f"best_hyperparams_{timestamp}.json")
            with open(best_json_path, "w") as f:
                write_summary(
                    {
                        "best_hyperparams": best_combo,
                        "mean_rmse_omega": best_mean_rmse,
                        "combo_index": best_combo_idx,
                        "n_combos": n_combos,
                        "n_chunks": n_chunks,
                        "timestamp": timestamp,
                        "elapsed_minutes": elapsed,
                    },
                    f,
                    indent=4,
                )
            print(f"Best hyperparams saved to: {best_json_path}")
    else:
        print("\nNo valid results found.")

    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
