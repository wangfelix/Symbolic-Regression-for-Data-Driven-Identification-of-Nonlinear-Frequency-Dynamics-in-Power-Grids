"""
Plot forward-simulated omega (from PySR-recovered equation) vs empirical omega.

Reads the equation from a PySR results CSV, re-simulates the ODE from initial
conditions, and plots against the empirical + smoothed data for visual comparison.

If --train-missing is passed and a requested chunk is not in the CSV, PySR is
trained on-the-fly for that chunk using the tuned hyperparameters.

Usage:
    python -m experiments.pysr.empirical.plot --best 50
    python -m experiments.pysr.empirical.plot --chunks 1234 5678
    python -m experiments.pysr.empirical.plot --chunks 98237 --train-missing
    python -m experiments.pysr.empirical.plot --best 20 --csv /path/to/results.csv
"""

import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

from experiments.empirical.data import get_all_valid_chunks, load_data
from experiments.empirical.smoothed import plot_chunk, prepare_chunk
from experiments.paths import output_path
from experiments.pysr.equations import pysr_expr_to_func
from experiments.pysr.training import EMPIRICAL, fit_equation, simulate_chunk

matplotlib.use("Agg")
import warnings

warnings.filterwarnings("ignore")

SIGMA = 15
DT = 1.0
SCRIPT_DIR = output_path("empirical", "pysr")
DEFAULT_CSV = os.path.join(SCRIPT_DIR, "results_all_combined.csv")


# Equation Parsing & Simulation


def train_pysr_chunk(chunk_idx, chunk_df, plots_dir):
    """Fit a missing chunk using exactly the search settings from the runner."""
    _, _, omega, theta = prepare_chunk(chunk_df)
    directory = os.path.join(plots_dir, f"pysr_tmp_chunk_{chunk_idx:06d}")
    best = fit_equation(theta, omega, np.gradient(omega, DT), EMPIRICAL, directory)
    return str(best["equation"])


# Main


def main():
    parser = argparse.ArgumentParser(
        description="Plot PySR forward-simulated omega vs empirical omega"
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=DEFAULT_CSV,
        help="Path to PySR results CSV (default: results_all_combined.csv)",
    )
    parser.add_argument(
        "--chunks", type=int, nargs="+", default=None, help="Specific chunk indices to plot"
    )
    parser.add_argument(
        "--best", type=int, default=None, help="Plot the N best chunks by rmse_omega"
    )
    parser.add_argument(
        "--train-missing",
        action="store_true",
        help="Train PySR on-the-fly for chunks not found in CSV",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.csv):
        if args.best:
            print(f"Error: CSV not found: {args.csv}")
            return
        elif not args.train_missing:
            print(f"Error: CSV not found: {args.csv}")
            print("Use --train-missing to train PySR on-the-fly for requested chunks.")
            return
        # --train-missing with --chunks: CSV optional
        df = pd.DataFrame()
    else:
        # Load results CSV
        print(f"Loading results from {args.csv}...")
        df = pd.read_csv(args.csv)
        df["rmse_omega"] = pd.to_numeric(df["rmse_omega"], errors="coerce")

    # Determine which chunks to plot
    if args.chunks:
        chunk_indices = args.chunks
    elif args.best:
        valid = df[(df["sim_ok"].eq(True)) & (df["rmse_omega"].notna())].sort_values("rmse_omega")
        chunk_indices = valid["chunk_id"].head(args.best).tolist()
        print(f"Plotting {args.best} best chunks by rmse_omega")
    else:
        print("Specify --chunks or --best")
        return

    # Load empirical data
    data = load_data()
    all_chunks = get_all_valid_chunks(data)
    n_chunks = len(all_chunks)
    print(f"Found {n_chunks} valid chunks")

    # Output directory next to CSV
    csv_dir = SCRIPT_DIR
    plots_dir = os.path.join(csv_dir, "plots_forward_sim")
    os.makedirs(plots_dir, exist_ok=True)

    plotted = 0
    trained = 0
    for chunk_idx in chunk_indices:
        chunk_idx = int(chunk_idx)

        if chunk_idx >= n_chunks:
            print(f"  Chunk {chunk_idx}: out of range ({n_chunks} total), skipping")
            continue

        # Look up equation from CSV
        eq_str = None
        rmse_csv = np.nan
        if len(df) > 0:
            row = df[df["chunk_id"] == chunk_idx]
            if len(row) > 0:
                row = row.iloc[0]
                eq_str = str(row.get("equation", ""))
                rmse_csv = float(row.get("rmse_omega", np.nan))
                if not eq_str or eq_str == "nan":
                    eq_str = None

        # Train on-the-fly if missing
        if eq_str is None:
            if args.train_missing:
                chunk_start_time, chunk_df = all_chunks[chunk_idx]
                print(f"  Chunk {chunk_idx} ({chunk_start_time}): not in CSV, training PySR...")
                eq_str = train_pysr_chunk(chunk_idx, chunk_df, plots_dir)
                trained += 1
                if eq_str is None:
                    print(f"  Chunk {chunk_idx}: training failed, skipping")
                    continue
            else:
                print(
                    f"  Chunk {chunk_idx}: not found in CSV, skipping "
                    "(use --train-missing to train on-the-fly)"
                )
                continue

        # Load and prepare empirical data
        chunk_start_time, chunk_df = all_chunks[chunk_idx]
        t, omega_raw, omega_smooth, theta_smooth = prepare_chunk(chunk_df)

        # Parse equation and simulate ODE
        try:
            dyn_func = pysr_expr_to_func(eq_str)
            theta_sim, omega_sim = simulate_chunk(t, theta_smooth[0], omega_smooth[0], dyn_func)

            if np.any(np.isnan(omega_sim)) or np.any(np.isinf(omega_sim)):
                print(f"  Chunk {chunk_idx}: simulation diverged, skipping")
                continue
            if np.max(np.abs(omega_sim)) > 100000000000 * np.max(np.abs(omega_smooth)):
                print(f"  Chunk {chunk_idx}: simulation blew up, skipping")
                continue

            rmse_sim = np.sqrt(np.mean((omega_sim - omega_smooth) ** 2))
        except Exception as e:
            print(f"  Chunk {chunk_idx}: simulation failed ({e}), skipping")
            continue

        if np.isfinite(rmse_csv):
            print(
                f"  Chunk {chunk_idx} ({chunk_start_time}): "
                f"CSV RMSE={rmse_csv:.6f}, Recomputed RMSE={rmse_sim:.6f}"
            )
        else:
            print(f"  Chunk {chunk_idx} ({chunk_start_time}): RMSE={rmse_sim:.6f}  eq={eq_str}")

        plot_chunk(
            chunk_idx, chunk_start_time, t, omega_raw, omega_smooth, omega_sim, rmse_sim, plots_dir
        )
        plotted += 1

    print(f"\n{plotted} plots saved to: {plots_dir}")
    if trained > 0:
        print(f"({trained} chunks trained on-the-fly with PySR)")


if __name__ == "__main__":
    main()
