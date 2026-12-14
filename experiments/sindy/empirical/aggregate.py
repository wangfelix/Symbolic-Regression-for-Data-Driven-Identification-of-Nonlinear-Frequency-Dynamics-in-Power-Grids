"""
Aggregate results from SINDy SLURM array job outputs.

Reads all per-chunk CSV files from outputs/empirical/sindy/<run-name>/,
combines them, re-simulates each chunk from its stored polynomial coefficients,
applies a divergence filter (|omega_sim| > threshold → unstable), and reports
RMSE statistics for stable chunks only.

Usage:
    python -m experiments.sindy.empirical.aggregate --run-name study
"""

import argparse
import datetime
import glob
import math
import os

import numpy as np
import pandas as pd

from experiments.empirical.data import (
    check_alignment,
    get_all_valid_chunks,
    load_data,
    prepare_data,
)
from experiments.paths import output_path
from experiments.results import write_summary
from experiments.scoring import compute_rmse, simulate_chunk
from experiments.sindy.model import coefficient_names, polynomial_degree

# Configuration

SIGMA = 15
DT = 1.0
# Divergence threshold: if any |omega_sim| exceeds this, the chunk
# is considered divergent/unstable and excluded from RMSE statistics.
OMEGA_DIVERGENCE_THRESHOLD = 0.4


def prepare_chunk(chunk_df, sigma=SIGMA, dt=DT):
    t, state, _ = prepare_data(chunk_df, dt, sigma)
    return t, state[:, 0], state[:, 1]


# Forward simulation from polynomial coefficients


def make_poly3_rhs(coeffs):
    """
    Build RHS for the full degree-3 polynomial omega equation.

    d(omega)/dt = c0 + c1*θ + c2*ω + c3*θ² + c4*θω + c5*ω²
                  + c6*θ³ + c7*θ²ω + c8*θω² + c9*ω³
    """
    c0, c1, c2, c3, c4, c5, c6, c7, c8, c9 = coeffs

    def rhs(t, y):
        theta, omega = y
        dw = (
            c0
            + c1 * theta
            + c2 * omega
            + c3 * theta**2
            + c4 * theta * omega
            + c5 * omega**2
            + c6 * theta**3
            + c7 * theta**2 * omega
            + c8 * theta * omega**2
            + c9 * omega**3
        )
        return [omega, dw if math.isfinite(dw) else 0.0]

    return rhs


# Main


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-name", type=str, required=True, help="Folder name inside outputs/empirical/sindy"
    )
    args = parser.parse_args()

    results_dir = output_path("empirical", "sindy", args.run_name)

    csv_files = sorted(glob.glob(os.path.join(results_dir, "chunks_*.csv")))

    combined_csv_path = os.path.join(results_dir, "all_chunks_combined.csv")
    use_combined = not csv_files
    if use_combined:
        if not os.path.isfile(combined_csv_path):
            raise FileNotFoundError(f"No per-chunk or combined results in {results_dir}")
        csv_files = [combined_csv_path]

    print(f"Found {len(csv_files)} CSV files")

    # 1. Combine all per-chunk CSVs

    dfs = []
    for f in csv_files:
        with open(f, "r") as fh:
            first_line = fh.readline().strip()
        has_header = first_line.startswith("Chunk_Index")
        if has_header:
            df = pd.read_csv(f)
        else:
            df = pd.read_csv(
                f,
                header=None,
                names=[
                    "Chunk_Index",
                    "Chunk_Start_Time",
                    "Sim_RMSE_Omega",
                    "Sim_RMSE_Theta",
                    "Sim_RMSE_Total",
                    "Eq_Theta",
                    "Eq_Omega",
                ]
                + coefficient_names(3),
            )
        dfs.append(df)

    if len({polynomial_degree(df.columns) for df in dfs}) != 1:
        parser.error("Found multiple SINDy degrees. Use separate run names for each configuration.")
    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.drop_duplicates(subset=["Chunk_Index"], keep="last")
    combined = combined.sort_values("Chunk_Index").reset_index(drop=True)

    print(f"Total unique chunks: {len(combined)}")

    degree = polynomial_degree(combined.columns)
    coeff_cols = coefficient_names(degree)

    # Convert numeric columns
    numeric_cols = ["Sim_RMSE_Omega", "Sim_RMSE_Theta", "Sim_RMSE_Total"] + coeff_cols
    for col in numeric_cols:
        if col in combined.columns:
            combined[col] = pd.to_numeric(combined[col], errors="coerce")

    # 2. Load empirical data

    data = load_data()
    all_chunks = get_all_valid_chunks(data)
    check_alignment(combined, all_chunks)
    n_total_chunks = len(all_chunks)

    # 3. Re-simulate each chunk with divergence filter

    rmse_values = []
    n_stable = 0
    n_divergent = 0
    n_sim_fail = 0

    for _, row in combined.iterrows():
        chunk_id = int(row["Chunk_Index"])

        if chunk_id < 0 or chunk_id >= n_total_chunks:
            n_sim_fail += 1
            continue

        chunk_start, chunk_df = all_chunks[chunk_id]
        t_arr, theta, omega = prepare_chunk(chunk_df, sigma=SIGMA)

        # Pad only absent higher powers. A failed fit must never become a zero model.
        coeffs = [float(row[c]) for c in coeff_cols]
        if not np.isfinite(coeffs).all():
            n_sim_fail += 1
            continue
        coeffs += [0.0] * (10 - len(coeffs))

        # Build RHS and simulate
        rhs_func = make_poly3_rhs(coeffs)
        theta_sim, omega_sim = simulate_chunk(t_arr, theta[0], omega[0], rhs_func)

        # Check for solver failure
        if np.all(np.isnan(omega_sim)):
            n_sim_fail += 1
            continue

        # Divergence check: |omega_sim| > threshold
        max_abs_omega = np.nanmax(np.abs(omega_sim))
        if max_abs_omega > OMEGA_DIVERGENCE_THRESHOLD:
            n_divergent += 1
            continue

        # Stable → compute RMSE
        rmse_omega = compute_rmse(omega_sim, omega)
        rmse_values.append(rmse_omega)
        n_stable += 1

        n_processed = n_stable + n_divergent + n_sim_fail
        if n_processed % 500 == 0:
            print(
                f"  Processed {n_processed} chunks "
                f"({n_stable} stable, {n_divergent} divergent, "
                f"{n_sim_fail} sim-fail) ..."
            )

    # 4. Report results

    n_processed = n_stable + n_divergent + n_sim_fail
    rmse_arr = np.array(rmse_values)

    print(f"\n{'=' * 60}")
    print("SINDy AGGREGATED RESULTS (divergence-filtered)")
    print(f"{'=' * 60}")
    print(f"Smoothing: sigma={SIGMA}")
    print(f"Divergence threshold: |omega_sim| > {OMEGA_DIVERGENCE_THRESHOLD}")
    print()
    print(f"Total chunks processed: {n_processed}")
    print(f"  Stable simulations:                {n_stable}")
    print(f"  Divergent/unstable (|ω|>{OMEGA_DIVERGENCE_THRESHOLD}):  {n_divergent}")
    print(f"  Solver failures (NaN):             {n_sim_fail}")
    print()
    if len(rmse_arr) > 0:
        print("Forward-Simulated RMSE (omega) — stable chunks only:")
        print(f"  Mean:   {np.mean(rmse_arr):.6e}")
        print(f"  Std:    {np.std(rmse_arr):.6e}")
        print(f"  Median: {np.median(rmse_arr):.6e}")
        print(f"  Min:    {np.min(rmse_arr):.6e}")
        print(f"  Max:    {np.max(rmse_arr):.6e}")
        print(f"  25th %: {np.percentile(rmse_arr, 25):.6e}")
        print(f"  75th %: {np.percentile(rmse_arr, 75):.6e}")
    else:
        print("  No stable chunks found!")
    print(f"{'=' * 60}")

    # Build stats dict
    stats = {
        "total_chunks": n_processed,
        "training_finite_chunks": int(np.isfinite(combined["Sim_RMSE_Omega"]).sum()),
        "stable_chunks": n_stable,
        "divergent_chunks": n_divergent,
        "sim_fail_chunks": n_sim_fail,
        "omega_divergence_threshold": OMEGA_DIVERGENCE_THRESHOLD,
    }
    if len(rmse_arr) > 0:
        stats["sim_rmse_omega_stable"] = {
            "mean": float(np.mean(rmse_arr)),
            "std": float(np.std(rmse_arr)),
            "median": float(np.median(rmse_arr)),
            "min": float(np.min(rmse_arr)),
            "max": float(np.max(rmse_arr)),
            "q25": float(np.percentile(rmse_arr, 25)),
            "q75": float(np.percentile(rmse_arr, 75)),
        }
    stats["config"] = {
        "sigma": SIGMA,
        "degree": degree,
        "features": ["theta", "omega"],
    }
    stats["timestamp"] = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save combined CSV and summary
    if not use_combined:
        combined.to_csv(combined_csv_path, index=False)
        print(f"Combined CSV saved to {combined_csv_path}")

    stats_path = os.path.join(results_dir, "aggregated_summary.json")
    with open(stats_path, "w") as f:
        write_summary(stats, f, indent=4)
    print(f"Aggregated summary saved to: {stats_path}")


if __name__ == "__main__":
    main()
