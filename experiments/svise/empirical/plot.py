"""
Plot forward-simulated omega (from SVISE-recovered equation) vs empirical omega.

Reads the equation from a SVISE results CSV, re-simulates the ODE from initial
conditions, and plots against the empirical data for visual comparison.

Usage:
    python -m experiments.svise.empirical.plot --run-dir paper --chunks 1234 5678
    python -m experiments.svise.empirical.plot --run-dir combo38 --best 5
"""

import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

from experiments.empirical.data import get_all_valid_chunks, load_data, prepare_data
from experiments.paths import output_path
from experiments.svise.equations import parse_equation
from experiments.svise.simulation import (
    compute_scaling_params,
    simulate_ode,
)

matplotlib.use("Agg")
import glob
import warnings

import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

warnings.filterwarnings("ignore")


T_SCALE = 30.0


# Data Loading


def prepare_chunk(chunk_df, sigma=0, dt=1.0):
    t, state, raw = prepare_data(chunk_df, dt, sigma)
    return t, state[:, 0], state[:, 1], raw


# Equation Parsing & Simulation


# Plotting


def plot_chunk(
    chunk_idx,
    chunk_start_time,
    t,
    omega_raw,
    omega_sim,
    eq_omega_str,
    eq_phys_str,
    rmse_gp,
    rmse_sim,
    output_dir,
    diff_omega=np.nan,
):
    """Plot forward-simulated omega vs empirical omega for a single chunk.
    Creates two separate plots: one with raw data, one with sigma=15 smoothed data.
    If diff_omega is finite, draws a ±2σ diffusion tube around the ODE path."""

    # Diffusion tube: std(t) = sqrt(q_phys * t), ±2σ band
    has_tube = np.isfinite(diff_omega) and diff_omega > 0
    if has_tube:
        std_tube = 2.0 * np.sqrt(diff_omega * t)

    # Plot 1: raw empirical vs forward sim
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.plot(t, omega_raw, color="#2196F3", linewidth=0.6, alpha=0.9, label="Empirical (raw)")
    if has_tube:
        ax.fill_between(
            t,
            omega_sim - std_tube,
            omega_sim + std_tube,
            color="#F44336",
            alpha=0.12,
            label="Diffusion $\\pm 2\\sigma$",
        )
    ax.plot(
        t, omega_sim, color="#F44336", linewidth=1.0, alpha=0.9, linestyle="--", label="Forward sim"
    )
    ax.set_xlabel("Time (s)", fontsize=7)
    ax.set_ylabel("$\\omega$ (rad/s)", fontsize=7)
    ax.set_title(f"Chunk {chunk_idx} — {chunk_start_time}", fontsize=7)
    ax.legend(loc="upper right", fontsize=5.5)
    ax.tick_params(labelsize=6)
    plt.tight_layout()
    path_raw = os.path.join(output_dir, f"chunk_{chunk_idx:06d}_raw.png")
    plt.savefig(path_raw, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path_raw}")

    # Plot 2: sigma=15 smoothed empirical vs forward sim (with raw background)
    omega_smooth15 = gaussian_filter1d(omega_raw, sigma=15)

    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.plot(t, omega_raw, color="#2196F3", linewidth=0.4, alpha=0.3, label="Empirical (raw)")
    ax.plot(
        t,
        omega_smooth15,
        color="#4CAF50",
        linewidth=1.0,
        alpha=0.9,
        label="Empirical ($\\sigma$=15)",
    )
    if has_tube:
        ax.fill_between(
            t,
            omega_sim - std_tube,
            omega_sim + std_tube,
            color="#F44336",
            alpha=0.12,
            label="Diffusion $\\pm 2\\sigma$",
        )
    ax.plot(
        t, omega_sim, color="#F44336", linewidth=1.0, alpha=0.9, linestyle="--", label="Forward sim"
    )
    ax.set_xlabel("Time (s)", fontsize=7)
    ax.set_ylabel("$\\omega$ (rad/s)", fontsize=7)
    ax.set_title(f"Chunk {chunk_idx} — {chunk_start_time}", fontsize=7)
    ax.legend(loc="upper right", fontsize=5.5)
    ax.tick_params(labelsize=6)
    plt.tight_layout()
    path_smooth = os.path.join(output_dir, f"chunk_{chunk_idx:06d}_sigma15.png")
    plt.savefig(path_smooth, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path_smooth}")


# Main


def main():
    parser = argparse.ArgumentParser(description="Plot forward-simulated omega vs empirical")
    parser.add_argument("--run-dir", type=str, required=True, help="Path to SVISE run directory")
    parser.add_argument(
        "--chunks", type=int, nargs="+", default=None, help="Specific chunk indices to plot"
    )
    parser.add_argument(
        "--best", type=int, default=None, help="Plot the N best chunks by Sim_RMSE_Omega"
    )
    parser.add_argument(
        "--sigma",
        type=int,
        default=0,
        help="Gaussian smoothing sigma for empirical data (default: 0 = raw)",
    )
    args = parser.parse_args()

    run_dir = args.run_dir
    if not os.path.isabs(run_dir):
        run_dir = output_path("empirical", "svise", run_dir)

    # Load results CSV
    combined_path = os.path.join(run_dir, "all_chunks_combined.csv")
    if os.path.exists(combined_path):
        df = pd.read_csv(combined_path)
    else:
        csv_files = sorted(glob.glob(os.path.join(run_dir, "chunks_*.csv")))
        if not csv_files:
            print(f"No CSV files found in {run_dir}")
            return
        dfs = [pd.read_csv(f) for f in csv_files]
        df = pd.concat(dfs, ignore_index=True)
        df = df.drop_duplicates(subset=["Chunk_Index"], keep="last")

    for col in ["Orig_RMSE_Omega", "Sim_RMSE_Omega"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Determine which chunks to plot
    if args.chunks:
        chunk_indices = args.chunks
    elif args.best:
        valid = df[df["Sim_RMSE_Omega"].notna()].sort_values("Sim_RMSE_Omega")
        chunk_col = "Chunk_Index" if "Chunk_Index" in valid.columns else "Active_Chunk_Index"
        chunk_indices = valid[chunk_col].head(args.best).tolist()
        print(f"Plotting {args.best} best chunks by Sim_RMSE_Omega")
    else:
        print("Specify --chunks or --best")
        return

    # Load empirical data
    data = load_data()
    all_chunks = get_all_valid_chunks(data)
    n_chunks = len(all_chunks)
    print(f"Found {n_chunks} valid chunks")

    # Output directory
    plots_dir = os.path.join(run_dir, "plots_forward_sim")
    os.makedirs(plots_dir, exist_ok=True)

    chunk_col = "Chunk_Index" if "Chunk_Index" in df.columns else "Active_Chunk_Index"

    for chunk_idx in chunk_indices:
        chunk_idx = int(chunk_idx)

        # Get equation from CSV
        row = df[df[chunk_col] == chunk_idx]
        if len(row) == 0:
            print(f"  Chunk {chunk_idx}: not found in CSV, skipping")
            continue
        row = row.iloc[0]

        eq_omega_str = str(row.get("Eq_Omega", ""))
        eq_phys_str = str(row.get("Eq_Omega_Physical", "N/A"))
        rmse_gp = float(row.get("Orig_RMSE_Omega", np.nan))
        diff_omega = float(row.get("Diffusion_Omega", np.nan))

        if not eq_omega_str or eq_omega_str == "nan" or "FAILED" in eq_omega_str:
            print(f"  Chunk {chunk_idx}: no valid equation, skipping")
            continue

        if chunk_idx >= n_chunks:
            print(f"  Chunk {chunk_idx}: out of range ({n_chunks} total), skipping")
            continue

        # Load and prepare empirical data
        chunk_start_time, chunk_df = all_chunks[chunk_idx]
        t, theta_emp, omega_emp, omega_raw = prepare_chunk(chunk_df, sigma=args.sigma)
        mean_x, std_x = compute_scaling_params(theta_emp, omega_emp)

        # Parse equation and simulate
        try:
            coeffs = parse_equation(eq_omega_str)
            theta_sim, omega_sim = simulate_ode(
                t, theta_emp[0], omega_emp[0], coeffs, mean_x, std_x
            )

            if np.any(np.isnan(omega_sim)) or np.any(np.isinf(omega_sim)):
                print(f"  Chunk {chunk_idx}: simulation diverged, skipping")
                continue
            if np.max(np.abs(omega_sim)) > 100 * np.max(np.abs(omega_emp)):
                print(f"  Chunk {chunk_idx}: simulation blew up, skipping")
                continue

            rmse_sim = np.sqrt(np.mean((omega_sim - omega_emp) ** 2))
        except Exception as e:
            print(f"  Chunk {chunk_idx}: simulation failed ({e}), skipping")
            continue

        print(
            f"  Chunk {chunk_idx} ({chunk_start_time}): GP RMSE={rmse_gp:.6f}, Sim RMSE={rmse_sim:.6f}"
        )

        plot_chunk(
            chunk_idx,
            chunk_start_time,
            t,
            omega_raw if args.sigma == 0 else omega_emp,
            omega_sim,
            eq_omega_str,
            eq_phys_str,
            rmse_gp,
            rmse_sim,
            plots_dir,
            diff_omega=diff_omega,
        )

    print(f"\nAll plots saved to: {plots_dir}")


if __name__ == "__main__":
    main()
