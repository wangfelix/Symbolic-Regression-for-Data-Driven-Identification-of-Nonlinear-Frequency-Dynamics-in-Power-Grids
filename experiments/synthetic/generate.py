"""Simulate the 1D-L-KM swing equation with Euler–Maruyama steps of one second."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.empirical.data import NOMINAL_HZ, load_data
from experiments.paths import REFERENCE, SYNTHETIC, empirical_path
from experiments.synthetic.model import (
    Euler_Maruyama_Model2,
    KM_Coeff_1,
    KM_Coeff_2,
    data_cleaning,
    data_filter,
    exp_decay,
    power_mismatch,
)

DISPATCH = 1  # Hourly dispatch
DELTA_T = 1.0  # Euler-Maruyama time step (seconds)
T_FINAL = 900 * 96 * 30  # 30 days in seconds (= 2,592,000)
SEED = 42
TREND = 1  # Boolean-like: 1 = de-trend before KM, 0 = don't

# KM analysis parameters
BW_DRIFT = 0.1
BW_DIFF = 0.1
DIST_DRIFT = 500
DIST_DIFF = 500


def estimate_parameters(data_path, sigma, samples):
    """Estimate the coefficients from the selected 1 Hz recording."""
    # Step 1: Load and clean data
    freq = load_data(data_path)["freq"].dropna()

    # Use a frequency band of ±1 Hz around the nominal frequency.
    freq_clean = data_cleaning(freq, freq_limits=(NOMINAL_HZ - 1, NOMINAL_HZ + 1))

    # Drop remaining NaN
    freq_clean = freq_clean.dropna()
    print(f"Clean data: {len(freq_clean)} samples")

    # Convert the frequency deviation to angular velocity in rad/s.
    omega = (freq_clean.values - NOMINAL_HZ) * 2 * np.pi
    print(f"Angular velocity: mean={np.mean(omega):.6f}, std={np.std(omega):.6f} rad/s")

    # Step 2: Estimate parameters
    print(f"\n{'=' * 60}")
    print("PARAMETER ESTIMATION")
    print(f"{'=' * 60}")

    # De-trend for KM analysis
    if sigma > 0:
        omega_filtered = data_filter(omega, sigma=sigma)
        omega_detrended = omega - TREND * omega_filtered
        print(f"  De-trending with sigma={sigma}")
    else:
        omega_detrended = omega.copy()
        print("  No de-trending (sigma=0)")

    # c_1: drift coefficient (primary control)
    print("\nEstimating c_1 (drift/damping)...")
    c_1 = KM_Coeff_1(
        omega_detrended, dim=1, time_res=1, bandwidth=BW_DRIFT, dist=DIST_DRIFT, order=1
    )
    print(f"  c_1 = {c_1}")
    # c_1 is returned as array; for order=1 with ::2 slicing, it's the slope
    c_1_scalar = float(c_1[0]) if hasattr(c_1, "__len__") else float(c_1)

    # c_2_decay: secondary control (exponential decay rate)
    print("\nEstimating c_2_decay (secondary control)...")
    c_2_decay = exp_decay(omega, time_res=1, size=899)
    # If sigma=0 (no de-trending), disable secondary control coupling
    effective_trend = TREND if sigma > 0 else 0
    c_2_decay = effective_trend * c_2_decay
    c_2 = c_2_decay * c_1_scalar
    print(f"  c_2_decay = {c_2_decay:.8f}")
    print(f"  c_2 = c_2_decay * c_1 = {c_2:.8f}")

    # Delta_P: power mismatch
    print("\nEstimating Delta_P (power mismatch)...")
    Delta_P = power_mismatch(
        omega,
        avg_for_each_hour=False,
        dispatch=DISPATCH,
        start_minute=0,
        end_minute=1 / 6,
        length_seconds_of_interval=5,
    )
    print(f"  Delta_P = {Delta_P:.8f}")

    # epsilon: noise amplitude (Wiener process)
    print("\nEstimating epsilon (noise amplitude)...")
    epsilon = KM_Coeff_2(
        omega_detrended,
        dim=1,
        time_res=1,
        bandwidth=BW_DIFF,
        dist=DIST_DIFF,
        multiplicative_noise=False,
    )
    print(f"  epsilon = {epsilon:.8f}")

    return {
        "c_1": c_1_scalar,
        "c_2_decay": c_2_decay,
        "c_2": c_2,
        "Delta_P": float(Delta_P),
        "epsilon": float(epsilon),
        "detrend_sigma": sigma,
        "dispatch": DISPATCH,
        "delta_t": DELTA_T,
        "t_final": samples,
        "seed": SEED,
        "nominal_freq_hz": NOMINAL_HZ,
        "n_samples": samples,
        "n_5min_chunks": samples // 300,
        "model": "Model 2 (Linear with dispatch)",
        "equation": "domega/dt = c_1*omega + c_2_decay*c_1*theta + Delta_P*P(t)*sign(t)",
        "balearic_reference": {
            "c_1": -0.0295,
            "c_2": -4.52e-05,
            "Delta_P": 0.011,
        },
    }


def saved_parameters(sigma):
    files = {
        60: "ground_truth_params.json",
        15: "ground_truth_sigma15.json",
        0: "ground_truth_sigma0.json",
    }
    if sigma not in files:
        raise ValueError("Use --estimate for sigma values other than 0, 15 or 60.")
    return json.loads((REFERENCE / "synthetic" / files[sigma]).read_text())


def paper_parameters():
    """Use the published control coefficients and the saved forcing and noise scales."""
    params = saved_parameters(60)
    c_omega, c_theta = -9.07e-3, -1.52e-5
    # Model 2 multiplies the primary control coefficient by the decay rate.
    params.update(
        c_1=c_omega,
        c_2=c_theta,
        c_2_decay=c_theta / c_omega,
        model="1D-L-KM (Model 2)",
        equation="dtheta = omega dt, domega = (c_1*omega + c_2*theta + P0(t)) dt + epsilon dW",
    )
    return params


def simulate(params, noisy):
    return Euler_Maruyama_Model2(
        data=None,
        c_1=params["c_1"],
        c_2_decay=params["c_2_decay"],
        Delta_P=params["Delta_P"],
        epsilon=params["epsilon"] if noisy else 0,
        dispatch=params["dispatch"],
        delta_t=params["delta_t"],
        t_final=params["t_final"],
        seed=params["seed"],
    )


def plot_trace(omega_synth, theta_synth, P_driving, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(14, 10))

    # Plot 1: First 4 hours of omega
    n_4h = min(4 * 3600, len(omega_synth))
    t_hours = np.arange(n_4h) / 3600
    axes[0].plot(t_hours, omega_synth[:n_4h], linewidth=0.5)
    axes[0].set_xlabel("Time (hours)")
    axes[0].set_ylabel("omega (rad/s)")
    axes[0].set_title("Synthetic omega (noiseless) - First 4 hours")
    axes[0].grid(True, alpha=0.3)

    # Plot 2: A few 5-min chunks
    for chunk_idx in [0, 10, 50, 100]:
        start = chunk_idx * 300
        end = start + 300
        if end <= len(omega_synth):
            t_chunk = np.arange(300)
            axes[1].plot(t_chunk, omega_synth[start:end], label=f"Chunk {chunk_idx}", alpha=0.7)
    axes[1].set_xlabel("Time within chunk (seconds)")
    axes[1].set_ylabel("omega (rad/s)")
    axes[1].set_title("Sample 5-minute chunks")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Plot 3: Driving force P(t)*sign(t)*Delta_P
    n_24h = min(24 * 3600, len(P_driving))
    t_hours_24 = np.arange(n_24h) / 3600
    axes[2].plot(t_hours_24, P_driving[:n_24h], linewidth=0.5)
    axes[2].set_xlabel("Time (hours)")
    axes[2].set_ylabel("Driving force")
    axes[2].set_title("Power mismatch driving force - First 24 hours")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "synthetic_data_sanity_plots.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Sanity plots saved to: {plot_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples", type=int, default=T_FINAL, help="Seconds at 1 Hz (default 30 days)"
    )
    parameters = parser.add_mutually_exclusive_group()
    parameters.add_argument(
        "--sigma", type=int, default=60, help="Detrending width for parameter estimation"
    )
    parameters.add_argument(
        "--paper-coefficients",
        action="store_true",
        help="Use the published c_omega = -9.07e-3 and c_theta = -1.52e-5",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--estimate", action="store_true", help="Estimate parameters using the empirical recording"
    )
    parser.add_argument("--data-path", help="Input recording for --estimate")
    parser.add_argument("--output-dir", type=Path, default=SYNTHETIC)
    parser.add_argument(
        "--example-csv",
        action="store_true",
        help="Also write example.csv with synthetic measurements in the empirical input format",
    )
    parser.add_argument(
        "--plot", action="store_true", help="Save a diagnostic plot of the noiseless trace"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace a previous generation in this directory"
    )
    args = parser.parse_args()
    if args.samples < 300 or args.sigma < 0:
        parser.error("Use at least 300 samples and a nonnegative sigma.")
    if args.data_path and not args.estimate:
        parser.error("--data-path requires --estimate")
    if args.paper_coefficients and args.estimate:
        parser.error("Choose either --paper-coefficients or --estimate.")
    out = args.output_dir
    names = [
        "synthetic_without_wiener.npz",
        "synthetic_with_wiener.npz",
        "ground_truth_params.json",
    ]
    if args.example_csv:
        names.append("example.csv")
    if args.plot:
        names.append("synthetic_data_sanity_plots.png")
    if not args.overwrite and any((out / name).exists() for name in names):
        parser.error(f"Existing data in {out}. Choose a new --output-dir or pass --overwrite.")
    if args.estimate:
        params = estimate_parameters(args.data_path or empirical_path(), args.sigma, args.samples)
        source = "estimated"
    elif args.paper_coefficients:
        params = paper_parameters()
        source = "paper_coefficients"
    else:
        params = saved_parameters(args.sigma)
        source = "archived_parameters"
    params.update(
        t_final=args.samples,
        n_samples=args.samples,
        seed=args.seed,
        n_5min_chunks=args.samples // 300,
        detrend_sigma=args.sigma,
        source=source,
    )
    if args.example_csv:
        params["nominal_freq_hz"] = NOMINAL_HZ
    out.mkdir(parents=True, exist_ok=True)
    for noisy, name in enumerate(names[:2]):
        omega, theta, driving = simulate(params, noisy)
        np.savez(out / name, omega=omega, theta=theta)
        print(f"Saved {len(omega):,} samples to {out / name}")
        if not noisy and args.plot:
            plot_trace(omega, theta, driving, out)
        if noisy and args.example_csv:
            example = pd.DataFrame(
                {
                    "timestamp": pd.date_range("2024-01-01 09:00:00", periods=len(omega), freq="s"),
                    "freq": NOMINAL_HZ + omega / (2 * np.pi),
                }
            )
            example.to_csv(out / "example.csv", index=False)
            print(f"Saved synthetic input at {NOMINAL_HZ:g} Hz nominal to {out / 'example.csv'}")
    (out / names[2]).write_text(json.dumps(params, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
