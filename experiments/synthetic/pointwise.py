"""Reproduce the sample-wise baseline by pairing traces from their first sample."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from experiments.empirical.data import NOMINAL_HZ, angular_velocity, load_data
from experiments.paths import OUTPUT, SYNTHETIC
from experiments.synthetic.data import load_trace
from experiments.synthetic.model import data_cleaning


def read_omega(directory, name):
    """Prefer the original full-length NPY when explicitly supplied, else the paired NPZ."""
    npy = directory / f"{name}.npy"
    if npy.is_file():
        return np.load(npy, mmap_mode="r", allow_pickle=False)
    return load_trace(directory / f"{name}.npz")[0]


def compute_pointwise_error(sim, real):
    """Use the shorter prefix as in the study, after smoothing each complete input."""
    n = min(len(sim), len(real))
    if n == 0:
        raise ValueError("Both inputs must contain measurements.")
    err = np.abs(sim[:n] - real[:n])
    if not np.all(np.isfinite(err)):
        raise ValueError("Both series must be finite.")
    return dict(
        rmse=float(np.sqrt(np.mean(err**2))),
        median_absolute_error_medae=float(np.median(err)),
        mean_absolute_error_mae=float(np.mean(err)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data")
    parser.add_argument("--trace-dir", type=Path, default=SYNTHETIC)
    parser.add_argument(
        "--output", type=Path, default=OUTPUT / "synthetic" / "pointwise_baseline.json"
    )
    args = parser.parse_args()
    freq = load_data(args.data)["freq"].dropna()
    real = angular_velocity(
        data_cleaning(freq, freq_limits=(NOMINAL_HZ - 1, NOMINAL_HZ + 1)).dropna()
    )
    quiet = read_omega(args.trace_dir, "synthetic_without_wiener")
    noisy = read_omega(args.trace_dir, "synthetic_with_wiener")
    sizes = dict(empirical=len(real), noiseless=len(quiet), noisy=len(noisy))
    print(f"Input lengths {sizes}. Each comparison uses the common prefix.")
    smoothed = gaussian_filter1d(real, sigma=15)
    comparisons = {
        "Dataset_A1_Noiseless_vs_RawReal": compute_pointwise_error(quiet, real),
        "Dataset_A2_Noiseless_vs_SmoothedReal": compute_pointwise_error(quiet, smoothed),
        "Dataset_B1_Noisy_vs_RawReal": compute_pointwise_error(noisy, real),
        "Dataset_B2_NoisySmoothed_vs_SmoothedReal": compute_pointwise_error(
            gaussian_filter1d(noisy, sigma=15), smoothed
        ),
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    results = dict(samples=sizes, sigma=15, comparisons=comparisons)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
