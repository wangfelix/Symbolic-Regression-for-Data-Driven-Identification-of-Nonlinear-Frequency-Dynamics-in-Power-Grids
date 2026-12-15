"""Replay the reported SVISE equation on the first hour of the long noisy simulation."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.paths import OUTPUT, REFERENCE
from experiments.svise.equations import unscale_equation
from experiments.svise.physical import coefficients
from experiments.svise.synthetic.aggregate import OMEGA_DIVERGENCE_THRESHOLD, simulate_chunk
from experiments.synthetic.data import load_trace


def replay(omega, theta, record):
    """Convert the identified equation to physical units and simulate it."""
    if len(omega) != record["n_samples"] or omega.shape != theta.shape:
        raise ValueError("Use the same number of samples as in the identification run.")
    scale = len(omega) / 10.0
    std_omega = omega.std(ddof=1)
    equation = unscale_equation(
        record["equations"]["scaled_omega"],
        (theta.mean(), 0.0),
        (std_omega * scale, std_omega),
        scale,
    )
    recovered = coefficients(equation)
    if recovered is None or recovered != coefficients(record["equations"]["physical_omega"]):
        raise ValueError("Recovered coefficients differ from the archived physical equation.")
    t = np.arange(len(omega), dtype=float)
    _, prediction = simulate_chunk(t, theta[0], omega[0], recovered)
    rmse = float(np.sqrt(np.mean((prediction - omega) ** 2)))
    peak = float(np.max(np.abs(prediction)))
    status = "diverged" if peak > OMEGA_DIVERGENCE_THRESHOLD else "stable"
    if (
        not np.allclose(
            [rmse, peak], [record["sim_rmse_omega"], record["max_abs_omega_sim"]], rtol=0, atol=1e-8
        )
        or status != record["sim_status"]
    ):
        raise ValueError("Forward simulation differs from the archived trajectory statistics.")
    return dict(
        c_omega=recovered[2],
        c_theta=recovered[1],
        sim_rmse_omega=rmse,
        max_abs_omega_sim=peak,
        sim_status=status,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT / "synthetic" / "paper_hour",
        help="Directory for a reusable copy of the one-hour NPZ",
    )
    args = parser.parse_args()
    directory = REFERENCE / "synthetic"
    record = json.loads((directory / "svise_combo_023.json").read_text())
    omega, theta = np.loadtxt(directory / "noisy_hour.csv", delimiter=",", skiprows=1, unpack=True)
    scores = replay(omega, theta, record)
    print(json.dumps(scores, indent=2, allow_nan=False))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "synthetic_with_wiener.npz"
    if path.exists():
        previous = load_trace(path)
        if not (np.array_equal(previous[0], omega) and np.array_equal(previous[1], theta)):
            parser.error(f"Refusing to overwrite {path}. Select another --output-dir.")
    else:
        with path.open("xb") as stream:
            np.savez(stream, omega=omega, theta=theta)
    print(f"Verified the identified SVISE equation. One-hour input available at {path}")


if __name__ == "__main__":
    main()
