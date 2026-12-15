"""Fit SINDy to one continuous synthetic segment and compare its drift coefficients."""

import argparse
import datetime
import json
import logging
import os
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d

from experiments.paths import output_path
from experiments.results import write_summary
from experiments.sindy.model import coefficient_names, fit, simulate
from experiments.synthetic.data import (
    load_trace,
    parameters_path,
    trace_path,
)

# Defaults for training on a continuous segment

SIGMA = 60  # Gaussian smoothing sigma (seconds)
DEGREE = 1  # Polynomial library degree
STLSQ_THRESHOLD = 1e-6  # Sparsity threshold for STLSQ

DT = 1.0  # Sampling interval (seconds)
N_SAMPLES = 86_400  # 24 hours (1 day * 86400 s)


# Logging setup

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


# Main


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=N_SAMPLES, help="Maximum number of samples")
    parser.add_argument(
        "--noiseless", action="store_true", help="Use the trajectory without Wiener noise"
    )
    parser.add_argument(
        "--sigma", type=float, default=SIGMA, help="Gaussian width in seconds (0 for raw)"
    )
    args = parser.parse_args()
    if args.samples < 2 or args.sigma < 0:
        parser.error("Use at least two samples and nonnegative smoothing.")
    start_time = time.time()
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    data_path = trace_path(noisy=not args.noiseless)

    # Load data
    omega_raw, theta_raw = (array[: args.samples] for array in load_trace(data_path))

    # Smooth
    log.info(f"Applying Gaussian smoothing (sigma={args.sigma})...")
    t0 = time.time()
    if args.sigma > 0:
        omega = gaussian_filter1d(omega_raw, sigma=args.sigma)
        theta = np.cumsum(omega) * DT
    else:
        omega = omega_raw.copy()
        theta = theta_raw.copy()
    log.info(f"  Smoothing done in {time.time() - t0:.1f}s")

    t_arr = np.arange(len(omega)) * DT
    X = np.stack([theta, omega], axis=1)

    log.info(f"  omega range: [{omega.min():.6f}, {omega.max():.6f}]")
    log.info(f"  theta range: [{theta.min():.6f}, {theta.max():.6f}]")
    log.info(f"  omega std:   {omega.std():.6e}")

    # Fit SINDy
    log.info(f"Fitting SINDy (degree={DEGREE}, threshold={STLSQ_THRESHOLD})...")
    t0 = time.time()

    model = fit(X, DEGREE, STLSQ_THRESHOLD, dt=DT)
    fit_time = time.time() - t0
    log.info(f"  SINDy training completed in {fit_time:.1f}s")

    # Extract equations
    # Three decimal places would hide the secondary control coefficient.
    eqs = model.equations(precision=10)
    eq_theta = eqs[0] if len(eqs) > 0 else "N/A"
    eq_omega = eqs[1] if len(eqs) > 1 else "N/A"

    log.info(f"\n{'=' * 70}")
    log.info("RECOVERED EQUATIONS")
    log.info(f"{'=' * 70}")
    log.info(f"  d(theta)/dt = {eq_theta}")
    log.info(f"  d(omega)/dt = {eq_omega}")

    # Extract coefficients
    coeffs_matrix = model.coefficients()
    omega_coeffs = coeffs_matrix[1, :].tolist() if coeffs_matrix.shape[0] > 1 else []

    # Map to named coefficients
    coeff_names = coefficient_names(DEGREE)
    coeff_dict = {}
    log.info(f"\n{'=' * 70}")
    log.info("OMEGA EQUATION COEFFICIENTS")
    log.info(f"{'=' * 70}")
    for i, name in enumerate(coeff_names):
        val = omega_coeffs[i] if i < len(omega_coeffs) else 0.0
        coeff_dict[name] = val
        log.info(f"  {name:<25} = {val:+.10e}")

    # Ground truth comparison
    gt_path = parameters_path()
    gt_comparison = {}
    if os.path.exists(gt_path):
        with open(gt_path, "r") as f:
            gt = json.load(f)

        gt_c1 = gt.get("c_1", float("nan"))
        gt_c2 = gt.get("c_2", float("nan"))
        gt_dp = gt.get("Delta_P", float("nan"))

        gt_map = {
            "Coeff_Omega": ("c_1 (damping)", gt_c1),
            "Coeff_Theta": ("c_2 (coupling)", gt_c2),
            "Coeff_Const": ("Delta_P (forcing)", gt_dp),
        }

        log.info(f"\n{'=' * 70}")
        log.info("GROUND TRUTH COMPARISON")
        log.info(f"{'=' * 70}")
        log.info(f"  {'Coefficient':<25} {'SINDy':>15} {'Ground Truth':>15} {'Rel. Error':>12}")
        log.info(f"  {'-' * 67}")

        for col, (label, gt_val) in gt_map.items():
            if col in coeff_dict:
                rec = coeff_dict[col]
                if gt_val != 0 and not np.isnan(gt_val):
                    rel_err = abs(rec - gt_val) / abs(gt_val) * 100
                    rel_str = f"{rel_err:.2f}%"
                else:
                    rel_str = "N/A"
                log.info(f"  {label:<25} {rec:>+15.8e} {gt_val:>+15.8e} {rel_str:>12}")
                gt_comparison[col] = {
                    "sindy_value": rec,
                    "ground_truth": gt_val,
                    "label": label,
                }

        # Nonlinear terms (should be ~0)
        for name in coeff_names:
            if name not in gt_map and coeff_dict.get(name, 0) != 0:
                rec = coeff_dict[name]
                log.info(f"  {name:<25} {rec:>+15.8e} {0.0:>+15.8e} {abs(rec):.4e}")
                gt_comparison[name] = {
                    "sindy_value": rec,
                    "ground_truth": 0.0,
                    "label": name,
                }

    # Forward simulation
    log.info(f"\n{'=' * 70}")
    log.info("FORWARD SIMULATION")
    log.info(f"{'=' * 70}")
    log.info(f"Simulating from recovered equation (n={len(t_arr)} steps)...")
    t0 = time.time()

    sim_result = {}
    try:
        sim = simulate(model, X[0], t_arr)
        sim_time = time.time() - t0
        log.info(f"  Simulation done in {sim_time:.1f}s")

        if np.any(np.isnan(sim)) or np.any(np.isinf(sim)):
            log.warning("  Simulation contains NaN/Inf!")
            sim_result["status"] = "diverged_nan"
        else:
            max_abs_omega_sim = float(np.max(np.abs(sim[:, 1])))
            log.info(f"  max |omega_sim| = {max_abs_omega_sim:.6f}")

            if max_abs_omega_sim > 0.4:
                log.warning(
                    f"  NOTE: max |omega_sim| = {max_abs_omega_sim:.6f} > 0.4 (would be filtered in chunk analysis)"
                )
                sim_result["status"] = "diverged"
            else:
                sim_result["status"] = "stable"

            rmse_omega = float(np.sqrt(np.mean((sim[:, 1] - X[:, 1]) ** 2)))
            rmse_theta = float(np.sqrt(np.mean((sim[:, 0] - X[:, 0]) ** 2)))

            log.info(f"  RMSE omega: {rmse_omega:.6e}")
            log.info(f"  RMSE theta: {rmse_theta:.6e}")

            sim_result["rmse_omega"] = rmse_omega
            sim_result["rmse_theta"] = rmse_theta
            sim_result["max_abs_omega_sim"] = max_abs_omega_sim
    except Exception as e:
        log.error(f"  Simulation failed: {e}")
        sim_result["status"] = "failed"
        sim_result["error"] = str(e)

    # Save results
    results_dir = output_path("synthetic", "sindy", "full")
    os.makedirs(results_dir, exist_ok=True)

    elapsed = time.time() - start_time

    summary = {
        "config": {
            "sigma": args.sigma,
            "degree": DEGREE,
            "stlsq_threshold": STLSQ_THRESHOLD,
            "n_samples": len(omega),
            "n_days": len(omega) / 86400,
            "dt": DT,
            "dataset": "synthetic_without_wiener" if args.noiseless else "synthetic_with_wiener",
        },
        "equations": {
            "d_theta_dt": eq_theta,
            "d_omega_dt": eq_omega,
        },
        "coefficients": coeff_dict,
        "forward_simulation": sim_result,
        "ground_truth_comparison": gt_comparison,
        "elapsed_seconds": elapsed,
        "timestamp": timestamp,
    }

    prefix = "summary_noiseless" if args.noiseless else "summary"
    summary_path = os.path.join(results_dir, f"{prefix}_{timestamp}.json")
    with open(summary_path, "w") as f:
        write_summary(summary, f, indent=4)

    log.info(f"\n{'=' * 70}")
    log.info(f"DONE — elapsed {elapsed:.1f}s ({elapsed / 60:.1f} min)")
    log.info(f"{'=' * 70}")
    log.info(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
