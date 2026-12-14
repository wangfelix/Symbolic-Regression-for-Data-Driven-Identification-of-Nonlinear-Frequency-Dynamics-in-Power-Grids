"""Fit SVISE to one continuous segment of the noisy synthetic trace."""

import argparse
import copy
import datetime
import json
import logging
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from svise.sde_learning import SparsePolynomialIntegratorSDE, SparsePolynomialSDE

from experiments.paths import REFERENCE, output_path
from experiments.results import write_summary
from experiments.scoring import integrate
from experiments.svise.equations import unscale_equation
from experiments.svise.physical import coefficients as extract_coeffs_from_physical_eq
from experiments.synthetic.data import (
    load_trace,
    parameters_path,
    trace_path,
)

# Defaults of the original continuous fit

DEFAULTS = {
    "sigma": 0,
    "degree": 3,
    "tau": 0.01,
    "lr": 0.001,
    "measurement_noise": 1e-5,
    "n_reparam_samples": 15,
    "n_tau": 100,
    "model": "integrator",
    "n_samples": 2_592_000,
}

DT = 1.0  # Sampling interval (seconds)

# Training parameters
MAX_EPOCHS = 10000
PATIENCE = 300
LOG_INTERVAL = 50  # Log every N epochs

# Divergence threshold for forward simulation
OMEGA_DIVERGENCE_THRESHOLD = 0.4


# Logging setup

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


def sweep_settings(index):
    """Use the archived 60 sampled configurations, without resampling the grid."""
    import csv

    with (REFERENCE / "synthetic" / "svise_full_settings.csv").open() as stream:
        row = next(r for r in csv.DictReader(stream) if int(r["combo_index"]) == index)
    return {key: type(value)(row[key]) for key, value in DEFAULTS.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, help="Maximum number of samples")
    parser.add_argument("--sigma", type=float, help="Gaussian width in seconds (0 for raw)")
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument(
        "--combo-index", type=int, help="Replay archived tuning configuration 0–59 on 3600 samples"
    )
    parser.add_argument("--run-name", help="Group tuning results under one directory")
    parser.add_argument(
        "--time-scale", type=float, default=30.0, help="Time scale for non-sweep fits"
    )
    parser.add_argument(
        "--double", action="store_true", help="Use float64 for numerically sensitive fits"
    )
    parser.add_argument("--seed", type=int, help="Set NumPy and torch seeds for a new run")
    args = parser.parse_args()
    if args.combo_index is not None and not 0 <= args.combo_index < 60:
        parser.error("--combo-index must be between 0 and 59")
    if args.run_name and args.combo_index is None:
        parser.error("--run-name is for --combo-index runs")
    hp = DEFAULTS.copy() if args.combo_index is None else sweep_settings(args.combo_index)
    limit = hp.pop("n_samples")
    args.samples = limit if args.samples is None else args.samples
    args.sigma = hp["sigma"] if args.sigma is None else args.sigma
    hp["sigma"] = args.sigma
    if args.double:
        torch.set_default_dtype(torch.float64)
    # The installed cluster integrator fixed the final marginal model at 200
    # inducing locations even when the recorded grid requested fewer.
    effective_n_tau = (
        200 if args.combo_index is not None and hp["model"] == "integrator" else hp["n_tau"]
    )
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.samples < 2 or args.sigma < 0 or args.time_scale <= 0:
        parser.error("Use at least two samples and nonnegative smoothing.")
    start_time = time.time()
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    data_path = trace_path()

    # Load & prepare data
    omega_raw, theta_raw = (array[: args.samples] for array in load_trace(data_path))

    log.info(f"Applying Gaussian smoothing (sigma={args.sigma})...")
    t0 = time.time()
    if args.sigma > 0:
        omega = gaussian_filter1d(omega_raw, sigma=args.sigma)
        theta = np.cumsum(omega) * DT
    else:
        omega = omega_raw.copy()
        theta = theta_raw.copy()
    log.info(f"  Smoothing done in {time.time() - t0:.1f}s")

    # The archived hourly sweep used a time scale of 360 seconds. Its scaled
    # equations reproduce the saved physical coefficients with this value.
    t_scale = len(omega) / 10.0 if args.combo_index is not None else args.time_scale
    t_arr = np.arange(len(omega)) * DT
    X = np.stack([theta, omega], axis=1)

    log.info(f"  omega range: [{omega.min():.6f}, {omega.max():.6f}]")
    log.info(f"  theta range: [{theta.min():.6f}, {theta.max():.6f}]")
    log.info(f"  omega std:   {omega.std():.6e}")

    # Prepare tensors
    train_t = torch.tensor(t_arr, dtype=torch.get_default_dtype())
    train_x = torch.tensor(X, dtype=torch.get_default_dtype())

    # Global scaling
    mean_x = train_x.mean(dim=0)
    std_x = train_x.std(dim=0)
    std_x[std_x < 1e-6] = 1.0

    if hp["model"] == "integrator":
        mean_x[1] = 0.0
        std_x[0] = std_x[1] * t_scale

    train_x_scaled = (train_x - mean_x) / std_x
    train_t_scaled = train_t / t_scale
    t_span = (train_t_scaled[0].item(), train_t_scaled[-1].item())

    log.info(f"  Scaling: mean_x={mean_x.tolist()}, std_x={std_x.tolist()}")
    log.info(f"  t_scale={t_scale}, t_span={t_span}")

    # Build model
    log.info(f"\nBuilding SVISE model (type={hp['model']}, degree={hp['degree']})...")
    d = 2
    num_meas = 2
    G = torch.eye(d)
    measurement_noise = torch.tensor([hp["measurement_noise"], hp["measurement_noise"]])

    common_params = {
        "d": d,
        "t_span": t_span,
        "degree": hp["degree"],
        "n_reparam_samples": hp["n_reparam_samples"],
        "G": G,
        "num_meas": num_meas,
        "measurement_noise": measurement_noise,
        "tau": hp["tau"],
        "train_t": train_t_scaled,
        "train_x": train_x_scaled,
        "input_labels": ["theta", "omega"],
    }

    if hp["model"] == "sparse":
        model = SparsePolynomialSDE(**common_params, n_tau=effective_n_tau)
    elif hp["model"] == "integrator":
        model = SparsePolynomialIntegratorSDE(**common_params, n_tau=effective_n_tau)
    else:
        raise ValueError(f"Unknown model type: {hp['model']}")

    log.info(f"  Model parameters: {sum(p.numel() for p in model.parameters())}")

    # Training
    log.info(f"\nStarting training (max_epochs={args.epochs}, patience={PATIENCE})...")
    optimizer = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    best_loss = float("inf")
    epochs_without_improvement = 0
    nan_recoveries = 0
    max_nan_recoveries = 5
    current_lr = hp["lr"]
    stopped_epoch = 0

    best_checkpoint = {
        "model": copy.deepcopy(model.state_dict()),
        "epoch": -1,
        "loss": float("inf"),
    }

    for epoch in range(args.epochs):
        optimizer.zero_grad()
        loss = -model.elbo(train_t_scaled, train_x_scaled, beta=1.0, N=len(train_t))

        if torch.isnan(loss) or torch.isinf(loss):
            nan_recoveries += 1
            current_lr *= 0.5
            model.load_state_dict(copy.deepcopy(best_checkpoint["model"]))
            model.sde_prior.resample_weights()
            optimizer = torch.optim.Adam(model.parameters(), lr=current_lr)
            log.warning(
                f"  Epoch {epoch}: NaN/Inf loss → recovery {nan_recoveries}/{max_nan_recoveries}, lr={current_lr:.2e}"
            )
            if nan_recoveries >= max_nan_recoveries:
                stopped_epoch = epoch
                break
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        current_loss = loss.item()

        if current_loss < best_loss - 1e-4:
            best_loss = current_loss
            epochs_without_improvement = 0
            best_checkpoint = {
                "model": copy.deepcopy(model.state_dict()),
                "epoch": epoch,
                "loss": current_loss,
            }
        else:
            epochs_without_improvement += 1

        if epoch % LOG_INTERVAL == 0 or epoch == args.epochs - 1:
            elapsed = time.time() - start_time
            log.info(
                f"  Epoch {epoch:5d} | loss={current_loss:.4f} | best={best_loss:.4f} | "
                f"no_improve={epochs_without_improvement}/{PATIENCE} | "
                f"elapsed={elapsed / 60:.1f}min"
            )

        if epochs_without_improvement >= PATIENCE:
            stopped_epoch = epoch
            log.info(f"  Early stopping at epoch {epoch}")
            break

        stopped_epoch = epoch

    if best_checkpoint["epoch"] < 0:
        raise RuntimeError("Training produced no finite loss. Try --double or a smaller step size.")
    # Restore best checkpoint
    model.load_state_dict(copy.deepcopy(best_checkpoint["model"]))
    model.sde_prior.resample_weights()
    log.info(
        f"  Restored best checkpoint from epoch {best_checkpoint['epoch']} (loss={best_checkpoint['loss']:.4f})"
    )

    # Extract equations
    equations = []
    try:
        equation_strings = model.sde_prior.get_feature_names()
        equations = equation_strings
    except Exception as e:
        equations = [f"Error: {e}"] * d
        log.error(f"  Failed to extract equations: {e}")

    eq_theta_scaled = equations[0] if len(equations) > 0 else "N/A"
    eq_omega_scaled = equations[1] if len(equations) > 1 else "N/A"

    log.info(f"\n{'=' * 70}")
    log.info("SCALED EQUATIONS")
    log.info(f"{'=' * 70}")
    log.info(f"  d(theta)/dt = {eq_theta_scaled}")
    log.info(f"  d(omega)/dt = {eq_omega_scaled}")

    # Unscale to physical units
    mean_x_tuple = tuple(mean_x.tolist())
    std_x_tuple = tuple(std_x.tolist())

    eq_omega_phys = unscale_equation(
        eq_omega_scaled, mean_x_tuple, std_x_tuple, t_scale, feature_idx=1
    )

    log.info(f"\n{'=' * 70}")
    log.info("PHYSICAL EQUATION (unscaled)")
    log.info(f"{'=' * 70}")
    log.info(f"  d(omega)/dt = {eq_omega_phys}")

    # Extract coefficients
    coeff_names = [
        "Coeff_Const",
        "Coeff_Theta",
        "Coeff_Omega",
        "Coeff_Theta2",
        "Coeff_ThetaOmega",
        "Coeff_Omega2",
        "Coeff_Theta3",
        "Coeff_Theta2Omega",
        "Coeff_ThetaOmega2",
        "Coeff_Omega3",
    ]

    coeffs = extract_coeffs_from_physical_eq(eq_omega_phys)
    coeff_dict = {}
    log.info(f"\n{'=' * 70}")
    log.info("OMEGA EQUATION COEFFICIENTS")
    log.info(f"{'=' * 70}")
    if coeffs:
        for i, name in enumerate(coeff_names):
            val = coeffs[i] if i < len(coeffs) else 0.0
            coeff_dict[name] = val
            log.info(f"  {name:<25} = {val:+.10e}")
    else:
        log.warning("  Could not extract coefficients from physical equation")

    # Ground truth comparison
    gt_path = parameters_path()
    gt_comparison = {}
    if os.path.exists(gt_path) and coeff_dict:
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
        log.info(f"  {'Coefficient':<25} {'SVISE':>15} {'Ground Truth':>15} {'Rel. Error':>12}")
        log.info(f"  {'-' * 67}")

        for col, (label, gt_val) in gt_map.items():
            if col in coeff_dict:
                rec = coeff_dict[col]
                if gt_val != 0 and not np.isnan(gt_val):
                    rel_err = abs(rec - gt_val) / abs(gt_val) * 100
                    rel_str = f"{rel_err:.2f}%"
                else:
                    rel_err = None
                    rel_str = "N/A"
                log.info(f"  {label:<25} {rec:>+15.8e} {gt_val:>+15.8e} {rel_str:>12}")
                gt_comparison[col] = {
                    "recovered": rec,
                    "ground_truth": gt_val,
                    "rel_error_pct": rel_err,
                    "label": label,
                }

        # Nonlinear terms
        for name in coeff_names:
            if name not in gt_map and coeff_dict.get(name, 0) != 0:
                rec = coeff_dict[name]
                log.info(f"  {name:<25} {rec:>+15.8e} {0.0:>+15.8e} {abs(rec):.4e}")
                gt_comparison[name] = {
                    "svise_value": rec,
                    "ground_truth": 0.0,
                    "label": name,
                }

    # GP State estimation RMSE
    log.info(f"\n{'=' * 70}")
    log.info("STATE ESTIMATION (GP)")
    log.info(f"{'=' * 70}")
    with torch.no_grad():
        x_pred_scaled = model.marginal_sde.mean(train_t_scaled)
        x_pred = x_pred_scaled * std_x + mean_x

        mse_theta = ((x_pred[:, 0] - train_x[:, 0]) ** 2).mean()
        mse_omega = ((x_pred[:, 1] - train_x[:, 1]) ** 2).mean()

        rmse_theta = torch.sqrt(mse_theta).item()
        rmse_omega = torch.sqrt(mse_omega).item()

    log.info(f"  GP RMSE omega: {rmse_omega:.6e}")
    log.info(f"  GP RMSE theta: {rmse_theta:.6e}")

    # Forward simulation from physical coefficients
    log.info(f"\n{'=' * 70}")
    log.info("FORWARD SIMULATION")
    log.info(f"{'=' * 70}")

    sim_result = {"gp_rmse_omega": rmse_omega, "gp_rmse_theta": rmse_theta}

    if coeffs:
        log.info(f"Simulating from recovered coefficients (n={len(t_arr)} steps)...")
        t0_sim = time.time()

        c = list(coeffs) + [0.0] * (10 - len(coeffs))

        def rhs(y, t_):
            th, om = y
            dw = (
                c[0]
                + c[1] * th
                + c[2] * om
                + c[3] * th**2
                + c[4] * th * om
                + c[5] * om**2
                + c[6] * th**3
                + c[7] * th**2 * om
                + c[8] * th * om**2
                + c[9] * om**3
            )
            return [om, dw if math.isfinite(dw) else 0.0]

        try:
            sol = integrate(rhs, [theta[0], omega[0]], t_arr, mxstep=5000)
            sim_time = time.time() - t0_sim
            log.info(f"  Simulation done in {sim_time:.1f}s")

            if np.any(np.isnan(sol)) or np.any(np.isinf(sol)):
                log.warning("  Simulation contains NaN/Inf!")
                sim_result["status"] = "diverged_nan"
            else:
                max_abs_omega_sim = float(np.max(np.abs(sol[:, 1])))
                log.info(f"  max |omega_sim| = {max_abs_omega_sim:.6f}")

                if max_abs_omega_sim > OMEGA_DIVERGENCE_THRESHOLD:
                    log.warning(f"  DIVERGED: max |omega_sim| = {max_abs_omega_sim:.6f}")
                    sim_result["status"] = "diverged"
                else:
                    sim_result["status"] = "stable"

                rmse_sim_omega = float(np.sqrt(np.mean((sol[:, 1] - omega) ** 2)))
                rmse_sim_theta = float(np.sqrt(np.mean((sol[:, 0] - theta) ** 2)))

                log.info(f"  Forward-Sim RMSE omega: {rmse_sim_omega:.6e}")
                log.info(f"  Forward-Sim RMSE theta: {rmse_sim_theta:.6e}")

                sim_result["sim_rmse_omega"] = rmse_sim_omega
                sim_result["sim_rmse_theta"] = rmse_sim_theta
                sim_result["max_abs_omega_sim"] = max_abs_omega_sim
        except Exception as e:
            log.error(f"  Simulation failed: {e}")
            sim_result["status"] = "failed"
            sim_result["error"] = str(e)
    else:
        log.warning("  Skipping simulation — no coefficients extracted")
        sim_result["status"] = "no_coefficients"

    # Save results
    if args.combo_index is not None:
        results_dir = output_path(
            "synthetic", "svise", "tuning_full", args.run_name or f"run_{timestamp}"
        )
    else:
        results_dir = output_path("synthetic", "svise", "full")
    os.makedirs(results_dir, exist_ok=True)

    elapsed = time.time() - start_time

    summary = {
        "config": {
            "sigma": args.sigma,
            "degree": hp["degree"],
            "tau": hp["tau"],
            "lr": hp["lr"],
            "measurement_noise": hp["measurement_noise"],
            "n_reparam_samples": hp["n_reparam_samples"],
            "n_tau": hp["n_tau"],
            "model_type": hp["model"],
            "n_samples": len(omega_raw),
            "n_days": len(omega_raw) / 86400,
            "dt": DT,
            "t_scale": t_scale,
            "max_epochs": args.epochs,
            "patience": PATIENCE,
            "omega_divergence_threshold": OMEGA_DIVERGENCE_THRESHOLD,
            "dataset": "synthetic_with_wiener",
        },
        "training": {
            "final_loss": best_checkpoint["loss"],
            "best_epoch": best_checkpoint["epoch"],
            "stopped_epoch": stopped_epoch,
            "nan_recoveries": nan_recoveries,
        },
        "equations": {
            "scaled_theta": eq_theta_scaled,
            "scaled_omega": eq_omega_scaled,
            "physical_omega": eq_omega_phys,
        },
        "coefficients": coeff_dict,
        "forward_simulation": sim_result,
        "ground_truth_comparison": gt_comparison,
        "elapsed_seconds": elapsed,
        "timestamp": timestamp,
    }

    sigma_tag = f"sigma{args.sigma}"
    summary_path = os.path.join(results_dir, f"summary_{sigma_tag}_{timestamp}.json")
    summary["config"].update(
        seed=args.seed, effective_n_tau=effective_n_tau, dtype=str(torch.get_default_dtype())
    )
    if args.combo_index is not None:
        summary_path = os.path.join(results_dir, f"combo_{args.combo_index:03d}.json")
        summary.update(
            combo_index=args.combo_index,
            hyperparams=hp,
            n_samples=len(omega_raw),
            sim_status=sim_result["status"],
            **sim_result,
        )
    with open(summary_path, "w") as f:
        write_summary(summary, f, indent=4)

    log.info(f"\n{'=' * 70}")
    log.info(f"DONE — elapsed {elapsed:.1f}s ({elapsed / 60:.1f} min)")
    log.info(f"{'=' * 70}")
    log.info(f"Summary: {summary_path}")
    if not coeff_dict:
        raise SystemExit("Training finished without a usable equation. See the saved summary.")


if __name__ == "__main__":
    main()
