"""
SVISE Final Evaluation: All Valid 5-Minute Chunks

Trains the SVISE model with the best hyperparameters (from tuning) on a range
of valid 5-min chunks. Designed to run as part of a SLURM array job.

Usage:
    # Process chunks 0-999:
    python -m experiments.svise.empirical.run --start-chunk 0 --end-chunk 999

    # Process all chunks (single node, very slow):
    python -m experiments.svise.empirical.run
"""

import argparse
import copy
import csv
import datetime
import json
import os
from functools import partial
from multiprocessing import get_context

import numpy as np
import torch
from svise.sde_learning import SparsePolynomialIntegratorSDE, SparsePolynomialSDE

from experiments.empirical.data import get_all_valid_chunks, load_data, prepare_data
from experiments.paths import output_path
from experiments.randomness import add_window_seed, seed_svise
from experiments.results import write_summary
from experiments.svise.equations import simulate_ode_rmse, unscale_equation

# Empirical model settings (paper configuration and two earlier runs)

PAPER = {
    "model": "integrator",
    "sigma": 0,
    "degree": 3,
    "tau": 0.01,
    "lr": 0.001,
    "n_tau": 100,
    "measurement_noise": 0.00001,
    "n_reparam_samples": 15,
}

PRESETS = {
    "combo5": PAPER,
    "combo38": dict(PAPER, degree=2, tau=1e-5, lr=0.1, n_tau=50, measurement_noise=0.001),
    "legacy": dict(PAPER, tau=0.5, n_tau=200, measurement_noise=0.0001),
}

# Early stopping config (same as tuning)
MAX_EPOCHS = 10000
PATIENCE = 300


def train_single_chunk(chunk_df, hp=PAPER, max_epochs=MAX_EPOCHS):
    """Train one SVISE model on one chunk.

    Returns dict with: rmse_omega, rmse_theta, rmse_total, final_loss, equations, stopped_epoch
    """
    DT = 1.0

    try:
        t_np, X_np, _ = prepare_data(chunk_df, dt=DT, sigma=hp["sigma"])

        # Convert to Torch Tensors
        train_t = torch.tensor(t_np, dtype=torch.float32)
        train_x = torch.tensor(X_np, dtype=torch.float32)

        # Global Scaling
        mean_x = train_x.mean(dim=0)
        std_x = train_x.std(dim=0)
        std_x[std_x < 1e-6] = 1.0

        t_scale = 30.0

        if hp["model"] == "integrator":
            mean_x[1] = 0.0
            std_x[0] = std_x[1] * t_scale

        train_x_scaled = (train_x - mean_x) / std_x

        # Model Setup
        d = 2
        num_meas = 2
        G = torch.eye(d)
        measurement_noise = torch.tensor([hp["measurement_noise"], hp["measurement_noise"]])

        train_t_scaled = train_t / t_scale
        t_span = (train_t_scaled[0], train_t_scaled[-1])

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
            model = SparsePolynomialSDE(**common_params, n_tau=hp["n_tau"])
        elif hp["model"] == "integrator":
            model = SparsePolynomialIntegratorSDE(**common_params, n_tau=hp["n_tau"])
        else:
            raise ValueError(f"Unknown model type: {hp['model']}")

        # Training with early stopping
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

        for epoch in range(max_epochs):
            optimizer.zero_grad()

            loss = -model.elbo(train_t_scaled, train_x_scaled, beta=1.0, N=len(train_t))

            if torch.isnan(loss) or torch.isinf(loss):
                nan_recoveries += 1
                current_lr *= 0.5
                model.load_state_dict(copy.deepcopy(best_checkpoint["model"]))
                model.sde_prior.resample_weights()
                optimizer = torch.optim.Adam(model.parameters(), lr=current_lr)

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

            if epochs_without_improvement >= PATIENCE:
                stopped_epoch = epoch
                break

            stopped_epoch = epoch

        # Restore best checkpoint
        model.load_state_dict(copy.deepcopy(best_checkpoint["model"]))
        model.sde_prior.resample_weights()

        # Extract equations
        equations = []
        try:
            equation_strings = model.sde_prior.get_feature_names()
            equations = equation_strings
        except Exception as e:
            equations = [f"Error: {e}"] * d

        # Extract diffusion (process noise diagonal)
        diffusion_theta_phys = np.nan
        diffusion_omega_phys = np.nan
        try:
            with torch.no_grad():
                pn = model.diffusion_prior.process_noise
                if pn.dim() == 3:
                    pn = pn.mean(0)  # average over reparam samples
                q_diag_scaled = pn.diag().cpu().numpy()
                std_x_np = std_x.numpy() if isinstance(std_x, torch.Tensor) else np.array(std_x)
                q_diag_phys = q_diag_scaled * (std_x_np**2) / t_scale
                diffusion_theta_phys = float(q_diag_phys[0])
                diffusion_omega_phys = float(q_diag_phys[1])
        except Exception as e:
            print(f"    Diffusion extraction failed: {e}")

        # Calculate RMSE
        with torch.no_grad():
            x_pred_scaled = model.marginal_sde.mean(train_t_scaled)
            x_pred = x_pred_scaled * std_x + mean_x

            mse_theta = ((x_pred[:, 0] - train_x[:, 0]) ** 2).mean()
            mse_omega = ((x_pred[:, 1] - train_x[:, 1]) ** 2).mean()

            rmse_theta = torch.sqrt(mse_theta).item()
            rmse_omega = torch.sqrt(mse_omega).item()
            rmse_total = torch.sqrt((mse_theta + mse_omega) / 2).item()

        return {
            "rmse_omega": rmse_omega,
            "rmse_theta": rmse_theta,
            "rmse_total": rmse_total,
            "final_loss": best_checkpoint["loss"],
            "stopped_epoch": stopped_epoch,
            "nan_recoveries": nan_recoveries,
            "equations": equations,
            "scaling_params": {
                "mean_x": mean_x.tolist() if isinstance(mean_x, torch.Tensor) else mean_x,
                "std_x": std_x.tolist() if isinstance(std_x, torch.Tensor) else std_x,
                "t_scale": float(t_scale),
            },
            "train_x": train_x.numpy() if hasattr(train_x, "numpy") else train_x,
            "diffusion_theta_phys": diffusion_theta_phys,
            "diffusion_omega_phys": diffusion_omega_phys,
        }

    except Exception as e:
        print(f"    Chunk training failed: {e}")
        return {
            "rmse_omega": float("nan"),
            "rmse_theta": float("nan"),
            "rmse_total": float("nan"),
            "final_loss": float("nan"),
            "stopped_epoch": -1,
            "nan_recoveries": -1,
            "equations": [f"FAILED: {e}"],
            "scaling_params": None,
            "diffusion_theta_phys": float("nan"),
            "diffusion_omega_phys": float("nan"),
        }


# Main


def train_indexed(item, hp, epochs, seed):
    index, frame = item
    seed_svise(seed, index)
    return train_single_chunk(frame, hp=hp, max_epochs=epochs)


def train_chunks(frames, hp, epochs, workers, seed):
    """Stream ordered results so the parent writes the same CSV for local and Slurm jobs."""
    fit = partial(train_indexed, hp=hp, epochs=epochs, seed=seed)
    if workers == 1:
        yield from map(fit, frames)
        return
    with get_context("spawn").Pool(workers) as pool:
        yield from pool.imap(fit, frames)


def main():
    parser = argparse.ArgumentParser(description="SVISE final evaluation on all valid 5-min chunks")
    parser.add_argument(
        "--start-chunk", type=int, default=0, help="Start chunk index (inclusive, 0-indexed)"
    )
    parser.add_argument(
        "--end-chunk",
        type=int,
        default=-1,
        help="End chunk index (inclusive, 0-indexed). -1 = last chunk.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Custom name for the run folder to aggregate array results",
    )
    parser.add_argument(
        "--preset", choices=PRESETS, default="combo5", help="combo5 is the paper configuration"
    )
    parser.add_argument(
        "--epochs", type=int, default=MAX_EPOCHS, help="Override the training cap for a smoke test"
    )
    parser.add_argument("--workers", type=int, default=1, help="Number of local chunk workers")
    add_window_seed(parser)
    args = parser.parse_args()
    hp = PRESETS[args.preset]
    if min(args.epochs, args.workers) < 1:
        parser.error("Epochs and workers must be positive.")

    start_time = datetime.datetime.now()
    timestamp = start_time.strftime("%Y%m%d_%H%M%S")

    # Load data
    data = load_data()
    all_chunks = get_all_valid_chunks(data)
    total_chunks = len(all_chunks)

    # Determine chunk range
    start = args.start_chunk
    end = args.end_chunk if args.end_chunk >= 0 else total_chunks - 1
    end = min(end, total_chunks - 1)

    if start < 0 or start > end or start >= total_chunks:
        parser.error(f"Invalid chunk range [{start}, {end}]. Total chunks: {total_chunks}")

    n_chunks = end - start + 1

    print(f"\n{'=' * 60}")
    print("SVISE FINAL EVALUATION — ALL CHUNKS")
    print(f"{'=' * 60}")
    print(f"Hyperparameters: {json.dumps(hp, indent=2)}")
    print(f"Total valid chunks in dataset: {total_chunks}")
    print(f"Processing chunk range: [{start}, {end}] ({n_chunks} chunks)")
    print(f"Early stopping: patience={PATIENCE}, max_epochs={args.epochs}")
    print(f"{'=' * 60}\n")

    # Output directory
    results_base = output_path("empirical", "svise")
    if args.run_name:
        results_dir = os.path.join(results_base, args.run_name)
    else:
        results_dir = os.path.join(results_base, f"run_{timestamp}")

    os.makedirs(results_dir, exist_ok=True)

    # Per-chunk CSV (append-safe for resumability)
    csv_filename = f"chunks_{start:05d}_to_{end:05d}_{timestamp}.csv"
    csv_path = os.path.join(results_dir, csv_filename)

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Chunk_Index",
                "Chunk_Start_Time",
                "Orig_RMSE_Omega",
                "Orig_RMSE_Theta",
                "Orig_RMSE_Total",
                "Sim_RMSE_Omega",
                "Sim_RMSE_Theta",
                "Sim_RMSE_Total",
                "Final_Loss",
                "Stopped_Epoch",
                "NaN_Recoveries",
                "Eq_Theta",
                "Eq_Omega",
                "Eq_Omega_Physical",
                "Diffusion_Theta",
                "Diffusion_Omega",
            ]
        )

    # Process chunks
    orig_rmse_omega_list = []
    sim_rmse_omega_list = []
    loss_list = []

    frames = ((i, all_chunks[i][1]) for i in range(start, end + 1))
    results = train_chunks(frames, hp, args.epochs, args.workers, args.seed)
    for i, result in enumerate(results, start):
        chunk_start_time = all_chunks[i][0]
        progress = i - start + 1

        print(f"\n--- Chunk {i} ({progress}/{n_chunks}) | Start: {chunk_start_time} ---")

        eq_theta = result["equations"][0] if len(result["equations"]) > 0 else "N/A"
        eq_omega = result["equations"][1] if len(result["equations"]) > 1 else "N/A"

        eq_omega_phys = "N/A"
        sim_om, sim_th, sim_tot = np.nan, np.nan, np.nan

        if result.get("scaling_params") is not None and "train_x" in result:
            m_x = tuple(result["scaling_params"]["mean_x"])
            s_x = tuple(result["scaling_params"]["std_x"])
            ts = result["scaling_params"]["t_scale"]

            eq_omega_phys = unscale_equation(eq_omega, m_x, s_x, ts, feature_idx=1)

            sim_om, sim_th, sim_tot = simulate_ode_rmse(
                eq_omega, result["train_x"], np.array(m_x), np.array(s_x), ts
            )

        # Collect stats
        orig_rmse_omega_list.append(result["rmse_omega"])
        sim_rmse_omega_list.append(sim_om)
        loss_list.append(result["final_loss"])

        print(f"    RMSE omega (GP): {result['rmse_omega']:.6f} | RMSE omega (Sim): {sim_om:.6f}")
        print(f"    Loss: {result['final_loss']:.4f} | Epoch: {result['stopped_epoch']}")
        diff_theta = result.get("diffusion_theta_phys", np.nan)
        diff_omega = result.get("diffusion_omega_phys", np.nan)

        print(f"    Eq omega: {eq_omega}")
        print(f"    Eq omega Phys: {eq_omega_phys}")
        print(f"    Diffusion: theta={diff_theta:.6e}, omega={diff_omega:.6e}")

        # Append to CSV immediately (crash-safe)
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    i,
                    str(chunk_start_time),
                    f"{result['rmse_omega']:.6f}" if not np.isnan(result["rmse_omega"]) else "nan",
                    f"{result['rmse_theta']:.6f}" if not np.isnan(result["rmse_theta"]) else "nan",
                    f"{result['rmse_total']:.6f}" if not np.isnan(result["rmse_total"]) else "nan",
                    f"{sim_om:.6f}" if not np.isnan(sim_om) else "nan",
                    f"{sim_th:.6f}" if not np.isnan(sim_th) else "nan",
                    f"{sim_tot:.6f}" if not np.isnan(sim_tot) else "nan",
                    f"{result['final_loss']:.4f}" if not np.isnan(result["final_loss"]) else "nan",
                    result["stopped_epoch"],
                    result["nan_recoveries"],
                    eq_theta,
                    eq_omega,
                    eq_omega_phys,
                    f"{diff_theta:.6e}" if not np.isnan(diff_theta) else "nan",
                    f"{diff_omega:.6e}" if not np.isnan(diff_omega) else "nan",
                ]
            )

        # Print running stats every 50 chunks
        if progress % 50 == 0 or progress == n_chunks:
            val_orig = [r for r in orig_rmse_omega_list if not np.isnan(r)]
            val_sim = [r for r in sim_rmse_omega_list if not np.isnan(r)]
            valid_losses = [r for r in loss_list if not np.isnan(r)]

            mean_orig = np.mean(val_orig) if val_orig else float("nan")
            mean_sim = np.mean(val_sim) if val_sim else float("nan")
            mean_loss = np.mean(valid_losses) if valid_losses else float("nan")

            elapsed = (datetime.datetime.now() - start_time).total_seconds() / 60
            rate = elapsed / progress
            eta = rate * (n_chunks - progress)
            print(
                f"\n  [Progress {progress}/{n_chunks}] "
                f"Mean RMSE omega (GP): {mean_orig:.6f} | (Sim): {mean_sim:.6f} | "
                f"Mean loss: {mean_loss:.4f} | "
                f"Valid GP: {len(val_orig)}/{progress} | Valid Sim: {len(val_sim)}/{progress} | "
                f"Elapsed: {elapsed:.1f}min | ETA: {eta:.1f}min"
            )

    # Final summary for this range
    val_orig = [r for r in orig_rmse_omega_list if not np.isnan(r)]
    val_sim = [r for r in sim_rmse_omega_list if not np.isnan(r)]
    valid_losses = [r for r in loss_list if not np.isnan(r)]

    summary = {
        "seed": args.seed,
        "hyperparams": hp,
        "chunk_range": [start, end],
        "n_chunks_processed": n_chunks,
        "n_chunks_succeeded_gp": len(val_orig),
        "n_chunks_succeeded_sim": len(val_sim),
        "mean_orig_rmse_omega": float(np.mean(val_orig)) if val_orig else float("nan"),
        "std_orig_rmse_omega": float(np.std(val_orig)) if val_orig else float("nan"),
        "mean_sim_rmse_omega": float(np.mean(val_sim)) if val_sim else float("nan"),
        "std_sim_rmse_omega": float(np.std(val_sim)) if val_sim else float("nan"),
        "mean_loss": float(np.mean(valid_losses)) if valid_losses else float("nan"),
        "std_loss": float(np.std(valid_losses)) if valid_losses else float("nan"),
        "timestamp": timestamp,
        "csv_file": csv_filename,
        "early_stopping": {"max_epochs": args.epochs, "patience": PATIENCE},
        "elapsed_minutes": (datetime.datetime.now() - start_time).total_seconds() / 60,
    }

    summary_path = os.path.join(results_dir, f"summary_{start:05d}_to_{end:05d}_{timestamp}.json")
    with open(summary_path, "w") as f:
        write_summary(summary, f, indent=4)

    print(f"\n{'=' * 60}")
    print(f"EVALUATION COMPLETE — Chunks [{start}, {end}]")
    print(f"{'=' * 60}")
    print(f"Chunks processed: {n_chunks}")
    print(f"Chunks succeeded GP:  {len(val_orig)} ({100 * len(val_orig) / n_chunks:.1f}%)")
    print(f"Chunks succeeded Sim: {len(val_sim)} ({100 * len(val_sim) / n_chunks:.1f}%)")
    print(
        f"Mean GP RMSE omega:   {summary['mean_orig_rmse_omega']:.6f} ± {summary['std_orig_rmse_omega']:.6f}"
    )
    print(
        f"Mean SIM RMSE omega:  {summary['mean_sim_rmse_omega']:.6f} ± {summary['std_sim_rmse_omega']:.6f}"
    )
    print(f"Mean Loss:            {summary['mean_loss']:.4f} ± {summary['std_loss']:.4f}")
    print(f"Elapsed time:     {summary['elapsed_minutes']:.1f} minutes")
    print(f"\nPer-chunk CSV: {csv_path}")
    print(f"Summary JSON:  {summary_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
