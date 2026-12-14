"""
SVISE Final Evaluation: All Active Five-Minute or Hourly Chunks from Synthetic Noisy (with Wiener) Data.

Trains the SVISE model with the best hyperparameters (from tuning) on all active
synthetic chunks. Saves per-chunk: state estimation RMSE, simulation RMSE,
scaled equations, and rescaled physical equations.

Designed for SLURM array jobs.

Usage:
    # Process chunks 0-499:
    python -m experiments.svise.synthetic.run --start-chunk 0 --end-chunk 499

    # Process all chunks:
    python -m experiments.svise.synthetic.run
"""

import argparse
import copy
import csv
import datetime
import json
import os

import numpy as np
import torch
from svise.sde_learning import SparsePolynomialIntegratorSDE, SparsePolynomialSDE

from experiments.paths import output_path
from experiments.randomness import add_window_seed, seed_svise
from experiments.results import write_summary
from experiments.svise.equations import simulate_ode_rmse, unscale_equation
from experiments.synthetic.data import load_synthetic_data, prepare_synthetic_chunk, trace_path

# Configurations used in the five-minute and hourly cluster runs.
NOISY_5MIN = {
    "model": "integrator",
    "sigma": 0,
    "degree": 3,
    "tau": 0.01,
    "lr": 0.001,
    "n_tau": 100,
    "measurement_noise": 1e-5,
    "n_reparam_samples": 15,
}
NOISY_60MIN = dict(NOISY_5MIN, degree=2, tau=0.5, lr=0.1, n_tau=50)
NOISELESS = dict(NOISY_5MIN, degree=1, n_reparam_samples=30)

# Early stopping config

MAX_EPOCHS = 10000
PATIENCE = 300


def train_single_chunk(chunk, hp=NOISY_5MIN, max_epochs=MAX_EPOCHS):
    """Train one SVISE model on one synthetic chunk.

    Returns dict with: rmse_omega, sim_rmse_omega, equations, physical equation, etc.
    """
    DT = 1.0

    try:
        t_np, X_np, _ = prepare_synthetic_chunk(chunk, dt=DT, sigma=hp["sigma"])

        train_t = torch.tensor(t_np, dtype=torch.float32)
        train_x = torch.tensor(X_np, dtype=torch.float32)

        # Global Scaling
        mean_x = train_x.mean(dim=0)
        std_x = train_x.std(dim=0)
        std_x[std_x < 1e-6] = 1.0

        t_scale = len(t_np) / 10.0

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

        # State estimation RMSE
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
            "train_x": X_np,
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
        }


# Main


def main():
    parser = argparse.ArgumentParser(description="SVISE evaluation on all active synthetic chunks")
    parser.add_argument(
        "--start-chunk",
        type=int,
        default=0,
        help="Start chunk index (inclusive, 0-indexed into active chunks)",
    )
    parser.add_argument(
        "--end-chunk", type=int, default=-1, help="End chunk index (inclusive). -1 = last chunk."
    )
    parser.add_argument("--run-name", type=str, default=None, help="Custom name for the run folder")
    parser.add_argument(
        "--minutes", type=int, choices=[5, 60], default=5, help="Window length (default 5 minutes)"
    )
    parser.add_argument(
        "--noiseless",
        action="store_true",
        help="Use the deterministic trace and its degree-one preset",
    )
    parser.add_argument(
        "--epochs", type=int, default=MAX_EPOCHS, help="Override the training cap for a smoke test"
    )
    add_window_seed(parser)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epochs must be positive.")
    hp = NOISELESS if args.noiseless else (NOISY_5MIN if args.minutes == 5 else NOISY_60MIN)
    kind = "noiseless" if args.noiseless else "noisy"

    start_time = datetime.datetime.now()
    timestamp = start_time.strftime("%Y%m%d_%H%M%S")

    # Load synthetic data
    data_path = trace_path(noisy=not args.noiseless)

    all_chunks = load_synthetic_data(data_path, args.minutes * 60, 1e-4 if args.noiseless else 0.0)
    total_chunks = len(all_chunks)

    # Determine chunk range
    start = args.start_chunk
    end = args.end_chunk if args.end_chunk >= 0 else total_chunks - 1
    end = min(end, total_chunks - 1)

    if start < 0 or start > end or start >= total_chunks:
        parser.error(f"Invalid chunk range [{start}, {end}]. Total active chunks: {total_chunks}")

    n_chunks = end - start + 1

    print(f"\n{'=' * 60}")
    print(f"SVISE FINAL EVALUATION — SYNTHETIC {kind.upper()}")
    print(f"{'=' * 60}")
    print(f"Hyperparameters: {json.dumps(hp, indent=2)}")
    print(f"Total active chunks: {total_chunks}")
    print(f"Processing chunk range: [{start}, {end}] ({n_chunks} chunks)")
    print(f"Early stopping: patience={PATIENCE}, max_epochs={args.epochs}")
    print(f"{'=' * 60}\n")

    # Output directory
    results_base = output_path("synthetic", "svise", f"{kind}_{args.minutes}min")
    if args.run_name:
        results_dir = os.path.join(results_base, args.run_name)
    else:
        results_dir = os.path.join(results_base, f"run_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)

    # Per-chunk CSV
    csv_filename = f"chunks_{start:05d}_to_{end:05d}_{timestamp}.csv"
    csv_path = os.path.join(results_dir, csv_filename)

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Active_Chunk_Index",
                "Original_Chunk_Index",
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
            ]
        )

    # Process chunks
    orig_rmse_omega_list = []
    sim_rmse_omega_list = []
    loss_list = []

    for i in range(start, end + 1):
        chunk = all_chunks[i]
        orig_idx = chunk["chunk_index"]
        progress = i - start + 1

        print(f"\n--- Active chunk {i} (orig #{orig_idx}) ({progress}/{n_chunks}) ---")

        seed_svise(args.seed, orig_idx)
        result = train_single_chunk(chunk, hp, args.epochs)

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

        orig_rmse_omega_list.append(result["rmse_omega"])
        sim_rmse_omega_list.append(sim_om)
        loss_list.append(result["final_loss"])

        print(f"    RMSE omega (GP): {result['rmse_omega']:.6f} | RMSE omega (Sim): {sim_om:.6f}")
        print(f"    Loss: {result['final_loss']:.4f} | Epoch: {result['stopped_epoch']}")
        print(f"    Eq omega: {eq_omega}")
        print(f"    Eq omega Phys: {eq_omega_phys}")

        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    i,
                    orig_idx,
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
                ]
            )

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

    # Final summary
    val_orig = [r for r in orig_rmse_omega_list if not np.isnan(r)]
    val_sim = [r for r in sim_rmse_omega_list if not np.isnan(r)]
    valid_losses = [r for r in loss_list if not np.isnan(r)]

    summary = {
        "seed": args.seed,
        "hyperparams": hp,
        "chunk_range": [start, end],
        "chunk_size": args.minutes * 60,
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
    print(f"EVALUATION COMPLETE — Synthetic Noisy (with Wiener) [{start}, {end}]")
    print(f"{'=' * 60}")
    print(f"Chunks processed: {n_chunks}")
    print(f"Chunks succeeded GP:  {len(val_orig)} ({100 * len(val_orig) / n_chunks:.1f}%)")
    print(f"Chunks succeeded Sim: {len(val_sim)} ({100 * len(val_sim) / n_chunks:.1f}%)")
    print(
        f"Mean GP RMSE omega:   {summary['mean_orig_rmse_omega']:.6f} +/- {summary['std_orig_rmse_omega']:.6f}"
    )
    print(
        f"Mean SIM RMSE omega:  {summary['mean_sim_rmse_omega']:.6f} +/- {summary['std_sim_rmse_omega']:.6f}"
    )
    print(f"Mean Loss:            {summary['mean_loss']:.4f} +/- {summary['std_loss']:.4f}")
    print(f"Elapsed time:         {summary['elapsed_minutes']:.1f} minutes")
    print(f"\nPer-chunk CSV: {csv_path}")
    print(f"Summary JSON:  {summary_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
