"""PySR search and per-window RK45 scoring shared by both datasets."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from experiments.pysr.equations import (
    COEF_KEYS,
    extract_coefficients,
    parse_equation,
    pysr_expr_to_func,
)
from experiments.randomness import add_window_seed, window_seed
from experiments.scoring import failed_trajectory

# Settings from the three final training scripts. Tuning uses a separate search space.
EMPIRICAL = dict(
    tournament_selection_n=30,
    parsimony=0.1,
    ncycles_per_iteration=100,
    population_size=100,
    populations=50,
)
SYNTHETIC = {
    # Archived tuning combo 4. The old runner transposed size and population count,
    # which violates PySR’s strict tournament_selection_n < population_size check.
    5: dict(
        tournament_selection_n=30,
        parsimony=0.01,
        ncycles_per_iteration=300,
        population_size=50,
        populations=30,
    ),
    60: dict(
        tournament_selection_n=10,
        parsimony=0.0,
        ncycles_per_iteration=300,
        population_size=75,
        populations=20,
    ),
}


def fit_equation(theta, omega, target, settings, directory, niter=100, seed=None):
    from pysr import PySRRegressor

    if seed is not None:
        settings = dict(settings, parallelism="serial", deterministic=True, random_state=seed)
    model = PySRRegressor(
        **settings,
        niterations=niter,
        binary_operators=["+", "-", "*"],
        unary_operators=[],
        nested_constraints={"*": {"*": 1}},
        maxsize=12,
        model_selection="best",
        turbo=True,
        bumper=True,
        verbosity=0,
        precision=64,
        temp_equation_file=False,
        output_directory=str(directory),
    )
    model.fit(np.stack([theta, omega], axis=1), target)
    # The paper scripts explicitly picked minimum loss from the Pareto front.
    return model.equations_.loc[model.equations_["loss"].idxmin()]


def simulate_chunk(t_arr, theta0, omega0, dyn_func, max_seconds=10):
    import time

    deadline = time.time() + max_seconds

    def rhs(t, y):
        if time.time() > deadline:
            raise TimeoutError()
        theta, omega = y
        try:
            dw = float(dyn_func(theta, omega))
        except Exception:
            dw = 0.0
        return [omega, dw if math.isfinite(dw) else 0.0]

    try:
        sol = solve_ivp(
            rhs,
            t_span=(t_arr[0], t_arr[-1]),
            y0=[theta0, omega0],
            t_eval=t_arr,
            method="RK45",
            rtol=1e-4,
            atol=1e-6,
            max_step=(t_arr[-1] - t_arr[0]) / 50,
        )
        if sol.success and sol.y.shape[1] == len(t_arr):
            return sol.y[0], sol.y[1]
    except Exception:
        pass
    return failed_trajectory(t_arr)


def compute_rmse_and_std(pred, true):
    """Returns (rmse, std_of_residuals). Both NaN if simulation failed."""
    mask = np.isfinite(pred) & np.isfinite(true)
    if mask.sum() == 0:
        return float("nan"), float("nan")
    residuals = pred[mask] - true[mask]
    rmse = float(np.sqrt(np.mean(residuals**2)))
    std = float(np.std(residuals))
    return rmse, std


def add_training_options(parser):
    add_window_seed(parser)
    parser.add_argument("--data", help="Override the input file")
    parser.add_argument("--out", type=Path, help="Override the directory for per-chunk results")
    parser.add_argument(
        "--niter", type=int, default=100, help="Iterations per window (default 100)"
    )
    parser.add_argument("--start-chunk", type=int, default=0)
    parser.add_argument("--end-chunk", type=int, help="Exclusive upper bound")
    parser.add_argument("--dry-run", action="store_true", help="Train on at most two windows")


def train_chunks(chunks, prepare, settings, args, timeout=10):
    start = args.start_chunk
    end = len(chunks) if args.end_chunk is None else min(args.end_chunk, len(chunks))
    if args.dry_run:
        end = min(start + 2, end)
    if not 0 <= start < end or args.niter < 1:
        raise ValueError(f"Invalid iteration count or empty chunk range [{start}, {end})")
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / f"results_chunks_{start}_{end}.csv"
    fitted = 0

    for idx in range(start, end):
        time, chunk = chunks[idx]
        print(f"Training chunk {idx} of {end}, start {time}", flush=True)
        theta, omega, t, target = prepare(chunk)
        row = dict(
            chunk_id=idx,
            t_start=str(time),
            n_points=len(t),
            equation="ERROR",
            loss=np.nan,
            complexity=np.nan,
            sim_ok=False,
            rmse_omega=np.nan,
            rmse_omega_std=np.nan,
            rmse_theta=np.nan,
            rmse_theta_std=np.nan,
        )
        row.update(dict.fromkeys(COEF_KEYS, np.nan))
        seed = window_seed(args.seed, idx)
        if seed is not None:
            row["window_seed"] = seed
        try:
            best = fit_equation(
                theta, omega, target, settings, args.out / f"chunk_{idx:05d}", args.niter, seed
            )
        except ImportError:
            raise
        except Exception as error:
            print(f"Chunk {idx} failed during training: {error}", flush=True)
        else:
            fitted += 1
            eq = str(best["equation"])
            row.update(equation=eq, loss=float(best["loss"]), complexity=int(best["complexity"]))
            row.update(extract_coefficients(parse_equation(eq)))
            theta_sim, omega_sim = simulate_chunk(
                t, theta[0], omega[0], pysr_expr_to_func(eq), timeout
            )
            row["rmse_omega"], row["rmse_omega_std"] = compute_rmse_and_std(omega_sim, omega)
            row["rmse_theta"], row["rmse_theta_std"] = compute_rmse_and_std(theta_sim, theta)
            row["sim_ok"] = math.isfinite(row["rmse_omega"])
            print(f"{eq} (omega RMSE {row['rmse_omega']:.4g})")
        # Save incrementally so completed chunks survive the scheduler wall-time limit.
        first = idx == start
        pd.DataFrame([row]).to_csv(csv_path, mode="w" if first else "a", header=first, index=False)

    if not fitted:
        raise RuntimeError(f"No successful fits in {csv_path}. Check the PySR and Julia setup.")
    print(f"Saved {fitted}/{end - start} fits to {csv_path}")
