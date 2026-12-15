"""Random hyperparameter search with derivative RMSE as the objective."""

import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from experiments.search import sample_random_combos as sample_grid


def sample_random_combos(sigmas, count, seed):
    space = {
        "sigma": sigmas,
        "tournament_selection_n": [10, 20, 30],
        "parsimony": [1e-3, 1e-2, 1e-1, 0],
        "ncycles_per_iteration": [100, 300, 500],
        "population_size": [50, 75, 100],
        "populations": [20, 30, 50],
    }
    return sample_grid(space, count, seed)


def tuning_args(parser, iterations):
    parser.add_argument("--data-path")
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--run-name", default=datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    parser.add_argument("--max-chunks", type=int, default=300)
    parser.add_argument("--n-samples", type=int, default=60)
    parser.add_argument("--niter", type=int, default=iterations)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--combo-index", type=int, help="Zero-based, CSV labels start at 1")
    parser.add_argument(
        "--dry-run", action="store_true", help="Up to 2 windows, 3 settings, 5 iterations"
    )
    args = parser.parse_args()
    if args.dry_run:
        args.max_chunks = min(args.max_chunks, 2)
        args.n_samples = min(args.n_samples, 3)
        args.niter = min(args.niter, 5)
    if min(args.max_chunks, args.n_samples, args.niter) < 1:
        parser.error("Number of windows, samples and iterations must be positive.")
    return args


def evaluate(state, params, args):
    from pysr import PySRRegressor

    target = np.gradient(state[:, 1], 1.0)
    model = PySRRegressor(
        **{key: value for key, value in params.items() if key != "sigma"},
        binary_operators=["+", "-", "*"],
        unary_operators=[],
        maxsize=12,
        verbosity=0,
        random_state=args.seed,
        procs=1,
        niterations=args.niter,
        early_stop_condition="f(loss, complexity) = loss < 1e-10",
        temp_equation_file=True,
    )
    model.fit(state, target)
    return float(np.sqrt(mean_squared_error(target, model.predict(state))))


def tune(args, chunks, prepare, sigmas, directory):
    combos = sample_random_combos(sigmas, args.n_samples, args.seed)
    idx = args.combo_index
    if idx is not None and not 0 <= idx < len(combos):
        raise ValueError(f"--combo-index must be between 0 and {len(combos) - 1}")
    if not chunks:
        raise ValueError("No complete windows available for tuning.")
    folder = args.results_dir or directory / args.run_name
    folder.mkdir(parents=True, exist_ok=True)
    suffix = f"combo_{idx:03d}" if idx is not None else datetime.now().strftime("%Y%m%d_%H%M%S")
    output = folder / f"hp_tuning_{suffix}.csv"
    best = None
    tested = 0
    for i, combo in enumerate(combos):
        if idx is not None and i != idx:
            continue
        scores = []
        print(f"Combination {i + 1}/{len(combos)} {combo}", flush=True)
        for j, chunk in enumerate(chunks):
            state = prepare(chunk, sigma=combo["sigma"])[1]
            try:
                score = evaluate(state, combo, args)
            except ImportError:
                raise
            except Exception as error:
                print(f"Window {j} failed: {error}")
                continue
            if math.isfinite(score):
                scores.append(score)
        mean = float(np.mean(scores)) if scores else np.nan
        row = dict(
            Combo_Index=i + 1,
            **combo,
            Mean_RMSE=mean,
            Num_Success=len(scores),
            Num_Total=len(chunks),
        )
        pd.DataFrame([row]).to_csv(
            output, mode="a" if tested else "w", header=not tested, index=False
        )
        tested += 1
        if scores and (best is None or mean < best["mean_rmse"]):
            best = dict(
                best_hyperparams=combo,
                mean_rmse=mean,
                combo_index=i + 1,
                num_success=len(scores),
                num_total=len(chunks),
            )
    if not best:
        raise RuntimeError(f"No configurations produced a valid score. See {output}")
    best.update(n_combos_evaluated=tested, seed=args.seed, niterations=args.niter)
    name = f"combo_{idx:03d}.json" if idx is not None else "best_hyperparams.json"
    (folder / name).write_text(json.dumps(best, indent=2) + "\n")
    print(f"Saved {tested} configurations to {output}")
