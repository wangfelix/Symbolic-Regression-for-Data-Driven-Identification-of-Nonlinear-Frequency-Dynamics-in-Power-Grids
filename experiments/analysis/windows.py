"""Match a five-minute measurement window to the equations identified from it."""

import argparse
from pathlib import Path

import pandas as pd

from experiments.empirical.data import check_alignment, get_all_valid_chunks, load_data, valid_rows
from experiments.paths import OUTPUT
from experiments.sindy.empirical import plot as sindy
from experiments.svise.empirical import plot as svise


def window_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--chunk", type=int, default=0, help="Zero-based window index (default 0)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-name", help="Shared name of the SINDy and SVISE runs")
    source.add_argument(
        "--fit-dir", type=Path, help="Directory of per-window <method>_<index>.csv files"
    )
    args = parser.parse_args()
    if args.chunk < 0:
        parser.error("--chunk must be nonnegative")
    return args


def model_row(method, args):
    directory = OUTPUT / "empirical" / method
    if args.fit_dir is not None:
        path = args.fit_dir / f"{method}_{args.chunk}.csv"
    elif method == "pysr":
        path = directory / "results_all_combined.csv"
    else:
        path = directory / args.run_name / "all_chunks_combined.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing results at {path}. Check the run and its aggregation.")
    table = pd.read_csv(path)
    key = "chunk_id" if method == "pysr" else "Chunk_Index"
    rows = table.loc[table[key] == args.chunk]
    if len(rows) != 1:
        raise ValueError(f"Expected one row for window {args.chunk} in {path}, got {len(rows)}.")
    return rows.iloc[0]


def simulate_window(args):
    si, sv = model_row("sindy", args), model_row("svise", args)
    start = pd.Timestamp(si.Chunk_Start_Time)
    if start != pd.Timestamp(sv.Chunk_Start_Time):
        raise ValueError("The SINDy and SVISE windows have different start times.")
    recording = load_data()
    if args.fit_dir is None:
        chunks = get_all_valid_chunks(recording)
        check_alignment(pd.DataFrame([si]), chunks)
        window = chunks[args.chunk][1]
    else:
        # A recording excerpt can start at the requested window.
        window = valid_rows(recording.loc[start : start + pd.Timedelta(seconds=299)])
        if len(window) != 300:
            raise ValueError(f"Expected 300 valid samples starting at {start}.")

    t, raw, smoothed, theta = sindy.prepare_chunk(window)
    _, sim_sindy = sindy.simulate_sindy_ode(
        t, theta[0], smoothed[0], sindy.parse_equation(si.Eq_Theta), sindy.omega_coeffs_from_row(si)
    )
    _, phase, omega, _ = svise.prepare_chunk(window)
    _, sim_svise = svise.simulate_ode(
        t,
        phase[0],
        omega[0],
        svise.parse_equation(sv.Eq_Omega),
        *svise.compute_scaling_params(phase, omega),
    )
    return t, start, raw, smoothed, sim_sindy, sim_svise, sv
