"""Reconstruct the two example windows using their archived model rows."""

import pandas as pd

from experiments.empirical.data import load_data, valid_rows
from experiments.paths import REFERENCE
from experiments.sindy.empirical import plot as sindy
from experiments.svise.empirical import plot as svise


def model_row(method, index):
    return pd.read_csv(REFERENCE / "empirical" / f"{method}_{index}.csv").iloc[0]


def paper_window(index):
    si, sv = model_row("sindy", index), model_row("svise", index)
    start = pd.Timestamp(si.Chunk_Start_Time)
    if start != pd.Timestamp(sv.Chunk_Start_Time):
        raise ValueError("Archived model times disagree.")
    recording = load_data()
    window = valid_rows(recording.loc[start : start + pd.Timedelta(seconds=299)])
    if len(window) != 300:
        raise ValueError(
            f"Missing paper window {index} starting {start}. Check GRIDFREQ_EMPIRICAL."
        )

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
