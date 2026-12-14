"""Redraw the three published forward simulations for window 106255."""

import argparse

import numpy as np
import pandas as pd

from experiments.analysis.windows import model_row, paper_window
from experiments.paths import OUTPUT
from experiments.pysr.empirical import plot as pysr
from experiments.sindy.empirical import plot as sindy
from experiments.svise.empirical import plot as svise


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    index = 106255
    t, start, raw, smoothed, sim_sindy, sim_svise, sv = paper_window(index)
    row = model_row("pysr", index)
    if pd.Timestamp(row.t_start) != start:
        raise ValueError("The PySR example belongs to a different window.")
    _, sim_pysr = pysr.simulate_chunk(
        t, smoothed[0], smoothed[0], pysr.pysr_expr_to_func(row.equation)
    )

    def destination(method):
        path = OUTPUT / "figures" / method
        path.mkdir(parents=True, exist_ok=True)
        return path

    for name, plot, simulated in [("sindy", sindy, sim_sindy), ("pysr", pysr, sim_pysr)]:
        rmse = np.sqrt(np.mean((simulated - smoothed) ** 2))
        plot.plot_chunk(index, start, t, raw, smoothed, simulated, rmse, destination(name))
    svise.plot_chunk(
        index,
        start,
        t,
        raw,
        sim_svise,
        sv.Eq_Omega,
        sv.get("Eq_Omega_Physical", "N/A"),
        sv.Orig_RMSE_Omega,
        np.sqrt(np.mean((sim_svise - raw) ** 2)),
        destination("svise"),
        diff_omega=sv.Diffusion_Omega,
    )


if __name__ == "__main__":
    main()
