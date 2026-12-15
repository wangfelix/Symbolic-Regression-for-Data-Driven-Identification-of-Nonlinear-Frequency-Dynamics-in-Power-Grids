"""Compare PySR, SVISE and SINDy trajectories with a five-minute frequency recording."""

import numpy as np
import pandas as pd

from experiments.analysis.windows import model_row, simulate_window, window_args
from experiments.paths import OUTPUT
from experiments.pysr.empirical import plot as pysr
from experiments.sindy.empirical import plot as sindy
from experiments.svise.empirical import plot as svise


def main():
    args = window_args(__doc__)
    index = args.chunk
    row = model_row("pysr", args)
    t, start, raw, smoothed, sim_sindy, sim_svise, sv = simulate_window(args)
    if pd.Timestamp(row.t_start) != start:
        raise ValueError("PySR identified this equation for a different window.")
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
