"""Synthetic traces are pairs of angular velocity and phase at one-second intervals."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from experiments.paths import SYNTHETIC


def trace_path(noisy=True):
    """Select the noisy or noiseless trace in GRIDFREQ_SYNTHETIC_DIR."""
    return str(
        SYNTHETIC / ("synthetic_with_wiener.npz" if noisy else "synthetic_without_wiener.npz")
    )


def load_trace(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing synthetic data {path}. Run python -m experiments.synthetic.generate "
            "or set GRIDFREQ_SYNTHETIC_DIR to the directory containing the trace."
        )
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as arrays:
            if not {"omega", "theta"}.issubset(arrays.files):
                raise ValueError("An NPZ trace needs arrays named 'omega' and 'theta'.")
            omega, theta = arrays["omega"], arrays["theta"]
    elif path.suffix in {".pkl", ".pickle"}:
        # Only load pickle files from a trusted source.
        data = pd.read_pickle(path)
        if isinstance(data, np.ndarray):
            data = pd.DataFrame(data, columns=["omega", "theta"])
        omega, theta = data["omega"].to_numpy(), data["theta"].to_numpy()
    else:
        raise ValueError(f"Expected an NPZ trace or a pickle file, got {path}")
    if omega.ndim != 1 or omega.shape != theta.shape or not len(omega):
        raise ValueError("omega and theta must be nonempty 1D arrays of equal length.")
    if any(array.dtype.kind not in "iuf" for array in (omega, theta)):
        raise ValueError("omega and theta must contain real numbers.")
    if not (np.isfinite(omega).all() and np.isfinite(theta).all()):
        raise ValueError("Synthetic traces must have finite values in omega and theta.")
    return omega, theta


def load_frame(path):
    omega, theta = load_trace(path)
    return pd.DataFrame({"omega": omega, "theta": theta}, copy=False)


def load_synthetic_data(data_path, chunk_size=300, min_omega_std=0.0):
    """Split complete windows, keeping original indices even after noiseless filtering."""
    omega, theta = load_trace(data_path)
    chunks = []
    for i in range(len(omega) // chunk_size):
        window = slice(i * chunk_size, (i + 1) * chunk_size)
        if min_omega_std and np.std(omega[window]) < min_omega_std:
            continue
        chunks.append({"omega": omega[window], "theta": theta[window], "chunk_index": i})
    if not chunks:
        raise ValueError(f"No usable {chunk_size}-sample chunks in {data_path}.")
    print(f"Loaded {len(chunks)} complete windows of {chunk_size} samples from {data_path}")
    return chunks


def prepare_synthetic_chunk(chunk, dt=1.0, sigma=0):
    """SINDy and SVISE re-integrate smoothed omega and otherwise retain the saved phase."""
    omega_raw = chunk["omega"].copy()
    if sigma > 0:
        omega = gaussian_filter1d(omega_raw, sigma=sigma)
        theta = np.cumsum(omega) * dt
    else:
        omega = omega_raw.copy()
        theta = chunk["theta"].copy()
    t = np.arange(len(omega)) * dt
    return t, np.stack([theta, omega], axis=1), omega_raw


def parameters_path():
    """Use the parameters alongside a trace, defaulting to the Model 2 coefficients."""
    from experiments.paths import REFERENCE

    path = SYNTHETIC / "ground_truth_params.json"
    if not path.is_file():
        path = REFERENCE / "synthetic" / "ground_truth_params.json"
    return path


def ground_truth():
    import json

    return json.loads(parameters_path().read_text())
