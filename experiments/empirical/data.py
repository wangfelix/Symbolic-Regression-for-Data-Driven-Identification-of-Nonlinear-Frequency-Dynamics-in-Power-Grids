"""Load 1 Hz measurements and select the time windows shared by all three methods."""

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from experiments.paths import empirical_path

NOMINAL_HZ = float(os.environ.get("GRIDFREQ_NOMINAL_HZ", "60"))
if not np.isfinite(NOMINAL_HZ) or NOMINAL_HZ < 0:
    raise ValueError("GRIDFREQ_NOMINAL_HZ must be a nonnegative frequency in Hz.")


def read_recording(data_path=None):
    path = Path(data_path or empirical_path())
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing recording {path}. Set GRIDFREQ_EMPIRICAL to your 1 Hz CSV or Parquet file. "
            "See docs/data.md for the schema and the synthetic example."
        )
    if path.suffix == ".parquet":
        data = pd.read_parquet(path)
    elif path.suffix == ".csv":
        data = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
    elif path.suffix in {".pkl", ".pickle"}:
        # Legacy local data only. Never load a pickle from an untrusted source.
        data = pd.read_pickle(path)
    else:
        raise ValueError(f"Expected a .parquet, .csv or .pkl recording, got {path}")
    if "timestamp" in data.columns and not isinstance(data.index, pd.DatetimeIndex):
        data = data.set_index("timestamp")
        data.index = pd.to_datetime(data.index, errors="raise")
    if not isinstance(data.index, pd.DatetimeIndex) or "freq" not in data:
        raise ValueError("Expected a DatetimeIndex and a 'freq' column in Hz.")
    if not data.index.is_monotonic_increasing or not data.index.is_unique:
        raise ValueError("Timestamps must be sorted and unique to preserve the chunk index.")
    if data.empty or data.index.hasnans:
        raise ValueError("A recording needs at least one valid timestamp.")
    if data.index.tz is not None:
        raise ValueError("Convert times to a single time zone and remove the zone before chunking.")
    ticks = data.index.as_unit("ns").asi8
    if np.any(ticks % 1_000_000_000):
        raise ValueError("Use timestamps on whole seconds at 1 Hz.")
    data["freq"] = pd.to_numeric(data["freq"], errors="raise").astype(float)
    if np.isinf(data["freq"].values).any():
        raise ValueError("Use NaN for missing frequency values.")
    return data


def interpolate(data, limit=10):
    """Apply the original study preprocessing in place, before selecting windows.

    pandas fills at most the first 'limit' values of each gap, even in longer gaps.
    The original runners recomputed QI from the interpolated frequency.
    """
    data["freq"] = data["freq"].interpolate(method="time", limit=limit)
    if "QI" in data.columns:
        data.loc[data["freq"].isna(), "QI"] = 2
        data.loc[data["freq"].notna(), "QI"] = 0
    return data


def load_data(data_path=None, limit_interpolation=10):
    return interpolate(read_recording(data_path), limit_interpolation)


def valid_rows(data):
    keep = data["freq"].notna()
    if "QI" in data:
        keep &= data["QI"].eq(0)
    return data.loc[keep]


def get_all_valid_chunks(data, chunk_minutes=5):
    """Return (clock start, frame) pairs in the same order as the archived runs."""
    filtered = valid_rows(data)
    groups = filtered.groupby(filtered.index.floor(f"{chunk_minutes}min"))
    chunks = [(start, frame) for start, frame in groups if len(frame) == 60 * chunk_minutes]
    if not chunks:
        raise ValueError(f"No complete {chunk_minutes}-minute windows at 1 Hz.")
    return chunks


def get_valid_chunks_9_to_10(data, max_chunks=300, seed=42):
    """Use the same sample of complete 09:00–09:59 windows across tuning runs."""
    subset = data.between_time("09:00", "10:00", inclusive="left")
    chunks = [frame for _, frame in get_all_valid_chunks(subset)]
    if len(chunks) > max_chunks:
        return random.Random(seed).sample(chunks, max_chunks)
    return chunks


def angular_velocity(freq):
    """Convert absolute grid frequency or, with nominal Hz set to zero, deviations in Hz."""
    return (np.asarray(freq, dtype=float) - NOMINAL_HZ) * 2 * np.pi


def prepare_data(chunk_df, dt=1.0, sigma=15):
    """Smooth angular velocity before integrating, resetting phase for each window."""
    raw = angular_velocity(chunk_df["freq"])
    omega = gaussian_filter1d(raw, sigma=sigma) if sigma > 0 else raw.copy()
    theta = np.cumsum(omega) * dt
    t = np.arange(len(omega)) * dt
    return t, np.stack([theta, omega], axis=1), raw


def check_alignment(table, chunks, index="Chunk_Index", start="Chunk_Start_Time"):
    """Fail before scoring if a result belongs to a different recording or preprocessing."""
    if table.empty:
        raise ValueError("Empty result table.")
    for i, t in zip(table[index], table[start]):
        if not 0 <= i < len(chunks) or i != int(i) or pd.Timestamp(t) != chunks[int(i)][0]:
            raise ValueError(
                f"Chunk {i} starting {t} does not match the input recording. "
                "Check the selected dataset, interpolation and window size."
            )
