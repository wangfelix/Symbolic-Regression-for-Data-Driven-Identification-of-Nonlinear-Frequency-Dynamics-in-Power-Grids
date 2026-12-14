"""Common locations for the study. Environment overrides are resolved once per process."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference"
DATA = Path(os.environ.get("GRIDFREQ_DATA_DIR", ROOT / "dataset")).expanduser().resolve()
OUTPUT = Path(os.environ.get("GRIDFREQ_OUTPUT_DIR", ROOT / "outputs")).expanduser().resolve()
SYNTHETIC = (
    Path(os.environ.get("GRIDFREQ_SYNTHETIC_DIR", OUTPUT / "synthetic" / "data"))
    .expanduser()
    .resolve()
)

EMPIRICAL_STEM = "South_Korea_2024-08-15_2025-08-31_1s"


def empirical_path():
    """Prefer the full Parquet file. The older partial recording has different chunk IDs."""
    if "GRIDFREQ_EMPIRICAL" in os.environ:
        return str(Path(os.environ["GRIDFREQ_EMPIRICAL"]).expanduser().resolve())
    parquet = DATA / f"{EMPIRICAL_STEM}.parquet"
    pickle = DATA / f"{EMPIRICAL_STEM}.pkl"
    return str(pickle if pickle.is_file() and not parquet.is_file() else parquet)


def output_path(*parts):
    """Return a path without creating output directories during imports or --help."""
    return str(OUTPUT.joinpath(*parts))
