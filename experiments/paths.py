"""Input and output paths. Environment overrides are resolved once per process."""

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


def empirical_path():
    """Use an explicit recording or look for recording.csv or recording.parquet."""
    if os.environ.get("GRIDFREQ_EMPIRICAL"):
        return str(Path(os.environ["GRIDFREQ_EMPIRICAL"]).expanduser().resolve())
    csv = DATA / "recording.csv"
    parquet = DATA / "recording.parquet"
    return str(parquet if parquet.is_file() and not csv.is_file() else csv)


def output_path(*parts):
    """Return a path without creating output directories during imports or --help."""
    return str(OUTPUT.joinpath(*parts))
