"""Deterministic configuration order shared by the search scripts."""

import itertools
import math
import random


def generate_all_combos(space):
    """The last key changes fastest in a full grid."""
    return [dict(zip(space, values)) for values in itertools.product(*space.values())]


def sample_random_combos(space, n_samples, seed=42):
    """Preserve the cluster's different index order for the sampled grid."""
    total = math.prod(len(values) for values in space.values())
    if n_samples >= total:
        return generate_all_combos(space)
    combos = []
    for index in random.Random(seed).sample(range(total), n_samples):
        combo = {}
        for key, values in space.items():
            index, position = divmod(index, len(values))
            combo[key] = values[position]
        combos.append(combo)
    return combos


def tuning_results(directory, *, first_label):
    """Read either an array of single configurations or one local search.

    SINDy labels rows from zero. SVISE labels rows from one, while Slurm
    and --combo-index always use zero-based IDs.
    """
    import re
    from pathlib import Path

    import pandas as pd

    directory = Path(directory)
    tasks = sorted(directory.glob("hp_tuning_combo_*.csv"))
    local = [
        p
        for p in directory.glob("hp_tuning_*.csv")
        if re.fullmatch(r"hp_tuning_\d{8}_\d{6}\.csv", p.name)
    ]
    if len(local) > 1 or (local and tasks):
        raise ValueError(f"Multiple searches in {directory}. Use a separate run name for each.")
    if not tasks and not local:
        raise FileNotFoundError(f"No tuning results in {directory}.")
    frames = []
    empty_count = 0
    for path in tasks or local:
        frame = pd.read_csv(path)
        if frame.empty:
            empty_count += 1
            continue
        frame["Task_ID"] = frame["Combo_Index"].astype(int) - first_label
        if tasks and not frame.Task_ID.eq(int(path.stem.split("_")[-1])).all():
            raise ValueError(f"Task number and row label disagree in {path}.")
        frames.append(frame)
    if not frames:
        raise ValueError(f"No tuning configurations returned results in {directory}.")
    table = pd.concat(frames, ignore_index=True).sort_values("Combo_Index").reset_index(drop=True)
    if table.Task_ID.duplicated().any():
        raise ValueError(f"Duplicate tuning configurations in {directory}.")
    return table, empty_count
