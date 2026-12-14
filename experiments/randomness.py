"""Optional, partition-independent seeds for new fits on individual windows."""

import numpy as np


def add_window_seed(parser):
    parser.add_argument(
        "--seed",
        type=int,
        help="Derive a repeatable seed per original window. PySR uses serial search when set.",
    )


def window_seed(seed, index):
    if seed is None:
        return None
    if not 0 <= seed < 2**32:
        raise ValueError("Use a seed between 0 and 4294967295.")
    return int(np.random.SeedSequence([seed, index]).generate_state(1)[0])


def seed_svise(seed, index):
    """Set the generators inside the worker that trains this window."""
    if seed is not None:
        import torch

        value = window_seed(seed, index)
        np.random.seed(value)
        torch.manual_seed(value)
