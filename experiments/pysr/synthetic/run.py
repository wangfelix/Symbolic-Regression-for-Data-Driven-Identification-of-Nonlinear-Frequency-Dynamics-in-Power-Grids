"""Fit PySR to synthetic phase and angular velocity without smoothing."""

import argparse

import numpy as np

from experiments.pysr.synthetic import add_trace_options, results_dir
from experiments.pysr.training import SYNTHETIC, add_training_options, train_chunks
from experiments.synthetic.data import load_synthetic_data, trace_path


def prepare_chunk(chunk):
    theta, omega = chunk["theta"], chunk["omega"]
    return theta, omega, np.arange(len(omega), dtype=float), np.gradient(omega, 1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_options(parser)
    add_trace_options(parser)
    args = parser.parse_args()
    args.out = args.out or results_dir(args) / "chunks"
    chunks = load_synthetic_data(args.data or trace_path(args.noisy), args.minutes * 60)
    # The archived t_start field stores the ordinal window number.
    windows = [(chunk["chunk_index"], chunk) for chunk in chunks]
    train_chunks(
        windows,
        prepare_chunk,
        SYNTHETIC[args.minutes],
        args,
        timeout=30 if args.minutes == 60 else 10,
    )


if __name__ == "__main__":
    main()
