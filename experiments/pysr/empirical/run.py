"""Fit PySR to the smoothed angular acceleration of each five-minute recording."""

import argparse

import numpy as np

from experiments.empirical.data import get_all_valid_chunks, load_data, prepare_data
from experiments.paths import OUTPUT
from experiments.pysr.training import EMPIRICAL, add_training_options, train_chunks


def prepare_chunk(chunk):
    t, state, _ = prepare_data(chunk, sigma=15)
    theta, omega = state.T
    return theta, omega, t, np.gradient(omega, 1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_options(parser)
    args = parser.parse_args()
    args.out = args.out or OUTPUT / "empirical" / "pysr" / "chunks"
    chunks = get_all_valid_chunks(load_data(args.data))
    train_chunks(chunks, prepare_chunk, EMPIRICAL, args)


if __name__ == "__main__":
    main()
