"""Tune PySR on five-minute windows between 09:00 and 10:00."""

import argparse

from experiments.empirical.data import get_valid_chunks_9_to_10, load_data, prepare_data
from experiments.paths import OUTPUT
from experiments.pysr.tuning import tune, tuning_args


def main():
    args = tuning_args(argparse.ArgumentParser(description=__doc__), iterations=300)
    chunks = get_valid_chunks_9_to_10(load_data(args.data_path), args.max_chunks, args.seed)
    tune(args, chunks, prepare_data, [5, 10, 15], OUTPUT / "empirical" / "pysr" / "tuning")


if __name__ == "__main__":
    main()
