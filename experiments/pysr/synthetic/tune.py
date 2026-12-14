"""Tune PySR on a seeded random sample of synthetic windows."""

import argparse
import random

from experiments.pysr.synthetic import add_trace_options, results_dir
from experiments.pysr.tuning import tune, tuning_args
from experiments.synthetic.data import load_synthetic_data, prepare_synthetic_chunk, trace_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_trace_options(parser)
    args = tuning_args(parser, iterations=100)
    chunks = load_synthetic_data(args.data_path or trace_path(args.noisy), args.minutes * 60)
    if len(chunks) > args.max_chunks:
        chunks = random.Random(args.seed).sample(chunks, args.max_chunks)
    tune(args, chunks, prepare_synthetic_chunk, [0], results_dir(args) / "tuning")


if __name__ == "__main__":
    main()
