"""Evaluate the proposed six-term equation using the corresponding PySR coefficients."""

import argparse
from pathlib import Path

import pandas as pd

from experiments.paths import OUTPUT
from experiments.pysr.empirical.evaluation import evaluate
from experiments.pysr.equations import coefficient_table


def main():
    directory = OUTPUT / "empirical" / "pysr"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Override the input recording")
    parser.add_argument("--csv", type=Path, default=coefficient_table(directory))
    args = parser.parse_args()
    evaluate(pd.read_csv(args.csv), args.data, directory / "six_term_summary.json", "six_term")


if __name__ == "__main__":
    main()
