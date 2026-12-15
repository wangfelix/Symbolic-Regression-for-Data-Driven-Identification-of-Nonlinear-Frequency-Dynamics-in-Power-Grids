"""Score the study's degree-three projections or the complete identified equations."""

import argparse
from pathlib import Path

import pandas as pd

from experiments.paths import OUTPUT
from experiments.pysr.empirical.evaluation import evaluate
from experiments.pysr.equations import COEF_KEYS, coefficient_table, recompute


def main():
    directory = OUTPUT / "empirical" / "pysr"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Recording for the forward simulation")
    parser.add_argument("--csv", type=Path, help="Override the input table")
    parser.add_argument(
        "--from-coefficients", action="store_true", help="Use already expanded coefficients"
    )
    parser.add_argument(
        "--coefficients-only", action="store_true", help="Skip simulation and data loading"
    )
    parser.add_argument(
        "--full-expressions",
        action="store_true",
        help="Simulate the complete equations and write a separate full_expression_summary.json",
    )
    args = parser.parse_args()
    directory.mkdir(exist_ok=True, parents=True)
    if args.full_expressions:
        if args.coefficients_only or args.from_coefficients:
            parser.error("--full-expressions needs the equations and runs its own simulation")
        df = pd.read_csv(args.csv or directory / "results_all_combined.csv")
        df = df.sort_values("loss").drop_duplicates("chunk_id")
        evaluate(df, args.data, directory / "full_expression_summary.json", "expression")
        return
    if args.from_coefficients:
        df = pd.read_csv(args.csv or coefficient_table(directory))
    else:
        coefficients = directory / "results_recomputed_coefs.csv"
        df = recompute(pd.read_csv(args.csv or directory / "results_all_combined.csv"))
        df.to_csv(coefficients, index=False)
        print(f"Saved {len(df)} expanded equations to {coefficients}")
    print("Study projection through degree three. Use --full-expressions to retain higher terms.")
    table = df[COEF_KEYS]
    print(
        pd.DataFrame(dict(mean_absolute=table.abs().mean(), std=table.std(), present=table.count()))
    )
    if not args.coefficients_only:
        evaluate(df, args.data, directory / "aggregated_summary.json")


if __name__ == "__main__":
    main()
