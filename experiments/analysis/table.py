"""Show the reference window scores or verify a fresh analysis against them."""

import argparse
import csv
import json
import math
from pathlib import Path

from experiments.paths import OUTPUT, REFERENCE

SCORES = REFERENCE / "empirical" / "reanalysis.csv"
BASELINES = REFERENCE / "synthetic" / "pointwise_baseline.json"


def read_scores(root, run_name):
    """Use the denominator for each reported statistic, including the PySR prefilter."""
    empirical = Path(root) / "empirical"

    def load(directory, file="aggregated_summary.json"):
        return json.loads((empirical / directory / file).read_text())

    sindy = load(Path("sindy") / run_name)
    svise = load(Path("svise") / run_name)
    pysr = load("pysr")
    reduced = load("pysr", "six_term_summary.json")
    rows = []

    def add(name, count, denominator, scores=None):
        scores = scores or {}
        rows.append(
            dict(
                method=name,
                count=count,
                denominator=denominator,
                mean=scores.get("mean"),
                median=scores.get("median"),
            )
        )

    add("SVISE GP", svise["gp_chunks_valid"], svise["total_chunks"], svise["orig_rmse_omega"])
    for name, result in (("SVISE simulation", svise), ("PySR", pysr), ("SINDy simulation", sindy)):
        add(name, result["stable_chunks"], result["total_chunks"], result["sim_rmse_omega_stable"])
    add("SINDy finite training score", sindy["training_finite_chunks"], sindy["total_chunks"])
    add(
        "Six-term PySR",
        reduced["stable_chunks"],
        reduced["eligible_chunks"],
        reduced["sim_rmse_omega_stable"],
    )
    return rows


def reference_scores():
    with SCORES.open(newline="") as stream:
        return [
            dict(
                method=row["method"],
                count=int(row["count"]),
                denominator=int(row["denominator"]),
                mean=float(row["mean"]) if row["mean"] else None,
                median=float(row["median"]) if row["median"] else None,
            )
            for row in csv.DictReader(stream)
        ]


def compare(actual, expected):
    """Allow small solver differences while checking the counts exactly."""
    errors = []
    for row, target in zip(actual, expected, strict=True):
        for key, value in target.items():
            found = row[key]
            if key in ("mean", "median") and value is not None and found is not None:
                if math.isclose(value, found, rel_tol=0, abs_tol=1e-8):
                    continue
            if found != value:
                errors.append(f"{target['method']} {key} expected {value}, got {found}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check all four empirical summaries under the output directory",
    )
    parser.add_argument("--run-name", default="paper", help="SINDy and SVISE run to check")
    parser.add_argument(
        "--with-baselines", action="store_true", help="Also include the long-trace pointwise errors"
    )
    args = parser.parse_args()
    target = reference_scores()
    try:
        rows = read_scores(OUTPUT, args.run_name) if args.verify else target
        print("Recomputed window scores" if args.verify else "Reference window scores")
        print(f"{'Method':<29} {'Count / denominator':>20} {'Rate':>7} {'Mean':>10} {'Median':>10}")
        for row in rows:
            rate = row["count"] / row["denominator"]
            scores = " ".join(
                f"{row[k]:10.6f}" if row[k] is not None else f"{'—':>10}"
                for k in ("mean", "median")
            )
            print(
                f"{row['method']:<29} {row['count']:>9,} / {row['denominator']:>8,} {rate:7.1%} {scores}"
            )
        errors = compare(rows, target)
        if args.with_baselines:
            expected = json.loads(BASELINES.read_text())["comparisons"]
            path = OUTPUT / "synthetic" / "pointwise_baseline.json"
            actual = json.loads(path.read_text())["comparisons"] if args.verify else expected
            print(f"\n{'Pointwise comparison':<46} {'RMSE':>10} {'MedAE':>10}")
            for name, metrics in expected.items():
                values = actual[name]
                print(
                    f"{name:<46} {values['rmse']:10.6f} {values['median_absolute_error_medae']:10.6f}"
                )
                for key, value in metrics.items():
                    if not math.isclose(values[key], value, rel_tol=0, abs_tol=1e-10):
                        errors.append(f"{name} {key} expected {value}, got {values[key]}")
    except (FileNotFoundError, KeyError) as error:
        parser.error(
            f"Missing study result {error}. Run without --verify to show the saved scores."
        )
    if errors:
        raise SystemExit("\n".join(errors))
    if args.verify:
        print("All selected scores and counts match the reference values.")


if __name__ == "__main__":
    main()
