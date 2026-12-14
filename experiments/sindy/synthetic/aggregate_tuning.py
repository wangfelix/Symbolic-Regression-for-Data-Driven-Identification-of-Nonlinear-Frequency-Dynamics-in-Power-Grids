"""
Aggregate results from SINDy hyperparameter tuning on synthetic data.

Reads all per-combo CSV files from outputs/synthetic/sindy/tuning_<minutes>min/<run-name>/,
merges them into a single master CSV, identifies the best hyperparameter
combination by minimum Mean_RMSE_Omega, and saves an aggregated summary.

Works for both 5-min and 1-hour chunk results via --minutes.

Usage:
    python -m experiments.sindy.synthetic.aggregate_tuning --run-name study
    python -m experiments.sindy.synthetic.aggregate_tuning --run-name study --minutes 60
"""

import argparse
import datetime
import os
import shutil

import numpy as np
import pandas as pd

from experiments.paths import output_path
from experiments.results import write_summary
from experiments.search import tuning_results


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate parallel SLURM array SINDy synthetic HP tuning runs."
    )
    parser.add_argument(
        "--run-name", type=str, required=True, help="Folder name inside results dir, e.g. study"
    )
    parser.add_argument(
        "--minutes", type=int, choices=[5, 60], default=5, help="Window length (default 5 minutes)"
    )
    args = parser.parse_args()

    results_dir = os.path.join(
        output_path("synthetic", "sindy", f"tuning_{args.minutes}min"), args.run_name
    )
    combined_df, empty_count = tuning_results(results_dir, first_label=0)

    # Save master CSV
    master_csv_path = os.path.join(
        results_dir, f"sindy_synthetic_hp_tuning_{args.run_name}_all.csv"
    )
    combined_df.to_csv(master_csv_path, index=False)
    print(f"Generated master CSV at: {master_csv_path}")
    print(f"Total combos in master CSV: {len(combined_df)}")

    # Convert numeric columns
    numeric_cols = [
        "Mean_RMSE_Omega",
        "Median_RMSE_Omega",
        "Std_RMSE_Omega",
        "Mean_RMSE_Theta",
        "Mean_RMSE_Total",
        "Num_Success",
        "Num_Total",
    ]
    for col in numeric_cols:
        if col in combined_df.columns:
            combined_df[col] = pd.to_numeric(combined_df[col], errors="coerce")

    # Find best combo
    # Filter: must have >50% success rate to avoid statistical flukes
    mask = pd.Series(True, index=combined_df.index)

    if "Num_Success" in combined_df.columns and "Num_Total" in combined_df.columns:
        mask = mask & (combined_df["Num_Success"] > (combined_df["Num_Total"] * 0.5))

    # Filter NaN RMSE values
    if "Mean_RMSE_Omega" in combined_df.columns:
        mask = mask & combined_df["Mean_RMSE_Omega"].notna()
        mask = mask & np.isfinite(combined_df["Mean_RMSE_Omega"])

    valid_df = combined_df[mask]

    if len(valid_df) == 0:
        print("Warning: No combos passed the success-rate filter. Using all combos.")
        valid_df = combined_df[
            combined_df["Mean_RMSE_Omega"].notna() & np.isfinite(combined_df["Mean_RMSE_Omega"])
        ]

    if len(valid_df) == 0:
        print("No valid results to aggregate.")
        return

    best_row = valid_df.loc[valid_df["Mean_RMSE_Omega"].idxmin()]

    # Print summary
    print(f"\n{'=' * 70}")
    print(f"SINDy SYNTHETIC HP TUNING — AGGREGATED RESULTS ({len(combined_df)} COMBOS)")
    print(f"{'=' * 70}")
    print(f"Results directory: {results_dir}")
    print(f"Combos with >50% success rate: {len(valid_df)}/{len(combined_df)}")
    if empty_count > 0:
        print(f"Empty combo files (no results): {empty_count}")

    # Overall RMSE statistics across all valid combos
    print("\nMean_RMSE_Omega across all valid combos:")
    print(f"  Best:   {valid_df['Mean_RMSE_Omega'].min():.6f}")
    print(f"  Worst:  {valid_df['Mean_RMSE_Omega'].max():.6f}")
    print(f"  Mean:   {valid_df['Mean_RMSE_Omega'].mean():.6f}")
    print(f"  Median: {valid_df['Mean_RMSE_Omega'].median():.6f}")

    print(f"\n{'=' * 70}")
    print("BEST HYPERPARAMETER COMBINATION (Minimum Mean_RMSE_Omega)")
    print(f"{'=' * 70}")
    print(f"  Combo Index:        {int(best_row.get('Combo_Index', -1))}")
    if "Sigma" in best_row:
        print(f"  Sigma:              {best_row['Sigma']}")
    if "Degree" in best_row:
        print(f"  Degree:             {int(best_row['Degree'])}")
    if "Threshold" in best_row:
        print(f"  Threshold:          {best_row['Threshold']}")
    print(f"  Mean RMSE Omega:    {best_row['Mean_RMSE_Omega']:.6f}")
    if "Median_RMSE_Omega" in best_row:
        print(f"  Median RMSE Omega:  {best_row['Median_RMSE_Omega']:.6f}")
    if "Std_RMSE_Omega" in best_row:
        print(f"  Std RMSE Omega:     {best_row['Std_RMSE_Omega']:.6f}")
    if "Mean_RMSE_Theta" in best_row:
        print(f"  Mean RMSE Theta:    {best_row['Mean_RMSE_Theta']:.6f}")
    if "Mean_RMSE_Total" in best_row:
        print(f"  Mean RMSE Total:    {best_row['Mean_RMSE_Total']:.6f}")
    if "Num_Success" in best_row and "Num_Total" in best_row:
        pct = best_row["Num_Success"] / best_row["Num_Total"] * 100
        print(
            f"  Success Rate:       {int(best_row['Num_Success'])}/{int(best_row['Num_Total'])} ({pct:.1f}%)"
        )
    print(f"{'=' * 70}")

    # Top-10 table
    top10 = valid_df.nsmallest(10, "Mean_RMSE_Omega")
    print("\nTop-10 Combos by Mean_RMSE_Omega:")
    print(
        f"{'Rank':<6}{'Combo':<8}{'Sigma':<8}{'Degree':<8}{'Threshold':<14}{'Mean_RMSE':<14}{'Median_RMSE':<14}{'Success':<10}"
    )
    print("-" * 82)
    for rank, (_, row) in enumerate(top10.iterrows(), 1):
        sigma = row.get("Sigma", "?")
        degree = int(row.get("Degree", 0))
        threshold = row.get("Threshold", "?")
        mean_rmse = row["Mean_RMSE_Omega"]
        median_rmse = row.get("Median_RMSE_Omega", float("nan"))
        n_success = int(row.get("Num_Success", 0))
        n_total = int(row.get("Num_Total", 0))
        combo_idx = int(row.get("Combo_Index", -1))

        # Format threshold nicely
        if isinstance(threshold, float):
            threshold_str = f"{threshold:.1e}"
        else:
            threshold_str = str(threshold)

        print(
            f"{rank:<6}{combo_idx:<8}{sigma:<8}{degree:<8}{threshold_str:<14}{mean_rmse:<14.6f}{median_rmse:<14.6f}{n_success}/{n_total}"
        )

    # Bottom-10 table (worst combos)
    bottom10 = valid_df.nlargest(10, "Mean_RMSE_Omega")
    print("\nBottom-10 Combos by Mean_RMSE_Omega (worst):")
    print(
        f"{'Rank':<6}{'Combo':<8}{'Sigma':<8}{'Degree':<8}{'Threshold':<14}{'Mean_RMSE':<14}{'Median_RMSE':<14}{'Success':<10}"
    )
    print("-" * 82)
    for rank, (_, row) in enumerate(bottom10.iterrows(), 1):
        sigma = row.get("Sigma", "?")
        degree = int(row.get("Degree", 0))
        threshold = row.get("Threshold", "?")
        mean_rmse = row["Mean_RMSE_Omega"]
        median_rmse = row.get("Median_RMSE_Omega", float("nan"))
        n_success = int(row.get("Num_Success", 0))
        n_total = int(row.get("Num_Total", 0))
        combo_idx = int(row.get("Combo_Index", -1))

        if isinstance(threshold, float):
            threshold_str = f"{threshold:.1e}"
        else:
            threshold_str = str(threshold)

        print(
            f"{rank:<6}{combo_idx:<8}{sigma:<8}{degree:<8}{threshold_str:<14}{mean_rmse:<14.6f}{median_rmse:<14.6f}{n_success}/{n_total}"
        )

    # Copy best JSON
    task_id = int(best_row.get("Task_ID", best_row.get("Combo_Index", -1)))
    json_src = os.path.join(results_dir, f"combo_{task_id:03d}.json")
    if os.path.exists(json_src):
        best_json_dst = os.path.join(results_dir, "best_overall.json")
        shutil.copy(json_src, best_json_dst)
        print(f"\nCopied best combo JSON to: {best_json_dst}")

    # Save aggregated summary
    summary = {
        "run_name": args.run_name,
        "results_dir": results_dir,
        "total_combos": int(len(combined_df)),
        "empty_combos": empty_count,
        "valid_combos_above_50pct_success": int(len(valid_df)),
        "best_combo": {
            "combo_index": int(best_row.get("Combo_Index", -1)),
            "sigma": int(best_row.get("Sigma", 0)) if pd.notna(best_row.get("Sigma")) else None,
            "degree": int(best_row.get("Degree", 0)) if pd.notna(best_row.get("Degree")) else None,
            "threshold": float(best_row.get("Threshold", 0))
            if pd.notna(best_row.get("Threshold"))
            else None,
            "mean_rmse_omega": float(best_row["Mean_RMSE_Omega"]),
            "median_rmse_omega": float(best_row.get("Median_RMSE_Omega", float("nan"))),
            "std_rmse_omega": float(best_row.get("Std_RMSE_Omega", float("nan"))),
            "mean_rmse_theta": float(best_row.get("Mean_RMSE_Theta", float("nan"))),
            "mean_rmse_total": float(best_row.get("Mean_RMSE_Total", float("nan"))),
            "num_success": int(best_row.get("Num_Success", 0)),
            "num_total": int(best_row.get("Num_Total", 0)),
        },
        "rmse_omega_stats_across_combos": {
            "min": float(valid_df["Mean_RMSE_Omega"].min()),
            "max": float(valid_df["Mean_RMSE_Omega"].max()),
            "mean": float(valid_df["Mean_RMSE_Omega"].mean()),
            "median": float(valid_df["Mean_RMSE_Omega"].median()),
            "std": float(valid_df["Mean_RMSE_Omega"].std()),
        },
        "timestamp": datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
    }

    summary_path = os.path.join(results_dir, "aggregated_summary.json")
    with open(summary_path, "w") as f:
        write_summary(summary, f, indent=4)
    print(f"Aggregated summary saved to: {summary_path}")
    print(f"Master CSV saved to: {master_csv_path}")


if __name__ == "__main__":
    main()
