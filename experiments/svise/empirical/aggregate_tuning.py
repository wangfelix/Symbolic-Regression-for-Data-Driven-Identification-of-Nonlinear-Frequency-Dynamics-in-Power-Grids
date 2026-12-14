import argparse
import os
import shutil

import pandas as pd

from experiments.paths import output_path
from experiments.search import tuning_results


def main():
    parser = argparse.ArgumentParser(
        description="Aggregates parallel SLURM array hyperparameter tuning runs."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        required=True,
        help="Folder name inside outputs/empirical/svise/tuning, e.g. study",
    )
    args = parser.parse_args()

    results_dir = output_path("empirical", "svise", "tuning", args.run_name)
    combined_df, _ = tuning_results(results_dir, first_label=1)

    # Save master CSV
    master_csv_path = os.path.join(results_dir, f"hp_tuning_{args.run_name}_all.csv")
    combined_df.to_csv(master_csv_path, index=False)
    print(f"Generated master CSV at: {master_csv_path}")

    # Find best model evaluating strictly empirical Mean_RMSE_Omega instead of the volatile Neural ELBO Loss
    if "Mean_RMSE_Omega" in combined_df.columns and "Mean_Loss" in combined_df.columns:
        combined_df["Mean_RMSE_Omega"] = pd.to_numeric(
            combined_df["Mean_RMSE_Omega"], errors="coerce"
        )
        combined_df["Mean_Loss"] = pd.to_numeric(combined_df["Mean_Loss"], errors="coerce")

        # Exclude extreme ELBO losses before ranking by GP error.
        mask = (combined_df["Mean_Loss"] > -50000) & (combined_df["Mean_Loss"] < 50000)

        # Only consider chunks that reliably succeeded (e.g., > 50% success rate to avoid statistical flukes)
        if "Num_Success" in combined_df.columns and "Num_Total" in combined_df.columns:
            combined_df["Num_Success"] = pd.to_numeric(combined_df["Num_Success"], errors="coerce")
            combined_df["Num_Total"] = pd.to_numeric(combined_df["Num_Total"], errors="coerce")
            mask = mask & (combined_df["Num_Success"] > (combined_df["Num_Total"] * 0.5))

        valid_df = combined_df[mask & combined_df.Mean_RMSE_Omega.notna()]

        if len(valid_df) == 0:
            valid_df = combined_df.dropna(subset=["Mean_RMSE_Omega"])
            if valid_df.empty:
                raise ValueError("No tuning configuration has a finite RMSE.")
            print("No configuration met the success and loss filters. Ranking available errors.")

        best_row = valid_df.loc[valid_df["Mean_RMSE_Omega"].idxmin()]

        print("\n" + "=" * 60)
        print("BEST OVERALL HYPERPARAMETER COMBINATION (Minimum Valid RMSE)")
        print("=" * 60)
        print(best_row)
        print("=" * 60)

        # Array jobs also save a JSON configuration for each task.
        task_idx = int(best_row["Task_ID"])
        json_path = os.path.join(results_dir, f"combo_{task_idx:03d}.json")
        if os.path.exists(json_path):
            best_json_path = os.path.join(results_dir, "best_overall.json")
            shutil.copy(json_path, best_json_path)
            print(f"\nCopied the best model JSON configuration to:\n{best_json_path}")
    else:
        print("Mean_Loss column not found in merged CSV. Cannot determine best model.")


if __name__ == "__main__":
    main()
