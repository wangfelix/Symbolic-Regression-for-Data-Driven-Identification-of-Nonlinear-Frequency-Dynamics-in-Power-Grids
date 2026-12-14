"""
SINDy Analysis: All Valid 5-Minute Chunks

Fits a PySINDy model (default degree 3, STLSQ threshold 1e-6)
on each valid 5-min chunk with Gaussian smoothing sigma=15.
Designed to run as part of a SLURM array job.

Usage:
    python -m experiments.sindy.empirical.run --start-chunk 0 --end-chunk 999
    python -m experiments.sindy.empirical.run  # all chunks (single node)
"""

import argparse
import datetime
import os

import numpy as np

from experiments.empirical.data import get_all_valid_chunks, load_data, prepare_data
from experiments.paths import output_path
from experiments.results import write_summary
from experiments.sindy.model import append_result, fit_window, write_header

# Configuration

SIGMA = 15
DEGREE = 3
STLSQ_THRESHOLD = 1e-06


def main():
    parser = argparse.ArgumentParser(description="SINDy analysis on all valid 5-min chunks")
    parser.add_argument("--start-chunk", type=int, default=0)
    parser.add_argument("--end-chunk", type=int, default=-1)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--degree", type=int, choices=[1, 2, 3], default=DEGREE)
    parser.add_argument(
        "--threshold", type=float, default=STLSQ_THRESHOLD, help="STLSQ sparsity threshold"
    )
    args = parser.parse_args()
    if not np.isfinite(args.threshold) or args.threshold < 0:
        parser.error("Use a finite nonnegative threshold.")
    start_time = datetime.datetime.now()
    timestamp = start_time.strftime("%Y%m%d_%H%M%S")

    # Load data
    data = load_data()
    all_chunks = get_all_valid_chunks(data)
    total_chunks = len(all_chunks)

    start = args.start_chunk
    end = args.end_chunk if args.end_chunk >= 0 else total_chunks - 1
    end = min(end, total_chunks - 1)

    if start < 0 or start > end or start >= total_chunks:
        parser.error(f"Invalid chunk range [{start}, {end}]. Total chunks: {total_chunks}")

    n_chunks = end - start + 1

    print(f"\n{'=' * 60}")
    print("SINDy ANALYSIS — ALL CHUNKS")
    print(f"{'=' * 60}")
    print(f"Sigma: {SIGMA}, Degree: {args.degree}, STLSQ threshold: {args.threshold}")
    print(f"Total valid chunks in dataset: {total_chunks}")
    print(f"Processing chunk range: [{start}, {end}] ({n_chunks} chunks)")
    print(f"{'=' * 60}\n")

    # Output directory
    results_base = output_path("empirical", "sindy")
    if args.run_name:
        results_dir = os.path.join(results_base, args.run_name)
    else:
        results_dir = os.path.join(results_base, f"run_{timestamp}")

    os.makedirs(results_dir, exist_ok=True)

    # CSV header
    csv_filename = f"chunks_{start:05d}_to_{end:05d}_{timestamp}.csv"
    csv_path = os.path.join(results_dir, csv_filename)

    write_header(csv_path, ("Chunk_Index", "Chunk_Start_Time"), args.degree)

    # Process chunks
    sim_rmse_list = []

    for i in range(start, end + 1):
        chunk_start_time, chunk_df = all_chunks[i]
        progress = i - start + 1

        if progress % 100 == 1 or progress == 1:
            print(f"\n--- Chunk {i} ({progress}/{n_chunks}) | Start: {chunk_start_time} ---")

        times, state, _ = prepare_data(chunk_df, sigma=SIGMA)
        result = fit_window(times, state, args.degree, args.threshold)

        sim_rmse_list.append(result["sim_rmse_omega"])

        if progress % 100 == 0 or progress == 1:
            print(
                f"    RMSE omega (Sim): {result['sim_rmse_omega']:.6f}"
                if not np.isnan(result["sim_rmse_omega"])
                else "    RMSE omega (Sim): nan"
            )
            print(f"    Eq omega: {result['eq_omega']}")

        append_result(csv_path, i, chunk_start_time, result)

        # Running stats every 500 chunks
        if progress % 500 == 0 or progress == n_chunks:
            valid_sim = [r for r in sim_rmse_list if not np.isnan(r)]
            mean_sim = np.mean(valid_sim) if valid_sim else float("nan")
            elapsed = (datetime.datetime.now() - start_time).total_seconds() / 60
            rate = elapsed / progress
            eta = rate * (n_chunks - progress)
            print(
                f"\n  [Progress {progress}/{n_chunks}] "
                f"Mean Sim RMSE omega: {mean_sim:.6f} | "
                f"Valid: {len(valid_sim)}/{progress} | "
                f"Elapsed: {elapsed:.1f}min | ETA: {eta:.1f}min"
            )

    # Final summary
    valid_sim = [r for r in sim_rmse_list if not np.isnan(r)]

    summary = {
        "config": {
            "sigma": SIGMA,
            "degree": args.degree,
            "stlsq_threshold": args.threshold,
            "features": ["theta", "omega"],
        },
        "chunk_range": [start, end],
        "n_chunks_processed": n_chunks,
        "n_chunks_succeeded_sim": len(valid_sim),
        "mean_sim_rmse_omega": float(np.mean(valid_sim)) if valid_sim else float("nan"),
        "std_sim_rmse_omega": float(np.std(valid_sim)) if valid_sim else float("nan"),
        "median_sim_rmse_omega": float(np.median(valid_sim)) if valid_sim else float("nan"),
        "timestamp": timestamp,
        "csv_file": csv_filename,
        "elapsed_minutes": (datetime.datetime.now() - start_time).total_seconds() / 60,
    }

    summary_path = os.path.join(results_dir, f"summary_{start:05d}_to_{end:05d}_{timestamp}.json")
    with open(summary_path, "w") as f:
        write_summary(summary, f, indent=4)

    print(f"\n{'=' * 60}")
    print(f"SINDy ANALYSIS COMPLETE — Chunks [{start}, {end}]")
    print(f"{'=' * 60}")
    print(f"Chunks processed: {n_chunks}")
    print(f"Chunks succeeded Sim: {len(valid_sim)} ({100 * len(valid_sim) / n_chunks:.1f}%)")
    print(
        f"Mean Sim RMSE omega: {summary['mean_sim_rmse_omega']:.6f} ± {summary['std_sim_rmse_omega']:.6f}"
    )
    print(f"Median Sim RMSE omega: {summary['median_sim_rmse_omega']:.6f}")
    print(f"Elapsed time: {summary['elapsed_minutes']:.1f} minutes")
    print(f"\nCSV: {csv_path}")
    print(f"Summary: {summary_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
