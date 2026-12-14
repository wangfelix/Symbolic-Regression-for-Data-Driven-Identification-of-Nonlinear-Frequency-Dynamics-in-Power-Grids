"""
SINDy Analysis: All Active 1-Hour Chunks from Synthetic Noiseless Data.

Fits a PySINDy model (PolynomialLibrary degree=1, STLSQ threshold=1e-10)
on each active 1-hour chunk from the synthetic noiseless dataset.
No smoothing is applied since the data is noiseless.

Designed for SLURM array jobs.

Usage:
    python -m experiments.sindy.synthetic.noiseless --start-chunk 0 --end-chunk 99
    python -m experiments.sindy.synthetic.noiseless  # all chunks
"""

import argparse
import datetime
import os

import numpy as np

from experiments.paths import output_path
from experiments.results import write_summary
from experiments.sindy.model import append_result, fit_window, write_header
from experiments.synthetic.data import load_synthetic_data, prepare_synthetic_chunk, trace_path

# Configuration

DEGREE = 1
STLSQ_THRESHOLD = 1e-10

# Chunk configuration (same as SVISE 1h script)
CHUNK_SIZE = 3600  # 1 hour at 1s resolution

# Filter threshold for dead chunks
MIN_OMEGA_STD = 1e-4


def main():
    parser = argparse.ArgumentParser(
        description="SINDy analysis on all active synthetic 1-hour chunks"
    )
    parser.add_argument(
        "--start-chunk",
        type=int,
        default=0,
        help="Start chunk index (inclusive, 0-indexed into active chunks)",
    )
    parser.add_argument(
        "--end-chunk", type=int, default=-1, help="End chunk index (inclusive). -1 = last chunk."
    )
    parser.add_argument("--run-name", type=str, default=None, help="Custom name for the run folder")
    args = parser.parse_args()

    start_time = datetime.datetime.now()
    timestamp = start_time.strftime("%Y%m%d_%H%M%S")

    # Load synthetic data
    data_path = trace_path(noisy=False)

    all_chunks = load_synthetic_data(data_path, CHUNK_SIZE, MIN_OMEGA_STD)
    total_chunks = len(all_chunks)

    # Determine chunk range
    start = args.start_chunk
    end = args.end_chunk if args.end_chunk >= 0 else total_chunks - 1
    end = min(end, total_chunks - 1)

    if start > end or start >= total_chunks:
        print(f"Error: Invalid chunk range [{start}, {end}]. Total active chunks: {total_chunks}")
        return

    n_chunks = end - start + 1

    print(f"\n{'=' * 60}")
    print("SINDy ANALYSIS — SYNTHETIC NOISELESS (1-HOUR CHUNKS)")
    print(f"{'=' * 60}")
    print(f"Degree: {DEGREE}, STLSQ threshold: {STLSQ_THRESHOLD}")
    print("No smoothing (noiseless data)")
    print(f"Chunk size: {CHUNK_SIZE} samples (1 hour)")
    print(f"Total active chunks: {total_chunks}")
    print(f"Processing chunk range: [{start}, {end}] ({n_chunks} chunks)")
    print(f"{'=' * 60}\n")

    # Output directory
    results_base = output_path("synthetic", "sindy", "noiseless_60min")
    if args.run_name:
        results_dir = os.path.join(results_base, args.run_name)
    else:
        results_dir = os.path.join(results_base, f"run_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)

    # CSV header
    csv_filename = f"chunks_{start:05d}_to_{end:05d}_{timestamp}.csv"
    csv_path = os.path.join(results_dir, csv_filename)

    write_header(csv_path, ("Active_Chunk_Index", "Original_Chunk_Index"), DEGREE)

    # Process chunks
    sim_rmse_list = []

    for i in range(start, end + 1):
        chunk = all_chunks[i]
        orig_idx = chunk["chunk_index"]
        progress = i - start + 1

        if progress % 100 == 1 or progress == 1:
            print(f"\n--- Active chunk {i} (orig #{orig_idx}) ({progress}/{n_chunks}) ---")

        times, state, _ = prepare_synthetic_chunk(chunk)
        result = fit_window(times, state, DEGREE, STLSQ_THRESHOLD)

        sim_rmse_list.append(result["sim_rmse_omega"])

        if progress % 100 == 0 or progress == 1:
            print(
                f"    RMSE omega (Sim): {result['sim_rmse_omega']:.6f}"
                if not np.isnan(result["sim_rmse_omega"])
                else "    RMSE omega (Sim): nan"
            )
            print(f"    Eq omega: {result['eq_omega']}")

        append_result(csv_path, i, orig_idx, result)

        # Running stats every 100 chunks
        if progress % 100 == 0 or progress == n_chunks:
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
            "degree": DEGREE,
            "stlsq_threshold": STLSQ_THRESHOLD,
            "smoothing": "none (noiseless data)",
            "features": ["theta", "omega"],
            "chunk_size": CHUNK_SIZE,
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
    print(f"SINDy ANALYSIS COMPLETE — Synthetic Noiseless 1h [{start}, {end}]")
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
