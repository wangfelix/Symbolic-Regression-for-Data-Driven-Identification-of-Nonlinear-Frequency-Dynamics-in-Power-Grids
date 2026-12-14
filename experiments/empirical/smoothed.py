"""Smoothed empirical targets and matched PySR and SINDy figure styling."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.empirical.data import prepare_data

SIGMA = 15


def plot_chunk(
    chunk_idx, chunk_start_time, t, omega_raw, omega_smooth, omega_sim, rmse_sim, output_dir
):
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.plot(t, omega_raw, color="#2196F3", linewidth=0.4, alpha=0.3, label="Empirical (raw)")
    ax.plot(
        t, omega_smooth, color="#4CAF50", linewidth=1.0, alpha=0.9, label="Smoothed ($\\sigma$=15)"
    )
    ax.plot(
        t, omega_sim, color="#F44336", linewidth=1.0, alpha=0.9, linestyle="--", label="Forward sim"
    )
    ax.set_xlabel("Time (s)", fontsize=7)
    ax.set_ylabel("$\\omega$ (rad/s)", fontsize=7)
    ax.set_title(f"Chunk {chunk_idx} — {chunk_start_time}", fontsize=7)
    ax.legend(loc="upper right", fontsize=5.5)
    ax.tick_params(labelsize=6)
    plt.tight_layout()
    path = os.path.join(output_dir, f"chunk_{chunk_idx:06d}.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def prepare_chunk(chunk_df, dt=1.0):
    t, state, raw = prepare_data(chunk_df, dt, sigma=SIGMA)
    return t, raw, state[:, 1], state[:, 0]
