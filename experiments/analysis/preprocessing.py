"""
Paper figure: two preprocessing paths (SINDy/PySR vs SVISE) using real data from chunk 93070.

Row 1: Empirical -> Gaussian smoothed -> SINDy forward sim
Row 2: Empirical -> SVISE forward sim (with diffusion band)
"""

import argparse
import os

import matplotlib
import numpy as np

from experiments.analysis.windows import paper_window
from experiments.paths import OUTPUT

matplotlib.use("Agg")
import warnings

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

warnings.filterwarnings("ignore")


OUTPUT_DIR = OUTPUT / "figures"


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    plot()


def plot():
    t, _, omega_raw, omega_smooth, omega_sim_sindy, omega_sim_svise, row_svise = paper_window(93070)
    diff_omega = float(row_svise.get("Diffusion_Omega", np.nan))
    has_tube = np.isfinite(diff_omega) and diff_omega > 0
    if has_tube:
        std_tube = 2.0 * np.sqrt(diff_omega * t)

    # Figure
    print("Creating figure...")
    matplotlib.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "legend.fontsize": 7,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.85,
            "xtick.major.width": 0.85,
            "ytick.major.width": 0.85,
        }
    )

    c_raw = "#2196F3"
    c_smooth = "#4CAF50"
    c_sim = "#F44336"

    # Shared y-limits
    all_omega = np.concatenate([omega_raw, omega_smooth, omega_sim_sindy, omega_sim_svise])
    if has_tube:
        all_omega = np.concatenate(
            [all_omega, omega_sim_svise + std_tube, omega_sim_svise - std_tube]
        )
    ymin, ymax = np.nanmin(all_omega), np.nanmax(all_omega)
    ypad = 0.1 * (ymax - ymin)
    ylims = (ymin - ypad, ymax + ypad)

    fig = plt.figure(figsize=(10, 4.8))
    outer = fig.add_gridspec(2, 1, hspace=0.85, top=0.89, bottom=0.09, left=0.06, right=0.98)

    # Row 1: [plot] [arrow] [plot] [arrow] [plot]  — wider arrow gaps
    gs1 = outer[0].subgridspec(1, 5, width_ratios=[3, 1.5, 3, 1.5, 3], wspace=0.05)
    ax1a = fig.add_subplot(gs1[0, 0])
    ax1b = fig.add_subplot(gs1[0, 2])
    ax1c = fig.add_subplot(gs1[0, 4])

    # Row 2: [plot] [------arrow------] [plot]
    gs2 = outer[1].subgridspec(1, 5, width_ratios=[3, 1.5, 3, 1.5, 3], wspace=0.05)
    ax2a = fig.add_subplot(gs2[0, 0])
    ax2b = fig.add_subplot(gs2[0, 4])

    # Row 1: SINDy / PySR path

    # (a) Raw empirical
    ax1a.plot(t, omega_raw, color=c_raw, linewidth=0.6, alpha=0.8)
    ax1a.set_title(
        "(a) Empirical data",
    )
    ax1a.set_xlabel("Time (s)")
    ax1a.set_ylabel(r"$\omega$ (rad/s)")
    ax1a.set_xlim(0, 300)
    ax1a.set_ylim(ylims)

    # (b) Gaussian smoothed
    ax1b.plot(t, omega_smooth, color=c_smooth, linewidth=1.2)
    ax1b.set_title(
        r"(b) Smoothed ($\sigma$=15)",
    )
    ax1b.set_xlabel("Time (s)")
    ax1b.set_yticklabels([])
    ax1b.set_xlim(0, 300)
    ax1b.set_ylim(ylims)

    # (c) SINDy forward sim
    ax1c.plot(t, omega_sim_sindy, color=c_sim, linewidth=1.2, linestyle="--")
    ax1c.set_title(
        "(c) Forward simulation",
    )
    ax1c.set_xlabel("Time (s)")
    ax1c.set_yticklabels([])
    ax1c.set_xlim(0, 300)
    ax1c.set_ylim(ylims)

    # Row 2: SVISE path

    # (d) Raw empirical
    ax2a.plot(t, omega_raw, color=c_raw, linewidth=0.6, alpha=0.8)
    ax2a.set_title(
        "(d) Empirical data",
    )
    ax2a.set_xlabel("Time (s)")
    ax2a.set_ylabel(r"$\omega$ (rad/s)")
    ax2a.set_xlim(0, 300)
    ax2a.set_ylim(ylims)

    # (e) SVISE forward sim + diffusion band
    if has_tube:
        ax2b.fill_between(
            t,
            omega_sim_svise - std_tube,
            omega_sim_svise + std_tube,
            color=c_sim,
            alpha=0.15,
            label=r"Diffusion $\pm 2\sigma$",
        )
    ax2b.plot(t, omega_sim_svise, color=c_sim, linewidth=1.2, linestyle="--", label="Forward sim.")
    ax2b.set_title(
        "(e) Forward simulation",
    )
    ax2b.set_xlabel("Time (s)")
    ax2b.set_yticklabels([])
    ax2b.set_xlim(0, 300)
    ax2b.set_ylim(ylims)
    ax2b.legend(loc="upper right", framealpha=0.8)

    # Arrows
    fig.canvas.draw()  # finalize layout before reading positions

    def add_arrow(fig, ax_left, ax_right, label, sublabel=None):
        bbox_l = ax_left.get_position()
        bbox_r = ax_right.get_position()
        y_mid = (bbox_l.y0 + bbox_l.y1) / 2
        x_start = bbox_l.x1 + 0.01
        x_end = bbox_r.x0 - 0.01
        x_mid = (x_start + x_end) / 2

        arrow = FancyArrowPatch(
            (x_start, y_mid),
            (x_end, y_mid),
            transform=fig.transFigure,
            clip_on=False,
            arrowstyle="->",
            mutation_scale=14,
            color="#333",
            linewidth=1.5,
        )
        fig.patches.append(arrow)
        fig.text(
            x_mid,
            y_mid + 0.02,
            label,
            ha="center",
            va="bottom",
            fontsize=8,
            fontstyle="italic",
            transform=fig.transFigure,
        )
        if sublabel:
            fig.text(
                x_mid,
                y_mid - 0.02,
                sublabel,
                ha="center",
                va="top",
                fontsize=7,
                color="#555",
                transform=fig.transFigure,
            )

    add_arrow(fig, ax1a, ax1b, "Gaussian filtering", r"($\sigma$=15)")
    add_arrow(fig, ax1b, ax1c, "SINDy / PySR")
    add_arrow(fig, ax2a, ax2b, "SVISE", "(joint state estimation\n& equation discovery)")

    # Row labels (centered above each row)
    bbox1_l = ax1a.get_position()
    bbox1_r = ax1c.get_position()
    bbox2_l = ax2a.get_position()
    bbox2_r = ax2b.get_position()
    fig.text(
        (bbox1_l.x0 + bbox1_r.x1) / 2,
        bbox1_l.y1 + 0.08,
        "Path A: Gaussian pre-filtering + sparse regression (SINDy, PySR)",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="demibold",
        transform=fig.transFigure,
    )
    fig.text(
        (bbox2_l.x0 + bbox2_r.x1) / 2,
        bbox2_l.y1 + 0.08,
        "Path B: Variational inference on raw observations (SVISE)",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="demibold",
        transform=fig.transFigure,
    )

    # Save
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path_png = os.path.join(OUTPUT_DIR, "preprocessing_paths_chunk93070.png")
    path_pdf = os.path.join(OUTPUT_DIR, "preprocessing_paths_chunk93070.pdf")
    fig.savefig(path_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(path_pdf, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved: {path_png}")
    print(f"Saved: {path_pdf}")


if __name__ == "__main__":
    main()
