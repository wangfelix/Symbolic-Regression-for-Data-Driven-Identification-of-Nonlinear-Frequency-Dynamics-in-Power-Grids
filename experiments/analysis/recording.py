"""Plot the daily grid frequency profile, probability density and autocorrelation."""

import argparse
import json

import matplotlib
import numpy as np
import pandas as pd
from scipy import fft, stats

from experiments.empirical.data import NOMINAL_HZ, read_recording
from experiments.paths import OUTPUT

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#2196F3"
RED = "#F44336"


def autocorrelation(values, max_lag):
    """Pearson correlations of each overlapping pair of lagged slices.

    Compute the cross products in blocks with an overlap on the right. This
    gives the lag-specific normalization of np.corrcoef(x[:-k], x[k:]) without
    making thousands of passes over the full recording.
    """
    if not 0 <= max_lag <= len(values) - 2:
        raise ValueError("The longest lag needs at least two overlapping samples.")
    centered = values - np.mean(values)
    if np.ptp(centered) == 0:
        raise ValueError("A constant recording has no defined autocorrelation.")
    sizes = len(values) - np.arange(max_lag + 1)
    cross = np.zeros(max_lag + 1)
    block = min(len(values), 2**18)
    nfft = fft.next_fast_len(block + max_lag, real=True)
    for start in range(0, len(values), block):
        stop = start + block
        left = fft.rfft(centered[start:stop], nfft)
        right = fft.rfft(centered[start : stop + max_lag], nfft)
        cross += fft.irfft(np.conjugate(left) * right, nfft)[: max_lag + 1]

    def moments(trim):
        sums = centered.sum() - np.r_[0, np.cumsum(trim)]
        squares = cross[0] - np.r_[0, np.cumsum(trim**2)]
        return sums, squares - sums**2 / sizes

    before, variance_before = moments(centered[::-1][:max_lag])
    after, variance_after = moments(centered[:max_lag])
    return (cross - before * after / sizes) / np.sqrt(variance_before * variance_after)


def density(values, points):
    """Gaussian KDE with Scott's bandwidth, as in scipy.stats.gaussian_kde.

    Sort once and omit kernels more than ten bandwidths from each point to
    evaluate a year of 1 Hz measurements without a large pairwise matrix.
    """
    sample = np.sort(values)
    bandwidth = sample.std(ddof=1) * len(sample) ** (-0.2)
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("KDE needs at least two distinct finite measurements.")
    left = np.searchsorted(sample, points - 10 * bandwidth)
    right = np.searchsorted(sample, points + 10 * bandwidth)
    result = []
    for point, lo, hi in zip(points, left, right):
        distances = (sample[lo:hi] - point) / bandwidth
        np.square(distances, out=distances)
        distances *= -0.5
        result.append(np.exp(distances, out=distances).sum())
    return np.array(result) / (len(sample) * np.sqrt(2 * np.pi) * bandwidth)


def axes(title, xlabel, ylabel, left=0.13, right=0.87):
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    fig.subplots_adjust(left=left, right=right, bottom=0.2, top=0.88)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(True, alpha=0.3)
    return fig, ax


def plot_profile(hours, daily, destination):
    fig, ax = axes("Daily Profile of the Power Grid Frequency", "Hour", "f (Hz)", left=0.18)
    ax.plot(hours, daily, lw=0.4, color=BLUE, alpha=0.8)
    ax.set_xticks(np.arange(0, 25, 4))
    ax.set_xlim(0, 24)
    fig.savefig(destination)
    plt.close(fig)


def plot_acf(acf, destination):
    fig, ax = axes("Autocorrelation Function", "Lag (minutes)", "Correlation")
    ax.plot(np.arange(len(acf)) / 60, acf, lw=1, color=BLUE)
    ax.axhline(0, color="black", ls="--", alpha=0.3)
    fig.savefig(destination)
    plt.close(fig)


def plot_density(points, pdf, summary, destination):
    fig, ax = axes("Frequency Distribution", "Frequency (Hz)", "Density", right=0.82)
    (linear,) = ax.plot(points, pdf, color="green", lw=1, label="Density (linear)")
    ax.set_xlim(points[0], points[-1])
    ax.set_ylim(0, max(23, 1.08 * pdf.max()))
    other = ax.twinx()
    (log,) = other.semilogy(points, pdf, "--", color=RED, alpha=0.8, lw=1, label="Density (log)")
    other.set_ylabel("Density (log scale)")
    other.set_ylim(1e-4, max(1e2, 1.1 * pdf.max()))
    ax.legend(handles=[linear, log], loc="upper left", bbox_to_anchor=(0, 0.88), fontsize=5.5)
    label = (
        f"μ={summary['mean']:.4f} Hz, σ={summary['std']:.4f} Hz, "
        f"s={summary['skewness']:.4f}, κ={summary['pearson_kurtosis']:.4f}"
    )
    ax.text(0.5, 0.97, label, ha="center", va="top", fontsize=5, transform=ax.transAxes)
    fig.savefig(destination)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Recording to analyze")
    parser.add_argument("--date", help="Day for the profile (YYYY-MM-DD, default first valid day)")
    parser.add_argument(
        "--lag-minutes", type=int, help="Maximum lag in minutes (default up to 120)"
    )
    args = parser.parse_args()
    frequency = read_recording(args.data)["freq"]
    if frequency.first_valid_index() is None:
        parser.error("The recording contains no valid frequency measurements.")
    start = pd.Timestamp(args.date or frequency.first_valid_index()).normalize()
    # Include the sample at the next midnight to complete the daily profile.
    daily = frequency.loc[start : start + pd.Timedelta(days=1)]
    if not daily.notna().any():
        parser.error("Choose a --date with readings in your recording.")
    hours = (daily.index - start).total_seconds() / 3600
    values = frequency.dropna().to_numpy()
    if args.lag_minutes is None:
        args.lag_minutes = min(120, (len(values) - 2) // 60)
    if not 0 < args.lag_minutes * 60 <= len(values) - 2:
        parser.error("Select a positive --lag-minutes shorter than the recording.")
    acf = autocorrelation(values, args.lag_minutes * 60)
    points = np.linspace(NOMINAL_HZ - 0.15, NOMINAL_HZ + 0.15, 1000)
    pdf = density(values, points)
    summary = dict(
        n_samples=len(values),
        mean=values.mean(),
        std=values.std(ddof=1),
        skewness=stats.skew(values),
        pearson_kurtosis=stats.kurtosis(values, fisher=False),
        lag_minutes=args.lag_minutes,
        acf_last=acf[-1],
        date=str(start.date()),
    )
    directory = OUTPUT / "figures" / "recording"
    directory.mkdir(exist_ok=True, parents=True)
    with plt.rc_context(
        {
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
        }
    ):
        plot_profile(hours, daily, directory / "daily.pdf")
        plot_density(points, pdf, summary, directory / "density.pdf")
        plot_acf(acf, directory / "acf.pdf")
    report = json.dumps(summary, indent=2, allow_nan=False)
    (directory / "summary.json").write_text(report + "\n")
    print(report)
    print(f"Saved three panels to {directory}")


if __name__ == "__main__":
    main()
