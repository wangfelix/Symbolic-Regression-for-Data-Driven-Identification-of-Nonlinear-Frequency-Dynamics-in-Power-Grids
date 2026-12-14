"""Summarize the magnitudes of empirical SINDy coefficients."""

from experiments.analysis.terms import sindy_stats, write_window_stats


def main():
    write_window_stats("SINDy", sindy_stats)


if __name__ == "__main__":
    main()
