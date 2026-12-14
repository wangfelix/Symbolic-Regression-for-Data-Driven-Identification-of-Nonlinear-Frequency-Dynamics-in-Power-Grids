"""Summarize the magnitudes of empirical SVISE coefficients."""

from experiments.analysis.terms import svise_stats, write_window_stats


def main():
    write_window_stats("SVISE", svise_stats)


if __name__ == "__main__":
    main()
