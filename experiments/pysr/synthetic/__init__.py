"""PySR on simulated traces, using noiseless input by default."""

from experiments.paths import OUTPUT


def add_trace_options(parser):
    parser.add_argument("--minutes", type=int, choices=[5, 60], default=5)
    parser.add_argument("--noisy", action="store_true", help="Use the trace with Wiener noise")


def results_dir(args):
    kind = "noisy" if args.noisy else "noiseless"
    return OUTPUT / "synthetic" / "pysr" / f"{kind}_{args.minutes}min"
