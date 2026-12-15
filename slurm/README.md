# Running experiments on Slurm

Run `sbatch` from the repository root with the [environment for your method](../README.md#installation) active. The code, inputs and output directory must be accessible to every job. If the scheduler does not inherit your environment, set `PYTHON` to the absolute path of the Python interpreter.

## Split windows across jobs

This example generates two hours of synthetic data and distributes 24 five-minute windows over four jobs.

```bash
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/parallel"
export GRIDFREQ_SYNTHETIC_DIR="$GRIDFREQ_OUTPUT_DIR/synthetic/data"
python -m experiments.synthetic.generate --samples 7200
sbatch --array=0-3 slurm/run.sh chunks 24 sindy.synthetic.run --run-name demo
```

After all four jobs finish, run the aggregation once.

```bash
python -m experiments.sindy.synthetic.aggregate --run-name demo
```

For [your own measurements](../docs/tutorial.md), use the number of complete windows reported by `python -m experiments.empirical.inspect_data` after interpolation. For example, the following commands process 24 windows of measurements.

```bash
sbatch --array=0-3 slurm/run.sh chunks 24 sindy.empirical.run --run-name first
sbatch --array=0-3 slurm/run.sh chunks 24 svise.empirical.run --run-name first --seed 42
sbatch --array=0-3 slurm/run.sh chunks 24 pysr.empirical.run --seed 42
```

Use a contiguous array with step 1. The launcher calculates the start and end indices for each method and skips empty tasks. Keep the array bounds unchanged when retrying individual tasks. Use one run name per set of SINDy or SVISE jobs and a separate `GRIDFREQ_OUTPUT_DIR` for each independent PySR search.

Each process loads the input file. Measure memory use and runtime on one task before submitting a large array. For PySR, initialize Julia with a local training run first and keep `JULIA_NUM_THREADS` within the number of CPUs per task.

## Tune one configuration per task

The following examples use the synthetic inputs from the first step. Install the dependencies for the selected method before submitting its jobs.

```bash
sbatch --array=0-59 slurm/run.sh tune svise.synthetic.tune --run-name search
sbatch --array=0-59 slurm/run.sh tune pysr.synthetic.tune --minutes 60 --run-name search
sbatch --array=0-44 slurm/run.sh tune sindy.synthetic.tune_full --run-name continuous
sbatch --array=0-59 slurm/run.sh tune svise.synthetic.full --run-name continuous --double
```

The launcher supplies the zero-based `--combo-index`. Use `slurm/run.sh --help` for the three launch modes and the [command reference](../docs/commands.md) for the arguments passed to each module.
