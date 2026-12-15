# Running experiments on Slurm

If you use `sbatch`, make sure the correct environment for your regression method is active. If the scheduler does not inherit your environment, set `PYTHON` to the absolute path of the Python interpreter.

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

For your own measurements, use the number of complete windows reported by `python -m experiments.empirical.inspect_data` after interpolation. For example, the following commands process 24 windows of measurements.

```bash
sbatch --array=0-3 slurm/run.sh chunks 24 sindy.empirical.run --run-name first
sbatch --array=0-3 slurm/run.sh chunks 24 svise.empirical.run --run-name first --seed 42
sbatch --array=0-3 slurm/run.sh chunks 24 pysr.empirical.run --seed 42
```


For more information on the scripts and arguments, use `slurm/run.sh --help` and the [command reference](../docs/commands.md).
