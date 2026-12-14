# Running on Slurm

Submit from the repository root after activating the environment for the selected method. Use a shared filesystem for the code, input files and output directory. Set `PYTHON` to an absolute interpreter path if your scheduler does not inherit the environment. The launcher leaves the account, partition, memory and time limits to your site.

## Split windows across jobs

First count usable windows with `python -m experiments.empirical.inspect_data`. The South Korean recording has 107,059 complete windows after interpolation. Substitute the count for your own data.

```bash
sbatch --array=0-219 --mem=12G --time=48:00:00 \
  slurm/run.sh chunks 107059 sindy.empirical.run --run-name study

# After all tasks finish
python -m experiments.sindy.empirical.aggregate --run-name study
```

The example uses the original SINDy resource request. Check the memory and time of one task before submitting a large array. Each process loads the input file. For PySR, initialize Julia and run one local fit before starting parallel jobs. Limit Julia threads to the CPUs assigned to each task.

```bash
export JULIA_NUM_THREADS=4
sbatch --array=0-499 --cpus-per-task=4 \
  slurm/run.sh chunks 107059 pysr.empirical.run
sbatch --array=0-499 \
  slurm/run.sh chunks 107059 svise.empirical.run --run-name study
```

Use a contiguous array with step 1. The launcher distributes the remainder, skips empty tasks and respects each runner’s upper-bound convention. The array task minimum is treated as slot zero. Reusing an array with a different size or minimum changes the partition. Give separate runs different names. PySR puts range-named files in a shared directory, so use a separate `GRIDFREQ_OUTPUT_DIR` per independent search.

## Tune one configuration per task

```bash
sbatch --array=0-59 slurm/run.sh tune svise.empirical.tune --run-name search
sbatch --array=0-59 slurm/run.sh tune pysr.synthetic.tune --minutes 60 --run-name search
sbatch --array=0-44 slurm/run.sh tune sindy.synthetic.tune_full --run-name continuous
sbatch --array=0-59 slurm/run.sh tune svise.synthetic.full --run-name continuous --double
```

The launcher supplies the zero-based `--combo-index`. For a single job without array arguments, use `slurm/run.sh one synthetic.generate --samples 7200` or call the Python module directly. Scheduler output stays in ignored `slurm-*.out` files. No email, module system, user name or project account is embedded in the script.
