# Reproduce the synthetic experiments

Use the [base environment](../README.md#installation) for the first three steps. They use the included synthetic trajectories and identified equations. Run the commands from the repository root in the same shell.

| Experiment | What you can check |
| --- | --- |
| [SVISE](#1-replay-the-svise-equation) | Convert the identified equation to physical units and simulate it over one hour. |
| [SINDy](#2-repeat-the-sindy-parameter-search) | Fit 45 configurations to that same hour and compare the results with the saved runs. |
| [PySR](#3-expand-the-pysr-equations) | Expand the saved expressions for five-minute and hourly windows and summarize their simulation errors. |
| [New experiments](#fit-models-to-generated-data) | Generate noisy and noiseless trajectories and train any of the three methods. |

## 1. Replay the SVISE equation

The [one-hour trajectory](../reference/synthetic/noisy_hour.csv) contains 3,600 samples of angular frequency deviation ω and phase θ. Use a separate output directory for these experiments.

```bash
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/reproduction"
export GRIDFREQ_SYNTHETIC_DIR="$GRIDFREQ_OUTPUT_DIR/synthetic/paper_hour"
python -m experiments.synthetic.paper_hour
```

The command converts [SVISE configuration 23](../reference/synthetic/svise_combo_023.json) to physical units, integrates the equation from the first observed state and writes `synthetic_with_wiener.npz` for the next step.

| Quantity | Expected value |
| --- | ---: |
| Coefficient of ω | −0.009471 |
| Coefficient of θ | −0.000018 |
| RMSE of ω | 0.081937 rad/s |
| Peak absolute ω | 0.450806 rad/s |

The simulation exceeds the stability limit of 0.4 rad/s, so `sim_status` is `diverged`. The command checks both the recovered coefficients and the simulation outcome. The simulation demonstrates why coefficient accuracy and trajectory stability are evaluated separately.

## 2. Repeat the SINDy parameter search

Use the NPZ from step 1 to fit models with different smoothing widths, polynomial degrees and sparsity thresholds.

```bash
python -m experiments.sindy.synthetic.tune_full --run-name one_hour
python -m experiments.synthetic.aggregate_full --model sindy --run-dir "$GRIDFREQ_OUTPUT_DIR/synthetic/sindy/tuning_full/one_hour" --csv
```

Compare `summary_sindy.csv` in the run directory with the [saved SINDy search](../reference/synthetic/sindy_hour_search.csv). Match configurations by `combo`. Of the 45 configurations, 37 produced stable simulations. Configuration 35 had the lowest stable RMSE of ω, approximately 0.053169 rad/s.

Check the status before ranking the errors. A trajectory may cross the stability limit or the numerical solver may stop before the end of the hour. In either case, the simulation is excluded from the stable set.

## 3. Expand the PySR equations

The synthetic results tables contain the equations PySR identified from noiseless trajectories. These commands use the saved expressions and their simulation errors. They run without Julia.

```bash
python -m experiments.restore --dataset synthetic
python -m experiments.pysr.synthetic.recompute --minutes 5
python -m experiments.pysr.synthetic.recompute --minutes 60
```

Each command writes `results_recomputed_coefs.csv` and `coefficient_stats.csv` under `$GRIDFREQ_OUTPUT_DIR/synthetic/pysr/noiseless_<minutes>min/`. The variable `x0` denotes θ and `x1` denotes ω. Coefficient statistics omit terms that are absent from an equation.

| Window | Equations | Completed simulations | Within both RMSE limits |
| --- | ---: | ---: | ---: |
| 5 minutes | 4,000 | 3,983 | 3,930 |
| 60 minutes | 720 | 709 | 700 |

The error limits are 1 rad/s for ω and 10 rad for θ. The [run records](../reference/README.md#synthetic-experiments) include the PySR settings and the individual SINDy and SVISE search results.

## Fit models to generated data

The [swing equation tutorial](tutorial.md#simulate-the-linear-swing-equation) gives the 1D-L-KM equations, parameters and Euler–Maruyama update. It fits one continuous hour using the published control coefficients. To run the windowed experiments below, use the [saved Model 2 parameters](../reference/synthetic/ground_truth_params.json) and a fresh output directory.

```bash
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/simulations"
export GRIDFREQ_SYNTHETIC_DIR="$GRIDFREQ_OUTPUT_DIR/synthetic/data"
python -m experiments.synthetic.generate --samples 7200 --seed 42
```

Two hours give 24 five-minute windows or two hourly windows. Use a fresh directory for each generated dataset. The [input format](data.md#simulated-trajectories) also supports your own simulated trajectories.

The examples below fit the first four five-minute windows of the noisy trajectory. They use shorter training budgets for PySR and SVISE. Remove `--niter` and `--epochs` to use the standard budgets.

### SINDy

```bash
python -m experiments.sindy.synthetic.run --run-name demo --end-chunk 3
python -m experiments.sindy.synthetic.aggregate --run-name demo
```

Look for `aggregated_summary.json` in `synthetic/sindy/noisy_5min/demo/` under the output directory. With these settings, two of the four simulations are stable and their mean RMSE is approximately 0.025800 rad/s.

### PySR

```bash
python -m pip install -r requirements/pysr.txt
python -m experiments.pysr.synthetic.run --noisy --end-chunk 4 --niter 5 --seed 42
python -m experiments.pysr.aggregate --synthetic --noisy
python -m experiments.pysr.synthetic.recompute --noisy
```

PySR uses an exclusive end index. Use `--noisy` at each step to keep the input and results directory consistent. The first run may download and compile Julia packages. See the [Julia setup](commands.md#julia-environment) for the pinned environment.

### SVISE

```bash
python -m pip install -r requirements/svise.txt
python -m experiments.svise.synthetic.run --run-name demo --end-chunk 3 --epochs 300 --seed 42
python -m experiments.svise.synthetic.aggregate --run-name demo --scaled
```

`--scaled` evaluates the identified equations in the centered coordinates used for training and writes `aggregated_summary_scaled.json`. Without that flag, the evaluator uses the rounded physical coefficients and writes `aggregated_summary.json`. Rounding can substantially change the drift when phase offsets are large.

### Change the experiment

- For hourly windows, pass `--minutes 60` throughout fitting, aggregation and PySR recomputation. Omit the end index to fit all complete windows.
- For noiseless PySR, omit `--noisy` throughout. For noiseless SVISE, use `--noiseless` and `experiments.svise.synthetic.aggregate_noiseless`. SINDy has a separate hourly [noiseless runner](../experiments/sindy/synthetic/noiseless.py).
- For more data, choose another output directory and increase `--samples`. The default is 30 days. The [command reference](commands.md) lists the available inputs, model settings and output paths.
