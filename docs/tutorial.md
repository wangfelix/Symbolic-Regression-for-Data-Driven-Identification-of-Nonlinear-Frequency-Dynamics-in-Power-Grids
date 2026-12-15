# Run the models and reproduce the results

[Install the base packages](../README.md#installation), then choose a starting point. Run the commands in the same shell from the repository root.

- [Try the one-hour simulation](#create-synthetic-data-using-the-linear-swing-equation) to see how noise affects the identified equation.
- [Use your own dataset](#fit-your-own-dataset) to identify equations from frequency measurements.
- [Reproduce the synthetic results](#reproduce-the-synthetic-results) or [inspect the measurement scores](#inspect-the-measurement-results) with the base packages.

## Create Synthetic Data Using the Linear Swing Equation

The [paper](https://doi.org/10.1145/3861130.3861150) uses a one-dimensional linear Kramers–Moyal model (1D-L-KM). The state variables are angular frequency deviation ω and phase θ. The coefficients of ω and θ describe primary and secondary frequency control, respectively.

$$
\begin{aligned}
  \mathrm{d}\theta_t &= \omega_t\,\mathrm{d}t,\\
  \mathrm{d}\omega_t &= \left(-9.07 \times 10^{-3}\omega_t - 1.52 \times 10^{-5}\theta_t + P_0(t)\right)\mathrm{d}t
                       + \epsilon\,\mathrm{d}W_t.
\end{aligned}
$$

### 1. Generate one hour

Simulate two trajectories from the same initial state with the Euler–Maruyama method. One includes Wiener noise and the other is noiseless. The generator also saves a CSV so you can [try the measurement scripts](#fit-your-own-dataset).

```bash
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/tutorial"
export GRIDFREQ_SYNTHETIC_DIR="$GRIDFREQ_OUTPUT_DIR/synthetic/data"
export GRIDFREQ_NOMINAL_HZ=60
python -m experiments.synthetic.generate --paper-coefficients --samples 3600 --seed 42 --example-csv
```

Each trajectory contains 3,600 samples at 1 Hz. Look for the [two NPZ files and simulation parameters](data.md#synthetic-dataset) alongside `example.csv` in `$GRIDFREQ_SYNTHETIC_DIR`.

<details>
<summary>Simulation parameters and Euler–Maruyama update</summary>

The power mismatch $P_0(t)$ stays constant during the first hour and changes sign every six hours. Both trajectories start at θ ≈ 0.049671 rad and ω ≈ −0.013826 rad/s with seed 42. The [generator](../experiments/synthetic/generate.py) uses the paper's control coefficients and the [saved forcing and noise amplitudes](../reference/synthetic/ground_truth_params.json).

| Parameter | Value in this example | Key in `ground_truth_params.json` |
| --- | --- | --- |
| Primary control $c_\omega$ | $-9.07 \times 10^{-3}\,\mathrm{s}^{-1}$ | `c_1` |
| Secondary control $c_\theta$ | $-1.52 \times 10^{-5}\,\mathrm{s}^{-2}$ | `c_2`, equal to `c_1 * c_2_decay` |
| Power mismatch $P_0$ | $+0.00554890484189234\,\mathrm{rad}\,\mathrm{s}^{-2}$ | `Delta_P` |
| Noise amplitude $\epsilon$ | $0.01093323206373685\,\mathrm{rad}\,\mathrm{s}^{-3/2}$ for the noisy trace, zero for the noiseless trace | `epsilon` |
| Time step $\Delta t$ | $1\,\mathrm{s}$ | `delta_t` |

The [Euler–Maruyama integrator](../experiments/synthetic/model.py) advances both variables from the same state at step $n$. The Wiener increment is $\Delta W_n = \sqrt{\Delta t}\, Z_n$, where each $Z_n$ is an independent standard normal draw.

$$
\begin{aligned}
  \theta_{n+1} &= \theta_n + \omega_n\,\Delta t,\\
  \omega_{n+1} &= \omega_n + \left(c_\omega\omega_n + c_\theta\theta_n + P_0\right)\Delta t
                   + \epsilon\sqrt{\Delta t}\, Z_n.
\end{aligned}
$$

Noise enters the ω equation directly and affects θ through integration. The CSV stores the noisy trajectory in Hz using $f = 60 + \omega/(2\pi)$.

</details>

### 2. Recover the control coefficients with SINDy

Use `--sigma 0` to identify the equation directly from the simulated states. Run SINDy first on the noiseless trajectory and then on the noisy trajectory.

```bash
python -m experiments.sindy.synthetic.full --samples 3600 --sigma 0 --noiseless
python -m experiments.sindy.synthetic.full --samples 3600 --sigma 0
```

Compare `Coeff_Omega` and `Coeff_Theta` in the two JSON summaries under `$GRIDFREQ_OUTPUT_DIR/synthetic/sindy/full/`. The noiseless filename starts with `summary_noiseless_`.

| Coefficient | Generating equation | Identified without noise | Identified with noise |
| --- | ---: | ---: | ---: |
| $c_\omega$ (s⁻¹) | −0.00907000 | −0.00910376 | −0.00404986 |
| $c_\theta$ (s⁻²) | −0.0000152000 | −0.0000152694 | −0.0000085818 |

SINDy recovers both coefficients within 0.5% on the noiseless trace. With noise, both estimates retain the correct sign and decrease in magnitude.

<details>
<summary>Why both summaries report <code>diverged</code></summary>

The forward simulation check flags trajectories when the magnitude of ω exceeds 0.4 rad/s. Even the noiseless input reaches 0.473 rad/s. Compare the coefficients above to assess how well SINDy identified the equation.

</details>

### 3. Try PySR or SVISE on the noisy hour

<details>
<summary>PySR</summary>

Use `--noisy` throughout to run a new search on the noisy trace. The first run may download Julia packages. See [Julia setup](commands.md#julia-environment) for the pinned versions.

```bash
python -m pip install -r requirements/pysr.txt
python -m experiments.pysr.synthetic.run --minutes 60 --noisy --seed 42
python -m experiments.pysr.aggregate --synthetic --minutes 60 --noisy
python -m experiments.pysr.synthetic.recompute --minutes 60 --noisy
```

Read `omega_coef` and `theta_coef` in `synthetic/pysr/noisy_60min/results_recomputed_coefs.csv` under the output directory. An empty coefficient indicates an absent term.

</details>

<details>
<summary>SVISE</summary>

Run configuration 23 on the newly generated hour. The [saved SVISE result](#replay-the-svise-equation) uses a different realization of the Wiener process.

```bash
python -m pip install -r requirements/svise.txt
python -m experiments.svise.synthetic.full --combo-index 23 --run-name swing --double --seed 42
```

Open `synthetic/svise/tuning_full/swing/combo_023.json` under the output directory. Compare `equations.physical_omega` and `ground_truth_comparison` with the generating equation.

</details>

### Use your own simulation

If you already have [NPZ files with ω and θ](data.md#synthetic-dataset), set `GRIDFREQ_SYNTHETIC_DIR` to their directory and `GRIDFREQ_OUTPUT_DIR` to a fresh output directory. For a single hour, start with [SINDy](#2-recover-the-control-coefficients-with-sindy) or [PySR and SVISE](#3-try-pysr-or-svise-on-the-noisy-hour). Run only the commands for the traces you have.

<details>
<summary>Run the models on multiple windows</summary>

For a longer example, generate two hours with the [default Model 2 coefficients](../reference/synthetic/ground_truth_params.json). Skip this block if you supplied your own NPZ files.

```bash
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/simulations"
export GRIDFREQ_SYNTHETIC_DIR="$GRIDFREQ_OUTPUT_DIR/synthetic/data"
python -m experiments.synthetic.generate --samples 7200 --seed 42
```

Install the [dependencies](../README.md#methods) for your method. The PySR commands in step 3 process every complete hour. For SINDy or SVISE, use the corresponding pair below.

```bash
# SINDy
python -m experiments.sindy.synthetic.run --minutes 60 --run-name demo
python -m experiments.sindy.synthetic.aggregate --minutes 60 --run-name demo

# SVISE
python -m experiments.svise.synthetic.run --minutes 60 --run-name demo --seed 42
python -m experiments.svise.synthetic.aggregate --minutes 60 --run-name demo --scaled
```

SVISE's `--scaled` option evaluates the equation in the centered coordinates used for training. Rounding the physical coefficients can change the drift when phase offsets are large. See [training options](commands.md#training-scripts) for window lengths, shorter runs and noiseless inputs.

</details>

## Fit your own dataset

Use a [1 Hz CSV or Parquet file](data.md#empirical-frequency-dataset) with timestamps and frequency in Hz. The scripts convert frequency to ω using the nominal grid frequency and integrate ω to obtain θ within each five-minute window.

### 1. Choose a dataset

Set the path to your file and the nominal frequency of your grid. For a 60 Hz grid, change `50` to `60`.

```bash
export GRIDFREQ_EMPIRICAL="$HOME/data/recording.csv"
export GRIDFREQ_NOMINAL_HZ=50
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/my-grid"
```

<details>
<summary>Use the example CSV from the simulation instead</summary>

After [generating one hour](#1-generate-one-hour), use these settings in place of the block above.

```bash
export GRIDFREQ_EMPIRICAL="$PWD/outputs/tutorial/synthetic/data/example.csv"
export GRIDFREQ_NOMINAL_HZ=60
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/example-recording"
```

</details>

### 2. Check the input

```bash
python -m experiments.empirical.inspect_data
```

Check that at least one complete window remains after interpolation. The example CSV has 3,600 readings and 12 complete windows. If the count is zero, check the [timestamps and missing values](data.md#window-boundaries-and-missing-values).

### 3. Identify equations

Choose one method or run all three to compare them. Each example uses up to four windows. PySR stops before index 4, while SINDy and SVISE include index 3.

**SINDy** uses polynomial terms up to degree three on the smoothed signal.

```bash
python -m experiments.sindy.empirical.run --run-name first --end-chunk 3
python -m experiments.sindy.empirical.aggregate --run-name first
```

Open `$GRIDFREQ_OUTPUT_DIR/empirical/sindy/first/all_chunks_combined.csv`. Each row gives the window start, identified equations (`Eq_Theta` and `Eq_Omega`), coefficients and simulation errors.

<details>
<summary>PySR</summary>

The first PySR run can take several minutes while Julia installs and compiles packages. See [Julia setup](commands.md#julia-environment) for the pinned versions.

```bash
python -m pip install -r requirements/pysr.txt
python -m experiments.pysr.empirical.run --end-chunk 4 --seed 42
python -m experiments.pysr.aggregate
python -m experiments.pysr.empirical.recompute
```

PySR searches for an expression for `dω/dt`. In `empirical/pysr/results_all_combined.csv`, `x0` denotes θ and `x1` denotes ω. The recomputation step expands the expressions into polynomial coefficients and evaluates the terms through degree three. Add `--full-expressions` to that step to evaluate every term.

</details>

<details>
<summary>SVISE</summary>

Each window can take up to 10,000 epochs. Training stops early after 300 epochs without an improvement in the loss.

```bash
python -m pip install -r requirements/svise.txt
python -m experiments.svise.empirical.run --run-name first --end-chunk 3 --seed 42
python -m experiments.svise.empirical.aggregate --run-name first
```

In `empirical/svise/first/all_chunks_combined.csv`, `Eq_Omega` gives the identified equation in scaled coordinates and `Eq_Omega_Physical` gives the equation in physical units. `Orig_RMSE_Omega` measures the state estimate. `Sim_RMSE_Omega` measures a forward simulation.

</details>

### Compare the results

Open `aggregated_summary.json` in `sindy/first/`, `pysr/` or `svise/first/` under `$GRIDFREQ_OUTPUT_DIR/empirical/`. Compare `stable_chunks` with `total_chunks` first. If any simulations passed the stability check, `sim_rmse_omega_stable` gives the mean and median root mean squared error (RMSE) of ω in rad/s.

<details>
<summary>Window counts, stability and errors</summary>

| Field | Meaning |
| --- | --- |
| `total_chunks` | Windows in the results table. |
| `eligible_chunks` (PySR) | Windows that passed the initial simulation check and entered evaluation. |
| `stable_chunks` | Simulations that completed with the magnitude of ω at or below 0.4 rad/s throughout. |
| `divergent_chunks` | Simulations that exceeded 0.4 rad/s in magnitude. |
| `sim_fail_chunks` | Windows where evaluation could not produce a trajectory. |
| `loss_fail_chunks` (SVISE) | Windows excluded because the training loss fell below `loss_min_threshold`. |
| `sim_rmse_omega_stable` | Error statistics for the stable windows, including mean and median RMSE in rad/s. |

The stability limit applies to the simulated signal itself. A simulation can have a low error and still cross the limit if the input also has large deviations. In the generated example, the first two windows contain readings above 0.4 rad/s.

</details>

<details>
<summary>Plot trajectories and compare coefficients</summary>

To see the daily profile, frequency distribution and autocorrelation, run `python -m experiments.analysis.recording`. Plots go to `$GRIDFREQ_OUTPUT_DIR/figures/recording/`. Use `--date YYYY-MM-DD` to select a day.

After fitting all three methods, compare their coefficient magnitudes with the same output directory and run name.

```bash
python -m experiments.analysis.coefficients --from-run first
```

Open `$GRIDFREQ_OUTPUT_DIR/figures/coefficients_recomputed.csv` and the accompanying PDF.

To [plot simulated trajectories](commands.md#plot-simulated-trajectories), choose a window with an identified equation and a finite simulation error for each method. Match the timestamps across the three result tables. The overall scores should still cover every evaluated window.

</details>

To process the full dataset, choose a fresh `GRIDFREQ_OUTPUT_DIR` and rerun your method without `--end-chunk`. See the [command reference](commands.md#training-scripts) for model settings and the [Slurm guide](../slurm/README.md) for parallel runs.

## Reproduce the synthetic results

SVISE and SINDy use the same [noisy hour](../reference/synthetic/noisy_hour.csv). The [PySR check](#expand-the-pysr-equations) uses noiseless trajectories and runs independently.

### Replay the SVISE equation

```bash
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/reproduction"
export GRIDFREQ_SYNTHETIC_DIR="$GRIDFREQ_OUTPUT_DIR/synthetic/paper_hour"
python -m experiments.synthetic.paper_hour
```

The script converts the [equation from configuration 23](../reference/synthetic/svise_combo_023.json) to physical units, integrates it from the initial state and writes the noisy input to `synthetic_with_wiener.npz` for SINDy.

| Quantity | Expected value |
| --- | ---: |
| Coefficient of ω | −0.009471 |
| Coefficient of θ | −0.000018 |
| RMSE of ω | 0.081937 rad/s |
| Peak absolute ω | 0.450806 rad/s |

The coefficients match the SVISE example in the paper after rounding. The peak exceeds the 0.4 rad/s stability limit, so the script reports `diverged`.

### Repeat the SINDy search

Use the noisy hour saved by the SVISE replay. Run both commands in the same shell.

```bash
python -m experiments.sindy.synthetic.tune_full --run-name one_hour
python -m experiments.synthetic.aggregate_full --model sindy --run-dir "$GRIDFREQ_OUTPUT_DIR/synthetic/sindy/tuning_full/one_hour" --csv
```

Match `summary_sindy.csv` to the [saved search](../reference/synthetic/sindy_hour_search.csv) by `combo`. Filter for `status = stable` before ranking errors. Of 45 configurations, 37 produced stable simulations. Configuration 35 had the lowest stable RMSE of ω, approximately 0.053169 rad/s.

### Expand the PySR equations

Expand the [saved noiseless equations](../reference/synthetic/fits.tar.xz) into polynomial coefficients and summarize the recorded simulation errors without Julia. For a new search on the noisy hour, use the [PySR training commands](#3-try-pysr-or-svise-on-the-noisy-hour) after the SVISE replay.

```bash
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/reproduction"
python -m experiments.restore --dataset synthetic --method pysr
python -m experiments.pysr.synthetic.recompute --minutes 60
```

Of 720 hourly equations, 709 simulations completed and 700 met both RMSE limits (ω ≤ 1 rad/s and θ ≤ 10 rad). Open `results_recomputed_coefs.csv` and `coefficient_stats.csv` in `$GRIDFREQ_OUTPUT_DIR/synthetic/pysr/noiseless_60min/`. The statistics omit absent terms.

<details>
<summary>Regenerate the noiseless PySR input</summary>

The 720 windows cover 30 days at 1 Hz. Generate them with the [saved Model 2 parameters](../reference/synthetic/ground_truth_params.json) and seed 42.

```bash
export GRIDFREQ_SYNTHETIC_DIR="$GRIDFREQ_OUTPUT_DIR/synthetic/pysr/input"
python -m experiments.synthetic.generate --sigma 60 --samples 2592000 --seed 42
```

Use `synthetic_without_wiener.npz` for these equations. To generate only the first window, set `--samples 3600`. The first equation has `omega_coef` ≈ −0.00909047 and `theta_coef` ≈ −0.0000153863.

</details>

## Inspect the measurement results

Browse the [results index](../reference/README.md#measurement-experiments) or print the saved scores and baseline errors.

```bash
python -m experiments.analysis.table --with-baselines
```

<details>
<summary>Model settings and how to read the scores</summary>

| Method | Input | Model settings |
| --- | --- | --- |
| [PySR](../experiments/pysr/training.py) | Gaussian smoothing, σ = 15 samples | 100 iterations, 50 populations of 100, tournament size 30, 100 cycles per iteration, parsimony 0.1, maximum expression size 12 |
| [SINDy](../experiments/sindy/empirical/run.py) | Gaussian smoothing, σ = 15 samples | Polynomial degree 3, sequentially thresholded least squares with threshold 10⁻⁶ |
| [SVISE](../experiments/svise/empirical/run.py) | Raw signal | Integrator, degree 3, τ = 0.01, learning rate 0.001, 100 inducing locations, measurement noise 10⁻⁵, 15 reparameterization samples |

The [evaluation table](../reference/empirical/reanalysis.csv) reports mean and median RMSE of ω in rad/s across accepted windows. The [baseline errors](../reference/synthetic/pointwise_baseline.json) compare individual samples over the common length of the time series.

- **PySR** identified equations for 94,596 windows. The six-term model retains the constant, θ, ω, θω, θω² and ω³ terms from the 86,417 windows that passed the initial simulation check.
- **SINDy** produced finite training errors in 74,958 of 107,059 windows (70.0%). Forward simulation with `dθ/dt = ω` and the 0.4 rad/s cutoff accepted 64,748 windows (60.5%).
- **SVISE** reports errors for both the estimated state and the forward simulation of the identified equation. Each has its own acceptance count.

For the [forward simulations in the README](../README.md), PySR used the lowest-loss equation from a separate search on window 106255. SINDy used a degree-two polynomial library with a threshold of 10⁻¹⁰.

</details>

<details>
<summary>Extract individual equations and recalculate coefficient statistics</summary>

```bash
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/results"
python -m experiments.restore --dataset empirical
python -m experiments.analysis.coefficients --from-run paper
```

The [restore command](commands.md#aggregate-and-plot-results) verifies the archive and skips identical files. In `$GRIDFREQ_OUTPUT_DIR/empirical/`, match `t_start` in `pysr/results_all_combined.csv` to `Chunk_Start_Time` in `sindy/paper/all_chunks_combined.csv` and `svise/paper/all_chunks_combined.csv`.

Open `figures/coefficients_recomputed.csv` and the accompanying PDF under the output directory. To expand the PySR expressions again, run `python -m experiments.pysr.empirical.recompute --coefficients-only` before recalculating the statistics.

</details>
