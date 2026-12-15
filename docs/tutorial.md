# Identify power grid frequency dynamics

Start with a system whose equations are known, or [go straight to your own recording](#fit-your-own-recording). Run the commands from the repository root in the same shell after [installing the base packages](../README.md#installation). The SINDy example uses only those packages.

## Simulate the linear swing equation

The [paper](https://doi.org/10.1145/3861130.3861150) uses a one-dimensional linear Kramers–Moyal model (1D-L-KM, Model 2). The phase θ is the integral of the angular frequency deviation ω. Primary control acts on ω and secondary control acts on θ.

$$
\begin{aligned}
  \mathrm{d}\theta_t &= \omega_t\,\mathrm{d}t,\\
  \mathrm{d}\omega_t &= \left(c_\omega\omega_t + c_\theta\theta_t + P_0(t)\right)\mathrm{d}t
                        + \epsilon\,\mathrm{d}W_t.
\end{aligned}
$$

Here $P_0(t)$ is the piecewise constant power mismatch and $W_t$ is a standard Wiener process. Noise enters the ω equation directly and affects θ through integration. The mismatch stays constant during the first hour. The example uses the two control coefficients reported in the paper and the forcing and noise amplitudes from the [simulation settings](../reference/synthetic/ground_truth_params.json).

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

### 1. Generate one hour

```bash
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/tutorial"
export GRIDFREQ_SYNTHETIC_DIR="$GRIDFREQ_OUTPUT_DIR/synthetic/data"
export GRIDFREQ_NOMINAL_HZ=60
python -m experiments.synthetic.generate --paper-coefficients --samples 3600 --seed 42 --example-csv
```

Both simulations start at θ ≈ 0.049671 rad and ω ≈ −0.013826 rad/s with seed 42. The [generator](../experiments/synthetic/generate.py) saves the parameters in `ground_truth_params.json` and writes three files with 3,600 samples each in `$GRIDFREQ_SYNTHETIC_DIR`.

| File | Signal | Wiener noise |
| --- | --- | --- |
| `synthetic_with_wiener.npz` | [Simulated θ and ω](data.md#simulated-trajectories) | Independent Wiener increments in the ω equation |
| `synthetic_without_wiener.npz` | Simulated θ and ω with the same initial state and forcing | None |
| `example.csv` | Noisy ω converted to frequency in Hz using $f = 60 + \omega/(2\pi)$ | Same realization as `synthetic_with_wiener.npz` |

For longer simulations, the generator switches the sign of the power mismatch every six hours. The `--paper-coefficients` option changes only the two control coefficients.

### 2. Recover the control coefficients with SINDy

Fit the same linear model to each trace. Set `--sigma 0` to use the simulated states directly. The `--noiseless` flag selects the trace generated with $\epsilon = 0$.

```bash
python -m experiments.sindy.synthetic.full --samples 3600 --sigma 0 --noiseless
python -m experiments.sindy.synthetic.full --samples 3600 --sigma 0
```

Compare `Coeff_Omega` and `Coeff_Theta` in the two JSON summaries under `$GRIDFREQ_OUTPUT_DIR/synthetic/sindy/full/`. The noiseless filename starts with `summary_noiseless_`. With the settings above, the results should be close to the values below.

| Coefficient | Generating equation | Identified without noise | Identified with noise |
| --- | ---: | ---: | ---: |
| $c_\omega$ (s⁻¹) | −0.00907000 | −0.00910376 | −0.00404986 |
| $c_\theta$ (s⁻²) | −0.0000152000 | −0.0000152694 | −0.0000085818 |

SINDy recovers both coefficients within 0.5% on the noiseless trace. With noise, both estimates retain the correct sign and decrease in magnitude. The summaries also report `diverged` because both simulated trajectories exceed the 0.4 rad/s cutoff. Even the noiseless input reaches 0.473 rad/s. For this exercise, compare the coefficients directly.

### 3. Fit the noisy hour with PySR or SVISE

**PySR** searches for an expression for the drift of ω. Use the same input selection when fitting, aggregating and expanding the expression.

```bash
python -m pip install -r requirements/pysr.txt
python -m experiments.pysr.synthetic.run --minutes 60 --noisy --seed 42
python -m experiments.pysr.aggregate --synthetic --minutes 60 --noisy
python -m experiments.pysr.synthetic.recompute --minutes 60 --noisy
```

Read `omega_coef` and `theta_coef` in `synthetic/pysr/noisy_60min/results_recomputed_coefs.csv` under the output directory. An empty coefficient indicates an absent term.

**SVISE** jointly estimates the state and the drift. For the [noisy hour used in the paper](../reference/synthetic/noisy_hour.csv), the [identified equation](../reference/synthetic/svise_combo_023.json) has coefficients $c_\omega = -0.009471$ and $c_\theta = -0.000018$. The [reproduction guide](reproduction.md#1-replay-the-svise-equation) shows how to verify those values without training.

To fit the newly generated hour, run configuration 23 with double precision.

```bash
python -m pip install -r requirements/svise.txt
python -m experiments.svise.synthetic.full --combo-index 23 --run-name swing --double --seed 42
```

Open `synthetic/svise/tuning_full/swing/combo_023.json` under the output directory. Compare `equations.physical_omega` and `ground_truth_comparison` with the generating equation. This hour has its own realization of the Wiener process.

## Fit your own recording

The measurement scripts take a [1 Hz CSV or Parquet file](data.md#frequency-measurements). They compute ω from frequency in Hz and integrate it to obtain θ within each five-minute window. Start with the first four complete windows. You can run the three methods independently.

### 1. Choose a recording

For your own file, set the path, nominal frequency and a fresh output directory. This example uses a 50 Hz grid. For a 60 Hz grid, change `50` to `60`.

```bash
export GRIDFREQ_EMPIRICAL="$HOME/data/recording.csv"
export GRIDFREQ_NOMINAL_HZ=50
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/my-grid"
```

To try the measurement scripts with the [simulated hour](#1-generate-one-hour), use the CSV from that step instead.

```bash
export GRIDFREQ_EMPIRICAL="$PWD/outputs/tutorial/synthetic/data/example.csv"
export GRIDFREQ_NOMINAL_HZ=60
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/example-recording"
```

### 2. Check the input

```bash
python -m experiments.empirical.inspect_data
python -m experiments.analysis.recording
```

The example has 3,600 readings and 12 complete windows. Check the count after interpolation. If you have zero complete windows, review the [timestamps and missing values](data.md#window-boundaries-and-missing-values).

The second command plots a daily profile, the frequency distribution and autocorrelation in `$GRIDFREQ_OUTPUT_DIR/figures/recording/`. It starts with the first day that has valid readings. Use `--date YYYY-MM-DD` to select another day.

### 3. Fit SINDy

```bash
python -m experiments.sindy.empirical.run --run-name first --end-chunk 3
python -m experiments.sindy.empirical.aggregate --run-name first
```

Open `$GRIDFREQ_OUTPUT_DIR/empirical/sindy/first/all_chunks_combined.csv`. Each row gives the window start, identified equations (`Eq_Theta` and `Eq_Omega`), coefficients and simulation errors.

SINDy uses polynomial terms up to degree three to identify equations from the smoothed signal. To try a smaller library, add `--degree 2` to the training command and use a new run name in both commands.

### 4. Fit PySR

Install the [PySR dependencies](../requirements/pysr.txt). The first PySR run can take several minutes while Julia installs and compiles packages. The [Julia setup](commands.md#julia-environment) lets you select the package versions explicitly.

```bash
python -m pip install -r requirements/pysr.txt
python -m experiments.pysr.empirical.run --end-chunk 4 --seed 42
python -m experiments.pysr.aggregate
python -m experiments.pysr.empirical.recompute
```

PySR searches for an expression for `dω/dt`. In `empirical/pysr/results_all_combined.csv`, `x0` denotes θ and `x1` denotes ω. The recomputation step expands the expressions into polynomial coefficients and evaluates the terms through degree three. Add `--full-expressions` to that step to evaluate every term.

### 5. Fit SVISE

Install the [SVISE dependencies](../requirements/svise.txt), which include PyTorch and the [SVISE library](../external_libs/svise/README.md). Each window can take up to 10,000 epochs. Training stops early after 300 epochs without an improvement in the loss.

```bash
python -m pip install -r requirements/svise.txt
python -m experiments.svise.empirical.run --run-name first --end-chunk 3 --seed 42
python -m experiments.svise.empirical.aggregate --run-name first
```

In `empirical/svise/first/all_chunks_combined.csv`, `Eq_Omega` gives the identified equation in scaled coordinates and `Eq_Omega_Physical` gives the equation in physical units. `Orig_RMSE_Omega` measures the state estimate. `Sim_RMSE_Omega` measures a forward simulation.

### 6. Compare the results

Open `aggregated_summary.json` in each method’s results directory under `$GRIDFREQ_OUTPUT_DIR/empirical/` (`sindy/first/`, `pysr/` or `svise/first/`).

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

If `stable_chunks` is zero, the summary omits the simulation error statistics. Report the count and check more windows before comparing errors. The [metric definitions](../reference/README.md#interpreting-the-scores) describe each method’s selection criteria.

After fitting all three methods, compare their coefficient magnitudes with the same output directory and run name.

```bash
python -m experiments.analysis.coefficients --from-run first
```

Open `$GRIDFREQ_OUTPUT_DIR/figures/coefficients_recomputed.csv` and the accompanying PDF.

To [plot simulated trajectories](commands.md#plot-simulated-trajectories), choose a window with an identified equation and a finite simulation error for each method. Match the timestamps across the three result tables. The overall scores should still cover every evaluated window.

### 7. Fit the full recording

Use a fresh `GRIDFREQ_OUTPUT_DIR` for the full run so that results from different settings stay separate. Keep `GRIDFREQ_EMPIRICAL` and `GRIDFREQ_NOMINAL_HZ` unchanged. Omit `--end-chunk` to process every complete window.

For a new dataset, repeat the input check first. See the [command reference](commands.md) for all training options and the [Slurm guide](../slurm/README.md) for parallel runs.
