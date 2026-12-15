# Published runs

Explore the hyperparameters, equations and performance metrics for the study.

## Run settings and performance

The following table lists the hyperparameter search spaces and performance results of the identified equations for the three regression methods. Each search CSV in this table contains 60 configurations.

| Method | Measurement experiments | Synthetic experiments, 60 minutes |
| --- | --- | --- |
| PySR | [Search](empirical/pysr_tuning.csv) and [scores](empirical/pysr_summary.json) | [Search and scores](synthetic/pysr_tuning_60min.csv) |
| SINDy | [Search](empirical/sindy_tuning.csv) and [scores](empirical/sindy_summary.json) | [Search and scores](synthetic/sindy_tuning_60min.csv) |
| SVISE | [Search](empirical/svise_tuning.csv) and [scores](empirical/svise_summary.json) | [Search and scores](synthetic/svise_tuning_60min.csv) |

## Measurement experiments

The following settings describe the five-minute models used for the error summaries.

| Method | Input | Model settings |
| --- | --- | --- |
| [PySR](../experiments/pysr/training.py) | Gaussian smoothing, σ = 15 samples | 100 iterations, 50 populations of 100, tournament size 30, 100 cycles per iteration, parsimony 0.1, maximum expression size 12 |
| [SINDy](../experiments/sindy/empirical/run.py) | Gaussian smoothing, σ = 15 samples | Polynomial degree 3, sequentially thresholded least squares with threshold 10⁻⁶ |
| [SVISE](../experiments/svise/empirical/run.py) | Raw signal | Integrator, degree 3, τ = 0.01, learning rate 0.001, 100 inducing locations, measurement noise 10⁻⁵, 15 reparameterization samples |

### Interpreting the scores

The [evaluation table](empirical/reanalysis.csv) reports the root mean squared error (RMSE) of angular frequency deviation ω in rad/s. Each window contributes one error. The mean and median summarize the accepted windows.

| Evaluation | Accepted / total | Rate | Mean RMSE | Median RMSE |
| --- | ---: | ---: | ---: | ---: |
| PySR through degree three | 79,916 / 94,596 | 84.5% | 0.052307 | 0.041319 |
| Six-term PySR model | 61,940 / 86,417 | 71.7% | 0.088290 | 0.077852 |
| SINDy forward simulation | 64,748 / 107,059 | 60.5% | 0.052171 | 0.043237 |
| SVISE forward simulation | 61,358 / 107,059 | 57.3% | 0.098444 | 0.089624 |
| SVISE Gaussian process state estimate | 81,450 / 107,059 | 76.1% | 0.004685 | 0.004285 |

- **PySR** identified equations for 94,596 windows. Of these, 86,417 pass the training simulation check. The six-term model uses only that subset and retains the constant, θ, ω, θω, θω² and ω³ terms without refitting. The PySR JSON summarizes the degree-three evaluation of the saved equations.
- **SINDy** produced finite training errors in 74,958 windows (70.0%). Training simulates both identified equations. The forward evaluation fixes `dθ/dt = ω` and applies the 0.4 rad/s stability limit, giving 64,748 accepted windows.
- **SVISE** estimates the state and learns an equation. The state estimation error measures agreement with the observations during inference. The simulation error measures the trajectory obtained by integrating the equation.

To print these scores and the [pointwise baseline errors](synthetic/pointwise_baseline.json), run `python -m experiments.analysis.table --with-baselines`. The baseline comparisons pair individual samples across the common length of the time series. The [trace checksums](synthetic/long_trace_sha256.txt) identify the simulations used for those comparisons.

### Forward simulations

The trajectories in the main README use equations identified from the same five-minute window. The [PySR equation](empirical/pysr_106255.csv) had the lowest loss in a separate search on that window. [SINDy](empirical/sindy_106255.csv) used a degree-two polynomial library with a threshold of 10⁻¹⁰. The [SVISE results](empirical/svise_106255.csv) include the identified equation in scaled and physical units along with diffusion estimates.

The equations that [SINDy](empirical/sindy_93070.csv) and [SVISE](empirical/svise_93070.csv) identified for a second window illustrate the two preprocessing choices. To compare trajectories on a new recording, follow the [measurement tutorial](../docs/tutorial.md#6-compare-the-results).

## Synthetic experiments

The [noisy one-hour trajectory](synthetic/noisy_hour.csv) lets you compare coefficient recovery on the same input. The [synthetic guide](../docs/reproduction.md) walks through the calculations.

| Method | Results | What to look for |
| --- | --- | --- |
| PySR | [Equations identified from noiseless data](synthetic/fits.tar.xz) | 720 equations identified from one-hour windows, with loss, complexity and simulation errors |
| SINDy | [One-hour search](synthetic/sindy_hour_search.csv) | 45 configurations with identified equations, errors and stability status |
| SVISE | [One-hour search](synthetic/svise_hour_search.csv), [settings](synthetic/svise_full_settings.csv) and [configuration 23](synthetic/svise_combo_023.json) | 60 configurations with training loss, state and simulation errors, and recovered coefficients |

For the one-hour searches, filter by `status` before comparing RMSE. The `no_coefficients` status means that the method could not identify a usable equation. The zero entries for those rows are placeholders.

The Model 2 parameter files use detrending widths of [0](synthetic/ground_truth_sigma0.json), [15](synthetic/ground_truth_sigma15.json) and [60](synthetic/ground_truth_params.json) samples. These widths apply to parameter estimation. The default generator uses 60. The [swing equation tutorial](../docs/tutorial.md#create-synthetic-data-using-the-linear-swing-equation) uses `--paper-coefficients` to set `c_1` and `c_2` to the values reported in the paper while keeping the default forcing and noise amplitudes.

## Individual window results

Run from the repository root. Choose either archive or unpack both into the same output directory.

```bash
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/results"
python -m experiments.restore --dataset empirical
python -m experiments.restore --dataset synthetic
```

| Archive | Contents | Destination under `GRIDFREQ_OUTPUT_DIR` |
| --- | --- | --- |
| [Equations identified from measurements](empirical/fits.tar.xz) | 6 CSV files with equations, coefficients and window scores | `empirical/` |
| [Equations identified from simulations](synthetic/fits.tar.xz) | 615 CSV files and 105 JSON records from the one-hour parameter searches | `synthetic/` |

Add `--method pysr`, `--method sindy` or `--method svise` to extract one method. Each command verifies the archive checksum, skips identical files and stops before overwriting different files.

For PySR, open `empirical/pysr/results_all_combined.csv`. For SINDy and SVISE, open `empirical/<method>/paper/all_chunks_combined.csv`. Match windows by their start time. The SINDy and SVISE tables use `Chunk_Start_Time` and the PySR table uses `t_start`.

### Coefficient statistics

To compare coefficient magnitudes across windows, run:

```bash
python -m experiments.analysis.coefficients --from-run paper
```

The output directory contains `figures/coefficients_recomputed.csv` and `figures/coefficients_recomputed.pdf`. Running `python -m experiments.analysis.coefficients` without arguments plots the [rounded summary values](empirical/coefficients.csv) directly.

To expand the PySR expressions directly, run `python -m experiments.pysr.empirical.recompute --coefficients-only`. This writes `results_recomputed_coefs.csv` next to `archived_coefficients.csv`.
