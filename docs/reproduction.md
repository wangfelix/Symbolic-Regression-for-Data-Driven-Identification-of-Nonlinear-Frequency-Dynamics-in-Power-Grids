# Reproducing the study

The [paper](https://doi.org/10.1145/3861130.3861150) compares frequency models on five-minute measurement windows and studies coefficient recovery on simulated trajectories.

## Choose a starting point

| Goal | Inputs | Environment |
| --- | --- | --- |
| Inspect the reference scores and plot Figure 4 | Included files | [Base](../requirements.txt) |
| Recalculate Figure 4 from the saved equations | Included empirical fits | Base |
| Expand the saved PySR equations | Included empirical and synthetic fits | Base |
| Summarize the synthetic SINDy and SVISE parameter searches | Included synthetic fits | Base |
| Replay the synthetic SVISE example | Included first hour and scaled equation | Base |
| Plot Figure 1 | Original 1 Hz recording | Base |
| Plot Figures 2 and 3 | Original recording and included fit rows | [SVISE](../requirements/svise.txt) for PyTorch scaling |
| Rescore the empirical fits | Original recording and included model fits | SVISE includes the base packages. No Julia search is required. |
| Repeat the pointwise baselines | Original recording and two long synthetic traces | Base |
| Fit new models | Own recording or generated simulations | [Installation by method](../README.md#run-a-first-experiment) |

Run all commands from the repository root. Start a fresh shell after the quick start or reset the data variables. Use a separate output directory for the study.

```bash
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/reproduction"
export GRIDFREQ_NOMINAL_HZ=60
python -m experiments.analysis.table --with-baselines
python -m experiments.analysis.coefficients
```

The table command prints the saved scores. The plot uses the rounded values from the paper. You can also [recalculate Figure 4](#recalculate-figure-4-from-the-saved-fits), [expand the PySR equations](#expand-the-saved-pysr-equations) and [summarize the synthetic searches](#inspect-the-saved-parameter-searches) offline after installing the base packages.

For analyses that require the [study recording](data.md#study-recording), check `python -m experiments.empirical.inspect_data` first. The expected count is 107,059 complete windows after interpolation.

## Paper figures

| Figure | Command | Source and output under `$GRIDFREQ_OUTPUT_DIR/figures/` |
| --- | --- | --- |
| 1. Daily profile, density, autocorrelation | `python -m experiments.analysis.recording` | `recording/` contains three PDFs and the statistics. Uses the input frequency series before interpolation. |
| 2. Two preprocessing paths | `python -m experiments.analysis.preprocessing` | Window 93,070, `preprocessing_paths_chunk93070.pdf` |
| 3. Three forward simulations | `python -m experiments.analysis.forward` | Window 106,255, panels under `sindy/`, `svise/` and `pysr/` |
| 4. Coefficient magnitudes | `python -m experiments.analysis.coefficients` | `coefficients.pdf` from the saved rounded plotting values |

The density estimate in Figure 1 uses a Gaussian kernel with Scott’s bandwidth. Correlations use all non-missing samples concatenated in time order and the Pearson correlation of the two overlapping slices at each lag. For this recording the mean is 60.0031 Hz, the standard deviation is 0.0195 Hz, skewness is −0.2187 and Pearson kurtosis is 2.3261. The 120-minute correlation is approximately 0.046765.

Figures 2 and 3 use the [archived per-window fits](../reference/README.md). Their SINDy run used degree two with STLSQ threshold 10⁻¹⁰. The empirical error summary uses the later degree-three run. The PySR example in Figure 3 came from a separate fit. Substituting another training run can change the panel. Figure 4 reads the values from the original plotting code. To calculate coefficients on another run, see [coefficient analysis](#coefficient-analysis).

To refit the SINDy example in Figure 3, run the following command on the study recording. Set both window indices to 93070 for Figure 2.

```bash
python -m experiments.sindy.empirical.run --degree 2 --threshold 1e-10 --start-chunk 106255 --end-chunk 106255 --run-name refit
```

### Recalculate Figure 4 from the saved fits

The [empirical archive](../reference/empirical/fits.tar.xz) contains the fitted equations and coefficients for all three methods. The following commands unpack the tables and recalculate the statistics without loading the measurements.

```bash
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/reproduction"
python -m experiments.restore
python -m experiments.analysis.coefficients --from-run paper
```

Look for `figures/coefficients_recomputed.csv` and `figures/coefficients_recomputed.pdf` in the output directory. The PySR mean absolute intercept calculated from the saved fits is 0.00239741. The default Figure 4 command preserves the original plotted value of 0.002391.

The study used different conventions for the error bars. SINDy uses the sample standard deviation of absolute coefficients among finite training simulations. SVISE uses the population standard deviation of absolute physical coefficients for all parseable equations. PySR omits absent terms and takes the sample standard deviation of signed values.

### Expand the saved PySR equations

The base Python environment can expand the original expressions from 94,596 measurement windows and 4,720 simulated windows without starting Julia or loading any time series.

```bash
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/reproduction"
python -m experiments.restore --method pysr
python -m experiments.restore --dataset synthetic --method pysr
python -m experiments.pysr.empirical.recompute --coefficients-only
python -m experiments.pysr.synthetic.recompute --minutes 5
python -m experiments.pysr.synthetic.recompute --minutes 60
```

Each command that expands equations writes `results_recomputed_coefs.csv` alongside the saved `archived_coefficients.csv`. The synthetic commands also summarize the simulation errors stored with the fits.

## Table 3 and the proposed six-term equation

### Re-evaluate the saved equations

With the recording and SVISE environment available, run the following commands. The first unpacks the [included empirical fits](../reference/empirical/fits.tar.xz) into the output directory selected above.

```bash
python -m experiments.restore
python -m experiments.sindy.empirical.aggregate --run-name paper
python -m experiments.svise.empirical.aggregate --run-name paper
python -m experiments.pysr.empirical.recompute --from-coefficients
python -m experiments.pysr.empirical.six_term
python -m experiments.analysis.table --verify
```

The analysis reads a year of data and simulates many thousands of equations. Allow sufficient memory and CPU time. Large numbers of solver warnings are possible for unstable fits. The aggregators check solver success and finite trajectories. This can move unsuccessful fits from the historical divergence count to the failure count. The check compares the accepted counts exactly and mean and median errors to an absolute tolerance of 10⁻⁸ rad/s. Solver versions and hardware can affect borderline cases.

The PySR command uses the expanded polynomial coefficients. It prefers a [fresh expansion](#expand-the-saved-pysr-equations) when available. To expand the original expressions and score them in one step, omit `--from-coefficients`.

The original empirical evaluation retains the ten monomials through degree three. The search can also produce fourth-degree terms. Of the 94,596 archived expressions, 579 contain such terms and 524 of those pass the training simulation prefilter. To simulate the complete expressions with the same initial conditions, smoothing, prefilter and peak cutoff, run `python -m experiments.pysr.empirical.recompute --full-expressions`. Its separate `full_expression_summary.json` leaves the study scores unchanged. This optional comparison is outside Table 3.

### Interpret the denominators

The following values come from rerunning the analysis on the saved fits. Errors are per-window RMSE of ω in rad/s, summarized across accepted windows.

| Evaluation | Accepted / denominator | Rate | Mean | Median |
| --- | ---: | ---: | ---: | ---: |
| SVISE GP state estimate | 81,450 / 107,059 | 76.1% | 0.004685 | 0.004285 |
| SVISE forward simulation | 61,358 / 107,059 | 57.3% | 0.098444 | 0.089624 |
| PySR through degree three | 79,916 / 94,596 | 84.5% | 0.052307 | 0.041319 |
| SINDy forward simulation with 0.4 cutoff | 64,748 / 107,059 | 60.5% | 0.052171 | 0.043237 |
| SINDy finite training simulations | 74,958 / 107,059 | 70.0% | — | — |
| Proposed six-term PySR model | 61,940 / 86,417 | 71.7% | 0.088290 | 0.077852 |

- **SVISE** uses the raw target. The GP estimate and the ODE simulation are separate evaluations. The paper reports 0.0985 for the mean simulation error. The available summary gives 0.098444. The replay uses the [study’s equation formatting convention](../external_libs/svise/README.md#scaled-equations).
- **SINDy** and **PySR** use the target smoothed at σ = 15. The paper’s 70.0% for SINDy matches the count of finite training simulations. The training code simulates both fitted equations and uses a relative limit of 100 times the observed peak. Rescoring fixes `dθ/dt = ω` and rejects trajectories with `max |ω| > 0.4` rad/s. The latter method gives 60.5% and the errors shown above. The paper reports 0.0521 for the mean. Keep the two counts separate when comparing methods.
- **PySR coverage** is incomplete. The combined table contains 94,596 distinct window IDs, leaving 12,463 of the 107,059 windows without a record. Of these fits, 86,417 pass the saved `sim_ok` prefilter. The degree-three PySR rate uses all available records as its denominator. The proposed model uses only prefiltered rows. Each retained equation keeps the constant, θ, ω, θω, θω² and ω³ terms. Missing terms contribute zero. This step projects the fitted coefficients without refitting.

### Four 1D-L-KM baseline comparisons

Set `GRIDFREQ_SYNTHETIC_DIR` to the [extracted long traces](data.md#long-traces-used-in-archived-comparisons) and keep the original measurement path and output directory.

```bash
python -m experiments.synthetic.pointwise
python -m experiments.analysis.table --verify --with-baselines
```

The archived baseline uses the common prefix of the cleaned empirical and synthetic series. It reports a whole-series RMSE and median absolute error. These are sample-wise statistics. The four baseline rows in the paper match these numbers at the displayed precision.

| Simulation and target | RMSE | Median absolute error |
| --- | ---: | ---: |
| Noiseless and raw | 0.195691 | 0.107233 |
| Noiseless and smoothed | 0.187779 | 0.091652 |
| Noisy and raw | 0.212136 | 0.115338 |
| Smoothed noisy and smoothed | 0.202401 | 0.102150 |

Smoothing uses σ = 15. The separate `experiments.empirical.baseline` command fits local forcing and scores windows. It implements a different experiment.

## Fit models on a new recording

Select the [data file, nominal frequency and a fresh output directory](data.md). These examples cover the first four windows. Drop `--end-chunk` for the whole recording, or [split the run across Slurm jobs](../slurm/README.md).

```bash
python -m experiments.sindy.empirical.run --run-name study --end-chunk 3
python -m experiments.sindy.empirical.aggregate --run-name study

python -m experiments.pysr.empirical.run --end-chunk 4
python -m experiments.pysr.aggregate
python -m experiments.pysr.empirical.recompute
python -m experiments.pysr.empirical.six_term

python -m experiments.svise.empirical.run --run-name study --end-chunk 3
python -m experiments.svise.empirical.aggregate --run-name study
```

The SINDy model uses a degree-three polynomial library with STLSQ threshold 10⁻⁶. PySR selects the lowest-loss expression on its Pareto front using addition, subtraction and multiplication with a maximum size of 12. The default SVISE preset is `combo5`, a degree-three integrator model with a time scale of 30 seconds. The [training code](../experiments/svise/empirical/run.py) also provides the earlier `combo38` and `legacy` configurations. Use `--workers` for local parallel training.

### Repeat a window fit

For a new experiment, pass the same `--seed` to each empirical or synthetic PySR or SVISE `run` command, including each Slurm task. The [seed helper](../experiments/randomness.py) derives a seed from that number and the original window index. The inputs stay the same if you change the worker count or rerun a single window. Choose a value from 0 to 4,294,967,295. PySR records the derived seed in the fit CSV and enables deterministic serial search within each window. SVISE stores the supplied seed in each job summary and sets the NumPy and PyTorch generators inside the worker.

With no seed specified, both runners keep the original stochastic behavior. Hardware, numerical libraries and solver timeouts can still affect results. A new seed cannot recover the unrecorded random states of the original jobs.

### Coefficient analysis

```bash
python -m experiments.sindy.empirical.coefficients --run-name study
python -m experiments.svise.empirical.coefficients --run-name study
python -m experiments.svise.empirical.plot_coefficients --run-name study
python -m experiments.svise.empirical.plot_features --run-name study
python -m experiments.svise.empirical.quantiles --run-name study
python -m experiments.svise.empirical.thresholds --run-name study
```

Run `python -m experiments.analysis.coefficients --from-run study` to compare the newly fitted models using the [Figure 4 conventions](#recalculate-figure-4-from-the-saved-fits). To plot your own statistics, use `--csv` with the [reference schema](../reference/empirical/coefficients.csv).

The separate `python -m experiments.analysis.distributions` experiment uses the included `combo38` and `paper` SVISE fits and empirical input to compare simulated densities and autocorrelations over 30 days.

## Synthetic validation

Use the [paired generator](data.md#paired-model-2-trajectories) for new experiments. To repeat the noisy SINDy and SVISE window evaluations, select the [long noisy NPZ](data.md#long-traces-used-in-archived-comparisons). Keep new fits and the included tables in separate output directories.

### Inspect the saved parameter searches

The [synthetic fits](../reference/synthetic/fits.tar.xz) include the 45 SINDy and 60 SVISE configurations from the continuous-segment searches. To summarize their saved scores without training or supplying any traces, run the following commands.

```bash
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/reproduction"
python -m experiments.restore --dataset synthetic
python -m experiments.synthetic.aggregate_full --model sindy --run-dir "$GRIDFREQ_OUTPUT_DIR/synthetic/sindy/tuning_full/paper" --csv
python -m experiments.synthetic.aggregate_full --model svise --run-dir "$GRIDFREQ_OUTPUT_DIR/synthetic/svise/tuning_full/paper" --csv
```

### Windowed experiments

For new fits, choose a fresh output directory and set `GRIDFREQ_SYNTHETIC_DIR` to the directory containing your paired trajectories.

```bash
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/windowed"
python -m experiments.sindy.synthetic.run --minutes 5 --run-name study --end-chunk 3
python -m experiments.sindy.synthetic.aggregate --minutes 5 --run-name study

python -m experiments.svise.synthetic.run --minutes 5 --run-name study --end-chunk 3
python -m experiments.svise.synthetic.aggregate --minutes 5 --run-name study --scaled

python -m experiments.pysr.synthetic.run --minutes 5 --end-chunk 4
python -m experiments.pysr.aggregate --synthetic --minutes 5
python -m experiments.pysr.synthetic.recompute --minutes 5
```

Change `--minutes 5` to `--minutes 60` consistently for hourly fits. SINDy and SVISE default to noisy input. PySR defaults to the noiseless input selected in the retained scripts. Pass `--noisy` to each PySR command for a new noisy study. The five-minute runner uses population size 50 and 30 populations from the archived tuning result. The old script swapped these values, leaving the population size equal to the tournament size and preventing the search from starting.

The synthetic PySR summary requires `sim_ok` and RMSE of at most 1 rad/s for ω and 10 rad for θ. A completed simulation can fail either limit. The coefficient statistics cover all fitted equations and omit absent terms.

For noisy SVISE windows, use `--scaled` to simulate the saved `Eq_Omega` in the same centered coordinates used during training. This requires PyTorch. It writes `aggregated_summary_scaled.json`. Omitting the flag replays the original aggregation from `Eq_Omega_Physical` and writes `aggregated_summary.json`. Expanding the polynomial around a large phase offset and rounding each coefficient to six decimal places can change the drift substantially. Both summaries use the same 0.4 rad/s cutoff and report physical coefficients for their accepted windows. This option concerns synthetic window scores. The empirical SVISE evaluation already uses centered coordinates.

To rescore the included SINDy and SVISE window fits, switch back to the output directory used to [unpack the synthetic tables](#inspect-the-saved-parameter-searches). Select the corresponding traces and run the aggregation commands with `--run-name paper`. The five-minute noisy SINDy run has 100,828 stable simulations out of 107,240, with mean RMSE 0.035271 rad/s. The five-minute noisy SVISE table contains 99,885 distinct records. The [PySR tables](#expand-the-saved-pysr-equations) cover 4,000 five-minute windows and 720 hourly windows. The available PySR results do not establish an exact noisy PySR run for the paper’s synthetic discussion.

For noiseless comparisons, select the paired 30-day data. The hourly boundary commands group windows with original index divisible by six, including the initial window. SINDy and SVISE skip nearly constant noiseless windows before fitting and retain their original indices.

```bash
python -m experiments.sindy.synthetic.noiseless --run-name quiet
python -m experiments.sindy.synthetic.noiseless_stats --run-name quiet
python -m experiments.svise.synthetic.run --noiseless --minutes 60 --run-name quiet
python -m experiments.svise.synthetic.aggregate_noiseless --minutes 60 --run-name quiet
python -m experiments.svise.synthetic.boundary --run-name quiet
python -m experiments.pysr.synthetic.run --minutes 60
python -m experiments.pysr.aggregate --synthetic --minutes 60
python -m experiments.pysr.synthetic.recompute --minutes 60
python -m experiments.pysr.synthetic.boundary
```

### Continuous segments and the reported SVISE coefficients

The exact synthetic input for this example is included. To recover the physical equation and integrate it again without training, run the following command using the base environment.

```bash
python -m experiments.synthetic.paper_hour
```

The [archived example](../reference/synthetic/svise_combo_023.json) uses the first 3,600 noisy samples, σ = 0 and degree two. It gives `c_ω = −0.009471` and `c_θ = −0.000018`. These match the values quoted in the paper. Its maximum simulated |ω| is 0.450806 rad/s. It illustrates coefficient recovery and exceeds the 0.4 rad/s stability limit.

The paper quotes reference values −0.00907 and −0.0000152. The parameter file used in the archived relative-error calculation stores −0.00905764747 and −0.00001531763. The exact original sweep launcher was unavailable. The reconstructed runner reads the [60 saved configurations](../reference/synthetic/svise_full_settings.csv), uses the effective 200 inducing locations and rescales the hour to ten time units. The time scaling reproduces the stored physical expressions for all 35 evaluable configurations.

To fit new models to that same hour, choose an unused output directory and keep it separate from the included tables.

```bash
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/first-hour"
python -m experiments.synthetic.paper_hour
export GRIDFREQ_SYNTHETIC_DIR="$GRIDFREQ_OUTPUT_DIR/synthetic/paper_hour"
python -m experiments.pysr.synthetic.run --noisy --minutes 60
python -m experiments.pysr.aggregate --synthetic --noisy --minutes 60
python -m experiments.pysr.synthetic.recompute --noisy --minutes 60
python -m experiments.sindy.synthetic.full --samples 3600
python -m experiments.sindy.synthetic.tune_full --combo-index 0 --run-name continuous
python -m experiments.svise.synthetic.full --combo-index 23 --run-name continuous --double --seed 42
python -m experiments.synthetic.aggregate_full --model sindy --csv
python -m experiments.synthetic.aggregate_full --model svise --csv
```

Omit `--combo-index 0` from the SINDy tuning command to fit all 45 configurations. The SVISE example trains a new double-precision model. The original seed was unavailable and the recovered single-precision variant can encounter numerical failures. See [SVISE environment differences](../external_libs/svise/README.md#historical-synthetic-environment). For comparison, [inspect the saved searches](#inspect-the-saved-parameter-searches). Keep the simulation status alongside RMSE when interpreting rankings.

## Hyperparameter searches

Every method has `empirical.tune` and `synthetic.tune`. The empirical searches sample the 09:00–09:59 window pool. The examples below run one configuration per method. Omit `--combo-index` for an entire local search, or assign one index to each [Slurm task](../slurm/README.md#tune-one-configuration-per-task).

```bash
python -m experiments.sindy.empirical.tune --combo-index 0 --run-name search
python -m experiments.sindy.empirical.aggregate_tuning --run-name search
python -m experiments.svise.empirical.tune --combo-index 0 --run-name search
python -m experiments.svise.empirical.aggregate_tuning --run-name search
python -m experiments.pysr.empirical.tune --combo-index 0 --run-name search
python -m experiments.pysr.aggregate --tuning "$GRIDFREQ_OUTPUT_DIR/empirical/pysr/tuning/search"
```

The CLI index is always zero-based. In the windowed tuning tables SINDy starts at zero while PySR and SVISE start at one. Use the actual parameter columns when relating a table to a run. Synthetic tuning accepts `--minutes 5` or `--minutes 60`. Match this setting at aggregation. For PySR, point `--tuning` to the corresponding `synthetic/pysr/<kind>_<minutes>min/tuning/<run-name>/` directory.

## Julia environment

The PySR checks used Julia 1.10.14, SymbolicRegression.jl 1.11.3, Bumper 0.6.0 and LoopVectorization 0.12.176. To reuse the tested package versions with Julia 1.10.14 on your path, install the Python PySR requirements and run the commands below. The first instantiation needs access to the package registries and artifacts.

```bash
export PYTHON_JULIAPKG_PROJECT="$PWD/outputs/julia"
export PYTHON_JULIAPKG_EXE="$(command -v julia)"
mkdir -p "$PYTHON_JULIAPKG_PROJECT"
cp requirements/julia/*.toml "$PYTHON_JULIAPKG_PROJECT/"
julia --project="$PYTHON_JULIAPKG_PROJECT" -e 'using Pkg; Pkg.instantiate()'
export PYTHON_JULIAPKG_OFFLINE=yes
```

The [Julia lockfile](../requirements/julia/Manifest.toml) describes the verification environment. It does not contain the cluster’s random states.
