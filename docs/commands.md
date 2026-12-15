# Command-line reference

Run commands from the repository root with the [environment for your method](../README.md#installation) active. Add `--help` to a command to display its options. For a first run, follow the [swing equation tutorial](tutorial.md) or [fit your own recording](tutorial.md#fit-your-own-recording).

## Training scripts

The examples in the last column select the first **four** five-minute windows. Window indices start at zero. PySR stops **before** the end index. SINDy and SVISE **include** it.

| Method | Input | Bash command |
| --- | --- | --- |
| PySR | [Measurements](../experiments/pysr/empirical/run.py) | `python -m experiments.pysr.empirical.run --end-chunk 4` |
| PySR | [Simulation](../experiments/pysr/synthetic/run.py) | `python -m experiments.pysr.synthetic.run --noisy --end-chunk 4` |
| SINDy | [Measurements](../experiments/sindy/empirical/run.py) | `python -m experiments.sindy.empirical.run --run-name first --end-chunk 3` |
| SINDy | [Simulation](../experiments/sindy/synthetic/run.py) | `python -m experiments.sindy.synthetic.run --run-name first --end-chunk 3` |
| SVISE | [Measurements](../experiments/svise/empirical/run.py) | `python -m experiments.svise.empirical.run --run-name first --end-chunk 3` |
| SVISE | [Simulation](../experiments/svise/synthetic/run.py) | `python -m experiments.svise.synthetic.run --run-name first --end-chunk 3` |

### Shared options

| Argument | Applies to | Default | Effect |
| --- | --- | --- | --- |
| `--start-chunk N` | All six scripts | `0` | Start at index N, inclusive. |
| `--end-chunk N` | All six scripts | All remaining windows | Stop before N for PySR or after N for SINDy and SVISE. For SINDy and SVISE, `-1` selects the last window. |
| `--minutes 5` or `--minutes 60` | All synthetic runs | `5` | Set the length of each simulated window. Measurements always use five minutes. |
| `--run-name NAME` | SINDy and SVISE | Timestamped folder | Name the run directory. Supply the same name when aggregating. |
| `--seed N` | PySR and SVISE | Random | Derive a repeatable seed per window from N and its index. Use an integer from 0 to 4,294,967,295. |

For a single window at index 7, use `--start-chunk 7 --end-chunk 8` for PySR or `--start-chunk 7 --end-chunk 7` for SINDy and SVISE.

### PySR

| Argument | Applies to | Default | Effect |
| --- | --- | --- | --- |
| `--niter N` | Both runs | `100` | Set the number of search iterations per window. |
| `--dry-run` | Both runs | Off | Train on at most two windows. This still runs Julia and writes results. |
| `--data FILE` | Both runs | [Configured input](#input-and-output-paths) | Read a particular recording or NPZ trace. |
| `--out DIR` | Both runs | Method’s `chunks/` directory | Write per-window results here. Pass the same path to `experiments.pysr.aggregate --input-dir DIR`. |
| `--noisy` | Synthetic | Off | Use the noisy trajectory. Repeat the flag when aggregating and recomputing. |

With `--seed`, PySR uses deterministic serial search within each window. Separate independent searches with different `GRIDFREQ_OUTPUT_DIR` values because PySR names each result file by its window range.

### SINDy

| Argument | Applies to | Default | Effect |
| --- | --- | --- | --- |
| `--degree N` | Measurements | `3` | Set the maximum polynomial degree to 1, 2 or 3. |
| `--threshold X` | Measurements | `1e-6` | Set the nonnegative coefficient threshold for sequentially thresholded least squares. |

The synthetic runner uses noisy input, degree 1, Gaussian smoothing with σ = 15 samples and a threshold of `1e-10`. For noiseless hourly windows use `python -m experiments.sindy.synthetic.noiseless --run-name quiet`, followed by `python -m experiments.sindy.synthetic.noiseless_stats --run-name quiet`.

### SVISE

| Argument | Applies to | Default | Effect |
| --- | --- | --- | --- |
| `--epochs N` | Both runs | `10000` | Cap training epochs per window. Early stopping can end training sooner. |
| `--preset NAME` | Measurements | `combo5` | Select `combo5`, `combo38` or `legacy` from the [model settings](../experiments/svise/empirical/run.py). |
| `--workers N` | Measurements | `1` | Train N windows concurrently on the local machine. |
| `--noiseless` | Synthetic | Off | Use the noiseless trace and degree-one preset. Aggregate with `experiments.svise.synthetic.aggregate_noiseless`. |

For noiseless SVISE runs, the range selects positions among windows that pass the activity filter. The result table also stores the original window indices.

## Input and output paths

Set variables with `export` in the shell that runs the commands. See [dataset formats](data.md) for units and file contents.

| Variable | Default | Purpose |
| --- | --- | --- |
| `GRIDFREQ_EMPIRICAL` | `recording.csv` or `recording.parquet` under the data directory | Full path to your frequency recording. |
| `GRIDFREQ_DATA_DIR` | `dataset/` | Directory searched when no recording path is set. |
| `GRIDFREQ_NOMINAL_HZ` | `60` | Nominal grid frequency in Hz. Use `0` for deviations already expressed in Hz. |
| `GRIDFREQ_OUTPUT_DIR` | `outputs/` | Parent directory for identified equations, scores and plots. |
| `GRIDFREQ_SYNTHETIC_DIR` | `$GRIDFREQ_OUTPUT_DIR/synthetic/data/` | Directory containing the simulated traces. |

## Generate synthetic inputs

Use `python -m experiments.synthetic.generate` with the following options.

| Argument | Default | Effect |
| --- | --- | --- |
| `--samples N` | `2592000` | Generate N one-second samples per trace, with a minimum of 300. |
| `--seed N` | `42` | Set the simulation seed. |
| `--paper-coefficients` | Off | Use the [published control coefficients](tutorial.md#simulate-the-linear-swing-equation) with the saved forcing and noise amplitudes. Use this flag on its own without `--sigma` or `--estimate`. |
| `--sigma N` | `60` | Select parameter estimates for detrending widths 0, 15 or 60. With `--estimate`, use any nonnegative integer. |
| `--estimate` | Off | Estimate Model 2 coefficients from your measurement series. |
| `--data-path FILE` | Configured recording | Select a recording for `--estimate`. |
| `--output-dir DIR` | `GRIDFREQ_SYNTHETIC_DIR` | Write the two traces and parameter JSON here. |
| `--example-csv` | Off | Also export the noisy trace as timestamped frequency in Hz. |
| `--plot` | Off | Plot a diagnostic view of the noiseless trajectory. |
| `--overwrite` | Off | Allow existing generated files in the destination to be replaced. |

## Fit a continuous synthetic segment

Use `python -m experiments.sindy.synthetic.full` or `python -m experiments.svise.synthetic.full` to fit the beginning of a trace as one segment. The [one-hour example](tutorial.md#2-recover-the-control-coefficients-with-sindy) compares the recovered drift coefficients against `ground_truth_params.json`.

| Argument | Applies to | Default | Effect |
| --- | --- | --- | --- |
| `--samples N` | Both | SINDy 86,400, SVISE 2,592,000 or 3,600 with `--combo-index` | Use up to N samples. |
| `--sigma X` | Both | SINDy 60, SVISE 0 or the selected configuration | Gaussian smoothing width in seconds. Zero uses the original states. |
| `--noiseless` | SINDy | Off | Use the trace without Wiener noise. |
| `--combo-index N` | SVISE | Off | Select one of the [60 configurations](../reference/synthetic/svise_full_settings.csv), indexed from 0 to 59. |
| `--run-name NAME` | SVISE with `--combo-index` | Timestamped folder | Name the parameter search directory. |
| `--double` | SVISE | Off | Use double precision for training. |
| `--seed N` | SVISE | Random | Set the NumPy and PyTorch seeds. |
| `--epochs N` | SVISE | `10000` | Cap the number of training epochs. |
| `--time-scale X` | SVISE without `--combo-index` | `30` | Set seconds per unit of model time. A search configuration scales the entire trace to ten time units. |

## Aggregate and plot results

The following modules use the same `python -m experiments.` prefix as the training commands. Replace `NAME` with your run name. Set `--minutes` consistently for simulated data.

| Module | Arguments | Result |
| --- | --- | --- |
| `empirical.inspect_data` | `--data FILE` (optional) | Count complete windows and report missing values. |
| `sindy.empirical.aggregate` or `svise.empirical.aggregate` | `--run-name NAME` | Combine the per-window results and evaluate the trajectories. |
| `svise.empirical.best_chunks` | `--run-dir NAME`, optional `--top K` and `--sort-by FIELD` | Rank windows by their recorded error. Defaults to the 10 lowest `Sim_RMSE_Omega` values. Other fields are `Orig_RMSE_Omega` and `Sim_RMSE_Total`. |
| `sindy.synthetic.aggregate` | `--run-name NAME --minutes 5` | Evaluate the equations SINDy identified from noisy data. |
| `svise.synthetic.aggregate` | `--run-name NAME --minutes 5 --scaled` | Evaluate the equations SVISE identified from noisy data in centered coordinates. Omit `--scaled` for rounded physical coefficients. |
| `pysr.aggregate` | Add `--synthetic` for simulated data and match `--minutes` and `--noisy` to the training command. | Combine window results into `results_all_combined.csv`. |
| `pysr.empirical.recompute` | `--coefficients-only`, `--from-coefficients` or `--full-expressions` | Expand expressions, use existing coefficients or simulate complete expressions. |
| `pysr.synthetic.recompute` | Match `--minutes` and `--noisy` to the training command. | Expand the equations and summarize saved errors. |
| `analysis.recording` | `--date YYYY-MM-DD`, `--lag-minutes N` and `--data FILE` are optional. | Plot the frequency profile, density and autocorrelation. |
| `analysis.forward` or `analysis.preprocessing` | `--run-name NAME --chunk N` | Compare simulated trajectories for a measurement window. Use `--fit-dir DIR` instead of `--run-name` for separate `<method>_<index>.csv` files. |
| `analysis.coefficients` | `--from-run NAME` or `--csv FILE` | Compare coefficient magnitudes from identified equations or a [summary table](../reference/empirical/coefficients.csv). |
| `restore` | `--dataset empirical` or `--dataset synthetic`, optionally `--method pysr`, `sindy` or `svise` | Extract [identified equations and scores](../reference/README.md#individual-window-results). Defaults to all three methods on measurements. |

### Plot simulated trajectories

Check the [stability counts](tutorial.md#6-compare-the-results) before choosing a window. The `best_chunks` ranking uses training errors and can include trajectories that exceed the stability limit. Replace `N` with the zero-based window index. These modules use the same measurement input and output directory as the training commands.

| Module | Window selection | Other options |
| --- | --- | --- |
| `pysr.empirical.plot` | `--chunks N` | `--csv FILE` selects a results table. `--train-missing` fits any requested windows absent from that table. |
| `sindy.empirical.plot` | `--run-name NAME --chunks N` | Use the same name as the SINDy training run. |
| `svise.empirical.plot` | `--run-dir NAME --chunks N` | Use the SVISE run name or an absolute path. |

Each method accepts several indices after `--chunks`. Alternatively, `--best K` selects K windows with the lowest recorded errors. Use a common window for a direct comparison. For example, `experiments.analysis.forward --run-name first --chunk N` plots all three simulated trajectories, and `experiments.analysis.preprocessing --run-name first --chunk N` compares the raw and smoothed inputs.

## Hyperparameter searches

For each method, replace `.run` with `.tune` to search configurations. Use `--combo-index N` for a single zero-based configuration and `--run-name NAME` to group results. Measurement searches draw from windows starting between 09:00 inclusive and 10:00 exclusive. Synthetic searches support `--minutes 5` and `--minutes 60`.

Run `python -m experiments.sindy.empirical.tune --help` for an example. See the [Slurm guide](../slurm/README.md) to distribute configurations across jobs.

## Julia environment

PySR starts Julia on its first training run. To use the pinned Julia packages, install `requirements/pysr.txt` and make Julia 1.10.14 available on your path. In the same shell, create a separate environment from the [Julia lockfile](../requirements/julia/Manifest.toml).

```bash
export PYTHON_JULIAPKG_PROJECT="$PWD/outputs/julia"
export PYTHON_JULIAPKG_EXE="$(command -v julia)"
mkdir -p "$PYTHON_JULIAPKG_PROJECT"
cp requirements/julia/*.toml "$PYTHON_JULIAPKG_PROJECT/"
julia --project="$PYTHON_JULIAPKG_PROJECT" -e 'using Pkg; Pkg.instantiate()'
export PYTHON_JULIAPKG_OFFLINE=yes
```

The first installation needs network access to the registries and packages. The lockfile includes SymbolicRegression.jl, Bumper and LoopVectorization.
