# Data and preprocessing

All commands run from the repository root.

## Data Format

Please provide a CSV with a header and one row per second. The three illustrative rows below show the schema. Each training window needs 300 timestamps. Convert other sampling rates explicitly before fitting. Every window uses seconds, angular frequency deviation in rad/s and phase in radians.

```csv
timestamp,freq
2024-01-01 09:00:00,50.010
2024-01-01 09:00:01,50.008
2024-01-01 09:00:02,50.007
```

A Parquet file can have a pandas `DatetimeIndex` or a `timestamp` column. Use sorted, unique timestamps on whole seconds in one time zone, with the time zone removed. Align clock boundaries before dropping the time zone. The frequency column is named `freq` and uses **Hz**. Missing values may be blank or NaN. Encode unreliable readings as NaN if they should be treated as missing.

```bash
export GRIDFREQ_EMPIRICAL=/absolute/path/to/recording.csv
export GRIDFREQ_NOMINAL_HZ=50
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/my-grid"
python -m experiments.empirical.inspect_data
python -m experiments.sindy.empirical.run --run-name first --end-chunk 3
python -m experiments.sindy.empirical.aggregate --run-name first
```

Use a new output directory for each dataset. This protects earlier fits from being combined with unrelated data. The [quick start](../README.md#run-a-first-experiment) generates a complete working example. To try the example at 50 Hz, set `GRIDFREQ_NOMINAL_HZ=50` before generating it and leave that setting in place when reading it.

| Variable | Default | Purpose |
| --- | --- | --- |
| `GRIDFREQ_EMPIRICAL` | Study Parquet file under `dataset/` | Explicit CSV or Parquet path |
| `GRIDFREQ_DATA_DIR` | `dataset/` | Directory to search for the study filename when no explicit path is set |
| `GRIDFREQ_NOMINAL_HZ` | `60` | Frequency subtracted before multiplication by 2π. Use `0` for deviations already expressed in Hz. |
| `GRIDFREQ_OUTPUT_DIR` | `outputs/` | Parent of generated tables, figures, traces and model output |
| `GRIDFREQ_SYNTHETIC_DIR` | `$GRIDFREQ_OUTPUT_DIR/synthetic/data/` | Paired simulation inputs and default generator destination |

The modules read these variables at process start. For the study, restore the 60 Hz default and select the original input. Local pickle support is for trusted legacy files only. Loading an untrusted pickle can execute code.

## Measurement windows

[The shared loader](../experiments/empirical/data.py) reproduces the preprocessing used for the final fits.

1. Interpolate `freq` in time with pandas `limit=10`. This fills at most the first ten existing missing rows in a gap, including longer gaps. Absent timestamps are never inserted.
2. If `QI` exists, reset it to zero for finite readings and two for remaining gaps. This is the historical rule. A nonzero input flag alone does **not** exclude a finite reading. The optional `QU` column is unused.
3. Drop missing or invalid readings. Group by clock-aligned five-minute intervals and keep groups containing exactly 300 valid samples. Index them from zero in chronological order. Changing the data or preprocessing can shift every later window ID.
4. Calculate `ω = 2π(freq − nominal_hz)`. PySR and SINDy use Gaussian smoothing with σ = 15 samples. The main SVISE fit uses σ = 0. Integrate with a cumulative sum at a one-second step and restart phase for each window. Tuning uses windows starting between 09:00 inclusive and 10:00 exclusive.

### Study recording

An Electric Data Recorder at the Korea Institute of Energy Technology (KEN-TECH) recorded the [study data](https://doi.org/10.1145/3861130.3861150) from 15 August 2024 through 31 August 2025. The measurements are **not distributed** with this repository. Supply the original South Korean recording separately as `dataset/South_Korea_2024-08-15_2025-08-31_1s.parquet`, or point `GRIDFREQ_EMPIRICAL` to it. An earlier subset and the full recording have different window IDs. The inspector should report the following counts for the full input.

| Stage | Valid measurements | Complete five-minute windows |
| --- | ---: | ---: |
| Input quality filter | 32,172,226 | 106,328 |
| Study interpolation and updated quality flags | 32,175,922 | 107,059 |

The full file has 33,004,800 rows, including 832,574 missing frequency values. Window 93,070 starts on 2025-07-14 at 06:55:00 and window 106,255 on 2025-08-29 at 05:00:00. Use these as alignment checks for the paper figures.

## Synthetic inputs

### Paired Model 2 trajectories

```bash
export GRIDFREQ_SYNTHETIC_DIR="$PWD/outputs/traces/30days"
python -m experiments.synthetic.generate
```

The [generator](../experiments/synthetic/generate.py) uses the [archived parameters](../reference/synthetic/ground_truth_params.json) and seed 42. The default 30 days give 2,592,000 samples, 8,640 five-minute windows or 720 one-hour windows before filtering. The generator refuses to replace existing traces unless given `--overwrite`. Keep experiments with different parameters in separate directories.

- `synthetic_without_wiener.npz` and `synthetic_with_wiener.npz` each contain equal-length, finite 1D arrays `omega` and `theta`. Use the same names and layout for your own paired simulations.
- `ground_truth_params.json` records the parameters used. Supply this file for other simulations to compare recovered coefficients against their own `c_1`, `c_2` and `Delta_P`. Without it the comparison scripts use the study’s archived values.
- `--example-csv` exports the noisy trace in Hz with artificial timestamps beginning at 09:00 on 2024-01-01. The measurement pipeline reconstructs phase from frequency.
- `--samples` changes the duration. `--sigma 0`, `--sigma 15` and `--sigma 60` select archived parameter estimates. Here σ denotes detrending during **parameter estimation**. To estimate parameters from a supplied recording, use `--estimate` with a fresh output directory.

The [Euler–Maruyama model](../experiments/synthetic/model.py) evolves phase with the previous angular velocity. The drift is `c_1 ω + c_2 θ + ΔP P(t) sign(t)`. The noisy path adds a Wiener increment scaled by `epsilon`. Both paths use the same initial conditions.

The paper describes hourly changes in the forcing. With the saved hourly dispatch setting, the implementation keeps the intensity at one throughout each hour and switches the sign every six hours. The generator preserves this behavior to reproduce the archived trajectories.

### Long traces used in archived comparisons

For the reported SVISE example and small training runs, `python -m experiments.synthetic.paper_hour` verifies the fit and exports the [first hour](../reference/synthetic/noisy_hour.csv) as `$GRIDFREQ_OUTPUT_DIR/synthetic/paper_hour/synthetic_with_wiener.npz`. No original measurements or full-length traces are required for that example.

The pointwise baseline and noisy SINDy and SVISE runs used separate **32,172,226-sample** inputs. These are distinct from the 30-day simulations. The exact generator for this long realization was absent from the source snapshot. Extending `--samples` does not recover it. The published rounded coefficients also differ slightly from the archived 30-day estimates.

If you have the supplementary `grid-frequency-synthetic-traces.zip`, extract it to its own directory. Verify the files with the [recorded SHA-256 hashes](../reference/synthetic/long_trace_sha256.txt) and set `GRIDFREQ_SYNTHETIC_DIR` to that directory.

```bash
export GRIDFREQ_SYNTHETIC_DIR=/absolute/path/to/extracted-traces
hashes="$PWD/reference/synthetic/long_trace_sha256.txt"
(cd "$GRIDFREQ_SYNTHETIC_DIR" && shasum -a 256 -c "$hashes")
```

The noisy NPZ contains both state variables. The noiseless NPY supplies angular velocity only for the pointwise baseline. For windowed noiseless fits, switch back to the paired 30-day directory. The long data cover 107,240 complete five-minute windows or 8,936 complete hours. The last partial interval is discarded.
