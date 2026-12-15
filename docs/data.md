# Dataset formats

Choose the format that matches the quantities you have. All three methods use one sample per second.

| Your data | File format | Pipeline |
| --- | --- | --- |
| Frequency measurements in Hz | CSV or Parquet with timestamps | [Fit a recording](tutorial.md#fit-your-own-recording) |
| Simulated angular frequency deviation and phase | NumPy NPZ with two arrays | [Fit simulated data](reproduction.md#fit-models-to-generated-data) |

## Empirical Frequency Dataset

A CSV needs a header and two columns named `timestamp` and `freq`. These are the first three rows of a 50 Hz example.

```csv
timestamp,freq
2024-01-01 09:00:00,50.010
2024-01-01 09:00:01,50.008
2024-01-01 09:00:02,50.007
```

| Field | Required | Format |
| --- | --- | --- |
| `timestamp` | Yes | Unique timestamps in increasing order, on whole seconds. Use one time zone and remove the time zone information before saving. |
| `freq` | Yes | Numeric frequency in Hz. Use a blank field or `NaN` for a missing reading. |
| `QI` | No | Quality flag. Zero marks a valid sample in the initial inspection. The loader recomputes this flag after interpolation. |

Parquet accepts the same columns or a pandas `DatetimeIndex` in place of `timestamp`. The loader ignores additional columns. Resample higher-rate data to 1 Hz before export.

Set `GRIDFREQ_EMPIRICAL` to the path of your file. Without this variable, the loader looks for `recording.csv`, then `recording.parquet`, in `dataset/` or the directory specified by `GRIDFREQ_DATA_DIR`.

| Values in `freq` | `GRIDFREQ_NOMINAL_HZ` | Example |
| --- | ---: | ---: |
| Absolute frequency on a 50 Hz grid | `50` | `50.010` |
| Absolute frequency on a 60 Hz grid | `60` (default) | `60.010` |
| Deviation from the nominal frequency, in Hz | `0` | `0.010` |

The three examples give the same angular frequency deviation of approximately 0.06283 rad/s. The loader computes `ω = 2π(freq − nominal_hz)` and integrates ω over each window to obtain phase θ in radians.

### Window boundaries and missing values

A five-minute window needs 300 valid samples. Windows start on clock boundaries such as 09:00:00, 09:05:00 and 09:10:00. The first ends at 09:04:59. Complete windows receive consecutive indices starting at zero.

- Keep a timestamped row for each missing sample you want to interpolate. The loader fills up to the first ten missing values per gap using time interpolation. It does not insert absent timestamps.
- If a quality flag marks an unreliable measurement, replace its `freq` value with `NaN` before export. After interpolation, finite values receive `QI = 0` and remaining gaps receive `QI = 2`.
- Windows with fewer than 300 valid samples are skipped. The [training scripts](commands.md) use the resulting window indices.

### Dataset check

```bash
python -m experiments.empirical.inspect_data --data recording.csv
```

Replace `recording.csv` with your CSV or Parquet path. The inspector prints the number of complete windows before and after interpolation. Fitting requires at least one complete window. The separate 09:00–09:59 count is the pool for hyperparameter tuning.

## Synthetic Dataset

Set `GRIDFREQ_SYNTHETIC_DIR` to the directory containing the NPZ files. Its default is `$GRIDFREQ_OUTPUT_DIR/synthetic/data/`, with `GRIDFREQ_OUTPUT_DIR` defaulting to `outputs/`. Supply the file for the input selected by your command.

| Filename | Contents |
| --- | --- |
| `synthetic_with_wiener.npz` | Trajectory with Wiener noise |
| `synthetic_without_wiener.npz` | Noiseless trajectory |
| `ground_truth_params.json` | 1D-L-KM (Model 2) parameters used to generate the trajectories |

Each NPZ contains two equal-length, one-dimensional arrays of finite real numbers. Both start at the same instant, with one second between samples. Store the values as floating-point arrays to retain precision during smoothing.

| Array | Quantity | Unit |
| --- | --- | --- |
| `omega` | Angular frequency deviation | rad/s |
| `theta` | Phase | rad |

For example, save arrays from a simulation with `np.savez("synthetic_with_wiener.npz", omega=omega, theta=theta)`. The first sample begins the first window. Five-minute windows use 300 samples and hourly windows use 3,600. Any incomplete final window is dropped. A constant or nearly constant noiseless window may be skipped.

### Compare identified coefficients with simulation inputs

The comparison scripts check how closely the coefficients in the identified equation match the 1D-L-KM parameters you used to generate the trajectories. These simulation inputs are the ground truth for your synthetic dataset.

- **If you use the provided generator [generate.py](../experiments/synthetic/generate.py)**, it saves `ground_truth_params.json` alongside the NPZ files automatically. This also applies when you use [`--estimate`](commands.md#generate-synthetic-inputs) to estimate the parameters from your own measurements.
- **If you use your own simulator**, copy the [parameter template](../reference/synthetic/ground_truth_params.json) to `$GRIDFREQ_SYNTHETIC_DIR/ground_truth_params.json`. Enter the values of `c_1`, `c_2_decay`, `c_2` and `Delta_P` used in your simulation, with `c_2 = c_1 × c_2_decay`. If you omit the file, the scripts use the parameters we estimated from South Korean grid measurements as the reference.

For example, if you simulated with `c_1 = -0.01`, the JSON entry is `"c_1": -0.01`. If SINDy identifies an ω coefficient of `-0.009`, the relative error is 10%.

### Check a trajectory

Run this check from the repository root with `GRIDFREQ_SYNTHETIC_DIR` set to your input directory. Use `noisy=False` for the noiseless file.

```bash
python - <<'PY'
from experiments.synthetic.data import load_trace, trace_path

omega, theta = load_trace(trace_path(noisy=True))
print(len(omega), "samples")
print(len(omega) // 300, "five-minute windows")
print(len(omega) // 3600, "hourly windows")
PY
```

The [swing equation tutorial](tutorial.md#1-generate-one-hour) generates both NPZ files and a complete example CSV from the same simulation.
