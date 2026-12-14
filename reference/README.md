# Saved models and data for the paper

Use these files to check the paper’s results or compare a new fit with the study. The small files let you inspect the scores, draw Figure 4 and replay one simulated hour. The two compressed archives contain the individual model fits. New experiments write to `outputs/` by default.

## Inspect the results offline

```bash
python -m experiments.analysis.table --with-baselines
python -m experiments.analysis.coefficients
python -m experiments.synthetic.paper_hour
```

Run these commands from the repository root with the [base environment](../README.md#run-a-first-experiment). They read the included files directly.

## Unpack the fit tables

The download includes the fitted equations, coefficients and error statistics in two archives.

| Archive | Contents | Output directory |
| --- | --- | --- |
| [empirical/fits.tar.xz](empirical/fits.tar.xz) | 6 CSV files from the measurement study | `$GRIDFREQ_OUTPUT_DIR/empirical/` |
| [synthetic/fits.tar.xz](synthetic/fits.tar.xz) | 615 CSV files from windowed simulations and 105 JSON files from parameter searches | `$GRIDFREQ_OUTPUT_DIR/synthetic/` |

```bash
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/reproduction"
python -m experiments.restore
python -m experiments.restore --dataset synthetic
```

The first Python command unpacks the empirical fits and the second unpacks the synthetic fits. Both run offline using Python’s standard library. Append `--method pysr`, `--method sindy` or `--method svise` to select one method. Each command checks the archive’s SHA-256 checksum, skips identical files and stops if a file would be overwritten.

You can now [recalculate Figure 4](../docs/reproduction.md#recalculate-figure-4-from-the-saved-fits), [expand the PySR equations](../docs/reproduction.md#expand-the-saved-pysr-equations) or [summarize the synthetic parameter searches](../docs/reproduction.md#inspect-the-saved-parameter-searches). Repeating the forward simulations also requires the corresponding [recording or simulated trajectories](../docs/data.md).

PySR stores the saved coefficients in `archived_coefficients.csv`. Expanding the equations again writes `results_recomputed_coefs.csv`. Analyses prefer this new table when present.

## Individual results and inputs

| Path | Origin and use |
| --- | --- |
| [empirical/reanalysis.csv](empirical/reanalysis.csv) | Counts and errors from rescoring the included fits against the original recording. The SINDy training row records a count only. |
| [empirical/sindy_summary.json](empirical/sindy_summary.json), [empirical/svise_summary.json](empirical/svise_summary.json) | Original error summaries for the degree-three SINDy and SVISE models in Table 3. |
| [empirical/coefficients.csv](empirical/coefficients.csv) | Rounded coefficient values and error bars used to draw Figure 4. |
| `empirical/*_93070.csv`, `empirical/*_106255.csv` | Individual fits for Figures 2 and 3. These figures use degree-two SINDy and the main SVISE model. The PySR equation for window 106,255 is the minimum-loss entry from a separate search. |
| `empirical/*_tuning.csv` | Hyperparameter combinations and scores for all three methods on the measured data. |
| `synthetic/ground_truth*.json` | Saved Model 2 parameter estimates for detrending widths 0, 15 and 60. The unsuffixed parameter file uses σ = 60. |
| [synthetic/pointwise_baseline.json](synthetic/pointwise_baseline.json) | Original pointwise errors for the four baseline comparisons. The [hash list](synthetic/long_trace_sha256.txt) identifies the separate simulation inputs. |
| [synthetic/noisy_hour.csv](synthetic/noisy_hour.csv) | First 3,600 pairs of simulated ω and θ from the long noisy NPZ, exported at round-trip precision. Used by `python -m experiments.synthetic.paper_hour`. |
| `synthetic/pysr_tuning_*.csv`, [synthetic/sindy_noisy_5min.json](synthetic/sindy_noisy_5min.json) | PySR searches for five-minute and hourly windows, plus the SINDy summary for noisy five-minute windows. |
| [synthetic/svise_full_settings.csv](synthetic/svise_full_settings.csv), [synthetic/svise_combo_023.json](synthetic/svise_combo_023.json) | The 60 SVISE configurations and the one-hour fit with the reported coefficients. Its forward simulation exceeded the stability cutoff. |
