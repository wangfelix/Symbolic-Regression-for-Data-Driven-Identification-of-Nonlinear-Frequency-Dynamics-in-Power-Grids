# Results index

The [tutorial](../docs/tutorial.md#reproduce-the-synthetic-results) shows how to reproduce the synthetic results and [inspect the saved measurement scores](../docs/tutorial.md#inspect-the-measurement-results).

## Measurement experiments

| Method | Hyperparameter search | Performance | Forward simulation, window 106255 | Preprocessing, window 93070 |
| --- | --- | --- | --- | --- |
| PySR | [Settings and scores](empirical/pysr_tuning.csv) | [Summary](empirical/pysr_summary.json) | [Equation](empirical/pysr_106255.csv) | — |
| SINDy | [Settings and scores](empirical/sindy_tuning.csv) | [Summary](empirical/sindy_summary.json) | [Equation](empirical/sindy_106255.csv) | [Equation](empirical/sindy_93070.csv) |
| SVISE | [Settings and scores](empirical/svise_tuning.csv) | [Summary](empirical/svise_summary.json) | [Equation](empirical/svise_106255.csv) | [Equation](empirical/svise_93070.csv) |

- [Performance across methods](empirical/reanalysis.csv) and [coefficient statistics](empirical/coefficients.csv)
- [Equations and scores for individual five-minute windows](empirical/fits.tar.xz)
- [1D-L-KM baseline errors](synthetic/pointwise_baseline.json) and [simulation checksums](synthetic/long_trace_sha256.txt)

## Synthetic experiments

| Method | Tuning on one-hour windows | Results |
| --- | --- | --- |
| PySR | [Settings and scores](synthetic/pysr_tuning_60min.csv) | [720 equations from noiseless one-hour windows](synthetic/fits.tar.xz) |
| SINDy | [Settings and scores](synthetic/sindy_tuning_60min.csv) | [45 configurations on the noisy hour](synthetic/sindy_hour_search.csv) |
| SVISE | [Settings and scores](synthetic/svise_tuning_60min.csv) | [60 configurations on the noisy hour](synthetic/svise_hour_search.csv), [settings](synthetic/svise_full_settings.csv) and [equation from configuration 23](synthetic/svise_combo_023.json) |

- [Noisy one-hour trajectory for SINDy and SVISE](synthetic/noisy_hour.csv)
- Model 2 parameters for detrending widths of [0](synthetic/ground_truth_sigma0.json), [15](synthetic/ground_truth_sigma15.json) and [60 samples](synthetic/ground_truth_params.json)
- [All synthetic equations and scores](synthetic/fits.tar.xz)
