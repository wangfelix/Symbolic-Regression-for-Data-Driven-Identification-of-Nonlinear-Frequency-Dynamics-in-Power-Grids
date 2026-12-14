# Symbolic Regression for Data-Driven Identification of Nonlinear Frequency Dynamics in Power Grids

This is the repository for the paper [Data-Driven Identification of Nonlinear Frequency Dynamics in the South Korean Power Grid Using Symbolic Regression](https://doi.org/10.1145/3861130.3861150).

Felix Wang, Maily Doan, Xinyi Wen and Benjamin Schäfer<br>
*ACM SIGEnergy Energy Informatics Review* 6(3), 257–268 (2026). [[PDF](https://dl.acm.org/doi/pdf/10.1145/3861130.3861150)] [[CITATION.cff](CITATION.cff)]

| (a) PySR | (b) SVISE | (c) SINDy |
| :---: | :---: | :---: |
| [![PySR simulation follows the initial rise, decline and late recovery in the smoothed frequency signal.](docs/figures/forward-pysr.png)](docs/figures/forward-pysr.png) | [![SVISE simulation levels off towards the end of the window. The shaded region shows the diffusion band.](docs/figures/forward-svise.png)](docs/figures/forward-svise.png) | [![SINDy simulation follows both changes in direction but underestimates the depth of the dip near 200 seconds.](docs/figures/forward-sindy.png)](docs/figures/forward-sindy.png) |

**Forward simulated Trajectories** (dashed red) and measurements (blue) show the angular frequency deviation (ω) over the same five-minute window in the South Korean power grid. [Reproduce the plots](docs/reproduction.md#paper-figures)

## Methods

The experiments identify differential equations for angular frequency deviation `ω` and phase `θ` from 1`Hz` power grid frequency measurement samples. You can train on synthetic traces, supply your own dataset.

The table below provides links to the system identification scripts for each method, and for both empirical and synthetic datasets, along with their respective Python dependencies.

| Method | Measurements | Simulations | Python dependencies |
| --- | --- | --- | --- |
| PySR (symbolic regression by evolutionary search) | [Empirical](experiments/pysr/empirical) | [Synthetic](experiments/pysr/synthetic) | [PySR and Julia bridge](requirements/pysr.txt) |
| SINDy (sparse regression on polynomial features) | [Empirical](experiments/sindy/empirical) | [Synthetic](experiments/sindy/synthetic) | [Base environment](requirements.txt) |
| SVISE (variational inference for stochastic dynamics) | [Empirical](experiments/svise/empirical) | [Synthetic](experiments/svise/synthetic) | [PyTorch and study copy of SVISE](requirements/svise.txt) |

## Run a first experiment

Start in the repository root with Python 3.11. The following example runs on CPU and requires no external dataset.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m experiments.synthetic.generate --samples 7200 --example-csv
python -m experiments.sindy.synthetic.run --run-name demo --end-chunk 3
python -m experiments.sindy.synthetic.aggregate --run-name demo
```

This generates two hours of paired noisy and noiseless trajectories, fits four five-minute windows of noisy data and evaluates the recovered equations. Inspect `all_chunks_combined.csv` and `aggregated_summary.json` in `outputs/synthetic/sindy/noisy_5min/demo/`. The summary reports the number of stable simulations and their errors. Small runs can have few stable windows.

### Try the measurement pipeline

The example also writes a synthetic 1 Hz CSV. Replace the path with your own CSV or Parquet file when ready.

```bash
export GRIDFREQ_EMPIRICAL="$PWD/outputs/synthetic/data/example.csv"
python -m experiments.empirical.inspect_data
python -m experiments.sindy.empirical.run --run-name example --end-chunk 3
python -m experiments.sindy.empirical.aggregate --run-name example
```

The example has 24 complete windows. The [data guide](docs/data.md) describes the timestamp and frequency columns, missing values, 50 Hz grids, and how to set a separate output directory. Set `GRIDFREQ_EMPIRICAL` to the study recording or unset it before reproducing empirical results.

### Add another method

Install either or both sets of dependencies from the repository root. Each includes the base packages.

```bash
python -m pip install -r requirements/pysr.txt
python -m pip install -r requirements/svise.txt
```

PySR starts Julia. Its first fit may need network access and time to install and precompile Julia packages. SVISE uses the [study’s modified library](external_libs/svise). These short runs use small training budgets. The study defaults use noiseless data for PySR and noisy data for SVISE. Add `--noisy` to the PySR command to use the same noisy input as SVISE and SINDy.

```bash
python -m experiments.pysr.synthetic.run --end-chunk 1 --niter 1 --seed 42
python -m experiments.svise.synthetic.run --run-name demo --end-chunk 0 --epochs 10 --seed 42
```

PySR takes an **exclusive** end index. SINDy and SVISE take **inclusive** end indices. Omit the range to process all available windows. PySR and SVISE accept an optional `--seed` for [repeatable window fits](docs/reproduction.md#repeat-a-window-fit). Run any module with `--help` to see its options.

## Reproduce the study

With just the base packages you can replay the reported SVISE equation on the included hour of noisy synthetic data.

```bash
python -m experiments.synthetic.paper_hour
python -m experiments.analysis.table --with-baselines
```

The first command recovers the physical coefficients from the saved scaled fit and repeats the forward simulation. It verifies both the coefficients and the reported run’s divergence status. The second prints the reference scores and their denominators.

The download includes the fitted equations and result tables for all three methods. To recalculate the coefficient statistics for Figure 4 from the saved fits, run the following commands in the base environment.

```bash
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/reproduction"
python -m experiments.restore
python -m experiments.analysis.coefficients --from-run paper
```

This works offline after installation, including from a source ZIP. The `restore` command unpacks the empirical fits by default. Use `python -m experiments.restore --dataset synthetic` for the synthetic fits. You can skip unpacking when training on your own data.

- [Reproduction guide](docs/reproduction.md) covers the paper’s figures, error metrics, denominators, hyperparameters and limits of the archived evidence.
- [Reference data](reference/README.md) describes the included model fits, numerical summaries and simulation inputs.
- [Slurm instructions](slurm/README.md) explain how to distribute training and tuning over an array of jobs.

Rescoring the empirical models requires the [South Korean recording](docs/data.md#study-recording). Repeating the pointwise comparisons also requires the [long synthetic traces](docs/data.md#long-traces-used-in-archived-comparisons). Both are separate inputs. To draw Figure 4 directly from the saved plotting values, run `python -m experiments.analysis.coefficients`. Generated tables, plots and training artifacts go under `outputs/` by default.

## Development

Run the base test suite with `python -m pip install -r requirements/dev.txt` followed by `python -m pytest`. The tests use small synthetic fixtures. PySR and SVISE training require their respective optional packages.

The included SVISE library retains its [GPLv3 license](external_libs/svise/LICENSE).

## Citation

If you use this code or the fitted models in your research, please cite our paper.

*[Data-Driven Identification of Nonlinear Frequency Dynamics in the South Korean Power Grid Using Symbolic Regression](https://doi.org/10.1145/3861130.3861150)*<br>
Felix Wang, Maily Doan, Xinyi Wen and Benjamin Schäfer<br>
*ACM SIGEnergy Energy Informatics Review* 6(3), 257–268 (2026). [[PDF](https://dl.acm.org/doi/pdf/10.1145/3861130.3861150)] [[CITATION.cff](CITATION.cff)]

```bibtex
@article{Wang2026FrequencyDynamics,
  author  = {Wang, Felix and Doan, Maily and
             Wen, Xinyi and Sch{\"a}fer, Benjamin},
  title   = {Data-Driven Identification of Nonlinear Frequency Dynamics
             in the {South Korean} Power Grid Using Symbolic Regression},
  journal = {ACM SIGEnergy Energy Informatics Review},
  volume  = {6},
  number  = {3},
  pages   = {257--268},
  year    = {2026},
  doi     = {10.1145/3861130.3861150},
  url     = {https://doi.org/10.1145/3861130.3861150}
}
```
