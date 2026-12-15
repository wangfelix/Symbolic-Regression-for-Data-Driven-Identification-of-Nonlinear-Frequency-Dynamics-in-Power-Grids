# Symbolic Regression for Data-Driven Identification of Nonlinear Frequency Dynamics in Power Grids

This is the repository for the paper [Data-Driven Identification of Nonlinear Frequency Dynamics in the South Korean Power Grid Using Symbolic Regression](https://doi.org/10.1145/3861130.3861150).

Felix Wang, Maily Doan, Xinyi Wen and Benjamin Schäfer<br>
*ACM SIGEnergy Energy Informatics Review* 6(3), 257–268 (2026). [[PDF](https://dl.acm.org/doi/pdf/10.1145/3861130.3861150)] [[CITATION.cff](CITATION.cff)]

| (a) PySR | (b) SVISE | (c) SINDy |
| :---: | :---: | :---: |
| [![PySR simulation follows the initial rise, decline and late recovery in the smoothed frequency signal.](docs/figures/forward-pysr.png)](docs/figures/forward-pysr.png) | [![SVISE simulation levels off towards the end of the window. The shaded region shows the diffusion band.](docs/figures/forward-svise.png)](docs/figures/forward-svise.png) | [![SINDy simulation follows both changes in direction but underestimates the depth of the dip near 200 seconds.](docs/figures/forward-sindy.png)](docs/figures/forward-sindy.png) |

**Forward simulations** (dashed red) and 1 Hz measurements (blue) show the angular frequency deviation ω over a five-minute window in the South Korean power grid.

## Methods

We use PySR, SINDy and SVISE to identify nonlinear differential equations governing power grid frequency dynamics, including powers and interactions of the two state variables angular frequency deviation ω and phase θ.

The table links to the system identification scripts for empirical and simulated data.

| Method | Empirical Data | Synthetic Data | Python dependencies |
| --- | --- | --- | --- |
| PySR (evolutionary symbolic regression) | [Empirical](experiments/pysr/empirical/run.py) | [Synthetic](experiments/pysr/synthetic/run.py) | [PySR and Julia bridge](requirements/pysr.txt) |
| SINDy (sparse regression on polynomial features) | [Empirical](experiments/sindy/empirical/run.py) | [Synthetic](experiments/sindy/synthetic/run.py) | [Base environment](requirements.txt) |
| SVISE (variational inference for stochastic dynamics) | [Empirical](experiments/svise/empirical/run.py) | [Synthetic](experiments/svise/synthetic/run.py) | [PyTorch and SVISE](requirements/svise.txt) |

The [command reference](docs/commands.md#training-scripts) lists the Bash arguments, defaults and examples for all six scripts.

## Installation

From the repository root, create a Python 3.11 environment and install the base packages.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The base environment supports SINDy training and analysis of the saved results for all three methods. To train PySR or SVISE, install the corresponding dependencies from the table above. The first PySR run may take several minutes while Julia downloads and compiles packages.

## Tutorial

Start with the [one-hour example](docs/tutorial.md). Generate synthetic data from the linear swing equation and see how Wiener noise affects the coefficients SINDy identifies.

You can also [use your own frequency measurements](docs/tutorial.md#fit-your-own-dataset) or [reproduce the synthetic results](docs/tutorial.md#reproduce-the-synthetic-results) with the saved equations and trajectories.

The [results index](reference/README.md) links directly to the hyperparameters, identified equations and performance scores for all three methods.

## Development

Run the base test suite with `python -m pip install -r requirements/dev.txt` followed by `python -m pytest`. The tests use small synthetic fixtures. PySR and SVISE training require their respective optional packages.

The included SVISE library retains its [GPLv3 license](external_libs/svise/LICENSE).

## Citation

Data-Driven Identification of Nonlinear Frequency Dynamics in the South Korean Power Grid Using Symbolic Regression<br>

Felix Wang, Maily Doan, Xinyi Wen and Benjamin Schäfer<br>
*ACM SIGEnergy Energy Informatics Review* 6(3), 257–268 (2026). [[DOI](https://doi.org/10.1145/3861130.3861150)] [[PDF](https://dl.acm.org/doi/pdf/10.1145/3861130.3861150)] [[CITATION.cff](CITATION.cff)]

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
