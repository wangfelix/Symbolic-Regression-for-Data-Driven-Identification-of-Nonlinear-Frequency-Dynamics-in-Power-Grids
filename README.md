# Symbolic Regression for Data-Driven Identification of Nonlinear Frequency Dynamics in Power Grids

This is the repository for the paper [Data-Driven Identification of Nonlinear Frequency Dynamics in the South Korean Power Grid Using Symbolic Regression](https://doi.org/10.1145/3861130.3861150).

Felix Wang, Maily Doan, Xinyi Wen and Benjamin Schäfer<br>
*ACM SIGEnergy Energy Informatics Review* 6(3), 257–268 (2026). [[PDF](https://dl.acm.org/doi/pdf/10.1145/3861130.3861150)] [[CITATION.cff](CITATION.cff)]

| (a) PySR | (b) SVISE | (c) SINDy |
| :---: | :---: | :---: |
| [![PySR simulation follows the initial rise, decline and late recovery in the smoothed frequency signal.](docs/figures/forward-pysr.png)](docs/figures/forward-pysr.png) | [![SVISE simulation levels off towards the end of the window. The shaded region shows the diffusion band.](docs/figures/forward-svise.png)](docs/figures/forward-svise.png) | [![SINDy simulation follows both changes in direction but underestimates the depth of the dip near 200 seconds.](docs/figures/forward-sindy.png)](docs/figures/forward-sindy.png) |

**Forward simulations** (dashed red) and 1 Hz measurements (blue) show the angular frequency deviation ω over the same five-minute window in the South Korean power grid. [View the identified equations](reference/README.md#forward-simulations)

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

## Reproduce the synthetic experiments

The [synthetic tutorial](docs/tutorial.md#simulate-the-linear-swing-equation) starts with the linear swing equation (1D-L-KM). You can compare the control coefficients in each identified equation with the values used to generate the data.

$$
\begin{aligned}
  \mathrm{d}\theta_t &= \omega_t\,\mathrm{d}t,\\
  \mathrm{d}\omega_t &= \left(-9.07 \times 10^{-3}\omega_t - 1.52 \times 10^{-5}\theta_t + P_0(t)\right)\mathrm{d}t
                         + \epsilon\,\mathrm{d}W_t.
\end{aligned}
$$

Generate one hour with the Euler–Maruyama method at a one-second time step. Both traces use the same power mismatch $P_0$ and initial state. Run SINDy first on the noiseless trace and then on the trace with Wiener noise.

```bash
export GRIDFREQ_OUTPUT_DIR="$PWD/outputs/quickstart"
export GRIDFREQ_SYNTHETIC_DIR="$GRIDFREQ_OUTPUT_DIR/synthetic/data"
python -m experiments.synthetic.generate --paper-coefficients --samples 3600 --seed 42
python -m experiments.sindy.synthetic.full --samples 3600 --sigma 0 --noiseless
python -m experiments.sindy.synthetic.full --samples 3600 --sigma 0
```

Compare `Coeff_Omega` and `Coeff_Theta` in the two summaries under `outputs/quickstart/synthetic/sindy/full/`. On the noiseless trace, SINDy recovers both coefficients within 0.5%. Both simulations exceed the 0.4 rad/s peak cutoff, so the summaries label them `diverged`. The [tutorial](docs/tutorial.md#2-recover-the-control-coefficients-with-sindy) explains the cutoff and shows how to fit PySR and SVISE to the same noisy hour.

The [synthetic reproduction guide](docs/reproduction.md) shows how to replay the SVISE equation, repeat the SINDy parameter search, expand the PySR equations and train all three methods on generated data.

## Use your own dataset

Check the [required data formats](docs/data.md), then follow the [measurement tutorial](docs/tutorial.md#fit-your-own-recording) to load a CSV or Parquet file, fit models and compare their simulation errors. You can also try the full pipeline with the generated example CSV. For larger experiments, see [running on Slurm](slurm/README.md).

## Published runs

The [run records](reference/README.md) include hyperparameter searches, identified equations and performance metrics for PySR, SINDy and SVISE. You can inspect the results directly or print the saved scores with `python -m experiments.analysis.table --with-baselines`.

## Development

Run the base test suite with `python -m pip install -r requirements/dev.txt` followed by `python -m pytest`. The tests use small synthetic fixtures. PySR and SVISE training require their respective optional packages.

The included SVISE library retains its [GPLv3 license](external_libs/svise/LICENSE).

## Citation

If you use this code or the identified equations in your research, please cite our paper.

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
