# SVISE for grid frequency experiments

This directory contains [SVISE](https://github.com/coursekevin/svise) 0.1.4 by Kevin Course and Prasanth B. Nair, with adaptations for grid frequency modeling. The package includes its [GNU GPL v3 license](LICENSE) and tests.

Install the library from the repository root with `python -m pip install -r requirements/svise.txt`. See the [synthetic experiments](../../docs/reproduction.md#svise) and the [measurement tutorial](../../docs/tutorial.md#5-fit-svise) for training examples.

## Numerical settings

- [Quadrature](svise/quadrature/_unbiased_quadrature.py) handles nonfinite integrand values and provides a fallback when interpolation fails.
- The [SDE learner](svise/sde_learning/_sde_learner.py) exposes the quadrature settings and the number of inducing locations (`n_tau`).
- The [one-hour search](../../experiments/svise/synthetic/full.py) maps one hour to ten time units and uses 200 inducing locations in the integrator’s final marginal model. The [integrator variant](synthetic-integrator.patch) specifies the fixed quadrature settings and interpolation behavior for these training runs.

## Scaled equations

The [equation exporter](svise/sde_learning/_sde_prior.py) appends each feature name directly to a weight printed with five decimal places. For example, appending the constant feature `1` to `1.97339` gives `1.973391`. The [equation parser](../../experiments/svise/equations.py) reads the entire constant as a number.

`Eq_Omega` stores the equation in centered coordinates. `Eq_Omega_Physical` stores the rescaled coefficients rounded to six decimal places. At large phase offsets, evaluating the rounded polynomial can substantially change the drift. To evaluate noisy synthetic windows in the same coordinates used for training, pass `--scaled` to `experiments.svise.synthetic.aggregate`.
