# SVISE for the grid frequency experiments

This directory contains the Python package and tests from the study's copy of
[SVISE](https://github.com/coursekevin/svise), version 0.1.4, by Kevin Course
and Prasanth B. Nair. See [the original project](https://github.com/coursekevin/svise)
for its documentation, tutorials and unrelated experiments. The original
[GNU GPL v3 license](LICENSE) is included.

This copy includes the library sources and tests used for the study.
Two modules contain changes for the frequency experiments.

- `svise/quadrature/_unbiased_quadrature.py` handles NaNs and falls back
  when interpolation fails.
- `svise/sde_learning/_sde_learner.py` exposes the quadrature settings and
  passes the requested `n_tau` to the learner.

Install from the **repository root** with
`python -m pip install -r requirements/svise.txt`. A stock PyPI installation
does not include these local changes. See the [experiment guide](../../README.md)
for training and evaluation.

## Scaled equations

The [SVISE exporter](svise/sde_learning/_sde_prior.py) appends each feature
name directly to a weight printed with five decimal places. For example, the
constant feature `1` turns `1.97339` into `1.973391`. The original scripts
read the entire string as a number. The [study parser](../../experiments/svise/equations.py)
preserves that convention for both fitting and replay. Physical equations
were then rounded to six decimal places after rescaling. These text files
cannot recover the full-precision weights.

## Historical synthetic environment

The cluster's synthetic jobs imported a different installation. The
[patch](cluster-synthetic.patch) records its two source differences from the
package in this directory. The installed variant lacks the quadrature fallback
and fixes the integrator's final marginal model at 200 inducing locations.
It can fail on nonfinite interpolation inputs.

For comparison with that variant, create an isolated copy from the repository
root and set the import path for a single command. Start with an empty
`outputs/cluster-synthetic/` and the SVISE environment activated.

```bash
mkdir -p outputs/cluster-synthetic
cp -R external_libs/svise/svise outputs/cluster-synthetic/
patch -d outputs/cluster-synthetic -p1 < external_libs/svise/cluster-synthetic.patch
PYTHONPATH="$PWD/outputs/cluster-synthetic" python -m experiments.svise.synthetic.full --combo-index 23 --run-name historical
```

The original random state is unknown. Use the saved results for checking the
published coefficients. See the [reproduction guide](../../docs/reproduction.md)
for the scope of the reconstructed one-hour sweep and a double-precision option.
