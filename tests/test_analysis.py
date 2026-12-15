"""Cross-check numerical conventions, safety checks and reference values."""

import io
import json
from argparse import Namespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import gaussian_kde

from experiments import scoring
from experiments.analysis import windows
from experiments.analysis.recording import autocorrelation, density
from experiments.analysis.table import compare, reference_scores
from experiments.paths import REFERENCE
from experiments.pysr.empirical.evaluation import (
    REDUCED,
    make_6term_rhs,
    make_cubic_rhs,
    make_expression_rhs,
)
from experiments.pysr.equations import COEF_KEYS, extract_coefficients, parse_equation, recompute
from experiments.pysr.training import SYNTHETIC
from experiments.randomness import window_seed
from experiments.results import write_summary
from experiments.svise.equations import parse_equation as scaled_coefficients
from experiments.svise.equations import scaled_drift, unscale_equation
from experiments.svise.physical import coefficients
from experiments.svise.simulation import simulate_ode
from experiments.synthetic.compare_drift import compute_km_drift, compute_rmse_drift


def test_window_fits_from_a_named_run_or_individual_files(tmp_path, monkeypatch):
    monkeypatch.setattr(windows, "OUTPUT", tmp_path)
    args = Namespace(chunk=1, run_name="first", fit_dir=None)
    rows = pd.DataFrame({"chunk_id": [0, 1], "equation": ["x0", "x1"]})
    folder = tmp_path / "empirical/pysr"
    folder.mkdir(parents=True)
    rows.to_csv(folder / "results_all_combined.csv", index=False)
    assert windows.model_row("pysr", args).equation == "x1"
    args.run_name, args.fit_dir = None, tmp_path
    table = tmp_path / "pysr_1.csv"
    rows.iloc[[1]].to_csv(table, index=False)
    assert windows.model_row("pysr", args).equation == "x1"
    rows.iloc[[0]].to_csv(table, index=False)
    with pytest.raises(ValueError, match="Expected one row"):
        windows.model_row("pysr", args)
    rows.iloc[[1, 1]].to_csv(table, index=False)
    with pytest.raises(ValueError, match="Expected one row"):
        windows.model_row("pysr", args)


def test_simulation_rejects_mismatched_times(tmp_path, monkeypatch):
    monkeypatch.setattr(windows, "OUTPUT", tmp_path)
    args = Namespace(chunk=0, run_name="first", fit_dir=None)
    for method, time in (("sindy", "09:00:00"), ("svise", "09:05:00")):
        folder = tmp_path / "empirical" / method / "first"
        folder.mkdir(parents=True)
        pd.DataFrame({"Chunk_Index": [0], "Chunk_Start_Time": [f"2024-01-01 {time}"]}).to_csv(
            folder / "all_chunks_combined.csv", index=False
        )
    with pytest.raises(ValueError, match="different start times"):
        windows.simulate_window(args)


@pytest.mark.parametrize("size", [301, 2**18 + 128])
def test_acf_matches_slice_correlations(size):
    values = np.random.default_rng(42).normal(loc=60, scale=0.02, size=size)
    lags = [1, 3, 13, 51]
    acf = autocorrelation(values, max(lags))
    assert acf[0] == pytest.approx(1.0)
    expected = [np.corrcoef(values[:-lag], values[lag:])[0, 1] for lag in lags]
    np.testing.assert_allclose(acf[lags], expected, atol=1e-12)


def test_density_matches_gaussian_kde():
    values = np.random.default_rng(19).normal(loc=60, scale=0.02, size=1000)
    points = np.linspace(59.85, 60.15, 101)
    np.testing.assert_allclose(density(values, points), gaussian_kde(values)(points), atol=1e-10)
    with pytest.raises(ValueError, match="constant"):
        autocorrelation(np.ones(100), 5)


def test_kramers_moyal_bin_centers():
    grid, drift = compute_km_drift(np.sin(np.arange(3600) / 23.0))
    assert grid.shape == drift.shape == (200,)
    rmse, *_ = compute_rmse_drift(grid, drift, grid, drift)
    assert rmse == pytest.approx(0.0)


def test_symbolic_terms_and_reduced_equation():
    expr = parse_equation("1 + 2*x0 - x1 + 3*theta*omega + 5*x1*x1*x0 - 4*omega*omega*omega")
    values = extract_coefficients(expr)
    assert [values[k] for k in REDUCED] == [1.0, 2.0, -1.0, 3.0, 5.0, -4.0]
    assert np.isnan(values["theta3_coef"])
    phase, omega = 2.0, 3.0
    expected = [
        omega,
        1 + 2 * phase - omega + 3 * phase * omega + 5 * phase * omega**2 - 4 * omega**3,
    ]
    assert make_cubic_rhs(values)(0, [phase, omega]) == expected
    assert make_6term_rhs(*(values[k] for k in REDUCED))(0, [phase, omega]) == expected
    assert extract_coefficients(parse_equation("x0-x0"))["const"] == 0


def test_complete_expression_retains_fourth_degree_terms():
    equation = "(x1 * x1) * (0.25 - (x1 * x1))"
    coefficients = extract_coefficients(parse_equation(equation))
    state = [1.0, 2.0]
    assert make_cubic_rhs(coefficients)(0, state) == [2.0, 1.0]
    assert make_expression_rhs(equation)(0, state) == [2.0, -15.0]


@pytest.mark.parametrize(
    "invalid", ["open('data')", "x0.__class__", "x0 / x1", "1e999", "x0 ** 10", "x2"]
)
def test_only_the_search_grammar_is_accepted(invalid):
    with pytest.raises(ValueError, match="Unsupported"):
        parse_equation(invalid)


def test_lowest_loss_fit_and_missing_values():
    table = pd.DataFrame(
        {"chunk_id": [42, 43, 42], "loss": [0.3, np.nan, 0.2], "equation": ["x0", "ERROR", "x1"]}
    )
    fits = recompute(table).set_index("chunk_id")
    assert len(fits) == 2
    assert fits.loc[42, "omega_coef"] == 1.0
    assert np.isnan(fits.loc[42, "theta_coef"])
    assert fits.loc[43, COEF_KEYS].isna().all()


def test_pysr_five_minute_settings_match_archived_search():
    search = pd.read_csv(REFERENCE / "synthetic" / "pysr_tuning_5min.csv")
    row = search[search.Combo_Index == 4].iloc[0]
    for key, value in SYNTHETIC[5].items():
        assert value == row[key]
    assert all(s["tournament_selection_n"] < s["population_size"] for s in SYNTHETIC.values())


def test_svise_exponents_and_archived_stability():
    vector = coefficients("2.0e-4*theta**2*omega - 3.5e+1*omega**2*theta + 0.1*omega*theta - 0.2")
    assert vector == (-0.2, 0, 0, 0, 0.1, 0, 0, 0.0002, -35.0, 0)
    assert coefficients("1*theta**3*omega") is None
    archived = json.loads((REFERENCE / "synthetic" / "svise_combo_023.json").read_text())
    actual = coefficients(archived["equations"]["physical_omega"])
    np.testing.assert_allclose(actual, list(archived["coefficients"].values()))
    assert archived["sim_status"] == "diverged"
    assert archived["max_abs_omega_sim"] > 0.4


def test_svise_scaled_features_and_historical_bias():
    equation = "1.973391 + -1.62806theta + -4.03921omega + 0.05819theta^2 + -0.10735theta omega"
    values = scaled_coefficients(equation)
    assert values == (1.973391, -1.62806, -4.03921, 0.05819, -0.10735, 0, 0, 0, 0, 0)
    assert scaled_drift(values, 2, 1) == pytest.approx(
        1.973391 - 1.62806 * 2 - 4.03921 + 0.05819 * 4 - 0.10735 * 2
    )
    for malformed in ("Error: no fit", "nan1", "1.0x3", "2theta + 3theta", "open('a')"):
        with pytest.raises(ValueError):
            scaled_coefficients(malformed)
        assert unscale_equation(malformed, (0, 0), (1, 1), 30) == "N/A"


def test_svise_rounding_can_change_the_drift_at_large_offsets():
    equation = "-0.00321theta^3"
    mean, std = (200.0, 0.0), (3.0, 0.1)
    # The scaled origin is an equilibrium. Rounding the expanded polynomial
    # to six decimal places drops its small but essential cubic coefficient.
    theta, omega = simulate_ode(np.arange(300), *mean, scaled_coefficients(equation), mean, std)
    np.testing.assert_array_equal(theta, np.full(300, 200.0))
    np.testing.assert_array_equal(omega, np.zeros(300))
    rounded = coefficients(unscale_equation(equation, mean, std, 30))
    assert scaled_drift(rounded, *mean) == pytest.approx(3.17917)


def test_window_seeds_are_independent_of_task_partition():
    assert window_seed(None, 10) is None
    seeds = [window_seed(42, i) for i in range(10)]
    assert len(set(seeds)) == len(seeds)
    assert seeds[4:7] == [window_seed(42, i) for i in range(4, 7)]
    assert all(0 <= seed < 2**32 for seed in seeds)
    with pytest.raises(ValueError):
        window_seed(-1, 0)


def test_incomplete_ode_solution_is_rejected(monkeypatch):
    def interrupted(*args, **kwargs):
        assert kwargs["full_output"]
        return np.zeros((3, 2)), {"message": "Excess work done"}

    monkeypatch.setattr(scoring, "odeint", interrupted)
    with pytest.raises(ValueError, match="Excess work"):
        scoring.integrate(None, [0.0, 0.0], np.arange(3))
    theta, omega = scoring.simulate_chunk(np.arange(3), 0.0, 0.0, None)
    assert np.isnan(theta).all() and np.isnan(omega).all()


def test_json_and_score_checker():
    stream = io.StringIO()
    write_summary(
        dict(measure=np.float64(np.nan), count=np.int64(4), values=np.array([1.0, np.inf])), stream
    )
    assert json.loads(stream.getvalue()) == dict(measure=None, count=4, values=[1.0, None])
    expected = reference_scores()
    assert compare(expected, expected) == []
    changed = [dict(row) for row in expected]
    changed[0]["mean"] += 1e-10
    assert compare(changed, expected) == []
    changed[0]["count"] -= 1
    assert "count" in compare(changed, expected)[0]


def test_coefficient_conventions_and_column_order():
    from experiments.analysis.terms import pysr_stats, sindy_stats, svise_stats

    # θω and θ² occur in opposite orders in the PySR and plotting tables.
    pysr = pd.DataFrame(index=[0, 1], columns=COEF_KEYS, dtype=float)
    pysr["theta2_coef"] = [-3.0, 3.0]
    pysr["omega_theta_coef"] = [np.nan, 2.0]
    means, stds = pysr_stats(pysr)
    np.testing.assert_array_equal(means[[3, 4]], [3.0, 2.0])
    assert stds[3] == pytest.approx(np.sqrt(18))
    assert np.isnan(stds[4])

    sindy = pd.DataFrame(
        dict(
            Coeff_Omega=[2.0, -4.0, 20.0],
            Coeff_Const=[0.1, 0.2, 0.3],
            Coeff_Theta=[-0.1, 0.1, 0.2],
            Sim_RMSE_Omega=[0.01, 0.01, np.nan],
        )
    )
    means, stds = sindy_stats(sindy)
    assert means[2] == 3
    assert stds[2] == pytest.approx(np.sqrt(2))
    assert means[3:].sum() == 0
    svise = pd.DataFrame(dict(Eq_Omega_Physical=["2*omega", "-4*omega", "N/A"]))
    means, stds = svise_stats(svise)
    assert means[2] == 3
    assert stds[2] == 1
