"""SINDy fits and training-time simulation shared by all window and tuning jobs."""

import csv
import warnings

import numpy as np
from scipy.integrate import ODEintWarning

from experiments.scoring import checked_solution

TERMS = [
    "Const",
    "Theta",
    "Omega",
    "Theta2",
    "ThetaOmega",
    "Omega2",
    "Theta3",
    "Theta2Omega",
    "ThetaOmega2",
    "Omega3",
]


def coefficient_names(degree):
    """PolynomialLibrary ordering for two state variables and a bias term."""
    return ["Coeff_" + key for key in TERMS[: {1: 3, 2: 6, 3: 10}[degree]]]


def polynomial_degree(columns):
    """Identify a complete library even if a CSV reader reordered the columns."""
    present = {name for name in columns if name.startswith("Coeff_")}
    for degree in (1, 2, 3):
        if present == set(coefficient_names(degree)):
            return degree
    raise ValueError(f"Expected a complete SINDy polynomial library, found {sorted(present)}.")


def fit(state, degree, threshold, dt=1.0):
    """Return a fitted PySINDy object for an N × 2 array ordered as phase, velocity."""
    import pysindy as ps

    model = ps.SINDy(
        feature_names=["theta", "omega"],
        feature_library=ps.PolynomialLibrary(degree=degree),
        optimizer=ps.STLSQ(threshold=threshold),
    )
    model.fit(state, t=dt)
    return model


def simulate(model, initial, times):
    """Run both learned state equations and reject incomplete LSODA solutions."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ODEintWarning)
        solution, info = model.simulate(
            initial, times, integrator="odeint", integrator_kws={"full_output": True}
        )
    return checked_solution(solution, info)


def window_scores(model, state, times):
    """Apply the relative peak cutoff from the training runs."""
    try:
        prediction = simulate(model, state[0], times)
        if np.max(np.abs(prediction[:, 1])) > 100 * (np.max(np.abs(state[:, 1])) + 1e-10):
            raise ValueError("Simulated peak exceeded the training limit.")
        theta = float(np.sqrt(np.mean((prediction[:, 0] - state[:, 0]) ** 2)))
        omega = float(np.sqrt(np.mean((prediction[:, 1] - state[:, 1]) ** 2)))
        return omega, theta, np.sqrt((omega**2 + theta**2) / 2)
    except (ValueError, RuntimeError, FloatingPointError, OverflowError):
        return np.nan, np.nan, np.nan


def fit_window(times, state, degree, threshold):
    """Keep the equation even when its trajectory fails the simulation check."""
    try:
        if np.std(state[:, 1]) < 1e-8:
            raise ValueError("Nearly constant omega")
        model = fit(state, degree, threshold)
        eq_theta, eq_omega = model.equations()
        coefficients = model.coefficients()[1].tolist()
        omega, theta, total = window_scores(model, state, times)
        failed = False
    except (
        ValueError,
        RuntimeError,
        FloatingPointError,
        OverflowError,
        np.linalg.LinAlgError,
    ) as error:
        eq_theta = eq_omega = f"FAILED: {error}"
        coefficients = [np.nan] * len(coefficient_names(degree))
        omega = theta = total = np.nan
        failed = True
    return dict(
        eq_theta=eq_theta,
        eq_omega=eq_omega,
        omega_coeffs=coefficients,
        sim_rmse_omega=omega,
        sim_rmse_theta=theta,
        sim_rmse_total=total,
        failed=failed,
    )


def evaluate_hyperparams(chunks, hyperparams, prepare):
    """Score one configuration on the same measurement or simulation sample."""
    scores = []
    for chunk in chunks:
        times, state, _ = prepare(chunk, dt=1.0, sigma=hyperparams["sigma"])
        result = fit_window(times, state, hyperparams["degree"], hyperparams["threshold"])
        if np.isfinite(result["sim_rmse_omega"]):
            scores.append(
                [result["sim_rmse_omega"], result["sim_rmse_theta"], result["sim_rmse_total"]]
            )
    omega, theta, total = np.asarray(scores).reshape(-1, 3).T
    return dict(
        mean_rmse_omega=omega.mean() if scores else np.nan,
        median_rmse_omega=np.median(omega) if scores else np.nan,
        std_rmse_omega=omega.std() if scores else np.nan,
        mean_rmse_theta=theta.mean() if scores else np.nan,
        mean_rmse_total=total.mean() if scores else np.nan,
        n_success=len(scores),
        n_total=len(chunks),
    )


def write_header(path, indices, degree):
    with open(path, "w", newline="") as stream:
        csv.writer(stream).writerow(
            [
                *indices,
                "Sim_RMSE_Omega",
                "Sim_RMSE_Theta",
                "Sim_RMSE_Total",
                "Eq_Theta",
                "Eq_Omega",
                *coefficient_names(degree),
            ]
        )


def append_result(path, index, original, result):
    """Persist each window immediately so interrupted cluster jobs retain completed fits."""
    with open(path, "a", newline="") as stream:
        csv.writer(stream).writerow(
            [
                index,
                original,
                *(f"{result['sim_rmse_' + key]:.6f}" for key in ("omega", "theta", "total")),
                result["eq_theta"],
                result["eq_omega"],
                *(f"{value:.10e}" for value in result["omega_coeffs"]),
            ]
        )
