"""Common checks for the two-state forward simulations."""

import warnings

import numpy as np
from scipy.integrate import ODEintWarning, odeint


def integrate(rhs, initial, times, **options):
    """Do not score uninitialized output after an LSODA integration failure."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ODEintWarning)
        solution, info = odeint(rhs, initial, times, full_output=True, **options)
    return checked_solution(solution, info)


def checked_solution(solution, info):
    """Validate both direct odeint calls and PySINDy's odeint backend."""
    if info["message"] != "Integration successful." or not np.isfinite(solution).all():
        raise ValueError(f"Unusable trajectory. LSODA reported {info['message']}")
    return solution


def failed_trajectory(times):
    """Keep the failure sentinel as NaN even when the time grid is integral."""
    return np.full_like(times, np.nan, dtype=float), np.full_like(times, np.nan, dtype=float)


def simulate_chunk(t_arr, theta0, omega0, rhs_func):
    """Forward-simulate the ODE using odeint and return (theta_sim, omega_sim)."""

    def rhs_odeint(y, t):
        return rhs_func(t, y)

    try:
        sol = integrate(rhs_odeint, [theta0, omega0], t_arr)
        if sol.shape[0] == len(t_arr):
            return sol[:, 0], sol[:, 1]
    except Exception:
        pass
    return failed_trajectory(t_arr)


def compute_rmse(pred, true):
    mask = np.isfinite(pred) & np.isfinite(true)
    if mask.sum() == 0:
        return float("nan")
    return float(np.sqrt(np.mean((pred[mask] - true[mask]) ** 2)))
