"""Convert the study's scaled SVISE polynomials to physical units and simulate them."""

import functools
import math
import re

import numpy as np
import sympy

from experiments.scoring import integrate
from experiments.svise.physical import NUMBER, POWERS

_THETA, _OMEGA = sympy.symbols("theta omega")
_MONOMIALS = tuple(_THETA**a * _OMEGA**b for a, b in POWERS)
_LABELS = (
    "",
    "theta",
    "omega",
    "theta^2",
    "theta omega",
    "omega^2",
    "theta^3",
    "theta^2 omega",
    "theta omega^2",
    "omega^3",
)
_SCALED_TERM = re.compile(rf"([+-]?{NUMBER})(.*)")


@functools.lru_cache(maxsize=1024)
def scaled_terms(equation):
    """Read the fixed feature names emitted by SVISE, without evaluating text.

    The library concatenates a five-decimal weight with each feature name.
    For the bias the feature name is '1'. The study treated that final digit
    as part of the number. Preserve this convention in every replay.
    """
    if not isinstance(equation, str):
        raise ValueError("Missing SVISE equation")
    terms = {}
    for term in re.split(r"(?<![eE])\+", equation):
        match = _SCALED_TERM.fullmatch(term.strip())
        if not match or not math.isfinite(float(match[1])):
            raise ValueError(f"Invalid scaled SVISE term {term!r}")
        label = match[2].replace("x0", "theta").replace("x1", "omega")
        label = " ".join(label.replace("*", " ").split())
        if label == "omega theta":
            label = "theta omega"
        if label not in _LABELS or label in terms:
            raise ValueError(f"Invalid or duplicate SVISE feature {label!r}")
        terms[label] = match[1]
    return tuple(terms.get(name, "0") for name in _LABELS)


def parse_equation(equation):
    """Numeric coefficients in two-variable PolynomialLibrary order."""
    return tuple(map(float, scaled_terms(equation)))


def scaled_drift(c, th, om):
    return (
        c[0]
        + c[1] * th
        + c[2] * om
        + c[3] * th**2
        + c[4] * th * om
        + c[5] * om**2
        + c[6] * th**3
        + c[7] * th**2 * om
        + c[8] * th * om**2
        + c[9] * om**3
    )


@functools.lru_cache(maxsize=1024)
def unscale_equation(eq_str, mean_x_tuple, std_x_tuple, t_scale, feature_idx=1):
    try:
        values = scaled_terms(eq_str)
        expr = sum(sympy.Float(v) * power for v, power in zip(values, _MONOMIALS, strict=True))
        theta_sub = (_THETA - mean_x_tuple[0]) / std_x_tuple[0]
        omega_sub = (_OMEGA - mean_x_tuple[1]) / std_x_tuple[1]

        expr_sub = expr.subs({_THETA: theta_sub, _OMEGA: omega_sub})
        expr_phys = expr_sub * (std_x_tuple[feature_idx] / t_scale)
        expr_expanded = sympy.expand(expr_phys)

        for a in sympy.preorder_traversal(expr_expanded):
            if isinstance(a, sympy.Float):
                expr_expanded = expr_expanded.subs(a, round(a, 6))

        return str(expr_expanded)
    except (ValueError, ArithmeticError, TypeError):
        return "N/A"


def simulate_ode_rmse(eq_str, train_x, mean_x, std_x, t_scale=30.0, dt=1.0):

    try:
        c = parse_equation(eq_str)
    except ValueError:
        return np.nan, np.nan, np.nan

    t = np.arange(len(train_x)) * dt
    x0_scaled = (train_x[0] - mean_x) / std_x
    t_scaled = t / t_scale

    def drift(state, t_):
        th, om = state
        return [om, scaled_drift(c, th, om)]

    try:
        sol_scaled = integrate(drift, x0_scaled, t_scaled)
        sol = sol_scaled * std_x + mean_x

        if np.any(np.isnan(sol)) or np.any(np.isinf(sol)):
            return np.nan, np.nan, np.nan
        if np.max(np.abs(sol[:, 1])) > 100 * np.max(np.abs(train_x[:, 1])):
            return np.nan, np.nan, np.nan

        rmse_om = np.sqrt(np.mean((sol[:, 1] - train_x[:, 1]) ** 2))
        rmse_th = np.sqrt(np.mean((sol[:, 0] - train_x[:, 0]) ** 2))
        rmse_tot = np.sqrt((rmse_om**2 + rmse_th**2) / 2)
        return rmse_om, rmse_th, rmse_tot
    except Exception:
        return np.nan, np.nan, np.nan
