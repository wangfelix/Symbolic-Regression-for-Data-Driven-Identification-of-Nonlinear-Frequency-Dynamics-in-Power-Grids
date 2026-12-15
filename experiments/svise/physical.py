"""Decode expanded, physical-unit SVISE polynomial coefficients from result CSVs."""

import re
from functools import lru_cache

# Columns follow the PySINDy PolynomialLibrary ordering for [theta, omega].
POWERS = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3))
NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
FACTOR = r"(?:omega|theta)(?:\*\*[123])?"
TERM = re.compile(rf"([+-]?)({NUMBER})((?:\*{FACTOR})*)")
VARIABLE = re.compile(r"\*(omega|theta)(?:\*\*([123]))?")


@lru_cache(maxsize=2048)
def coefficients(equation):
    """Return all ten coefficients or None for a missing or invalid equation.

    Only expanded expressions emitted by the physical-unit exporter are accepted.
    Parsing both factors together keeps omega**2*theta distinct from omega*theta.
    """
    if not isinstance(equation, str):
        return None
    text = equation.replace(" ", "").replace("x0", "theta").replace("x1", "omega")
    text = text.replace("^", "**").replace("+-", "-")
    if not text:
        return None
    result = [0.0] * len(POWERS)
    position = 0
    while position < len(text):
        term = TERM.match(text, position)
        if term is None or (position and not term[1]):
            return None
        exponents = {"theta": 0, "omega": 0}
        for variable, power in VARIABLE.findall(term[3]):
            exponents[variable] += int(power or 1)
        key = (exponents["theta"], exponents["omega"])
        if key not in POWERS:
            return None
        result[POWERS.index(key)] += float(term[1] + term[2])
        position = term.end()
    return tuple(result)


def linear_terms(equation):
    values = coefficients(equation)
    if values is None:
        return None
    return dict(intercept=values[0], c_theta=values[1], c_omega=values[2])
