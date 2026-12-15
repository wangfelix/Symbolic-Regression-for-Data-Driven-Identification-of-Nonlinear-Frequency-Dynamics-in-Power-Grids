"""Read the polynomial grammar of the study without running code from a CSV."""

import ast
import math
import operator

import numpy as np
import pandas as pd
import sympy as sp

THETA, OMEGA = sp.symbols("theta omega")
VARIABLES = {"x0": THETA, "theta": THETA, "x1": OMEGA, "omega": OMEGA}
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}
COEF_MAP = {
    "const": (0, 0),
    "theta_coef": (1, 0),
    "omega_coef": (0, 1),
    "omega_theta_coef": (1, 1),
    "theta2_coef": (2, 0),
    "omega2_coef": (0, 2),
    "theta3_coef": (3, 0),
    "theta2_omega_coef": (2, 1),
    "theta_omega2_coef": (1, 2),
    "omega3_coef": (0, 3),
}
COEF_KEYS = list(COEF_MAP)
COEF_LABELS = ["1", "θ", "ω", "θω", "θ²", "ω²", "θ³", "θ²ω", "θω²", "ω³"]


def coefficient_table(directory):
    """Use recomputed coefficients when available, otherwise the saved coefficients."""
    new = directory / "results_recomputed_coefs.csv"
    archived = directory / "archived_coefficients.csv"
    return archived if archived.is_file() and not new.is_file() else new


def parse_equation(equation):
    """Build a SymPy polynomial from variables, finite constants and +, −, ×."""
    if not isinstance(equation, str) or not equation.strip() or equation == "ERROR":
        return None

    def parse(node):
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](parse(node.left), parse(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = parse(node.operand)
            return -operand if isinstance(node.op, ast.USub) else operand
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            if math.isfinite(node.value):
                if type(node.value) is int:
                    return sp.Integer(node.value)
                return sp.Float(ast.get_source_segment(equation, node))
        if isinstance(node, ast.Name) and node.id in VARIABLES:
            return VARIABLES[node.id]
        raise ValueError(f"Unsupported PySR expression {equation!r}")

    return parse(ast.parse(equation, mode="eval").body)


def extract_coefficients(expr):
    """Preserve missing terms as NaN for occurrence and magnitude statistics."""
    if expr is None:
        return dict.fromkeys(COEF_KEYS, np.nan)
    # Poly.terms() preserves the explicit zero constant in an identically zero equation.
    terms = dict(sp.Poly(sp.expand(expr), THETA, OMEGA).terms())
    return {key: float(terms.get(power, np.nan)) for key, power in COEF_MAP.items()}


def pysr_expr_to_func(equation):
    expr = parse_equation(equation)
    if expr is None:
        raise ValueError("Missing identified equation")
    return sp.lambdify((THETA, OMEGA), expr, modules="math")


def recompute(df):
    """Keep the identified equation with the lowest loss for each repeated window."""
    df = df.sort_values("loss").drop_duplicates("chunk_id").reset_index(drop=True)
    records = [extract_coefficients(parse_equation(eq)) for eq in df["equation"]]
    df[COEF_KEYS] = pd.DataFrame.from_records(records, columns=COEF_KEYS)
    return df
