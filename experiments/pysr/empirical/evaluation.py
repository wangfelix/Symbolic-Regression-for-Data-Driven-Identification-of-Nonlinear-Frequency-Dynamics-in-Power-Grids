"""Evaluate the study projections or the complete search expressions on identical inputs."""

import json
import math

import numpy as np

from experiments.empirical.data import (
    check_alignment,
    get_all_valid_chunks,
    load_data,
    prepare_data,
)
from experiments.pysr.equations import COEF_KEYS, pysr_expr_to_func
from experiments.scoring import integrate

MAX_OMEGA = 0.4
REDUCED = (
    "const",
    "theta_coef",
    "omega_coef",
    "omega_theta_coef",
    "theta_omega2_coef",
    "omega3_coef",
)


def make_cubic_rhs(coeffs_dict):
    """Use the ten terms through degree three retained by the study analysis."""
    c = {k: (v if np.isfinite(v) else 0.0) for k, v in coeffs_dict.items()}

    def rhs(t, y):
        th, om = y
        dw = (
            c["const"]
            + c["theta_coef"] * th
            + c["omega_coef"] * om
            + c["omega_theta_coef"] * om * th
            + c["theta2_coef"] * th**2
            + c["omega2_coef"] * om**2
            + c["theta3_coef"] * th**3
            + c["theta2_omega_coef"] * th**2 * om
            + c["theta_omega2_coef"] * th * om**2
            + c["omega3_coef"] * om**3
        )
        return [om, dw if math.isfinite(dw) else 0.0]

    return rhs


def make_6term_rhs(c0, c1, c2, c3, c4, c5):
    """
    Build RHS function for the 6-term model:
        d(omega)/dt = c0 + c1*theta + c2*omega
                      + c3*omega*theta + c4*omega^2*theta
                      + c5*omega^3
    """

    def rhs(t, y):
        theta, omega = y
        dw = (
            c0
            + c1 * theta
            + c2 * omega
            + c3 * omega * theta
            + c4 * omega**2 * theta
            + c5 * omega**3
        )
        return [omega, dw if math.isfinite(dw) else 0.0]

    return rhs


def make_expression_rhs(equation):
    """Use the complete identified equation, including products of degree four."""
    drift = pysr_expr_to_func(equation)

    def rhs(t, y):
        th, om = y
        dw = drift(th, om)
        if not math.isfinite(dw):
            raise FloatingPointError("Nonfinite drift in identified equation")
        return [om, dw]

    return rhs


def evaluate(df, data_path, output, representation="cubic"):
    """Match the original sim_ok prefilter and record both denominators."""
    chunks = get_all_valid_chunks(load_data(data_path))
    check_alignment(df, chunks, index="chunk_id", start="t_start")
    if df.chunk_id.duplicated().any():
        raise ValueError("Duplicate chunk IDs. Recompute the coefficient table first.")
    eligible = df.loc[df.sim_ok.astype(str).str.strip().str.lower().eq("true")].copy()
    terms = {"cubic": COEF_KEYS, "six_term": list(REDUCED), "expression": None}[representation]
    if terms:
        eligible[terms] = eligible[terms].fillna(0.0)
    scores = []
    failed = divergent = 0

    for number, row in enumerate(eligible.itertuples(index=False), 1):
        if number % 5000 == 0:
            print(f"Evaluated {number:,} / {len(eligible):,}", flush=True)
        _, frame = chunks[int(row.chunk_id)]
        times, observed, _ = prepare_data(frame, sigma=15)
        if representation == "expression":
            rhs = make_expression_rhs(row.equation)
        elif representation == "six_term":
            rhs = make_6term_rhs(*(getattr(row, term) for term in REDUCED))
        else:
            rhs = make_cubic_rhs({term: getattr(row, term) for term in COEF_KEYS})
        try:
            simulated = integrate(lambda y, t: rhs(t, y), observed[0], times)[:, 1]
        except (ValueError, FloatingPointError, OverflowError):
            failed += 1
            continue
        if np.max(np.abs(simulated)) > MAX_OMEGA:
            divergent += 1
            continue
        scores.append(float(np.sqrt(np.mean((simulated - observed[:, 1]) ** 2))))

    summary = dict(
        total_chunks=len(df),
        eligible_chunks=len(eligible),
        stable_chunks=len(scores),
        divergent_chunks=divergent,
        sim_fail_chunks=failed,
        omega_divergence_threshold=MAX_OMEGA,
        sigma=15,
        representation=representation,
        terms=terms,
    )
    if scores:
        summary["sim_rmse_omega_stable"] = dict(
            mean=float(np.mean(scores)),
            median=float(np.median(scores)),
            std=float(np.std(scores)),
            min=min(scores),
            max=max(scores),
            q25=float(np.percentile(scores, 25)),
            q75=float(np.percentile(scores, 75)),
        )
    output.parent.mkdir(exist_ok=True, parents=True)
    text = json.dumps(summary, indent=2, allow_nan=False)
    output.write_text(text + "\n")
    print(text)
    return summary
