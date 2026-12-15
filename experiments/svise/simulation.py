"""Simulate the equation SVISE identified for each window in scaled coordinates."""

import math

import numpy as np

from experiments.scoring import integrate
from experiments.svise.equations import scaled_drift

T_SCALE = 30.0


def compute_scaling_params(theta, omega, t_scale=T_SCALE):
    """Recompute the same scaling params used during SVISE training."""
    import torch

    train_x = torch.tensor(np.stack([theta, omega], axis=1), dtype=torch.float32)
    mean_x = train_x.mean(dim=0).numpy()
    std_x = train_x.std(dim=0).numpy()
    std_x[std_x < 1e-6] = 1.0
    mean_x[1] = 0.0
    std_x[0] = std_x[1] * t_scale
    return mean_x, std_x


def simulate_ode(t, theta0, omega0, coeffs_omega, mean_x, std_x, t_scale=T_SCALE):
    """Simulate ODE in scaled space, unscale back."""
    x0 = np.array([theta0, omega0])
    x0_scaled = (x0 - mean_x) / std_x
    t_scaled = t / t_scale

    def drift(state, t_):
        th, om = state
        domega = scaled_drift(coeffs_omega, th, om)
        if not math.isfinite(domega):
            domega = 0.0
        return [om, domega]

    sol_scaled = integrate(drift, x0_scaled, t_scaled)
    sol = sol_scaled * std_x + mean_x
    return sol[:, 0], sol[:, 1]  # theta_sim, omega_sim
