"""Bispherical coordinates for an ion and its electrode image."""

import numpy as np


def calculate_a_tilde(ion1_radius, ion2_radius):
    """Return the harmonic-mean radius, in the units of the inputs."""
    return 2 * ion1_radius * ion2_radius / (ion1_radius + ion2_radius)


def calculate_bispherical_parameters(ion1_radius, ion2_radius, distance):
    """Return the boundary coordinates (sigma1, sigma2) and focal length f, scaled by a_tilde.

    Radii and the ion-center-to-electrode distance are in meters.
    """
    a_tilde = calculate_a_tilde(ion1_radius, ion2_radius)
    a1 = ion1_radius / a_tilde
    a2 = ion2_radius / a_tilde
    d = distance / a_tilde
    sigma1 = np.arccosh((d**2 + a1**2 - a2**2) / (a1 * d))
    sigma2 = -np.arccosh((d**2 - a1**2 + a2**2) / (a2 * d))
    return sigma1, sigma2, a1 * np.sinh(sigma1)


def construct_bispherical_grid(ion1, ion2, distance, sigma_points=100, tau_points=200):
    """Build the solvent grid for ion1 and its image ion2, distance in Angstrom.

    Arrays have shape (tau_points, sigma_points). x, z and the ion centers are in
    Angstrom, radii and a_tilde in meters, and *_nd arrays are scaled by a_tilde.
    """
    ion1_radius = ion1.radius_si
    ion2_radius = ion2.radius_si
    distance = distance * 1e-10
    if distance <= ion1_radius:
        raise ValueError(
            f"The distance to the electrode ({distance * 1e10:.2f} A) must exceed the ion radius "
            f"({ion1_radius * 1e10:.2f} A)."
        )

    a_tilde = calculate_a_tilde(ion1_radius, ion2_radius)
    sigma1, sigma2, f = calculate_bispherical_parameters(ion1_radius, ion2_radius, distance)
    tau_vals = np.linspace(np.pi, 0, tau_points)
    sigma_vals = np.linspace(sigma1, 1e-5, sigma_points, endpoint=True)
    sigma, tau = np.meshgrid(sigma_vals, tau_vals)

    x = f * np.sin(tau) / (np.cosh(sigma) - np.cos(tau))
    z = f * np.sinh(sigma) / (np.cosh(sigma) - np.cos(tau))
    r1 = np.sqrt(x**2 + (z - f / np.tanh(sigma1)) ** 2)
    r2 = np.sqrt(x**2 + (z - f / np.tanh(sigma2)) ** 2)

    return {
        "sigma": sigma,
        "tau": tau,
        "x": x * a_tilde * 1e10,
        "z": z * a_tilde * 1e10,
        "r1_nd": r1,
        "r2_nd": r2,
        "cos1": x / r1,
        "sin1": (z - f / np.tanh(sigma1)) / r1,
        "cos2": x / r2,
        "sin2": (z - f / np.tanh(sigma2)) / r2,
        "metric_factor": np.sin(tau) / ((np.cosh(sigma) - np.cos(tau)) ** 3),
        "sigma_gap": sigma[0, 1] - sigma[0, 0],
        "tau_gap": tau[1, 0] - tau[0, 0],
        "ion1_charge": ion1.charge,
        "ion2_charge": ion2.charge,
        "ion1_center_z": f / np.tanh(sigma1) * a_tilde * 1e10,
        "ion2_center_z": f / np.tanh(sigma2) * a_tilde * 1e10,
        "ion1_radius": ion1_radius,
        "ion2_radius": ion2_radius,
        "parameters": {"a_tilde": a_tilde, "sigma1": sigma1, "sigma2": sigma2, "f": f},
    }
