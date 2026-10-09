"""Geometry utilities for bispherical coordinates in electrode-DSCFT."""

from typing import Tuple

import numpy as np


def calculate_a_tilde(ion1_radius: float, ion2_radius: float) -> float:
    """Return the harmonic-mean radius, using the same units as the inputs."""
    return 2 * ion1_radius * ion2_radius / (ion1_radius + ion2_radius)


def calculate_bispherical_parameters(
    ion1_radius: float, ion2_radius: float, distance: float
) -> Tuple[float, float, float]:
    """Return dimensionless boundary parameters (sigma1, sigma2) and focal length f.

    Radii and ion-center-to-electrode distance are in meters.
    """
    a_tilde = calculate_a_tilde(ion1_radius, ion2_radius)
    a1 = ion1_radius / a_tilde
    a2 = ion2_radius / a_tilde
    distance_to_electrode_nd = distance / a_tilde

    sigma1 = np.arccosh(
        (distance_to_electrode_nd**2 + a1**2 - a2**2) / (a1 * distance_to_electrode_nd)
    )
    sigma2 = -np.arccosh(
        (distance_to_electrode_nd**2 - a1**2 + a2**2) / (a2 * distance_to_electrode_nd)
    )

    f = a1 * np.sinh(sigma1)  # Could also use: f = -a2 * np.sinh(sigma2)

    return sigma1, sigma2, f


def construct_bispherical_grid(
    ion1, ion2, distance: float, sigma_points: int = 100, tau_points: int = 200
):
    """Build the solvent grid for ion1 and its electrode image ion2.

    Input distance is from the ion center to the electrode in Angstroms.
    Return a dict of (tau_points, sigma_points) coordinate arrays, integration
    factors, and ion metadata. Cartesian x/z and ion centers are in Angstroms;
    stored radii, distance, and a_tilde are in meters; *_nd arrays are dimensionless.
    """
    ion1_radius = ion1.radius_si
    ion2_radius = ion2.radius_si
    distance = distance * 1e-10

    if distance <= ion1_radius:
        raise ValueError(
            f"You entered {distance * 1e10:.2f} Å as the distance from the center of the {ion1.name} ion to the electrode surface. However, the radius of the {ion1.name} ion is {ion1_radius * 1e10:.2f} Å. The distance to the electrode surface must be greater than the radius of the ion so that the ion does not ''overlap'' with the electrode."
        )

    a_tilde = calculate_a_tilde(ion1_radius, ion2_radius)
    sigma1, sigma2, f = calculate_bispherical_parameters(
        ion1_radius, ion2_radius, distance
    )

    a1 = ion1_radius / a_tilde
    a2 = ion2_radius / a_tilde

    tau_vals = np.linspace(np.pi, 0, tau_points)
    sigma_vals = np.linspace(sigma1, 1e-5, sigma_points, endpoint=True)
    sigma, tau = np.meshgrid(sigma_vals, tau_vals)

    # Transform to Cartesian (dimensionless)
    x = f * np.sin(tau) / (np.cosh(sigma) - np.cos(tau))
    z = f * np.sinh(sigma) / (np.cosh(sigma) - np.cos(tau))

    x_angstrom = x * a_tilde * 1e10
    z_angstrom = z * a_tilde * 1e10

    ion1_center_z = f / np.tanh(sigma1) * a_tilde * 1e10
    ion2_center_z = f / np.tanh(sigma2) * a_tilde * 1e10

    r1 = np.sqrt(x**2 + (z - f / np.tanh(sigma1)) ** 2)
    r2 = np.sqrt(x**2 + (z - f / np.tanh(sigma2)) ** 2)

    cos1 = x / r1
    cos2 = x / r2
    sin1 = (z - f / np.tanh(sigma1)) / r1
    sin2 = (z - f / np.tanh(sigma2)) / r2

    metric_factor = np.sin(tau) / ((np.cosh(sigma) - np.cos(tau)) ** 3)

    sigma_gap = sigma[0, 1] - sigma[0, 0]
    tau_gap = tau[1, 0] - tau[0, 0]

    return {
        "sigma": sigma,
        "tau": tau,
        "x_nd": x,
        "z_nd": z,
        "x": x_angstrom,
        "z": z_angstrom,
        "r1_nd": r1,
        "r2_nd": r2,
        "cos1": cos1,
        "sin1": sin1,
        "cos2": cos2,
        "sin2": sin2,
        "metric_factor": metric_factor,
        "sigma_gap": sigma_gap,
        "tau_gap": tau_gap,
        "ion1_charge": ion1.charge,
        "ion2_charge": ion2.charge,
        "ion1_center_z": ion1_center_z,
        "ion2_center_z": ion2_center_z,
        "ion1_radius": ion1_radius,
        "ion2_radius": ion2_radius,
        "distance": distance,
        "parameters": {
            "distance_nd": distance / a_tilde,
            "a_tilde": a_tilde,
            "sigma1": sigma1,
            "sigma2": sigma2,
            "f": f,
            "a1": a1,
            "a2": a2,
        },
    }
