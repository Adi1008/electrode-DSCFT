"""DSCFT for an ion and its image near an electrode: local solver and public calculations.

States are labeled as in the manuscript: R and P are the solvent equilibrated to
the reactant and product charge, and P|R is the product charge in the reactant's
frozen composition and orientation, with the electronic polarization relaxed.

Inside the solver, field_magnitude is |E| in units of E0 = e/(4 pi eps0 a_tilde^2),
and grad_psi_* are signed potential gradients in the same units.
"""

import dataclasses
import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Literal, Optional, Union

import numpy as np
from scipy.integrate import trapezoid

from electrode_DSCFT import constants, geometry
from electrode_DSCFT.components import Ion, Mixture, Solvent, _composition
from electrode_DSCFT.results import (
    _D_UNIT,
    FreeEnergyCurves,
    Reorganization,
    SolvationResult,
    _delta_displacement,
    _density_versus_displacement,
    _trapezoid_weights,
)

EPSILON_0 = constants.EPSILON_0
E = constants.E
DEFAULT_TEMP = constants.DEFAULT_TEMP
DEFAULT_GRID = 200  # N x N, the pure-solvent grid of the manuscript
FREE_ENERGY_TERMS = ("translation", "mixing", "orientational", "polarization", "field", "surface")
CAVITY_CONVENTIONS = ("product", "per_state")
BULK_WALL_RADII = 50  # bulk: a wall this many radii away, linear response beyond it
SHELL_WALL_DISTANCE = 20.0  # Angstrom; r_shell is read near a wall this far away
_FIELD_BISECTION_STEPS = 60

# e^2 / (4 pi eps0 * 1 Angstrom) in kcal/mol
COULOMB_ENERGY_KCAL_ANGSTROM = (
    E**2
    / (4 * np.pi * EPSILON_0 * constants.ANGSTROM_TO_M)
    * constants.calculate_beta()
    / constants.calculate_kcalbeta()
)


# Local solver. D is prescribed, so every grid point is independent. N points, S solvents.


def log_sinhc(x):
    """Return log(sinh(x)/x), stable for small and large |x|."""
    x = np.asarray(x, dtype=float)
    ax = np.abs(x)
    out = np.empty_like(x, dtype=float)
    small = ax < 1e-4
    xs = x[small]
    out[small] = np.log1p((xs**2) / 6.0 + (xs**4) / 120.0)
    large = ax > 50.0
    xl = ax[large]
    out[large] = xl - np.log(2.0 * xl)
    mid = ~(small | large)
    xm = ax[mid]
    out[mid] = np.log(np.sinh(xm) / xm)
    return out


def _surface_beta_u_array(csts, grid):
    """Return beta U_s(z), shape (N, S), or None without a surface field."""
    length = csts.get("surface_length_angstrom")
    if not length:
        return None
    z = np.maximum(np.asarray(grid["z"], dtype=float).ravel(), 0.0)
    return (
        csts["kcal_beta"]
        * np.asarray(csts["surface_gamma_kcal"], dtype=float)
        * np.exp(-z / length)[:, None]
    )


def _solve_u_equil_array(csts, bulk_volume_fractions, field_magnitude, beta_u=None, max_iter=60):
    """Solve sum_i phi_i = 1 for the pressure u at every point.

    phi_i = exp(b_i - u v_i) with b_i = log(phi_bulk_i) + log_sinhc(mu_i E)
    + alpha_vol_i E^2 - beta_u_i. logsumexp(b - u v) is convex and decreasing,
    so Newton from max(b_i/v_i) converges monotonically. Absent species stay
    zero. Returns u (N,) and the local volume fractions (N, S).
    """
    bulk = np.asarray(bulk_volume_fractions, dtype=float)
    field = np.asarray(field_magnitude, dtype=float)[:, None]
    scales = np.asarray(csts["scale_v"], dtype=float)
    active = bulk > 0.0
    offsets = (
        np.log(bulk[active])
        + log_sinhc(np.asarray(csts["mu_ratio"], dtype=float)[active] * field)
        + np.asarray(csts["alpha_vol"], dtype=float)[active] * field**2
    )
    if beta_u is not None:
        offsets = offsets - np.asarray(beta_u, dtype=float)[:, active]
    if not np.any(active) or not np.all(np.isfinite(offsets)) or not np.all(np.isfinite(scales)) or np.any(scales <= 0.0):
        raise ValueError("Pressure solve requires finite log weights and positive volumes.")
    scales_active = scales[active]

    u = np.max(offsets / scales_active, axis=1)
    converged = scales_active.size == 1
    for iteration in range(max_iter + 1):
        log_weights = offsets - u[:, None] * scales_active
        peak = np.max(log_weights, axis=1, keepdims=True)
        weights = np.exp(log_weights - peak)
        total = np.sum(weights, axis=1, keepdims=True)
        residual = (peak + np.log(total))[:, 0]
        active_fractions = weights / total
        if converged or iteration == max_iter:
            break
        step = residual / (active_fractions @ scales_active)
        u = u + step
        converged = np.all(np.abs(step) <= 1e-10 * np.maximum(1.0, np.abs(u)))

    worst = int(np.argmax(np.abs(residual)))
    if not np.isfinite(residual[worst]) or abs(residual[worst]) > 1e-8:
        raise RuntimeError(f"Pressure solve did not converge: log residual={residual[worst]:.3e} at point {worst}.")
    local = np.zeros((field.shape[0], bulk.size))
    local[:, active] = active_fractions
    local = np.clip(local, 0.0, 1.0)
    return u, local / np.sum(local, axis=1, keepdims=True)


def _susceptibilities_array(csts, local_volume_fractions, field_magnitude, small_x=1e-2):
    """Return (chi_el, chi_perp, chi_par), each (N,).

    With Langevin dipoles, P(E) = sum_i pref_i phi_i L(mu_i E): chi_perp = P/E is
    the scalar chi_or and chi_par = dP/dE the response along the field. A series
    replaces L below small_x.
    """
    local = np.asarray(local_volume_fractions, dtype=float)
    mu_ratio = np.asarray(csts["mu_ratio"], dtype=float)
    mu_ratio_pref = np.asarray(csts["mu_ratio_pref"], dtype=float)
    chi_el = local @ np.asarray(csts["alpha_ratio"], dtype=float)

    x = mu_ratio * np.abs(np.asarray(field_magnitude, dtype=float))[:, None]
    small = x < small_x
    xs = np.where(small, x, 0.0)
    xs2 = xs * xs
    xs4 = xs2 * xs2
    xl = np.where(small, 1.0, x)
    moderate = xl <= 20.0  # beyond, 1/sinh^2 is below roundoff
    sinh_x = np.sinh(np.where(moderate, xl, 1.0))
    l_over_x = np.where(
        small,
        (1.0 / 3.0) - (xs2 / 45.0) + (2.0 * xs4 / 945.0),
        (1.0 / np.tanh(xl) - 1.0 / xl) / xl,
    )
    d_l_dx = np.where(
        small,
        (1.0 / 3.0) - (xs2 / 15.0) + (2.0 * xs4 / 189.0),
        (1.0 / (xl * xl)) - np.where(moderate, 1.0 / (sinh_x * sinh_x), 0.0),
    )
    pref = mu_ratio_pref * mu_ratio * local
    return chi_el, np.sum(pref * l_over_x, axis=1), np.sum(pref * d_l_dx, axis=1)


def _field_direction_array(D_x, D_z, eps=1e-14):
    """Return n = D/|D|, or zero where |D| <= eps."""
    D_mag = np.hypot(D_x, D_z)
    nonzero = D_mag > eps
    D_mag = np.where(nonzero, D_mag, 1.0)
    return np.where(nonzero, D_x / D_mag, 0.0), np.where(nonzero, D_z / D_mag, 0.0)


def _eps_tensor_xz_from_chi_array(nx, nz, chi_el, chi_or_perp, chi_or_par):
    """Return (eps_xx, eps_zz, eps_xz) for chi_or axisymmetric about the field direction n."""
    base = 1.0 + chi_el + chi_or_perp
    delta = chi_or_par - chi_or_perp
    return base + delta * (nx * nx), base + delta * (nz * nz), delta * (nx * nz)


def _solvent_reference_volume_fractions_array(csts, bulk_volume_fractions, beta_u_surface, n_points):
    """Return the neutral-cavity composition at the same surface potential, (N, S)."""
    bulk = np.asarray(bulk_volume_fractions, dtype=float)
    reference = np.broadcast_to(bulk, (n_points, bulk.size))
    if beta_u_surface is None:
        return reference
    has_wall = np.any(beta_u_surface != 0.0, axis=1)
    if not np.any(has_wall):
        return reference
    _, wall_reference = _solve_u_equil_array(csts, bulk, np.zeros(n_points), beta_u=beta_u_surface)
    return np.where(has_wall[:, None], wall_reference, reference)


def _free_energy_terms_array(
    csts,
    local_volume_fractions,
    bulk_volume_fractions,
    chi_or,
    chi_el,
    orientational_field_magnitude,
    electronic_field_magnitude,
    metric_factor,
    beta_u_surface=None,
    orientational_partition_field_magnitude=None,
):
    """Return the local excess free-energy terms, each (N,), relative to the neutral cavity.

    The vacuum reference is subtracted from the field term after integration.
    """
    local = np.asarray(local_volume_fractions, dtype=float)
    bulk = np.asarray(bulk_volume_fractions, dtype=float)
    scale_a3 = np.asarray(csts["scale_a3"], dtype=float)
    reference = _solvent_reference_volume_fractions_array(csts, bulk, beta_u_surface, local.shape[0])

    def log_ratio_to_bulk(fractions):
        active = (fractions > 0.0) & (bulk > 0.0)
        return np.log(np.where(active, fractions, 1.0) / np.where(active, bulk, 1.0))

    log_ratio = log_ratio_to_bulk(local)
    reference_log_ratio = log_ratio_to_bulk(reference)
    if orientational_partition_field_magnitude is None:
        orientational_partition_field_magnitude = orientational_field_magnitude
    log_z_or = log_sinhc(
        np.asarray(csts["mu_ratio"]) * np.asarray(orientational_partition_field_magnitude, dtype=float)[:, None]
    )
    beta_u_surface = np.zeros_like(local) if beta_u_surface is None else np.asarray(beta_u_surface, dtype=float)

    terms = {
        "translation": -2 * np.pi * np.sum((local - reference) * scale_a3, axis=1),
        "mixing": 2 * np.pi * np.sum(scale_a3 * (local * log_ratio - reference * reference_log_ratio), axis=1),
        "orientational": (
            csts["g_coeff"] * chi_or * orientational_field_magnitude**2
            - 2 * np.pi * np.sum(local * scale_a3 * log_z_or, axis=1)
        ),
        "polarization": 0.5 * csts["g_coeff"] * chi_el * electronic_field_magnitude**2,
        "field": 0.5 * csts["g_coeff"] * electronic_field_magnitude**2,
        "surface": 2 * np.pi * np.sum((local - reference) * scale_a3 * beta_u_surface, axis=1),
    }
    prefactor = np.asarray(metric_factor, dtype=float)
    return {name: prefactor * value for name, value in terms.items()}


def _calculate_equilibrium_fields_array(csts, bulk_volume_fractions, D_field, grid):
    """Solve the local field and composition self-consistently at every point.

    Bisects field_magnitude/|D| in [0, 1], equilibrating the composition at each
    trial field before testing D = (1 + chi_el + chi_or) E.
    """
    bulk = np.asarray(bulk_volume_fractions, dtype=float)
    beta_u = _surface_beta_u_array(csts, grid)
    D_mag = np.hypot(np.ravel(D_field["D_x"]), np.ravel(D_field["D_z"]))

    pure_local = None  # a pure solvent needs no composition solve
    if np.count_nonzero(bulk > 0.0) == 1:
        clipped = np.clip(bulk, 0.0, 1.0)
        pure_local = np.broadcast_to(clipped / clipped.sum(), (D_mag.size, bulk.size))

    lower = np.zeros_like(D_mag)
    upper = np.ones_like(D_mag)
    for _ in range(_FIELD_BISECTION_STEPS):
        field_fraction = 0.5 * (lower + upper)
        field_magnitude = field_fraction * D_mag
        local = pure_local
        if local is None:
            _, local = _solve_u_equil_array(csts, bulk, field_magnitude, beta_u=beta_u)
        chi_el, chi_or, _ = _susceptibilities_array(csts, local, field_magnitude)
        too_large = field_fraction * (1.0 + chi_el + chi_or) > 1.0
        upper = np.where(too_large, field_fraction, upper)
        lower = np.where(too_large, lower, field_fraction)
    field_magnitude = 0.5 * (lower + upper) * D_mag

    u, local = _solve_u_equil_array(csts, bulk, field_magnitude, beta_u=beta_u)
    chi_el, chi_or, chi_or_par = _susceptibilities_array(csts, local, field_magnitude)
    free_energy_terms = _free_energy_terms_array(
        csts, local, bulk, chi_or, chi_el, field_magnitude, field_magnitude,
        np.ravel(grid["metric_factor"]), beta_u_surface=beta_u,
    )
    return {
        "chi_or": chi_or,
        "chi_el": chi_el,
        "chi_or_par": chi_or_par,
        "u": u,
        "field_magnitude": field_magnitude,
        "free_energy_terms": free_energy_terms,
        "local_volume_fractions": local,
    }


def _calculate_nonequilibrium_fields_array(
    csts, D_initial, D_final, chi_or, chi_el, orientational_field_magnitude,
    local_volume_fractions, bulk_volume_fractions, grid,
):
    """Return the electronic field and local terms when only electronic polarization responds to D_final."""
    grad_psi_or_x = -np.ravel(D_initial["D_x"]) / (1 + chi_el + chi_or)
    grad_psi_or_z = -np.ravel(D_initial["D_z"]) / (1 + chi_el + chi_or)
    orientational_gradient_magnitude = np.sqrt(grad_psi_or_x**2 + grad_psi_or_z**2)
    grad_psi_el_x = -(np.ravel(D_final["D_x"]) + chi_or * grad_psi_or_x) / (1 + chi_el)
    grad_psi_el_z = -(np.ravel(D_final["D_z"]) + chi_or * grad_psi_or_z) / (1 + chi_el)
    electronic_gradient_magnitude = np.sqrt(grad_psi_el_x**2 + grad_psi_el_z**2)
    free_energy_terms = _free_energy_terms_array(
        csts, local_volume_fractions, bulk_volume_fractions, chi_or, chi_el,
        orientational_field_magnitude, electronic_gradient_magnitude, np.ravel(grid["metric_factor"]),
        beta_u_surface=_surface_beta_u_array(csts, grid),
        orientational_partition_field_magnitude=orientational_gradient_magnitude,
    )
    return {"electronic_field_magnitude": electronic_gradient_magnitude, "free_energy_terms": free_energy_terms}


def _validate_volume_fractions(bulk_volume_fractions, solvents=None) -> None:
    fractions = np.asarray(bulk_volume_fractions, dtype=float)
    if fractions.ndim != 1 or fractions.size == 0:
        raise ValueError("Volume fractions must be a nonempty one-dimensional array.")
    if not np.all(np.isfinite(fractions)) or np.any(fractions < 0.0):
        raise ValueError("Volume fractions must be finite and nonnegative.")
    if solvents is not None:
        if len(solvents) != len(fractions):
            raise ValueError("Provide one volume fraction per solvent.")
        if len({s.name for s in solvents}) != len(solvents):
            raise ValueError("Solvent names must be unique to identify their fields.")
    if not np.isclose(np.sum(fractions), 1.0, atol=1e-8, rtol=0.0):
        raise ValueError(f"Volume fractions must sum to 1, not {np.sum(fractions):.6f}.")


def _validate_image_coefficient(image_coefficient) -> float:
    try:
        kappa = float(image_coefficient)
    except (TypeError, ValueError) as exc:
        raise ValueError("image_coefficient must be a float in [-1, 1].") from exc
    if not -1.0 <= kappa <= 1.0:
        raise ValueError("image_coefficient must be within [-1, 1].")
    return kappa


def _make_image_charge(ion, image_coefficient) -> Ion:
    return Ion(charge=_validate_image_coefficient(image_coefficient) * ion.charge, radius=ion.radius_angstroms)


def _make_solvent_arrays(solvents):
    alpha = np.array([s.polarizability_si for s in solvents])
    v = np.array([s.molecular_volume_si for s in solvents])
    mu_bar = np.array([s.dipole_moment_si for s in solvents])
    return alpha, v, mu_bar


def _resolve_surface_length(solvents, surface_length):
    lengths = [surface_length] if surface_length is not None else [
        s.surface_length_angstrom for s in solvents if s.surface_length_angstrom is not None
    ]
    if not lengths:
        return None
    length = float(lengths[0])
    if not np.isfinite(length) or length <= 0.0:
        raise ValueError("surface_length must be finite and positive.")
    if any(float(other) != length for other in lengths[1:]):
        raise ValueError("All solvent surface_length_angstrom values must match when provided.")
    return length


def _calculate_displacement_fields(q_pair, grid):
    """Return D of the ion and image as the superposition of their vacuum fields (prescribed D)."""
    D_x = q_pair[0] / grid["r1_nd"] ** 2 * grid["cos1"] + q_pair[1] / grid["r2_nd"] ** 2 * grid["cos2"]
    D_z = q_pair[0] / grid["r1_nd"] ** 2 * grid["sin1"] + q_pair[1] / grid["r2_nd"] ** 2 * grid["sin2"]
    return D_x, D_z


def _calculate_constants(alpha, v, mu_bar, f, a_tilde, v_tilde, temperature):
    beta = constants.calculate_beta(temperature)
    return {
        "alpha_ratio": alpha / (v * EPSILON_0),
        "mu_ratio": (beta * E * mu_bar) / (4 * np.pi * EPSILON_0 * a_tilde**2),
        "mu_ratio_pref": ((4 * np.pi * a_tilde**2) * mu_bar) / (E * v),
        "g_coeff": (beta * E**2 * f**3) / (8 * np.pi * EPSILON_0 * a_tilde),
        "scale_v": v / v_tilde,
        "alpha_vol": alpha * (beta * E**2) / (32 * (np.pi**2) * (EPSILON_0**2) * (a_tilde**4)),
        "scale_a3": (f * a_tilde) ** 3 / v,
    }


def _make_cavity_setup(
    solvents, ion, bulk_volume_fractions, distance_to_electrode, sigma_points, tau_points,
    image_coefficient, temperature, surface_length,
):
    """Build the grid and constants of one cavity; only ion's radius matters, not its charge."""
    _validate_volume_fractions(bulk_volume_fractions, solvents)
    image_charge = _make_image_charge(ion, image_coefficient)
    alpha, v, mu_bar = _make_solvent_arrays(solvents)
    bulk_volume_fractions = np.array(bulk_volume_fractions)
    surface_gamma = np.array([s.surface_gamma_kcal for s in solvents], dtype=float)
    surface_length_angstrom = _resolve_surface_length(solvents, surface_length)
    if surface_length_angstrom is None and np.any(surface_gamma != 0.0):
        raise ValueError("Surface field requested via surface_gamma, but no surface_length was provided.")
    grid = geometry.construct_bispherical_grid(ion, image_charge, distance_to_electrode, sigma_points, tau_points)
    csts = _calculate_constants(
        alpha, v, mu_bar, grid["parameters"]["f"], grid["parameters"]["a_tilde"],
        np.sum(bulk_volume_fractions * v), temperature,
    )
    csts.update(
        kcal_beta=float(constants.calculate_kcalbeta(temperature)),
        surface_gamma_kcal=surface_gamma,
        surface_length_angstrom=surface_length_angstrom,
    )
    return {
        "solvents": solvents,
        "bulk_volume_fractions": bulk_volume_fractions,
        "distance_to_electrode": distance_to_electrode,
        "image_coefficient": image_coefficient,
        "temperature": temperature,
        "grid": grid,
        "csts": csts,
    }


def _calculate_fields(setup, kind, ion, final_ion=None):
    """Solve one solvent state in setup's cavity.

    The solvent equilibrates to ion. For kind 'nonequilibrium' its composition and
    orientation then stay frozen while the charge becomes final_ion's.
    """
    solvents = setup["solvents"]
    bulk = setup["bulk_volume_fractions"]
    distance = setup["distance_to_electrode"]
    kappa = setup["image_coefficient"]
    csts = setup["csts"]

    image_charge = _make_image_charge(ion, kappa)
    grid = {**setup["grid"], "ion1_charge": ion.charge, "ion2_charge": image_charge.charge}
    shape = grid["sigma"].shape
    D_x, D_z = _calculate_displacement_fields([ion.charge, image_charge.charge], grid)
    D_initial = {"D_x": D_x, "D_z": D_z}
    res = _calculate_equilibrium_fields_array(csts, bulk, D_initial, grid)

    chi_or, chi_el, chi_or_par, field = (res[k].reshape(shape) for k in ("chi_or", "chi_el", "chi_or_par", "field_magnitude"))
    nx, nz = _field_direction_array(D_x, D_z)
    eps_par, eps_perp, eps_xz = _eps_tensor_xz_from_chi_array(nx, nz, chi_el, chi_or, chi_or_par)
    volume_fractions = {
        s.name: np.ascontiguousarray(res["local_volume_fractions"][:, i]).reshape(shape)
        for i, s in enumerate(solvents)
    }

    if kind == "equilibrium":
        free_energy_terms, frozen_fields, charged_ion, ions = res["free_energy_terms"], {}, ion, {"ion": ion}
    else:
        final_image = _make_image_charge(final_ion, kappa)
        D_x_final, D_z_final = _calculate_displacement_fields([final_ion.charge, final_image.charge], grid)
        frozen = _calculate_nonequilibrium_fields_array(
            csts, D_initial, {"D_x": D_x_final, "D_z": D_z_final}, res["chi_or"], res["chi_el"],
            res["field_magnitude"], res["local_volume_fractions"], bulk, grid,
        )
        free_energy_terms = frozen["free_energy_terms"]
        frozen_fields = {"electronic_field_magnitude": frozen["electronic_field_magnitude"].reshape(shape)}
        charged_ion, ions = final_ion, {"initial_ion": ion, "final_ion": final_ion}

    term_fields = {name: free_energy_terms[name].reshape(shape) for name in FREE_ENERGY_TERMS}
    # The vacuum reference: the charge present, in the cavity the solvent equilibrated to.
    vacuum_reference = float(vacuum_reference_energy(charged_ion.charge, ion.radius_angstroms, distance, kappa))
    integral_scale = grid["tau_gap"] * grid["sigma_gap"] / csts["kcal_beta"]
    energy_terms = {
        name: float(trapezoid(trapezoid(values, axis=0), axis=0) * integral_scale)
        for name, values in term_fields.items()
    }
    energy_terms["field"] -= vacuum_reference

    fields = {
        "g_local": sum(term_fields.values()),
        "equilibrium_field_magnitude": field,
        **frozen_fields,
        "p_or_eq": chi_or * field,
        "eps_eq": 1.0 + chi_el + chi_or,
        "eps_op_eq": 1.0 + chi_el,
        "chi_or_eq": chi_or,
        "chi_el_eq": chi_el,
        "chi_or_par_eq": chi_or_par,
        "eps_par_eq": eps_par,  # parallel to the electrode (xx)
        "eps_perp_eq": eps_perp,  # normal to the electrode (zz)
        "eps_xz_eq": eps_xz,
        "field_dir_x": nx,
        "field_dir_z": nz,
        **{f"g_{name}_local": values for name, values in term_fields.items()},
    }
    return SolvationResult(
        kind=kind,
        energy_kcal_mol=float(sum(energy_terms.values())),
        grid=grid,
        fields=fields,
        volume_fractions=volume_fractions,
        energy_terms_kcal_mol=energy_terms,
        metadata={
            "solvents": tuple(solvents),
            **ions,
            "distance_to_electrode": float(distance),
            "temperature": float(setup["temperature"]),
            "image_coefficient": float(kappa),
            "vacuum_reference_kcal_mol": vacuum_reference,
        },
    )


# Bulk and analytic relations


def bulk_dielectric_constants(solvents, bulk_volume_fractions, temperature=DEFAULT_TEMP):
    """Return the zero-field (eps_inf, eps_s): chi_el = sum phi alpha/(eps0 v), chi_or = sum phi beta mu^2/(3 eps0 v)."""
    alpha, v, mu_bar = _make_solvent_arrays(solvents)
    bulk = np.asarray(bulk_volume_fractions, dtype=float)
    beta = constants.calculate_beta(temperature)
    chi_el = np.sum(bulk * alpha / (EPSILON_0 * v))
    chi_or = np.sum(bulk * beta * mu_bar**2 / (3 * EPSILON_0 * v))
    return float(1.0 + chi_el), float(1.0 + chi_el + chi_or)


def _langevin(x, small_x=1e-2):
    """Return L(x) = coth(x) - 1/x, with its series below small_x."""
    x = np.asarray(x, dtype=float)
    small = np.abs(x) < small_x
    xs = np.where(small, x, 0.0)
    xl = np.where(small, 1.0, x)
    return np.where(small, xs / 3.0 - xs**3 / 45.0 + 2.0 * xs**5 / 945.0, 1.0 / np.tanh(xl) - 1.0 / xl)


def dipole_alignment(solvent, field_V_per_A, temperature=DEFAULT_TEMP):
    """Return <cos theta> = L(beta mu E) for a local field E in V/Angstrom."""
    beta = constants.calculate_beta(temperature)
    field = np.asarray(field_V_per_A, dtype=float) * 1e10
    return _langevin(beta * solvent.dipole_moment_si * field)


def orientational_polarization(solvent, field_V_per_A, temperature=DEFAULT_TEMP):
    """Return P_or = (mu/v) L(beta mu E) in C/m^2 for a pure liquid in a field E in V/Angstrom."""
    dipole_density = solvent.dipole_moment_si / solvent.molecular_volume_si
    return dipole_density * dipole_alignment(solvent, field_V_per_A, temperature)


def mixing_rule_permittivities(pure_eps_inf, pure_eps_s, volume_fractions):
    """Return (eps_inf, eps_s) of a homogeneous mixture: Clausius-Mossotti and Onsager mixing.

    As in Zhuang and Wang (2016), Eqs. 23-25. Components lie along the last axis.
    """
    eps_inf_i = np.asarray(pure_eps_inf, dtype=float)
    eps_s_i = np.asarray(pure_eps_s, dtype=float)
    phi = np.asarray(volume_fractions, dtype=float)
    clausius_mossotti = phi @ ((eps_inf_i - 1) / (eps_inf_i + 2))
    eps_inf = (1 + 2 * clausius_mossotti) / (1 - clausius_mossotti)
    onsager = phi @ ((eps_s_i - 1) * (2 * eps_s_i + 1) / eps_s_i)
    eps_s = (onsager + 1 + np.sqrt((onsager + 1) ** 2 + 8)) / 4
    return eps_inf, eps_s


def vacuum_reference_energy(charge, radius, distance, image_coefficient=-1.0):
    """Return the vacuum field energy G_ref of the ion and image over the solvent region, kcal/mol.

    G_ref = q^2/(8 pi eps0) [1/a + kappa/(2d) - 1/(4d) + kappa^2 (1/(4d) - C)] with the
    finite-cavity correction C = [4ad/(4d^2 - a^2) - ln((2d + a)/(2d - a))]/(8d).
    For distance=None only the Born term 1/a remains.
    """
    if distance is None:
        return 0.5 * COULOMB_ENERGY_KCAL_ANGSTROM * charge**2 / radius
    a, d, kappa = radius, distance, image_coefficient
    finite_cavity = (4 * a * d / (4 * d**2 - a**2) - np.log((2 * d + a) / (2 * d - a))) / (8 * d)
    geometry_factor = 1 / a + kappa / (2 * d) - 1 / (4 * d) + kappa**2 * (1 / (4 * d) - finite_cavity)
    return 0.5 * COULOMB_ENERGY_KCAL_ANGSTROM * charge**2 * geometry_factor


def linear_response_lambda(delta_q, radius, distance, image_coefficient, eps_inf, eps_s):
    """Return lambda_lin = G_ref(delta_q) (1/eps_inf - 1/eps_s) in kcal/mol."""
    reference = vacuum_reference_energy(delta_q, radius, distance, image_coefficient)
    return reference * (1.0 / eps_inf - 1.0 / eps_s)


# Calculations: cavity conventions, bulk solution, and the quantities of a redox couple


def _in_cavity(ion, radius):
    return ion if ion.radius_angstroms == radius else Ion(charge=ion.charge, radius=radius)


@dataclass(frozen=True)
class _Setting:
    """A reactant and product in a solvent near an electrode; each public function builds one.

    cavity='product' puts P|R and P in the product cavity; 'per_state' keeps the
    frozen solvent's cavity in P|R, as in Zhuang and Wang. They agree for equal radii.
    """

    solvents: tuple
    volume_fractions: tuple
    reactant: Ion
    product: Ion
    distance: Optional[float]
    image_coefficient: float = -1.0
    temperature: float = DEFAULT_TEMP
    grid: Union[int, tuple[int, int]] = DEFAULT_GRID
    cavity: Literal["product", "per_state"] = "product"
    surface_length: Optional[float] = None

    def __post_init__(self):
        set_ = lambda name, value: object.__setattr__(self, name, value)  # noqa: E731
        set_("solvents", tuple(self.solvents))
        _validate_volume_fractions(self.volume_fractions, self.solvents)
        set_("volume_fractions", tuple(float(x) for x in self.volume_fractions))
        set_("image_coefficient", _validate_image_coefficient(self.image_coefficient))
        if self.cavity not in CAVITY_CONVENTIONS:
            raise ValueError(f"cavity must be one of {CAVITY_CONVENTIONS}.")
        points = (self.grid, self.grid) if isinstance(self.grid, Integral) else tuple(self.grid)
        if len(points) != 2 or not all(isinstance(n, Integral) and not isinstance(n, bool) and n >= 3 for n in points):
            raise ValueError("grid must be an integer N >= 3 or a pair (sigma_points, tau_points).")
        set_("grid", (int(points[0]), int(points[1])))
        if not isinstance(self.temperature, Real) or not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive.")
        if self.distance is None:
            if self._has_surface_potential():
                raise ValueError("Bulk solution cannot have a surface potential.")
            return
        if not isinstance(self.distance, Real) or not math.isfinite(self.distance):
            raise ValueError("distance must be a finite number or None.")
        set_("distance", float(self.distance))
        largest = max(self.reactant.radius_angstroms, self.product.radius_angstroms)
        if self.distance <= largest:
            raise ValueError(f"distance ({self.distance:g} A) must exceed the cavity radius ({largest:g} A).")

    def replace(self, **changes):
        return dataclasses.replace(self, **changes)

    def permittivities(self):
        return bulk_dielectric_constants(self.solvents, self.volume_fractions, self.temperature)

    def linear_response(self):
        eps_inf, eps_s = self.permittivities()
        return float(linear_response_lambda(
            self.product.charge - self.reactant.charge, self.product.radius_angstroms,
            self.distance, self.image_coefficient, eps_inf, eps_s,
        ))

    def equilibrium(self, ion):
        if self.distance is None:
            state = self._bulk_wall().equilibrium(ion)
            return self._with_remainder(state, self._equilibrium_remainder(ion.charge, state.cavity_radius))
        return self._tag(_calculate_fields(self._setup(ion), "equilibrium", ion))

    def nonequilibrium(self, ion, *, frozen_at):
        if self.distance is None:
            state = self._bulk_wall().nonequilibrium(ion, frozen_at=frozen_at)
            radius = state.cavity_radius
            remainder = self._equilibrium_remainder(ion.charge, radius) + self._frozen_remainder(ion.charge - frozen_at.charge, radius)
            return self._with_remainder(state, remainder)
        if self.cavity == "per_state":
            result = _calculate_fields(self._setup(frozen_at), "nonequilibrium", frozen_at, ion)
        else:
            result = _calculate_fields(self._setup(ion), "nonequilibrium", _in_cavity(frozen_at, ion.radius_angstroms), ion)
        return self._tag(result, frozen_at=frozen_at)

    def reorganization(self):
        if self.distance is None:
            return self._bulk_reorganization()
        reactant, product = self.reactant, self.product
        shared = reactant.radius_angstroms == product.radius_angstroms
        if self.cavity == "per_state" and not shared:
            frozen = self.nonequilibrium(product, frozen_at=reactant)
            final = self.equilibrium(product)
        else:  # both states in the product cavity, from one setup
            setup = self._setup(product)
            frozen = self._tag(
                _calculate_fields(setup, "nonequilibrium", _in_cavity(reactant, product.radius_angstroms), product),
                frozen_at=reactant,
            )
            final = self._tag(_calculate_fields(setup, "equilibrium", product))
            shared = True

        terms = {
            name: frozen.energy_terms_kcal_mol[name] - final.energy_terms_kcal_mol[name]
            for name in FREE_ENERGY_TERMS
        }
        cavity_term = 0.0 if shared else self._cavity_work()
        total = frozen.energy_kcal_mol - final.energy_kcal_mol + cavity_term
        pointwise = {}
        if shared:
            kcal_beta = constants.calculate_kcalbeta(self.temperature)
            nodes = (frozen.fields["g_local"] - final.fields["g_local"]) * _trapezoid_weights(frozen.grid) / kcal_beta
            delta_D = _delta_displacement(frozen, reactant.charge - product.charge)
            linear = self._linear_density(delta_D) * frozen.node_volumes
            pointwise = dict(node_contributions=nodes, linear_node_contributions=linear, linear_total=float(linear.sum()))
        return Reorganization(
            ions=(reactant, product), total=float(total), terms=terms, frozen=frozen, product=final,
            cavity_term=float(cavity_term), **pointwise,
        )

    def free_energy_curves(self, zeta, overpotential=0.0):
        reactant, product = self.reactant, self.product
        setting = self._bulk_wall() if self.distance is None else self
        zeta = np.atleast_1d(np.asarray(zeta, dtype=float))
        charges = reactant.charge + (product.charge - reactant.charge) * zeta
        curves = []
        for ion in (reactant, product):
            setup = setting._setup(ion)
            reference = _calculate_fields(setup, "equilibrium", ion).energy_kcal_mol
            values = np.zeros(zeta.size)
            for i, charge in enumerate(charges):
                frozen_at = Ion(charge=charge, radius=ion.radius_angstroms)
                values[i] = _calculate_fields(setup, "nonequilibrium", frozen_at, ion).energy_kcal_mol - reference
                if self.distance is None:
                    values[i] += self._frozen_remainder(ion.charge - charge, ion.radius_angstroms)
            curves.append(values)
        G_R, G_P = curves[0], curves[1] + overpotential
        return FreeEnergyCurves(zeta=zeta, G_R=G_R, G_P=G_P, gap=G_R - G_P, charge=charges)

    def saturation_radius(self, threshold=0.1):
        if self._has_surface_potential():
            raise ValueError("r_shell requires a solvent without a surface potential.")
        reorg = self.replace(distance=SHELL_WALL_DISTANCE, image_coefficient=0.0).reorganization()
        delta_q = self.reactant.charge - self.product.charge
        D_sorted, w_sorted = _density_versus_displacement(
            _delta_displacement(reorg.frozen, delta_q).ravel(), reorg.density().ravel()
        )
        D_curve = np.geomspace(D_sorted[0], D_sorted[-1], 2000)
        density_curve = np.interp(np.log(D_curve), np.log(D_sorted), w_sorted)
        below = density_curve < (1 - threshold) * self._linear_density(D_curve)
        if not below.any():
            return None
        return float(np.sqrt(abs(delta_q) * _D_UNIT / float(D_curve[np.argmax(below)])))

    def _has_surface_potential(self):
        return any(s.surface_gamma_kcal != 0.0 for s in self.solvents)

    def _setup(self, cavity_ion):
        return _make_cavity_setup(
            self.solvents, cavity_ion, list(self.volume_fractions), self.distance, *self.grid,
            self.image_coefficient, self.temperature, self.surface_length,
        )

    def _tag(self, result, frozen_at=None):
        metadata = {**result.metadata, "cavity": self.cavity}
        if frozen_at is not None:
            metadata["frozen_at"] = frozen_at
        return dataclasses.replace(result, metadata=metadata)

    def _cavity_work(self):
        """Return p_bulk (V_R - V_P) in kcal/mol, with p_bulk = kT sum phi/v."""
        number_density = sum(phi / s.molecular_volume_A3 for phi, s in zip(self.volume_fractions, self.solvents))
        pressure = number_density / constants.calculate_kcalbeta(self.temperature)
        volume = 4 * np.pi / 3 * (self.reactant.radius_angstroms**3 - self.product.radius_angstroms**3)
        return float(pressure * volume)

    def _linear_density(self, delta_D):
        """Return (1/eps_inf - 1/eps_s) |D_R - D_P|^2/(2 eps0) in kcal/mol/Angstrom^3, |D_R - D_P| in C/m^2."""
        eps_inf, eps_s = self.permittivities()
        j_to_kcal_mol = constants.calculate_beta(self.temperature) / constants.calculate_kcalbeta(self.temperature)
        return (1 / eps_inf - 1 / eps_s) * np.asarray(delta_D) ** 2 / (2 * EPSILON_0) * j_to_kcal_mol * 1e-30

    # Bulk solution: a distant wall, plus the linear response beyond it.

    def _bulk_wall_distance(self):
        return BULK_WALL_RADII * max(self.reactant.radius_angstroms, self.product.radius_angstroms)

    def _bulk_wall(self):
        return self.replace(distance=self._bulk_wall_distance(), image_coefficient=0.0)

    def _equilibrium_remainder(self, charge, radius):
        _, eps_s = self.permittivities()
        outside = vacuum_reference_energy(charge, radius, None) - vacuum_reference_energy(
            charge, radius, self._bulk_wall_distance(), 0.0
        )
        return float(-(1 - 1 / eps_s) * outside)

    def _frozen_remainder(self, delta_q, radius):
        eps_inf, eps_s = self.permittivities()
        return float(
            linear_response_lambda(delta_q, radius, None, 0.0, eps_inf, eps_s)
            - linear_response_lambda(delta_q, radius, self._bulk_wall_distance(), 0.0, eps_inf, eps_s)
        )

    def _with_remainder(self, state, remainder):
        return dataclasses.replace(
            state,
            energy_kcal_mol=state.energy_kcal_mol + remainder,
            energy_terms_kcal_mol={**state.energy_terms_kcal_mol, "bulk_remainder": remainder},
            metadata={**state.metadata, "bulk_remainder_kcal_mol": remainder},
        )

    def _bulk_reorganization(self):
        reorg = self._bulk_wall().reorganization()
        radius = reorg.frozen.cavity_radius
        product = self.product
        delta_q = product.charge - self.reactant.charge
        frozen_remainder = self._equilibrium_remainder(product.charge, radius) + self._frozen_remainder(delta_q, radius)
        product_remainder = self._equilibrium_remainder(product.charge, product.radius_angstroms)
        # With one cavity the equilibrium parts cancel, leaving the linear lambda beyond the wall.
        remainder = (self._equilibrium_remainder(product.charge, radius) - product_remainder) + self._frozen_remainder(delta_q, radius)
        return dataclasses.replace(
            reorg,
            ions=(self.reactant, self.product),
            total=reorg.total + remainder,
            frozen=self._with_remainder(reorg.frozen, frozen_remainder),
            product=self._with_remainder(reorg.product, product_remainder),
            bulk_remainder=remainder,
            linear_total=None if reorg.linear_total is None else reorg.linear_total + remainder,
        )


# Public functions. distance is from the ion center to the electrode plane in Angstrom,
# or None for bulk; image_coefficient is kappa_im (-1 metal, 0 wall without an image);
# grid is N for N x N or (sigma_points, tau_points); solvent is a Solvent or a Mixture.

SolventLike = Union[Solvent, Mixture]
Grid = Union[int, tuple[int, int]]


def _setting(reactant, product, solvent, **settings):
    solvents, fractions = _composition(solvent)
    return _Setting(solvents, fractions, reactant=reactant, product=product, **settings)


def reorganization(
    reactant: Ion, product: Ion, solvent: SolventLike, *, distance: Optional[float],
    image_coefficient: float = -1.0, temperature: float = DEFAULT_TEMP, grid: Grid = DEFAULT_GRID,
    cavity: Literal["product", "per_state"] = "product", surface_length: Optional[float] = None,
) -> Reorganization:
    """Return lambda = G(P|R) - G(P) for reactant -> product, in kcal/mol. For oxidation, swap the ions."""
    return _setting(
        reactant, product, solvent, distance=distance, image_coefficient=image_coefficient,
        temperature=temperature, grid=grid, cavity=cavity, surface_length=surface_length,
    ).reorganization()


def equilibrium(
    ion: Ion, solvent: SolventLike, *, distance: Optional[float], image_coefficient: float = -1.0,
    temperature: float = DEFAULT_TEMP, grid: Grid = DEFAULT_GRID, surface_length: Optional[float] = None,
) -> SolvationResult:
    """Return the solvent equilibrated to ion (an R or P state), in ion's own cavity."""
    return _setting(
        ion, ion, solvent, distance=distance, image_coefficient=image_coefficient,
        temperature=temperature, grid=grid, surface_length=surface_length,
    ).equilibrium(ion)


def nonequilibrium(
    ion: Ion, solvent: SolventLike, *, frozen_at: Ion, distance: Optional[float],
    image_coefficient: float = -1.0, temperature: float = DEFAULT_TEMP, grid: Grid = DEFAULT_GRID,
    cavity: Literal["product", "per_state"] = "product", surface_length: Optional[float] = None,
) -> SolvationResult:
    """Return ion's charge in the solvent frozen around frozen_at (a P|R state).

    The cavity is ion's under cavity='product' and frozen_at's under 'per_state'.
    """
    return _setting(
        frozen_at, ion, solvent, distance=distance, image_coefficient=image_coefficient,
        temperature=temperature, grid=grid, cavity=cavity, surface_length=surface_length,
    ).nonequilibrium(ion, frozen_at=frozen_at)


def free_energy_curves(
    reactant: Ion, product: Ion, solvent: SolventLike, zeta, *, distance: Optional[float],
    overpotential: float = 0.0, image_coefficient: float = -1.0, temperature: float = DEFAULT_TEMP,
    grid: Grid = DEFAULT_GRID, surface_length: Optional[float] = None,
) -> FreeEnergyCurves:
    """Return the diabatic curves G_R and G_P along zeta, each in its own ion's cavity.

    At each zeta the solvent equilibrates to q_R + (q_P - q_R) zeta. G_R(0) = 0 and
    G_P(1) = overpotential (kcal/mol), whichever zeta are sampled.
    """
    return _setting(
        reactant, product, solvent, distance=distance, image_coefficient=image_coefficient,
        temperature=temperature, grid=grid, surface_length=surface_length,
    ).free_energy_curves(zeta, overpotential)


def linear_response(
    reactant: Ion, product: Ion, solvent: SolventLike, *, distance: Optional[float],
    image_coefficient: float = -1.0, temperature: float = DEFAULT_TEMP,
) -> float:
    """Return the analytic lambda_lin in kcal/mol, in the product cavity and DSCFT's integration domain."""
    return _setting(
        reactant, product, solvent, distance=distance, image_coefficient=image_coefficient, temperature=temperature
    ).linear_response()


def saturation_radius(
    reactant: Ion, product: Ion, solvent: SolventLike, *, threshold: float = 0.1,
    temperature: float = DEFAULT_TEMP, grid: Grid = DEFAULT_GRID,
) -> Optional[float]:
    """Return r_shell in Angstrom, or None without a saturated shell.

    r_shell bounds the region around the ion in bulk where the radial contribution to
    lambda lies more than threshold below linear response. It is read from the local
    density versus |D_R - D_P| near a wall SHELL_WALL_DISTANCE away.
    """
    return _setting(
        reactant, product, solvent, distance=SHELL_WALL_DISTANCE, image_coefficient=0.0,
        temperature=temperature, grid=grid,
    ).saturation_radius(threshold)
