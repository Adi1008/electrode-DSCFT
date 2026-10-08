"""Physics utilities for electrode-DSCFT calculations.

The manuscript uses psi for electrostatic potentials and Z_or,s for the
orientational partition factor. Here, field_magnitude quantities are electric
field magnitudes divided by E0 = e / (4*pi*epsilon_0*a_tilde**2), not potentials
or potential differences. grad_psi_* components are signed potential gradients
in the same field units, so their negatives are electric-field components.
The image charge is q_image = image_charge_factor * q.
"""

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import brentq
from tqdm import tqdm

from electrode_DSCFT import components, constants, geometry
from electrode_DSCFT.results import SolvationResult

EPSILON_0 = constants.EPSILON_0
E = constants.E
DEFAULT_TEMP = constants.DEFAULT_TEMP

FREE_ENERGY_COMPONENTS = (
    "translation",
    "mixing",
    "orientational",
    "polarization",
    "field",
    "surface",
)


def log_sinhc(x, eps: float = 1e-12):
    """Numerically-stable log(sinh(x)/x). Vectorized."""
    x = np.asarray(x, dtype=float)
    ax = np.abs(x)
    out = np.empty_like(x, dtype=float)

    # very small |x|: sinh(x)/x ≈ 1 + x^2/6 + x^4/120
    small = ax < 1e-4
    xs = x[small]
    out[small] = np.log1p((xs**2) / 6.0 + (xs**4) / 120.0)

    # very large |x|: sinh(x) ≈ 0.5*exp(|x|)
    large = ax > 50.0
    xl = ax[large]
    out[large] = xl - np.log(2.0 * xl)

    # mid-range
    mid = ~(small | large)
    xm = ax[mid]
    out[mid] = np.log(np.sinh(xm) / np.maximum(xm, eps))
    return out


def logsumexp(a):
    """More barebones version of scipy.special.logsumexp to speed up performance."""
    a = np.asarray(a, dtype=float)
    m = np.max(a)
    return m + np.log(np.sum(np.exp(a - m)))


def exp_from_logs(log_terms):
    """Make sure outputs sum to 1 exactly."""
    lse = logsumexp(log_terms)
    v = np.exp(log_terms - lse)
    return v, lse


def _clip_and_normalize_volume_fractions(
    volume_fractions, min_value: float = 0.0, max_value: float = 1.0
):
    """Normalize roundoff while preserving absent species and pure solvents."""
    volume_fractions = np.asarray(volume_fractions, dtype=float)
    volume_fractions = np.clip(volume_fractions, min_value, max_value)
    return volume_fractions / volume_fractions.sum()


def _surface_beta_u_at_ind(csts, grid, ind, eps: float = 1e-30):
    """Return per-solvent beta*U(z) at a grid index, or None if surface field is off."""
    surface_gamma = csts.get("surface_gamma_kcal")
    surface_length = csts.get("surface_length_angstrom")
    kcal_beta = csts.get("kcal_beta")
    if (
        surface_gamma is None
        or surface_length is None
        or kcal_beta is None
        or surface_length <= 0
    ):
        return None

    z = float(np.asarray(grid["z"]).flat[ind])
    z = max(z, 0.0)
    return (
        kcal_beta * np.asarray(surface_gamma, dtype=float) * np.exp(-z / surface_length)
    )


def _solvent_reference_volume_fractions(csts, bulk_volume_fractions, beta_u_surface):
    """Return the neutral-cavity solvent profile at the same surface potential."""
    bulk = np.asarray(bulk_volume_fractions, dtype=float)
    if beta_u_surface is None or not np.any(beta_u_surface):
        return bulk
    # The wall still acts on the solvent when the ion's charge is removed.
    # Solve only incompressibility at zero field, without changing the cavity.
    _, reference = solve_u_equil(csts, bulk, 0.0, beta_u=beta_u_surface)
    return _clip_and_normalize_volume_fractions(reference)


def _free_energy_components(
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
    """Return local excess energies relative to the same neutral cavity.

    Subtract the wall-equilibrated solvent background before applying the
    metric and integrating. The field density is the screened field energy;
    its analytic vacuum reference is subtracted only after integration.
    Without surface affinity the solvent reference is the bulk composition.
    """
    local = np.asarray(local_volume_fractions, dtype=float)
    bulk = np.asarray(bulk_volume_fractions, dtype=float)
    scale_a3 = np.asarray(csts["scale_a3"], dtype=float)
    reference = _solvent_reference_volume_fractions(csts, bulk, beta_u_surface)

    log_ratio = np.zeros_like(local)
    active = (local > 0.0) & (bulk > 0.0)
    log_ratio[active] = np.log(local[active] / bulk[active])
    reference_log_ratio = np.zeros_like(reference)
    reference_active = (reference > 0.0) & (bulk > 0.0)
    reference_log_ratio[reference_active] = np.log(
        reference[reference_active] / bulk[reference_active]
    )

    if orientational_partition_field_magnitude is None:
        orientational_partition_field_magnitude = orientational_field_magnitude
    log_z_or = log_sinhc(
        np.asarray(csts["mu_ratio"]) * orientational_partition_field_magnitude
    )
    beta_u_surface = (
        np.zeros_like(local)
        if beta_u_surface is None
        else np.asarray(beta_u_surface, dtype=float)
    )

    prefactor = float(metric_factor)
    terms = {
        "translation": -2 * np.pi * np.sum((local - reference) * scale_a3),
        "mixing": 2
        * np.pi
        * np.sum(scale_a3 * (local * log_ratio - reference * reference_log_ratio)),
        "orientational": (
            csts["g_coeff"] * chi_or * orientational_field_magnitude**2
            - 2 * np.pi * np.sum(local * scale_a3 * log_z_or)
        ),
        "polarization": 0.5
        * csts["g_coeff"]
        * chi_el
        * electronic_field_magnitude**2,
        "field": 0.5 * csts["g_coeff"] * electronic_field_magnitude**2,
        "surface": 2 * np.pi * np.sum((local - reference) * scale_a3 * beta_u_surface),
    }
    return {name: float(prefactor * value) for name, value in terms.items()}


def _log_num_terms_equil(
    csts, bulk_volume_fractions, field_magnitude, u, beta_u=None, eps: float = 1e-12
):
    """Build per-solvent log numerators (equilibrium path).

    L_i(u) = log(phi_i)
           + log( sinh(mu_i * field_magnitude) / (mu_i * field_magnitude) )
           - u * scale_v_i
           + alpha_vol_i * (field_magnitude^2)
    """
    bulk_volume_fractions_array = np.asarray(bulk_volume_fractions, dtype=float)

    # log(phi); if phi=0, make it -inf so the solvent drops out cleanly
    log_phi = np.full_like(bulk_volume_fractions_array, -np.inf, dtype=float)
    with np.errstate(divide="ignore"):
        mask = bulk_volume_fractions_array > 0.0
        log_phi[mask] = np.log(bulk_volume_fractions_array[mask])

    dipole_field_coupling = np.asarray(csts["mu_ratio"], dtype=float) * field_magnitude
    alpha_term = np.asarray(csts["alpha_vol"], dtype=float) * (field_magnitude**2)
    volume_scale_term = float(u) * np.asarray(csts["scale_v"], dtype=float)

    log_terms = (
        log_phi
        + log_sinhc(dipole_field_coupling, eps=eps)
        - volume_scale_term
        + alpha_term
    )
    if beta_u is not None:
        log_terms = log_terms - beta_u
    return log_terms


def volume_fraction_constraint(
    u, csts, bulk_volume_fractions, field_magnitude, beta_u=None
):
    """Root function in u for the constraint sum_i v_i(u) = 1.

    We solve: logsumexp(L(u)) = 0, where L(u) are the per-solvent log numerators.
    """
    log_terms = _log_num_terms_equil(
        csts, bulk_volume_fractions, field_magnitude, u, beta_u=beta_u
    )
    return logsumexp(log_terms)  # target is 0 (since log(1) = 0)


def calculate_volume_fractions_from_u(
    u, csts, bulk_volume_fractions, field_magnitude, beta_u=None
):
    """Given u, return solvent volume fractions v(u) (sum to 1, each in (0,1))."""
    log_terms = _log_num_terms_equil(
        csts, bulk_volume_fractions, field_magnitude, u, beta_u=beta_u
    )
    local_volume_fractions, _ = exp_from_logs(log_terms)
    return _clip_and_normalize_volume_fractions(local_volume_fractions)


def solve_u_equil(
    csts,
    bulk_volume_fractions,
    field_magnitude,
    beta_u=None,
    u_left: float = -80.0,
    u_right: float = 80.0,
):
    """Solve incompressibility with a guaranteed bracket and check its residual.

    Write each active log weight as b_i - u*v_i, with v_i > 0. At
    max(b_i/v_i) at least one weight is one, so their sum is >= 1;
    at max((b_i + log(N))/v_i) every weight is <= 1/N. These bounds
    bracket the unique root even when the initial interval is too small.
    Normalizing an unconverged solution is never used as a fallback.
    """
    offsets = _log_num_terms_equil(
        csts, bulk_volume_fractions, field_magnitude, 0.0, beta_u=beta_u
    )
    scales = np.asarray(csts["scale_v"], dtype=float)
    active = np.asarray(bulk_volume_fractions) > 0.0
    if (
        not np.any(active)
        or not np.all(np.isfinite(offsets[active]))
        or not np.all(np.isfinite(scales))
        or np.any(scales <= 0.0)
    ):
        raise ValueError(
            "Pressure solve requires finite log weights and positive volumes."
        )
    offsets_active, scales_active = offsets[active], scales[active]

    def g(u):
        return logsumexp(offsets_active - u * scales_active)

    lower = float(np.max(offsets_active / scales_active))
    upper = float(np.max((offsets_active + np.log(active.sum())) / scales_active))
    if abs(g(lower)) <= 1e-12:
        u_star = lower
    elif abs(g(upper)) <= 1e-12:
        u_star = upper
    else:
        u_star = brentq(
            g,
            min(u_left, lower),
            max(u_right, upper),
            xtol=1e-12,
            rtol=4 * np.finfo(float).eps,
            maxiter=200,
        )
    residual = g(u_star)
    if not np.isfinite(residual) or abs(residual) > 1e-8:
        raise RuntimeError(
            f"Pressure solve did not converge: log residual={residual:.3e}."
        )
    local_volume_fractions, _ = exp_from_logs(offsets - u_star * scales)
    return float(u_star), local_volume_fractions


def _log_num_terms_noneq(
    csts,
    bulk_volume_fractions,
    orientational_field_magnitude,
    electronic_field_magnitude,
    u_or_us,
    beta_u=None,
    eps: float = 1e-12,
):
    """Non-equilibrium log numerators (separate orientational/electronic fields).

    L_i = log(phi_i)
        + log( sinh(mu_i * orientational_field_magnitude) / (mu_i * orientational_field_magnitude) )
        - u*scale_v_i  (or -us_i if you pass per-solvent 'us')
        + alpha_vol_i * (electronic_field_magnitude^2)
    """
    bulk_volume_fractions_array = np.asarray(bulk_volume_fractions, dtype=float)

    log_phi = np.full_like(bulk_volume_fractions_array, -np.inf, dtype=float)
    with np.errstate(divide="ignore"):
        mask = bulk_volume_fractions_array > 0.0
        log_phi[mask] = np.log(bulk_volume_fractions_array[mask])

    dipole_field_coupling = (
        np.asarray(csts["mu_ratio"], dtype=float) * orientational_field_magnitude
    )
    alpha_term = np.asarray(csts["alpha_vol"], dtype=float) * (
        electronic_field_magnitude**2
    )

    if np.isscalar(u_or_us):
        volume_scale_term = float(u_or_us) * np.asarray(csts["scale_v"], dtype=float)
    else:
        volume_scale_term = np.asarray(u_or_us, dtype=float)

    log_terms = (
        log_phi
        + log_sinhc(dipole_field_coupling, eps=eps)
        - volume_scale_term
        + alpha_term
    )
    if beta_u is not None:
        log_terms = log_terms - beta_u
    return log_terms


def calculate_volume_fractions_from_u_non_eq(
    u_or_us,
    csts,
    bulk_volume_fractions,
    orientational_field_magnitude,
    electronic_field_magnitude,
    beta_u=None,
):
    """Non-equilibrium volume fractions.

    Use separate orientational and electronic field magnitudes in the same
    log-domain expression as the equilibrium calculation.
    """
    log_terms = _log_num_terms_noneq(
        csts,
        bulk_volume_fractions,
        orientational_field_magnitude,
        electronic_field_magnitude,
        u_or_us,
        beta_u=beta_u,
    )
    local_volume_fractions, _ = exp_from_logs(log_terms)
    return _clip_and_normalize_volume_fractions(local_volume_fractions)


def solve_field_magnitude(
    csts,
    D_field,
    ind,
    local_volume_fractions,
    field_magnitude_guess,
    eps: float = 1e-12,
):
    """Solve the constitutive relation for the scaled electric-field magnitude.

    field_magnitude = ||D|| / (1 + chi_el + chi_or(field_magnitude)).
    The bracketed solve does not require the supplied field_magnitude_guess.
    """
    D_x = float(D_field["D_x"].flat[ind])
    D_z = float(D_field["D_z"].flat[ind])
    D_mag = np.hypot(D_x, D_z)
    if D_mag == 0.0:
        return 0.0
    chi_el = calculate_electronic_susceptibility(csts, local_volume_fractions)

    def residual(fraction):
        chi_or = calculate_orientational_susceptibility(
            csts, local_volume_fractions, fraction * D_mag
        )
        return fraction * (1.0 + chi_el + chi_or) - 1.0

    # Solve for E/D so an absolute field tolerance cannot erase weak fields.
    return float(
        D_mag * brentq(residual, 0.0, 1.0, xtol=1e-12, rtol=1e-10, maxiter=200)
    )


def calculate_electronic_susceptibility(csts, local_volume_fractions):
    """Electronic susceptibility: sum_i alpha_ratio_i * v_i (vectorized)."""
    alpha_ratio = np.asarray(csts["alpha_ratio"], dtype=float)
    local_volume_fractions = np.asarray(local_volume_fractions, dtype=float)
    return float(np.dot(alpha_ratio, local_volume_fractions))


def calculate_orientational_susceptibility(
    csts, local_volume_fractions, field_magnitude, eps: float = 1e-12
):
    """Orientational susceptibility (vectorized, stable small/large-x branches)."""
    chi_perp, _ = calculate_orientational_susceptibility_components(
        csts, local_volume_fractions, field_magnitude
    )
    return chi_perp


def calculate_orientational_susceptibility_components(
    csts,
    local_volume_fractions,
    field_magnitude,
    eps: float = 1e-12,
    small_x: float = 1e-2,
):
    """Return (chi_perp, chi_par) for the orientational response of Langevin dipoles.

    The scalar chi_or corresponds to chi_perp = P/E, where E is the scaled
    field magnitude and
        P(E) = Σ_i [ mu_ratio_pref_i * v_i * L(x_i) ] with x_i = mu_ratio_i * E
        L(x) = coth(x) - 1/x.

    The longitudinal component is
        chi_par = dP/dE.
    """
    local_volume_fractions = np.asarray(local_volume_fractions, dtype=float)
    mu_ratio = np.asarray(csts["mu_ratio"], dtype=float)
    mu_ratio_pref = np.asarray(csts["mu_ratio_pref"], dtype=float)

    x = mu_ratio * abs(float(field_magnitude))

    # We need:
    #   chi_perp uses L(x)/x
    #   chi_par  uses dL/dx
    l_over_x = np.empty_like(x)
    d_l_dx = np.empty_like(x)

    small = x < small_x
    if np.any(small):
        xs = x[small]
        xs2 = xs * xs
        xs4 = xs2 * xs2
        # L(x) = x/3 - x^3/45 + 2x^5/945 + ...
        # => L(x)/x = 1/3 - x^2/45 + 2x^4/945 + ...
        l_over_x[small] = (1.0 / 3.0) - (xs2 / 45.0) + (2.0 * xs4 / 945.0)
        # dL/dx = 1/3 - x^2/15 + 2x^4/189 + ...
        d_l_dx[small] = (1.0 / 3.0) - (xs2 / 15.0) + (2.0 * xs4 / 189.0)

    if np.any(~small):
        xl = x[~small]
        # L(x) = coth(x) - 1/x = 1/tanh(x) - 1/x
        L = 1.0 / np.tanh(xl) - 1.0 / xl
        l_over_x[~small] = L / xl
        # d/dx coth(x) = -csch^2(x); d/dx(-1/x)=1/x^2
        inv_sinh_sq = np.zeros_like(xl)
        moderate = xl <= 20.0
        if np.any(moderate):
            sinh_x = np.sinh(xl[moderate])
            inv_sinh_sq[moderate] = 1.0 / (sinh_x * sinh_x)
        d_l_dx[~small] = (1.0 / (xl * xl)) - inv_sinh_sq

    pref = mu_ratio_pref * mu_ratio * local_volume_fractions
    chi_perp = float(np.sum(pref * l_over_x))
    chi_par = float(np.sum(pref * d_l_dx))
    return chi_perp, chi_par


def eps_tensor_xz_from_chi(
    D_x: float,
    D_z: float,
    chi_el: float,
    chi_or_perp: float,
    chi_or_par: float,
    eps: float = 1e-14,
):
    """Build static epsilon components (x,z plane).

    Assumes the orientational susceptibility tensor is axisymmetric about the local field direction n = D/|D|:

        chi_or,ij = chi_perp (δ_ij - n_i n_j) + chi_par n_i n_j
        eps_ij = δ_ij + chi_el δ_ij + chi_or,ij

    Returns (eps_xx, eps_zz, eps_xz) in the electrode basis (x parallel, z normal).
    """
    D_mag = float(np.hypot(D_x, D_z))
    if D_mag > eps:
        nx = D_x / D_mag
        nz = D_z / D_mag
    else:
        nx = 0.0
        nz = 0.0

    base = 1.0 + float(chi_el) + float(chi_or_perp)
    delta = float(chi_or_par) - float(chi_or_perp)

    eps_xx = base + delta * (nx * nx)
    eps_zz = base + delta * (nz * nz)
    eps_xz = delta * (nx * nz)
    return eps_xx, eps_zz, eps_xz


def calculate_equilibrium_fields_at_point(
    csts,
    bulk_volume_fractions,
    D_field,
    ind,
    field_magnitude_guess,
    grid,
    eps: float = 1e-12,
):
    """Solve the local field and composition self-consistently.

    For each trial field, equilibrate the composition before evaluating the
    constitutive relation D = (1 + chi_el + chi_or) * field_magnitude. A single
    alternating update can leave large residuals in preferentially solvated
    mixtures, even when the guesses come from nearby grid points.
    """
    beta_u = _surface_beta_u_at_ind(csts, grid, ind, eps=eps)
    D_mag = float(np.hypot(D_field["D_x"].flat[ind], D_field["D_z"].flat[ind]))

    if D_mag == 0.0:
        field_magnitude_out = 0.0
    elif np.count_nonzero(np.asarray(bulk_volume_fractions) > 0.0) == 1:
        # In a pure solvent the composition is fixed, so no nested solve is needed.
        local = _clip_and_normalize_volume_fractions(bulk_volume_fractions)
        field_magnitude_out = solve_field_magnitude(
            csts, D_field, ind, local, field_magnitude_guess, eps=eps
        )
    else:

        def constitutive_residual(field_fraction):
            field_magnitude = field_fraction * D_mag
            _, local = solve_u_equil(
                csts, bulk_volume_fractions, field_magnitude, beta_u=beta_u
            )
            chi_el = calculate_electronic_susceptibility(csts, local)
            chi_or = calculate_orientational_susceptibility(
                csts, local, field_magnitude, eps=eps
            )
            return field_fraction * (1.0 + chi_el + chi_or) - 1.0

        # Nonnegative susceptibilities bracket field_magnitude / |D| in [0, 1].
        # Solving for this ratio also controls relative error in weak fields.
        field_fraction = brentq(
            constitutive_residual, 0.0, 1.0, xtol=1e-12, rtol=1e-10, maxiter=200
        )
        field_magnitude_out = float(field_fraction * D_mag)

    u_star, local_volume_fractions = solve_u_equil(
        csts, bulk_volume_fractions, field_magnitude_out, beta_u=beta_u
    )
    local_volume_fractions = _clip_and_normalize_volume_fractions(
        local_volume_fractions
    )

    chi_el = calculate_electronic_susceptibility(csts, local_volume_fractions)
    chi_or = calculate_orientational_susceptibility(
        csts, local_volume_fractions, field_magnitude_out, eps=eps
    )
    free_energy_components = _free_energy_components(
        csts=csts,
        local_volume_fractions=local_volume_fractions,
        bulk_volume_fractions=bulk_volume_fractions,
        chi_or=chi_or,
        chi_el=chi_el,
        orientational_field_magnitude=field_magnitude_out,
        electronic_field_magnitude=field_magnitude_out,
        metric_factor=grid["metric_factor"].flat[ind],
        beta_u_surface=beta_u,
    )

    return {
        "chi_or": chi_or,
        "chi_el": chi_el,
        "u": float(u_star),
        "field_magnitude": float(field_magnitude_out),
        "free_energy_components": free_energy_components,
        "local_volume_fractions": local_volume_fractions,
    }


def calculate_nonequilibrium_fields_at_point(
    csts,
    D_initial,
    D_final,
    ind,
    chi_or,
    chi_el,
    orientational_field_magnitude,
    local_volume_fractions,
    bulk_volume_fractions,
    grid,
):
    """Calculate non-equilibrium field at a point for ion pair, returning a dictionary."""
    # Frozen orientational potential gradient from the reactant equilibrium.
    grad_psi_or_x = -D_initial["D_x"].flat[ind] / (1 + chi_el + chi_or)
    grad_psi_or_z = -D_initial["D_z"].flat[ind] / (1 + chi_el + chi_or)
    orientational_gradient_magnitude = np.sqrt(grad_psi_or_x**2 + grad_psi_or_z**2)

    # Electronic potential gradient responding to the new charge while the
    # solvent structure and orientational polarization remain frozen.
    grad_psi_el_x = -(D_final["D_x"].flat[ind] + chi_or * grad_psi_or_x) / (1 + chi_el)
    grad_psi_el_z = -(D_final["D_z"].flat[ind] + chi_or * grad_psi_or_z) / (1 + chi_el)
    electronic_gradient_magnitude = np.sqrt(grad_psi_el_x**2 + grad_psi_el_z**2)

    beta_u_surface = _surface_beta_u_at_ind(csts, grid, ind)
    if beta_u_surface is None:
        beta_u_surface = np.zeros(len(local_volume_fractions))

    free_energy_components = _free_energy_components(
        csts=csts,
        local_volume_fractions=local_volume_fractions,
        bulk_volume_fractions=bulk_volume_fractions,
        chi_or=chi_or,
        chi_el=chi_el,
        orientational_field_magnitude=orientational_field_magnitude,
        electronic_field_magnitude=electronic_gradient_magnitude,
        metric_factor=grid["metric_factor"].flat[ind],
        beta_u_surface=beta_u_surface,
        orientational_partition_field_magnitude=orientational_gradient_magnitude,
    )

    return {
        "electronic_field_magnitude": electronic_gradient_magnitude,
        "free_energy_components": free_energy_components,
    }


# Array versions of the local physics above. The displacement field is
# prescribed, so every grid point is independent and all of them are solved
# together. Shapes: N flattened grid points, S solvents. The scalar point
# functions remain the reference implementation these are tested against.

_FIELD_BISECTION_STEPS = 60


def _surface_beta_u_array(csts, grid):
    """Return per-solvent beta*U(z) at every grid point, shape (N, S), or None."""
    surface_gamma = csts.get("surface_gamma_kcal")
    surface_length = csts.get("surface_length_angstrom")
    kcal_beta = csts.get("kcal_beta")
    if (
        surface_gamma is None
        or surface_length is None
        or kcal_beta is None
        or surface_length <= 0
    ):
        return None

    z = np.maximum(np.asarray(grid["z"], dtype=float).ravel(), 0.0)
    return (
        kcal_beta
        * np.asarray(surface_gamma, dtype=float)
        * np.exp(-z / surface_length)[:, None]
    )


def _solve_u_equil_array(
    csts, bulk_volume_fractions, field_magnitude, beta_u=None, max_iter: int = 60
):
    """Array version of solve_u_equil for N independent points.

    field_magnitude has shape (N,) and beta_u shape (N, S). Return u (N,)
    and the clipped, normalized local volume fractions (N, S).

    g(u) = logsumexp(b - u*v) is convex and decreasing, and g >= 0 at
    max(b_i/v_i), so Newton's method started there increases monotonically
    to the root. Absent species stay exactly zero, and a single active
    species needs no solve. Normalizing an unconverged point is never used
    as a fallback.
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
    if (
        not np.any(active)
        or not np.all(np.isfinite(offsets))
        or not np.all(np.isfinite(scales))
        or np.any(scales <= 0.0)
    ):
        raise ValueError(
            "Pressure solve requires finite log weights and positive volumes."
        )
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
        # Convergence is quadratic, so the error left after a step this
        # small is far below roundoff. The next pass evaluates the state.
        converged = np.all(np.abs(step) <= 1e-10 * np.maximum(1.0, np.abs(u)))

    worst = int(np.argmax(np.abs(residual)))
    if not np.isfinite(residual[worst]) or abs(residual[worst]) > 1e-8:
        raise RuntimeError(
            "Pressure solve did not converge: "
            f"log residual={residual[worst]:.3e} at point {worst}."
        )
    local_volume_fractions = np.zeros((field.shape[0], bulk.size))
    local_volume_fractions[:, active] = active_fractions
    local_volume_fractions = np.clip(local_volume_fractions, 0.0, 1.0)
    return u, local_volume_fractions / np.sum(
        local_volume_fractions, axis=1, keepdims=True
    )


def _susceptibilities_array(
    csts, local_volume_fractions, field_magnitude, small_x: float = 1e-2
):
    """Return (chi_el, chi_perp, chi_par), each of shape (N,).

    Array version of calculate_electronic_susceptibility and
    calculate_orientational_susceptibility_components, with the same small-x
    series and large-x guard. local_volume_fractions has shape (N, S).
    """
    local = np.asarray(local_volume_fractions, dtype=float)
    mu_ratio = np.asarray(csts["mu_ratio"], dtype=float)
    mu_ratio_pref = np.asarray(csts["mu_ratio_pref"], dtype=float)
    chi_el = local @ np.asarray(csts["alpha_ratio"], dtype=float)

    x = mu_ratio * np.abs(np.asarray(field_magnitude, dtype=float))[:, None]
    small = x < small_x
    # Placeholders keep the branch that np.where discards free of warnings.
    xs = np.where(small, x, 0.0)
    xs2 = xs * xs
    xs4 = xs2 * xs2
    xl = np.where(small, 1.0, x)
    moderate = xl <= 20.0
    sinh_x = np.sinh(np.where(moderate, xl, 1.0))

    # L(x)/x and dL/dx for the Langevin function L(x) = coth(x) - 1/x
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
    chi_perp = np.sum(pref * l_over_x, axis=1)
    chi_par = np.sum(pref * d_l_dx, axis=1)
    return chi_el, chi_perp, chi_par


def _field_direction_array(D_x, D_z, eps: float = 1e-14):
    """Return the components of n = D/|D|, or zero where |D| <= eps."""
    D_mag = np.hypot(D_x, D_z)
    nonzero = D_mag > eps
    D_mag = np.where(nonzero, D_mag, 1.0)
    return np.where(nonzero, D_x / D_mag, 0.0), np.where(nonzero, D_z / D_mag, 0.0)


def _eps_tensor_xz_from_chi_array(
    D_x, D_z, chi_el, chi_or_perp, chi_or_par, eps: float = 1e-14
):
    """Array version of eps_tensor_xz_from_chi: (eps_xx, eps_zz, eps_xz)."""
    nx, nz = _field_direction_array(D_x, D_z, eps=eps)
    base = 1.0 + chi_el + chi_or_perp
    delta = chi_or_par - chi_or_perp
    return base + delta * (nx * nx), base + delta * (nz * nz), delta * (nx * nz)


def _solvent_reference_volume_fractions_array(
    csts, bulk_volume_fractions, beta_u_surface, n_points
):
    """Array version of _solvent_reference_volume_fractions, shape (N, S)."""
    bulk = np.asarray(bulk_volume_fractions, dtype=float)
    reference = np.broadcast_to(bulk, (n_points, bulk.size))
    if beta_u_surface is None:
        return reference
    has_wall = np.any(beta_u_surface != 0.0, axis=1)
    if not np.any(has_wall):
        return reference
    # The wall still acts on the solvent when the ion's charge is removed.
    # Solve only incompressibility at zero field, without changing the cavity.
    _, wall_reference = _solve_u_equil_array(
        csts, bulk, np.zeros(n_points), beta_u=beta_u_surface
    )
    return np.where(has_wall[:, None], wall_reference, reference)


def _free_energy_components_array(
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
    """Array version of _free_energy_components; each term has shape (N,)."""
    local = np.asarray(local_volume_fractions, dtype=float)
    bulk = np.asarray(bulk_volume_fractions, dtype=float)
    scale_a3 = np.asarray(csts["scale_a3"], dtype=float)
    reference = _solvent_reference_volume_fractions_array(
        csts, bulk, beta_u_surface, local.shape[0]
    )

    def log_ratio_to_bulk(fractions):
        active = (fractions > 0.0) & (bulk > 0.0)
        return np.log(np.where(active, fractions, 1.0) / np.where(active, bulk, 1.0))

    log_ratio = log_ratio_to_bulk(local)
    reference_log_ratio = log_ratio_to_bulk(reference)

    if orientational_partition_field_magnitude is None:
        orientational_partition_field_magnitude = orientational_field_magnitude
    log_z_or = log_sinhc(
        np.asarray(csts["mu_ratio"])
        * np.asarray(orientational_partition_field_magnitude, dtype=float)[:, None]
    )
    beta_u_surface = (
        np.zeros_like(local)
        if beta_u_surface is None
        else np.asarray(beta_u_surface, dtype=float)
    )

    terms = {
        "translation": -2 * np.pi * np.sum((local - reference) * scale_a3, axis=1),
        "mixing": 2
        * np.pi
        * np.sum(
            scale_a3 * (local * log_ratio - reference * reference_log_ratio), axis=1
        ),
        "orientational": (
            csts["g_coeff"] * chi_or * orientational_field_magnitude**2
            - 2 * np.pi * np.sum(local * scale_a3 * log_z_or, axis=1)
        ),
        "polarization": 0.5 * csts["g_coeff"] * chi_el * electronic_field_magnitude**2,
        "field": 0.5 * csts["g_coeff"] * electronic_field_magnitude**2,
        "surface": 2
        * np.pi
        * np.sum((local - reference) * scale_a3 * beta_u_surface, axis=1),
    }
    prefactor = np.asarray(metric_factor, dtype=float)
    return {name: prefactor * value for name, value in terms.items()}


def _calculate_equilibrium_fields_array(csts, bulk_volume_fractions, D_field, grid):
    """Array version of calculate_equilibrium_fields_at_point for the whole grid.

    Bisect field_magnitude / |D| at every point at once, equilibrating the
    composition at each trial field. Return the keys of the point function
    as flattened arrays, plus the longitudinal susceptibility chi_or_par.
    """
    bulk = np.asarray(bulk_volume_fractions, dtype=float)
    beta_u = _surface_beta_u_array(csts, grid)
    D_mag = np.hypot(np.ravel(D_field["D_x"]), np.ravel(D_field["D_z"]))

    # In a pure solvent the composition is fixed, so no nested solve is needed.
    pure_local = None
    if np.count_nonzero(bulk > 0.0) == 1:
        pure_local = np.broadcast_to(
            _clip_and_normalize_volume_fractions(bulk), (D_mag.size, bulk.size)
        )

    # Nonnegative susceptibilities bracket field_magnitude / |D| in [0, 1].
    # Solving for this ratio also controls relative error in weak fields.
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
    # Points with |D| = 0 get a zero field.
    field_magnitude = 0.5 * (lower + upper) * D_mag

    u, local_volume_fractions = _solve_u_equil_array(
        csts, bulk, field_magnitude, beta_u=beta_u
    )
    chi_el, chi_or, chi_or_par = _susceptibilities_array(
        csts, local_volume_fractions, field_magnitude
    )
    free_energy_components = _free_energy_components_array(
        csts=csts,
        local_volume_fractions=local_volume_fractions,
        bulk_volume_fractions=bulk,
        chi_or=chi_or,
        chi_el=chi_el,
        orientational_field_magnitude=field_magnitude,
        electronic_field_magnitude=field_magnitude,
        metric_factor=np.ravel(grid["metric_factor"]),
        beta_u_surface=beta_u,
    )

    return {
        "chi_or": chi_or,
        "chi_el": chi_el,
        "chi_or_par": chi_or_par,
        "u": u,
        "field_magnitude": field_magnitude,
        "free_energy_components": free_energy_components,
        "local_volume_fractions": local_volume_fractions,
    }


def _calculate_nonequilibrium_fields_array(
    csts,
    D_initial,
    D_final,
    chi_or,
    chi_el,
    orientational_field_magnitude,
    local_volume_fractions,
    bulk_volume_fractions,
    grid,
):
    """Array version of calculate_nonequilibrium_fields_at_point for the whole grid."""
    # Frozen orientational potential gradient from the reactant equilibrium.
    grad_psi_or_x = -np.ravel(D_initial["D_x"]) / (1 + chi_el + chi_or)
    grad_psi_or_z = -np.ravel(D_initial["D_z"]) / (1 + chi_el + chi_or)
    orientational_gradient_magnitude = np.sqrt(grad_psi_or_x**2 + grad_psi_or_z**2)

    # Electronic potential gradient responding to the new charge while the
    # solvent structure and orientational polarization remain frozen.
    grad_psi_el_x = -(np.ravel(D_final["D_x"]) + chi_or * grad_psi_or_x) / (1 + chi_el)
    grad_psi_el_z = -(np.ravel(D_final["D_z"]) + chi_or * grad_psi_or_z) / (1 + chi_el)
    electronic_gradient_magnitude = np.sqrt(grad_psi_el_x**2 + grad_psi_el_z**2)

    free_energy_components = _free_energy_components_array(
        csts=csts,
        local_volume_fractions=local_volume_fractions,
        bulk_volume_fractions=bulk_volume_fractions,
        chi_or=chi_or,
        chi_el=chi_el,
        orientational_field_magnitude=orientational_field_magnitude,
        electronic_field_magnitude=electronic_gradient_magnitude,
        metric_factor=np.ravel(grid["metric_factor"]),
        beta_u_surface=_surface_beta_u_array(csts, grid),
        orientational_partition_field_magnitude=orientational_gradient_magnitude,
    )

    return {
        "electronic_field_magnitude": electronic_gradient_magnitude,
        "free_energy_components": free_energy_components,
    }


def _validate_volume_fractions(bulk_volume_fractions, solvents=None) -> None:
    """Reject invalid compositions before they can become numerical states."""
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
        raise ValueError(
            f"Right now, your volume fractions sum to {np.sum(bulk_volume_fractions):.6f}. Volume fractions must sum to 1."
        )


def _validate_image_charge_factor(image_charge_factor: float) -> float:
    try:
        image_factor = float(image_charge_factor)
    except (TypeError, ValueError) as exc:
        raise ValueError("image_charge_factor must be a float in [-1, 1].") from exc
    if not (-1.0 <= image_factor <= 1.0):
        raise ValueError("image_charge_factor must be within [-1, 1].")
    return image_factor


def _validate_reference_model(reference_model: str) -> str:
    if reference_model not in {"finite_cavity", "legacy"}:
        raise ValueError("reference_model must be 'finite_cavity' or 'legacy'.")
    return reference_model


def _make_image_charge(ion, image_charge_factor: float) -> components.Ion:
    image_factor = _validate_image_charge_factor(image_charge_factor)
    return components.Ion(
        charge=(image_factor * ion.charge),
        radius=ion.radius_angstroms,
        name=(f"mirror_{ion.name}" if abs(image_factor) > 0.0 else None),
    )


def _calculate_vacuum_correction(
    q1, q2, a1, distance_to_electrode_nd, reference_model="finite_cavity"
):
    reference_model = _validate_reference_model(reference_model)
    correction = (
        (q1**2) / (2 * a1)
        - (q1**2) / (8 * distance_to_electrode_nd)
        + (q2**2) / (8 * distance_to_electrode_nd)
        + (q1 * q2) / (4 * distance_to_electrode_nd)
    )
    if reference_model == "legacy":
        return correction

    finite_cavity_term = (1 / (8 * distance_to_electrode_nd)) * (
        (4 * a1 * distance_to_electrode_nd) / (4 * distance_to_electrode_nd**2 - a1**2)
        - np.log(
            (2 * distance_to_electrode_nd + a1) / (2 * distance_to_electrode_nd - a1)
        )
    )
    return correction - 0.5 * q2**2 * finite_cavity_term


def _make_solvent_arrays(solvents):
    alpha = np.array([s.polarizability_si for s in solvents])
    v = np.array([s.molecular_volume_si for s in solvents])
    mu_bar = np.array([s.dipole_moment_si for s in solvents])
    return alpha, v, mu_bar


def _resolve_surface_length(solvents, surface_length):
    if surface_length is not None:
        length = float(surface_length)
        if not np.isfinite(length) or length <= 0.0:
            raise ValueError("surface_length must be finite and positive.")
        return length

    solvent_lengths = [
        s.surface_length_angstrom
        for s in solvents
        if s.surface_length_angstrom is not None
    ]
    if not solvent_lengths:
        return None

    ref = float(solvent_lengths[0])
    if not np.isfinite(ref) or ref <= 0.0:
        raise ValueError("surface_length must be finite and positive.")
    for length in solvent_lengths[1:]:
        if not np.isclose(ref, float(length), rtol=0.0, atol=0.0):
            raise ValueError(
                "All solvent surface_length_angstrom values must match when provided."
            )
    return ref


def _calculate_displacement_fields(q_pair, grid):
    """Return the prescribed Coulomb ion/image displacement field.

    In this project, we assume that the electric displacement D can be written as the superposition of the individual displacement fields due to each ion.
    """
    D_x = (
        q_pair[0] / grid["r1_nd"] ** 2 * grid["cos1"]
        + q_pair[1] / grid["r2_nd"] ** 2 * grid["cos2"]
    )
    D_z = (
        q_pair[0] / grid["r1_nd"] ** 2 * grid["sin1"]
        + q_pair[1] / grid["r2_nd"] ** 2 * grid["sin2"]
    )
    D_mag = np.sqrt(D_x**2 + D_z**2)
    return D_x, D_z, D_mag


def _calculate_constants(alpha, v, mu_bar, f, a_tilde, v_tilde, temperature: float):
    beta = constants.calculate_beta(temperature)
    csts = {
        "alpha_ratio": alpha / (v * EPSILON_0),
        "mu_ratio": (beta * E * mu_bar) / (4 * np.pi * EPSILON_0 * a_tilde**2),
        "mu_ratio_pref": ((4 * np.pi * a_tilde**2) * mu_bar) / (E * v),
        "g_coeff": (beta * E**2 * f**3) / (8 * np.pi * EPSILON_0 * a_tilde),
        "g_vac_coeff": (beta * E**2) / (4 * np.pi * EPSILON_0 * a_tilde),
        "scale_v": v / v_tilde,
        "alpha_vol": alpha
        * (beta * E**2)
        / (32 * (np.pi**2) * (EPSILON_0**2) * (a_tilde**4)),
        "scale_a3": (f * a_tilde) ** 3 / v,
    }
    return csts


def calculate_equilibrium_fields(
    solvents,
    ion,
    bulk_volume_fractions,
    distance_to_electrode,
    sigma_points=100,
    tau_points=100,
    image_charge_factor: float = -1.0,
    temperature: float = DEFAULT_TEMP,
    verbose=True,
    surface_length=None,
    reference_model="finite_cavity",
):
    """Calculate equilibrium fields and excess solvation energy.

    Energy components subtract the solvent at zero ion charge in the same
    cavity and surface potential. The 'field' contribution includes the
    vacuum subtraction selected by reference_model. All contributions add
    directly to the total; the vacuum reference is recorded in metadata.
    """
    _validate_volume_fractions(bulk_volume_fractions, solvents)
    reference_model = _validate_reference_model(reference_model)

    image_charge = _make_image_charge(ion, image_charge_factor)
    ions = [ion, image_charge]

    # Get solvent properties
    alpha, v, mu_bar = _make_solvent_arrays(solvents)
    bulk_volume_fractions = np.array(bulk_volume_fractions)
    v_tilde = np.sum(bulk_volume_fractions * v)
    surface_gamma = np.array([s.surface_gamma_kcal for s in solvents], dtype=float)
    surface_length_angstrom = _resolve_surface_length(solvents, surface_length)
    if surface_length_angstrom is None and np.any(surface_gamma != 0.0):
        raise ValueError(
            "Surface field requested via surface_gamma, but no surface_length was provided."
        )

    # Get ion properties
    q = np.array([ion.charge for ion in ions])

    # Scaling
    grid = geometry.construct_bispherical_grid(
        ion, image_charge, distance_to_electrode, sigma_points, tau_points
    )
    a_tilde = grid["parameters"]["a_tilde"]
    a1 = grid["parameters"]["a1"]
    # a2 = grid['parameters']['a2'] # unused
    distance_to_electrode_nd = grid["parameters"]["distance_nd"]
    f = grid["parameters"]["f"]

    # Constants structure
    csts = _calculate_constants(alpha, v, mu_bar, f, a_tilde, v_tilde, temperature)
    csts["kcal_beta"] = float(constants.calculate_kcalbeta(temperature))
    csts["surface_gamma_kcal"] = surface_gamma
    csts["surface_length_angstrom"] = surface_length_angstrom

    # Build grid
    sigma = grid["sigma"]

    # Calculate displacement fields
    D_x, D_z, _ = _calculate_displacement_fields(q, grid)
    D_initial = {
        "D_x": D_x,
        "D_z": D_z,
    }

    # Solve every grid point at once (arrays come back flattened)
    res = _calculate_equilibrium_fields_array(
        csts, bulk_volume_fractions, D_initial, grid
    )
    shape = sigma.shape

    chi_or_eq = res["chi_or"].reshape(shape)
    chi_el_eq = res["chi_el"].reshape(shape)
    # longitudinal orientational susceptibility χ_parallel
    chi_or_par_eq = res["chi_or_par"].reshape(shape)
    equilibrium_field_magnitude = res["field_magnitude"].reshape(shape)

    # Static and optical dielectric constants
    eps_eq = 1.0 + chi_el_eq + chi_or_eq
    eps_op_eq = 1.0 + chi_el_eq

    # Local field direction from D (consistent with your current scalar constitutive assumption)
    # n_x = D_x/|D|, n_z = D_z/|D| (for plotting/quiver)
    field_dir_x, field_dir_z = _field_direction_array(D_x, D_z)

    # Epsilon tensor components in electrode basis:
    # ε_xx parallel to electrode, ε_zz perpendicular to electrode, ε_xz off-diagonal
    eps_par_eq, eps_perp_eq, eps_xz_eq = _eps_tensor_xz_from_chi_array(
        D_x, D_z, chi_el_eq, chi_or_eq, chi_or_par_eq
    )

    component_fields = {
        name: res["free_energy_components"][name].reshape(shape)
        for name in FREE_ENERGY_COMPONENTS
    }
    g_local = sum(component_fields.values())

    # Store volume fractions
    local_volume_fractions_grid = {
        solvent.name: np.ascontiguousarray(
            res["local_volume_fractions"][:, i_solvent]
        ).reshape(shape)
        for i_solvent, solvent in enumerate(solvents)
    }

    # Vacuum correction
    vac_corr = _calculate_vacuum_correction(
        q[0], q[1], a1, distance_to_electrode_nd, reference_model=reference_model
    )
    vac_corr_dim = vac_corr * csts["g_vac_coeff"]

    # Calculate solvation free energy
    kcal_beta = csts["kcal_beta"]
    integral_scale = grid["tau_gap"] * grid["sigma_gap"] / kcal_beta
    energy_contributions = {
        name: float(trapezoid(trapezoid(field, axis=0), axis=0) * integral_scale)
        for name, field in component_fields.items()
    }
    energy_contributions["field"] -= float(vac_corr_dim / kcal_beta)
    g_solv = sum(energy_contributions.values())

    fields = {
        "g_local": g_local,
        "equilibrium_field_magnitude": equilibrium_field_magnitude,
        "p_or_eq": chi_or_eq * equilibrium_field_magnitude,
        "eps_eq": eps_eq,
        "eps_op_eq": eps_op_eq,
        "chi_or_eq": chi_or_eq,
        "chi_el_eq": chi_el_eq,
        "chi_or_par_eq": chi_or_par_eq,  # χ_parallel
        "eps_par_eq": eps_par_eq,  # ε_xx (parallel to electrode)
        "eps_perp_eq": eps_perp_eq,  # ε_zz (perpendicular to electrode)
        "eps_xz_eq": eps_xz_eq,  # ε_xz
        "field_dir_x": field_dir_x,  # D_x/|D|
        "field_dir_z": field_dir_z,  # D_z/|D|
        **{f"g_{name}_local": field for name, field in component_fields.items()},
    }

    return SolvationResult(
        kind="equilibrium",
        energy_kcal_mol=float(g_solv),
        grid=grid,
        fields=fields,
        volume_fractions=local_volume_fractions_grid,
        energy_contributions_kcal_mol=energy_contributions,
        metadata={
            "solvents": tuple(solvents),
            "ion": ion,
            "bulk_volume_fractions": np.asarray(bulk_volume_fractions, dtype=float),
            "distance_to_electrode": float(distance_to_electrode),
            "temperature": float(temperature),
            "image_charge_factor": float(image_charge_factor),
            "surface_length": surface_length_angstrom,
            "reference_model": reference_model,
            "vacuum_reference_kcal_mol": float(vac_corr_dim / kcal_beta),
            "solvent_reference": "neutral_cavity_at_same_surface",
        },
    )


def calculate_nonequilibrium_fields(
    solvents,
    initial_ion,
    final_ion,
    bulk_volume_fractions,
    distance_to_electrode,
    sigma_points=100,
    tau_points=100,
    image_charge_factor: float = -1.0,
    temperature: float = DEFAULT_TEMP,
    verbose=True,
    surface_length=None,
    reference_model="finite_cavity",
):
    """Calculate frozen-solvent fields and excess solvation energy.

    The solvent energy reference is the equilibrium zero-charge profile in
    the initial cavity, at the same surface potential as the frozen state.
    Polarization uses this state's frozen composition and relaxed electronic
    field. The 'field' contribution already includes the vacuum subtraction.
    """
    _validate_volume_fractions(bulk_volume_fractions, solvents)
    reference_model = _validate_reference_model(reference_model)

    initial_image_charge = _make_image_charge(initial_ion, image_charge_factor)
    final_image_charge = _make_image_charge(final_ion, image_charge_factor)
    ions_reactant = [initial_ion, initial_image_charge]
    ions_product = [final_ion, final_image_charge]

    # Get solvent properties
    alpha, v, mu_bar = _make_solvent_arrays(solvents)
    bulk_volume_fractions = np.array(bulk_volume_fractions)
    v_tilde = np.sum(bulk_volume_fractions * v)
    surface_gamma = np.array([s.surface_gamma_kcal for s in solvents], dtype=float)
    surface_length_angstrom = _resolve_surface_length(solvents, surface_length)
    if surface_length_angstrom is None and np.any(surface_gamma != 0.0):
        raise ValueError(
            "Surface field requested via surface_gamma, but no surface_length was provided."
        )

    # Get ion properties
    q = np.array([ion.charge for ion in ions_reactant])

    # Scaling
    grid = geometry.construct_bispherical_grid(
        ions_reactant[0],
        ions_reactant[1],
        distance_to_electrode,
        sigma_points,
        tau_points,
    )
    a_tilde = grid["parameters"]["a_tilde"]
    a1 = grid["parameters"]["a1"]
    distance_to_electrode_nd = grid["parameters"]["distance_nd"]
    f = grid["parameters"]["f"]

    # Constants structure
    csts = _calculate_constants(alpha, v, mu_bar, f, a_tilde, v_tilde, temperature)
    csts["kcal_beta"] = float(constants.calculate_kcalbeta(temperature))
    csts["surface_gamma_kcal"] = surface_gamma
    csts["surface_length_angstrom"] = surface_length_angstrom

    # Build grid
    sigma = grid["sigma"]

    # Calculate displacement fields (Initial State / Reactant)
    D_x, D_z, _ = _calculate_displacement_fields(q, grid)
    D_initial = {
        "D_x": D_x,
        "D_z": D_z,
    }

    # Calculate displacement fields (Final State / Product)
    qf = [ion.charge for ion in ions_product]

    D_x_final, D_z_final, _ = _calculate_displacement_fields(qf, grid)
    D_final = {"D_x": D_x_final, "D_z": D_z_final}

    # 1. Solve Equilibrium (Reactant State) at every grid point at once
    # (arrays come back flattened)
    res_eq = _calculate_equilibrium_fields_array(
        csts, bulk_volume_fractions, D_initial, grid
    )
    shape = sigma.shape

    # Store Equilibrium Fields
    chi_or_eq = res_eq["chi_or"].reshape(shape)
    chi_el_eq = res_eq["chi_el"].reshape(shape)
    chi_or_par_eq = res_eq["chi_or_par"].reshape(shape)
    equilibrium_field_magnitude = res_eq["field_magnitude"].reshape(shape)
    eps_eq = 1.0 + chi_el_eq + chi_or_eq
    eps_op_eq = 1.0 + chi_el_eq

    field_dir_x, field_dir_z = _field_direction_array(D_x, D_z)
    eps_par_eq, eps_perp_eq, eps_xz_eq = _eps_tensor_xz_from_chi_array(
        D_x, D_z, chi_el_eq, chi_or_eq, chi_or_par_eq
    )

    # Store Volume Fractions
    local_volume_fractions_grid = {
        solvent.name: np.ascontiguousarray(
            res_eq["local_volume_fractions"][:, i_solvent]
        ).reshape(shape)
        for i_solvent, solvent in enumerate(solvents)
    }

    # 2. Solve Non-Equilibrium (Product State with Frozen Solvent)
    res_noneq = _calculate_nonequilibrium_fields_array(
        csts,
        D_initial,
        D_final,
        res_eq["chi_or"],
        res_eq["chi_el"],
        res_eq["field_magnitude"],
        res_eq["local_volume_fractions"],
        bulk_volume_fractions,
        grid,
    )

    # Store Non-Equilibrium Fields
    component_fields = {
        name: res_noneq["free_energy_components"][name].reshape(shape)
        for name in FREE_ENERGY_COMPONENTS
    }
    g_local = sum(component_fields.values())
    electronic_field_magnitude = res_noneq["electronic_field_magnitude"].reshape(shape)

    # Vacuum correction (using Product charge)
    vac_corr = _calculate_vacuum_correction(
        qf[0], qf[1], a1, distance_to_electrode_nd, reference_model=reference_model
    )
    vac_corr_dim = vac_corr * csts["g_vac_coeff"]

    kcal_beta = csts["kcal_beta"]
    integral_scale = grid["tau_gap"] * grid["sigma_gap"] / kcal_beta
    energy_contributions = {
        name: float(trapezoid(trapezoid(field, axis=0), axis=0) * integral_scale)
        for name, field in component_fields.items()
    }
    energy_contributions["field"] -= float(vac_corr_dim / kcal_beta)
    g_noneq = sum(energy_contributions.values())

    # Pack fields into dictionary
    fields = {
        "g_local": g_local,
        "equilibrium_field_magnitude": equilibrium_field_magnitude,
        "electronic_field_magnitude": electronic_field_magnitude,
        "p_or_eq": chi_or_eq * equilibrium_field_magnitude,
        "eps_eq": eps_eq,
        "eps_op_eq": eps_op_eq,
        "chi_or_eq": chi_or_eq,
        "chi_el_eq": chi_el_eq,
        "chi_or_par_eq": chi_or_par_eq,
        "eps_par_eq": eps_par_eq,
        "eps_perp_eq": eps_perp_eq,
        "eps_xz_eq": eps_xz_eq,
        "field_dir_x": field_dir_x,
        "field_dir_z": field_dir_z,
        **{f"g_{name}_local": field for name, field in component_fields.items()},
    }

    return SolvationResult(
        kind="nonequilibrium",
        energy_kcal_mol=float(g_noneq),
        grid=grid,
        fields=fields,
        volume_fractions=local_volume_fractions_grid,
        energy_contributions_kcal_mol=energy_contributions,
        metadata={
            "solvents": tuple(solvents),
            "initial_ion": initial_ion,
            "final_ion": final_ion,
            "bulk_volume_fractions": np.asarray(bulk_volume_fractions, dtype=float),
            "distance_to_electrode": float(distance_to_electrode),
            "temperature": float(temperature),
            "image_charge_factor": float(image_charge_factor),
            "surface_length": surface_length_angstrom,
            "reference_model": reference_model,
            "vacuum_reference_kcal_mol": float(vac_corr_dim / kcal_beta),
            "solvent_reference": "neutral_cavity_at_same_surface",
        },
    )


def calculate_reorganization_energy(
    solvents,
    ion_reactant,
    ion_product,
    bulk_volume_fractions,
    distance_to_electrode,
    sigma_points=100,
    tau_points=100,
    image_charge_factor: float = -1.0,
    temperature: float = DEFAULT_TEMP,
    verbose=True,
    surface_length=None,
    use_product_curve: bool = True,
    reference_model="finite_cavity",
    return_components: bool = False,
):
    """Calculate reorganization energy for charge transfer.

    Set use_product_curve=False to compute on the reactant curve.
    By default return (lambda, G_noneq, G_eq), in kcal/mol. With
    return_components=True, append a dictionary of component differences.
    On the product curve these are G_i(P|R) - G_i(P|P), with the product
    cavity used for both states. Composition and permanent orientations
    are frozen in P|R while electronic polarization relaxes. The common
    vacuum reference cancels in the field difference. These coupled
    contributions may have either sign, including polarization, even though
    each state's polarization energy is nonnegative.
    """
    _validate_volume_fractions(bulk_volume_fractions, solvents)

    curve_ion = ion_product if use_product_curve else ion_reactant
    frozen_charge = ion_reactant.charge if use_product_curve else ion_product.charge
    final_ion = ion_product if use_product_curve else ion_reactant
    eq_label = "G_P" if use_product_curve else "G_R"

    noneq_ion = components.Ion(
        charge=frozen_charge,
        radius=curve_ion.radius_angstroms,
        name="noneq_ion",
    )

    noneq_result = calculate_nonequilibrium_fields(
        solvents,
        noneq_ion,
        final_ion,
        bulk_volume_fractions,
        distance_to_electrode,
        sigma_points,
        tau_points,
        image_charge_factor,
        temperature=temperature,
        verbose=verbose,
        surface_length=surface_length,
        reference_model=reference_model,
    )
    g_noneq = noneq_result.energy_kcal_mol

    eq_result = calculate_equilibrium_fields(
        solvents,
        curve_ion,
        bulk_volume_fractions,
        distance_to_electrode,
        sigma_points,
        tau_points,
        image_charge_factor,
        temperature=temperature,
        verbose=verbose,
        surface_length=surface_length,
        reference_model=reference_model,
    )
    g_eq = eq_result.energy_kcal_mol

    lambda_reorg = g_noneq - g_eq
    if verbose:
        print(f"G_N = {g_noneq} kcal/mol")
        print(f"{eq_label} = {g_eq} kcal/mol")
        print(f"lambda = {lambda_reorg} kcal/mol")

    if return_components:
        contributions = {
            name: (
                noneq_result.energy_contributions_kcal_mol[name]
                - eq_result.energy_contributions_kcal_mol[name]
            )
            for name in FREE_ENERGY_COMPONENTS
        }
        return lambda_reorg, g_noneq, g_eq, contributions
    return lambda_reorg, g_noneq, g_eq


def calculate_g_curves(
    solvents,
    initial_ion,
    final_ion,
    bulk_volume_fractions,
    distance,
    num_points=10,
    zeta_range=(-0.5, 1.5),
    sigma_points=100,
    tau_points=100,
    image_charge_factor: float = -1.0,
    temperature: float = DEFAULT_TEMP,
    verbose=True,
    overpotential=0.0,
    surface_length=None,
    reference_model="finite_cavity",
):
    """Calculate free energy curves for reactant and product states along charge transfer reaction coordinate.

    The reaction coordinate (zeta) interpolates the ion charge from the initial
    (reactant) state to the final (product) state:

        q(zeta) = q_initial + (q_final - q_initial) × zeta

    Two free energy curves are calculated:
    - G_R(zeta): Free energy on the reactant surface (initial ion geometry)
    - G_P(zeta): Free energy on the product surface (final ion geometry)

    Parameters
    ----------
    solvents : list of Solvent
        Solvents in the mixture
    initial_ion : Ion
        Ion in the initial (reactant) state
    final_ion : Ion
        Ion in the final (product) state
    bulk_volume_fractions : array-like
        Volume fractions of solvents (must sum to 1)
    distance : float
        Distance from ion center to electrode surface (Angstroms)
    num_points : int, optional
        Number of points along reaction coordinate (default: 10)
    zeta_range : tuple, optional
        Range of reaction coordinate (default: (-0.5, 1.5))
    sigma_points : int, optional
        Grid points in sigma direction (default: 100)
    tau_points : int, optional
        Grid points in tau direction (default: 100)
    image_charge_factor : float, optional
        Effective image charge scaling in [-1, 1] (default: -1.0)
    verbose : bool, optional
        Show progress information (default: True)

    Returns
    -------
    zeta : ndarray
        Reaction coordinate values
    G_R : ndarray
        Free energy on reactant surface (kcal/mol)
    G_P : ndarray
        Free energy on product surface (kcal/mol)

    Notes
    -----
    At zeta = 0, the system is in the reactant (initial) state.
    At zeta = 1, the system is in the product (final) state.

    G_R(zeta) is computed by equilibrating the solvent to the intermediate charge q(zeta)
    while maintaining the initial ion geometry, then evaluating the free energy with
    the actual initial charges.

    G_P(zeta) is computed by equilibrating the solvent to the intermediate charge q(zeta)
    while maintaining the final ion geometry, then evaluating the free energy with
    the actual final charges.

    """
    _validate_volume_fractions(bulk_volume_fractions, solvents)

    # Calculate reference free energies (Equilibrium)
    g_reactant_ref = calculate_equilibrium_fields(
        solvents,
        initial_ion,
        bulk_volume_fractions,
        distance,
        sigma_points,
        tau_points,
        image_charge_factor,
        temperature=temperature,
        verbose=False,
        surface_length=surface_length,
        reference_model=reference_model,
    ).energy_kcal_mol

    g_product_ref = calculate_equilibrium_fields(
        solvents,
        final_ion,
        bulk_volume_fractions,
        distance,
        sigma_points,
        tau_points,
        image_charge_factor,
        temperature=temperature,
        verbose=False,
        surface_length=surface_length,
        reference_model=reference_model,
    ).energy_kcal_mol

    # Initialize reaction coordinate and free energy arrays
    zeta_vals = np.linspace(zeta_range[0], zeta_range[1], num_points, endpoint=True)
    g_reactant = np.zeros(num_points)
    g_product = np.zeros(num_points)

    for i, zeta in enumerate(tqdm(zeta_vals, desc="Calculating", disable=not verbose)):
        # Interpolate charge along reaction coordinate
        intermediate_charge = (
            initial_ion.charge + (final_ion.charge - initial_ion.charge) * zeta
        )

        # Create intermediate ion with reactant geometry
        intermediate_ion_R = components.Ion(
            charge=intermediate_charge, radius=initial_ion.radius_angstroms
        )

        # Create intermediate ion with product geometry
        intermediate_ion_P = components.Ion(
            charge=intermediate_charge, radius=final_ion.radius_angstroms
        )

        # G_R: Reactant surface (initial geometry, equilibrated to intermediate charge)
        g_reactant_value = calculate_nonequilibrium_fields(
            solvents,
            intermediate_ion_R,
            initial_ion,
            bulk_volume_fractions,
            distance,
            sigma_points,
            tau_points,
            image_charge_factor,
            temperature=temperature,
            verbose=False,
            surface_length=surface_length,
            reference_model=reference_model,
        ).energy_kcal_mol
        g_reactant[i] = g_reactant_value - g_reactant_ref

        # G_P: Product surface (final geometry, equilibrated to intermediate charge)
        g_product_value = calculate_nonequilibrium_fields(
            solvents,
            intermediate_ion_P,
            final_ion,
            bulk_volume_fractions,
            distance,
            sigma_points,
            tau_points,
            image_charge_factor,
            temperature=temperature,
            verbose=False,
            surface_length=surface_length,
            reference_model=reference_model,
        ).energy_kcal_mol
        g_product[i] = g_product_value - g_product_ref

    # The equilibrium references already fix the zeros at zeta=0 and zeta=1.
    # Subtracting sampled minima would make energies depend on plotting points.
    g_product += overpotential

    if verbose:
        print("\nFree energy curve calculation complete")
        idx_0 = np.argmin(np.abs(zeta_vals))
        idx_1 = np.argmin(np.abs(zeta_vals - 1.0))
        print(f"G_R(zeta=0) = {g_reactant[idx_0]:.2f} kcal/mol (should be ~0)")
        print(f"G_P(zeta=1) = {g_product[idx_1]:.2f} kcal/mol")

        # Find crossing point if curves cross
        for i in range(len(zeta_vals) - 1):
            if (g_reactant[i] - g_product[i]) * (
                g_reactant[i + 1] - g_product[i + 1]
            ) < 0:
                # Linear interpolation to find crossing
                zeta_cross = zeta_vals[i] + (zeta_vals[i + 1] - zeta_vals[i]) * (
                    g_product[i] - g_reactant[i]
                ) / (
                    (g_reactant[i + 1] - g_product[i + 1])
                    - (g_reactant[i] - g_product[i])
                )
                g_cross = g_reactant[i] + (g_reactant[i + 1] - g_reactant[i]) * (
                    zeta_cross - zeta_vals[i]
                ) / (zeta_vals[i + 1] - zeta_vals[i])
                print(
                    f"Curves cross at zeta ≈ {zeta_cross:.3f}, G ≈ {g_cross:.2f} kcal/mol"
                )
                break

    return zeta_vals, g_reactant, g_product
