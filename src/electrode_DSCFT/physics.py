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

# e**2 / (4*pi*epsilon_0 * 1 Angstrom) in kcal/mol
_COULOMB_ENERGY_KCAL_ANGSTROM = (
    E**2
    / (4 * np.pi * EPSILON_0 * constants.ANGSTROM_TO_M)
    * constants.calculate_beta()
    / constants.calculate_kcalbeta()
)

# Local physics. The displacement field is prescribed, so every grid point is
# independent and all of them are solved together. Shapes: N flattened grid
# points, S solvents.

_FIELD_BISECTION_STEPS = 60


def log_sinhc(x):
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
    out[mid] = np.log(np.sinh(xm) / xm)
    return out


def _clip_and_normalize_volume_fractions(volume_fractions):
    """Normalize roundoff while preserving absent species and pure solvents."""
    volume_fractions = np.clip(np.asarray(volume_fractions, dtype=float), 0.0, 1.0)
    return volume_fractions / volume_fractions.sum()


def _surface_beta_u_array(csts, grid):
    """Return per-solvent beta*U(z), shape (N, S), or None if the surface field is off."""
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
    """Solve incompressibility, sum_i phi_i = 1, at N independent points.

    The local volume fraction of solvent i is phi_i = exp(b_i - u * v_i), with
    v_i its scaled molecular volume and
        b_i = log(phi_bulk_i)
            + log(sinh(mu_i * field_magnitude) / (mu_i * field_magnitude))
            + alpha_vol_i * field_magnitude**2
            - beta_u_i.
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

    chi_el = sum_i alpha_ratio_i * phi_i is the electronic susceptibility.
    The orientational polarization of Langevin dipoles in a scaled field E is
        P(E) = sum_i mu_ratio_pref_i * phi_i * L(x_i),  x_i = mu_ratio_i * E,
        L(x) = coth(x) - 1/x.
    chi_perp = P/E is the scalar chi_or of the constitutive relation and
    chi_par = dP/dE is the response along the field. A series replaces L for
    x < small_x, and 1/sinh(x)**2 is dropped for x > 20, where it is below
    roundoff. local_volume_fractions has shape (N, S).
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
    """Return the static permittivity components (eps_xx, eps_zz, eps_xz).

    The orientational susceptibility is axisymmetric about the local field
    direction n = D/|D|:
        chi_or,ij = chi_perp (δ_ij - n_i n_j) + chi_par n_i n_j
        eps_ij = δ_ij + chi_el δ_ij + chi_or,ij
    in the electrode basis (x parallel, z normal).
    """
    nx, nz = _field_direction_array(D_x, D_z, eps=eps)
    base = 1.0 + chi_el + chi_or_perp
    delta = chi_or_par - chi_or_perp
    return base + delta * (nx * nx), base + delta * (nz * nz), delta * (nx * nz)


def _solvent_reference_volume_fractions_array(
    csts, bulk_volume_fractions, beta_u_surface, n_points
):
    """Return the neutral-cavity solvent profile at the same surface potential.

    The result has shape (N, S). Without surface affinity it is the bulk.
    """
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
    """Return local excess energies relative to the same neutral cavity.

    Subtract the wall-equilibrated solvent background before applying the
    metric and integrating. The field density is the screened field energy;
    its analytic vacuum reference is subtracted only after integration.
    Without surface affinity the solvent reference is the bulk composition.
    Each term has shape (N,).
    """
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
    """Solve the local field and composition self-consistently at every point.

    Bisect field_magnitude / |D| at every point at once. For each trial
    field, equilibrate the composition before evaluating the constitutive
    relation D = (1 + chi_el + chi_or) * field_magnitude. A single
    alternating update can leave large residuals in preferentially solvated
    mixtures. Return flattened arrays: the susceptibilities chi_or, chi_el
    and chi_or_par, the pressure u, field_magnitude, local_volume_fractions
    (N, S) and the free_energy_components.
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
    """Return the electronic field and local energies of a frozen solvent.

    The composition and orientational polarization are those of the
    equilibrium state at D_initial, given by chi_or, chi_el,
    orientational_field_magnitude and local_volume_fractions. Only the
    electronic polarization responds to D_final.
    """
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


def _make_image_charge(ion, image_charge_factor: float) -> components.Ion:
    image_factor = _validate_image_charge_factor(image_charge_factor)
    return components.Ion(
        charge=(image_factor * ion.charge),
        radius=ion.radius_angstroms,
        name=(f"mirror_{ion.name}" if abs(image_factor) > 0.0 else None),
    )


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
    return D_x, D_z


def _calculate_constants(alpha, v, mu_bar, f, a_tilde, v_tilde, temperature: float):
    beta = constants.calculate_beta(temperature)
    csts = {
        "alpha_ratio": alpha / (v * EPSILON_0),
        "mu_ratio": (beta * E * mu_bar) / (4 * np.pi * EPSILON_0 * a_tilde**2),
        "mu_ratio_pref": ((4 * np.pi * a_tilde**2) * mu_bar) / (E * v),
        "g_coeff": (beta * E**2 * f**3) / (8 * np.pi * EPSILON_0 * a_tilde),
        "scale_v": v / v_tilde,
        "alpha_vol": alpha
        * (beta * E**2)
        / (32 * (np.pi**2) * (EPSILON_0**2) * (a_tilde**4)),
        "scale_a3": (f * a_tilde) ** 3 / v,
    }
    return csts


def bulk_dielectric_constants(
    solvents, bulk_volume_fractions, temperature: float = DEFAULT_TEMP
):
    """Return (eps_inf, eps_s) of the bulk mixture in the zero-field limit.

    eps_inf = 1 + chi_el with chi_el = sum_s phi_s alpha_s / (eps_0 v_s), and
    eps_s = eps_inf + chi_or with the Langevin (Debye) susceptibility
    chi_or = sum_s phi_s beta mu_s**2 / (3 eps_0 v_s).
    """
    alpha, v, mu_bar = _make_solvent_arrays(solvents)
    bulk = np.asarray(bulk_volume_fractions, dtype=float)
    beta = constants.calculate_beta(temperature)
    chi_el = np.sum(bulk * alpha / (EPSILON_0 * v))
    chi_or = np.sum(bulk * beta * mu_bar**2 / (3 * EPSILON_0 * v))
    return float(1.0 + chi_el), float(1.0 + chi_el + chi_or)


def vacuum_reference_energy(
    charge, radius, distance, image_charge_factor: float = -1.0
):
    """Return the vacuum reference G_ref in kcal/mol.

    G_ref is the field energy of the ion and its image in vacuum over the
    solvent region,
        G_ref = q**2 / (8 pi eps_0)
                * [1/a + kappa/(2d) - 1/(4d) + kappa**2 * (1/(4d) - C)],
        C = [4ad / (4d**2 - a**2) - log((2d + a) / (2d - a))] / (8d),
    for a charge q in units of e, a cavity radius a and an ion-electrode
    distance d in Angstrom, and kappa = image_charge_factor. The terms are
    the Born self-energy, the ion-image interaction, the ion's field removed
    from the electrode half-space, and the image's field with its
    finite-cavity correction C.
    """
    a, d, kappa = radius, distance, image_charge_factor
    finite_cavity = (
        4 * a * d / (4 * d**2 - a**2) - np.log((2 * d + a) / (2 * d - a))
    ) / (8 * d)
    geometry_factor = (
        1 / a + kappa / (2 * d) - 1 / (4 * d) + kappa**2 * (1 / (4 * d) - finite_cavity)
    )
    return 0.5 * _COULOMB_ENERGY_KCAL_ANGSTROM * charge**2 * geometry_factor


def linear_response_lambda(
    delta_q, radius, distance, image_charge_factor, eps_inf, eps_s
):
    """Return the reorganization energy of a uniform linear dielectric in kcal/mol.

    lambda_lin = G_ref(delta_q) * (1/eps_inf - 1/eps_s), where G_ref is the
    vacuum reference of the transferred charge delta_q. For a grounded metal
    far from the ion this is Marcus's (1/a - 1/(2d)) expression.
    """
    reference = vacuum_reference_energy(delta_q, radius, distance, image_charge_factor)
    return reference * (1.0 / eps_inf - 1.0 / eps_s)


def _make_cavity_setup(
    solvents,
    ion,
    bulk_volume_fractions,
    distance_to_electrode,
    sigma_points,
    tau_points,
    image_charge_factor,
    temperature,
    surface_length,
):
    """Validate the inputs and build the grid and constants of one cavity.

    Only the radius of ion matters here, not its charge, so one setup serves
    every charge state in that cavity.
    """
    _validate_volume_fractions(bulk_volume_fractions, solvents)

    image_charge = _make_image_charge(ion, image_charge_factor)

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

    # Scaling
    grid = geometry.construct_bispherical_grid(
        ion, image_charge, distance_to_electrode, sigma_points, tau_points
    )
    a_tilde = grid["parameters"]["a_tilde"]
    f = grid["parameters"]["f"]

    # Constants structure
    csts = _calculate_constants(alpha, v, mu_bar, f, a_tilde, v_tilde, temperature)
    csts["kcal_beta"] = float(constants.calculate_kcalbeta(temperature))
    csts["surface_gamma_kcal"] = surface_gamma
    csts["surface_length_angstrom"] = surface_length_angstrom

    return {
        "solvents": solvents,
        "bulk_volume_fractions": bulk_volume_fractions,
        "distance_to_electrode": distance_to_electrode,
        "image_charge_factor": image_charge_factor,
        "temperature": temperature,
        "grid": grid,
        "csts": csts,
    }


def _calculate_fields(setup, kind, ion, final_ion=None):
    """Calculate the fields and excess solvation energy of one solvent state.

    The solvent equilibrates to the charge of ion, whose radius must be the
    one setup was built for. For kind 'nonequilibrium' the composition and
    orientational polarization then stay frozen while the charge becomes
    that of final_ion, and only the electronic polarization responds.
    States calculated from one setup share its grid arrays.
    """
    solvents = setup["solvents"]
    bulk_volume_fractions = setup["bulk_volume_fractions"]
    distance_to_electrode = setup["distance_to_electrode"]
    image_charge_factor = setup["image_charge_factor"]
    csts = setup["csts"]

    image_charge = _make_image_charge(ion, image_charge_factor)
    # The setup's grid may have been built for another charge in this cavity.
    grid = {
        **setup["grid"],
        "ion1_charge": ion.charge,
        "ion2_charge": image_charge.charge,
    }
    shape = grid["sigma"].shape

    # Calculate displacement fields
    D_x, D_z = _calculate_displacement_fields([ion.charge, image_charge.charge], grid)
    D_initial = {
        "D_x": D_x,
        "D_z": D_z,
    }

    # Solve every grid point at once (arrays come back flattened)
    res = _calculate_equilibrium_fields_array(
        csts, bulk_volume_fractions, D_initial, grid
    )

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

    # Store volume fractions
    local_volume_fractions_grid = {
        solvent.name: np.ascontiguousarray(
            res["local_volume_fractions"][:, i_solvent]
        ).reshape(shape)
        for i_solvent, solvent in enumerate(solvents)
    }

    if kind == "equilibrium":
        free_energy_components = res["free_energy_components"]
        frozen_fields = {}
        charged_ion = ion
        ions = {"ion": ion}
    else:
        # Change the charge to final_ion's with the solvent frozen as solved above
        final_image_charge = _make_image_charge(final_ion, image_charge_factor)
        D_x_final, D_z_final = _calculate_displacement_fields(
            [final_ion.charge, final_image_charge.charge], grid
        )
        res_noneq = _calculate_nonequilibrium_fields_array(
            csts,
            D_initial,
            {"D_x": D_x_final, "D_z": D_z_final},
            res["chi_or"],
            res["chi_el"],
            res["field_magnitude"],
            res["local_volume_fractions"],
            bulk_volume_fractions,
            grid,
        )
        free_energy_components = res_noneq["free_energy_components"]
        frozen_fields = {
            "electronic_field_magnitude": res_noneq[
                "electronic_field_magnitude"
            ].reshape(shape)
        }
        charged_ion = final_ion
        ions = {"initial_ion": ion, "final_ion": final_ion}

    component_fields = {
        name: free_energy_components[name].reshape(shape)
        for name in FREE_ENERGY_COMPONENTS
    }
    g_local = sum(component_fields.values())

    # The vacuum reference uses the charge present in this state, in the
    # cavity of the ion the solvent equilibrated to.
    vacuum_reference = float(
        vacuum_reference_energy(
            charged_ion.charge,
            ion.radius_angstroms,
            distance_to_electrode,
            image_charge_factor,
        )
    )

    # Calculate solvation free energy
    integral_scale = grid["tau_gap"] * grid["sigma_gap"] / csts["kcal_beta"]
    energy_contributions = {
        name: float(trapezoid(trapezoid(field, axis=0), axis=0) * integral_scale)
        for name, field in component_fields.items()
    }
    energy_contributions["field"] -= vacuum_reference
    energy = sum(energy_contributions.values())

    fields = {
        "g_local": g_local,
        "equilibrium_field_magnitude": equilibrium_field_magnitude,
        **frozen_fields,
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
        kind=kind,
        energy_kcal_mol=float(energy),
        grid=grid,
        fields=fields,
        volume_fractions=local_volume_fractions_grid,
        energy_contributions_kcal_mol=energy_contributions,
        metadata={
            "solvents": tuple(solvents),
            **ions,
            "bulk_volume_fractions": np.array(bulk_volume_fractions, dtype=float),
            "distance_to_electrode": float(distance_to_electrode),
            "temperature": float(setup["temperature"]),
            "image_charge_factor": float(image_charge_factor),
            "surface_length": csts["surface_length_angstrom"],
            "vacuum_reference_kcal_mol": vacuum_reference,
            "solvent_reference": "neutral_cavity_at_same_surface",
        },
    )


def calculate_equilibrium_fields(
    solvents,
    ion,
    bulk_volume_fractions,
    distance_to_electrode,
    sigma_points=100,
    tau_points=100,
    image_charge_factor: float = -1.0,
    temperature: float = DEFAULT_TEMP,
    surface_length=None,
):
    """Calculate equilibrium fields and excess solvation energy.

    Energy components subtract the solvent at zero ion charge in the same
    cavity and surface potential. The 'field' contribution includes the
    subtraction of vacuum_reference_energy. All contributions add directly
    to the total; the vacuum reference is recorded in metadata.
    """
    setup = _make_cavity_setup(
        solvents,
        ion,
        bulk_volume_fractions,
        distance_to_electrode,
        sigma_points,
        tau_points,
        image_charge_factor,
        temperature,
        surface_length,
    )
    return _calculate_fields(setup, "equilibrium", ion)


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
    surface_length=None,
):
    """Calculate frozen-solvent fields and excess solvation energy.

    The solvent energy reference is the equilibrium zero-charge profile in
    the initial cavity, at the same surface potential as the frozen state.
    Polarization uses this state's frozen composition and relaxed electronic
    field. The 'field' contribution already includes the vacuum subtraction.
    """
    setup = _make_cavity_setup(
        solvents,
        initial_ion,
        bulk_volume_fractions,
        distance_to_electrode,
        sigma_points,
        tau_points,
        image_charge_factor,
        temperature,
        surface_length,
    )
    return _calculate_fields(setup, "nonequilibrium", initial_ion, final_ion)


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

    # Both states sit in the cavity of curve_ion, so they share one setup.
    setup = _make_cavity_setup(
        solvents,
        noneq_ion,
        bulk_volume_fractions,
        distance_to_electrode,
        sigma_points,
        tau_points,
        image_charge_factor,
        temperature,
        surface_length,
    )

    noneq_result = _calculate_fields(setup, "nonequilibrium", noneq_ion, final_ion)
    g_noneq = noneq_result.energy_kcal_mol

    eq_result = _calculate_fields(setup, "equilibrium", curve_ion)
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

    # Each surface keeps its cavity at every charge, so build its grid and
    # constants once instead of at every point of the reaction coordinate.
    setup_R, setup_P = (
        _make_cavity_setup(
            solvents,
            ion,
            bulk_volume_fractions,
            distance,
            sigma_points,
            tau_points,
            image_charge_factor,
            temperature,
            surface_length,
        )
        for ion in (initial_ion, final_ion)
    )

    # Calculate reference free energies (Equilibrium)
    g_reactant_ref = _calculate_fields(
        setup_R, "equilibrium", initial_ion
    ).energy_kcal_mol

    g_product_ref = _calculate_fields(setup_P, "equilibrium", final_ion).energy_kcal_mol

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
        g_reactant_value = _calculate_fields(
            setup_R, "nonequilibrium", intermediate_ion_R, initial_ion
        ).energy_kcal_mol
        g_reactant[i] = g_reactant_value - g_reactant_ref

        # G_P: Product surface (final geometry, equilibrated to intermediate charge)
        g_product_value = _calculate_fields(
            setup_P, "nonequilibrium", intermediate_ion_P, final_ion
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
