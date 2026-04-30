"""Physics utilities for electrode-DSCFT calculations."""

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import brentq
from tqdm import tqdm

from electrode_DSCFT import components, constants, geometry
from electrode_DSCFT.results import SolvationResult

EPSILON_0 = constants.EPSILON_0
E = constants.E
DEFAULT_TEMP = constants.DEFAULT_TEMP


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
    xm = x[mid]
    out[mid] = np.log(np.sinh(xm) / np.maximum(np.abs(xm), eps))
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


def _normalize_bulk_volume_fractions(bulk_volume_fractions):
    """Normalize bulk volume fractions or return a uniform fallback if sum <= 0."""
    bulk_volume_fractions = np.asarray(bulk_volume_fractions, dtype=float)
    if bulk_volume_fractions.sum() <= 0:
        return np.ones_like(bulk_volume_fractions) / max(1, len(bulk_volume_fractions))
    return bulk_volume_fractions / bulk_volume_fractions.sum()


def _clip_and_normalize_volume_fractions(
    volume_fractions, min_value: float = 1e-15, max_value: float = 1 - 1e-15
):
    """Clip volume fractions into (0,1) and renormalize to sum to 1."""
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


def _log_num_terms_equil(
    csts, bulk_volume_fractions, delta_phi, u, beta_u=None, eps: float = 1e-12
):
    """Build per-solvent log numerators (equilibrium path).

    L_i(u) = log(phi_i)
           + log( sinh(mu_i * delta_phi) / (mu_i * delta_phi) )
           - u * scale_v_i
           + alpha_vol_i * (delta_phi^2)
    """
    bulk_volume_fractions_array = np.asarray(bulk_volume_fractions, dtype=float)

    # log(phi); if phi=0, make it -inf so the solvent drops out cleanly
    log_phi = np.full_like(bulk_volume_fractions_array, -np.inf, dtype=float)
    with np.errstate(divide="ignore"):
        mask = bulk_volume_fractions_array > 0.0
        log_phi[mask] = np.log(bulk_volume_fractions_array[mask])

    delta_phi_scaled = np.asarray(csts["mu_ratio"], dtype=float) * delta_phi
    alpha_term = np.asarray(csts["alpha_vol"], dtype=float) * (delta_phi**2)
    volume_scale_term = float(u) * np.asarray(csts["scale_v"], dtype=float)

    log_terms = (
        log_phi + log_sinhc(delta_phi_scaled, eps=eps) - volume_scale_term + alpha_term
    )
    if beta_u is not None:
        log_terms = log_terms - beta_u
    return log_terms


def volume_fraction_constraint(u, csts, bulk_volume_fractions, delta_phi, beta_u=None):
    """Root function in u for the constraint sum_i v_i(u) = 1.

    We solve: logsumexp(L(u)) = 0, where L(u) are the per-solvent log numerators.
    """
    log_terms = _log_num_terms_equil(
        csts, bulk_volume_fractions, delta_phi, u, beta_u=beta_u
    )
    return logsumexp(log_terms)  # target is 0 (since log(1) = 0)


def calculate_volume_fractions_from_u(
    u, csts, bulk_volume_fractions, delta_phi, beta_u=None
):
    """Given u, return solvent volume fractions v(u) (sum to 1, each in (0,1))."""
    log_terms = _log_num_terms_equil(
        csts, bulk_volume_fractions, delta_phi, u, beta_u=beta_u
    )
    local_volume_fractions, _ = exp_from_logs(log_terms)
    return _clip_and_normalize_volume_fractions(local_volume_fractions)


def solve_u_equil(
    csts,
    bulk_volume_fractions,
    delta_phi,
    beta_u=None,
    u_left: float = -80.0,
    u_right: float = 80.0,
):
    """Robustly solve for u such that sum_i v_i(u) = 1 via logsumexp(L(u)) = 0.

    If a valid sign-changing bracket cannot be found, we:
      - scan the interval for any sign change and use it if found;
      - otherwise pick u* that minimizes |g(u)| and return v(u*), which is still
        perfectly normalized (v is built from exp(L - logsumexp(L))).
    Returns (u_star, v(u_star)) and NEVER raises on bracketing failure.
    """
    from scipy.optimize import brentq

    def g(u):
        # target: g(u) = logsumexp(L(u)) = 0  (i.e., sum of numerators == 1)
        return volume_fraction_constraint(
            u, csts, bulk_volume_fractions, delta_phi, beta_u=beta_u
        )

    # 1) Try to bracket by expansion
    try:
        g_left, g_right = g(u_left), g(u_right)
    except Exception:
        g_left, g_right = np.nan, np.nan

    # expand bracket a few times if needed
    expand_steps = 0
    while (
        not np.isfinite(g_left) or not np.isfinite(g_right) or g_left * g_right > 0
    ) and expand_steps < 8:
        # widen the window
        u_left *= 1.7
        u_right *= 1.7
        try:
            g_left, g_right = g(u_left), g(u_right)
        except Exception:
            g_left, g_right = np.nan, np.nan
        expand_steps += 1

    # 2) If we have a clean sign change, use brentq
    if np.isfinite(g_left) and np.isfinite(g_right) and g_left * g_right < 0:
        try:
            u_star = brentq(g, u_left, u_right, xtol=1e-12, rtol=1e-10, maxiter=200)
            local_volume_fractions = calculate_volume_fractions_from_u(
                u_star, csts, bulk_volume_fractions, delta_phi, beta_u=beta_u
            )
            return float(u_star), local_volume_fractions
        except Exception:
            pass  # fall through to scan/minimizer fallback

    # 3) Coarse scan to hunt for a sub-interval with a sign change
    try:
        u_grid = np.linspace(u_left, u_right, 201)
        g_values = []
        for u in u_grid:
            try:
                g_values.append(g(u))
            except Exception:
                g_values.append(np.nan)
        g_values = np.asarray(g_values, dtype=float)

        # look for any adjacent sign change
        valid = np.isfinite(g_values)
        for i in range(len(u_grid) - 1):
            if valid[i] and valid[i + 1] and g_values[i] * g_values[i + 1] < 0:
                a, b = float(u_grid[i]), float(u_grid[i + 1])
                try:
                    u_star = brentq(g, a, b, xtol=1e-12, rtol=1e-10, maxiter=200)
                    local_volume_fractions = calculate_volume_fractions_from_u(
                        u_star, csts, bulk_volume_fractions, delta_phi, beta_u=beta_u
                    )
                    return float(u_star), local_volume_fractions
                except Exception:
                    # keep searching
                    pass
        # If no sign change anywhere, pick the u with smallest |g(u)|
        if np.any(valid):
            idx = np.argmin(np.abs(g_values[valid]))
            u_star = float(u_grid[valid][idx])
            local_volume_fractions = calculate_volume_fractions_from_u(
                u_star, csts, bulk_volume_fractions, delta_phi, beta_u=beta_u
            )
            return u_star, local_volume_fractions
    except Exception:
        pass

    # 4) Last resort: use u = 0.0 (or the narrower endpoint with smaller |g|)
    try:
        candidates = [0.0, u_left, u_right]
        scores = []
        for u in candidates:
            try:
                scores.append(abs(g(u)))
            except Exception:
                scores.append(np.inf)
        u_star = float(candidates[int(np.argmin(scores))])
    except Exception:
        u_star = 0.0

    # This v is still normalized by construction; physics may be slightly off at this point but will not crash.
    local_volume_fractions = calculate_volume_fractions_from_u(
        u_star, csts, bulk_volume_fractions, delta_phi, beta_u=beta_u
    )
    return float(u_star), local_volume_fractions


def _log_num_terms_noneq(
    csts,
    bulk_volume_fractions,
    delta_phi_orient,
    delta_phi_elec,
    u_or_us,
    beta_u=None,
    eps: float = 1e-12,
):
    """Non-equilibrium log numerators (separate orientational/electronic fields).

    L_i = log(phi_i)
        + log( sinh(mu_i * delta_phi_orient) / (mu_i * delta_phi_orient) )
        - u*scale_v_i  (or -us_i if you pass per-solvent 'us')
        + alpha_vol_i * (delta_phi_elec^2)
    """
    bulk_volume_fractions_array = np.asarray(bulk_volume_fractions, dtype=float)

    log_phi = np.full_like(bulk_volume_fractions_array, -np.inf, dtype=float)
    with np.errstate(divide="ignore"):
        mask = bulk_volume_fractions_array > 0.0
        log_phi[mask] = np.log(bulk_volume_fractions_array[mask])

    delta_phi_scaled = np.asarray(csts["mu_ratio"], dtype=float) * delta_phi_orient
    alpha_term = np.asarray(csts["alpha_vol"], dtype=float) * (delta_phi_elec**2)

    if np.isscalar(u_or_us):
        volume_scale_term = float(u_or_us) * np.asarray(csts["scale_v"], dtype=float)
    else:
        volume_scale_term = np.asarray(u_or_us, dtype=float)

    log_terms = (
        log_phi + log_sinhc(delta_phi_scaled, eps=eps) - volume_scale_term + alpha_term
    )
    if beta_u is not None:
        log_terms = log_terms - beta_u
    return log_terms


def calculate_volume_fractions_from_u_non_eq(
    u_or_us, csts, bulk_volume_fractions, delta_phi_orient, delta_phi_elec, beta_u=None
):
    """Non-equilibrium volume fractions.

    Using the same (log-domain) structure as equilibrium, just with separate delta_phi_orient and delta_phi_elec in the appropriate places.
    """
    log_terms = _log_num_terms_noneq(
        csts,
        bulk_volume_fractions,
        delta_phi_orient,
        delta_phi_elec,
        u_or_us,
        beta_u=beta_u,
    )
    local_volume_fractions, _ = exp_from_logs(log_terms)
    return _clip_and_normalize_volume_fractions(local_volume_fractions)


def solve_dp(
    csts, D_field, ind, local_volume_fractions, delta_phi_guess, eps: float = 1e-12
):
    """Solve h(dp) = dp - rhs(dp) = 0 with a robust bracket (brentq).

    rhs(dp) = ||D|| / (1 + chi_el(v) + chi_or(v, dp))
    """
    D_x = float(D_field["D_x"].flat[ind])
    D_z = float(D_field["D_z"].flat[ind])
    D_mag = np.hypot(D_x, D_z)
    if D_mag < eps:
        return 0.0

    alpha_ratio = np.asarray(csts["alpha_ratio"], dtype=float)
    mu_ratio = np.asarray(csts["mu_ratio"], dtype=float)
    mu_ratio_pref = np.asarray(csts["mu_ratio_pref"], dtype=float)
    local_volume_fractions = np.asarray(local_volume_fractions, dtype=float)

    def rhs(dp):
        dp = max(float(dp), eps)
        chi_el = float(np.sum(alpha_ratio * local_volume_fractions))

        chi_or = 0.0
        delta_phi_scaled = mu_ratio * dp
        for i in range(len(local_volume_fractions)):
            x = max(delta_phi_scaled[i], eps)
            if x < 1e-4:
                term = x / 3.0  # series: 1/tanh(x) - 1/x ≈ x/3
            else:
                term = 1.0 / np.tanh(x) - 1.0 / x
            chi_or += mu_ratio_pref[i] * (1.0 / dp) * term * local_volume_fractions[i]

        screening = 1.0 / (1.0 + chi_el + chi_or)
        return D_mag * screening

    def h(dp):
        return dp - rhs(dp)

    # Natural bracket: rhs(dp) ∈ (0, D_mag], so h(0) ≤ 0 and h(D_mag) ≥ 0
    delta_phi_left = 0.0
    delta_phi_right = (
        max(D_mag, float(delta_phi_guess) if np.isfinite(delta_phi_guess) else 0.0)
        + 10.0
    )
    return float(
        brentq(h, delta_phi_left, delta_phi_right, xtol=1e-12, rtol=1e-10, maxiter=200)
    )


def calculate_electronic_susceptibility(csts, local_volume_fractions):
    """Electronic susceptibility: sum_i alpha_ratio_i * v_i (vectorized)."""
    alpha_ratio = np.asarray(csts["alpha_ratio"], dtype=float)
    local_volume_fractions = np.asarray(local_volume_fractions, dtype=float)
    return float(np.dot(alpha_ratio, local_volume_fractions))


def calculate_orientational_susceptibility(
    csts, local_volume_fractions, delta_phi, eps: float = 1e-12
):
    """Orientational susceptibility (vectorized, stable small/large-x branches)."""
    local_volume_fractions = np.asarray(local_volume_fractions, dtype=float)
    mu_ratio = np.asarray(csts["mu_ratio"], dtype=float)
    mu_ratio_pref = np.asarray(csts["mu_ratio_pref"], dtype=float)

    dp = float(max(delta_phi, eps))
    x = np.clip(mu_ratio * dp, eps, None)

    term = np.empty_like(x)
    small = x < 1e-4
    term[small] = x[small] / 3.0
    term[~small] = 1.0 / np.tanh(x[~small]) - 1.0 / x[~small]

    chi_or = np.sum(mu_ratio_pref * (1.0 / dp) * term * local_volume_fractions)
    return float(chi_or)


def calculate_orientational_susceptibility_components(
    csts,
    local_volume_fractions,
    delta_phi,
    eps: float = 1e-12,
    small_x: float = 1e-4,
):
    """Return (chi_perp, chi_par) for the orientational response of Langevin dipoles.

    Your existing scalar chi_or corresponds to chi_perp = P/dp where
        P(dp) = Σ_i [ mu_ratio_pref_i * v_i * L(x_i) ] with x_i = mu_ratio_i * dp
        L(x) = coth(x) - 1/x.

    The longitudinal component is
        chi_par = dP/ddp.
    """
    local_volume_fractions = np.asarray(local_volume_fractions, dtype=float)
    mu_ratio = np.asarray(csts["mu_ratio"], dtype=float)
    mu_ratio_pref = np.asarray(csts["mu_ratio_pref"], dtype=float)

    dp = float(max(delta_phi, eps))
    x = np.clip(mu_ratio * dp, eps, None)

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


def _screened_delta_phi(csts, D_field, ind, local_volume_fractions, delta_phi_guess):
    screen = 1 / (
        1
        + calculate_electronic_susceptibility(csts, local_volume_fractions)
        + calculate_orientational_susceptibility(
            csts, local_volume_fractions, delta_phi_guess
        )
    )
    dpx = D_field["D_x"].flat[ind] * screen
    dpz = D_field["D_z"].flat[ind] * screen
    return np.sqrt(dpx**2 + dpz**2)


def del_phi_diff_pair(csts, D_field, ind, local_volume_fractions, delta_phi_guess):
    """Calculate displacement field difference for pair."""
    delta_phi_final = _screened_delta_phi(
        csts, D_field, ind, local_volume_fractions, delta_phi_guess
    )
    delta_phi_error = abs(delta_phi_final - delta_phi_guess)
    return delta_phi_error


def dp_DP(csts, D_field, ind, local_volume_fractions, delta_phi_guess):
    """Calculate displacement field derivative."""
    delta_phi_final = _screened_delta_phi(
        csts, D_field, ind, local_volume_fractions, delta_phi_guess
    )
    delta_phi_error = delta_phi_final - delta_phi_guess
    return delta_phi_error


def dp_eq_mix(csts, D_field, ind, local_volume_fractions, delta_phi_guess):
    """Calculate equilibrium displacement field."""
    delta_phi_eq = _screened_delta_phi(
        csts, D_field, ind, local_volume_fractions, delta_phi_guess
    )
    return delta_phi_eq


def calculate_equilibrium_fields_at_point(
    csts,
    bulk_volume_fractions,
    D_field,
    ind,
    u_guess,
    delta_phi_guess,
    grid,
    err_tol: float = 1e-8,
    eps: float = 1e-12,
):
    """Equilibrium point solve returning a labeled dictionary of results."""
    nsolv = len(bulk_volume_fractions)

    # Defaults (bulk-like) in case everything fails
    bulk_volume_fractions_normalized = _normalize_bulk_volume_fractions(
        bulk_volume_fractions
    )

    beta_u = _surface_beta_u_at_ind(csts, grid, ind, eps=eps)

    # 1) u and v at delta_phi_guess
    try:
        u_initial, local_volume_fractions_initial = solve_u_equil(
            csts, bulk_volume_fractions, delta_phi_guess, beta_u=beta_u
        )
    except Exception:
        u_initial, local_volume_fractions_initial = (
            0.0,
            bulk_volume_fractions_normalized,
        )

    local_volume_fractions_initial = _clip_and_normalize_volume_fractions(
        local_volume_fractions_initial
    )

    # 2) dp with v1
    try:
        delta_phi_out = solve_dp(
            csts, D_field, ind, local_volume_fractions_initial, delta_phi_guess, eps=eps
        )
    except Exception:
        delta_phi_out = 0.0

    # 3) final u, v at delta_phi_out
    try:
        u_star, local_volume_fractions = solve_u_equil(
            csts, bulk_volume_fractions, delta_phi_out, beta_u=beta_u
        )
    except Exception:
        u_star, local_volume_fractions = u_initial, local_volume_fractions_initial

    local_volume_fractions = _clip_and_normalize_volume_fractions(
        local_volume_fractions
    )

    # 4) susceptibilities (guarded)
    try:
        alpha_ratio = np.asarray(csts["alpha_ratio"], dtype=float)
        mu_ratio = np.asarray(csts["mu_ratio"], dtype=float)
        mu_ratio_pref = np.asarray(csts["mu_ratio_pref"], dtype=float)

        chi_el = float(np.sum(alpha_ratio * local_volume_fractions))

        chi_or = 0.0
        delta_phi_use = max(float(delta_phi_out), eps)
        delta_phi_scaled = mu_ratio * delta_phi_use
        for i in range(nsolv):
            x = max(delta_phi_scaled[i], eps)
            if x < 1e-4:
                term = x / 3.0
            else:
                term = 1.0 / np.tanh(x) - 1.0 / x
            chi_or += (
                mu_ratio_pref[i]
                * (1.0 / delta_phi_use)
                * term
                * local_volume_fractions[i]
            )
    except Exception:
        chi_el, chi_or = 0.0, 0.0

    # local free-energy density (guarded)
    try:
        metric_factor = float(np.asarray(grid["metric_factor"]).flat[ind])
    except Exception:
        metric_factor = 1.0

    try:
        g_local = metric_factor * (
            csts["g_coeff"] * ((0.5 + chi_el + chi_or) * (delta_phi_out**2))
            - 2 * np.pi * csts["a_ratio"] * u_star
            - 2
            * np.pi
            * np.sum(
                (local_volume_fractions - np.asarray(bulk_volume_fractions, float))
                * csts["scale_a3"]
            )
        )
    except Exception:
        g_local = 0.0

    return {
        "chi_or": chi_or,
        "chi_el": chi_el,
        "u": float(u_star),
        "delta_phi": float(delta_phi_out),
        "g_local": float(g_local),
        "local_volume_fractions": local_volume_fractions,
    }


def calculate_nonequilibrium_fields_at_point(
    csts,
    D_initial,
    D_final,
    ind,
    chi_or,
    chi_el,
    delta_phi_orient,
    u,
    local_volume_fractions,
    bulk_volume_fractions,
    grid,
):
    """Calculate non-equilibrium field at a point for ion pair, returning a dictionary."""
    # Calculate displacement fields
    # Note: delta_phi_orient is the equilibrium displacement of the reactant state (Reference)
    delta_phi_orient_x = -D_initial["D_x"].flat[ind] / (1 + chi_el + chi_or)
    delta_phi_orient_z = -D_initial["D_z"].flat[ind] / (1 + chi_el + chi_or)
    delta_phi_orient_mag = np.sqrt(delta_phi_orient_x**2 + delta_phi_orient_z**2)

    # delta_phi_el is the displacement field responding to the new charge (Product)
    # but screened by the old solvent structure (frozen chi_or)
    delta_phi_el_x = -(D_final["D_x"].flat[ind] + chi_or * delta_phi_orient_x) / (
        1 + chi_el
    )
    delta_phi_el_z = -(D_final["D_z"].flat[ind] + chi_or * delta_phi_orient_z) / (
        1 + chi_el
    )
    delta_phi_el_mag = np.sqrt(delta_phi_el_x**2 + delta_phi_el_z**2)

    # Calculate us (non-equilibrium Lagrange multipliers)
    u_solvent = np.zeros(len(local_volume_fractions))
    delta_phi_scaled = csts["mu_ratio"] * delta_phi_orient_mag
    alpha_term = csts["alpha_vol"] * (delta_phi_el_mag**2)

    for i in range(len(u_solvent)):
        if bulk_volume_fractions[i] == 0 or local_volume_fractions[i] == 0:
            u_solvent[i] = 0.0
            continue

        x = float(delta_phi_scaled[i])  # may be 0
        # u_i = alpha_term_i - log(local/bulk) - log(x/sinh x)
        #     = alpha_term_i - log(local/bulk) + log(sinh(x)/x)
        u_solvent[i] = (
            float(alpha_term[i])
            - np.log(float(local_volume_fractions[i]) / float(bulk_volume_fractions[i]))
            + float(log_sinhc(x))
        )

    # Free energy density components
    # g_local: The non-equilibrium free energy density
    g_local = grid["metric_factor"].flat[ind] * (
        csts["g_coeff"]
        * ((0.5 + chi_el) * delta_phi_el_mag**2 + chi_or * delta_phi_orient**2)
        - 2 * np.pi * np.sum(csts["a_ratio_vs"] * u_solvent * local_volume_fractions)
        - 2
        * np.pi
        * np.sum((local_volume_fractions - bulk_volume_fractions) * csts["scale_a3"])
    )

    # g_ref: A reference energy density (closest to the equilibrium state of the reactant)
    g_ref = grid["metric_factor"].flat[ind] * (
        csts["g_coeff"] * ((0.5 + chi_el + chi_or) * delta_phi_orient**2)
        - 2 * np.pi * csts["a_ratio"] * u
        - 2
        * np.pi
        * np.sum((local_volume_fractions - bulk_volume_fractions) * csts["scale_a3"])
    )

    return {
        "delta_phi_el": delta_phi_el_mag,
        "g_local": g_local,
        "g_ref": g_ref,
        "u_solvent": u_solvent,
    }


def _validate_volume_fractions(bulk_volume_fractions: np.ndarray) -> None:
    """Raise ValueError if volume fractions don't sum to 1."""
    if not np.isclose(np.sum(bulk_volume_fractions), 1.0, atol=1e-8):
        raise ValueError(
            f"Right now, your volume fractions sum to {np.sum(bulk_volume_fractions):.6f}. Volume fractions must sum to 1."
        )


def _validate_image_charge_alpha(image_charge_alpha: float) -> float:
    try:
        alpha = float(image_charge_alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError("image_charge_alpha must be a float in [-1, 1].") from exc
    if not (-1.0 <= alpha <= 1.0):
        raise ValueError("image_charge_alpha must be within [-1, 1].")
    return alpha


def _make_image_charge(ion, image_charge_alpha: float) -> components.Ion:
    alpha = _validate_image_charge_alpha(image_charge_alpha)
    return components.Ion(
        charge=(alpha * ion.charge),
        radius=ion.radius_angstroms,
        name=(f"mirror_{ion.name}" if abs(alpha) > 0.0 else None),
    )


def _calculate_vacuum_correction(q1, q2, a1, distance_to_electrode_nd):
    return (
        (q1**2) / (2 * a1)
        - (q1**2) / (8 * distance_to_electrode_nd)
        + (q2**2) / (8 * distance_to_electrode_nd)
        + (q1 * q2) / (4 * distance_to_electrode_nd)
    )


def _make_solvent_arrays(solvents):
    alpha = np.array([s.polarizability_si for s in solvents])
    v = np.array([s.molecular_volume_si for s in solvents])
    mu_bar = np.array([s.dipole_moment_si for s in solvents])
    return alpha, v, mu_bar


def _resolve_surface_length(solvents, surface_length):
    if surface_length is not None:
        return float(surface_length)

    solvent_lengths = [
        s.surface_length_angstrom
        for s in solvents
        if s.surface_length_angstrom is not None
    ]
    if not solvent_lengths:
        return None

    ref = float(solvent_lengths[0])
    for length in solvent_lengths[1:]:
        if not np.isclose(ref, float(length), rtol=0.0, atol=0.0):
            raise ValueError(
                "All solvent surface_length_angstrom values must match when provided."
            )
    return ref


def _calculate_displacement_fields(q_pair, grid):
    D_x = (
        q_pair[0] / grid["r1_nd"] ** 2 * grid["cos1"]
        + q_pair[1] / grid["r2_nd"] ** 2 * grid["cos2"]
    )
    D_z = (
        q_pair[0] / grid["r1_nd"] ** 2 * grid["sin1"]
        + q_pair[1] / grid["r2_nd"] ** 2 * grid["sin2"]
    )
    D_mag = np.sqrt(D_x**2 + D_z**2)
    D_mag_1 = np.abs(q_pair[0] / grid["r1_nd"] ** 2)
    D_mag_2 = np.abs(q_pair[1] / grid["r2_nd"] ** 2)
    return D_x, D_z, D_mag, D_mag_1, D_mag_2


def _calculate_constants(alpha, v, mu_bar, q, f, a_tilde, v_tilde, temperature: float):
    beta = constants.calculate_beta(temperature)
    csts = {
        "alpha_ratio": alpha / (v * EPSILON_0),
        "mu_ratio": (beta * E * mu_bar) / (4 * np.pi * EPSILON_0 * a_tilde**2),
        "mu_ratio_pref": ((4 * np.pi * a_tilde**2) * mu_bar) / (E * v),
        "a_ratio": ((f * a_tilde) ** 3) / v_tilde,
        "a_ratio_vs": ((f * a_tilde) ** 3) / v,
        "g_coeff": (beta * E**2 * f**3) / (8 * np.pi * EPSILON_0 * a_tilde),
        "g_vac_coeff": (beta * E**2) / (4 * np.pi * EPSILON_0 * a_tilde),
        "scale_v": v / v_tilde,
        "alpha_vol": alpha
        * (beta * E**2)
        / (32 * (np.pi**2) * (EPSILON_0**2) * (a_tilde**4)),
        "q": q,
        "scale_a3": (f * a_tilde) ** 3 / v,
    }
    return csts


def calculate_equilibrium_fields(
    solvents,
    ion,
    bulk_volume_fractions,
    distance_to_electrode,
    sigma_points=40,
    tau_points=40,
    image_charge_alpha: float = -1.0,
    temperature: float = DEFAULT_TEMP,
    verbose=True,
    surface_length=None,
):
    """Calculate equilibrium fields for ion pair."""
    _validate_volume_fractions(bulk_volume_fractions)

    image_charge = _make_image_charge(ion, image_charge_alpha)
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
    csts = _calculate_constants(alpha, v, mu_bar, q, f, a_tilde, v_tilde, temperature)
    csts["kcal_beta"] = float(constants.calculate_kcalbeta(temperature))
    csts["surface_gamma_kcal"] = surface_gamma
    csts["surface_length_angstrom"] = surface_length_angstrom

    # Build grid
    sigma = grid["sigma"]
    x = grid["x_nd"]
    z = grid["z_nd"]

    # Calculate displacement fields
    D_x, D_z, D_mag, D_mag_1, D_mag_2 = _calculate_displacement_fields(q, grid)
    D_initial = {
        "x": x,
        "z": z,
        "D_x": D_x,
        "D_z": D_z,
        "D_mag": D_mag,
        "D_mag_1": D_mag_1,
        "D_mag_2": D_mag_2,
        "r1": grid["r1_nd"],
        "q1": q[0],
    }

    # Initialize arrays
    local_volume_fractions_grid = {
        solvent.name: np.zeros_like(sigma) for solvent in solvents
    }
    g_local = np.zeros_like(sigma)
    delta_phi_eq = np.zeros_like(sigma)
    eps_eq = np.zeros_like(sigma)
    eps_op_eq = np.zeros_like(sigma)
    chi_or_eq = np.zeros_like(sigma)
    chi_el_eq = np.zeros_like(sigma)
    chi_or_par_eq = np.zeros_like(
        sigma
    )  # longitudinal orientational susceptibility χ_parallel
    eps_par_eq = np.zeros_like(sigma)  # ε_xx : parallel to electrode
    eps_perp_eq = np.zeros_like(sigma)  # ε_zz : perpendicular to electrode
    eps_xz_eq = np.zeros_like(sigma)  # ε_xz : off-diagonal in (x,z)
    field_dir_x = np.zeros_like(sigma)  # n_x = D_x/|D| (for plotting/quiver)
    field_dir_z = np.zeros_like(sigma)  # n_z = D_z/|D|

    # Sort by displacement magnitude
    D_mag_flat = D_mag.flatten()
    D_sort_indices = np.argsort(D_mag_flat)

    delta_phi_guess = 1e-5
    u_guess = 1e-10

    # Main calculation loop
    for i in tqdm(range(len(D_sort_indices)), desc="Calculating", disable=not verbose):
        # Call the refactored helper (returns dict)
        res = calculate_equilibrium_fields_at_point(
            csts,
            bulk_volume_fractions,
            D_initial,
            D_sort_indices[i],
            u_guess,
            delta_phi_guess,
            grid,
        )

        # Unpack results using keys
        idx = D_sort_indices[i]

        chi_or_eq.flat[idx] = res["chi_or"]
        chi_el_eq.flat[idx] = res["chi_el"]

        # Static and optical dielectric constants
        eps_eq.flat[idx] = 1.0 + res["chi_el"] + res["chi_or"]
        eps_op_eq.flat[idx] = 1.0 + res["chi_el"]

        local_volume_fractions_point = res["local_volume_fractions"]
        delta_phi_value = res["delta_phi"]

        chi_perp = res["chi_or"]

        # Compute chi_parallel from the same local state
        _, chi_par = calculate_orientational_susceptibility_components(
            csts, local_volume_fractions_point, delta_phi_value
        )

        chi_or_par_eq.flat[idx] = chi_par

        # Local field direction from D (consistent with your current scalar constitutive assumption)
        D_x_pt = float(D_initial["D_x"].flat[idx])
        D_z_pt = float(D_initial["D_z"].flat[idx])
        D_mag_point = float(np.hypot(D_x_pt, D_z_pt))
        if D_mag_point > 1e-14:
            field_dir_x.flat[idx] = D_x_pt / D_mag_point
            field_dir_z.flat[idx] = D_z_pt / D_mag_point
        else:
            field_dir_x.flat[idx] = 0.0
            field_dir_z.flat[idx] = 0.0

        # Epsilon tensor components in electrode basis
        exx, ezz, exz = eps_tensor_xz_from_chi(
            D_x_pt, D_z_pt, res["chi_el"], chi_perp, chi_par
        )
        eps_par_eq.flat[idx] = exx
        eps_perp_eq.flat[idx] = ezz
        eps_xz_eq.flat[idx] = exz

        delta_phi_eq.flat[idx] = res["delta_phi"]
        g_local.flat[idx] = res["g_local"]

        # Update guesses for next iteration
        u_guess = res["u"]
        delta_phi_guess = res["delta_phi"]

        # Store volume fractions
        for i_solvent, solvent in enumerate(solvents):
            local_volume_fractions_grid[solvent.name].flat[idx] = (
                local_volume_fractions_point[i_solvent]
            )

    # Vacuum correction
    vac_corr = _calculate_vacuum_correction(q[0], q[1], a1, distance_to_electrode_nd)
    vac_corr_dim = vac_corr * csts["g_vac_coeff"]

    # Calculate solvation free energy
    kcal_beta = csts["kcal_beta"]
    sigma_gap = grid["sigma_gap"]
    tau_gap = grid["tau_gap"]
    g_solv = (
        trapezoid(trapezoid(g_local, axis=0), axis=0) * tau_gap * sigma_gap
        - vac_corr_dim
    ) / kcal_beta

    fields = {
        "g_local": g_local,
        "delta_phi_eq": delta_phi_eq,
        "p_or_eq": chi_or_eq * delta_phi_eq,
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
    }

    return SolvationResult(
        kind="equilibrium",
        energy_kcal_mol=float(g_solv),
        grid=grid,
        fields=fields,
        volume_fractions=local_volume_fractions_grid,
        metadata={
            "solvents": tuple(solvents),
            "ion": ion,
            "bulk_volume_fractions": np.asarray(bulk_volume_fractions, dtype=float),
            "distance_to_electrode": float(distance_to_electrode),
            "temperature": float(temperature),
            "image_charge_alpha": float(image_charge_alpha),
            "surface_length": surface_length,
        },
    )


def calculate_nonequilibrium_fields(
    solvents,
    initial_ion,
    final_ion,
    bulk_volume_fractions,
    distance_to_electrode,
    sigma_points=40,
    tau_points=40,
    image_charge_alpha: float = -1.0,
    temperature: float = DEFAULT_TEMP,
    verbose=True,
    surface_length=None,
):
    """Calculate nonequilibrium fields for ion pair."""
    _validate_volume_fractions(bulk_volume_fractions)

    initial_image_charge = _make_image_charge(initial_ion, image_charge_alpha)
    final_image_charge = _make_image_charge(final_ion, image_charge_alpha)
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
    csts = _calculate_constants(alpha, v, mu_bar, q, f, a_tilde, v_tilde, temperature)
    csts["kcal_beta"] = float(constants.calculate_kcalbeta(temperature))
    csts["surface_gamma_kcal"] = surface_gamma
    csts["surface_length_angstrom"] = surface_length_angstrom

    # Build grid
    sigma = grid["sigma"]
    x = grid["x_nd"]
    z = grid["z_nd"]

    # Calculate displacement fields (Initial State / Reactant)
    D_x, D_z, D_mag, D_mag_1, D_mag_2 = _calculate_displacement_fields(q, grid)
    D_initial = {
        "x": x,
        "z": z,
        "D_x": D_x,
        "D_z": D_z,
        "D_mag": D_mag,
        "D_mag_1": D_mag_1,
        "D_mag_2": D_mag_2,
        "r1": grid["r1_nd"],
        "q1": q[0],
    }

    # Calculate displacement fields (Final State / Product)
    qf = [ion.charge for ion in ions_product]
    csts["qf"] = np.array(qf)

    D_x_final, D_z_final, _, _, _ = _calculate_displacement_fields(qf, grid)
    D_final = {"D_x": D_x_final, "D_z": D_z_final}

    # Initialize arrays
    local_volume_fractions_grid = {
        solvent.name: np.zeros_like(sigma) for solvent in solvents
    }

    # Initialize Field Grids
    g_local = np.zeros_like(sigma)
    delta_phi_eq = np.zeros_like(sigma)
    delta_phi_el = np.zeros_like(sigma)
    eps_eq = np.zeros_like(sigma)
    eps_op_eq = np.zeros_like(sigma)
    chi_or_eq = np.zeros_like(sigma)
    chi_el_eq = np.zeros_like(sigma)
    chi_or_par_eq = np.zeros_like(sigma)
    eps_par_eq = np.zeros_like(sigma)
    eps_perp_eq = np.zeros_like(sigma)
    eps_xz_eq = np.zeros_like(sigma)
    field_dir_x = np.zeros_like(sigma)
    field_dir_z = np.zeros_like(sigma)

    # Sort by displacement magnitude
    D_mag_flat = D_mag.flatten()
    D_sort_indices = np.argsort(D_mag_flat)

    delta_phi_guess = 1e-10
    u_guess = 1e-10

    # Main calculation loop
    for i in tqdm(range(len(D_sort_indices)), desc="Calculating", disable=not verbose):
        idx = D_sort_indices[i]

        # 1. Solve Equilibrium (Reactant State)
        # Note: We use the helper that now returns a dict
        res_eq = calculate_equilibrium_fields_at_point(
            csts,
            bulk_volume_fractions,
            D_initial,
            idx,
            u_guess,
            delta_phi_guess,
            grid,
            1e-4,
        )

        # Unpack Equilibrium Results
        chi_or = res_eq["chi_or"]
        chi_el = res_eq["chi_el"]
        u_val = res_eq["u"]
        delta_phi_value = res_eq["delta_phi"]
        local_volume_fractions_point = res_eq["local_volume_fractions"]

        # Update guesses
        u_guess = u_val
        delta_phi_guess = delta_phi_value

        # Store Equilibrium Fields
        chi_or_eq.flat[idx] = chi_or
        chi_el_eq.flat[idx] = chi_el
        delta_phi_eq.flat[idx] = delta_phi_value
        eps_eq.flat[idx] = 1.0 + chi_el + chi_or
        eps_op_eq.flat[idx] = 1.0 + chi_el

        _, chi_par = calculate_orientational_susceptibility_components(
            csts, local_volume_fractions_point, delta_phi_value
        )
        chi_or_par_eq.flat[idx] = chi_par

        D_x_pt = float(D_initial["D_x"].flat[idx])
        D_z_pt = float(D_initial["D_z"].flat[idx])
        D_mag_point = float(np.hypot(D_x_pt, D_z_pt))
        if D_mag_point > 1e-14:
            field_dir_x.flat[idx] = D_x_pt / D_mag_point
            field_dir_z.flat[idx] = D_z_pt / D_mag_point
        else:
            field_dir_x.flat[idx] = 0.0
            field_dir_z.flat[idx] = 0.0

        exx, ezz, exz = eps_tensor_xz_from_chi(D_x_pt, D_z_pt, chi_el, chi_or, chi_par)
        eps_par_eq.flat[idx] = exx
        eps_perp_eq.flat[idx] = ezz
        eps_xz_eq.flat[idx] = exz

        # Store Volume Fractions
        for i_solvent, solvent in enumerate(solvents):
            local_volume_fractions_grid[solvent.name].flat[idx] = (
                local_volume_fractions_point[i_solvent]
            )

        # 2. Solve Non-Equilibrium (Product State with Frozen Solvent)
        res_noneq = calculate_nonequilibrium_fields_at_point(
            csts,
            D_initial,
            D_final,
            idx,
            chi_or,
            chi_el,
            delta_phi_value,
            u_val,
            local_volume_fractions_point,
            bulk_volume_fractions,
            grid,
        )

        # Store Non-Equilibrium Fields
        g_local.flat[idx] = res_noneq["g_local"]
        delta_phi_el.flat[idx] = res_noneq["delta_phi_el"]

    # Vacuum correction (using Product charge)
    vac_corr = _calculate_vacuum_correction(qf[0], qf[1], a1, distance_to_electrode_nd)
    vac_corr_dim = vac_corr * csts["g_vac_coeff"]

    kcal_beta = csts["kcal_beta"]
    sigma_gap = grid["sigma_gap"]
    tau_gap = grid["tau_gap"]
    g_noneq = (
        trapezoid(trapezoid(g_local, axis=0), axis=0) * tau_gap * sigma_gap
        - vac_corr_dim
    ) / kcal_beta

    # Pack fields into dictionary
    fields = {
        "g_local": g_local,
        "delta_phi_eq": delta_phi_eq,
        "delta_phi_el": delta_phi_el,
        "p_or_eq": chi_or_eq * delta_phi_eq,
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
    }

    return SolvationResult(
        kind="nonequilibrium",
        energy_kcal_mol=float(g_noneq),
        grid=grid,
        fields=fields,
        volume_fractions=local_volume_fractions_grid,
        metadata={
            "solvents": tuple(solvents),
            "initial_ion": initial_ion,
            "final_ion": final_ion,
            "bulk_volume_fractions": np.asarray(bulk_volume_fractions, dtype=float),
            "distance_to_electrode": float(distance_to_electrode),
            "temperature": float(temperature),
            "image_charge_alpha": float(image_charge_alpha),
            "surface_length": surface_length,
        },
    )


def calculate_reorganization_energy(
    solvents,
    ion_reactant,
    ion_product,
    bulk_volume_fractions,
    distance_to_electrode,
    sigma_points=40,
    tau_points=40,
    image_charge_alpha: float = -1.0,
    temperature: float = DEFAULT_TEMP,
    verbose=True,
    surface_length=None,
    use_product_curve: bool = True,
):
    """Calculate reorganization energy for charge transfer.

    Set use_product_curve=False to compute on the reactant curve.
    """
    _validate_volume_fractions(bulk_volume_fractions)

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
        image_charge_alpha,
        temperature=temperature,
        verbose=verbose,
        surface_length=surface_length,
    )
    g_noneq = noneq_result.energy_kcal_mol

    eq_result = calculate_equilibrium_fields(
        solvents,
        curve_ion,
        bulk_volume_fractions,
        distance_to_electrode,
        sigma_points,
        tau_points,
        image_charge_alpha,
        temperature=temperature,
        verbose=verbose,
        surface_length=surface_length,
    )
    g_eq = eq_result.energy_kcal_mol

    lambda_reorg = g_noneq - g_eq
    if verbose:
        print(f"G_N = {g_noneq} kcal/mol")
        print(f"{eq_label} = {g_eq} kcal/mol")
        print(f"lambda = {lambda_reorg} kcal/mol")

    return lambda_reorg, g_noneq, g_eq


def calculate_g_curves(
    solvents,
    initial_ion,
    final_ion,
    bulk_volume_fractions,
    distance,
    num_points=10,
    zeta_range=(-0.5, 1.5),
    sigma_points=40,
    tau_points=40,
    image_charge_alpha: float = -1.0,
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
        Number of points along reaction coordinate (default: 50)
    zeta_range : tuple, optional
        Range of reaction coordinate (default: (-0.5, 1.5))
    sigma_points : int, optional
        Grid points in sigma direction (default: 40)
    tau_points : int, optional
        Grid points in tau direction (default: 40)
    image_charge_alpha : float, optional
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
    _validate_volume_fractions(bulk_volume_fractions)

    # Calculate reference free energies (Equilibrium)
    g_reactant_ref = calculate_equilibrium_fields(
        solvents,
        initial_ion,
        bulk_volume_fractions,
        distance,
        sigma_points,
        tau_points,
        image_charge_alpha,
        temperature=temperature,
        verbose=False,
        surface_length=surface_length,
    ).energy_kcal_mol

    g_product_ref = calculate_equilibrium_fields(
        solvents,
        final_ion,
        bulk_volume_fractions,
        distance,
        sigma_points,
        tau_points,
        image_charge_alpha,
        temperature=temperature,
        verbose=False,
        surface_length=surface_length,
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
            image_charge_alpha,
            temperature=temperature,
            verbose=False,
            surface_length=surface_length,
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
            image_charge_alpha,
            temperature=temperature,
            verbose=False,
            surface_length=surface_length,
        ).energy_kcal_mol
        g_product[i] = g_product_value - g_product_ref

    # Apply overpotential shift
    delta_g_diff = overpotential

    min_g_reactant = np.min(g_reactant)
    min_g_product = np.min(g_product)

    # shift both curves so that their minima are at zero
    g_reactant -= min_g_reactant
    g_product -= min_g_product

    # then, shift g_product so that the difference between minima is delta_g_diff
    g_product += delta_g_diff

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
