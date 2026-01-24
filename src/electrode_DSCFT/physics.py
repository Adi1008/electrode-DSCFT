# src/electrode_DSCFT/physics.py

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import brentq
from tqdm import tqdm

from electrode_DSCFT import constants, geometry, components

EPSILON_0 = constants.EPSILON_0
E = constants.E
DEFAULT_TEMP = constants.DEFAULT_TEMP

def log_sinhc(x, EPS: float = 1e-12):
    """
    Numerically-stable log(sinh(x)/x). Vectorized.
    """
    x = np.asarray(x, dtype=float)
    ax = np.abs(x)
    out = np.empty_like(x, dtype=float)

    # very small |x|: sinh(x)/x ≈ 1 + x^2/6 + x^4/120
    small = ax < 1e-4
    xs = x[small]
    out[small] = np.log1p(xs*xs/6.0 + (xs**4)/120.0)

    # very large |x|: sinh(x) ≈ 0.5*exp(|x|)
    large = ax > 50.0
    xl = ax[large]
    out[large] = xl - np.log(2.0*xl)

    # mid-range
    mid = ~(small | large)
    xm = x[mid]
    out[mid] = np.log(np.sinh(xm) / np.clip(xm, EPS, None))
    return out

def logsumexp(a):
    """
    Stable log(sum(exp(a))). Vectorized.
    """
    a = np.asarray(a, dtype=float)
    m = np.max(a)
    return m + np.log(np.sum(np.exp(a - m)))

def exp_from_logs(log_terms):
    """
    Return normalized weights: exp(log_terms - logsumexp(log_terms)).
    This guarantees the outputs sum to 1 exactly (within fp error).
    """
    lse = logsumexp(log_terms)
    v = np.exp(log_terms - lse)
    return v, lse

def _surface_betaU_at_ind(csts, grid, ind, EPS: float = 1e-30):
    gamma_vec = csts.get("surface_gamma_kcal")
    ell = csts.get("surface_length_A")
    kcalbeta = csts.get("kcalbeta")
    if gamma_vec is None or ell is None or kcalbeta is None or ell <= 0:
        return None

    z = float(np.asarray(grid["z"]).flat[ind])
    z = max(z, 0.0)
    return kcalbeta * np.asarray(gamma_vec, dtype=float) * np.exp(-z / ell)

def _log_num_terms_equil(csts, bulk_volume_fractions, delPhi, u, betaU=None, EPS: float = 1e-12):
    """
    Build per-solvent log numerators (equilibrium path), mirroring original physics:

    L_i(u) = log(phi_i)
           + log( sinh(mu_i * delPhi) / (mu_i * delPhi) )
           - u * scaleV_i
           + alphaVol_i * (delPhi^2)
    """
    phi = np.asarray(bulk_volume_fractions, dtype=float)

    # log(phi); if phi=0, make it -inf so the solvent drops out cleanly
    log_phi = np.full_like(phi, -np.inf, dtype=float)
    with np.errstate(divide="ignore"):
        mask = phi > 0.0
        log_phi[mask] = np.log(phi[mask])

    dpFrac    = np.asarray(csts['muRat'],   dtype=float) * delPhi
    alphaFrac = np.asarray(csts['alphaVol'], dtype=float) * (delPhi**2)
    vfrac     = float(u) * np.asarray(csts['scaleV'], dtype=float)

    L = log_phi + log_sinhc(dpFrac, EPS=EPS) - vfrac + alphaFrac
    if betaU is not None:
        L = L - betaU
    return L

def volume_fraction_constraint(u, csts, bulk_volume_fractions, delPhi, betaU=None):
    """
    Root function in u for the constraint sum_i v_i(u) = 1.
    We solve: logsumexp(L(u)) = 0, where L(u) are the per-solvent log numerators.
    """
    L = _log_num_terms_equil(csts, bulk_volume_fractions, delPhi, u, betaU=betaU)
    return logsumexp(L)  # target is 0 (since log(1) = 0)

def calculate_volume_fractions_from_u(u, csts, bulk_volume_fractions, delPhi, betaU=None):
    """
    Given u, return solvent volume fractions v(u) (sum to 1, each in (0,1)).
    """
    L = _log_num_terms_equil(csts, bulk_volume_fractions, delPhi, u, betaU=betaU)
    v, _ = exp_from_logs(L)
    v = np.clip(v, 1e-15, 1 - 1e-15)
    return v / v.sum()

def solve_u_equil(csts, bulk_volume_fractions, delPhi, betaU=None, u_left: float = -80.0, u_right: float = 80.0):
    """
    Robustly solve for u such that sum_i v_i(u) = 1 via logsumexp(L(u)) = 0.
    If a valid sign-changing bracket cannot be found, we:
      - scan the interval for any sign change and use it if found;
      - otherwise pick u* that minimizes |g(u)| and return v(u*), which is still
        perfectly normalized (v is built from exp(L - logsumexp(L))).
    Returns (u_star, v(u_star)) and NEVER raises on bracketing failure.
    """
    from scipy.optimize import brentq

    def g(u):
        # target: g(u) = logsumexp(L(u)) = 0  (i.e., sum of numerators == 1)
        return volume_fraction_constraint(u, csts, bulk_volume_fractions, delPhi, betaU=betaU)

    # 1) Try to bracket by expansion
    try:
        GL, GR = g(u_left), g(u_right)
    except Exception:
        GL, GR = np.nan, np.nan

    # expand bracket a few times if needed
    k = 0
    while (not np.isfinite(GL) or not np.isfinite(GR) or GL * GR > 0) and k < 8:
        # widen the window
        u_left *= 1.7
        u_right *= 1.7
        try:
            GL, GR = g(u_left), g(u_right)
        except Exception:
            GL, GR = np.nan, np.nan
        k += 1

    # 2) If we have a clean sign change, use brentq
    if np.isfinite(GL) and np.isfinite(GR) and GL * GR < 0:
        try:
            u_star = brentq(g, u_left, u_right, xtol=1e-12, rtol=1e-10, maxiter=200)
            v = calculate_volume_fractions_from_u(u_star, csts, bulk_volume_fractions, delPhi, betaU=betaU)
            return float(u_star), v
        except Exception:
            pass  # fall through to scan/minimizer fallback

    # 3) Coarse scan to hunt for a sub-interval with a sign change
    try:
        grid = np.linspace(u_left, u_right, 201)
        vals = []
        for u in grid:
            try:
                vals.append(g(u))
            except Exception:
                vals.append(np.nan)
        vals = np.asarray(vals, dtype=float)

        # look for any adjacent sign change
        ok = np.isfinite(vals)
        found = False
        for i in range(len(grid) - 1):
            if ok[i] and ok[i+1] and vals[i] * vals[i+1] < 0:
                a, b = float(grid[i]), float(grid[i+1])
                try:
                    u_star = brentq(g, a, b, xtol=1e-12, rtol=1e-10, maxiter=200)
                    v = calculate_volume_fractions_from_u(u_star, csts, bulk_volume_fractions, delPhi, betaU=betaU)
                    return float(u_star), v
                except Exception:
                    # keep searching
                    pass
        # If no sign change anywhere, pick the u with smallest |g(u)|
        if np.any(ok):
            idx = np.argmin(np.abs(vals[ok]))
            u_star = float(grid[ok][idx])
            v = calculate_volume_fractions_from_u(u_star, csts, bulk_volume_fractions, delPhi, betaU=betaU)
            return u_star, v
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
    v = calculate_volume_fractions_from_u(u_star, csts, bulk_volume_fractions, delPhi, betaU=betaU)
    return float(u_star), v

def _log_num_terms_noneq(csts, bulk_volume_fractions, delPhiOr, delPhiEl, u_or_us, betaU=None, EPS: float = 1e-12):
    """
    Non-equilibrium log numerators (separate orientational/electronic fields):

    L_i = log(phi_i)
        + log( sinh(mu_i * delPhiOr) / (mu_i * delPhiOr) )
        - u*scaleV_i  (or -us_i if you pass per-solvent 'us')
        + alphaVol_i * (delPhiEl^2)
    """
    phi = np.asarray(bulk_volume_fractions, dtype=float)

    log_phi = np.full_like(phi, -np.inf, dtype=float)
    with np.errstate(divide="ignore"):
        mask = phi > 0.0
        log_phi[mask] = np.log(phi[mask])

    dpFrac    = np.asarray(csts['muRat'],   dtype=float) * delPhiOr
    alphaFrac = np.asarray(csts['alphaVol'], dtype=float) * (delPhiEl**2)

    if np.isscalar(u_or_us):
        vfrac = float(u_or_us) * np.asarray(csts['scaleV'], dtype=float)
    else:
        vfrac = np.asarray(u_or_us, dtype=float)

    L = log_phi + log_sinhc(dpFrac, EPS=EPS) - vfrac + alphaFrac
    if betaU is not None:
        L = L - betaU
    return L

def calculate_volume_fractions_from_u_non_eq(u_or_us, csts, bulk_volume_fractions, delPhiOr, delPhiEl, betaU=None):
    """
    Non-equilibrium volume fractions using the same (log-domain) structure as equilibrium,
    just with separate delPhiOr and delPhiEl in the appropriate places.
    """
    L = _log_num_terms_noneq(csts, bulk_volume_fractions, delPhiOr, delPhiEl, u_or_us, betaU=betaU)
    v, _ = exp_from_logs(L)
    v = np.clip(v, 1e-15, 1 - 1e-15)
    return v / v.sum()

def solve_dp(csts, D, ind, volume_fractions, dp_guess, EPS: float = 1e-12):
    """
    Solve h(dp) = dp - rhs(dp) = 0 with a robust bracket (brentq).
    rhs(dp) = ||D|| / (1 + chi_el(v) + chi_or(v, dp))
    """
    Dx = float(D['Dx'].flat[ind]); Dz = float(D['Dz'].flat[ind])
    Dmag = np.hypot(Dx, Dz)
    if Dmag < EPS:
        return 0.0

    alphaRat   = np.asarray(csts['alphaRat'],   dtype=float)
    muRat      = np.asarray(csts['muRat'],      dtype=float)
    muRatPref  = np.asarray(csts['muRatPref'],  dtype=float)
    v          = np.asarray(volume_fractions,   dtype=float)

    def rhs(dp):
        dp = max(float(dp), EPS)
        chiEl = float(np.sum(alphaRat * v))

        chiOr = 0.0
        dpFrac = muRat * dp
        for i in range(len(v)):
            x = max(dpFrac[i], EPS)
            if x < 1e-4:
                term = x / 3.0                 # series: 1/tanh(x) - 1/x ≈ x/3
            else:
                term = 1.0/np.tanh(x) - 1.0/x
            chiOr += muRatPref[i] * (1.0/dp) * term * v[i]

        screen = 1.0 / (1.0 + chiEl + chiOr)
        return Dmag * screen

    def h(dp):
        return dp - rhs(dp)

    # Natural bracket: rhs(dp) ∈ (0, Dmag], so h(0) ≤ 0 and h(Dmag) ≥ 0
    dpL, dpR = 0.0, max(Dmag, float(dp_guess) if np.isfinite(dp_guess) else 0.0) + 10.0
    return float(brentq(h, dpL, dpR, xtol=1e-12, rtol=1e-10, maxiter=200))

def calculate_electronic_susceptibility(csts, volume_fractions):
    """Electronic susceptibility: sum_i alphaRat_i * v_i (vectorized)."""
    alphaRat = np.asarray(csts['alphaRat'], dtype=float)
    v = np.asarray(volume_fractions, dtype=float)
    return float(np.dot(alphaRat, v))

def calculate_orientational_susceptibility(csts, volume_fractions, delPhi, EPS: float = 1e-12):
    """Orientational susceptibility (vectorized, stable small/large-x branches)."""
    v          = np.asarray(volume_fractions, dtype=float)
    muRat      = np.asarray(csts['muRat'], dtype=float)
    muRatPref  = np.asarray(csts['muRatPref'], dtype=float)

    dp = float(max(delPhi, EPS))
    x = np.clip(muRat * dp, EPS, None)

    term = np.empty_like(x)
    small = x < 1e-4
    term[small]  = x[small] / 3.0
    term[~small] = 1.0/np.tanh(x[~small]) - 1.0/x[~small]

    chi_or = np.sum(muRatPref * (1.0/dp) * term * v)
    return float(chi_or)

def calculate_orientational_susceptibility_components(
    csts,
    volume_fractions,
    delPhi,
    EPS: float = 1e-12,
    small_x: float = 1e-4,
):
    """
    Return (chi_perp, chi_par) for the orientational response of Langevin dipoles.

    Your existing scalar chiOr corresponds to chi_perp = P/dp where
        P(dp) = Σ_i [ muRatPref_i * v_i * L(x_i) ] with x_i = muRat_i * dp
        L(x) = coth(x) - 1/x.

    The longitudinal component is
        chi_par = dP/ddp.
    """
    v = np.asarray(volume_fractions, dtype=float)
    muRat = np.asarray(csts["muRat"], dtype=float)
    muRatPref = np.asarray(csts["muRatPref"], dtype=float)

    dp = float(max(delPhi, EPS))
    x = np.clip(muRat * dp, EPS, None)

    # We need:
    #   chi_perp uses L(x)/x
    #   chi_par  uses dL/dx
    L_over_x = np.empty_like(x)
    dLdx = np.empty_like(x)

    small = x < small_x
    if np.any(small):
        xs = x[small]
        xs2 = xs * xs
        xs4 = xs2 * xs2
        # L(x) = x/3 - x^3/45 + 2x^5/945 + ...
        # => L(x)/x = 1/3 - x^2/45 + 2x^4/945 + ...
        L_over_x[small] = (1.0 / 3.0) - (xs2 / 45.0) + (2.0 * xs4 / 945.0)
        # dL/dx = 1/3 - x^2/15 + 2x^4/189 + ...
        dLdx[small] = (1.0 / 3.0) - (xs2 / 15.0) + (2.0 * xs4 / 189.0)

    if np.any(~small):
        xl = x[~small]
        # L(x) = coth(x) - 1/x = 1/tanh(x) - 1/x
        L = 1.0 / np.tanh(xl) - 1.0 / xl
        L_over_x[~small] = L / xl
        # d/dx coth(x) = -csch^2(x); d/dx(-1/x)=1/x^2
        dLdx[~small] = (1.0 / (xl * xl)) - (1.0 / (np.sinh(xl) ** 2))

    pref = muRatPref * muRat * v
    chi_perp = float(np.sum(pref * L_over_x))
    chi_par = float(np.sum(pref * dLdx))
    return chi_perp, chi_par


def eps_tensor_xz_from_chi(
    Dx: float,
    Dz: float,
    chi_el: float,
    chi_or_perp: float,
    chi_or_par: float,
    EPS: float = 1e-14,
):
    """
    Build static epsilon components (x,z plane) assuming the orientational susceptibility
    tensor is axisymmetric about the local field direction n = D/|D|:

        chi_or,ij = chi_perp (δ_ij - n_i n_j) + chi_par n_i n_j
        eps_ij = δ_ij + chi_el δ_ij + chi_or,ij

    Returns (eps_xx, eps_zz, eps_xz) in the electrode basis (x parallel, z normal).
    """
    Dmag = float(np.hypot(Dx, Dz))
    if Dmag > EPS:
        nx = Dx / Dmag
        nz = Dz / Dmag
    else:
        nx = 0.0
        nz = 0.0

    base = 1.0 + float(chi_el) + float(chi_or_perp)
    delta = float(chi_or_par) - float(chi_or_perp)

    eps_xx = base + delta * (nx * nx)
    eps_zz = base + delta * (nz * nz)
    eps_xz = delta * (nx * nz)
    return eps_xx, eps_zz, eps_xz

def del_phi_diff_pair(csts, D, ind, volume_fractions, dpGuess):
    """Calculate displacement field difference for pair"""
    screen = 1 / (1 + calculate_electronic_susceptibility(csts, volume_fractions) + calculate_orientational_susceptibility(csts, volume_fractions, dpGuess))
    dpx = D['Dx'].flat[ind] * screen
    dpz = D['Dz'].flat[ind] * screen
    dpFinal = np.sqrt(dpx**2 + dpz**2)
    dpErr = abs(dpFinal - dpGuess)
    return dpErr

def dp_DP(csts, D, ind, volume_fractions, dpGuess):
    """Calculate displacement field derivative"""
    screen = 1 / (1 + calculate_electronic_susceptibility(csts, volume_fractions) + calculate_orientational_susceptibility(csts, volume_fractions, dpGuess))
    dpx = D['Dx'].flat[ind] * screen
    dpz = D['Dz'].flat[ind] * screen
    dpFinal = np.sqrt(dpx**2 + dpz**2)
    dpErr = dpFinal - dpGuess
    return dpErr

def dp_eq_mix(csts, D, ind, volume_fractions, dpGuess):
    """Calculate equilibrium displacement field"""
    screen = 1 / (1 + calculate_electronic_susceptibility(csts, volume_fractions) + calculate_orientational_susceptibility(csts, volume_fractions, dpGuess))
    dpx = D['Dx'].flat[ind] * screen
    dpz = D['Dz'].flat[ind] * screen
    dpEq = np.sqrt(dpx**2 + dpz**2)
    return dpEq

def calculate_equilibrium_fields_at_point(
    csts,
    bulk_volume_fractions,
    D,
    ind,
    uGuess,
    dpGuess,
    grid,
    errTol: float = 1e-8,
    EPS: float = 1e-12,
):
    """
    Equilibrium point solve returning a labeled dictionary of results.
    """
    nsolv = len(bulk_volume_fractions)

    # Defaults (bulk-like) in case everything fails
    phi_bulk = np.asarray(bulk_volume_fractions, dtype=float)
    if phi_bulk.sum() <= 0:
        phi_bulk = np.ones_like(phi_bulk) / max(1, len(phi_bulk))
    else:
        phi_bulk = phi_bulk / phi_bulk.sum()

    betaU = _surface_betaU_at_ind(csts, grid, ind, EPS=EPS)

    # 1) u and v at dpGuess
    try:
        u1, v1 = solve_u_equil(csts, bulk_volume_fractions, dpGuess, betaU=betaU)
    except Exception:
        u1, v1 = 0.0, phi_bulk

    v1 = np.clip(v1, 1e-15, 1 - 1e-15)
    v1 = v1 / v1.sum()

    # 2) dp with v1
    try:
        dpOut = solve_dp(csts, D, ind, v1, dpGuess, EPS=EPS)
    except Exception:
        dpOut = 0.0

    # 3) final u, v at dpOut
    try:
        u_star, v_final = solve_u_equil(csts, bulk_volume_fractions, dpOut, betaU=betaU)
    except Exception:
        u_star, v_final = u1, v1

    v_final = np.clip(v_final, 1e-15, 1 - 1e-15)
    v_final = v_final / v_final.sum()

    # 4) susceptibilities (guarded)
    try:
        alphaRat  = np.asarray(csts['alphaRat'],  dtype=float)
        muRat     = np.asarray(csts['muRat'],     dtype=float)
        muRatPref = np.asarray(csts['muRatPref'], dtype=float)

        chiEl = float(np.sum(alphaRat * v_final))

        chiOr = 0.0
        dp_use = max(float(dpOut), EPS)
        dpFrac = muRat * dp_use
        for i in range(nsolv):
            x = max(dpFrac[i], EPS)
            if x < 1e-4:
                term = x / 3.0
            else:
                term = 1.0/np.tanh(x) - 1.0/x
            chiOr += muRatPref[i] * (1.0/dp_use) * term * v_final[i]
    except Exception:
        chiEl, chiOr = 0.0, 0.0

    # local free-energy density (guarded)
    try:
        H_val = float(np.asarray(grid['H']).flat[ind])
    except Exception:
        H_val = 1.0
        
    try:
        G_local = H_val * (
            csts['Gcoeff'] * ((0.5 + chiEl + chiOr) * (dpOut**2))
            - 2*np.pi*csts['aRat']*u_star
            - 2*np.pi*np.sum((v_final - np.asarray(bulk_volume_fractions, float)) * csts['scaleA3'])
        )
    except Exception:
        G_local = 0.0

    return {
        'chiOr': chiOr,
        'chiEl': chiEl,
        'u': float(u_star),
        'dp': float(dpOut),
        'G_local': float(G_local),
        'volume_fractions': v_final
    }

def calculate_nonequilibrium_fields_at_point(csts, Di, Df, ind, chiOr, chiEl, dpOr, u, volume_fractions, bulk_volume_fractions, grid):
    """
    Calculate non-equilibrium field at a point for ion pair, returning a dictionary.
    """
    # Calculate displacement fields
    # Note: dpOr is the equilibrium displacement of the reactant state (Reference)
    dpOrx = -Di['Dx'].flat[ind] / (1 + chiEl + chiOr)
    dpOrz = -Di['Dz'].flat[ind] / (1 + chiEl + chiOr)
    dpOrMag = np.sqrt(dpOrx**2 + dpOrz**2)
    
    # dpEl is the displacement field responding to the new charge (Product) 
    # but screened by the old solvent structure (frozen chiOr)
    dpEl_x = -(Df['Dx'].flat[ind] + chiOr * dpOrx) / (1 + chiEl)
    dpEl_z = -(Df['Dz'].flat[ind] + chiOr * dpOrz) / (1 + chiEl)
    dpElMag = np.sqrt(dpEl_x**2 + dpEl_z**2)
    
    # Calculate us (non-equilibrium Lagrange multipliers)
    us = np.zeros(len(volume_fractions))
    dpFrac = csts['muRat'] * dpOrMag
    alphaFrac = csts['alphaVol'] * (dpElMag**2)
    
    for i in range(len(us)):
        if bulk_volume_fractions[i] == 0 or volume_fractions[i] == 0:
            us[i] = 0
        elif dpFrac[i] > 10:
             # Large argument approximation
            us[i] = alphaFrac[i] - np.log(volume_fractions[i] / bulk_volume_fractions[i]) - np.log(dpFrac[i]) - np.log(2) + dpFrac[i]
        else:
            us[i] = alphaFrac[i] - np.log((volume_fractions[i] / bulk_volume_fractions[i]) * (dpFrac[i] / np.sinh(dpFrac[i])))
    
    # Free energy density components
    # G_local: The non-equilibrium free energy density
    G_local = grid['H'].flat[ind] * (csts['Gcoeff'] * ((0.5 + chiEl) * dpElMag**2 + chiOr * dpOr**2)
                                        - 2*np.pi*np.sum(csts['aRatVs'] * us * volume_fractions) 
                                        - 2*np.pi*np.sum((volume_fractions - bulk_volume_fractions) * csts['scaleA3']))
    
    # G_ref: A reference energy density (closest to the equilibrium state of the reactant)
    G_ref = grid['H'].flat[ind] * (csts['Gcoeff'] * ((0.5 + chiEl + chiOr) * dpOr**2)
                                        - 2*np.pi*csts['aRat']*u 
                                        - 2*np.pi*np.sum((volume_fractions - bulk_volume_fractions) * csts['scaleA3']))
    
    return {
        'dpEl': dpElMag,
        'G_local': G_local,
        'G_ref': G_ref,
        'us': us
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
    return components.Ion(charge=(alpha * ion.charge),
                          radius=ion.radius_angstroms,
                          name=(f"mirror_{ion.name}" if abs(alpha) > 0.0 else None))

def _calculate_vacuum_correction(q1, q2, a1, d_nd):
    return (q1**2) / (2 * a1) - (q1**2) / (8 * d_nd) + (q2**2) / (8 * d_nd) + (q1 * q2) / (4 * d_nd)
    
def _make_solvent_arrays(solvents):
    alpha = np.array([s.polarizability_si for s in solvents])
    v     = np.array([s.molecular_volume_si for s in solvents])
    muBar = np.array([s.dipole_moment_si   for s in solvents])
    return alpha, v, muBar

def _resolve_surface_length(solvents, surface_length):
    if surface_length is not None:
        return float(surface_length)

    solvent_lengths = [s.surface_length_A for s in solvents if s.surface_length_A is not None]
    if not solvent_lengths:
        return None

    ref = float(solvent_lengths[0])
    for length in solvent_lengths[1:]:
        if not np.isclose(ref, float(length), rtol=0.0, atol=0.0):
            raise ValueError("All solvent surface_length_A values must match when provided.")
    return ref

def _calculate_displacement_fields(q_pair, grid):
    Dx = q_pair[0]/grid['r1_nd']**2 * grid['cos1'] + q_pair[1]/grid['r2_nd']**2 * grid['cos2']
    Dz = q_pair[0]/grid['r1_nd']**2 * grid['sin1'] + q_pair[1]/grid['r2_nd']**2 * grid['sin2']
    Dmag  = np.sqrt(Dx**2 + Dz**2)
    Dmag1 = np.abs(q_pair[0]/grid['r1_nd']**2)
    Dmag2 = np.abs(q_pair[1]/grid['r2_nd']**2)
    return Dx, Dz, Dmag, Dmag1, Dmag2

def _calculate_constants(alpha, v, muBar, q, f, a_tilde, v_tilde, temperature: float):
    beta = constants.calculate_beta(temperature)
    csts = {
        'alphaRat': alpha / (v * EPSILON_0),
        'muRat': (beta * E * muBar) / (4 * np.pi * EPSILON_0 * a_tilde**2),
        'muRatPref': ((4 * np.pi * a_tilde**2) * muBar) / (E * v),
        'aRat': ((f * a_tilde)**3) / v_tilde,
        'aRatVs': ((f * a_tilde)**3) / v,
        'Gcoeff': (beta * E**2 * f**3) / (8 * np.pi * EPSILON_0 * a_tilde),
        'Gvaccoeff': (beta * E**2) / (4 * np.pi * EPSILON_0 * a_tilde),
        'scaleV': v / v_tilde,
        'alphaVol': alpha * (beta * E**2) / (32 * (np.pi**2) * (EPSILON_0**2) * (a_tilde**4)),
        'q': q,
        'scaleA3': (f * a_tilde)**3 / v
    }
    return csts

def calculate_equilibrium_fields(solvents, ion, bulk_volume_fractions, d, sigma_points=40, tau_points=40, image_charge_alpha: float = -1.0, temperature: float = DEFAULT_TEMP, verbose=True, surface_length=None):
    """Calculate equilibrium fields for ion pair"""

    _validate_volume_fractions(bulk_volume_fractions)

    image_charge = _make_image_charge(ion, image_charge_alpha)
    ions = [ion, image_charge]

    # Get solvent properties
    alpha, v, muBar = _make_solvent_arrays(solvents)
    bulk_volume_fractions = np.array(bulk_volume_fractions)
    v_tilde = np.sum(bulk_volume_fractions * v)
    gamma_vec = np.array([s.surface_gamma_kcal for s in solvents], dtype=float)
    ell = _resolve_surface_length(solvents, surface_length)
    if ell is None and np.any(gamma_vec != 0.0):
        raise ValueError("Surface field requested via surface_gamma, but no surface_length was provided.")

    # Get ion properties
    q = np.array([ion.charge for ion in ions])
    
    # Scaling
    grid = geometry.construct_bispherical_grid(ion, image_charge, d, sigma_points, tau_points)
    a_tilde = grid['parameters']['a_tilde']
    a1 = grid['parameters']['a1']
    # a2 = grid['parameters']['a2'] # unused
    d_nd = grid['parameters']['distance_nd']
    f = grid['parameters']['f']
    
    # Constants structure
    csts = _calculate_constants(alpha, v, muBar, q, f, a_tilde, v_tilde, temperature)
    csts["kcalbeta"] = float(constants.calculate_kcalbeta(temperature))
    csts["surface_gamma_kcal"] = gamma_vec
    csts["surface_length_A"] = ell
    
    # Build grid
    sigma = grid['sigma']
    x = grid['x_nd']
    z = grid['z_nd']
    
    # Calculate displacement fields
    Dx, Dz, Dmag, Dmag1, Dmag2 = _calculate_displacement_fields(q, grid)
    Di = {
        'x': x, 'z': z, 'Dx': Dx, 'Dz': Dz,
        'Dmag': Dmag, 'Dmag1': Dmag1, 'Dmag2': Dmag2,
        'r1': grid['r1_nd'], 'q1': q[0]
    }
    
    # Initialize arrays
    volume_fractions_grids = {
        solvent.name: np.zeros_like(sigma) for solvent in solvents
    }
    Gmat = np.zeros_like(sigma)
    dpEq = np.zeros_like(sigma)
    epsEq = np.zeros_like(sigma)
    epsOpEq = np.zeros_like(sigma)
    chiOrEq = np.zeros_like(sigma)
    chiElEq = np.zeros_like(sigma)
    chiOrParEq = np.zeros_like(sigma)   # longitudinal orientational susceptibility χ_parallel
    epsParEq = np.zeros_like(sigma)     # ε_xx : parallel to electrode
    epsPerpEq = np.zeros_like(sigma)    # ε_zz : perpendicular to electrode
    epsXZEq = np.zeros_like(sigma)      # ε_xz : off-diagonal in (x,z)
    fieldDirX = np.zeros_like(sigma)    # n_x = Dx/|D| (for plotting/quiver)
    fieldDirZ = np.zeros_like(sigma)    # n_z = Dz/|D|

    
    # Sort by displacement magnitude
    Dmag_flat = Dmag.flatten()
    DSortInd = np.argsort(Dmag_flat)
    
    dpGuess = 1e-5
    uGuess = 1e-10
    
    # Main calculation loop
    for i in tqdm(range(len(DSortInd)), desc="Calculating field points", disable=not verbose):
        # Call the refactored helper (returns dict)
        res = calculate_equilibrium_fields_at_point(
            csts, bulk_volume_fractions, Di, DSortInd[i], uGuess, dpGuess, grid
        )
        
        # Unpack results using keys
        idx = DSortInd[i]
        
        chiOrEq.flat[idx] = res['chiOr']
        chiElEq.flat[idx] = res['chiEl']
        
        # Static and optical dielectric constants
        epsEq.flat[idx] = 1.0 + res['chiEl'] + res['chiOr']
        epsOpEq.flat[idx] = 1.0 + res['chiEl']
        
        vfTot = res['volume_fractions']
        dp_val = res['dp']

        chi_perp = res['chiOr']

        # Compute chi_parallel from the same local state
        _, chi_par = calculate_orientational_susceptibility_components(csts, vfTot, dp_val)

        chiOrParEq.flat[idx] = chi_par

        # Local field direction from D (consistent with your current scalar constitutive assumption)
        Dx_pt = float(Di['Dx'].flat[idx])
        Dz_pt = float(Di['Dz'].flat[idx])
        Dmag_pt = float(np.hypot(Dx_pt, Dz_pt))
        if Dmag_pt > 1e-14:
            fieldDirX.flat[idx] = Dx_pt / Dmag_pt
            fieldDirZ.flat[idx] = Dz_pt / Dmag_pt
        else:
            fieldDirX.flat[idx] = 0.0
            fieldDirZ.flat[idx] = 0.0

        # Epsilon tensor components in electrode basis
        exx, ezz, exz = eps_tensor_xz_from_chi(Dx_pt, Dz_pt, res['chiEl'], chi_perp, chi_par)
        epsParEq.flat[idx] = exx
        epsPerpEq.flat[idx] = ezz
        epsXZEq.flat[idx] = exz

        dpEq.flat[idx] = res['dp']
        Gmat.flat[idx] = res['G_local']
        
        # Update guesses for next iteration
        uGuess = res['u']
        dpGuess = res['dp']
        
        # Store volume fractions
        for i_solvent, solvent in enumerate(solvents):
            volume_fractions_grids[solvent.name].flat[idx] = vfTot[i_solvent]
    
    # Vacuum correction
    vacCorr = _calculate_vacuum_correction(q[0], q[1], a1, d_nd)
    vacCorrDim = vacCorr * csts['Gvaccoeff']
    
    # Calculate solvation free energy
    kcalbeta = csts["kcalbeta"]
    G_solv = (trapezoid(trapezoid(Gmat, axis=0), axis=0) * grid['eta_gap'] * grid['mu_gap'] - vacCorrDim) / kcalbeta

    fields = {
        'volume_fractions': volume_fractions_grids,
        'Gmat': Gmat,
        'dpEq': dpEq,
        'epsEq': epsEq,
        'epsOpEq': epsOpEq,
        'chiOrEq': chiOrEq,
        'chiElEq': chiElEq,
        'chiOrParEq': chiOrParEq,  # χ_parallel
        'epsParEq': epsParEq,      # ε_xx (parallel to electrode)
        'epsPerpEq': epsPerpEq,    # ε_zz (perpendicular to electrode)
        'epsXZEq': epsXZEq,        # ε_xz
        'fieldDirX': fieldDirX,    # Dx/|D|
        'fieldDirZ': fieldDirZ,    # Dz/|D|
    }

    return G_solv, grid, fields

def calculate_nonequilibrium_fields(solvents, initial_ion, final_ion, bulk_volume_fractions, d, sigma_points=40, tau_points=40, image_charge_alpha: float = -1.0, temperature: float = DEFAULT_TEMP, verbose=True, surface_length=None):
    """Calculate nonequilibrium fields for ion pair"""
                
    _validate_volume_fractions(bulk_volume_fractions)
    
    initial_image_charge = _make_image_charge(initial_ion, image_charge_alpha)
    final_image_charge = _make_image_charge(final_ion, image_charge_alpha)
    ionsR = [initial_ion, initial_image_charge]
    ionsP = [final_ion, final_image_charge]

    # Get solvent properties
    alpha, v, muBar = _make_solvent_arrays(solvents)
    bulk_volume_fractions = np.array(bulk_volume_fractions)
    v_tilde = np.sum(bulk_volume_fractions * v)
    gamma_vec = np.array([s.surface_gamma_kcal for s in solvents], dtype=float)
    ell = _resolve_surface_length(solvents, surface_length)
    if ell is None and np.any(gamma_vec != 0.0):
        raise ValueError("Surface field requested via surface_gamma, but no surface_length was provided.")

    # Get ion properties
    q = np.array([ion.charge for ion in ionsR])
    
    # Scaling
    grid = geometry.construct_bispherical_grid(ionsR[0], ionsR[1], d, sigma_points, tau_points)
    a_tilde = grid['parameters']['a_tilde']
    a1 = grid['parameters']['a1']
    a2 = grid['parameters']['a2']
    d_nd = grid['parameters']['distance_nd']
    f = grid['parameters']['f']
    
    # Constants structure
    csts = _calculate_constants(alpha, v, muBar, q, f, a_tilde, v_tilde, temperature)
    csts["kcalbeta"] = float(constants.calculate_kcalbeta(temperature))
    csts["surface_gamma_kcal"] = gamma_vec
    csts["surface_length_A"] = ell
    
    # Build grid
    sigma = grid['sigma']
    x = grid['x_nd']
    z = grid['z_nd']
    
    # Calculate displacement fields (Initial State / Reactant)
    Dx, Dz, Dmag, Dmag1, Dmag2 = _calculate_displacement_fields(q, grid)
    Di = {
            'x': x, 'z': z, 'Dx': Dx, 'Dz': Dz,
            'Dmag': Dmag, 'Dmag1': Dmag1, 'Dmag2': Dmag2,
            'r1': grid['r1_nd'], 'q1': q[0]
        }
                
    # Calculate displacement fields (Final State / Product)
    qf = [ion.charge for ion in ionsP]
    csts['qf'] = np.array(qf)
    
    Dx_f = qf[0] / grid['r1_nd']**2 * grid['cos1'] + qf[1] / grid['r2_nd']**2 * grid['cos2']
    Dz_f = qf[0] / grid['r1_nd']**2 * grid['sin1'] + qf[1] / grid['r2_nd']**2 * grid['sin2']

    Df = {'Dx': Dx_f, 'Dz': Dz_f}

    # Initialize arrays
    volume_fractions_grids = {
        solvent.name: np.zeros_like(sigma) for solvent in solvents
    }
    
    # Initialize Field Grids
    Gmat = np.zeros_like(sigma)
    dpEq = np.zeros_like(sigma)
    dpEl = np.zeros_like(sigma)
    epsEq = np.zeros_like(sigma)
    epsOpEq = np.zeros_like(sigma)
    chiOrEq = np.zeros_like(sigma)
    chiElEq = np.zeros_like(sigma)
    chiOrParEq = np.zeros_like(sigma)
    epsParEq = np.zeros_like(sigma)
    epsPerpEq = np.zeros_like(sigma)
    epsXZEq = np.zeros_like(sigma)
    fieldDirX = np.zeros_like(sigma)
    fieldDirZ = np.zeros_like(sigma)
    
    # Sort by displacement magnitude
    Dmag_flat = Dmag.flatten()
    DSortInd = np.argsort(Dmag_flat)
    
    dpGuess = 1e-10
    uGuess = 1e-10
    
    # Main calculation loop
    for i in tqdm(range(len(DSortInd)), desc="Calculating field points", disable=not verbose):
        idx = DSortInd[i]
        
        # 1. Solve Equilibrium (Reactant State)
        # Note: We use the helper that now returns a dict
        resEq = calculate_equilibrium_fields_at_point(
            csts, bulk_volume_fractions, Di, idx, uGuess, dpGuess, grid, 1e-4
        )
        
        # Unpack Equilibrium Results
        chiOr = resEq['chiOr']
        chiEl = resEq['chiEl']
        u_val = resEq['u']
        dp_val = resEq['dp']
        vfTot = resEq['volume_fractions']
        
        # Update guesses
        uGuess = u_val
        dpGuess = dp_val
        
        # Store Equilibrium Fields
        chiOrEq.flat[idx] = chiOr
        chiElEq.flat[idx] = chiEl
        dpEq.flat[idx] = dp_val
        epsEq.flat[idx] = 1.0 + chiEl + chiOr
        epsOpEq.flat[idx] = 1.0 + chiEl
        
        _, chi_par = calculate_orientational_susceptibility_components(csts, vfTot, dp_val)
        chiOrParEq.flat[idx] = chi_par

        Dx_pt = float(Di['Dx'].flat[idx])
        Dz_pt = float(Di['Dz'].flat[idx])
        Dmag_pt = float(np.hypot(Dx_pt, Dz_pt))
        if Dmag_pt > 1e-14:
            fieldDirX.flat[idx] = Dx_pt / Dmag_pt
            fieldDirZ.flat[idx] = Dz_pt / Dmag_pt
        else:
            fieldDirX.flat[idx] = 0.0
            fieldDirZ.flat[idx] = 0.0

        exx, ezz, exz = eps_tensor_xz_from_chi(Dx_pt, Dz_pt, chiEl, chiOr, chi_par)
        epsParEq.flat[idx] = exx
        epsPerpEq.flat[idx] = ezz
        epsXZEq.flat[idx] = exz
        
        # Store Volume Fractions
        for i_solvent, solvent in enumerate(solvents):
            volume_fractions_grids[solvent.name].flat[idx] = vfTot[i_solvent]

        # 2. Solve Non-Equilibrium (Product State with Frozen Solvent)
        resNonEq = calculate_nonequilibrium_fields_at_point(
            csts, Di, Df, idx, chiOr, chiEl, dp_val, u_val, vfTot, bulk_volume_fractions, grid
        )
        
        # Store Non-Equilibrium Fields
        Gmat.flat[idx] = resNonEq['G_local']
        dpEl.flat[idx] = resNonEq['dpEl']

    # Vacuum correction (using Product charge)
    vacCorr = _calculate_vacuum_correction(qf[0], qf[1], a1, d_nd)
    vacCorrDim = vacCorr * csts['Gvaccoeff']
    
    kcalbeta = csts["kcalbeta"]
    G_N = (trapezoid(trapezoid(Gmat, axis=0), axis=0) * grid['eta_gap'] * grid['mu_gap'] - vacCorrDim) / kcalbeta

    # Pack fields into dictionary
    fields = {
        'volume_fractions': volume_fractions_grids,
        'Gmat': Gmat,
        'dpEq': dpEq,
        'dpEl': dpEl,
        'epsEq': epsEq,
        'epsOpEq': epsOpEq,
        'chiOrEq': chiOrEq,
        'chiElEq': chiElEq,
        'chiOrParEq': chiOrParEq,
        'epsParEq': epsParEq,
        'epsPerpEq': epsPerpEq,
        'epsXZEq': epsXZEq,
        'fieldDirX': fieldDirX,
        'fieldDirZ': fieldDirZ,
    }

    return G_N, grid, fields

def calculate_reorganization_energy(solvents, ionR, ionP, bulk_volume_fractions, d, sigma_points=40, tau_points=40, image_charge_alpha: float = -1.0, temperature: float = DEFAULT_TEMP, verbose=True, surface_length=None):
    """Calculate reorganization energy for charge transfer"""
    
    _validate_volume_fractions(bulk_volume_fractions)
    
    noneq_ion = components.Ion(charge=ionR.charge, radius=ionP.radius_angstroms, name="noneq_ion")

    # Unpack tuple return: (G_N, grid, fields)
    G_N, _, _ = calculate_nonequilibrium_fields(solvents, noneq_ion, ionP, bulk_volume_fractions, d, sigma_points, tau_points, image_charge_alpha, temperature=temperature, verbose=verbose, surface_length=surface_length)
    
    # Unpack tuple return: (G_P, grid, fields)
    G_P, _, _ = calculate_equilibrium_fields(solvents, ionP, bulk_volume_fractions, d, sigma_points, tau_points, image_charge_alpha, temperature=temperature, verbose=verbose, surface_length=surface_length)

    lambda_reorg = G_N - G_P
    if verbose:
        print(f'G_N = {G_N} kcal/mol')
        print(f'G_P = {G_P} kcal/mol')
        print(f'lambda = {lambda_reorg} kcal/mol')

    return lambda_reorg, G_N, G_P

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
    surface_length=None
):
    """
    Calculate free energy curves for reactant and product states along charge transfer reaction coordinate.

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
    
    # Calculate reference free energies (Equilibrium) - Unpack tuples
    G_R_ref, _, _ = calculate_equilibrium_fields(
        solvents, initial_ion, bulk_volume_fractions, distance,
        sigma_points, tau_points, image_charge_alpha, temperature=temperature, verbose=False, surface_length=surface_length
    )
    
    G_P_ref, _, _ = calculate_equilibrium_fields(
        solvents, final_ion, bulk_volume_fractions, distance,
        sigma_points, tau_points, image_charge_alpha, temperature=temperature, verbose=False, surface_length=surface_length
    )
    
    # Initialize reaction coordinate and free energy arrays
    zeta_vals = np.linspace(zeta_range[0], zeta_range[1], num_points, endpoint=True)
    G_R = np.zeros(num_points)
    G_P = np.zeros(num_points)

    for i, zeta in enumerate(tqdm(zeta_vals, desc="Calculating free energy curves for each zeta", disable=not verbose)):
        # Interpolate charge along reaction coordinate
        intermediate_charge = initial_ion.charge + (final_ion.charge - initial_ion.charge) * zeta
        
        # Create intermediate ion with reactant geometry
        intermediate_ion_R = components.Ion(
            charge=intermediate_charge,
            radius=initial_ion.radius_angstroms
        )
        
        # Create intermediate ion with product geometry
        intermediate_ion_P = components.Ion(
            charge=intermediate_charge,
            radius=final_ion.radius_angstroms
        )
        
        # G_R: Reactant surface (initial geometry, equilibrated to intermediate charge)
        # Unpack tuple from non-equilibrium calculation
        val_R, _, _ = calculate_nonequilibrium_fields(
            solvents, intermediate_ion_R, initial_ion, bulk_volume_fractions, distance,
            sigma_points, tau_points, image_charge_alpha, temperature=temperature, verbose=False, surface_length=surface_length
        )
        G_R[i] = val_R - G_R_ref
        
        # G_P: Product surface (final geometry, equilibrated to intermediate charge)
        # Unpack tuple from non-equilibrium calculation
        val_P, _, _ = calculate_nonequilibrium_fields(
            solvents, intermediate_ion_P, final_ion, bulk_volume_fractions, distance,
            sigma_points, tau_points, image_charge_alpha, temperature=temperature, verbose=False, surface_length=surface_length
        )
        G_P[i] = val_P - G_P_ref
    
    # Apply overpotential shift
    delta_G_diff = overpotential
    
    min_G_R = np.min(G_R)
    min_G_P = np.min(G_P)
    
    # shift both curves so that their minima are at zero
    G_R -= min_G_R
    G_P -= min_G_P
    
    # then, shift G_P so that the difference between minima is delta_G_diff
    G_P += delta_G_diff

    if verbose:
        print(f"\nFree energy curve calculation complete")
        idx_0 = np.argmin(np.abs(zeta_vals))
        idx_1 = np.argmin(np.abs(zeta_vals - 1.0))
        print(f"G_R(zeta=0) = {G_R[idx_0]:.2f} kcal/mol (should be ~0)")
        print(f"G_P(zeta=1) = {G_P[idx_1]:.2f} kcal/mol")
        
        # Find crossing point if curves cross
        for i in range(len(zeta_vals) - 1):
            if (G_R[i] - G_P[i]) * (G_R[i+1] - G_P[i+1]) < 0:
                # Linear interpolation to find crossing
                zeta_cross = zeta_vals[i] + (zeta_vals[i+1] - zeta_vals[i]) * \
                    (G_P[i] - G_R[i]) / ((G_R[i+1] - G_P[i+1]) - (G_R[i] - G_P[i]))
                G_cross = G_R[i] + (G_R[i+1] - G_R[i]) * (zeta_cross - zeta_vals[i]) / \
                    (zeta_vals[i+1] - zeta_vals[i])
                print(f"Curves cross at zeta ≈ {zeta_cross:.3f}, G ≈ {G_cross:.2f} kcal/mol")
                break
    
    return zeta_vals, G_R, G_P
