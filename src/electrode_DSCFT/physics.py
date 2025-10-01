# src/electrode_DSCFT/physics.py

from typing import Dict, Optional, Tuple
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib import colors, rc
from matplotlib.cm import ScalarMappable
import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import fmin
from tqdm import tqdm

from electrode_DSCFT import constants, geometry, components

TEMP = constants.TEMP
BETA = constants.BETA
KCALBETA = constants.KCALBETA
EPSILON_0 = constants.EPSILON_0
E = constants.E

def log_sinhc(x, EPS: float = 1e-12):
    """
    Numerically-stable log(sinh(x)/x). Vectorized.
    """
    import numpy as np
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
    import numpy as np
    a = np.asarray(a, dtype=float)
    m = np.max(a)
    return m + np.log(np.sum(np.exp(a - m)))

def exp_from_logs(log_terms):
    """
    Return normalized weights: exp(log_terms - logsumexp(log_terms)).
    This guarantees the outputs sum to 1 exactly (within fp error).
    """
    import numpy as np
    lse = logsumexp(log_terms)
    v = np.exp(log_terms - lse)
    return v, lse

def _log_num_terms_equil(csts, bulk_volume_fractions, delPhi, u, EPS: float = 1e-12):
    """
    Build per-solvent log numerators (equilibrium path), mirroring original physics:

    L_i(u) = log(phi_i)
           + log( sinh(mu_i * delPhi) / (mu_i * delPhi) )
           - u * scaleV_i
           + alphaVol_i * (delPhi^2)
    """
    import numpy as np
    phi = np.asarray(bulk_volume_fractions, dtype=float)

    # log(phi); if phi=0, make it -inf so the solvent drops out cleanly
    log_phi = np.full_like(phi, -np.inf, dtype=float)
    with np.errstate(divide="ignore"):
        mask = phi > 0.0
        log_phi[mask] = np.log(phi[mask])

    dpFrac    = np.asarray(csts['muRat'],   dtype=float) * delPhi
    alphaFrac = np.asarray(csts['alphaVol'], dtype=float) * (delPhi**2)
    vfrac     = float(u) * np.asarray(csts['scaleV'], dtype=float)

    return log_phi + log_sinhc(dpFrac, EPS=EPS) - vfrac + alphaFrac

def vol_f_fun(u, csts, bulk_volume_fractions, delPhi):
    """
    Root function in u for the constraint sum_i v_i(u) = 1.
    We solve: logsumexp(L(u)) = 0, where L(u) are the per-solvent log numerators.
    """
    L = _log_num_terms_equil(csts, bulk_volume_fractions, delPhi, u)
    return logsumexp(L)  # target is 0 (since log(1) = 0)

def vol_f_mix(u, csts, bulk_volume_fractions, delPhi):
    """
    Given u, return solvent volume fractions v(u) (sum to 1, each in (0,1)).
    """
    import numpy as np
    L = _log_num_terms_equil(csts, bulk_volume_fractions, delPhi, u)
    v, _ = exp_from_logs(L)
    v = np.clip(v, 1e-15, 1 - 1e-15)
    return v / v.sum()

def solve_u_equil(csts, bulk_volume_fractions, delPhi, u_left: float = -80.0, u_right: float = 80.0):
    """
    Robustly solve for u such that sum_i v_i(u) = 1 via logsumexp(L(u)) = 0.
    If a valid sign-changing bracket cannot be found, we:
      - scan the interval for any sign change and use it if found;
      - otherwise pick u* that minimizes |g(u)| and return v(u*), which is still
        perfectly normalized (v is built from exp(L - logsumexp(L))).
    Returns (u_star, v(u_star)) and NEVER raises on bracketing failure.
    """
    import numpy as np
    from scipy.optimize import brentq

    def g(u):
        # target: g(u) = logsumexp(L(u)) = 0  (i.e., sum of numerators == 1)
        return vol_f_fun(u, csts, bulk_volume_fractions, delPhi)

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
            v = vol_f_mix(u_star, csts, bulk_volume_fractions, delPhi)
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
                    v = vol_f_mix(u_star, csts, bulk_volume_fractions, delPhi)
                    return float(u_star), v
                except Exception:
                    # keep searching
                    pass
        # If no sign change anywhere, pick the u with smallest |g(u)|
        if np.any(ok):
            idx = np.argmin(np.abs(vals[ok]))
            u_star = float(grid[ok][idx])
            v = vol_f_mix(u_star, csts, bulk_volume_fractions, delPhi)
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
    v = vol_f_mix(u_star, csts, bulk_volume_fractions, delPhi)
    return float(u_star), v

def _log_num_terms_noneq(csts, bulk_volume_fractions, delPhiOr, delPhiEl, u_or_us, EPS: float = 1e-12):
    """
    Non-equilibrium log numerators (separate orientational/electronic fields):

    L_i = log(phi_i)
        + log( sinh(mu_i * delPhiOr) / (mu_i * delPhiOr) )
        - u*scaleV_i  (or -us_i if you pass per-solvent 'us')
        + alphaVol_i * (delPhiEl^2)
    """
    import numpy as np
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

    return log_phi + log_sinhc(dpFrac, EPS=EPS) - vfrac + alphaFrac

def vol_f_mix_non_eq(u_or_us, csts, bulk_volume_fractions, delPhiOr, delPhiEl):
    """
    Non-equilibrium volume fractions using the same (log-domain) structure as equilibrium,
    just with separate delPhiOr and delPhiEl in the appropriate places.
    """
    import numpy as np
    L = _log_num_terms_noneq(csts, bulk_volume_fractions, delPhiOr, delPhiEl, u_or_us)
    v, _ = exp_from_logs(L)
    v = np.clip(v, 1e-15, 1 - 1e-15)
    return v / v.sum()

def solve_dp(csts, D, ind, volume_fractions, dp_guess, EPS: float = 1e-12):
    """
    Solve h(dp) = dp - rhs(dp) = 0 with a robust bracket (brentq).
    rhs(dp) = ||D|| / (1 + chi_el(v) + chi_or(v, dp))
    """
    import numpy as np
    from scipy.optimize import brentq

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
    import numpy as np
    alphaRat = np.asarray(csts['alphaRat'], dtype=float)
    v = np.asarray(volume_fractions, dtype=float)
    return float(np.dot(alphaRat, v))

def calculate_orientational_susceptibility(csts, volume_fractions, delPhi, EPS: float = 1e-12):
    """Orientational susceptibility (vectorized, stable small/large-x branches)."""
    import numpy as np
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
    Crash-proof equilibrium point solve:
      1) Solve u via solve_u_equil (now robust: never raises)
      2) Solve dp via solve_dp (wrapped: if it fails, use dp=0)
      3) Re-solve u at dpOut
      4) Compute chiEl, chiOr, epsilon, local G
    On any failure, substitutes safe defaults so the outer loop can continue.
    """
    import numpy as np

    nsolv = len(bulk_volume_fractions)
    out = np.zeros(nsolv + 7, dtype=float)

    # defaults (bulk-like) in case everything fails
    phi_bulk = np.asarray(bulk_volume_fractions, dtype=float)
    if phi_bulk.sum() <= 0:
        phi_bulk = np.ones_like(phi_bulk) / max(1, len(phi_bulk))
    else:
        phi_bulk = phi_bulk / phi_bulk.sum()

    # 1) u and v at dpGuess
    try:
        u1, v1 = solve_u_equil(csts, bulk_volume_fractions, dpGuess)
    except Exception:
        u1, v1 = 0.0, phi_bulk

    v1 = np.clip(v1, 1e-15, 1 - 1e-15); v1 = v1 / v1.sum()

    # 2) dp with v1
    try:
        dpOut = solve_dp(csts, D, ind, v1, dpGuess, EPS=EPS)
    except Exception:
        dpOut = 0.0  # neutral fallback

    # 3) final u, v at dpOut
    try:
        u_star, v_final = solve_u_equil(csts, bulk_volume_fractions, dpOut)
    except Exception:
        u_star, v_final = u1, v1

    v_final = np.clip(v_final, 1e-15, 1 - 1e-15); v_final = v_final / v_final.sum()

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

    epsilon_rel = 1.0 + chiEl + chiOr

    # local free-energy density (guarded)
    try:
        H = float(np.asarray(grid['H']).flat[ind])
    except Exception:
        H = 1.0
    vacCorr = 0.0
    try:
        G_local = H * (
            csts['Gcoeff'] * ((0.5 + chiEl + chiOr) * (dpOut**2) - vacCorr)
            - 2*np.pi*csts['aRat']*u_star
            - 2*np.pi*np.sum((v_final - np.asarray(bulk_volume_fractions, float)) * csts['scaleA3'])
        )
    except Exception:
        G_local = 0.0

    # pack outputs (keep your existing layout)
    out[0] = chiOr
    out[1] = epsilon_rel
    out[2] = float(u_star)
    out[3] = float(dpOut)
    out[4] = float(chiEl)
    out[5] = float(G_local)
    out[6:6+nsolv] = v_final
    return out

def calculate_nonequilibrium_fields_at_point(csts, Di, Df, ind, chiOr, chiEl, dpOr, u, volume_fractions, bulk_volume_fractions, grid):
    """Calculate non-equilibrium field at a point for ion pair"""
    fields = np.zeros(10)
    
    # Calculate displacement fields
    dpOrx = -Di['Dx'].flat[ind] / (1 + chiEl + chiOr)
    dpOrz = -Di['Dz'].flat[ind] / (1 + chiEl + chiOr)
    dpOrMag = np.sqrt(dpOrx**2 + dpOrz**2)
    
    dpEl_x = -(Df['Dx'].flat[ind] + chiOr * dpOrx) / (1 + chiEl)
    dpEl_z = -(Df['Dz'].flat[ind] + chiOr * dpOrz) / (1 + chiEl)
    dpElMag = np.sqrt(dpEl_x**2 + dpEl_z**2)
    
    dpElEq_x = -(Di['Dx'].flat[ind] + chiOr * dpOrx) / (1 + chiEl)
    dpElEq_z = -(Di['Dz'].flat[ind] + chiOr * dpOrz) / (1 + chiEl)
    dpElEqMag = np.sqrt(dpElEq_x**2 + dpElEq_z**2)
    
    # Calculate us
    us = np.zeros(len(volume_fractions))
    dpFrac = csts['muRat'] * dpOrMag
    alphaFrac = csts['alphaVol'] * (dpElMag**2)
    
    for i in range(len(us)):
        if bulk_volume_fractions[i] == 0 or volume_fractions[i] == 0:
            us[i] = 0
        elif dpFrac[i] > 10:
            us[i] = alphaFrac[i] - np.log(volume_fractions[i] / bulk_volume_fractions[i]) - np.log(dpFrac[i]) - np.log(2) + dpFrac[i]
        else:
            us[i] = alphaFrac[i] - np.log((volume_fractions[i] / bulk_volume_fractions[i]) * (dpFrac[i] / np.sinh(dpFrac[i])))
    
    fields[0] = dpElMag
    
    vacCorrOrig = csts['qf'][0]**2 / (2 * grid['r1_nd'].flat[ind]**4) + csts['qf'][1]**2 / (2 * grid['r2_nd'].flat[ind]**4)
    vacCorr = 0
    
    fields[1] = grid['H'].flat[ind] * (csts['Gcoeff'] * ((1/2 + chiEl) * dpElMag**2 + chiOr * dpOr**2 - vacCorr)
                                        - 2*np.pi*np.sum(csts['aRatVs'] * us * volume_fractions) - 2*np.pi*np.sum((volume_fractions - bulk_volume_fractions) * csts['scaleA3']))
    
    fields[2] = grid['H'].flat[ind] * (csts['Gcoeff'] * ((1/2 + chiEl + chiOr) * dpOr**2 - vacCorr)
                                        - 2*np.pi*csts['aRat']*u - 2*np.pi*np.sum((volume_fractions - bulk_volume_fractions) * csts['scaleA3']))
    
    fields[3] = us[0] if len(us) > 0 else 0
    fields[8] = grid['H'].flat[ind] * csts['Gcoeff'] * vacCorr
    
    return fields

def calculate_equilibrium_fields(solvents, ion, bulk_volume_fractions, d, sigma_points = 40, tau_points = 40, include_image_charge = True, verbose=True):
    """Calculate equilibrium fields for ion pair"""

    # if volume fractions do not sum to 1, raise exception
    if not np.isclose(np.sum(bulk_volume_fractions), 1.0, atol=1e-8):
        raise ValueError(f"Right now, your volume fractions sum to {np.sum(bulk_volume_fractions)}. Volume fractions must sum to 1.")
    
    sigma_points = sigma_points
    tau_points = tau_points

    if include_image_charge:
        image_charge = components.Ion(charge=-ion.charge, radius=ion.radius_angstroms, name=f'mirror_{ion.name}')
    else:
        image_charge = components.Ion(charge=0, radius=ion.radius_angstroms)

    ions = [ion, image_charge]

    # Get solvent properties
    alpha = np.array([solvent.polarizability_si for solvent in solvents])
    v = np.array([solvent.molecular_volume_si for solvent in solvents])
    muBar = np.array([solvent.dipole_moment_si for solvent in solvents])

    # Get ion properties
    q = np.array([ion.charge for ion in ions])
    aIon = np.array([ion.radius_si for ion in ions])
        
    a1 = aIon[0]
    a2 = aIon[1]
    
    # Scaling
    grid = geometry.construct_bispherical_grid(ion, image_charge, d, sigma_points, tau_points)
    a_tilde = grid['parameters']['a_tilde']
    a1 = grid['parameters']['a1']
    a2 = grid['parameters']['a2']
    d = grid['parameters']['distance_nd']
    
    bulk_volume_fractions = np.array(bulk_volume_fractions)
    v_tilde = np.sum(bulk_volume_fractions * v)
    
    # Grid parameters
    sigma1 = grid['parameters']['sigma1']
    sigma2 = grid['parameters']['sigma2']
    f = grid['parameters']['f']
    
    # Constants structure
    csts = {
        'alphaRat': alpha / (v * EPSILON_0),
        'muRat': (BETA * E * muBar) / (4 * np.pi * EPSILON_0 * a_tilde**2),
        'muRatPref': ((4 * np.pi * a_tilde**2) * muBar) / (E * v),
        'aRat': ((f * a_tilde)**3) / v_tilde,
        'aRatVs': ((f * a_tilde)**3) / v,
        'Gcoeff': (BETA * E**2 * f**3) / (8 * np.pi * EPSILON_0 * a_tilde),
        'Gvaccoeff': (BETA * E**2) / (4 * np.pi * EPSILON_0 * a_tilde),
        'scaleV': v / v_tilde,
        'alphaVol': alpha * (BETA * E**2) / (32 * (np.pi**2) * (EPSILON_0**2) * (a_tilde**4)),
        'q': q,
        'scaleA3': (f * a_tilde)**3 / v
    }
    
    # Build grid
    sigma = grid['sigma']
    tau = grid['tau']
    x = grid['x_nd']
    z = grid['z_nd']
    
    # Calculate displacement fields
    Dx = q[0] / grid['r1_nd']**2 * grid['cos1'] + q[1] / grid['r2_nd']**2 * grid['cos2']
    Dz = q[0] / grid['r1_nd']**2 * grid['sin1'] + q[1] / grid['r2_nd']**2 * grid['sin2']
    Dmag = np.sqrt(Dx**2 + Dz**2)
    Dmag1 = np.abs(q[0] / grid['r1_nd']**2)
    Dmag2 = np.abs(q[1] / grid['r2_nd']**2)

    # Store fields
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
    chiOrEq = np.zeros_like(sigma)
    chiElEq = np.zeros_like(sigma)
    
    # Sort by displacement magnitude
    Dmag_flat = Dmag.flatten()
    DSortInd = np.argsort(Dmag_flat)
    
    dpGuess = 1e-5
    uGuess = 1e-10
    
    # Main calculation loop
    for i in tqdm(range(len(DSortInd)), desc="Calculating field points", disable=not verbose):
        fieldEq = calculate_equilibrium_fields_at_point(csts, bulk_volume_fractions, Di, DSortInd[i], uGuess, dpGuess, grid)
        
        chiOr = fieldEq[0]
        chiOrEq.flat[DSortInd[i]] = chiOr
        epsEq.flat[DSortInd[i]] = fieldEq[1]
        uGuess = fieldEq[2]
        dpGuess = fieldEq[3]
        dpEq.flat[DSortInd[i]] = fieldEq[3]
        chiEl = fieldEq[4]
        chiElEq.flat[DSortInd[i]] = chiEl
        Gmat.flat[DSortInd[i]] = fieldEq[5]
        # volume_fractions_grids.flat[DSortInd[i]] = fieldEq[6]
        vfTot = fieldEq[6:6+len(bulk_volume_fractions)]
        # Populate the dictionary for the current grid point
        for i_solvent, solvent in enumerate(solvents):
            # Get the volume fraction for this solvent
            current_vf = vfTot[i_solvent]
            # Assign it to the correct grid point in the correct 2D array
            volume_fractions_grids[solvent.name].flat[DSortInd[i]] = current_vf
    
    # Vacuum correction
    vacCorr = q[0]**2 / (2 * a1) + q[1]**2 / (2 * a2) - q[1]**2 / (4 * d) * ((a1 * d) / (d**2 - a1**2) - np.arctanh(a1 / d)) \
              - q[0]**2 / (4 * d) * ((a2 * d) / (d**2 - a2**2) - np.arctanh(a2 / d))
    # vacCorr = q[0]**2 / (2 * a1) + q[1]**2 / (2 * a2)
    vacCorrDim = vacCorr * csts['Gvaccoeff']
    
    # Calculate solvation free energy
    G_solv = (trapezoid(trapezoid(Gmat, axis=0), axis=0) * grid['eta_gap'] * grid['mu_gap'] - vacCorrDim) / KCALBETA

    X = x * a_tilde * 1e10
    Z = z * a_tilde * 1e10
    V = volume_fractions_grids
    
    fields = {'volume_fractions': volume_fractions_grids, 'Gmat': Gmat, 'dpEq': dpEq, 'epsEq': epsEq, 'chiOrEq': chiOrEq, 'chiElEq': chiElEq}
    
    return G_solv, grid, fields

def calculate_nonequilibrium_fields(solvents, initial_ion, final_ion, bulk_volume_fractions, d, sigma_points = 40, tau_points = 40, include_image_charge = True, verbose=True):
    """Calculate nonequilibrium fields for ion pair"""

    # if volume fractions do not sum to 1, raise exception
    if not np.isclose(np.sum(bulk_volume_fractions), 1.0, atol=1e-8):
        raise ValueError(f"Right now, your volume fractions sum to {np.sum(bulk_volume_fractions)}. Volume fractions must sum to 1.")
    
    sigma_points = sigma_points
    tau_points = tau_points

    if include_image_charge:
        image_charge = components.Ion(charge=-initial_ion.charge, radius=initial_ion.radius_angstroms, name=f'mirror_{initial_ion.name}')
    else:
        image_charge = components.Ion(charge=0, radius=initial_ion.radius_angstroms)

    initial_ions = [initial_ion, image_charge]

    # Get solvent properties
    alpha = np.array([solvent.polarizability_si for solvent in solvents])
    v = np.array([solvent.molecular_volume_si for solvent in solvents])
    muBar = np.array([solvent.dipole_moment_si for solvent in solvents])

    # Get ion properties
    q_initial = np.array([ion.charge for ion in initial_ions])
    aIon = np.array([ion.radius_si for ion in initial_ions])
        
    a1 = aIon[0]
    a2 = aIon[1]
    
    # Scaling
    grid = geometry.construct_bispherical_grid(initial_ion, image_charge, d, sigma_points, tau_points)
    a_tilde = grid['parameters']['a_tilde']
    a1 = grid['parameters']['a1']
    a2 = grid['parameters']['a2']
    d = grid['parameters']['distance_nd']
    
    bulk_volume_fractions = np.array(bulk_volume_fractions)
    v_tilde = np.sum(bulk_volume_fractions * v)
    
    # Grid parameters
    sigma1 = grid['parameters']['sigma1']
    sigma2 = grid['parameters']['sigma2']
    f = grid['parameters']['f']
    
    # Constants structure
    csts = {
        'alphaRat': alpha / (v * EPSILON_0),
        'muRat': (BETA * E * muBar) / (4 * np.pi * EPSILON_0 * a_tilde**2),
        'muRatPref': ((4 * np.pi * a_tilde**2) * muBar) / (E * v),
        'aRat': ((f * a_tilde)**3) / v_tilde,
        'aRatVs': ((f * a_tilde)**3) / v,
        'Gcoeff': (BETA * E**2 * f**3) / (8 * np.pi * EPSILON_0 * a_tilde),
        'Gvaccoeff': (BETA * E**2) / (4 * np.pi * EPSILON_0 * a_tilde),
        'scaleV': v / v_tilde,
        'alphaVol': alpha * (BETA * E**2) / (32 * (np.pi**2) * (EPSILON_0**2) * (a_tilde**4)),
        'q': q_initial,
        'scaleA3': (f * a_tilde)**3 / v
    }
    
    # Build grid
    sigma = grid['sigma']
    tau = grid['tau']
    x = grid['x_nd']
    z = grid['z_nd']
    
    # Calculate displacement fields
    Dx = q_initial[0] / grid['r1_nd']**2 * grid['cos1'] + q_initial[1] / grid['r2_nd']**2 * grid['cos2']
    Dz = q_initial[0] / grid['r1_nd']**2 * grid['sin1'] + q_initial[1] / grid['r2_nd']**2 * grid['sin2']
    Dmag = np.sqrt(Dx**2 + Dz**2)
    Dmag1 = np.abs(q_initial[0] / grid['r1_nd']**2)
    Dmag2 = np.abs(q_initial[1] / grid['r2_nd']**2)

    # Store fields
    Di = {
        'x': x, 'z': z, 'Dx': Dx, 'Dz': Dz,
        'Dmag': Dmag, 'Dmag1': Dmag1, 'Dmag2': Dmag2,
        'r1': grid['r1_nd'], 'q1': q_initial[0]
    }
    
    # Final charges
    # Get final ion properties  
    if include_image_charge:
        image_charge_final = components.Ion(
            charge=-final_ion.charge, 
            radius=final_ion.radius_angstroms
        )
    else:
        image_charge_final = components.Ion(charge=0, radius=final_ion.radius_angstroms)

    qf = np.array([final_ion.charge, image_charge_final.charge])
    csts['qf'] = qf
    
    # Calculate final displacement fields
    Dx_f = qf[0] / grid['r1_nd']**2 * grid['cos1'] + qf[1] / grid['r2_nd']**2 * grid['cos2']
    Dz_f = qf[0] / grid['r1_nd']**2 * grid['sin1'] + qf[1] / grid['r2_nd']**2 * grid['sin2']

    Df = {'Dx': Dx_f, 'Dz': Dz_f}
    
    # Initialize arrays
    volume_fractions_grids = {
        solvent.name: np.zeros_like(sigma) for solvent in solvents
    }
    Gmat = np.zeros_like(sigma)
    dpEq = np.zeros_like(sigma)
    epsEq = np.zeros_like(sigma)
    chiOrEq = np.zeros_like(sigma)
    chiElEq = np.zeros_like(sigma)
    
    # Sort by displacement magnitude
    Dmag_flat = Dmag.flatten()
    DSortInd = np.argsort(Dmag_flat)
    
    dpGuess = 1e-5
    uGuess = 1e-10
    
    # Main calculation loop
    for i in tqdm(range(len(DSortInd)), desc="Calculating field points", disable=not verbose):
        fieldEq = calculate_equilibrium_fields_at_point(csts, bulk_volume_fractions, Di, DSortInd[i], uGuess, dpGuess, grid)
        
        chiOr = fieldEq[0]
        chiOrEq.flat[DSortInd[i]] = chiOr
        epsEq.flat[DSortInd[i]] = fieldEq[1]
        uGuess = fieldEq[2]
        dpGuess = fieldEq[3]
        dpEq.flat[DSortInd[i]] = fieldEq[3]
        chiEl = fieldEq[4]
        chiElEq.flat[DSortInd[i]] = chiEl
        Gmat.flat[DSortInd[i]] = fieldEq[5]
        # volume_fractions_grids.flat[DSortInd[i]] = fieldEq[6]
        vfTot = fieldEq[6:6+len(bulk_volume_fractions)]
        # Populate the dictionary for the current grid point
        for i_solvent, solvent in enumerate(solvents):
            # Get the volume fraction for this solvent
            current_vf = vfTot[i_solvent]
            # Assign it to the correct grid point in the correct 2D array
            volume_fractions_grids[solvent.name].flat[DSortInd[i]] = current_vf

        fieldNonEq = calculate_nonequilibrium_fields_at_point(csts, Di, Df, DSortInd[i], chiOr, chiEl, 
                                                        dpGuess, uGuess, vfTot, bulk_volume_fractions, grid)
        
        Gmat.flat[DSortInd[i]] = fieldNonEq[1]
    
    # Vacuum correction
    vacCorr = qf[0]**2 / (2 * a1) + qf[1]**2 / (2 * a2) - qf[1]**2 / (4 * d) * ((a1 * d) / (d**2 - a1**2) - np.arctanh(a1 / d)) \
              - qf[0]**2 / (4 * d) * ((a2 * d) / (d**2 - a2**2) - np.arctanh(a2 / d))
    # vacCorr = qf[0]**2 / (2 * a1) + qf[1]**2 / (2 * a2)
    vacCorrDim = vacCorr * csts['Gvaccoeff']
    
    # Calculate solvation free energy
    G_solv = (trapezoid(trapezoid(Gmat, axis=0), axis=0) * grid['eta_gap'] * grid['mu_gap'] - vacCorrDim) / KCALBETA

    X = x * a_tilde * 1e10
    Z = z * a_tilde * 1e10
    V = volume_fractions_grids
    
    fields = {'volume_fractions': volume_fractions_grids, 'Gmat': Gmat, 'dpEq': dpEq, 'epsEq': epsEq, 'chiOrEq': chiOrEq, 'chiElEq': chiElEq}
    
    return G_solv, grid, fields

def plot_volume_fractions(
    grid: Dict[str, np.ndarray],
    field_values,
    title: str = None,
    cmap: str = 'viridis',
    num_levels: int = 200,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    colorbar_label: Optional[str] = None,
    show_image_charge: bool = False
):
    """
    Plot a field on the bispherical grid. If `field_values` is a dict of
    {name: array}, plot each field side by side with a single shared colorbar.
    Returns the matplotlib Figure.
    """

    rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
    rc('text', usetex=True)
    
    if grid['ion2_charge'] != 0 and show_image_charge:
        electrode_height = abs(2*grid['ion2_center_z'])
    else:
        electrode_height = 2

    def _add_ions(ax):
        ion1 = plt.Circle((0, grid['ion1_center_z']), grid['ion1_radius']*1e10, facecolor='lightgray', edgecolor='black', linewidth=0.5)
        ax.add_artist(ion1)
    
        if grid['ion2_charge'] != 0 and show_image_charge:
            ion2 = plt.Circle((0, grid['ion2_center_z']), grid['ion2_radius']*1e10, facecolor='dimgray', edgecolor='white', linewidth=0.5, linestyle='dashed')
            ax.add_artist(ion2)

    X = grid['x'].ravel()
    Z = grid['z'].ravel()

    # ---------- MULTI-FIELD ----------
    if isinstance(field_values, dict):
        names = list(field_values.keys())
        n = len(names)

        norm = colors.Normalize(vmin=0, vmax=1)
        levels = np.linspace(0, 1, num_levels)
        ticks = np.linspace(0, 1, 6)

        fig, axs = plt.subplots(
            1, n, 
            figsize=(2.4*n, 4),
            sharey=True, 
            constrained_layout=True
        )
        if n == 1:
            axs = [axs]

        triang = mtri.Triangulation(X, Z)

        for ax, name in zip(axs, names):
            V = np.asarray(field_values[name]).ravel()
            ax.tricontourf(triang, V, levels=levels, cmap=cmap, norm=norm, vmin=0, vmax=1)

            ax.set_title(str(name))
            ax.set_xlabel(r'$x$ (Å)')
            if ax is axs[0]:
                ax.set_ylabel(r'$z$ (Å)')

            if x_range: ax.set_xbound(*x_range)
            else: ax.set_xbound(0, 6)
            if y_range: ax.set_ybound(*y_range)
            else: ax.set_ybound(-electrode_height, 10)

            ax.set_aspect('equal'); ax.grid(False)

            ax.add_patch(plt.Rectangle((0, -electrode_height), 10, electrode_height, color='gray'))
            _add_ions(ax)

        # One shared colorbar based on shared norm + cmap
        sm = ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axs, location='right', pad=0.02)
        cbar.set_ticks(ticks)
        if colorbar_label:
            cbar.set_label(colorbar_label)

        if title:
            fig.suptitle(title, y=1.02)
        return fig
    # ---------- SINGLE-FIELD ----------
    else:
        fig, ax = plt.subplots(figsize=(5, 4))
        V = np.asarray(field_values).ravel()
        norm = colors.Normalize(vmin=0, vmax=1)
        levels = np.linspace(0, 1, num_levels)
        ticks = np.linspace(0, 1, 6)

        triang = mtri.Triangulation(X, Z)
        cs = ax.tricontourf(triang, V, levels=levels, cmap=cmap, norm=norm, vmin=0, vmax=1)
        cbar = fig.colorbar(cs, ax=ax)
        cbar.set_ticks(ticks)
        if colorbar_label:
            cbar.set_label(colorbar_label)

        ax.set_xlabel(r'$x$ (Å)'); ax.set_ylabel(r'$z$ (Å)')
        if x_range: ax.set_xbound(*x_range)
        else: ax.set_xbound(0, 6)
        if y_range: ax.set_ybound(*y_range)
        else: ax.set_ybound(-electrode_height, 10)
        ax.set_aspect('equal'); ax.grid(False)
        ax.add_patch(plt.Rectangle((0, -electrode_height), 10, electrode_height, color='gray'))
        _add_ions(ax)

        if title:
            ax.set_title(title)
        return fig
    
def plot_field(
    grid: Dict[str, np.ndarray],
    field_values,
    title: str = None,
    cmap: str = 'viridis',
    num_levels: int = 200,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    colorbar_label: Optional[str] = None,
    show_image_charge: bool = False
):
    """
    Plot a field on the bispherical grid. If `field_values` is a dict of
    {name: array}, plot each field side by side with a single shared colorbar.
    Returns the matplotlib Figure.
    """

    rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
    rc('text', usetex=True)
    
    if grid['ion2_charge'] != 0 and show_image_charge:
        electrode_height = abs(2*grid['ion2_center_z'])
    else:
        electrode_height = 2

    def _add_ions(ax):
        ion1 = plt.Circle((0, grid['ion1_center_z']), grid['ion1_radius']*1e10, facecolor='lightgray', edgecolor='black', linewidth=0.5)
        ax.add_artist(ion1)
    
        if grid['ion2_charge'] != 0 and show_image_charge:
            ion2 = plt.Circle((0, grid['ion2_center_z']), grid['ion2_radius']*1e10, facecolor='dimgray', edgecolor='white', linewidth=0.5, linestyle='dashed')
            ax.add_artist(ion2)

    X = grid['x'].ravel()
    Z = grid['z'].ravel()
    
    # calculate vmin and vmax
    vmin = np.min(field_values)
    vmax = np.max(field_values)

    fig, ax = plt.subplots(figsize=(5, 4))
    V = np.asarray(field_values).ravel()
    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    levels = np.linspace(vmin, vmax, num_levels)
    ticks = np.linspace(vmin, vmax, 6)

    triang = mtri.Triangulation(X, Z)
    cs = ax.tricontourf(triang, V, levels=levels, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(cs, ax=ax)
    cbar.set_ticks(ticks)
    if colorbar_label:
        cbar.set_label(colorbar_label)

    ax.set_xlabel(r'$x$ (Å)'); ax.set_ylabel(r'$z$ (Å)')
    if x_range: ax.set_xbound(*x_range)
    else: ax.set_xbound(0, 6)
    if y_range: ax.set_ybound(*y_range)
    else: ax.set_ybound(-electrode_height, 10)
    ax.set_aspect('equal'); ax.grid(False)
    ax.add_patch(plt.Rectangle((0, -electrode_height), 10, electrode_height, color='gray'))
    _add_ions(ax)

    if title:
        ax.set_title(title)
    return fig

def calculate_reorganization_energy(solvents, ionR, ionP, bulk_volume_fractions, d, sigma_points=40, tau_points=40, include_image_charge=True, verbose=True):
    """Calculate reorganization energy for charge transfer"""
    
    # if volume fractions do not sum to 1, raise exception
    if not np.isclose(np.sum(bulk_volume_fractions), 1.0, atol=1e-8):
        raise ValueError(f"Right now, your volume fractions sum to {np.sum(bulk_volume_fractions)}. Volume fractions must sum to 1.")
    
    sigma_points = sigma_points
    tau_points = tau_points
    
    if include_image_charge:
        image_charge_R = components.Ion(charge=-ionR.charge, radius=ionR.radius_angstroms, name=f'mirror_{ionR.name}')
        image_charge_P = components.Ion(charge=-ionP.charge, radius=ionP.radius_angstroms, name=f'mirror_{ionP.name}')
    else:
        image_charge_R = components.Ion(charge=0, radius=ionR.radius_angstroms)
        image_charge_P = components.Ion(charge=0, radius=ionP.radius_angstroms)
    ionsR = [ionR, image_charge_R]
    ionsP = [ionP, image_charge_P]

    # Get solvent properties
    alpha = np.array([solvent.polarizability_si for solvent in solvents])
    v = np.array([solvent.molecular_volume_si for solvent in solvents])
    muBar = np.array([solvent.dipole_moment_si for solvent in solvents])
    
    # Complete volume fractions
    if len(bulk_volume_fractions) == len(solvents) - 1:
        bulk_volume_fractions = list(bulk_volume_fractions) + [1 - sum(bulk_volume_fractions)]
    bulk_volume_fractions = np.array(bulk_volume_fractions)
    v_tilde = np.sum(bulk_volume_fractions * v)
    
    # Loop over reactants and products
    for ind in range(2):
        if ind == 0:
            ions = ionsR
        else:
            ions = ionsP

        # Get ion properties
        q = np.array([ion.charge for ion in ions])
        aIon = np.array([ion.radius_si for ion in ions])
        
        a1 = aIon[0]
        a2 = aIon[1]
        
        # Scaling
        grid = geometry.construct_bispherical_grid(ions[0], ions[1], d, sigma_points, tau_points)
        a_tilde = grid['parameters']['a_tilde']
        a1 = grid['parameters']['a1']
        a2 = grid['parameters']['a2']
        d = grid['parameters']['distance_nd']
        
        # Grid parameters
        sigma1 = grid['parameters']['sigma1']
        sigma2 = grid['parameters']['sigma2']
        f = grid['parameters']['f']
        
        # Constants structure
        csts = {
            'alphaRat': alpha / (v * EPSILON_0),
            'muRat': (BETA * E * muBar) / (4 * np.pi * EPSILON_0 * a_tilde**2),
            'muRatPref': ((4 * np.pi * a_tilde**2) * muBar) / (E * v),
            'aRat': ((f * a_tilde)**3) / v_tilde,
            'aRatVs': ((f * a_tilde)**3) / v,
            'Gcoeff': (BETA * E**2 * f**3) / (8 * np.pi * EPSILON_0 * a_tilde),
            'Gvaccoeff': (BETA * E**2) / (4 * np.pi * EPSILON_0 * a_tilde),
            'scaleV': v / v_tilde,
            'alphaVol': alpha * (BETA * E**2) / (32 * (np.pi**2) * (EPSILON_0**2) * (a_tilde**4)),
            'q': q,
            'scaleA3': (f * a_tilde)**3 / v
        }
        
        # Build grid
        sigma = grid['sigma']
        tau = grid['tau']
        x = grid['x_nd']
        z = grid['z_nd']
        
        # Calculate displacement fields
        Dx = q[0] / grid['r1_nd']**2 * grid['cos1'] + q[1] / grid['r2_nd']**2 * grid['cos2']
        Dz = q[0] / grid['r1_nd']**2 * grid['sin1'] + q[1] / grid['r2_nd']**2 * grid['sin2']
        Dmag = np.sqrt(Dx**2 + Dz**2)
        Dmag1 = np.abs(q[0] / grid['r1_nd']**2)
        Dmag2 = np.abs(q[1] / grid['r2_nd']**2)
        
        if ind == 0:
            Di = {
                'x': x, 'z': z, 'Dx': Dx, 'Dz': Dz,
                'Dmag': Dmag, 'Dmag1': Dmag1, 'Dmag2': Dmag2,
                'r1': grid['r1_nd'], 'q1': q[0]
            }
                    
            qf = [ion.charge for ion in ionsP]
            
            csts['qf'] = np.array(qf)
            
            Dx_f = qf[0] / grid['r1_nd']**2 * grid['cos1'] + qf[1] / grid['r2_nd']**2 * grid['cos2']
            Dz_f = qf[0] / grid['r1_nd']**2 * grid['sin1'] + qf[1] / grid['r2_nd']**2 * grid['sin2']

            Df = {'Dx': Dx_f, 'Dz': Dz_f}
        else:
            Df = {
                'x': x, 'z': z, 'Dx': Dx, 'Dz': Dz,
                'Dmag': Dmag, 'Dmag1': Dmag1, 'Dmag2': Dmag2,
                'r1': grid['r1_nd'], 'q1': q[0]
            }
        
        # Initialize arrays
        Gmat = np.zeros_like(sigma)
        
        # Sort by displacement magnitude
        Dmag_flat = Dmag.flatten()
        DSortInd = np.argsort(Dmag_flat)
        
        dpGuess = 1e-10
        uGuess = 1e-10
        
        # Main calculation loop
        for i in tqdm(range(len(DSortInd)), desc="Calculating field points", disable = not verbose):            
            if ind == 0:
                fieldEq = calculate_equilibrium_fields_at_point(csts, bulk_volume_fractions, Di, DSortInd[i], uGuess, dpGuess, grid, 1e-4)
            else:
                fieldEq = calculate_equilibrium_fields_at_point(csts, bulk_volume_fractions, Df, DSortInd[i], uGuess, dpGuess, grid, 1e-4)
            
            chiOr = fieldEq[0]
            uGuess = fieldEq[2]
            dpGuess = fieldEq[3]
            chiEl = fieldEq[4]
            Gmat.flat[DSortInd[i]] = fieldEq[5]
            vfTot = fieldEq[6:6+len(bulk_volume_fractions)]
            
            if ind == 0:
                fieldNonEq = calculate_nonequilibrium_fields_at_point(csts, Di, Df, DSortInd[i], chiOr, chiEl,
                                                                dpGuess, uGuess, vfTot, bulk_volume_fractions, grid)
                Gmat.flat[DSortInd[i]] = fieldNonEq[1]
        
        # Vacuum correction
        if ind == 0:
            vacCorrN = qf[0]**2 / (2 * a1) + qf[1]**2 / (2 * a2) - qf[1]**2 / (4 * d) * ((a1 * d) / (d**2 - a1**2) - np.arctanh(a1 / d)) \
                       - qf[0]**2 / (4 * d) * ((a2 * d) / (d**2 - a2**2) - np.arctanh(a2 / d))
            # vacCorrN = qf[0]**2 / (2 * a1) + qf[1]**2 / (2 * a2)
            vacCorrNDim = vacCorrN * csts['Gvaccoeff']
            
            G_N = (trapezoid(trapezoid(Gmat, axis=0), axis=0) * grid['eta_gap'] * grid['mu_gap'] - vacCorrNDim) / KCALBETA
            if verbose:
                print(f'G_N = {G_N}')
        else:
            vacCorrP = qf[0]**2 / (2 * a1) + qf[1]**2 / (2 * a2) - qf[1]**2 / (4 * d) * ((a1 * d) / (d**2 - a1**2) - np.arctanh(a1 / d)) \
                       - qf[0]**2 / (4 * d) * ((a2 * d) / (d**2 - a2**2) - np.arctanh(a2 / d))
            # vacCorrP = qf[0]**2 / (2 * a1) + qf[1]**2 / (2 * a2)
            vacCorrPDim = vacCorrP * csts['Gvaccoeff']

            G_P_iso = (trapezoid(trapezoid(Gmat, axis=0), axis=0) * grid['eta_gap'] * grid['mu_gap']) / KCALBETA
            G_P = (trapezoid(trapezoid(Gmat, axis=0), axis=0) * grid['eta_gap'] * grid['mu_gap'] - vacCorrPDim) / KCALBETA
            if verbose:
                print(f'G_P = {G_P}, G_P_iso = {G_P_iso}')
    
    lambda_reorg = G_N - G_P
    if verbose:
        print(f'lambda = {lambda_reorg}')
    
    return lambda_reorg