# src/electrode_DSCFT/physics.py

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional, Dict
from matplotlib import rc
from scipy.integrate import trapezoid
from tqdm import tqdm
from scipy.optimize import fmin
from electrode_DSCFT import constants

TEMP = constants.TEMP
BETA = constants.BETA
KCALBETA = constants.KCALBETA
EPSILON_0 = constants.EPSILON_0
E = constants.E


def calculate_a_tilde(ion1_radius: float, ion2_radius: float) -> float:
    """
    Calculate the length scale for non-dimensionalization.
    
    Parameters
    ----------
    ion1_radius : float
        Radius of first ion in Angstroms
    ion2_radius : float
        Radius of second ion in Angstroms
        
    Returns
    -------
    float
        Length scale a_tilde in Angstroms
    """
    return 2 * ion1_radius * ion2_radius / (ion1_radius + ion2_radius)


def calculate_bispherical_parameters(
    ion1_radius: float, 
    ion2_radius: float, 
    distance: float
) -> Tuple[float, float, float]:
    """
    Calculate bispherical coordinate parameters.
    
    Parameters
    ----------
    ion1_radius : float
        Radius of first ion in Angstroms
    ion2_radius : float
        Radius of second ion in Angstroms
    distance : float
        Distance between ion centers in Angstroms
        
    Returns
    -------
    tuple
        (sigma1, sigma2, f) where:
        - sigma1: boundary parameter for ion 1
        - sigma2: boundary parameter for ion 2  
        - f: focal length in dimensionless units
    """
    # Non-dimensionalize
    a_tilde = calculate_a_tilde(ion1_radius, ion2_radius)
    a1 = ion1_radius / a_tilde
    a2 = ion2_radius / a_tilde
    d = distance / a_tilde
    
    # Calculate sigma boundaries (from equations 4.50 and 4.51)
    sigma1 = np.arccosh((d**2 + a1**2 - a2**2) / (2 * a1 * d))
    sigma2 = -np.arccosh((d**2 - a1**2 + a2**2) / (2 * a2 * d))
    
    # Calculate focal length (from equation 4.49)
    f = a1 * np.sinh(sigma1)  # Could also use: f = -a2 * np.sinh(sigma2)
    
    return sigma1, sigma2, f

def construct_bispherical_grid(
    ion1_radius: float,
    ion2_radius: float,
    distance: float,
    sigma_points: int = 100,
    tau_points: int = 200
):
    """
    Construct a bispherical coordinate grid for two ions.
    
    Parameters
    ----------
    ion1_radius : float
        Radius of first ion in Angstroms
    ion2_radius : float
        Radius of second ion in Angstroms
    distance : float
        Distance between ion centers in Angstroms
    sigma_points : int
        Number of points in sigma direction
    tau_points : int
        Number of points in tau direction
        
    Returns
    -------
    dict
        Dictionary containing:
        - sigma, tau: bispherical coordinate arrays
        - x, z: Cartesian coordinate arrays in Angstroms
        - ion1_center_z, ion2_center_z: ion center positions in Angstroms
        - parameters: dict with a_tilde, sigma1, sigma2, f, etc.
    """
    # Calculate parameters
    a_tilde = calculate_a_tilde(ion1_radius, ion2_radius)
    distance = distance * 1e-10
    sigma1, sigma2, f = calculate_bispherical_parameters(ion1_radius, ion2_radius, distance)
    
    # Non-dimensionalized radii
    a1 = ion1_radius / a_tilde
    a2 = ion2_radius / a_tilde
    
    # Create grid
    tau_vals = np.linspace(np.pi, 0, tau_points)
    sigma_vals = np.linspace(sigma1, sigma2, sigma_points)
    sigma, tau = np.meshgrid(sigma_vals, tau_vals)
    
    # Transform to Cartesian (dimensionless)
    x = f * np.sin(tau) / (np.cosh(sigma) - np.cos(tau))
    z = f * np.sinh(sigma) / (np.cosh(sigma) - np.cos(tau))
    
    # Scale to Angstroms
    x_angstrom = x * a_tilde * 1e10
    z_angstrom = z * a_tilde * 1e10
    
    # Ion centers in Angstroms
    ion1_center_z = f / np.tanh(sigma1) * a_tilde * 1e10
    ion2_center_z = f / np.tanh(sigma2) * a_tilde * 1e10

    return {
        'sigma': sigma,
        'tau': tau,
        'x_nd': x,
        'z_nd': z,
        'x': x_angstrom,
        'z': z_angstrom,
        'ion1_center_z': ion1_center_z,
        'ion2_center_z': ion2_center_z,
        'ion1_radius': ion1_radius,
        'ion2_radius': ion2_radius,
        'distance': distance,
        'parameters': {
            'distance_nd': distance / a_tilde,
            'a_tilde': a_tilde,
            'sigma1': sigma1,
            'sigma2': sigma2,
            'f': f,
            'a1': a1,
            'a2': a2
        }
    }

def calculate_electronic_susceptibility(csts, volume_fractions):
    """Calculate electronic susceptibility"""
    chi_el = 0
    for i in range(len(volume_fractions)):
        chi_el += csts['alphaRat'][i] * volume_fractions[i]
    return chi_el

def calculate_orientational_susceptibility(csts, volume_fractions, delPhi):
    """Calculate orientational susceptibility"""
    chi_or = 0
    for i in range(len(volume_fractions)):
        if csts['muRat'][i] * delPhi > 10:
            chi_or += csts['muRatPref'][i] * (1/delPhi) * (1 - 1/(csts['muRat'][i] * delPhi)) * volume_fractions[i]
        else:
            chi_or += csts['muRatPref'][i] * (1/delPhi) * (1/np.tanh(csts['muRat'][i] * delPhi) - 1/(csts['muRat'][i] * delPhi)) * volume_fractions[i]
    return chi_or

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

def vol_f_fun(u, csts, bulk_volume_fractions, delPhi):
    """Objective function for volume fraction calculation"""
    volF = np.zeros(len(bulk_volume_fractions))
    alphaFrac = csts['alphaVol'] * (delPhi**2)
    vfrac = u * csts['scaleV']
    dpFrac = csts['muRat'] * delPhi
    expArg = -vfrac + dpFrac + alphaFrac
    
    for i in range(len(bulk_volume_fractions)):
        if bulk_volume_fractions[i] == 0:
            volF[i] = 0
        elif dpFrac[i] > 10:
            volF[i] = bulk_volume_fractions[i] * (1/(2*dpFrac[i])) * np.exp(dpFrac[i] - vfrac[i] + alphaFrac[i])
        else:
            volF[i] = bulk_volume_fractions[i] * np.sinh(dpFrac[i]) * (1/dpFrac[i]) * np.exp(-vfrac[i] + alphaFrac[i])
    
    mx_ind = np.argmax(expArg)
    mx = expArg[mx_ind]
    
    if mx > 100 and bulk_volume_fractions[mx_ind] > 0:
        volFErr = abs(np.max(expArg) - np.log(2*dpFrac[mx_ind]))
    elif mx > 100 and bulk_volume_fractions[mx_ind] == 0:
        volF[mx_ind] = 0
        volFErr = abs(np.log(np.sum(volF)))
    else:
        volFErr = abs(np.log(np.sum(volF)))
    
    return volFErr

def vol_f_mix(u, csts, bulk_volume_fractions, delPhi):
    """Calculate volume fractions"""
    volF = np.zeros(len(bulk_volume_fractions))
    alphaFrac = csts['alphaVol'] * (delPhi**2)
    vfrac = u * csts['scaleV']
    dpFrac = csts['muRat'] * delPhi
    
    for i in range(len(bulk_volume_fractions)):
        if bulk_volume_fractions[i] == 0:
            volF[i] = 0
        elif dpFrac[i] > 10:
            volF[i] = bulk_volume_fractions[i] * (1/(2*dpFrac[i])) * np.exp(dpFrac[i] - vfrac[i] + alphaFrac[i])
        else:
            volF[i] = bulk_volume_fractions[i] * np.sinh(dpFrac[i]) * (1/dpFrac[i]) * np.exp(-vfrac[i] + alphaFrac[i])
    
    return volF

def vol_f_mix_non_eq(us, csts, bulk_volume_fractions, delPhiOr, delPhiEl):
    """Calculate non-equilibrium volume fractions"""
    volF = np.zeros(len(bulk_volume_fractions))
    alphaFrac = csts['alphaVol'] * (delPhiEl**2)
    vfrac = us
    dpFrac = csts['muRat'] * delPhiOr
    
    for i in range(len(bulk_volume_fractions)):
        if bulk_volume_fractions[i] == 0:
            volF[i] = 0
        elif dpFrac[i] > 10:
            volF[i] = bulk_volume_fractions[i] * (1/(2*dpFrac[i])) * np.exp(dpFrac[i] - vfrac[i] + alphaFrac[i])
        else:
            volF[i] = bulk_volume_fractions[i] * np.sinh(dpFrac[i]) * (1/dpFrac[i]) * np.exp(-vfrac[i] + alphaFrac[i])
    
    return volF

def calculate_equilibrium_fields_at_point(csts, bulk_volume_fractions, D, ind, uGuess, dpGuess, geom, errTol=1e-8):
    """Calculate equilibrium field at a point for ion pair"""
    fields = np.zeros(len(bulk_volume_fractions) + 7)
    
    err = [1, 0]
    count = 0
    dpAvgLen = 5
    dpMat = dpGuess * np.ones(dpAvgLen)
    
    while abs(err[0]) > errTol or (err[1] > 1e-3 and abs(err[0]) > 1e-10):
        # Minimize volume fraction function
        volFF = lambda uN: vol_f_fun(uN, csts, bulk_volume_fractions, dpGuess)
        uGuess = fmin(volFF, uGuess, disp=False)
        volF = vol_f_mix(uGuess, csts, bulk_volume_fractions, dpGuess)
        
        # Minimize displacement field function
        dpFun = lambda dp: del_phi_diff_pair(csts, D, ind, volF, dp)
        dpOut = fmin(dpFun, dpGuess, disp=False)
        err[0] = dpOut - dpGuess
        
        dpMat[count % dpAvgLen] = dpOut.item() + dp_DP(csts, D, ind, volF, dpOut).item() / 2

        dpGuess = np.mean(dpMat)
        err[1] = abs(dp_DP(csts, D, ind, volF, dpGuess) / dpGuess)
        
        count += 1
        if count % 100000 == 0:
            print('count limit')
            print(f'dpGuess = {dpGuess}')
            print(f'err = {err}')
            flag = 1
        
        if count % 100000000 == 0:
            print('failed')
            break
    
    # Final calculations
    dpOut = dp_eq_mix(csts, D, ind, volF, dpGuess)
    volFF = lambda uN: vol_f_fun(uN, csts, bulk_volume_fractions, dpOut)
    uGuess = fmin(volFF, uGuess, disp=False).item()
    volFFinal = vol_f_mix(uGuess, csts, bulk_volume_fractions, dpOut)
    
    # Vacuum correction
    vacCorrOrig = csts['q'][0]**2 / (2 * (geom['r1'].flat[ind]**4)) + csts['q'][1]**2 / (2 * geom['r2'].flat[ind]**4)
    vacCorr = 0
    
    # Fill output fields
    fields[0] = calculate_orientational_susceptibility(csts, volFFinal, dpOut)
    fields[1] = 1 + calculate_electronic_susceptibility(csts, volFFinal) + calculate_orientational_susceptibility(csts, volFFinal, dpOut)
    fields[2] = uGuess
    fields[3] = dpOut
    fields[4] = calculate_electronic_susceptibility(csts, volFFinal)
    fields[5] = geom['H'].flat[ind].item() * (csts['Gcoeff'] * ((1/2 + calculate_electronic_susceptibility(csts, volFFinal) + calculate_orientational_susceptibility(csts, volFFinal, dpOut)) * (dpOut**2) - vacCorr) 
                                        - 2*np.pi*csts['aRat']*uGuess - 2*np.pi*np.sum((volFFinal - bulk_volume_fractions) * csts['scaleA3']))
    fields[6:6+len(bulk_volume_fractions)] = volFFinal
    fields[8] = geom['H'].flat[ind] * csts['Gcoeff'] * vacCorrOrig
    
    return fields

def calculate_nonequilibrium_fields_at_point(csts, Di, Df, ind, chiOr, chiEl, dpOr, u, volume_fractions, bulk_volume_fractions, geom):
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
    
    vacCorrOrig = csts['qf'][0]**2 / (2 * geom['r1'].flat[ind]**4) + csts['qf'][1]**2 / (2 * geom['r2'].flat[ind]**4)
    vacCorr = 0
    
    fields[1] = geom['H'].flat[ind] * (csts['Gcoeff'] * ((1/2 + chiEl) * dpElMag**2 + chiOr * dpOr**2 - vacCorr)
                                        - 2*np.pi*np.sum(csts['aRatVs'] * us * volume_fractions) - 2*np.pi*np.sum((volume_fractions - bulk_volume_fractions) * csts['scaleA3']))
    
    fields[2] = geom['H'].flat[ind] * (csts['Gcoeff'] * ((1/2 + chiEl + chiOr) * dpOr**2 - vacCorr)
                                        - 2*np.pi*csts['aRat']*u - 2*np.pi*np.sum((volume_fractions - bulk_volume_fractions) * csts['scaleA3']))
    
    fields[3] = us[0] if len(us) > 0 else 0
    fields[8] = geom['H'].flat[ind] * csts['Gcoeff'] * vacCorr
    
    return fields

def calculate_fields(solvents, ion1, ion2, bulk_volume_fractions, d, sigma_points = 23, tau_points = 23, varargin='plot'):
    """Calculate solvation free energy for ion pair"""
    sigma_points = sigma_points
    tau_points = tau_points
    
    ions = [ion1, ion2]

    # Get solvent properties
    alpha = np.array([solvent.polarizability_si for solvent in solvents])
    v = np.array([solvent.molecular_volume_si for solvent in solvents])
    muBar = np.array([solvent.dipole_moment_si for solvent in solvents])

    # Get ion properties
    q = np.array([ion.charge for ion in ions])
    aIon = np.array([ion.radius_m for ion in ions])
        
    a1 = aIon[0]
    a2 = aIon[1]
    
    # Scaling
    grid = construct_bispherical_grid(a1, a2, d, sigma_points, tau_points)
    a_tilde = grid['parameters']['a_tilde']
    a1 = grid['parameters']['a1']
    a2 = grid['parameters']['a2']
    d = grid['parameters']['distance_nd']
    
    # Volume fractions
    if len(bulk_volume_fractions) == len(solvents) - 1:
        bulk_volume_fractions = list(bulk_volume_fractions) + [1 - sum(bulk_volume_fractions)]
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
    
    r1 = np.sqrt(x**2 + (z - f / np.tanh(sigma1))**2)
    r2 = np.sqrt(x**2 + (z - f / np.tanh(sigma2))**2)
    
    cos1 = x / r1
    cos2 = x / r2
    sin1 = (z - f / np.tanh(sigma1)) / r1
    sin2 = (z - f / np.tanh(sigma2)) / r2
    
    H = np.sin(tau) / ((np.cosh(sigma) - np.cos(tau))**3)
    
    # Calculate displacement fields
    Dx = q[0] / r1**2 * cos1 + q[1] / r2**2 * cos2
    Dz = q[0] / r1**2 * sin1 + q[1] / r2**2 * sin2
    Dmag = np.sqrt(Dx**2 + Dz**2)
    Dmag1 = np.abs(q[0] / r1**2)
    Dmag2 = np.abs(q[1] / r2**2)
    
    # Store fields
    Di = {
        'x': x, 'z': z, 'Dx': Dx, 'Dz': Dz,
        'Dmag': Dmag, 'Dmag1': Dmag1, 'Dmag2': Dmag2,
        'r1': r1, 'q1': q[0]
    }
    
    # Final charges
    qf = [q[0] + 1, q[1] - 1]
    csts['qf'] = qf
    
    # Calculate final displacement fields
    Dx_f = qf[0] / r1**2 * cos1 + qf[1] / r2**2 * cos2
    Dz_f = qf[0] / r1**2 * sin1 + qf[1] / r2**2 * sin2
    
    Df = {'Dx': Dx_f, 'Dz': Dz_f}
    
    # Geometry structure
    geometry = {
        'a': f, 'a1': a1, 'a2': a2, 'd': d, 'v': v,
        'mu': sigma, 'eta': tau,
        'mu_gap': sigma[0, 1] - sigma[0, 0],
        'eta_gap': tau[1, 0] - tau[0, 0],
        'H': H, 'x': x, 'z': z,
        'r1': r1, 'r2': r2,
        'cos1': cos1, 'cos2': cos2,
        'sin1': sin1, 'sin2': sin2
    }
    
    # Initialize arrays
    vf = np.zeros_like(sigma)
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
    for i in tqdm(range(len(DSortInd)), desc="Calculating field points"):
        
        fieldEq = calculate_equilibrium_fields_at_point(csts, bulk_volume_fractions, Di, DSortInd[i], uGuess, dpGuess, geometry)
        
        chiOr = fieldEq[0]
        chiOrEq.flat[DSortInd[i]] = chiOr
        epsEq.flat[DSortInd[i]] = fieldEq[1]
        uGuess = fieldEq[2]
        dpGuess = fieldEq[3]
        dpEq.flat[DSortInd[i]] = fieldEq[3]
        chiEl = fieldEq[4]
        chiElEq.flat[DSortInd[i]] = chiEl
        Gmat.flat[DSortInd[i]] = fieldEq[5]
        vf.flat[DSortInd[i]] = fieldEq[6]
        vfTot = fieldEq[6:6+len(bulk_volume_fractions)]
        
        fieldNonEq = calculate_nonequilibrium_fields_at_point(csts, Di, Df, DSortInd[i], chiOr, chiEl, 
                                                        dpGuess, uGuess, vfTot, bulk_volume_fractions, geometry)
        
        Gmat.flat[DSortInd[i]] = fieldNonEq[1]
    
    # Vacuum correction
    vacCorr = qf[0]**2 / (2 * a1) + qf[1]**2 / (2 * a2) - qf[1]**2 / (4 * d) * ((a1 * d) / (d**2 - a1**2) - np.arctanh(a1 / d)) \
              - qf[0]**2 / (4 * d) * ((a2 * d) / (d**2 - a2**2) - np.arctanh(a2 / d))
    # vacCorr = qf[0]**2 / (2 * a1) + qf[1]**2 / (2 * a2)
    vacCorrDim = vacCorr * csts['Gvaccoeff']
    
    # Calculate solvation free energy
    G_solv = (trapezoid(trapezoid(Gmat, axis=0), axis=0) * geometry['eta_gap'] * geometry['mu_gap'] - vacCorrDim) / KCALBETA
    
    X = x * a_tilde * 1e10
    Z = z * a_tilde * 1e10
    V = vf
    
    fields = {'volume_fractions': vf, 'Gmat': Gmat, 'dpEq': dpEq, 'epsEq': epsEq, 'chiOrEq': chiOrEq, 'chiElEq': chiElEq}
    
    return G_solv, grid, fields

def plot_field(
    grid: Dict[str, np.ndarray],
    field_values: np.ndarray,
    title: str = "Latex3",
    cmap: str = 'viridis',
    num_levels: int = 200,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    colorbar_label: Optional[str] = None
):
    """
    Plot a field on the bispherical grid.
    
    Parameters
    ----------
    grid : dict
        Grid dictionary from construct_bispherical_grid
    field_values : np.ndarray
        Field values at each grid point
    title : str
        Plot title
    cmap : str
        Colormap name
    levels : int
        Number of contour levels
    x_range : tuple, optional
        (xmin, xmax) in Angstroms
    y_range : tuple, optional  
        (ymin, ymax) in Angstroms
    colorbar_label : str, optional
        Label for colorbar
    show_ions : bool
        Whether to draw ion circles
        
    Returns
    -------
    plt.Figure
        The matplotlib figure
    """

    rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
    rc('text', usetex=True)
    
    fig, ax = plt.subplots(figsize=(5, 4))
    
    X = grid['x'].flatten()
    Z = grid['z'].flatten()
    V = field_values.flatten()

    # # create a mask so that tricontourf does not interpolate within the ions
    # # help from https://stackoverflow.com/questions/42426095/
    # triang = tri.Triangulation(X, Z)
    # x2 = X[triang.triangles].mean(axis=1)
    # z2 = Z[triang.triangles].mean(axis=1)
    # cond1 = (x2**2 + (z2 - grid['ion1_center_z'])**2) > (grid['ion1_radius']*1e10)**2
    # cond2 = (x2**2 + (z2 - grid['ion2_center_z'])**2) > (grid['ion2_radius']*1e10)**2
    # mask = np.where(cond1 & cond2, True, False)
    # triang.set_mask(~mask)
    
    levels = np.linspace(0, 1, 201, endpoint=True)
    colorbar_tickmarks = np.linspace(0, 1, 6, endpoint=True)

    plt.tricontourf(X, Z, V, levels=200, cmap='viridis', vmin=0, vmax=1)
    cbar = plt.colorbar(plt.tricontourf(X, Z, V, levels=levels, cmap='viridis', vmin=0, vmax=1))
    cbar.set_ticks(colorbar_tickmarks)
    # plt.clim(0, 1)
    plt.xlabel(r'$x$ (Å)')
    plt.ylabel(r'$z$ (Å)')
    ax.set_aspect('equal')
    ax.set_xbound(lower=0, upper=10)
    ax.set_ybound(lower=-10, upper=10)
    plt.grid(False)

    # add white circles for the ions
    ion1_circle = plt.Circle((0, grid['ion1_center_z']), grid['ion1_radius']*1e10, color='white')
    ion2_circle = plt.Circle((0, grid['ion2_center_z']), grid['ion2_radius']*1e10, color='white')
    ax.add_artist(ion1_circle)
    ax.add_artist(ion2_circle)
    
    return fig

def reorg_mix_pair(solvents, ionsR, ionsP, bulk_volume_fractions, dIn, sigma_points=23, tau_points=23):
    """Calculate reorganization energy for charge transfer"""
    sigma_points = sigma_points
    tau_points = tau_points
    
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
        aIon = np.array([ion.radius_m for ion in ions])
        
        a1 = aIon[0]
        a2 = aIon[1]
        
        # Scaling
        grid = construct_bispherical_grid(a1, a2, dIn, sigma_points, tau_points)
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
        
        r1 = np.sqrt(x**2 + (z - f / np.tanh(sigma1))**2)
        r2 = np.sqrt(x**2 + (z - f / np.tanh(sigma2))**2)
        
        cos1 = x / r1
        cos2 = x / r2
        sin1 = (z - f / np.tanh(sigma1)) / r1
        sin2 = (z - f / np.tanh(sigma2)) / r2
        
        H = np.sin(tau) / ((np.cosh(sigma) - np.cos(tau))**3)
        
        # Calculate displacement fields
        Dx = q[0] / r1**2 * cos1 + q[1] / r2**2 * cos2
        Dz = q[0] / r1**2 * sin1 + q[1] / r2**2 * sin2
        Dmag = np.sqrt(Dx**2 + Dz**2)
        Dmag1 = np.abs(q[0] / r1**2)
        Dmag2 = np.abs(q[1] / r2**2)
        
        if ind == 0:
            Di = {
                'x': x, 'z': z, 'Dx': Dx, 'Dz': Dz,
                'Dmag': Dmag, 'Dmag1': Dmag1, 'Dmag2': Dmag2,
                'r1': r1, 'q1': q[0]
            }
                    
            qf = [ion.charge for ion in ionsP]
            
            csts['qf'] = np.array(qf)
            
            Dx_f = qf[0] / r1**2 * cos1 + qf[1] / r2**2 * cos2
            Dz_f = qf[0] / r1**2 * sin1 + qf[1] / r2**2 * sin2
            Df = {'Dx': Dx_f, 'Dz': Dz_f}
        else:
            Df = {
                'x': x, 'z': z, 'Dx': Dx, 'Dz': Dz,
                'Dmag': Dmag, 'Dmag1': Dmag1, 'Dmag2': Dmag2,
                'r1': r1, 'q1': q[0]
            }
        
        # Geometry structure
        geometry = {
            'a': f, 'a1': a1, 'a2': a2, 'd': d, 'v': v,
            'mu': sigma, 'eta': tau,
            'mu_gap': sigma[0, 1] - sigma[0, 0],
            'eta_gap': tau[1, 0] - tau[0, 0],
            'H': H, 'x': x, 'z': z,
            'r1': r1, 'r2': r2,
            'cos1': cos1, 'cos2': cos2,
            'sin1': sin1, 'sin2': sin2
        }
        
        # Initialize arrays
        Gmat = np.zeros_like(sigma)
        
        # Sort by displacement magnitude
        Dmag_flat = Dmag.flatten()
        DSortInd = np.argsort(Dmag_flat)
        
        dpGuess = 1e-10
        uGuess = 1e-10
        
        # Main calculation loop
        for i in tqdm(range(len(DSortInd)), desc="Calculating field points"):            
            if ind == 0:
                fieldEq = calculate_equilibrium_fields_at_point(csts, bulk_volume_fractions, Di, DSortInd[i], uGuess, dpGuess, geometry, 1e-4)
            else:
                fieldEq = calculate_equilibrium_fields_at_point(csts, bulk_volume_fractions, Df, DSortInd[i], uGuess, dpGuess, geometry, 1e-4)
            
            chiOr = fieldEq[0]
            uGuess = fieldEq[2]
            dpGuess = fieldEq[3]
            chiEl = fieldEq[4]
            Gmat.flat[DSortInd[i]] = fieldEq[5]
            vfTot = fieldEq[6:6+len(bulk_volume_fractions)]
            
            if ind == 0:
                fieldNonEq = calculate_nonequilibrium_fields_at_point(csts, Di, Df, DSortInd[i], chiOr, chiEl,
                                                                dpGuess, uGuess, vfTot, bulk_volume_fractions, geometry)
                Gmat.flat[DSortInd[i]] = fieldNonEq[1]
        
        # Vacuum correction
        if ind == 0:
            vacCorrN = qf[0]**2 / (2 * a1) + qf[1]**2 / (2 * a2) - qf[1]**2 / (4 * d) * ((a1 * d) / (d**2 - a1**2) - np.arctanh(a1 / d)) \
                       - qf[0]**2 / (4 * d) * ((a2 * d) / (d**2 - a2**2) - np.arctanh(a2 / d))
            # vacCorrN = qf[0]**2 / (2 * a1) + qf[1]**2 / (2 * a2)
            vacCorrNDim = vacCorrN * csts['Gvaccoeff']
            
            G_N = (trapezoid(trapezoid(Gmat, axis=0), axis=0) * geometry['eta_gap'] * geometry['mu_gap'] - vacCorrNDim) / KCALBETA
            print(f'G_N = {G_N}')
        else:
            vacCorrP = qf[0]**2 / (2 * a1) + qf[1]**2 / (2 * a2) - qf[1]**2 / (4 * d) * ((a1 * d) / (d**2 - a1**2) - np.arctanh(a1 / d)) \
                       - qf[0]**2 / (4 * d) * ((a2 * d) / (d**2 - a2**2) - np.arctanh(a2 / d))
            # vacCorrP = qf[0]**2 / (2 * a1) + qf[1]**2 / (2 * a2)
            vacCorrPDim = vacCorrP * csts['Gvaccoeff']
            
            G_P_iso = (trapezoid(trapezoid(Gmat, axis=0), axis=0) * geometry['eta_gap'] * geometry['mu_gap']) / KCALBETA
            G_P = (trapezoid(trapezoid(Gmat, axis=0), axis=0) * geometry['eta_gap'] * geometry['mu_gap'] - vacCorrPDim) / KCALBETA
            print(f'G_P = {G_P}')
            print("apple")
    
    lambda_reorg = G_N - G_P
    print(f'lambda = {lambda_reorg}')
    
    return lambda_reorg