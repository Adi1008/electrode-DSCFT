import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional, Dict
from matplotlib import rc
from scipy.integrate import trapezoid
from tqdm import tqdm
from scipy.optimize import fmin
from electrode_DSCFT import constants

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
        Distance between center of ion and electrode surface in Angstroms
        
    Returns
    -------
    tuple
        (sigma1, sigma2, f) where:
        - sigma1: boundary parameter for ion 1
        - sigma2: boundary parameter for ion 2  
        - f: focal length in dimensionless units
    """
    
    distance = distance * 2
    
    # if distance is not greater than sum of radii, raise exception
    if distance <= ion1_radius + ion2_radius:
        raise ValueError(f"The sum of the radii is {ion1_radius + ion2_radius}. The center-to-center distance between the two ions must be greater than the sum of the ion radii, but you entered {distance}, which is less.")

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
    ion1,
    ion2,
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
    ion1_radius = ion1.radius_si
    ion2_radius = ion2.radius_si
    
    # Calculate parameters
    a_tilde = calculate_a_tilde(ion1_radius, ion2_radius)
    distance = distance * 1e-10
    sigma1, sigma2, f = calculate_bispherical_parameters(ion1_radius, ion2_radius, distance)
    
    # Non-dimensionalized radii
    a1 = ion1_radius / a_tilde
    a2 = ion2_radius / a_tilde
    
    # Create grid
    tau_vals = np.linspace(np.pi, 0, tau_points)
    sigma_vals = np.linspace(sigma1, 1e-5, sigma_points, endpoint=True)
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
        'ion1_charge': ion1.charge,
        'ion2_charge': ion2.charge,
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