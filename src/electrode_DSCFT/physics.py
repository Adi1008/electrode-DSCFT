# src/electrode_DSCFT/physics.py

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as tri
from typing import Tuple, Optional, Dict, Any
from matplotlib import rc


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
    x_angstrom = x * a_tilde
    z_angstrom = z * a_tilde
    
    # Ion centers in Angstroms
    ion1_center_z = f / np.tanh(sigma1) * a_tilde
    ion2_center_z = f / np.tanh(sigma2) * a_tilde
    
    return {
        'sigma': sigma,
        'tau': tau,
        'x': x_angstrom,
        'z': z_angstrom,
        'ion1_center_z': ion1_center_z,
        'ion2_center_z': ion2_center_z,
        'ion1_radius': ion1_radius,
        'ion2_radius': ion2_radius,
        'distance': distance,
        'parameters': {
            'a_tilde': a_tilde,
            'sigma1': sigma1,
            'sigma2': sigma2,
            'f': f,
            'a1': a1,
            'a2': a2
        }
    }

def calculate_fields(ion1,
                     ion2,
                     interion_distance,
                     solvents):
    """
    Placeholder for field calculation logic.
    
    Parameters
    ----------
    ion1 : Ion
        First ion object
    ion2 : Ion
        Second ion object
    interion_distance : float
        Distance between ion centers in Angstroms
    solvents : list of Solvent
        List of solvent objects
        
    Returns
    -------
    dict
        Dictionary of calculated fields (to be implemented)
    """
    # Placeholder implementation
    grid = construct_bispherical_grid(
        ion1_radius=ion1.radius,
        ion2_radius=ion2.radius,
        distance=interion_distance,
        sigma_points=200,
        tau_points=100
    )
    
    fields = {}
    
    # Example: create a mock field varying with sigma and tau
    fields["mock_field"] = np.sin(3 * grid["sigma"]) * np.cos(3 * grid["tau"])
    fields["mock_field"] = (fields["mock_field"] - np.min(fields["mock_field"])) / (np.max(fields["mock_field"]) - np.min(fields["mock_field"]))

    return grid, fields

def plot_field(
    grid: Dict[str, np.ndarray],
    field_values: np.ndarray,
    title: str = "Latex3",
    cmap: str = 'Blues',
    num_levels: int = 200,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    colorbar_label: Optional[str] = None,
    show_ions: bool = True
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
    
    x = grid['x'].flatten()
    z = grid['z'].flatten()
    
    # create a mask so that tricontourf does not interpolate within the ions
    # help from https://stackoverflow.com/questions/42426095/
    triang = tri.Triangulation(x, z)
    x2 = x[triang.triangles].mean(axis=1)
    z2 = z[triang.triangles].mean(axis=1)
    cond1 = (x2**2 + (z2 - grid['ion1_center_z'])**2) > grid['ion1_radius']**2
    cond2 = (x2**2 + (z2 - grid['ion2_center_z'])**2) > grid['ion2_radius']**2
    mask = np.where(cond1 & cond2, True, False)
    triang.set_mask(~mask)
    
    levels = np.linspace(0, 1, num_levels + 1, endpoint=True)
    colorbar_tickmarks = np.linspace(0, 1, 6, endpoint=True)
    
    # Create contour plot using the masked triangulation
    contour = ax.tricontourf(
        triang,
        field_values.flatten(),
        levels=levels,
        cmap=cmap
    )
    
    # Add colorbar
    cbar = plt.colorbar(contour, ax=ax)
    cbar.set_ticks(colorbar_tickmarks) # type: ignore
    if colorbar_label:
        cbar.set_label(colorbar_label)
    
    # Set limits
    if x_range:
        ax.set_xlim(x_range)
    if y_range:
        ax.set_ylim(y_range)
    
    # plt.xlabel(r'$x$ (Å)')
    plt.xlabel(r'$x$ [\AA]')
    plt.ylabel(r'$z$ [\AA]')
    plt.title(title)
    ax.set_aspect('equal')
    ax.set_xbound(lower=0, upper=10)
    ax.set_ybound(lower=-10, upper=10)
    
    return fig