from typing import Tuple
import numpy as np

# stuff for non-dimensionalization
def calculate_a_tilde(a_A: float, a_D: float) -> float:
    """Calculate the non-dimensionalized focal length a_tilde"""
    return 2 * a_A * a_D / (a_A + a_D)

def nondimensionalize_length(length: float, a_tilde: float) -> float:
    """Convert length in Angstroms to non-dimensionalized units"""
    if a_tilde == 0:
        raise ValueError("a_tilde must not be zero.")

    if length < 0:
        raise ValueError("Length must not be negative.")
    
    return length / a_tilde

class BisphericalGrid:
    """
    Bispherical coordinate grid for two-sphere problem
    
    Uses the notation from the reference where:
    - σ (sigma) = ln(d1/d2) where d1, d2 are distances to foci
    - τ (tau) is the angle coordinate
    - η (eta) is the azimuthal angle for 3D
    
    σ_A < 0 for acceptor sphere, σ_D > 0 for donor sphere
    """
    
    def __init__(
        self,
        a_A: float,  # Acceptor radius in Angstroms
        a_D: float,  # Donor radius in Angstroms  
        d: float,    # Center-to-center separation distance in Angstroms
        sigma_points: int = 100,
        tau_points: int = 200
    ):
        """
        Initialize bispherical grid
        
        Parameters:
        -----------
        a_A : float
            Acceptor ion radius in Angstroms
        a_D : float
            Donor ion radius in Angstroms
        d : float
            Center-to-center separation in Angstroms
        sigma_points : int
            Number of grid points in sigma direction
        tau_points : int
            Number of grid points in tau direction
        """
        self.a_A = a_A
        self.a_D = a_D
        self.d = d
        self.sigma_points = sigma_points
        self.tau_points = tau_points
        
        # Calculate focus parameter (Eq 4.49 in PER)
        self.sigma_A, self.sigma_D, self.a0 = self.calculate_grid_parameters(self.a_A, self.a_D, self.d)
    
    
    def calculate_grid_parameters(self, a_A: float, a_D: float, d: float) -> Tuple[float, float, float]:
        """Calculate grid parameters based on the provided dimensions."""

        a_tilde = calculate_a_tilde(a_A, a_D)
        a_A_norm = a_A / a_tilde
        a_D_norm = a_D / a_tilde
        d_norm = d / a_tilde
        
        sigma_D = np.arccosh(d_norm**2 + a_D_norm**2 - a_A_norm**2) / (2 * a_D_norm * d_norm)
        sigma_A = -np.arccosh(d_norm**2 - a_D_norm**2 + a_A_norm**2) / (2 * a_A_norm * d_norm)
        f = a_D_norm * np.sinh(sigma_D)
        
        return sigma_A, sigma_D, f