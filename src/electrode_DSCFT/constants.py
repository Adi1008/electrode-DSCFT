"""List of physical constants and unit conversions."""

# Physical constants (SI units)
EPSILON_0 = 8.854e-12  # F/m (vacuum permittivity)
K_B = 1.381e-23  # J/K (Boltzmann constant)
E = 1.602e-19  # C (elementary charge)

# Standard conditions
DEFAULT_TEMP = 300.0  # K, the temperature of every calculation in the manuscript

# Unit conversions
ANGSTROM_TO_M = 1e-10
DEBYE_TO_CM = 3.336e-30  # Debye to C*m


def calculate_beta(temperature: float = DEFAULT_TEMP) -> float:
    """Calculate beta = 1/(kB*T) at a given temperature in Kelvin."""
    return 1 / (K_B * temperature)


def calculate_kcalbeta(temperature: float = DEFAULT_TEMP) -> float:
    """Calculate kcalBeta = 1/(T * 1.987e-3) at a given temperature in Kelvin."""
    return 1 / (temperature * 1.987e-3)
