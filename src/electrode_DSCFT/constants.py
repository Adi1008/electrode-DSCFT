"""Physical constants and unit conversions"""

# Physical constants (SI units)
EPSILON_0 = 8.854e-12  # F/m (vacuum permittivity)
K_B = 1.381e-23  # J/K (Boltzmann constant)
E = 1.602e-19  # C (elementary charge)
N_A = 6.022e23  # mol^-1 (Avogadro's number)

# Standard conditions
TEMP = 298.15  # K (room temperature)

# Derived quantities
BETA = 1 / (K_B * TEMP)  # 1/J (thermal energy factor)
KCALBETA = 1 / (TEMP * 1.987e-3)  # mol/kcal

# Unit conversions
ANGSTROM_TO_M = 1e-10
DEBYE_TO_CM = 3.336e-30  # Debye to C*m
EV_TO_J = 1.602e-19
KCAL_TO_J = 4184.0

def calculate_beta(temperature: float = TEMP) -> float:
    """Calculate beta = 1/(kB*T) at a given temperature in Kelvin."""
    return 1 / (K_B * temperature)

def calculate_kcalbeta(temperature: float = TEMP) -> float:
    """Calculate kcalBeta = 1/(T * 1.987e-3) at a given temperature in Kelvin."""
    return 1 / (temperature * 1.987e-3)