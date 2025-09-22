"""Physical constants and unit conversions"""

# Physical constants (SI units)
EPSILON_0 = 8.854e-12  # F/m (vacuum permittivity)
K_B = 1.381e-23  # J/K (Boltzmann constant)
E_CHARGE = 1.602e-19  # C (elementary charge)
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

# Physical constants
EPSILON_0 = 8.854e-12  # F/m
TEMP = 298.15  # K
BETA = 1 / (TEMP * 1.381e-23)  # 1/J
KCALBETA = 1 / (TEMP * 1.987e-3)  # mol/kcal
E = 1.602e-19  # C