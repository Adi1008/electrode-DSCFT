# tests/test_physics.test_physics

import numpy as np
import pytest
import matplotlib
from electrode_DSCFT import geometry, physics, components

@pytest.mark.parametrize("x, expected",
                         [(np.array([1000, 1000, 1000]), 1000+np.log(3)),
                          (np.array([-1000, -1000, -1000]), -1000+np.log(3))])
def test_logsumexp(x, expected):
    """Test the logsumexp function against known values."""
    result = physics.logsumexp(x)
    assert np.isclose(result, expected, rtol=1e-5)
    
def test_volume_fractions_sum_to_one():
    """If we pass volume fractions that do not sum to 1 to calculate_equilibrium_fields, then a ValueError should be raised."""
    ion = components.Ion("fe2")
    solvent1 = components.Solvent("water")
    solvent2 = components.Solvent("dmso")
    solvents = [solvent1, solvent2]
    volume_fractions = np.array([0.6, 0.5])  # Sum is 1.1, which is invalid
    d = 10.0  # Arbitrary distance
    with pytest.raises(ValueError, match="Volume fractions must sum to 1."):
        physics.calculate_equilibrium_fields(solvents, ion, volume_fractions, d)

@pytest.mark.parametrize("ion_name, solvent_names, volume_fractions, distance_to_electrode, sigma_points, tau_points, include_image_charge, expected",
                         [
                             ('li1', ['meoh'], [1.0], 3, 100, 100, False, -117.58434554340614),
                             ('li1', ['water', 'dmso', 'meoh', 'mecn', 'pyridine', '2propanol'], [0.1, 0.18, 0.18, 0.18, 0.18, 0.18], 2.5, 100, 100, False, -138.9026690544981),
                             ('li1', ['water', 'dmso', 'meoh', 'mecn', 'pyridine', '2propanol'], [0.1, 0.18, 0.18, 0.18, 0.18, 0.18], 2.5, 40, 40, True, -139.86720088407628),
                             ('li1', ['water', 'dmso', 'meoh', 'mecn', 'pyridine', '2propanol'], [0.1, 0.18, 0.18, 0.18, 0.18, 0.18], 20, 40, 40, True, -138.7575157873044),
                             ('li0', ['water', 'dmso', 'meoh', 'mecn', 'pyridine', '2propanol'], [0.1, 0.18, 0.18, 0.18, 0.18, 0.18], 20, 40, 40, True, 6.223274352093608e-07),
                         ])
def test_calculate_equilibrium_solvation_energy(ion_name, solvent_names, volume_fractions, distance_to_electrode, sigma_points, tau_points, include_image_charge, expected):
    ion = components.Ion(ion_name)
    solvents = [components.Solvent(s) for s in solvent_names]
    G_solv, _, _ = physics.calculate_equilibrium_fields(solvents, ion, volume_fractions, distance_to_electrode, sigma_points, tau_points, include_image_charge=include_image_charge, verbose=False)
    assert np.isclose(G_solv, expected)