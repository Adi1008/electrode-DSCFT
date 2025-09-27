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
    """If we pass volume fractions that do not sum to 1 to calculate_fields, then a ValueError should be raised."""
    ion1 = components.Ion("fe2")
    ion2 = components.Ion("fe3")
    solvent1 = components.Solvent("water")
    solvent2 = components.Solvent("dmso")
    solvents = [solvent1, solvent2]
    volume_fractions = np.array([0.6, 0.5])  # Sum is 1.1, which is invalid
    d = 10.0  # Arbitrary distance
    with pytest.raises(ValueError, match="Volume fractions must sum to exactly 1."):
        physics.calculate_fields(solvents, ion1, ion2, volume_fractions, d)