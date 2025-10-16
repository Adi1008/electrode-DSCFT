# tests/test_constants.py

import numpy as np
import pytest
from electrode_DSCFT import constants

@pytest.mark.parametrize("temperature, expected_beta, expected_kcalbeta",
                         [(298.15, 2.428686773845424e+20, 1.687980087911691),
                          (313, 2.313459941284387e+20, 1.6078954096193951),
                          (273, 2.6524284308498645e+20, 1.8434844806258999)])
def test_physical_constants(temperature, expected_beta, expected_kcalbeta):
    """Test the physical constants at a given temperature."""
    beta = constants.calculate_beta(temperature)
    kcalbeta = constants.calculate_kcalbeta(temperature)
    assert np.isclose(beta, expected_beta, rtol=1e-5)
    assert np.isclose(kcalbeta, expected_kcalbeta, rtol=1e-5)