# test_components.py
import pytest
from pathlib import Path
from unittest.mock import patch, mock_open, MagicMock
from electrode_DSCFT.geometry import nondimensionalize_length, calculate_a_tilde
from electrode_DSCFT.geometry import BisphericalGrid
import numpy as np

@pytest.mark.parametrize("length, a_tilde, expected", [
    (10.0, 2.0, 5.0),
    (0.0, 1.0, 0.0),
    (100.0, 10.0, 10.0)
])
def test_nondimensionalize_length_normal(length, a_tilde, expected):
    """Test normal operation of nondimensionalize_length."""
    assert nondimensionalize_length(length, a_tilde) == expected

def test_nondimensionalize_length_small_a_tilde():
    """Test with very small a_tilde values."""
    assert np.isclose(nondimensionalize_length(1.0, 1e-5), 1e5)

def test_nondimensionalize_length_large_values():
    """Test with large length values."""
    assert nondimensionalize_length(1e6, 2.0) == 5e5

def test_nondimensionalize_length_zero_a_tilde():
    """Test that ValueError is raised when a_tilde is zero."""
    with pytest.raises(ValueError, match="a_tilde must not be zero"):
        nondimensionalize_length(10.0, 0.0)

def test_nondimensionalize_length_negative_length():
    """Test that ValueError is raised when length is negative."""
    with pytest.raises(ValueError, match="Length must not be negative"):
        nondimensionalize_length(-5.0, 2.0)

