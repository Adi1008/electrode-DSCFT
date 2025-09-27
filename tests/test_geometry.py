
# tests/test_geometry.py
"""
Hardcoded tests for bispherical geometry calculations.

Columns captured per case:
    R1, R2, d (real units)
    a_tilde
    R1_nd, R2_nd, d_nd (non-dimensional)
    sigma1, sigma2, f

Notes:
    - Tests are intentionally independent:
      (1) we verify a_tilde directly,
      (2) we verify (sigma1, sigma2, f  ) directly,
      (3) we verify non-dimensionalization against the stored a_tilde.
"""

import numpy as np
import pytest
import matplotlib

# Package under test — adjust if your layout differs.
from electrode_DSCFT import geometry

# --- Snapshot of vetted cases for the geometry ---
CASES = [
dict(R1=0.92, R2=0.785, d=5.5, a_tilde=0.84715542522, R1_nd=1.085987261147, R2_nd=0.926630434783, d_nd=6.492315148158, sigma1=1.766936301635, sigma2=-1.917823819517, f=3.085310836),
dict(R1=1, R2=1, d=5, a_tilde=1, R1_nd=1, R2_nd=1, d_nd=5, sigma1=1.566799236972, sigma2=-1.566799236972, f=2.291287847),
dict(R1=1, R2=2, d=10, a_tilde=1.333333333333, R1_nd=0.75, R2_nd=1.5, d_nd=7.5, sigma1=2.261324211121, sigma2=-1.598961991675, f=3.559340704),
dict(R1=0.5, R2=10, d=20, a_tilde=0.952380952381, R1_nd=0.525, R2_nd=10.5, d_nd=21, sigma1=3.40091925614, sigma2=-0.692313267815, f=7.864057632),
dict(R1=20, R2=1, d=40, a_tilde=1.904761904762, R1_nd=10.5, R2_nd=0.525, d_nd=21, sigma1=0.692313267815, sigma2=-3.40091925614, f=7.864057632),
]

# Pretty IDs in the pytest output
def _idfn(case):
    return f"R1={case['R1']} R2={case['R2']} d={case['d']}"

# Tolerances
RTOL = 1e-8
ATOL = 1e-10

@pytest.mark.parametrize("case", CASES, ids=_idfn)
def test_calculate_a_tilde(case):
    got = geometry.calculate_a_tilde(case["R1"], case["R2"])
    assert np.isclose(got, case["a_tilde"], rtol=RTOL, atol=ATOL), (
        f"a_tilde mismatch: got {got}, expected {case['a_tilde']}"
    )


@pytest.mark.parametrize("case", CASES, ids=_idfn)
def test_bispherical_parameters(case):
    sigma1, sigma2, f = geometry.calculate_bispherical_parameters(
        case["R1"], case["R2"], case["d"]
    )
    assert np.isclose(sigma1, case["sigma1"], rtol=RTOL, atol=ATOL), (
        f"sigma1 mismatch: got {sigma1}, expected {case['sigma1']}"
    )
    assert np.isclose(sigma2, case["sigma2"], rtol=RTOL, atol=ATOL), (
        f"sigma2 mismatch: got {sigma2}, expected {case['sigma2']}"
    )
    assert np.isclose(f, case["f"], rtol=RTOL, atol=ATOL), (
        f"focal length mismatch: got {f}, expected {case['f']}"
    )


@pytest.mark.parametrize("case", CASES, ids=_idfn)
def test_nondimensionalization(case):
    # Use the stored a_tilde snapshot for independence from the first test.
    R1_nd = case["R1"] / case["a_tilde"]
    R2_nd = case["R2"] / case["a_tilde"]
    d_nd  = case["d"]  / case["a_tilde"]

    assert np.isclose(R1_nd, case["R1_nd"], rtol=RTOL, atol=ATOL), (
        f"R1_nd mismatch: got {R1_nd}, expected {case['R1_nd']}"
    )
    assert np.isclose(R2_nd, case["R2_nd"], rtol=RTOL, atol=ATOL), (
        f"R2_nd mismatch: got {R2_nd}, expected {case['R2_nd']}"
    )
    assert np.isclose(d_nd, case["d_nd"], rtol=RTOL, atol=ATOL), (
        f"d_nd mismatch: got {d_nd}, expected {case['d_nd']}"
    )


@pytest.mark.parametrize("case", CASES, ids=_idfn)
def test_sign_conventions(case):
    # Expected from geometry: sigma1 > 0, sigma2 < 0, f > 0
    assert case["sigma1"] > 0, "Expected sigma1 > 0"
    assert case["sigma2"] < 0, "Expected sigma2 < 0"
    assert case["f"] > 0, "Expected focal length f > 0"
    
def test_distance_is_greater_than_radii():
    """Test that an error is raised if the distance is not greater than the sum of the radii."""
    with pytest.raises(ValueError, match="The center-to-center distance between the two ions must be greater than the sum of the ion radii."):
        geometry.calculate_bispherical_parameters(1.0, 1.0, 1.5)
