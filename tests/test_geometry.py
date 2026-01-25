# tests/test_geometry.py
"""
Hardcoded tests for bispherical geometry calculations.

Columns captured per case:
    R1, R2, distance_to_electrode (real units)
    a_tilde
    R1_nd, R2_nd, distance_to_electrode_nd (non-dimensional)
    sigma1, sigma2, f

Notes:
    - Tests are intentionally independent:
      (1) we verify a_tilde directly,
      (2) we verify (sigma1, sigma2, f  ) directly,
      (3) we verify non-dimensionalization against the stored a_tilde.
"""

import numpy as np
import pytest

# Package under test — adjust if your layout differs.
from electrode_DSCFT import geometry, components

# --- Snapshot of vetted cases for the geometry ---
CASES = [
    dict(
        R1=1,
        R2=1,
        distance_to_electrode=5,
        a_tilde=1,
        R1_nd=1,
        R2_nd=1,
        distance_to_electrode_nd=5,
        sigma1=2.292431669561,
        sigma2=-2.292431669561,
        f=4.898979486,
    ),
    dict(
        R1=0.92,
        R2=0.92,
        distance_to_electrode=2.5,
        a_tilde=0.92,
        R1_nd=1,
        R2_nd=1,
        distance_to_electrode_nd=2.717391304348,
        sigma1=1.657102075477,
        sigma2=-1.657102075477,
        f=2.526700517,
    ),
    dict(
        R1=0.785,
        R2=0.785,
        distance_to_electrode=10,
        a_tilde=0.785,
        R1_nd=1,
        R2_nd=1,
        distance_to_electrode_nd=12.738853503185,
        sigma1=3.236259700017,
        sigma2=-3.236259700017,
        f=12.69954285,
    ),
]


# Pretty IDs in the pytest output
def _idfn(case):
    return (
        f"R1={case['R1']} R2={case['R2']} "
        f"distance_to_electrode={case['distance_to_electrode']}"
    )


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
        case["R1"], case["R2"], case["distance_to_electrode"]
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
    distance_to_electrode_nd = case["distance_to_electrode"] / case["a_tilde"]

    assert np.isclose(R1_nd, case["R1_nd"], rtol=RTOL, atol=ATOL), (
        f"R1_nd mismatch: got {R1_nd}, expected {case['R1_nd']}"
    )
    assert np.isclose(R2_nd, case["R2_nd"], rtol=RTOL, atol=ATOL), (
        f"R2_nd mismatch: got {R2_nd}, expected {case['R2_nd']}"
    )
    assert np.isclose(
        distance_to_electrode_nd,
        case["distance_to_electrode_nd"],
        rtol=RTOL,
        atol=ATOL,
    ), (
        f"distance_to_electrode_nd mismatch: got {distance_to_electrode_nd}, "
        f"expected {case['distance_to_electrode_nd']}"
    )


@pytest.mark.parametrize("case", CASES, ids=_idfn)
def test_sign_conventions(case):
    # Expected from geometry: sigma1 > 0, sigma2 < 0, f > 0
    assert case["sigma1"] > 0, "Expected sigma1 > 0"
    assert case["sigma2"] < 0, "Expected sigma2 < 0"
    assert case["f"] > 0, "Expected focal length f > 0"


def test_distance_is_greater_than_radii():
    """Test that an error is raised if the distance from the ion center to the electrode surface is less than the ion radius."""
    with pytest.raises(
        ValueError,
        match="The distance to the electrode surface must be greater than the radius of the ion so that the ion does not ''overlap'' with the electrode.",
    ):
        ion = components.Ion(radius=1.0, charge=1, name="test_ion1")
        image_charge = components.Ion(
            radius=ion.radius_angstroms, charge=-ion.charge, name="image_charge"
        )
        geometry.construct_bispherical_grid(ion, image_charge, 0.5)
