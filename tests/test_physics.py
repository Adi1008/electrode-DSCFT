# tests/test_physics.py

import numpy as np
import pytest
from electrode_DSCFT import SolvationResult, components, physics


@pytest.mark.parametrize(
    "x, expected",
    [
        (np.array([1000, 1000, 1000]), 1000 + np.log(3)),
        (np.array([-1000, -1000, -1000]), -1000 + np.log(3)),
    ],
)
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
    distance_to_electrode = 10.0  # Arbitrary distance
    with pytest.raises(ValueError, match="Volume fractions must sum to 1."):
        physics.calculate_equilibrium_fields(
            solvents, ion, volume_fractions, distance_to_electrode
        )


def test_surface_gamma_requires_length():
    """Surface field requires a decay length when any gamma is set."""
    ion = components.Ion("li1")
    solvents = [components.Solvent("water", surface_gamma=-0.5)]
    with pytest.raises(ValueError, match="surface_length"):
        physics.calculate_equilibrium_fields(
            solvents,
            ion,
            [1.0],
            3.0,
            sigma_points=10,
            tau_points=10,
            image_charge_alpha=0.0,
            verbose=False,
        )


@pytest.mark.parametrize(
    "ion_name, solvent_names, volume_fractions, distance_to_electrode, sigma_points, tau_points, image_charge_alpha, expected",
    [
        ("li1", ["meoh"], [1.0], 3, 60, 100, 0.0, -104.30664974622975),
        (
            "li1",
            ["water", "dmso", "meoh", "mecn", "pyridine", "2propanol"],
            [0.1, 0.18, 0.18, 0.18, 0.18, 0.18],
            2.5,
            40,
            60,
            0.0,
            -123.55366502454352,
        ),
        (
            "li1",
            ["water", "dmso", "meoh", "mecn", "pyridine", "2propanol"],
            [0.1, 0.18, 0.18, 0.18, 0.18, 0.18],
            2.5,
            40,
            40,
            -1.0,
            -107.89785810028387,
        ),
        (
            "li1",
            ["water", "dmso", "meoh", "mecn", "pyridine", "2propanol"],
            [0.1, 0.18, 0.18, 0.18, 0.18, 0.18],
            20,
            40,
            40,
            -1.0,
            -134.60928037211372,
        ),
        (
            "li0",
            ["water", "dmso", "meoh", "mecn", "pyridine", "2propanol"],
            [0.1, 0.18, 0.18, 0.18, 0.18, 0.18],
            20,
            40,
            40,
            -1.0,
            6.223274352093608e-07,
        ),
    ],
)
def test_calculate_equilibrium_solvation_energy(
    ion_name,
    solvent_names,
    volume_fractions,
    distance_to_electrode,
    sigma_points,
    tau_points,
    image_charge_alpha,
    expected,
):
    ion = components.Ion(ion_name)
    solvents = [components.Solvent(s) for s in solvent_names]
    result = physics.calculate_equilibrium_fields(
        solvents,
        ion,
        volume_fractions,
        distance_to_electrode,
        sigma_points,
        tau_points,
        image_charge_alpha=image_charge_alpha,
        verbose=False,
    )
    assert isinstance(result, SolvationResult)
    assert result.kind == "equilibrium"
    assert np.isclose(result.energy_kcal_mol, expected)
    assert set(result.volume_fractions) == {solvent.name for solvent in solvents}
    assert "eps_eq" in result.fields


def test_calculate_nonequilibrium_fields_returns_result():
    """Non-equilibrium solver returns the standardized result object."""
    result = physics.calculate_nonequilibrium_fields(
        solvents=[components.Solvent("water")],
        initial_ion=components.Ion("li1"),
        final_ion=components.Ion("li0"),
        bulk_volume_fractions=[1.0],
        distance_to_electrode=3.0,
        sigma_points=10,
        tau_points=10,
        image_charge_alpha=0.0,
        verbose=False,
    )

    assert isinstance(result, SolvationResult)
    assert result.kind == "nonequilibrium"
    assert "delta_phi_el" in result.fields
    assert "water" in result.volume_fractions


@pytest.mark.parametrize(
    "initial_ion_name, final_ion_name, solvent_names, volume_fractions, distance_to_electrode, sigma_points, tau_points, image_charge_alpha, use_product_curve, expected",
    [
        (
            "li1",
            "li0",
            ["water", "dmso", "meoh", "mecn", "pyridine", "2propanol"],
            [0.1, 0.18, 0.18, 0.18, 0.18, 0.18],
            5,
            50,
            50,
            -1.0,
            True,
            33.89725727234333,
        ),
        (
            "li1",
            "li0",
            ["water", "dmso", "meoh", "mecn", "pyridine", "2propanol"],
            [0.1, 0.18, 0.18, 0.18, 0.18, 0.18],
            10,
            50,
            50,
            -1.0,
            True,
            37.99113873082109,
        ),
        (
            "li1",
            "li0",
            ["water", "dmso", "meoh", "mecn", "pyridine", "2propanol"],
            [0.1, 0.18, 0.18, 0.18, 0.18, 0.18],
            10,
            50,
            50,
            0.0,
            True,
            39.88584344196977,
        ),
    ],
)
def test_calculate_reorganization_energy(
    initial_ion_name,
    final_ion_name,
    solvent_names,
    volume_fractions,
    distance_to_electrode,
    sigma_points,
    tau_points,
    image_charge_alpha,
    use_product_curve,
    expected,
):
    ionR = components.Ion(initial_ion_name)
    ionP = components.Ion(final_ion_name)
    solvents = [components.Solvent(s) for s in solvent_names]
    lambda_reorg, _, _ = physics.calculate_reorganization_energy(
        solvents,
        ionR,
        ionP,
        volume_fractions,
        distance_to_electrode,
        sigma_points=sigma_points,
        tau_points=tau_points,
        image_charge_alpha=image_charge_alpha,
        verbose=False,
        use_product_curve=use_product_curve,
    )
    assert np.isclose(lambda_reorg, expected)


@pytest.mark.parametrize(
    "initial_ion_name, final_ion_name, solvent_names, volume_fractions, distance_to_electrode, num_points, zeta_range, image_charge_alpha, expected_G_R, expected_G_P",
    [
        (
            "li1",
            "li0",
            ["water", "dmso", "meoh", "mecn", "pyridine", "2propanol"],
            [0.1, 0.18, 0.18, 0.18, 0.18, 0.18],
            2.5,
            3,
            (-0.1, 1.1),
            0.0,
            [0, 8.03496597, 69.2281026],
            [38.17889863, 9.96047816, 0.0],
        ),
        (
            "li1",
            "li0",
            ["water", "dmso", "meoh", "mecn", "pyridine", "2propanol"],
            [0.1, 0.18, 0.18, 0.18, 0.18, 0.18],
            2.5,
            3,
            (-0.1, 1.1),
            -1.0,
            [0, 5.9721498, 59.69001595],
            [28.09876051, 8.05057317, 0.0],
        ),
    ],
)
def test_calculate_g_curves(
    initial_ion_name,
    final_ion_name,
    solvent_names,
    volume_fractions,
    distance_to_electrode,
    num_points,
    zeta_range,
    image_charge_alpha,
    expected_G_R,
    expected_G_P,
):
    ionR = components.Ion(initial_ion_name)
    ionP = components.Ion(final_ion_name)
    solvents = [components.Solvent(s) for s in solvent_names]
    zeta_vals, G_R, G_P = physics.calculate_g_curves(
        solvents,
        initial_ion=ionR,
        final_ion=ionP,
        bulk_volume_fractions=volume_fractions,
        distance=distance_to_electrode,
        zeta_range=zeta_range,
        num_points=num_points,
        image_charge_alpha=image_charge_alpha,
        verbose=False,
    )
    assert np.allclose(G_R, expected_G_R, rtol=1e-5)
    assert np.allclose(G_P, expected_G_P, rtol=1e-5)
