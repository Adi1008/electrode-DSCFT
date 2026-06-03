"""Tests for field and free-energy physics calculations."""

import numpy as np
import pytest
from scipy.integrate import trapezoid

from electrode_DSCFT import SolvationResult, components, constants, physics

EXPECTED_COMPONENT_NAMES = set(physics.FREE_ENERGY_COMPONENTS) | {"reference"}


def _assert_decomposition(result):
    contributions = result.energy_contributions_kcal_mol
    assert set(contributions) == EXPECTED_COMPONENT_NAMES

    local_sum = sum(
        result.fields[f"g_{name}_local"] for name in physics.FREE_ENERGY_COMPONENTS
    )
    np.testing.assert_allclose(result.fields["g_local"], local_sum, rtol=1e-12, atol=1e-12)

    kcal_beta = constants.calculate_kcalbeta(result.metadata["temperature"])
    integral_scale = result.grid["tau_gap"] * result.grid["sigma_gap"]
    for name in physics.FREE_ENERGY_COMPONENTS:
        integrated = (
            trapezoid(trapezoid(result.fields[f"g_{name}_local"], axis=0), axis=0)
            * integral_scale
        )
        assert np.isclose(contributions[name], integrated / kcal_beta)

    reconstructed = (
        sum(contributions[name] for name in physics.FREE_ENERGY_COMPONENTS)
        - contributions["reference"]
    )
    assert np.isclose(result.energy_kcal_mol, reconstructed)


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
        ("li1", ["meoh"], [1.0], 3, 60, 100, 0.0, -104.3066497452619),
        (
            "li1",
            ["water", "dmso", "meoh", "mecn", "pyridine", "2propanol"],
            [0.1, 0.18, 0.18, 0.18, 0.18, 0.18],
            2.5,
            40,
            60,
            0.0,
            -123.55366502768973,
        ),
        (
            "li1",
            ["water", "dmso", "meoh", "mecn", "pyridine", "2propanol"],
            [0.1, 0.18, 0.18, 0.18, 0.18, 0.18],
            2.5,
            40,
            40,
            -1.0,
            -107.89785810110362,
        ),
        (
            "li1",
            ["water", "dmso", "meoh", "mecn", "pyridine", "2propanol"],
            [0.1, 0.18, 0.18, 0.18, 0.18, 0.18],
            20,
            40,
            40,
            -1.0,
            -134.60928103569648,
        ),
        (
            "li0",
            ["water", "dmso", "meoh", "mecn", "pyridine", "2propanol"],
            [0.1, 0.18, 0.18, 0.18, 0.18, 0.18],
            20,
            40,
            40,
            -1.0,
            -6.713055241079238e-13,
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
    """Equilibrium solvation energies match decomposed legacy-reference snapshots."""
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
        reference_model="legacy",
        verbose=False,
    )
    assert isinstance(result, SolvationResult)
    assert result.kind == "equilibrium"
    assert np.isclose(result.energy_kcal_mol, expected)
    assert set(result.volume_fractions) == {solvent.name for solvent in solvents}
    assert "eps_eq" in result.fields
    assert result.metadata["reference_model"] == "legacy"
    _assert_decomposition(result)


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
    _assert_decomposition(result)


def test_surface_affinity_is_included_in_equilibrium_and_nonequilibrium_energy():
    """Surface affinity contributes explicitly in both solver paths."""
    solvents = [components.Solvent("water", surface_gamma=-0.5, surface_length=3.0)]
    equilibrium = physics.calculate_equilibrium_fields(
        solvents=solvents,
        ion=components.Ion("li1"),
        bulk_volume_fractions=[1.0],
        distance_to_electrode=3.0,
        sigma_points=10,
        tau_points=10,
        image_charge_alpha=0.0,
        verbose=False,
    )
    nonequilibrium = physics.calculate_nonequilibrium_fields(
        solvents=solvents,
        initial_ion=components.Ion("li1"),
        final_ion=components.Ion("li0"),
        bulk_volume_fractions=[1.0],
        distance_to_electrode=3.0,
        sigma_points=10,
        tau_points=10,
        image_charge_alpha=0.0,
        verbose=False,
    )

    assert equilibrium.energy_contributions_kcal_mol["surface"] < 0.0
    assert nonequilibrium.energy_contributions_kcal_mol["surface"] < 0.0
    _assert_decomposition(equilibrium)
    _assert_decomposition(nonequilibrium)


def test_vacuum_reference_models_match_expected_formulas():
    """Finite-cavity mode adds the manuscript correction to the legacy reference."""
    q1 = 1.0
    q2 = -1.0
    a1 = 1.0
    distance_nd = 2.5
    legacy = physics._calculate_vacuum_correction(
        q1, q2, a1, distance_nd, reference_model="legacy"
    )
    finite_cavity_term = (1 / (8 * distance_nd)) * (
        (4 * a1 * distance_nd) / (4 * distance_nd**2 - a1**2)
        - np.log((2 * distance_nd + a1) / (2 * distance_nd - a1))
    )
    finite_cavity = physics._calculate_vacuum_correction(
        q1, q2, a1, distance_nd, reference_model="finite_cavity"
    )

    assert np.isclose(legacy, 0.4)
    assert np.isclose(finite_cavity, legacy - 0.5 * q2**2 * finite_cavity_term)


def test_finite_cavity_reference_is_the_default():
    """Default solver results use the corrected manuscript reference."""
    kwargs = {
        "solvents": [components.Solvent("water")],
        "ion": components.Ion("li1"),
        "bulk_volume_fractions": [1.0],
        "distance_to_electrode": 3.0,
        "sigma_points": 10,
        "tau_points": 10,
        "image_charge_alpha": -1.0,
        "verbose": False,
    }
    finite_cavity = physics.calculate_equilibrium_fields(**kwargs)
    legacy = physics.calculate_equilibrium_fields(**kwargs, reference_model="legacy")

    assert finite_cavity.metadata["reference_model"] == "finite_cavity"
    assert (
        finite_cavity.energy_contributions_kcal_mol["reference"]
        < legacy.energy_contributions_kcal_mol["reference"]
    )
    assert finite_cavity.energy_kcal_mol > legacy.energy_kcal_mol


def test_invalid_reference_model_raises():
    """Reference selector accepts only the implemented vacuum models."""
    with pytest.raises(ValueError, match="reference_model"):
        physics.calculate_equilibrium_fields(
            solvents=[components.Solvent("water")],
            ion=components.Ion("li1"),
            bulk_volume_fractions=[1.0],
            distance_to_electrode=3.0,
            reference_model="unknown",
            verbose=False,
        )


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
            33.89725728807022,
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
            37.99113887269792,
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
            39.88584358380524,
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
    """Reorganization energies match decomposed legacy-reference snapshots."""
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
        reference_model="legacy",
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
            [0, 8.034965967229468, 69.22810259532483],
            [38.178898627869295, 9.960478158435604, 0.0],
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
            [0, 5.972149797329308, 59.69001594527569],
            [28.098760514998208, 8.050573168422188, 0.0],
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
    """G-curves match decomposed legacy-reference snapshots."""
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
        reference_model="legacy",
        verbose=False,
    )
    assert np.allclose(G_R, expected_G_R, rtol=1e-5)
    assert np.allclose(G_P, expected_G_P, rtol=1e-5)
