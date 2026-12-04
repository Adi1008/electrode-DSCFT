"""Tests for field and free-energy physics calculations."""

import dataclasses
import warnings
from decimal import Decimal, localcontext

import numpy as np
import pytest
from scipy.integrate import trapezoid

from electrode_DSCFT import (
    SolvationResult,
    System,
    components,
    constants,
    geometry,
    physics,
)

EXPECTED_TERM_NAMES = {
    "translation", "mixing", "orientational", "polarization", "field", "surface"
}


def _assert_decomposition(result):
    ion = result.metadata.get("ion", result.metadata.get("initial_ion"))
    image_charge = ion.charge * result.metadata["image_charge_factor"]
    displacement = np.hypot(
        *physics._calculate_displacement_fields([ion.charge, image_charge], result.grid)
    )
    np.testing.assert_allclose(
        result.fields["equilibrium_field_magnitude"] * result.fields["eps_eq"],
        displacement,
        rtol=1e-8,
        atol=1e-10,
    )
    terms = result.energy_terms_kcal_mol
    assert set(terms) == EXPECTED_TERM_NAMES

    local_sum = sum(
        result.fields[f"g_{name}_local"] for name in physics.FREE_ENERGY_TERMS
    )
    np.testing.assert_allclose(
        result.fields["g_local"], local_sum, rtol=1e-12, atol=1e-12
    )

    kcal_beta = constants.calculate_kcalbeta(result.metadata["temperature"])
    integral_scale = result.grid["tau_gap"] * result.grid["sigma_gap"]
    for name in physics.FREE_ENERGY_TERMS:
        integrated = (
            trapezoid(trapezoid(result.fields[f"g_{name}_local"], axis=0), axis=0)
            * integral_scale
        )
        expected = integrated / kcal_beta
        if name == "field":
            expected -= result.metadata["vacuum_reference_kcal_mol"]
        assert terms[name] == pytest.approx(expected, abs=1e-10)

    assert result.energy_kcal_mol == pytest.approx(sum(terms.values()), abs=1e-10)

    # Check the molecular harmonic cost in physical units, using this state's
    # composition and screened field (the relaxed electronic field for P|R).
    a_tilde = result.grid["parameters"]["a_tilde"]
    e0 = constants.E / (4 * np.pi * constants.EPSILON_0 * a_tilde**2)
    field = e0 * result.fields.get(
        "electronic_field_magnitude", result.fields["equilibrium_field_magnitude"]
    )
    density_p = sum(
        0.5 * result.volume_fractions[s.name] / s.molecular_volume_si
        * s.polarizability_si * field**2
        for s in result.metadata["solvents"]
    )
    density_field = 0.5 * constants.EPSILON_0 * field**2
    jacobian = (
        2 * np.pi * (result.grid["parameters"]["f"] * a_tilde)**3
        * result.grid["metric_factor"]
    )
    beta = constants.calculate_beta(result.metadata["temperature"])
    np.testing.assert_allclose(
        result.fields["g_polarization_local"], beta * jacobian * density_p,
        rtol=1e-12, atol=1e-12,
    )
    np.testing.assert_allclose(
        result.fields["g_field_local"], beta * jacobian * density_field,
        rtol=1e-12, atol=1e-12,
    )
    assert terms["polarization"] >= 0.0
    # Independently reconstruct the former combined electronic integral.
    old_electronic = (
        trapezoid(trapezoid(
            beta * jacobian * (density_p + density_field), axis=0
        ), axis=0) * integral_scale / kcal_beta
    )
    assert terms["polarization"] + terms["field"] == pytest.approx(
        old_electronic - result.metadata["vacuum_reference_kcal_mol"], abs=1e-10
    )


E = constants.E
EPSILON_0 = constants.EPSILON_0
BETA = constants.calculate_beta()
KCAL_BETA = constants.calculate_kcalbeta()

# Weak-dipole, small-volume solvent: nearly linear response but a
# non-trivial dielectric constant (eps_s ~ 4.3, eps_inf ~ 1.8).
LINEAR_SOLVENT = components.Solvent(
    name="linear_test_solvent",
    dipole_moment=0.12,  # Debye
    molecular_volume=0.6,  # Angstrom^3
    polarizability=0.04,  # Angstrom^3
)

ION_RADIUS_ANGSTROM = 4.0
DISTANCE_ANGSTROM = 8.0
GRID_POINTS = 40


def dscft_lambda_kcal_mol(charge_reactant, charge_product, image_charge_factor):
    """Full DSCFT reorganization energy for the linear test solvent."""
    ion_reactant = components.Ion(
        charge=charge_reactant, radius=ION_RADIUS_ANGSTROM, name="reactant"
    )
    ion_product = components.Ion(
        charge=charge_product, radius=ION_RADIUS_ANGSTROM, name="product"
    )
    lambda_reorg, _, _, _ = physics.calculate_reorganization_energy(
        solvents=[LINEAR_SOLVENT],
        ion_reactant=ion_reactant,
        ion_product=ion_product,
        bulk_volume_fractions=[1.0],
        distance_to_electrode=DISTANCE_ANGSTROM,
        sigma_points=GRID_POINTS,
        tau_points=GRID_POINTS,
        image_charge_factor=image_charge_factor,
    )
    return lambda_reorg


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
            image_charge_factor=0.0,
        )


@pytest.mark.parametrize(
    "ion_name, solvent_names, volume_fractions, distance_to_electrode, sigma_points, tau_points, image_charge_factor, expected",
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
            -123.572266584602,
        ),
        (
            "li1",
            ["water", "dmso", "meoh", "mecn", "pyridine", "2propanol"],
            [0.1, 0.18, 0.18, 0.18, 0.18, 0.18],
            2.5,
            40,
            40,
            -1.0,
            -107.8669169038882,
        ),
        (
            "li1",
            ["water", "dmso", "meoh", "mecn", "pyridine", "2propanol"],
            [0.1, 0.18, 0.18, 0.18, 0.18, 0.18],
            20,
            40,
            40,
            -1.0,
            -134.6410260131377,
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
    image_charge_factor,
    expected,
):
    """Equilibrium solvation energies match stored snapshots."""
    ion = components.Ion(ion_name)
    solvents = [components.Solvent(s) for s in solvent_names]
    result = physics.calculate_equilibrium_fields(
        solvents,
        ion,
        volume_fractions,
        distance_to_electrode,
        sigma_points,
        tau_points,
        image_charge_factor=image_charge_factor,
    )
    assert isinstance(result, SolvationResult)
    assert result.kind == "equilibrium"
    assert np.isclose(result.energy_kcal_mol, expected)
    assert set(result.volume_fractions) == {solvent.name for solvent in solvents}
    assert "eps_eq" in result.fields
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
        image_charge_factor=0.0,
    )

    assert isinstance(result, SolvationResult)
    assert result.kind == "nonequilibrium"
    assert "electronic_field_magnitude" in result.fields
    assert "water" in result.volume_fractions
    _assert_decomposition(result)


@pytest.mark.parametrize("surface_gamma", [-0.5, 0.5])
def test_pure_solvent_surface_background_cancels_in_both_paths(surface_gamma):
    """A composition-only wall potential cancels for an incompressible pure solvent."""
    results = []
    for gamma in (0.0, surface_gamma):
        kwargs = dict(
            solvents=[
                components.Solvent("water", surface_gamma=gamma, surface_length=3.0)
            ],
            bulk_volume_fractions=[1.0],
            distance_to_electrode=3.0,
            sigma_points=10,
            tau_points=10,
            image_charge_factor=0.0,
        )
        results.append(
            (
                physics.calculate_equilibrium_fields(
                    ion=components.Ion("li1"), **kwargs
                ),
                physics.calculate_nonequilibrium_fields(
                    initial_ion=components.Ion("li1"),
                    final_ion=components.Ion("li0"),
                    **kwargs,
                ),
            )
        )
    for without_surface, with_surface in zip(*results):
        assert with_surface.energy_kcal_mol == pytest.approx(
            without_surface.energy_kcal_mol, abs=1e-9
        )
        assert with_surface.energy_terms_kcal_mol["surface"] == 0.0
        np.testing.assert_array_equal(with_surface.fields["g_surface_local"], 0.0)
        np.testing.assert_allclose(
            with_surface.fields["equilibrium_field_magnitude"],
            without_surface.fields["equilibrium_field_magnitude"],
            atol=1e-12,
            rtol=1e-12,
        )
        _assert_decomposition(with_surface)


@pytest.mark.parametrize("surface_gamma", [-0.5, 0.5])
@pytest.mark.parametrize("grid_points", [10, 20, 40])
def test_neutral_cavity_has_zero_surface_excess_energy(surface_gamma, grid_points):
    """Subtract the entire wall-equilibrated solvent, including its entropy."""
    ion = components.Ion(charge=0.0, radius=3.31)
    kwargs = dict(
        solvents=[
            components.Solvent("water", surface_gamma=surface_gamma),
            components.Solvent("meoh"),
        ],
        bulk_volume_fractions=[0.03, 0.97],
        distance_to_electrode=5.0,
        sigma_points=grid_points,
        tau_points=grid_points,
        surface_length=2.0,
    )
    for result in (
        physics.calculate_equilibrium_fields(ion=ion, **kwargs),
        physics.calculate_nonequilibrium_fields(
            initial_ion=ion, final_ion=ion, **kwargs
        ),
    ):
        assert result.energy_kcal_mol == pytest.approx(0.0, abs=1e-8)
        for value in result.energy_terms_kcal_mol.values():
            assert value == pytest.approx(0.0, abs=1e-8)
        assert np.ptp(result.volume_fractions["water"]) > 0.005
        assert result.metadata["solvent_reference"] == "neutral_cavity_at_same_surface"
        _assert_decomposition(result)


def test_surface_reference_matches_equal_volume_boltzmann_partition():
    """For equal molecular volumes the neutral composition is known analytically."""
    bulk = np.array([0.2, 0.8])
    beta_u = np.array([-2.0, 0.5])
    csts = {
        "scale_v": np.ones(2),
        "mu_ratio": np.array([1.0, 2.0]),
        "alpha_vol": np.ones(2),
    }
    expected = bulk * np.exp(-beta_u)
    expected /= expected.sum()
    reference = physics._solvent_reference_volume_fractions_array(
        csts, bulk, beta_u[None, :], 1
    )
    np.testing.assert_allclose(reference[0], expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "use_product_curve, expected",
    [(True, 11.833169115268788), (False, 12.566708064220506)],
)
def test_surface_reference_preserves_fixed_cavity_reorganization(
    use_product_curve, expected
):
    """Both lambda constructions retain the energies from before background subtraction."""
    lam, _, _, _ = physics.calculate_reorganization_energy(
        solvents=[
            components.Solvent("water", surface_gamma=-0.5),
            components.Solvent("meoh"),
        ],
        ion_reactant=components.Ion(charge=3, radius=3.31),
        ion_product=components.Ion(charge=2, radius=3.31),
        bulk_volume_fractions=[0.03, 0.97],
        distance_to_electrode=5.0,
        sigma_points=12,
        tau_points=12,
        surface_length=2.0,
        use_product_curve=use_product_curve,
    )
    assert lam == pytest.approx(expected, rel=0.0, abs=1e-8)


def test_surface_excess_solvation_energy_converges_with_grid():
    """Refinement must approach a finite excess, not grow with electrode area."""
    energies = []
    for points in (10, 20, 40):
        result = physics.calculate_equilibrium_fields(
            solvents=[
                components.Solvent("water", surface_gamma=-0.5),
                components.Solvent("meoh"),
            ],
            ion=components.Ion(charge=2, radius=3.31),
            bulk_volume_fractions=[0.03, 0.97],
            distance_to_electrode=5.0,
            sigma_points=points,
            tau_points=points,
            surface_length=2.0,
        )
        energies.append(result.energy_kcal_mol)
        assert result.energy_terms_kcal_mol["surface"] < 0.0
        _assert_decomposition(result)
    differences = np.abs(np.diff(energies))
    assert differences[1] < 0.4 * differences[0]
    assert differences[1] < 0.2  # kcal/mol


def test_analytic_references_match_si_formulas():
    """The vacuum reference and linear-response lambda match their SI expressions."""
    charge, radius, distance, image_charge_factor = 2.0, 4.0, 8.0, -0.5
    a_m, d_m = radius * 1e-10, distance * 1e-10
    finite_cavity = (1.0 / (8.0 * d_m)) * (
        4.0 * a_m * d_m / (4.0 * d_m**2 - a_m**2)
        - np.log((2.0 * d_m + a_m) / (2.0 * d_m - a_m))
    )
    geometry_factor = (
        1.0 / a_m
        + image_charge_factor / (2.0 * d_m)
        - 1.0 / (4.0 * d_m)
        + image_charge_factor**2 * (1.0 / (4.0 * d_m) - finite_cavity)
    )
    reference_joule = (charge * E) ** 2 / (8.0 * np.pi * EPSILON_0) * geometry_factor
    reference = physics.vacuum_reference_energy(
        charge, radius, distance, image_charge_factor
    )
    assert reference == pytest.approx(reference_joule * BETA / KCAL_BETA, rel=1e-13)
    assert physics.linear_response_lambda(
        charge, radius, distance, image_charge_factor, 1.8, 4.3
    ) == pytest.approx(reference * (1.0 / 1.8 - 1.0 / 4.3), rel=1e-13)

    coulomb = E**2 / (4 * np.pi * EPSILON_0 * 1e-10) * BETA / KCAL_BETA  # e^2 / 1 A
    # Without an image only the Born term and the excluded half-space remain.
    assert physics.vacuum_reference_energy(1.0, 1.0, 2.5, 0.0) == pytest.approx(
        coulomb * (1.0 / 2.0 - 1.0 / (8.0 * 2.5)), rel=1e-13
    )
    # A grounded metal far away gives Marcus's (1/a - 1/(2d)) geometry.
    assert physics.vacuum_reference_energy(1.0, 1.0, 1e6) == pytest.approx(
        coulomb * 0.5 * (1.0 - 1.0 / 2e6), rel=1e-12
    )


def test_driver_subtracts_the_vacuum_reference_of_its_own_geometry():
    """The stored reference is the analytic one for the charge, cavity and image."""
    ion = components.Ion("li1")
    result = physics.calculate_equilibrium_fields(
        solvents=[components.Solvent("water")],
        ion=ion,
        bulk_volume_fractions=[1.0],
        distance_to_electrode=3.0,
        sigma_points=10,
        tau_points=10,
        image_charge_factor=-0.5,
    )
    expected = physics.vacuum_reference_energy(
        ion.charge, ion.radius_angstroms, 3.0, -0.5
    )
    assert result.metadata["vacuum_reference_kcal_mol"] == expected


def test_bulk_dielectric_constants_are_the_zero_field_solver_response():
    """The helper returns the mixture response the local solver has at E = 0."""
    solvents = [components.Solvent(name) for name in ("water", "meoh", "dmso")]
    bulk = np.array([0.2, 0.5, 0.3])
    csts = physics._calculate_constants(
        *physics._make_solvent_arrays(solvents), 1.0, 3e-10, 1e-29, 310.0
    )
    chi_el, chi_or, _ = physics._susceptibilities_array(
        csts, bulk[None, :], np.zeros(1)
    )
    eps_inf, eps_s = physics.bulk_dielectric_constants(
        solvents, bulk, temperature=310.0
    )
    assert eps_inf == pytest.approx(1.0 + chi_el[0], rel=1e-13)
    assert eps_s == pytest.approx(1.0 + chi_el[0] + chi_or[0], rel=1e-13)


@pytest.mark.parametrize(
    "initial_ion_name, final_ion_name, solvent_names, volume_fractions, distance_to_electrode, sigma_points, tau_points, image_charge_factor, use_product_curve, expected",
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
            33.89155033534567,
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
            37.98256555929558,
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
            39.87690461029053,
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
    image_charge_factor,
    use_product_curve,
    expected,
):
    """Reorganization energies match stored snapshots."""
    ionR = components.Ion(initial_ion_name)
    ionP = components.Ion(final_ion_name)
    solvents = [components.Solvent(s) for s in solvent_names]
    lambda_reorg, _, _, _ = physics.calculate_reorganization_energy(
        solvents,
        ionR,
        ionP,
        volume_fractions,
        distance_to_electrode,
        sigma_points=sigma_points,
        tau_points=tau_points,
        image_charge_factor=image_charge_factor,
        use_product_curve=use_product_curve,
    )
    assert np.isclose(lambda_reorg, expected)


@pytest.mark.parametrize(
    "initial_ion_name, final_ion_name, solvent_names, volume_fractions, distance_to_electrode, num_points, zeta_range, image_charge_factor, expected_G_R, expected_G_P",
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
            [0.0, 8.053363144955938, 69.2532359324145],
            [38.16503974847065, 9.958467553952202, 0.0],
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
            [0.0, 5.998297578413371, 59.722671904542835],
            [28.086551302633943, 8.04823454085561, 0.0],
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
    image_charge_factor,
    expected_G_R,
    expected_G_P,
):
    """Curve shapes match snapshots; absolute zeros are tested independently."""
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
        sigma_points=40,
        tau_points=40,
        image_charge_factor=image_charge_factor,
        verbose=False,
    )
    assert np.allclose(G_R - G_R[0], expected_G_R, rtol=1e-5)
    assert np.allclose(G_P - G_P[-1], expected_G_P, rtol=1e-5)


def test_unchanged_charge_has_zero_reorganization_in_mixture():
    """Freezing an equilibrium mixture without changing charge costs no energy."""
    ion = components.Ion("fe2hydrated")
    lam, _, _, _ = physics.calculate_reorganization_energy(
        solvents=[components.Solvent("water"), components.Solvent("meoh")],
        ion_reactant=ion,
        ion_product=ion,
        bulk_volume_fractions=[0.03, 0.97],
        distance_to_electrode=5.0,
        sigma_points=12,
        tau_points=12,
    )
    assert lam == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize(
    ("image_charge_factor", "rel_tol"),
    [
        (-1.0, 0.01),
        (-0.5, 0.01),
        (0.0, 0.02),
    ],
)
def test_marcus_limit_recovered_for_linear_solvent(image_charge_factor, rel_tol):
    """Reproduce the analytic linear-response lambda for a nearly linear solvent.

    Parametrized across electrode-response strengths kappa_im.
    """
    eps_inf, eps_s = physics.bulk_dielectric_constants([LINEAR_SOLVENT], [1.0])
    lambda_dscft = dscft_lambda_kcal_mol(1, 0, image_charge_factor)
    lambda_analytic = physics.linear_response_lambda(
        1.0,
        ION_RADIUS_ANGSTROM,
        DISTANCE_ANGSTROM,
        image_charge_factor,
        eps_inf,
        eps_s,
    )
    assert lambda_dscft == pytest.approx(lambda_analytic, rel=rel_tol)


def test_lambda_depends_only_on_charge_transferred_in_linear_limit():
    """Check lambda depends on (delta q)^2, not absolute valence, when linear.

    The 2+/1+ couple must match the 1+/0 couple in the linear regime.
    """
    lambda_10 = dscft_lambda_kcal_mol(1, 0, -1.0)
    lambda_21 = dscft_lambda_kcal_mol(2, 1, -1.0)
    assert lambda_21 == pytest.approx(lambda_10, rel=0.01)


def test_bulk_dielectric_matches_debye_expression():
    """Check the far-field equilibrium permittivity approaches the bulk value.

    The analytic zero-field (Debye/Langevin) expression sets the reference.
    """
    water = components.Solvent("water")
    _, eps_s_analytic = physics.bulk_dielectric_constants([water], [1.0])
    result = physics.calculate_equilibrium_fields(
        solvents=[water],
        ion=components.Ion("li1"),
        bulk_volume_fractions=[1.0],
        distance_to_electrode=3.0,
        sigma_points=GRID_POINTS,
        tau_points=GRID_POINTS,
    )
    eps_far_field = float(np.max(result.fields["eps_eq"]))
    assert eps_far_field == pytest.approx(eps_s_analytic, rel=0.01)


def test_absent_solvent_stays_exactly_absent():
    """An absent reservoir species must not be inserted by numerical clipping."""
    csts = {
        "scale_v": np.array([1.0, 2.0]),
        "mu_ratio": np.array([2.0, 1.0]),
        "alpha_vol": np.array([1.0, 0.5]),
    }
    _, local = physics._solve_u_equil_array(csts, [0.0, 1.0], np.array([2.0]))
    np.testing.assert_array_equal(local, [[0.0, 1.0]])


def test_log_partition_is_even_and_finite():
    """Dipole partition functions are invariant under field reversal."""
    x = np.array([0.0, 1e-5, 0.1, 1.0, 20.0, 1000.0])
    np.testing.assert_allclose(physics.log_sinhc(-x), physics.log_sinhc(x))
    assert np.all(np.isfinite(physics.log_sinhc(-x)))


def test_weak_field_solves_constitutive_equation():
    """The zero-field Debye limit holds without an artificial field cutoff."""
    csts = {
        "mu_ratio": np.array([0.01]),
        "mu_ratio_pref": np.array([1.0]),
        "alpha_ratio": np.array([1.0]),
        "alpha_vol": np.zeros(1),
        "scale_v": np.ones(1),
        "scale_a3": np.ones(1),
        "g_coeff": 1.0,
    }
    magnitude = np.array([0.0, 1e-20, 1e-14])
    state = physics._calculate_equilibrium_fields_array(
        csts,
        [1.0],
        {"D_x": magnitude, "D_z": np.zeros(3)},
        {"metric_factor": np.ones(3), "z": np.ones(3)},
    )
    np.testing.assert_allclose(state["chi_or"], 0.01 / 3.0, rtol=1e-12)
    np.testing.assert_allclose(
        state["field_magnitude"], magnitude / (2.0 + 0.01 / 3.0), rtol=1e-10, atol=0.0
    )


def test_g_curves_do_not_depend_on_sampling_and_preserve_equilibrium_zeros():
    """Adding equilibrium points must not shift the energies at shared points."""
    opts = dict(
        solvents=[LINEAR_SOLVENT],
        initial_ion=components.Ion(charge=1, radius=4.0),
        final_ion=components.Ion(charge=0, radius=4.0),
        bulk_volume_fractions=[1.0],
        distance=8.0,
        sigma_points=8,
        tau_points=8,
        zeta_range=(-0.5, 1.5),
        verbose=False,
        overpotential=2.5,
    )
    _, coarse_r, coarse_p = physics.calculate_g_curves(**opts, num_points=3)
    _, fine_r, fine_p = physics.calculate_g_curves(**opts, num_points=5)
    np.testing.assert_allclose(coarse_r, fine_r[::2], atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(coarse_p, fine_p[::2], atol=1e-9, rtol=0.0)
    assert fine_r[1] == pytest.approx(0.0, abs=1e-9)
    assert fine_p[3] == pytest.approx(2.5, abs=1e-9)
    assert coarse_r[0] > 0.0
    assert coarse_p[-1] > 2.5


def test_curves_and_reorganization_build_each_cavity_grid_once(monkeypatch):
    """The grid depends on the cavity, not the charge, so each surface needs one."""
    built = []
    construct = geometry.construct_bispherical_grid

    def counting(ion, *args, **kwargs):
        built.append(ion.radius_angstroms)
        return construct(ion, *args, **kwargs)

    monkeypatch.setattr(geometry, "construct_bispherical_grid", counting)
    reactant = components.Ion(charge=3, radius=3.0)
    product = components.Ion(charge=2, radius=3.5)
    opts = dict(
        solvents=[components.Solvent("water")], bulk_volume_fractions=[1.0],
        sigma_points=8, tau_points=8,
    )
    physics.calculate_g_curves(
        initial_ion=reactant, final_ion=product, distance=6.0, num_points=4, verbose=False, **opts
    )
    assert built == [3.0, 3.5]
    built.clear()
    physics.calculate_reorganization_energy(
        ion_reactant=reactant, ion_product=product, distance_to_electrode=6.0, **opts
    )
    assert built == [3.5]


def test_state_in_a_shared_cavity_setup_records_its_own_charges():
    """A grid built for one charge must not label another charge's state."""
    solvents = [components.Solvent("water")]
    args = ([1.0], 6.0, 8, 8, -0.5, constants.DEFAULT_TEMP, None)
    setup = physics._make_cavity_setup(
        solvents, components.Ion(charge=3, radius=3.0), *args
    )
    ion = components.Ion(charge=2, radius=3.0)
    shared = physics._calculate_fields(setup, "equilibrium", ion)
    direct = physics.calculate_equilibrium_fields(solvents, ion, *args)
    assert (shared.grid["ion1_charge"], shared.grid["ion2_charge"]) == (2, -1.0)
    assert setup["grid"]["ion1_charge"] == 3
    assert shared.energy_kcal_mol == direct.energy_kcal_mol


@pytest.mark.parametrize(
    "fractions", [[-0.1, 1.1], [np.nan, np.nan], [1.0], [[0.5, 0.5]]]
)
def test_invalid_compositions_are_rejected(fractions):
    """Invalid reservoir data must never produce a plausible-looking result."""
    with pytest.raises(ValueError):
        physics.calculate_equilibrium_fields(
            [components.Solvent("water"), components.Solvent("meoh")],
            components.Ion("fe2hydrated"),
            fractions,
            5.0,
            sigma_points=4,
            tau_points=4,
        )


@pytest.mark.parametrize("length", [0.0, -1.0, np.nan, np.inf])
def test_invalid_surface_length_is_not_silently_disabled(length):
    """A requested surface interaction cannot disappear through bad parameters."""
    with pytest.raises(ValueError, match="surface_length"):
        physics._resolve_surface_length([components.Solvent("water")], length)


def test_duplicate_solvent_names_cannot_overwrite_composition_fields():
    """Each solvent species needs an unambiguous key in the result."""
    solvents = [components.Solvent("water"), components.Solvent("water")]
    with pytest.raises(ValueError, match="unique"):
        physics.calculate_equilibrium_fields(
            solvents, components.Ion("li1"), [0.5, 0.5], 3.0
        )


@pytest.mark.parametrize(
    "gamma,kind,total,unchanged",
    [
        (0.0, "equilibrium", -60.52395266845,
         [-0.021837247985532982, 0.16801437978907058, 3.68521041865733, 0.0]),
        (0.0, "nonequilibrium", -41.793846406042015,
         [-0.6997782828504374, 1.9228721621763012, 12.68989169158538, 0.0]),
        (-0.5, "equilibrium", -60.50554807968742,
         [-0.002306359462367497, 0.11738019969102353, 3.7306161322272238, 0.02475718779080003]),
        (-0.5, "nonequilibrium", -41.65900346599017,
         [-0.6386481810715328, 1.8357568990552078, 12.841546909679906, -0.0683409020766585]),
    ],
)
def test_regrouping_preserves_existing_energies(gamma, kind, total, unchanged):
    """Preserve pre-regrouping snapshots, including the surface background."""
    kwargs = dict(
        solvents=[components.Solvent("water", surface_gamma=gamma), components.Solvent("mecn")],
        bulk_volume_fractions=[0.3, 0.7], distance_to_electrode=5.0,
        sigma_points=10, tau_points=10, surface_length=2.0,
    )
    reactant = components.Ion(charge=2, radius=2.0)
    product = components.Ion(charge=1, radius=2.0)
    if kind == "equilibrium":
        result = physics.calculate_equilibrium_fields(ion=product, **kwargs)
    else:
        result = physics.calculate_nonequilibrium_fields(
            initial_ion=reactant, final_ion=product, **kwargs
        )
    assert result.energy_kcal_mol == pytest.approx(total, rel=0, abs=1e-10)
    for name, expected in zip(("translation", "mixing", "orientational", "surface"), unchanged):
        assert result.energy_terms_kcal_mol[name] == pytest.approx(expected, rel=0, abs=1e-10)
    _assert_decomposition(result)


@pytest.mark.parametrize("use_product_curve", [True, False])
def test_reorganization_terms_use_each_state(use_product_curve):
    """Signed term differences use one cavity and cancel the vacuum reference."""
    reactant = components.Ion(charge=1.1, radius=1.5)
    product = components.Ion(charge=1.0, radius=2.0)
    kwargs = dict(
        solvents=[components.Solvent("water", surface_gamma=-0.5), components.Solvent("mecn")],
        bulk_volume_fractions=[0.3, 0.7], distance_to_electrode=5.0,
        sigma_points=8, tau_points=8, surface_length=2.0,
    )
    lam, g_noneq, g_eq, terms = physics.calculate_reorganization_energy(
        ion_reactant=reactant, ion_product=product,
        use_product_curve=use_product_curve, **kwargs
    )
    curve = product if use_product_curve else reactant
    frozen_charge = reactant.charge if use_product_curve else product.charge
    frozen = components.Ion(charge=frozen_charge, radius=curve.radius_angstroms)
    noneq = physics.calculate_nonequilibrium_fields(initial_ion=frozen, final_ion=curve, **kwargs)
    eq = physics.calculate_equilibrium_fields(ion=curve, **kwargs)
    assert g_noneq == noneq.energy_kcal_mol
    assert g_eq == eq.energy_kcal_mol
    assert set(terms) == EXPECTED_TERM_NAMES
    assert sum(terms.values()) == pytest.approx(lam, abs=1e-10)
    for name in terms:
        assert terms[name] == pytest.approx(
            noneq.energy_terms_kcal_mol[name] - eq.energy_terms_kcal_mol[name], abs=1e-10
        )
    assert noneq.metadata["vacuum_reference_kcal_mol"] == eq.metadata["vacuum_reference_kcal_mol"]
    scale = eq.grid["sigma_gap"] * eq.grid["tau_gap"] / constants.calculate_kcalbeta()
    field_difference = noneq.fields["g_field_local"] - eq.fields["g_field_local"]
    assert terms["field"] == pytest.approx(
        trapezoid(trapezoid(field_difference, axis=0), axis=0) * scale, abs=1e-10
    )
    if use_product_curve:
        assert terms["polarization"] < 0.0
        assert terms["field"] < 0.0
    _assert_decomposition(noneq)
    _assert_decomposition(eq)


def test_zero_polarizability_has_zero_polarization():
    """A permanent-dipole solvent can screen the field without electronic polarization."""
    kwargs = dict(
        solvents=[components.Solvent(name="nonpolarizable", molecular_volume=30,
                                     dipole_moment=1.8, polarizability=0)],
        bulk_volume_fractions=[1.0], distance_to_electrode=5.0,
        sigma_points=8, tau_points=8,
    )
    product = components.Ion(charge=1, radius=2.0)
    for result in (
        physics.calculate_equilibrium_fields(ion=product, **kwargs),
        physics.calculate_nonequilibrium_fields(
            initial_ion=components.Ion(charge=1.1, radius=2.0), final_ion=product, **kwargs
        ),
    ):
        assert result.energy_terms_kcal_mol["polarization"] == 0.0
        np.testing.assert_array_equal(result.fields["g_polarization_local"], 0.0)
        _assert_decomposition(result)


# Local physics on independent points.

# name: (solvents, bulk volume fractions, surface_gamma in kcal/mol or None)
LOCAL_CASES = {
    "pure": (("water",), (1.0,), None),
    "pure_wall": (("water",), (1.0,), (-0.5,)),
    "mixture_50_50": (("water", "meoh"), (0.5, 0.5), None),
    "mixture_03_97": (("water", "meoh"), (0.03, 0.97), None),
    "mixture_03_97_wall": (("water", "meoh"), (0.03, 0.97), (-0.5, 0.25)),
    "absent_species_wall": (
        ("water", "meoh", "dmso"),
        (0.0, 0.4, 0.6),
        (0.3, -0.2, 0.1),
    ),
    "one_active_of_two": (("water", "meoh"), (0.0, 1.0), None),
    "five_solvents_wall": (
        ("water", "meoh", "dmso", "mecn", "2propanol"),
        (0.3, 0.25, 0.2, 0.15, 0.1),
        (0.1, -0.3, 0.2, 0.0, -0.1),
    ),
}


def _local_problem(solvent_names, fractions, surface_gamma=None):
    """Independent points with |D| = 0 and |D| log-spaced from 1e-8 to 1e3.

    The constants are those of a hydrated Fe2+ cavity 6.62 A from the
    electrode. Directions, wall distances and metric weights vary from point
    to point so that no two points share a state.
    """
    solvents = [components.Solvent(name) for name in solvent_names]
    ion = components.Ion("fe2hydrated")
    image = components.Ion(charge=-ion.charge, radius=ion.radius_angstroms)
    params = geometry.construct_bispherical_grid(ion, image, 6.62, 4, 4)["parameters"]
    alpha, volumes, dipoles = physics._make_solvent_arrays(solvents)
    bulk = np.array(fractions, dtype=float)
    csts = physics._calculate_constants(
        alpha,
        volumes,
        dipoles,
        params["f"],
        params["a_tilde"],
        np.dot(bulk, volumes),
        constants.DEFAULT_TEMP,
    )
    csts["kcal_beta"] = constants.calculate_kcalbeta()
    if surface_gamma is not None:
        csts["surface_gamma_kcal"] = np.array(surface_gamma, dtype=float)
        csts["surface_length_angstrom"] = 2.0

    D_mag = np.concatenate([[0.0], np.logspace(-8, 3, 67)])
    angle = np.linspace(0.0, 2.0 * np.pi, D_mag.size)
    D_field = {"D_x": D_mag * np.cos(angle), "D_z": D_mag * np.sin(angle)}
    rng = np.random.default_rng(0)
    grid = {
        "z": rng.permutation(np.linspace(-0.5, 12.0, D_mag.size)),
        "metric_factor": rng.uniform(0.2, 3.0, D_mag.size),
    }
    return csts, bulk, D_field, grid


@pytest.mark.parametrize("case", list(LOCAL_CASES))
def test_equilibrium_array_is_converged(case):
    """Both local constraints hold to roundoff, not just to solver tolerance."""
    csts, bulk, D_field, grid = _local_problem(*LOCAL_CASES[case])
    state = physics._calculate_equilibrium_fields_array(csts, bulk, D_field, grid)
    field, u = state["field_magnitude"], state["u"]
    screening = 1.0 + state["chi_el"] + state["chi_or"]
    # chi_or itself carries a roundoff of about 3*eps/x**2 just above the
    # switch from the series to coth(x) - 1/x at x = 1e-2, which is 7e-12.
    np.testing.assert_allclose(
        field * screening,
        np.hypot(D_field["D_x"], D_field["D_z"]),
        rtol=1e-11,
        atol=0.0,
    )
    assert field[0] == 0.0  # the |D| = 0 point

    fractions = state["local_volume_fractions"]
    np.testing.assert_allclose(fractions.sum(axis=1), 1.0, rtol=1e-14, atol=0.0)
    np.testing.assert_array_equal(fractions[:, bulk == 0.0], 0.0)

    # Incompressibility: the Boltzmann weights exp(b_i - u*v_i) sum to one.
    active = bulk > 0.0
    log_weights = (
        np.log(bulk[active])
        + physics.log_sinhc(csts["mu_ratio"][active] * field[:, None])
        + csts["alpha_vol"][active] * field[:, None] ** 2
        - u[:, None] * csts["scale_v"][active]
    )
    beta_u = physics._surface_beta_u_array(csts, grid)
    if beta_u is not None:
        log_weights -= beta_u[:, active]
    peak = log_weights.max(axis=1)
    residual = peak + np.log(np.exp(log_weights - peak[:, None]).sum(axis=1))
    # The log weights are of order u, which sets the roundoff floor.
    assert np.all(np.abs(residual) <= 1e-13 * np.maximum(1.0, np.abs(u)))


def _high_precision_pressure_solve(csts, bulk, field_magnitude, beta_u=None):
    """Return (u, volume fractions of the active species) from a 50-digit Newton solve."""
    with localcontext() as context:
        context.prec = 50
        field = Decimal(float(field_magnitude))
        offsets, scales = [], []
        for i in np.flatnonzero(np.asarray(bulk) > 0.0):
            x = Decimal(float(csts["mu_ratio"][i])) * field
            log_z = ((x.exp() - (-x).exp()) / (2 * x)).ln() if x else Decimal(0)
            polarization = Decimal(float(csts["alpha_vol"][i])) * field**2
            wall = Decimal(0) if beta_u is None else Decimal(float(beta_u[i]))
            offsets.append(Decimal(float(bulk[i])).ln() + log_z + polarization - wall)
            scales.append(Decimal(float(csts["scale_v"][i])))
        u = max(b / s for b, s in zip(offsets, scales))
        for _ in range(60):
            weights = [(b - u * s).exp() for b, s in zip(offsets, scales)]
            total = sum(weights)
            u += total.ln() * total / sum(w * s for w, s in zip(weights, scales))
        return u, [w / total for w in weights]


def test_pressure_solve_matches_high_precision_solve():
    """Strong fields, a wall potential and an absent species agree with 50 digits."""
    csts = {
        "scale_v": np.array([0.5, 1.0, 2.5]),
        "mu_ratio": np.array([20.0, 5.0, 60.0]),
        "alpha_vol": np.array([3.0, 8.0, 1.0]),
    }
    bulk = np.array([0.2, 0.0, 0.8])
    fields = np.concatenate([[0.0], np.logspace(-9, 2, 34)])
    beta_u = np.random.default_rng(1).normal(size=(fields.size, 3))

    u, fractions = physics._solve_u_equil_array(csts, bulk, fields, beta_u=beta_u)
    np.testing.assert_array_equal(fractions[:, 1], 0.0)
    for ind, field in enumerate(fields):
        exact_u, exact = _high_precision_pressure_solve(csts, bulk, field, beta_u[ind])
        assert u[ind] == pytest.approx(float(exact_u), rel=1e-13, abs=1e-15)
        np.testing.assert_allclose(
            fractions[ind, [0, 2]], [float(w) for w in exact], rtol=1e-12, atol=1e-300
        )


def test_pressure_solve_array_finds_roots_far_from_the_start():
    """A common volume-proportional potential shifts pressure, not composition."""
    scales = np.array([1.0, 2.0])
    csts = {"scale_v": scales, "mu_ratio": np.zeros(2), "alpha_vol": np.zeros(2)}
    bulk = np.array([0.5, 0.5])
    pressure = np.array([-1e6, -1e4, 0.0, 1e4, 1e6])
    u, fractions = physics._solve_u_equil_array(
        csts, bulk, np.zeros(pressure.size), beta_u=-pressure[:, None] * scales
    )
    np.testing.assert_allclose(u, pressure, rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(fractions, np.tile(bulk, (5, 1)), rtol=0.0, atol=1e-9)


def test_pressure_solve_array_never_normalizes_a_bad_point():
    """Unconverged or invalid points raise instead of being renormalized."""
    csts = {
        "scale_v": np.array([1.0, 2.0]),
        "mu_ratio": np.array([2.0, 1.0]),
        "alpha_vol": np.array([1.0, 0.5]),
    }
    fields = np.array([0.0, 1.0, 3.0])
    with pytest.raises(RuntimeError, match=r"did not converge.*at point \d"):
        physics._solve_u_equil_array(csts, [0.5, 0.5], fields, max_iter=0)
    with pytest.raises(ValueError, match="finite log weights"):
        physics._solve_u_equil_array(csts, [0.0, 0.0], fields)
    with pytest.raises(ValueError, match="finite log weights"):
        physics._solve_u_equil_array(
            csts, [0.5, 0.5], fields, beta_u=np.full((3, 2), np.inf)
        )


def test_weak_field_composition_matches_high_precision_solve():
    """Weak-field composition shifts are accurate to roundoff.

    At these fields u is about 1e-8, so a solve that stops at an absolute
    tolerance in u loses most of the shift away from the bulk composition.
    """
    csts, bulk, _, _ = _local_problem(("water", "meoh", "dmso"), (0.0, 0.4, 0.6))
    fields = np.array([8.6e-6, 1.3e-5, 2.9e-5, 6.1e-5])
    active = np.flatnonzero(bulk > 0.0)
    _, fractions = physics._solve_u_equil_array(csts, bulk, fields)

    for ind, field in enumerate(fields):
        _, exact = _high_precision_pressure_solve(csts, bulk, field)
        exact_shift = [
            float(w - Decimal(float(bulk[i]))) for w, i in zip(exact, active)
        ]
        shift = fractions[ind, active] - bulk[active]
        assert np.all(np.abs(exact_shift) > 1e-9)
        # A few units in the last place of the volume fractions themselves.
        np.testing.assert_allclose(shift, exact_shift, rtol=0.0, atol=4e-16)


def _high_precision_langevin(x):
    """Return (L(x)/x, dL/dx) for L(x) = coth(x) - 1/x from 100-digit arithmetic."""
    if x == 0.0:
        return 1.0 / 3.0, 1.0 / 3.0
    with localcontext() as context:
        context.prec = 100
        x = Decimal(float(x))
        exp_2x = (2 * x).exp()
        coth = (exp_2x + 1) / (exp_2x - 1)
        sinh_squared = (exp_2x - 2 + 1 / exp_2x) / 4
        return float((coth - 1 / x) / x), float(1 / x**2 - 1 / sinh_squared)


def test_susceptibilities_match_high_precision_langevin():
    """Series, Langevin and saturated branches are accurate, without warnings."""
    csts = {
        "mu_ratio": np.array([1.0, 40.0, 0.01]),
        "mu_ratio_pref": np.array([2.0, 0.5, 1.0]),
        "alpha_ratio": np.array([0.3, 1.2, 0.8]),
    }
    # Dense in x = mu_ratio * field, including both branch switches.
    fields = np.concatenate(
        [[0.0, 9.99e-3, 1e-2, 1.01e-2, 19.9, 20.0, 20.1], np.logspace(-12, 4, 49)]
    )
    fractions = np.random.default_rng(2).dirichlet(np.ones(3), size=fields.size)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chi_el, chi_perp, chi_par = physics._susceptibilities_array(
            csts, fractions, fields
        )
    np.testing.assert_allclose(chi_el, fractions @ csts["alpha_ratio"], rtol=1e-14)
    weights = csts["mu_ratio_pref"] * csts["mu_ratio"] * fractions
    for ind, field in enumerate(fields):
        l_over_x, d_l_dx = zip(
            *(_high_precision_langevin(mu * field) for mu in csts["mu_ratio"])
        )
        # coth(x) - 1/x loses about eps/x**2 just above the series switch at
        # x = 1e-2, a relative error of a few 1e-12.
        assert chi_perp[ind] == pytest.approx(weights[ind] @ l_over_x, rel=5e-11)
        assert chi_par[ind] == pytest.approx(weights[ind] @ d_l_dx, rel=5e-11)


def test_eps_tensor_principal_axes_follow_the_field():
    """The field direction carries chi_par and the normal direction chi_perp."""
    D_x = np.array([0.0, 1e-15, 3.0, -2.0, 0.5])
    D_z = np.array([0.0, 0.0, -4.0, 1.0, 1e-3])
    chi_el = np.array([0.8, 0.7, 0.9, 1.0, 0.6])
    chi_perp = np.array([70.0, 60.0, 3.0, 20.0, 40.0])
    chi_par = np.array([70.0, 55.0, 0.5, 9.0, 30.0])

    eps_xx, eps_zz, eps_xz = physics._eps_tensor_xz_from_chi_array(
        D_x, D_z, chi_el, chi_perp, chi_par
    )
    nx, nz = physics._field_direction_array(D_x, D_z)
    # No direction is assigned where the field vanishes, and the tensor is isotropic.
    np.testing.assert_array_equal(nx[:2], 0.0)
    np.testing.assert_array_equal(nz[:2], 0.0)
    np.testing.assert_array_equal(eps_xx[:2], (1.0 + chi_el + chi_perp)[:2])
    np.testing.assert_array_equal(eps_zz[:2], eps_xx[:2])
    np.testing.assert_array_equal(eps_xz[:2], 0.0)

    np.testing.assert_allclose(nx[2:] ** 2 + nz[2:] ** 2, 1.0, rtol=1e-15)
    along = (1.0 + chi_el + chi_par)[2:]
    across = (1.0 + chi_el + chi_perp)[2:]
    nx, nz, eps_xx, eps_zz, eps_xz = (a[2:] for a in (nx, nz, eps_xx, eps_zz, eps_xz))
    np.testing.assert_allclose(eps_xx * nx + eps_xz * nz, along * nx, rtol=1e-13)
    np.testing.assert_allclose(eps_xz * nx + eps_zz * nz, along * nz, rtol=1e-13)
    np.testing.assert_allclose(eps_xz * nx - eps_xx * nz, -across * nz, rtol=1e-13)
    np.testing.assert_allclose(eps_zz * nx - eps_xz * nz, across * nx, rtol=1e-13)


def test_surface_potential_decays_from_the_wall():
    """beta*U is gamma at and behind the wall and falls by e per decay length."""
    csts = {
        "surface_gamma_kcal": np.array([-0.5, 0.25]),
        "surface_length_angstrom": 2.0,
        "kcal_beta": constants.calculate_kcalbeta(),
    }
    grid = {"z": np.array([[-0.3, 0.0, 2.0], [4.0, 9.0, 60.0]])}
    beta_u = physics._surface_beta_u_array(csts, grid)
    assert beta_u.shape == (6, 2)
    at_wall = constants.calculate_kcalbeta() * csts["surface_gamma_kcal"]
    decay = np.exp(-np.array([0.0, 0.0, 1.0, 2.0, 4.5, 30.0]))
    np.testing.assert_allclose(beta_u, at_wall * decay[:, None], rtol=1e-14)
    csts["surface_length_angstrom"] = None
    assert physics._surface_beta_u_array(csts, grid) is None


def test_driver_fields_are_consistent_on_a_rectangular_grid():
    """Every named field is tied to the others point by point.

    The grid is not square, so a wrong reshape or a mislabeled array breaks
    at least one of these identities.
    """
    solvents = [
        components.Solvent("water", surface_gamma=-0.5),
        components.Solvent("meoh", surface_gamma=0.25),
    ]
    reactant = components.Ion(charge=3, radius=3.31, name="reactant")
    product = components.Ion("fe2hydrated")
    shape = (9, 7)  # (tau_points, sigma_points)
    kwargs = dict(
        solvents=solvents,
        bulk_volume_fractions=[0.03, 0.97],
        distance_to_electrode=6.62,
        sigma_points=shape[1],
        tau_points=shape[0],
        surface_length=2.0,
    )
    eq = physics.calculate_equilibrium_fields(ion=reactant, **kwargs)
    noneq = physics.calculate_nonequilibrium_fields(
        initial_ion=reactant, final_ion=product, **kwargs
    )
    D_x, D_z = physics._calculate_displacement_fields([3, -3], eq.grid)
    D_x_final, D_z_final = physics._calculate_displacement_fields([2, -2], eq.grid)
    D_scale = np.max(np.hypot(D_x, D_z))
    f = eq.fields

    assert all(values.shape == shape for values in f.values())
    assert all(values.shape == shape for values in eq.volume_fractions.values())
    # The frozen state reports the reactant equilibrium it was built from.
    for name, values in f.items():
        if not name.startswith("g_"):
            np.testing.assert_array_equal(noneq.fields[name], values, err_msg=name)
    for name, values in eq.volume_fractions.items():
        np.testing.assert_array_equal(noneq.volume_fractions[name], values)

    chi_el = sum(
        eq.volume_fractions[s.name]
        * s.polarizability_si
        / (s.molecular_volume_si * EPSILON_0)
        for s in solvents
    )
    field = f["equilibrium_field_magnitude"]
    np.testing.assert_allclose(f["chi_el_eq"], chi_el, rtol=1e-13)
    np.testing.assert_allclose(f["eps_op_eq"], 1.0 + f["chi_el_eq"], rtol=1e-15)
    np.testing.assert_allclose(f["eps_eq"], f["eps_op_eq"] + f["chi_or_eq"], rtol=1e-15)
    np.testing.assert_allclose(f["p_or_eq"], f["chi_or_eq"] * field, rtol=1e-15)
    assert np.all(f["chi_or_par_eq"] <= f["chi_or_eq"] * (1.0 + 1e-12))  # saturation

    # D = eps * E along the stored direction (zero where the field vanishes).
    nx, nz = f["field_dir_x"], f["field_dir_z"]
    for direction, component in ((nx, D_x), (nz, D_z)):
        np.testing.assert_allclose(
            f["eps_eq"] * field * direction, component, rtol=1e-9, atol=1e-12 * D_scale
        )
    # The stored tensor has the field direction as a principal axis.
    along = f["eps_op_eq"] + f["chi_or_par_eq"]
    np.testing.assert_allclose(
        f["eps_par_eq"] * nx + f["eps_xz_eq"] * nz, along * nx, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        f["eps_xz_eq"] * nx + f["eps_perp_eq"] * nz, along * nz, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        f["eps_par_eq"] + f["eps_perp_eq"],
        np.where(nx**2 + nz**2 > 0.5, f["eps_eq"] + along, 2.0 * f["eps_eq"]),
        rtol=1e-12,
    )

    # The electronic field balances the new charge against the frozen
    # orientational polarization: D_final = (1 + chi_el) E_el + P_or.
    e_x = (D_x_final - f["p_or_eq"] * nx) / f["eps_op_eq"]
    e_z = (D_z_final - f["p_or_eq"] * nz) / f["eps_op_eq"]
    np.testing.assert_allclose(
        noneq.fields["electronic_field_magnitude"],
        np.hypot(e_x, e_z),
        rtol=1e-9,
        atol=1e-12 * D_scale,
    )
    _assert_decomposition(eq)
    _assert_decomposition(noneq)


# System API

SYSTEM_WATER = components.Solvent("water")
SYSTEM_METHANOL = components.Solvent("meoh")
FE3 = components.Ion(charge=3, radius=3.31)
FE2 = components.Ion(charge=2, radius=3.31)
BARE_FE3 = components.Ion(charge=3, radius=0.785)
BARE_FE2 = components.Ion(charge=2, radius=0.92)
MIXTURE = dict(solvents=[SYSTEM_WATER, SYSTEM_METHANOL], volume_fractions=[0.3, 0.7])
COMPOSITIONS = pytest.mark.parametrize(
    "composition", [{}, MIXTURE], ids=["pure", "mixture"]
)


def _system(**changes):
    """Fe3+/Fe2+ in water 5 A from a metal, on the small test grid."""
    settings = dict(
        solvents=[SYSTEM_WATER],
        volume_fractions=[1.0],
        reactant=FE3,
        product=FE2,
        distance=5.0,
        image_charge_factor=-1.0,
        temperature=300.0,
        grid=GRID_POINTS,
    )
    settings.update(changes)
    return System(**settings)


def _driver_settings(system):
    sigma_points, tau_points = system.grid
    return dict(
        sigma_points=sigma_points,
        tau_points=tau_points,
        image_charge_factor=system.image_charge_factor,
        temperature=system.temperature,
    )


def _assert_same_state(state, reference):
    assert state.kind == reference.kind
    assert state.energy_kcal_mol == reference.energy_kcal_mol
    assert (
        state.energy_terms_kcal_mol == reference.energy_terms_kcal_mol
    )
    assert state.fields.keys() == reference.fields.keys()
    for name in reference.fields:
        np.testing.assert_array_equal(state.fields[name], reference.fields[name])
    for name in reference.volume_fractions:
        np.testing.assert_array_equal(
            state.volume_fractions[name], reference.volume_fractions[name]
        )


@pytest.mark.parametrize(
    "changes",
    [
        dict(volume_fractions=[0.5, 0.5]),
        dict(volume_fractions=[1.1]),
        dict(solvents=[SYSTEM_WATER, SYSTEM_WATER], volume_fractions=[0.5, 0.5]),
        dict(image_charge_factor=-1.5),
        dict(distance=3.0),
        dict(distance=float("nan")),
        dict(cavity="reactant"),
        dict(grid=2),
        dict(grid=(100, 2.5)),
        dict(grid=(100, 100, 100)),
        dict(temperature=0.0),
        dict(temperature=float("inf")),
    ],
)
def test_system_rejects_invalid_inputs(changes):
    """Every invalid field fails when the System is built, not when it is solved."""
    with pytest.raises(ValueError):
        _system(**changes)


def test_system_is_immutable_and_replace_validates():
    """Fields cannot be reassigned, and replace() validates the new System."""
    system = _system()
    with pytest.raises(dataclasses.FrozenInstanceError):
        system.distance = 6.0
    with pytest.raises(ValueError):
        system.replace(solvents=[SYSTEM_WATER, SYSTEM_METHANOL])
    moved = system.replace(distance=6.0)
    assert (moved.distance, system.distance) == (6.0, 5.0)
    assert system.grid == (GRID_POINTS, GRID_POINTS)


def test_reversed_swaps_reactant_and_product():
    """reversed() swaps the two ions and changes nothing else."""
    system = _system(**MIXTURE)
    flipped = system.reversed()
    assert flipped.reactant is system.product
    assert flipped.product is system.reactant
    assert flipped.replace(reactant=FE3, product=FE2) == system
    assert flipped.reversed() == system


@COMPOSITIONS
def test_reorganization_is_frozen_minus_product_state(composition):
    """The reorganization is G(P|R) - G(P), and its terms and nodes sum to it."""
    system = _system(**composition)
    rx = system.reorganization()
    frozen = system.nonequilibrium(FE2, frozen_at=FE3)
    product = system.equilibrium(FE2)
    assert rx.total == pytest.approx(
        frozen.energy_kcal_mol - product.energy_kcal_mol, abs=1e-12
    )
    assert sum(rx.terms.values()) == pytest.approx(rx.total, abs=1e-10)
    assert rx.node_contributions.sum() == pytest.approx(rx.total, abs=1e-10)
    assert rx.cavity_term == 0.0


def test_per_state_energy_identities():
    """With different cavities, the cavity work closes the energy balance."""
    rx = _system(
        reactant=BARE_FE3, product=BARE_FE2, cavity="per_state"
    ).reorganization()
    expected = rx.frozen.energy_kcal_mol - rx.product.energy_kcal_mol + rx.cavity_term
    assert rx.total == pytest.approx(expected, abs=1e-12)
    assert sum(rx.terms.values()) + rx.cavity_term == pytest.approx(
        rx.total, abs=1e-10
    )


def test_reorganization_keeps_its_states():
    """The P|R and P results are the states the System returns on its own."""
    system = _system(**MIXTURE)
    rx = system.reorganization()
    assert rx.frozen.kind == "nonequilibrium"
    assert rx.product.kind == "equilibrium"
    assert rx.frozen.metadata["frozen_at"] is FE3
    assert rx.frozen.metadata["cavity"] == "product"
    assert (
        rx.frozen.energy_kcal_mol
        == system.nonequilibrium(FE2, frozen_at=FE3).energy_kcal_mol
    )
    assert rx.product.energy_kcal_mol == system.equilibrium(FE2).energy_kcal_mol
    # P|R carries the reactant's equilibrium composition.
    np.testing.assert_array_equal(
        rx.frozen.volume_fractions["water"],
        system.equilibrium(FE3).volume_fractions["water"],
    )


@COMPOSITIONS
def test_unchanged_charge_gives_zero_reorganization(composition):
    """Without a change of charge, the solvent has nothing to reorganize."""
    rx = _system(product=FE3, **composition).reorganization()
    assert rx.total == pytest.approx(0.0, abs=1e-10)


@COMPOSITIONS
@pytest.mark.parametrize("image_charge_factor", [-1.0, 0.0], ids=["metal", "wall"])
@pytest.mark.parametrize("reverse", [False, True], ids=["reduction", "oxidation"])
def test_reorganization_is_nonnegative_with_common_cavity(
    composition, image_charge_factor, reverse
):
    """With one cavity for both states, lambda is a nonnegative relaxation cost."""
    system = _system(image_charge_factor=image_charge_factor, **composition)
    if reverse:
        system = system.reversed()
    assert system.reorganization().total >= -1e-10


def test_equilibrium_accepts_any_ion():
    """States can be solved around any charge, not only the redox couple."""
    state = _system().equilibrium(components.Ion(charge=1, radius=3.31))
    assert state.metadata["ion"].charge == 1
    assert state.cavity_radius == 3.31


def test_conventions_agree_for_equal_radii():
    """With equal radii, the two cavity conventions solve the same states."""
    product = _system(**MIXTURE)
    per_state = _system(cavity="per_state", **MIXTURE)
    a, b = product.reorganization(), per_state.reorganization()
    assert a.total == b.total
    assert a.terms == b.terms
    np.testing.assert_array_equal(a.node_contributions, b.node_contributions)
    _assert_same_state(
        product.nonequilibrium(FE2, frozen_at=FE3),
        per_state.nonequilibrium(FE2, frozen_at=FE3),
    )


def test_per_state_frozen_state_uses_reactant_cavity():
    """per_state keeps the frozen solvent's cavity; product uses the charge's."""
    per_state = _system(reactant=BARE_FE3, product=BARE_FE2, cavity="per_state")
    rx = per_state.reorganization()
    assert rx.frozen.cavity_radius == 0.785
    assert rx.product.cavity_radius == 0.92
    rx = _system(reactant=BARE_FE3, product=BARE_FE2).reorganization()
    assert rx.frozen.cavity_radius == rx.product.cavity_radius == 0.92


def test_per_state_cavity_term():
    """The cavity work is p_bulk (V_R - V_P), and zero with one cavity."""
    system = _system(reactant=BARE_FE3, product=BARE_FE2, cavity="per_state", **MIXTURE)
    pressure = (0.3 / 30.0 + 0.7 / 67.3) / constants.calculate_kcalbeta(300.0)
    expected = pressure * 4 * np.pi / 3 * (0.785**3 - 0.92**3)
    assert system.reorganization().cavity_term == pytest.approx(expected, rel=1e-12)
    assert (
        _system(reactant=BARE_FE3, product=BARE_FE2).reorganization().cavity_term == 0.0
    )
    assert _system(cavity="per_state").reorganization().cavity_term == 0.0


def test_per_state_pointwise_arrays_unavailable():
    """Different cavities put P|R and P on different grids, so no node arrays."""
    rx = _system(
        reactant=BARE_FE3, product=BARE_FE2, cavity="per_state"
    ).reorganization()
    assert rx.node_contributions is None
    assert rx.linear_node_contributions is None
    assert rx.linear_total is None
    with pytest.raises(ValueError):
        rx.density()
    with pytest.raises(ValueError):
        rx.linear_density()


def test_per_state_reproduces_appendix_numbers():
    """Bare Fe in water with per-state cavities: the values quoted in the appendix."""
    system = _system(reactant=BARE_FE3, product=BARE_FE2, cavity="per_state", grid=160)
    assert system.reorganization().total == pytest.approx(-42.1002997369589, abs=1e-6)
    assert system.reversed().reorganization().total == pytest.approx(
        133.66029780242775, abs=1e-6
    )


def test_existing_field_accessor_unchanged():
    """The new properties leave SolvationResult.field(name) as it was."""
    state = _system().equilibrium(FE3)
    assert state.field("eps_eq") is state.fields["eps_eq"]


def test_node_volumes_match_solver_quadrature():
    """Summing a density times node_volumes reproduces the solver's integral."""
    state = _system(grid=(30, 50), **MIXTURE).equilibrium(FE3)
    grid = state.grid
    length = grid["parameters"]["f"] * grid["parameters"]["a_tilde"] * 1e10
    density = state.fields["eps_eq"]  # any field will do
    solver_integral = (
        trapezoid(trapezoid(density * grid["metric_factor"], axis=0), axis=0)
        * grid["tau_gap"]
        * grid["sigma_gap"]
        * 2
        * np.pi
        * length**3
    )
    assert np.sum(density * state.node_volumes) == pytest.approx(
        solver_integral, rel=1e-12
    )
    assert np.all(state.node_volumes >= 0.0)


def test_node_volumes_of_a_sphere():
    """Nodes within 3 A of the cavity hold the volume of that spherical shell."""
    state = _system(distance=40.0, image_charge_factor=0.0, grid=100).equilibrium(FE2)
    inside = np.hypot(state.x, state.z - 40.0) < 3.31 + 3.0
    shell = 4 * np.pi / 3 * ((3.31 + 3.0) ** 3 - 3.31**3)
    assert state.node_volumes[inside].sum() == pytest.approx(shell, rel=1e-2)


def test_equilibrium_displacement_matches_prescribed_field():
    """|D| is the ion and image field of the charge the solvent equilibrated to."""
    system = _system(**MIXTURE)
    states = (system.equilibrium(FE3), system.nonequilibrium(FE2, frozen_at=FE3))
    for state in states:
        grid = state.grid
        D_x, D_z = physics._calculate_displacement_fields([3, -3], grid)
        a_tilde = grid["parameters"]["a_tilde"]
        expected = np.hypot(D_x, D_z) * constants.E / (4 * np.pi * a_tilde**2)
        np.testing.assert_allclose(
            state.equilibrium_displacement,
            expected,
            rtol=1e-8,
            atol=1e-12 * expected.max(),
        )


def test_equilibrium_field_is_displacement_over_permittivity():
    """E = D / (eps0 eps_r), in V/Angstrom."""
    state = _system().equilibrium(FE3)
    np.testing.assert_allclose(
        state.equilibrium_field_V_per_A
        * 1e10
        * constants.EPSILON_0
        * state.fields["eps_eq"],
        state.equilibrium_displacement,
        rtol=1e-12,
    )


def test_alignment_uses_dipole_alignment_on_the_grid():
    """Grid alignment is the Langevin function of each solvent in the local field."""
    state = _system(**MIXTURE).equilibrium(FE3)
    for solvent in (SYSTEM_WATER, SYSTEM_METHANOL):
        np.testing.assert_array_equal(
            state.alignment(solvent),
            physics.dipole_alignment(solvent, state.equilibrium_field_V_per_A, 300.0),
        )
    alignment = state.alignment(SYSTEM_WATER)
    assert np.all((alignment >= 0.0) & (alignment < 1.0))


def test_surface_average_of_uniform_field_is_that_value():
    """A pure solvent covers the cavity; an absent one never appears there."""
    pure = _system(
        solvents=[SYSTEM_WATER, SYSTEM_METHANOL], volume_fractions=[1.0, 0.0]
    ).equilibrium(FE3)
    assert pure.surface_average("water") == 1.0
    assert pure.surface_average("meoh") == 0.0
    mixture = _system(**MIXTURE).equilibrium(FE3)
    water, methanol = mixture.surface_average("water"), mixture.surface_average("meoh")
    assert water + methanol == pytest.approx(1.0, abs=1e-12)
    assert water > 0.3  # Fe3+ draws the more polar water to its surface


def test_solvent_arguments_accept_name_or_object():
    """Solvent arguments take a Solvent or its name, and reject unknown names."""
    state = _system(**MIXTURE).equilibrium(FE3)
    np.testing.assert_array_equal(
        state.alignment(SYSTEM_WATER), state.alignment("water")
    )
    assert state.surface_average(SYSTEM_METHANOL) == state.surface_average("meoh")
    with pytest.raises(KeyError):
        state.alignment("dmso")


def test_dipole_alignment_matches_high_precision_langevin():
    """L(beta mu E) is accurate on both sides of the series switch, and odd in E."""
    x = np.concatenate([np.geomspace(1e-6, 50.0, 120), [9.99e-3, 1e-2, 1.01e-2]])
    beta = constants.calculate_beta(300.0)
    mu = SYSTEM_WATER.dipole_moment_si
    field = x / (beta * mu) * 1e-10  # V/Angstrom
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        values = physics.dipole_alignment(SYSTEM_WATER, field, 300.0)
        negative = physics.dipole_alignment(SYSTEM_WATER, -field, 300.0)
    x_used = beta * mu * (field * 1e10)
    expected = [xi * _high_precision_langevin(xi)[0] for xi in x_used]
    np.testing.assert_allclose(values, expected, rtol=5e-11)
    np.testing.assert_array_equal(negative, -values)
    assert physics.dipole_alignment(SYSTEM_WATER, 0.0, 300.0) == 0.0


def test_linear_partner_matches_dscft_for_linear_solvent():
    """In a nearly linear solvent, DSCFT and its linear partner agree node by node."""
    reactant = components.Ion(charge=1, radius=ION_RADIUS_ANGSTROM)
    product = components.Ion(charge=0, radius=ION_RADIUS_ANGSTROM)
    rx = System(
        [LINEAR_SOLVENT],
        [1.0],
        reactant=reactant,
        product=product,
        distance=DISTANCE_ANGSTROM,
        grid=GRID_POINTS,
    ).reorganization()
    scale = np.abs(rx.linear_node_contributions).max()
    np.testing.assert_allclose(
        rx.node_contributions, rx.linear_node_contributions, rtol=0, atol=2e-3 * scale
    )
    assert rx.total == pytest.approx(rx.linear_total, rel=1e-3)


def test_linear_total_converges_to_analytic():
    """The same-grid linear lambda approaches the analytic one as 1/N^2."""
    errors = []
    for n in (40, 100, 200):
        system = _system(grid=n)
        errors.append(
            abs(system.reorganization().linear_total / system.linear_response() - 1)
        )
        assert errors[-1] < 4 / n**2
    assert errors[0] > errors[1] > errors[2]


def test_density_is_contributions_over_volume():
    """Densities times node volumes give the node contributions; NaN without volume."""
    rx = _system(**MIXTURE).reorganization()
    volumes = rx.frozen.node_volumes
    positive = volumes > 0
    np.testing.assert_allclose(
        rx.density()[positive] * volumes[positive],
        rx.node_contributions[positive],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        rx.linear_density()[positive] * volumes[positive],
        rx.linear_node_contributions[positive],
        rtol=1e-12,
    )
    assert np.any(~positive)
    assert np.all(np.isnan(rx.density()[~positive]))
    assert np.all(rx.node_contributions[~positive] == 0.0)


@COMPOSITIONS
@pytest.mark.parametrize("image_charge_factor", [-1.0, 0.0], ids=["metal", "wall"])
def test_equilibrium_matches_driver(composition, image_charge_factor):
    """System.equilibrium is calculate_equilibrium_fields, bit for bit."""
    system = _system(image_charge_factor=image_charge_factor, **composition)
    reference = physics.calculate_equilibrium_fields(
        system.solvents,
        FE3,
        list(system.volume_fractions),
        system.distance,
        **_driver_settings(system),
    )
    _assert_same_state(system.equilibrium(FE3), reference)


@pytest.mark.parametrize(
    "reactant, product",
    [(FE3, FE2), (BARE_FE3, BARE_FE2)],
    ids=["equal radii", "unequal radii"],
)
def test_nonequilibrium_matches_driver_under_per_state(reactant, product):
    """The driver keeps the frozen state's cavity, as cavity='per_state' does."""
    system = _system(reactant=reactant, product=product, cavity="per_state", **MIXTURE)
    reference = physics.calculate_nonequilibrium_fields(
        system.solvents,
        reactant,
        product,
        list(system.volume_fractions),
        system.distance,
        **_driver_settings(system),
    )
    _assert_same_state(system.nonequilibrium(product, frozen_at=reactant), reference)


def test_nonequilibrium_matches_driver_for_equal_radii():
    """With equal radii the default convention also matches the driver."""
    system = _system(**MIXTURE)
    reference = physics.calculate_nonequilibrium_fields(
        system.solvents,
        FE3,
        FE2,
        list(system.volume_fractions),
        system.distance,
        **_driver_settings(system),
    )
    _assert_same_state(system.nonequilibrium(FE2, frozen_at=FE3), reference)


@COMPOSITIONS
@pytest.mark.parametrize("image_charge_factor", [-1.0, 0.0], ids=["metal", "wall"])
@pytest.mark.parametrize("reverse", [False, True], ids=["reduction", "oxidation"])
@pytest.mark.parametrize(
    "ions", [(FE3, FE2), (BARE_FE3, BARE_FE2)], ids=["equal radii", "unequal radii"]
)
def test_reorganization_matches_driver(composition, image_charge_factor, reverse, ions):
    """reorganization() under cavity='product' is calculate_reorganization_energy."""
    system = _system(
        reactant=ions[0],
        product=ions[1],
        image_charge_factor=image_charge_factor,
        **composition,
    )
    if reverse:
        system = system.reversed()
    rx = system.reorganization()
    lam, g_noneq, g_eq, parts = physics.calculate_reorganization_energy(
        system.solvents,
        system.reactant,
        system.product,
        list(system.volume_fractions),
        system.distance,
        **_driver_settings(system),
    )
    assert rx.total == lam
    assert rx.terms == parts
    assert rx.frozen.energy_kcal_mol == g_noneq
    assert rx.product.energy_kcal_mol == g_eq


# System API: designed liquids, bulk systems, shells, curves, r_shell

J_TO_KCAL_MOL_300 = constants.calculate_beta(300.0) / constants.calculate_kcalbeta(
    300.0
)


def _linear_system(**changes):
    """+1 -> 0 in the nearly linear test solvent."""
    settings = dict(
        solvents=[LINEAR_SOLVENT],
        volume_fractions=[1.0],
        reactant=components.Ion(charge=1, radius=ION_RADIUS_ANGSTROM),
        product=components.Ion(charge=0, radius=ION_RADIUS_ANGSTROM),
        distance=DISTANCE_ANGSTROM,
        grid=GRID_POINTS,
    )
    settings.update(changes)
    return System(**settings)


def _couple(q_reactant, q_product, radius=3.31):
    return dict(
        reactant=components.Ion(charge=q_reactant, radius=radius),
        product=components.Ion(charge=q_product, radius=radius),
    )


@pytest.mark.parametrize("dipole_density", [0.03, 0.06, 0.12, 0.24])
def test_solvent_from_permittivities_round_trip(dipole_density):
    """The designed liquid has the requested permittivities and dipole density."""
    liquid = components.Solvent.from_permittivities(
        1.8, 8.0, dipole_density, temperature=300.0
    )
    np.testing.assert_allclose(
        physics.bulk_dielectric_constants([liquid], [1.0], 300.0),
        [1.8, 8.0],
        rtol=1e-12,
    )
    assert liquid.dipole_moment_D / liquid.molecular_volume_A3 == pytest.approx(
        dipole_density, rel=1e-12
    )
    assert liquid.name == f"{dipole_density:g}"


@pytest.mark.parametrize(
    "eps_inf, eps_s, dipole_density",
    [(1.8, 1.8, 0.1), (1.8, 1.5, 0.1), (0.9, 8.0, 0.1), (1.8, 8.0, 0.0)],
)
def test_solvent_from_permittivities_rejects_unphysical(eps_inf, eps_s, dipole_density):
    """Permittivities must satisfy eps_s > eps_inf >= 1, with a positive dipole density."""
    with pytest.raises(ValueError):
        components.Solvent.from_permittivities(eps_inf, eps_s, dipole_density)


def test_bulk_energy_identities():
    """In bulk, the analytic remainder beyond the wall closes every energy balance."""
    system = _system(distance=None)
    rx = system.reorganization()
    assert rx.bulk_remainder > 0.0
    assert sum(rx.terms.values()) + rx.bulk_remainder == pytest.approx(
        rx.total, abs=1e-10
    )
    assert rx.node_contributions.sum() + rx.bulk_remainder == pytest.approx(
        rx.total, abs=1e-10
    )
    assert rx.linear_node_contributions.sum() + rx.bulk_remainder == pytest.approx(
        rx.linear_total, abs=1e-10
    )
    for state in (rx.frozen, rx.product):
        terms = state.energy_terms_kcal_mol
        assert sum(terms.values()) == pytest.approx(
            state.energy_kcal_mol, abs=1e-10
        )
        assert (
            terms["bulk_remainder"] == state.metadata["bulk_remainder_kcal_mol"]
        )


def test_orientational_polarization_limits():
    """P_or is eps0 (eps_s - eps_inf) E in weak fields and mu/v when saturated."""
    eps_inf, eps_s = physics.bulk_dielectric_constants([SYSTEM_WATER], [1.0], 300.0)
    weak = 1e-6  # V/Angstrom
    assert physics.orientational_polarization(
        SYSTEM_WATER, weak, 300.0
    ) == pytest.approx(constants.EPSILON_0 * (eps_s - eps_inf) * weak * 1e10, rel=1e-6)
    dipole_density = SYSTEM_WATER.dipole_moment_si / SYSTEM_WATER.molecular_volume_si
    assert physics.orientational_polarization(
        SYSTEM_WATER, 1e4, 300.0
    ) == pytest.approx(dipole_density, rel=1e-4)
    np.testing.assert_array_equal(
        physics.orientational_polarization(SYSTEM_WATER, np.array([0.1, 1.0]), 300.0),
        dipole_density
        * physics.dipole_alignment(SYSTEM_WATER, np.array([0.1, 1.0]), 300.0),
    )


def test_shell_profile_integrates_to_the_nodes_inside():
    """The shells within 6 A of the cavity hold the lambda of the nodes inside them."""
    rx = _system(grid=300).reorganization()
    r_minus_a = np.linspace(0.0, 6.0, 401)
    inside = np.hypot(rx.frozen.x, rx.frozen.z - 5.0) <= 3.31 + 6.0
    assert trapezoid(rx.shell_profile(r_minus_a), r_minus_a) == pytest.approx(
        rx.node_contributions[inside].sum(), rel=1e-4
    )


def test_linear_shell_profile_matches_analytic_shells():
    """Far from a wall, linear shells follow (1/eps_inf - 1/eps_s)(dq e)^2/(8 pi eps0 r^2)."""
    system = _system(distance=40.0, image_charge_factor=0.0, grid=200)
    eps_inf, eps_s = system.bulk_permittivities()
    r_minus_a = np.linspace(0.0, 6.0, 61)
    r = (r_minus_a + 3.31) * 1e-10
    analytic = (
        (1 / eps_inf - 1 / eps_s)
        * constants.E**2
        / (8 * np.pi * constants.EPSILON_0 * r**2)
        * 1e-10
        * J_TO_KCAL_MOL_300
    )
    np.testing.assert_allclose(
        system.reorganization().linear_shell_profile(r_minus_a), analytic, rtol=1e-3
    )


def test_shell_profiles_agree_for_linear_solvent():
    """In a nearly linear solvent the DSCFT and linear shells coincide."""
    rx = _linear_system().reorganization()
    r_minus_a = np.linspace(0.0, 4.0, 50)
    np.testing.assert_allclose(
        rx.shell_profile(r_minus_a), rx.linear_shell_profile(r_minus_a), rtol=5e-3
    )


def test_shell_profile_handles_neutral_reactant():
    """Shells are keyed on |D_R - D_P|, which is nonzero for a 0 -> +1 reaction."""
    rx = _system(**_couple(0, 1)).reorganization()
    profile = rx.shell_profile(np.linspace(0.0, 3.0, 7))
    assert np.all(np.isfinite(profile)) and np.all(profile > 0.0)


def test_shell_profile_and_r_shell_require_no_surface_potential():
    """With a surface potential the density no longer depends on |D| alone."""
    sticky = components.Solvent(
        name="sticky",
        dipole_moment=1.85,
        molecular_volume=30.0,
        polarizability=1.45,
        surface_gamma=1.0,
        surface_length=1.0,
    )
    system = _system(solvents=[sticky])
    with pytest.raises(ValueError):
        system.reorganization().shell_profile([0.0, 1.0])
    with pytest.raises(ValueError):
        system.saturation_radius()
    with pytest.raises(ValueError):
        system.replace(distance=None)


def test_bulk_linear_solvent_matches_born_marcus():
    """A nearly linear solvent in bulk gives the Born-Marcus lambda."""
    system = _linear_system(distance=None)
    assert system.reorganization().total == pytest.approx(
        system.linear_response(), rel=1e-3
    )


def test_bulk_reorganization_matches_notebook_construction():
    """Bulk lambda is a wall 50a away plus the linear lambda beyond it."""
    system = _system(distance=None, **MIXTURE)
    far = 50 * 3.31
    eps_inf, eps_s = system.bulk_permittivities()
    wall = system.replace(distance=far, image_charge_factor=0.0).reorganization()
    expected = wall.total + (
        physics.linear_response_lambda(-1, 3.31, None, 0.0, eps_inf, eps_s)
        - physics.linear_response_lambda(-1, 3.31, far, 0.0, eps_inf, eps_s)
    )
    assert system.reorganization().total == pytest.approx(expected, abs=1e-12)


def test_bulk_states_are_consistent_with_bulk_reorganization():
    """In bulk, G(P|R) - G(P) from the separate states equals the reorganization."""
    system = _system(distance=None)
    difference = (
        system.nonequilibrium(FE2, frozen_at=FE3).energy_kcal_mol
        - system.equilibrium(FE2).energy_kcal_mol
    )
    assert difference == pytest.approx(system.reorganization().total, abs=1e-10)


def test_bulk_far_wall_dependence_is_resolution_only(monkeypatch):
    """Moving the bulk wall from 50a to 80a changes lambda less as the grid refines."""
    from electrode_DSCFT import system as system_module

    shifts = []
    for n in (200, 400):
        system = _system(distance=None, grid=n)
        near = system.reorganization().total
        monkeypatch.setattr(system_module, "BULK_WALL_RADII", 80)
        shifts.append(abs(system.reorganization().total - near))
        monkeypatch.setattr(system_module, "BULK_WALL_RADII", 50)
    assert shifts[1] < shifts[0] < 1e-3


def test_metal_approaches_bulk_far_away():
    """Far from the metal, lambda differs from bulk by the linear image term."""
    system = _system(distance=40.0, grid=200)
    bulk = system.replace(distance=None)
    tail = system.reorganization().total - bulk.reorganization().total
    assert tail == pytest.approx(
        system.linear_response() - bulk.linear_response(), rel=1e-2
    )


def test_curve_endpoints_are_the_reorganization_energies():
    """G_P(0) - G_P(1) is the reduction lambda and G_R(1) - G_R(0) the oxidation lambda."""
    system = _system(reactant=BARE_FE3, product=BARE_FE2, **MIXTURE)
    curves = system.free_energy_curves(np.array([0.0, 0.5, 1.0]))
    reduction = system.reorganization().total
    oxidation = system.reversed().reorganization().total
    assert curves.G_P[0] - curves.G_P[-1] == pytest.approx(reduction, abs=1e-10)
    assert curves.G_R[-1] - curves.G_R[0] == pytest.approx(oxidation, abs=1e-10)


def test_bulk_curve_endpoints_are_the_bulk_reorganization_energies():
    """The bulk remainder enters the curves and the reorganization alike."""
    system = _system(distance=None)
    curves = system.free_energy_curves(np.array([0.0, 1.0]))
    assert curves.G_P[0] - curves.G_P[-1] == pytest.approx(
        system.reorganization().total, abs=1e-10
    )
    assert curves.G_R[-1] - curves.G_R[0] == pytest.approx(
        system.reversed().reorganization().total, abs=1e-10
    )


def test_curves_do_not_depend_on_sampling():
    """Equilibrium zeros are fixed, and shared zeta values agree between samplings."""
    system = _system(**MIXTURE)
    coarse = system.free_energy_curves([0.0, 0.5, 1.0], overpotential=2.0)
    fine = system.free_energy_curves(
        [-0.5, 0.0, 0.25, 0.5, 1.0, 1.5], overpotential=2.0
    )
    assert coarse.G_R[0] == fine.G_R[1] == pytest.approx(0.0, abs=1e-10)
    assert coarse.G_P[-1] == fine.G_P[4] == pytest.approx(2.0, abs=1e-10)
    assert coarse.G_R[1] == fine.G_R[3]
    assert coarse.G_P[1] == fine.G_P[3]


def test_curves_reject_per_state_with_different_radii():
    """A solvent frozen at an intermediate charge has no per-state cavity."""
    with pytest.raises(ValueError):
        _system(
            reactant=BARE_FE3, product=BARE_FE2, cavity="per_state"
        ).free_energy_curves([0.0, 1.0])
    _system(cavity="per_state").free_energy_curves([0.0, 1.0])


def test_gap_is_difference_of_referenced_curves():
    """The gap is G_R - G_P; the overpotential shifts it, and centering removes it."""
    system = _system()
    zeta = np.array([0.0, 0.5, 1.0])
    curves = system.free_energy_curves(zeta)
    shifted = system.free_energy_curves(zeta, overpotential=1.5)
    np.testing.assert_array_equal(curves.gap, curves.G_R - curves.G_P)
    np.testing.assert_allclose(shifted.gap, curves.gap - 1.5, atol=1e-12)
    np.testing.assert_allclose(
        shifted.gap - shifted.gap[0], curves.gap - curves.gap[0], atol=1e-12
    )
    np.testing.assert_array_equal(curves.charge, 3 - zeta)


def test_linear_solvent_curves_are_parabolas():
    """In a nearly linear solvent both curves are parabolas of curvature lambda."""
    system = _linear_system()
    zeta = np.linspace(-0.5, 1.5, 9)
    curves = system.free_energy_curves(zeta)
    lam = system.reorganization().total
    for values, vertex in ((curves.G_R, 0.0), (curves.G_P, 1.0)):
        np.testing.assert_allclose(
            values, lam * (zeta - vertex) ** 2, rtol=0, atol=2e-3 * lam
        )


def test_saturation_radius_matches_published_value():
    """Fe3+ -> Fe2+ in water at N = 200 gives the notebook's r_shell."""
    assert _system(grid=200).saturation_radius() == pytest.approx(5.1440, abs=1e-4)


@pytest.mark.parametrize(
    "system",
    [
        _linear_system(),
        _system(grid=100, **_couple(1, 0)),
        _system(
            grid=100,
            solvents=[components.Solvent.from_permittivities(1.8, 8.0, 0.24, 300.0)],
        ),
    ],
    ids=["linear solvent", "water +1 -> 0", "mu/v = 0.8 C/m^2"],
)
def test_systems_without_a_shell_return_none(system):
    """The manuscript's two cases without a saturated shell, and a linear solvent."""
    assert system.saturation_radius() is None


def test_saturation_radius_grows_with_charge_and_falls_with_dipole_density():
    """Among systems with a shell, r_shell grows with q_R and falls with mu/v."""
    by_charge = [
        _system(grid=100, **_couple(q, q - 1)).saturation_radius() for q in (2, 3, 4)
    ]
    by_density = [
        _system(
            grid=100,
            solvents=[components.Solvent.from_permittivities(1.8, 8.0, c, 300.0)],
        ).saturation_radius()
        for c in (0.03, 0.06, 0.12)
    ]
    assert by_charge[0] < by_charge[1] < by_charge[2]
    assert by_density[0] > by_density[1] > by_density[2]


def test_saturation_radius_ignores_system_distance_and_image():
    """r_shell is a bulk property of the couple and the liquid."""
    reference = _system(grid=100).saturation_radius()
    assert (
        _system(grid=100, distance=12.0, image_charge_factor=0.0).saturation_radius()
        == reference
    )
    assert _system(grid=100, distance=None).saturation_radius() == reference


def test_saturation_radius_definition():
    """At r_shell, the bulk density has fallen to 90% of linear response."""
    system = _system(grid=200)
    r_shell = system.saturation_radius()
    rx = system.replace(distance=20.0, image_charge_factor=0.0).reorganization()
    delta_D = 1 * constants.E / (4 * np.pi * (r_shell * 1e-10) ** 2)
    D_nodes = rx.frozen.equilibrium_displacement.ravel() / 3  # |D_R - D_P| = |D_R|/3
    density = rx.density().ravel()
    ok = np.isfinite(density)
    order = np.argsort(D_nodes[ok])
    at_shell = np.interp(
        np.log(delta_D), np.log(D_nodes[ok][order]), density[ok][order]
    )
    linear = (
        (
            1 / np.array(system.bulk_permittivities())[0]
            - 1 / system.bulk_permittivities()[1]
        )
        * delta_D**2
        / (2 * constants.EPSILON_0)
        * J_TO_KCAL_MOL_300
        * 1e-30
    )
    assert at_shell / linear == pytest.approx(0.9, abs=5e-3)


def test_saturation_radius_handles_neutral_reactant():
    """A 0 -> +1 reaction has no field around the reactant, so no saturated shell."""
    assert _system(grid=100, **_couple(0, 1)).saturation_radius() is None


def test_vacuum_reference_and_linear_lambda_bulk_limit():
    """distance=None gives the Born term, the d -> infinity limit of the finite-d formula."""
    born = 0.5 * physics.COULOMB_ENERGY_KCAL_ANGSTROM * 4 / 3.31
    assert physics.vacuum_reference_energy(2, 3.31, None) == pytest.approx(
        born, rel=1e-15
    )
    assert physics.linear_response_lambda(
        1, 3.31, None, -1.0, 1.8, 8.0
    ) == pytest.approx(
        physics.linear_response_lambda(1, 3.31, 1e8, -1.0, 1.8, 8.0), rel=1e-7
    )


def test_mixing_rule_endpoints_and_symmetry():
    """Pure endpoints are returned exactly; identical components give that component."""
    pure_inf, pure_s = np.array([1.5, 2.0]), np.array([20.0, 60.0])
    eps_inf, eps_s = physics.mixing_rule_permittivities(
        pure_inf, pure_s, np.array([[1.0, 0.0], [0.0, 1.0]])
    )
    np.testing.assert_allclose(eps_inf, pure_inf, rtol=1e-14)
    np.testing.assert_allclose(eps_s, pure_s, rtol=1e-14)
    phi = np.linspace(0.0, 1.0, 11)
    fractions = np.stack([phi, 1 - phi], axis=-1)
    same_inf, same_s = physics.mixing_rule_permittivities(
        [1.7, 1.7], [30.0, 30.0], fractions
    )
    np.testing.assert_allclose(same_inf, 1.7, rtol=1e-14)
    np.testing.assert_allclose(same_s, 30.0, rtol=1e-14)
    _, mixed_s = physics.mixing_rule_permittivities(pure_inf, pure_s, fractions)
    assert np.all(np.diff(mixed_s) < 0.0)  # more of the low-eps_s component


@pytest.mark.parametrize(
    "ions", [(FE3, FE2), (BARE_FE3, BARE_FE2)], ids=["equal radii", "unequal radii"]
)
def test_curves_match_driver(ions):
    """free_energy_curves is calculate_g_curves, bit for bit."""
    system = _system(reactant=ions[0], product=ions[1], **MIXTURE)
    zeta, g_reactant, g_product = physics.calculate_g_curves(
        system.solvents,
        system.reactant,
        system.product,
        list(system.volume_fractions),
        system.distance,
        num_points=5,
        overpotential=0.7,
        verbose=False,
        **_driver_settings(system),
    )
    curves = system.free_energy_curves(zeta, overpotential=0.7)
    np.testing.assert_array_equal(curves.G_R, g_reactant)
    np.testing.assert_array_equal(curves.G_P, g_product)
