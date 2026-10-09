"""Tests for field and free-energy physics calculations."""

import warnings
from decimal import Decimal, localcontext

import numpy as np
import pytest
from scipy.integrate import trapezoid

from electrode_DSCFT import SolvationResult, components, constants, geometry, physics

EXPECTED_COMPONENT_NAMES = {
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
    contributions = result.energy_contributions_kcal_mol
    assert set(contributions) == EXPECTED_COMPONENT_NAMES

    local_sum = sum(
        result.fields[f"g_{name}_local"] for name in physics.FREE_ENERGY_COMPONENTS
    )
    np.testing.assert_allclose(
        result.fields["g_local"], local_sum, rtol=1e-12, atol=1e-12
    )

    kcal_beta = constants.calculate_kcalbeta(result.metadata["temperature"])
    integral_scale = result.grid["tau_gap"] * result.grid["sigma_gap"]
    for name in physics.FREE_ENERGY_COMPONENTS:
        integrated = (
            trapezoid(trapezoid(result.fields[f"g_{name}_local"], axis=0), axis=0)
            * integral_scale
        )
        expected = integrated / kcal_beta
        if name == "field":
            expected -= result.metadata["vacuum_reference_kcal_mol"]
        assert contributions[name] == pytest.approx(expected, abs=1e-10)

    assert result.energy_kcal_mol == pytest.approx(sum(contributions.values()), abs=1e-10)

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
    assert contributions["polarization"] >= 0.0
    # Independently reconstruct the former combined electronic integral.
    old_electronic = (
        trapezoid(trapezoid(
            beta * jacobian * (density_p + density_field), axis=0
        ), axis=0) * integral_scale / kcal_beta
    )
    assert contributions["polarization"] + contributions["field"] == pytest.approx(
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
    lambda_reorg, _, _ = physics.calculate_reorganization_energy(
        solvents=[LINEAR_SOLVENT],
        ion_reactant=ion_reactant,
        ion_product=ion_product,
        bulk_volume_fractions=[1.0],
        distance_to_electrode=DISTANCE_ANGSTROM,
        sigma_points=GRID_POINTS,
        tau_points=GRID_POINTS,
        image_charge_factor=image_charge_factor,
        verbose=False,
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
        assert with_surface.energy_contributions_kcal_mol["surface"] == 0.0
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
        for value in result.energy_contributions_kcal_mol.values():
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
    lam, _, _ = physics.calculate_reorganization_energy(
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
        verbose=False,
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
        assert result.energy_contributions_kcal_mol["surface"] < 0.0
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
    lambda_reorg, _, _ = physics.calculate_reorganization_energy(
        solvents,
        ionR,
        ionP,
        volume_fractions,
        distance_to_electrode,
        sigma_points=sigma_points,
        tau_points=tau_points,
        image_charge_factor=image_charge_factor,
        verbose=False,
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
    lam, _, _ = physics.calculate_reorganization_energy(
        solvents=[components.Solvent("water"), components.Solvent("meoh")],
        ion_reactant=ion,
        ion_product=ion,
        bulk_volume_fractions=[0.03, 0.97],
        distance_to_electrode=5.0,
        sigma_points=12,
        tau_points=12,
        verbose=False,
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
        sigma_points=8, tau_points=8, verbose=False,
    )
    physics.calculate_g_curves(
        initial_ion=reactant, final_ion=product, distance=6.0, num_points=4, **opts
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
        assert result.energy_contributions_kcal_mol[name] == pytest.approx(expected, rel=0, abs=1e-10)
    _assert_decomposition(result)


@pytest.mark.parametrize("use_product_curve", [True, False])
def test_reorganization_components_use_each_state(use_product_curve):
    """Signed component differences use one cavity and cancel the vacuum reference."""
    reactant = components.Ion(charge=1.1, radius=1.5)
    product = components.Ion(charge=1.0, radius=2.0)
    kwargs = dict(
        solvents=[components.Solvent("water", surface_gamma=-0.5), components.Solvent("mecn")],
        bulk_volume_fractions=[0.3, 0.7], distance_to_electrode=5.0,
        sigma_points=8, tau_points=8, surface_length=2.0,
    )
    lam, g_noneq, g_eq, terms = physics.calculate_reorganization_energy(
        ion_reactant=reactant, ion_product=product, verbose=False,
        use_product_curve=use_product_curve, return_components=True, **kwargs
    )
    curve = product if use_product_curve else reactant
    frozen_charge = reactant.charge if use_product_curve else product.charge
    frozen = components.Ion(charge=frozen_charge, radius=curve.radius_angstroms)
    noneq = physics.calculate_nonequilibrium_fields(initial_ion=frozen, final_ion=curve, **kwargs)
    eq = physics.calculate_equilibrium_fields(ion=curve, **kwargs)
    assert g_noneq == noneq.energy_kcal_mol
    assert g_eq == eq.energy_kcal_mol
    assert set(terms) == EXPECTED_COMPONENT_NAMES
    assert sum(terms.values()) == pytest.approx(lam, abs=1e-10)
    for name in terms:
        assert terms[name] == pytest.approx(
            noneq.energy_contributions_kcal_mol[name] - eq.energy_contributions_kcal_mol[name], abs=1e-10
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
        assert result.energy_contributions_kcal_mol["polarization"] == 0.0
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
