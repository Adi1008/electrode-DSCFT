"""Tests for field and free-energy physics calculations."""

import warnings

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
    _, _, displacement = physics._calculate_displacement_fields(
        [ion.charge, image_charge], result.grid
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


def bulk_dielectric_constants(solvent):
    """Return (eps_inf, eps_s) predicted by the theory in the zero-field limit.

    eps_inf = 1 + chi_el with chi_el = alpha / (eps_0 v);
    eps_s = eps_inf + chi_or with chi_or = beta mu^2 / (3 eps_0 v),
    the Langevin (Debye) zero-field orientational susceptibility.
    """
    chi_el = solvent.polarizability_si / (solvent.molecular_volume_si * EPSILON_0)
    chi_or = (
        BETA
        * solvent.dipole_moment_si**2
        / (3 * EPSILON_0 * solvent.molecular_volume_si)
    )
    return 1.0 + chi_el, 1.0 + chi_el + chi_or


def finite_cavity_correction(d_m, a_m):
    """C(d, a) from the geometry-corrected vacuum reference (manuscript Eq. C)."""
    return (1.0 / (8.0 * d_m)) * (
        4.0 * a_m * d_m / (4.0 * d_m**2 - a_m**2)
        - np.log((2.0 * d_m + a_m) / (2.0 * d_m - a_m))
    )


def linear_response_lambda_kcal_mol(
    delta_q_e, radius_angstrom, distance_angstrom, image_charge_factor, eps_inf, eps_s
):
    """Analytic reorganization energy for a uniform linear dielectric.

    lambda = (dq)^2/(8 pi eps_0) (1/eps_inf - 1/eps_s)
             * [1/a + alpha/2d - 1/4d + alpha^2 (1/4d - C(d,a))],
    matching the finite-cavity reference model used by the package.
    """
    a_m = radius_angstrom * 1e-10
    d_m = distance_angstrom * 1e-10
    geometry_factor = (
        1.0 / a_m
        + image_charge_factor / (2.0 * d_m)
        - 1.0 / (4.0 * d_m)
        + image_charge_factor**2
        * (1.0 / (4.0 * d_m) - finite_cavity_correction(d_m, a_m))
    )
    lambda_joule = (
        (delta_q_e * E) ** 2
        / (8.0 * np.pi * EPSILON_0)
        * (1.0 / eps_inf - 1.0 / eps_s)
        * geometry_factor
    )
    return lambda_joule * BETA / KCAL_BETA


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
            image_charge_factor=0.0,
            verbose=False,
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
            -107.9340327265942,
        ),
        (
            "li1",
            ["water", "dmso", "meoh", "mecn", "pyridine", "2propanol"],
            [0.1, 0.18, 0.18, 0.18, 0.18, 0.18],
            20,
            40,
            40,
            -1.0,
            -134.64104177393963,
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
    """Equilibrium solvation energies match self-consistent legacy-reference snapshots."""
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
        image_charge_factor=0.0,
        verbose=False,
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
            verbose=False,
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
        verbose=False,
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
    reference = physics._solvent_reference_volume_fractions(csts, bulk, beta_u)
    np.testing.assert_allclose(reference, expected, rtol=1e-12, atol=1e-12)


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
            verbose=False,
        )
        energies.append(result.energy_kcal_mol)
        assert result.energy_contributions_kcal_mol["surface"] < 0.0
        _assert_decomposition(result)
    differences = np.abs(np.diff(energies))
    assert differences[1] < 0.4 * differences[0]
    assert differences[1] < 0.2  # kcal/mol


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
        "image_charge_factor": -1.0,
        "verbose": False,
    }
    finite_cavity = physics.calculate_equilibrium_fields(**kwargs)
    legacy = physics.calculate_equilibrium_fields(**kwargs, reference_model="legacy")

    assert finite_cavity.metadata["reference_model"] == "finite_cavity"
    assert (
        finite_cavity.metadata["vacuum_reference_kcal_mol"]
        < legacy.metadata["vacuum_reference_kcal_mol"]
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
    """Reorganization energies match self-consistent legacy-reference snapshots."""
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
        reference_model="legacy",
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
        image_charge_factor=image_charge_factor,
        reference_model="legacy",
        verbose=False,
    )
    assert np.allclose(G_R - G_R[0], expected_G_R, rtol=1e-5)
    assert np.allclose(G_P - G_P[-1], expected_G_P, rtol=1e-5)


@pytest.mark.parametrize("phi_water", [0.0, 0.03, 1.0])
@pytest.mark.parametrize("surface_gamma", [0.0, -0.5])
@pytest.mark.parametrize("radius, charge", [(3.31, 2.0), (0.75, 4.0)])
def test_local_equilibrium_satisfies_both_constraints(
    phi_water, surface_gamma, radius, charge
):
    """The final composition must screen the final field, for every guess."""
    solvents = [components.Solvent("water"), components.Solvent("meoh")]
    ion = components.Ion(charge=charge, radius=radius)
    image = components.Ion(charge=-ion.charge, radius=ion.radius_angstroms)
    grid = geometry.construct_bispherical_grid(ion, image, 5.0, 8, 8)
    alpha, volumes, dipoles = physics._make_solvent_arrays(solvents)
    bulk = np.array([phi_water, 1.0 - phi_water])
    params = grid["parameters"]
    csts = physics._calculate_constants(
        alpha,
        volumes,
        dipoles,
        params["f"],
        params["a_tilde"],
        np.dot(bulk, volumes),
        constants.DEFAULT_TEMP,
    )
    csts.update(
        surface_gamma_kcal=np.array([surface_gamma, 0.0]),
        surface_length_angstrom=3.0,
        kcal_beta=constants.calculate_kcalbeta(),
    )
    dx, dz, magnitude = physics._calculate_displacement_fields([charge, -charge], grid)
    displacement = {"D_x": dx, "D_z": dz}
    idx = int(np.argmax(magnitude))
    solutions = []
    for guess in (1e-8, 0.1, 10.0):
        result = physics.calculate_equilibrium_fields_at_point(
            csts,
            bulk,
            displacement,
            idx,
            guess,
            grid,
        )
        screening = 1.0 + result["chi_el"] + result["chi_or"]
        assert result["field_magnitude"] * screening == pytest.approx(
            magnitude.flat[idx],
            rel=1e-9,
            abs=1e-12,
        )
        beta_u = physics._surface_beta_u_at_ind(csts, grid, idx)
        residual = physics.volume_fraction_constraint(
            result["u"],
            csts,
            bulk,
            result["field_magnitude"],
            beta_u=beta_u,
        )
        assert abs(residual) < 1e-8
        assert np.sum(result["local_volume_fractions"]) == pytest.approx(1.0)
        solutions.append(result)
    for result in solutions[1:]:
        np.testing.assert_allclose(
            result["local_volume_fractions"],
            solutions[0]["local_volume_fractions"],
            rtol=1e-9,
            atol=1e-12,
        )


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
    eps_inf, eps_s = bulk_dielectric_constants(LINEAR_SOLVENT)
    lambda_dscft = dscft_lambda_kcal_mol(1, 0, image_charge_factor)
    lambda_analytic = linear_response_lambda_kcal_mol(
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
    _, eps_s_analytic = bulk_dielectric_constants(water)
    result = physics.calculate_equilibrium_fields(
        solvents=[water],
        ion=components.Ion("li1"),
        bulk_volume_fractions=[1.0],
        distance_to_electrode=3.0,
        sigma_points=GRID_POINTS,
        tau_points=GRID_POINTS,
        verbose=False,
    )
    eps_far_field = float(np.max(result.fields["eps_eq"]))
    assert eps_far_field == pytest.approx(eps_s_analytic, rel=0.01)


def test_large_field_orientational_susceptibility_is_warning_free():
    """Large-x orientational derivatives should not emit overflow warnings."""
    csts = {
        "mu_ratio": np.asarray([100.0]),
        "mu_ratio_pref": np.asarray([1.0]),
    }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        chi_perp, chi_par = physics.calculate_orientational_susceptibility_components(
            csts=csts,
            local_volume_fractions=np.asarray([1.0]),
            field_magnitude=100.0,
        )

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []
    assert np.isfinite(chi_perp)
    assert np.isfinite(chi_par)


@pytest.mark.parametrize("pressure", [-1e6, -1e4, 1e4, 1e6])
def test_pressure_root_outside_initial_bracket(pressure):
    """A common volume-proportional potential shifts pressure, not composition."""
    scales = np.array([1.0, 2.0])
    csts = {"scale_v": scales, "mu_ratio": np.zeros(2), "alpha_vol": np.zeros(2)}
    bulk = np.array([0.5, 0.5])
    beta_u = -pressure * scales
    u, local = physics.solve_u_equil(csts, bulk, 0.0, beta_u=beta_u)
    assert u == pytest.approx(pressure, abs=1e-8, rel=0.0)
    np.testing.assert_allclose(local, bulk, atol=1e-9, rtol=0.0)
    assert abs(physics.volume_fraction_constraint(u, csts, bulk, 0.0, beta_u)) < 1e-8


def test_absent_solvent_stays_exactly_absent():
    """An absent reservoir species must not be inserted by numerical clipping."""
    csts = {
        "scale_v": np.array([1.0, 2.0]),
        "mu_ratio": np.array([2.0, 1.0]),
        "alpha_vol": np.array([1.0, 0.5]),
    }
    _, local = physics.solve_u_equil(csts, [0.0, 1.0], 2.0)
    np.testing.assert_array_equal(local, [0.0, 1.0])


def test_log_partition_is_even_and_finite():
    """Dipole partition functions are invariant under field reversal."""
    x = np.array([0.0, 1e-5, 0.1, 1.0, 20.0, 1000.0])
    np.testing.assert_allclose(physics.log_sinhc(-x), physics.log_sinhc(x))
    assert np.all(np.isfinite(physics.log_sinhc(-x)))


@pytest.mark.parametrize("magnitude", [0.0, 1e-20, 1e-14])
def test_weak_field_solves_constitutive_equation(magnitude):
    """The zero-field Debye limit holds without an artificial field cutoff."""
    csts = {
        "mu_ratio": np.array([0.01]),
        "mu_ratio_pref": np.array([1.0]),
        "alpha_ratio": np.array([1.0]),
    }
    chi = physics.calculate_orientational_susceptibility(csts, [1.0], magnitude)
    assert chi == pytest.approx(0.01 / 3.0, rel=1e-12)
    field = physics.solve_field_magnitude(
        csts, {"D_x": np.array([magnitude]), "D_z": np.zeros(1)}, 0, [1.0], 1.0
    )
    assert field == pytest.approx(magnitude / (2.0 + 0.01 / 3.0), rel=1e-10, abs=0.0)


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
            verbose=False,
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
    "model,gamma,kind,total,unchanged",
    [
        ("legacy", 0.0, "equilibrium", -60.570422200273946,
         [-0.021837247985532982, 0.16801437978907058, 3.68521041865733, 0.0]),
        ("legacy", 0.0, "nonequilibrium", -41.84031593780981,
         [-0.6997782828504374, 1.9228721621763012, 12.68989169158538, 0.0]),
        ("finite_cavity", -0.5, "equilibrium", -60.50554807968742,
         [-0.002306359462367497, 0.11738019969102353, 3.7306161322272238, 0.02475718779080003]),
        ("finite_cavity", -0.5, "nonequilibrium", -41.65900346599017,
         [-0.6386481810715328, 1.8357568990552078, 12.841546909679906, -0.0683409020766585]),
    ],
)
def test_regrouping_preserves_existing_energies(model, gamma, kind, total, unchanged):
    """Preserve pre-regrouping snapshots, including the surface background."""
    kwargs = dict(
        solvents=[components.Solvent("water", surface_gamma=gamma), components.Solvent("mecn")],
        bulk_volume_fractions=[0.3, 0.7], distance_to_electrode=5.0,
        sigma_points=10, tau_points=10, surface_length=2.0,
        reference_model=model, verbose=False,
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
@pytest.mark.parametrize("reference_model", ["legacy", "finite_cavity"])
def test_reorganization_components_use_each_state(use_product_curve, reference_model):
    """Signed component differences use one cavity and cancel the vacuum reference."""
    reactant = components.Ion(charge=1.1, radius=1.5)
    product = components.Ion(charge=1.0, radius=2.0)
    kwargs = dict(
        solvents=[components.Solvent("water", surface_gamma=-0.5), components.Solvent("mecn")],
        bulk_volume_fractions=[0.3, 0.7], distance_to_electrode=5.0,
        sigma_points=8, tau_points=8, surface_length=2.0,
        reference_model=reference_model, verbose=False,
    )
    lam, g_noneq, g_eq, terms = physics.calculate_reorganization_energy(
        ion_reactant=reactant, ion_product=product,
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
        sigma_points=8, tau_points=8, verbose=False,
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
