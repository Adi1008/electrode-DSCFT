"""Tests for field and free-energy physics calculations."""

import warnings
from decimal import Decimal, localcontext
from types import SimpleNamespace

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
        sigma_points=40,
        tau_points=40,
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


# Array versions of the local physics. The scalar point functions are the
# reference implementation.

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


@pytest.fixture(scope="module", params=list(LOCAL_CASES))
def local(request):
    """Scalar and array equilibrium solutions of one local problem."""
    csts, bulk, D_field, grid = _local_problem(*LOCAL_CASES[request.param])
    n_points = D_field["D_x"].size
    point = [
        physics.calculate_equilibrium_fields_at_point(
            csts, bulk, D_field, ind, 1e-5, grid
        )
        for ind in range(n_points)
    ]
    array = physics._calculate_equilibrium_fields_array(csts, bulk, D_field, grid)
    return SimpleNamespace(
        csts=csts,
        bulk=bulk,
        D_field=D_field,
        grid=grid,
        n_points=n_points,
        point=point,
        array=array,
        # Energy per unit volume fraction (or unit log partition function).
        density_scale=2 * np.pi * np.max(csts["scale_a3"]) * grid["metric_factor"],
    )


def _stack(point_results, key):
    return np.array([result[key] for result in point_results])


def _stack_energies(point_results):
    return {
        name: np.array(
            [result["free_energy_components"][name] for result in point_results]
        )
        for name in physics.FREE_ENERGY_COMPONENTS
    }


def _assert_energies_close(actual, expected, density_scale, rtol, composition_atol):
    """Compare every free-energy component point by point.

    Translation, mixing and surface are differences of two compositions, so
    they get an absolute allowance of composition_atol in volume fraction.
    The orientational term holds log(sinh(x)/x), which carries an absolute
    roundoff of a few machine epsilon once x leaves the series branch.
    """
    atol = {
        "translation": composition_atol,
        "mixing": composition_atol,
        "surface": composition_atol,
        "orientational": 1e-14,
    }
    for name in physics.FREE_ENERGY_COMPONENTS:
        allowed = rtol * np.abs(expected[name]) + atol.get(name, 0.0) * density_scale
        difference = np.abs(actual[name] - expected[name])
        worst = int(np.argmax(difference - allowed))
        assert difference[worst] <= allowed[worst], (name, worst)


def test_equilibrium_array_matches_point_solver(local):
    """The array solve agrees within the tolerances of the scalar solver.

    brentq returns E/|D| to rtol=1e-10 plus xtol=1e-12, so the scalar field
    is good to about 2e-10 and quantities derived from it to a few times that.
    """
    point, array = local.point, local.array
    np.testing.assert_allclose(
        array["field_magnitude"], _stack(point, "field_magnitude"), rtol=5e-10, atol=0.0
    )
    for key in ("chi_el", "chi_or"):
        np.testing.assert_allclose(array[key], _stack(point, key), rtol=1e-9, atol=0.0)
    chi_par = [
        physics.calculate_orientational_susceptibility_components(
            local.csts, result["local_volume_fractions"], result["field_magnitude"]
        )[1]
        for result in point
    ]
    np.testing.assert_allclose(array["chi_or_par"], chi_par, rtol=1e-9, atol=0.0)
    np.testing.assert_allclose(
        array["local_volume_fractions"],
        _stack(point, "local_volume_fractions"),
        rtol=1e-9,
        atol=1e-10,
    )
    np.testing.assert_allclose(array["u"], _stack(point, "u"), rtol=1e-9, atol=1e-11)
    _assert_energies_close(
        array["free_energy_components"],
        _stack_energies(point),
        local.density_scale,
        rtol=1e-9,
        composition_atol=1e-9,
    )


def test_equilibrium_array_is_converged(local):
    """Both local constraints hold to roundoff, not just to solver tolerance."""
    array = local.array
    D_mag = np.hypot(local.D_field["D_x"], local.D_field["D_z"])
    screening = 1.0 + array["chi_el"] + array["chi_or"]
    # chi_or itself carries a roundoff of about 3*eps/x**2 just above the
    # switch from the series to coth(x) - 1/x at x = 1e-2, which is 7e-12.
    np.testing.assert_allclose(
        array["field_magnitude"] * screening, D_mag, rtol=1e-11, atol=0.0
    )
    assert array["field_magnitude"][0] == 0.0  # the |D| = 0 point

    fractions = array["local_volume_fractions"]
    np.testing.assert_allclose(fractions.sum(axis=1), 1.0, rtol=1e-14, atol=0.0)
    np.testing.assert_array_equal(fractions[:, local.bulk == 0.0], 0.0)

    beta_u = physics._surface_beta_u_array(local.csts, local.grid)
    for ind in range(local.n_points):
        residual = physics.volume_fraction_constraint(
            array["u"][ind],
            local.csts,
            local.bulk,
            array["field_magnitude"][ind],
            beta_u=None if beta_u is None else beta_u[ind],
        )
        # The log weights are of order u, which sets the roundoff floor.
        assert abs(residual) <= 1e-13 * max(1.0, abs(array["u"][ind]))


def test_free_energy_and_nonequilibrium_arrays_match_point_formulas(local):
    """Given the same equilibrium state, the explicit formulas agree to roundoff."""
    csts, bulk, grid, point = local.csts, local.bulk, local.grid, local.point
    chi_or = _stack(point, "chi_or")
    chi_el = _stack(point, "chi_el")
    field_magnitude = _stack(point, "field_magnitude")
    fractions = _stack(point, "local_volume_fractions")

    equilibrium = physics._free_energy_components_array(
        csts=csts,
        local_volume_fractions=fractions,
        bulk_volume_fractions=bulk,
        chi_or=chi_or,
        chi_el=chi_el,
        orientational_field_magnitude=field_magnitude,
        electronic_field_magnitude=field_magnitude,
        metric_factor=grid["metric_factor"],
        beta_u_surface=physics._surface_beta_u_array(csts, grid),
    )
    _assert_energies_close(
        equilibrium,
        _stack_energies(point),
        local.density_scale,
        rtol=1e-12,
        composition_atol=1e-11,
    )

    # A different charge and a rotated field exercise both vector components.
    D_initial = local.D_field
    D_final = {
        "D_x": (2 / 3) * D_initial["D_x"] + 0.1 * D_initial["D_z"],
        "D_z": (2 / 3) * D_initial["D_z"] - 0.05 * D_initial["D_x"],
    }
    point_noneq = [
        physics.calculate_nonequilibrium_fields_at_point(
            csts,
            D_initial,
            D_final,
            ind,
            result["chi_or"],
            result["chi_el"],
            result["field_magnitude"],
            result["local_volume_fractions"],
            bulk,
            grid,
        )
        for ind, result in enumerate(point)
    ]
    array_noneq = physics._calculate_nonequilibrium_fields_array(
        csts, D_initial, D_final, chi_or, chi_el, field_magnitude, fractions, bulk, grid
    )
    np.testing.assert_allclose(
        array_noneq["electronic_field_magnitude"],
        _stack(point_noneq, "electronic_field_magnitude"),
        rtol=1e-13,
        atol=0.0,
    )
    _assert_energies_close(
        array_noneq["free_energy_components"],
        _stack_energies(point_noneq),
        local.density_scale,
        rtol=1e-12,
        composition_atol=1e-11,
    )


def test_pressure_solve_array_matches_scalar():
    """Newton and the bracketed scalar solve find the same pressure."""
    csts = {
        "scale_v": np.array([0.5, 1.0, 2.5]),
        "mu_ratio": np.array([20.0, 5.0, 60.0]),
        "alpha_vol": np.array([3.0, 8.0, 1.0]),
    }
    bulk = np.array([0.2, 0.0, 0.8])
    fields = np.concatenate([[0.0], np.logspace(-9, 2, 34)])
    beta_u = np.random.default_rng(1).normal(size=(fields.size, 3))

    u, fractions = physics._solve_u_equil_array(csts, bulk, fields, beta_u=beta_u)
    scalar = [
        physics.solve_u_equil(csts, bulk, field, beta_u=beta_u[ind])
        for ind, field in enumerate(fields)
    ]
    # The scalar solve stops at xtol=1e-12 in u, a relative 1e-12 * scale_v
    # in each volume fraction.
    np.testing.assert_allclose(u, [s[0] for s in scalar], rtol=1e-13, atol=2e-12)
    np.testing.assert_allclose(
        fractions, [s[1] for s in scalar], rtol=1e-11, atol=1e-300
    )
    np.testing.assert_array_equal(fractions[:, 1], 0.0)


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

    At these fields u is about 1e-8, so the absolute tolerance of 1e-12 in
    the scalar pressure solve is a relative error of up to 1e-4 in the shift
    away from the bulk composition. The scalar solve is therefore not a
    usable reference here, and a 50-digit Newton solve is used instead.
    """
    csts, bulk, _, _ = _local_problem(("water", "meoh", "dmso"), (0.0, 0.4, 0.6))
    fields = np.array([8.6e-6, 1.3e-5, 2.9e-5, 6.1e-5])
    active = np.flatnonzero(bulk > 0.0)
    _, fractions = physics._solve_u_equil_array(csts, bulk, fields)

    for ind, field_magnitude in enumerate(fields):
        with localcontext(prec=50):
            field = Decimal(float(field_magnitude))
            offsets, scales = [], []
            for i in active:
                x = Decimal(float(csts["mu_ratio"][i])) * field
                log_z = ((x.exp() - (-x).exp()) / (2 * x)).ln()
                polarization = Decimal(float(csts["alpha_vol"][i])) * field**2
                offsets.append(Decimal(float(bulk[i])).ln() + log_z + polarization)
                scales.append(Decimal(float(csts["scale_v"][i])))
            u = max(b / s for b, s in zip(offsets, scales))
            for _ in range(40):
                weights = [(b - u * s).exp() for b, s in zip(offsets, scales)]
                total = sum(weights)
                u += total.ln() * total / sum(w * s for w, s in zip(weights, scales))
            exact_shift = [
                float(w / total - Decimal(float(bulk[i])))
                for w, i in zip(weights, active)
            ]
        shift = fractions[ind, active] - bulk[active]
        assert np.all(np.abs(exact_shift) > 1e-9)
        # A few units in the last place of the volume fractions themselves.
        np.testing.assert_allclose(shift, exact_shift, rtol=0.0, atol=4e-16)


def test_susceptibilities_array_matches_scalar_branches():
    """Series, Langevin and saturated branches match, without warnings."""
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
    for ind, field in enumerate(fields):
        perp, par = physics.calculate_orientational_susceptibility_components(
            csts, fractions[ind], field
        )
        assert chi_el[ind] == pytest.approx(
            physics.calculate_electronic_susceptibility(csts, fractions[ind]),
            rel=1e-14,
        )
        assert chi_perp[ind] == pytest.approx(perp, rel=1e-14)
        assert chi_par[ind] == pytest.approx(par, rel=1e-14)


def test_eps_tensor_and_surface_potential_arrays_match_point_functions():
    """The remaining per-point helpers have equivalent array versions."""
    D_x = np.array([0.0, 1e-15, 3.0, -2.0, 0.5])
    D_z = np.array([0.0, 0.0, -4.0, 1.0, 1e-3])
    chi_el = np.array([0.8, 0.7, 0.9, 1.0, 0.6])
    chi_perp = np.array([70.0, 60.0, 3.0, 20.0, 40.0])
    chi_par = np.array([70.0, 55.0, 0.5, 9.0, 30.0])

    tensor = physics._eps_tensor_xz_from_chi_array(D_x, D_z, chi_el, chi_perp, chi_par)
    expected = [
        physics.eps_tensor_xz_from_chi(*values)
        for values in zip(D_x, D_z, chi_el, chi_perp, chi_par)
    ]
    np.testing.assert_allclose(np.transpose(tensor), expected, rtol=1e-15, atol=0.0)
    nx, nz = physics._field_direction_array(D_x, D_z)
    np.testing.assert_array_equal(nx[:2], 0.0)
    np.testing.assert_array_equal(nz[:2], 0.0)
    np.testing.assert_allclose(nx[2:] ** 2 + nz[2:] ** 2, 1.0, rtol=1e-15)

    csts = {
        "surface_gamma_kcal": np.array([-0.5, 0.25]),
        "surface_length_angstrom": 2.0,
        "kcal_beta": constants.calculate_kcalbeta(),
    }
    grid = {"z": np.array([[-0.3, 0.0, 1.7], [4.0, 9.0, 60.0]])}
    beta_u = physics._surface_beta_u_array(csts, grid)
    assert beta_u.shape == (6, 2)
    for ind in range(6):
        np.testing.assert_allclose(
            beta_u[ind],
            physics._surface_beta_u_at_ind(csts, grid, ind),
            rtol=1e-15,
            atol=0.0,
        )
    csts["surface_length_angstrom"] = None
    assert physics._surface_beta_u_array(csts, grid) is None


def _point_by_point_fields(
    solvents, bulk, initial_ion, final_ion, distance, shape, surface_length
):
    """Rebuild the output of both drivers from the scalar point functions.

    This is the loop over grid points the drivers ran before they were
    switched to the array functions. Volume fractions are returned next to
    the fields under volume_fraction_<solvent>.
    """
    tau_points, sigma_points = shape
    initial_image = physics._make_image_charge(initial_ion, -1.0)
    final_image = physics._make_image_charge(final_ion, -1.0)
    grid = geometry.construct_bispherical_grid(
        initial_ion, initial_image, distance, sigma_points, tau_points
    )
    alpha, volumes, dipoles = physics._make_solvent_arrays(solvents)
    params = grid["parameters"]
    csts = physics._calculate_constants(
        alpha,
        volumes,
        dipoles,
        params["f"],
        params["a_tilde"],
        np.sum(bulk * volumes),
        constants.DEFAULT_TEMP,
    )
    csts.update(
        kcal_beta=constants.calculate_kcalbeta(),
        surface_gamma_kcal=np.array([s.surface_gamma_kcal for s in solvents]),
        surface_length_angstrom=surface_length,
    )
    D_x, D_z, _ = physics._calculate_displacement_fields(
        [initial_ion.charge, initial_image.charge], grid
    )
    D_x_final, D_z_final, _ = physics._calculate_displacement_fields(
        [final_ion.charge, final_image.charge], grid
    )
    D_initial = {"D_x": D_x, "D_z": D_z}
    D_final = {"D_x": D_x_final, "D_z": D_z_final}

    rows = {"equilibrium": [], "nonequilibrium": []}
    for ind in range(D_x.size):
        eq = physics.calculate_equilibrium_fields_at_point(
            csts, bulk, D_initial, ind, 1e-5, grid
        )
        noneq = physics.calculate_nonequilibrium_fields_at_point(
            csts,
            D_initial,
            D_final,
            ind,
            eq["chi_or"],
            eq["chi_el"],
            eq["field_magnitude"],
            eq["local_volume_fractions"],
            bulk,
            grid,
        )
        _, chi_par = physics.calculate_orientational_susceptibility_components(
            csts, eq["local_volume_fractions"], eq["field_magnitude"]
        )
        dx, dz = D_x.flat[ind], D_z.flat[ind]
        eps_xx, eps_zz, eps_xz = physics.eps_tensor_xz_from_chi(
            dx, dz, eq["chi_el"], eq["chi_or"], chi_par
        )
        # No direction is assigned where the field vanishes (far along the axis).
        D_mag = np.hypot(dx, dz)
        direction = (dx / D_mag, dz / D_mag) if D_mag > 1e-14 else (0.0, 0.0)
        state = {
            "equilibrium_field_magnitude": eq["field_magnitude"],
            "p_or_eq": eq["chi_or"] * eq["field_magnitude"],
            "eps_eq": 1.0 + eq["chi_el"] + eq["chi_or"],
            "eps_op_eq": 1.0 + eq["chi_el"],
            "chi_or_eq": eq["chi_or"],
            "chi_el_eq": eq["chi_el"],
            "chi_or_par_eq": chi_par,
            "eps_par_eq": eps_xx,
            "eps_perp_eq": eps_zz,
            "eps_xz_eq": eps_xz,
            "field_dir_x": direction[0],
            "field_dir_z": direction[1],
        }
        for solvent, fraction in zip(solvents, eq["local_volume_fractions"]):
            state[f"volume_fraction_{solvent.name}"] = fraction
        for label, energies, extra in (
            ("equilibrium", eq["free_energy_components"], {}),
            (
                "nonequilibrium",
                noneq["free_energy_components"],
                {"electronic_field_magnitude": noneq["electronic_field_magnitude"]},
            ),
        ):
            row = {**state, **extra, "g_local": sum(energies.values())}
            for name, value in energies.items():
                row[f"g_{name}_local"] = value
            rows[label].append(row)
    return {
        label: {
            name: np.reshape([row[name] for row in points], shape) for name in points[0]
        }
        for label, points in rows.items()
    }


def test_drivers_match_point_by_point_loop():
    """Both drivers return what a loop over the scalar point functions gives.

    Every named field is compared, so a mislabeled array cannot go unnoticed,
    and the grid is not square, so neither can a wrong reshape.
    """
    solvents = [
        components.Solvent("water", surface_gamma=-0.5),
        components.Solvent("meoh", surface_gamma=0.25),
    ]
    bulk = np.array([0.03, 0.97])
    reactant = components.Ion(charge=3, radius=3.31, name="reactant")
    product = components.Ion("fe2hydrated")
    shape = (9, 7)  # (tau_points, sigma_points)
    kwargs = dict(
        solvents=solvents,
        bulk_volume_fractions=bulk,
        distance_to_electrode=6.62,
        sigma_points=shape[1],
        tau_points=shape[0],
        surface_length=2.0,
        verbose=False,
    )
    results = {
        "equilibrium": physics.calculate_equilibrium_fields(ion=reactant, **kwargs),
        "nonequilibrium": physics.calculate_nonequilibrium_fields(
            initial_ion=reactant, final_ion=product, **kwargs
        ),
    }
    expected = _point_by_point_fields(
        solvents, bulk, reactant, product, 6.62, shape, 2.0
    )

    for label, result in results.items():
        actual = dict(result.fields)
        for name, values in result.volume_fractions.items():
            actual[f"volume_fraction_{name}"] = values
        assert set(actual) == set(expected[label])
        for name, values in expected[label].items():
            # Many fields cross zero, so compare against the field maximum.
            np.testing.assert_allclose(
                actual[name],
                values,
                rtol=0.0,
                atol=1e-8 * np.max(np.abs(values)),
                err_msg=f"{label} {name}",
            )
