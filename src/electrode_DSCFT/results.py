"""Result objects for electrode-DSCFT calculations."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Union

import numpy as np
from scipy.integrate import trapezoid

from electrode_DSCFT import constants


def _trapezoid_weights(grid: Mapping[str, Any]) -> np.ndarray:
    """Return the solver's trapezoid weights in (tau, sigma), grid spacings included."""
    n_tau, n_sigma = grid["sigma"].shape
    w_tau = np.full(n_tau, abs(grid["tau_gap"]))
    w_sigma = np.full(n_sigma, abs(grid["sigma_gap"]))
    w_tau[[0, -1]] *= 0.5
    w_sigma[[0, -1]] *= 0.5
    return np.outer(w_tau, w_sigma)


@dataclass(frozen=True)
class VolumeFractionAccessor(Mapping[str, np.ndarray]):
    """Mapping-like accessor for local solvent volume fractions."""

    _data: Mapping[str, np.ndarray]

    def __getitem__(self, key: str) -> np.ndarray:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __call__(
        self,
        selection: Union[str, list[str], tuple[str, ...], None] = None,
    ) -> Union[Mapping[str, np.ndarray], np.ndarray]:
        """Select one, many, or all local volume-fraction fields."""
        if selection is None or selection == "all":
            return self

        if isinstance(selection, str):
            return self[self._validate_name(selection)]

        if isinstance(selection, (list, tuple)):
            return {name: self[self._validate_name(name)] for name in selection}

        raise TypeError(
            "volume_fractions selector must be None, 'all', a solvent name, "
            "or a list/tuple of solvent names"
        )

    def _validate_name(self, name: str) -> str:
        if name not in self._data:
            available = ", ".join(self._data)
            raise KeyError(
                f"Unknown solvent {name!r}. Available solvents: {available}"
            )
        return name


@dataclass(frozen=True)
class SolvationResult:
    """Standardized container for a solvation-state calculation.

    energy_terms_kcal_mol sums directly to energy_kcal_mol: the
    'field' term includes the vacuum reference stored in metadata as
    'vacuum_reference_kcal_mol'. Local g_field_local and g_local grids are
    metric-weighted densities before that analytic vacuum subtraction.
    """

    kind: Literal["equilibrium", "nonequilibrium"]
    energy_kcal_mol: float
    grid: Mapping[str, Any]
    fields: Mapping[str, np.ndarray]
    volume_fractions: Mapping[str, np.ndarray]
    energy_terms_kcal_mol: Mapping[str, float] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.volume_fractions, VolumeFractionAccessor):
            object.__setattr__(
                self,
                "volume_fractions",
                VolumeFractionAccessor(self.volume_fractions),
            )

    def field(self, name: str) -> np.ndarray:
        """Return a named field grid."""
        return self.fields[name]

    def volume_fraction(self, solvent: str) -> np.ndarray:
        """Return the local volume-fraction grid for a solvent."""
        return self.volume_fractions(solvent)

    @property
    def x(self) -> np.ndarray:
        """Grid coordinate parallel to the electrode, in Angstrom."""
        return self.grid["x"]

    @property
    def z(self) -> np.ndarray:
        """Grid coordinate normal to the electrode, in Angstrom."""
        return self.grid["z"]

    @property
    def cavity_radius(self) -> float:
        """Radius in Angstrom of the cavity this state was solved in."""
        ion = self.metadata.get("ion", self.metadata.get("initial_ion"))
        return float(ion.radius_angstroms)

    @property
    def node_volumes(self) -> np.ndarray:
        """Volume in Angstrom^3 that each grid node represents, axisymmetry included.

        These are the solver's trapezoid weights times the bispherical
        volume element, so summing a density times node_volumes reproduces
        the solver's integral.
        """
        parameters = self.grid["parameters"]
        length = parameters["f"] * parameters["a_tilde"] * 1e10
        return (
            self.grid["metric_factor"]
            * _trapezoid_weights(self.grid)
            * 2
            * np.pi
            * length**3
        )

    @property
    def equilibrium_displacement(self) -> np.ndarray:
        """|D| in C/m^2 of the charge the solvent equilibrated to.

        For a nonequilibrium state this is the field of the frozen-at charge.
        """
        a_tilde = self.grid["parameters"]["a_tilde"]
        reduced = self.fields["eps_eq"] * self.fields["equilibrium_field_magnitude"]
        return reduced * constants.E / (4 * np.pi * a_tilde**2)

    @property
    def equilibrium_field_V_per_A(self) -> np.ndarray:
        """Equilibrium local |E| in V/Angstrom.

        For a nonequilibrium state this is the field the frozen orientations
        equilibrated to.
        """
        a_tilde = self.grid["parameters"]["a_tilde"]
        e0 = constants.E / (4 * np.pi * constants.EPSILON_0 * a_tilde**2)
        return self.fields["equilibrium_field_magnitude"] * e0 * 1e-10

    def alignment(self, solvent) -> np.ndarray:
        """Mean dipole alignment <cos theta> of a solvent in the equilibrium field.

        solvent is a Solvent or its name.
        """
        from electrode_DSCFT import physics

        return physics.dipole_alignment(
            self._solvent(solvent),
            self.equilibrium_field_V_per_A,
            self.metadata["temperature"],
        )

    def surface_average(self, solvent) -> float:
        """Area-averaged volume fraction of a solvent on the cavity surface.

        The cavity surface is the grid's first sigma column, where the area
        element is proportional to sin(tau) / (cosh(sigma_1) - cos(tau))^2.
        solvent is a Solvent or its name.
        """
        name = self._solvent(solvent).name
        tau = self.grid["tau"][:, 0]
        sigma1 = self.grid["parameters"]["sigma1"]
        area = np.sin(tau) / (np.cosh(sigma1) - np.cos(tau)) ** 2
        values = self.volume_fractions[name][:, 0]
        return float(trapezoid(area * values, tau) / trapezoid(area, tau))

    def _solvent(self, solvent):
        name = solvent if isinstance(solvent, str) else solvent.name
        for candidate in self.metadata["solvents"]:
            if candidate.name == name:
                return candidate
        available = ", ".join(s.name for s in self.metadata["solvents"])
        raise KeyError(f"Unknown solvent {name!r}. Available solvents: {available}")


def _per_volume(contributions: np.ndarray, volumes: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(volumes > 0, contributions / volumes, np.nan)


# |D| in C/m^2 of a charge of 1 e at 1 Angstrom.
_D_UNIT = constants.E / (4 * np.pi * 1e-20)


def _delta_displacement(state: SolvationResult, delta_q: float) -> np.ndarray:
    """Return |D_R - D_P| in C/m^2 on the grid of state, for delta_q = q_R - q_P.

    In the prescribed-displacement approximation, D_R - D_P is the field of
    the charge delta_q and its image.
    """
    from electrode_DSCFT import physics

    kappa = state.metadata["image_charge_factor"]
    D_x, D_z = physics._calculate_displacement_fields(
        [delta_q, kappa * delta_q], state.grid
    )
    a_tilde = state.grid["parameters"]["a_tilde"]
    return np.hypot(D_x, D_z) * constants.E / (4 * np.pi * a_tilde**2)


def _density_versus_displacement(D_nodes, density_nodes):
    """Return sorted (|D|, density) pairs from the grid nodes, for interpolation."""
    ok = np.isfinite(density_nodes) & (D_nodes > 0)
    D_sorted, index = np.unique(D_nodes[ok], return_index=True)
    if D_sorted.size < 2:
        raise ValueError("No charge is transferred, so |D_R - D_P| is zero everywhere.")
    return D_sorted, density_nodes[ok][index]


def _shell_integral(
    D_nodes, density_nodes, r_minus_a, radius, distance, kappa, delta_q, n_cos=400
):
    """Integrate a density over spheres around the ion, as a function of |D_R - D_P|.

    The density depends on position only through |D_R - D_P|, so it is read off
    the grid nodes and integrated over each sphere of radius radius + r_minus_a
    centered on the ion, with Gauss-Legendre quadrature in cos(theta). Beyond
    r = distance the sphere enters the electrode, which is left out.
    """
    D_sorted, w_sorted = _density_versus_displacement(
        np.ravel(D_nodes), np.ravel(density_nodes)
    )
    nodes, weights = np.polynomial.legendre.leggauss(n_cos)
    profile = []
    for x in np.atleast_1d(r_minus_a):
        r = x + radius
        # cos(theta) of the electrode plane, theta from the outward normal
        c_min = max(-1.0, -distance / r)
        c = 0.5 * (1 - c_min) * nodes + 0.5 * (1 + c_min)
        rho, z_ion = r * np.sqrt(1 - c**2), r * c  # relative to the ion
        z_image = z_ion + 2 * distance  # relative to the image
        R_image = np.hypot(rho, z_image)
        D_x = delta_q * _D_UNIT * (rho / r**3 + kappa * rho / R_image**3)
        D_z = delta_q * _D_UNIT * (z_ion / r**3 + kappa * z_image / R_image**3)
        w = np.interp(np.log(np.hypot(D_x, D_z)), np.log(D_sorted), w_sorted)
        profile.append(0.5 * (1 - c_min) * np.sum(weights * w) * 2 * np.pi * r**2)
    return np.array(profile)


@dataclass(frozen=True)
class Reorganization:
    """Reorganization free energy lambda = G(P|R) - G(P) of a System.

    total and terms are in kcal/mol, and terms plus cavity_term
    sum to total. frozen is the P|R state (product charge, reactant
    composition and orientation frozen) and product the P state.

    When both states share one cavity, node_contributions holds each grid
    node's share of lambda (summing to total) and linear_node_contributions
    the linear-response partner on the same nodes, with the model's bulk
    permittivities. With different cavities (cavity='per_state' and
    different radii) the two states lie on different grids, so these
    pointwise arrays are None and cavity_term holds the work of resizing
    the cavity against the bulk pressure.

    For a bulk system (distance=None), the grid ends at a distant wall and
    bulk_remainder holds the analytic linear-response lambda beyond it.
    Then terms plus bulk_remainder sum to total, the node arrays cover
    the grid only, and linear_total includes bulk_remainder.
    """

    system: Any
    total: float
    terms: Mapping[str, float]
    frozen: SolvationResult
    product: SolvationResult
    cavity_term: float = 0.0
    bulk_remainder: float = 0.0
    node_contributions: Optional[np.ndarray] = None
    linear_node_contributions: Optional[np.ndarray] = None
    linear_total: Optional[float] = None

    def shell_profile(self, r_minus_a) -> np.ndarray:
        """Lambda per spherical shell around the ion, d(lambda)/dr in kcal/mol/Angstrom.

        r_minus_a is the shell's distance from the cavity surface in
        Angstrom. The part of each sphere inside the electrode is left out.
        """
        return self._shell(self.density(), r_minus_a)

    def linear_shell_profile(self, r_minus_a) -> np.ndarray:
        """Linear-response lambda per spherical shell, on the same footing as shell_profile."""
        return self._shell(self.linear_density(), r_minus_a)

    def _shell(self, density: np.ndarray, r_minus_a) -> np.ndarray:
        if any(s.surface_gamma_kcal != 0.0 for s in self.frozen.metadata["solvents"]):
            raise ValueError(
                "With a surface potential the density is not a function of |D| alone."
            )
        delta_q = self.system.reactant.charge - self.system.product.charge
        return _shell_integral(
            _delta_displacement(self.frozen, delta_q),
            density,
            r_minus_a,
            self.frozen.cavity_radius,
            self.frozen.metadata["distance_to_electrode"],
            self.frozen.metadata["image_charge_factor"],
            delta_q,
        )

    def density(self) -> np.ndarray:
        """Local lambda density in kcal/mol/Angstrom^3; NaN where a node has no volume."""
        return _per_volume(
            self._pointwise("node_contributions"), self.frozen.node_volumes
        )

    def linear_density(self) -> np.ndarray:
        """Linear-response density on the same nodes, kcal/mol/Angstrom^3."""
        return _per_volume(
            self._pointwise("linear_node_contributions"), self.frozen.node_volumes
        )

    def _pointwise(self, name: str) -> np.ndarray:
        values = getattr(self, name)
        if values is None:
            raise ValueError(
                "P|R and P were solved in different cavities, so their grids "
                "do not match point by point. Use the integrated energies."
            )
        return values


@dataclass(frozen=True)
class FreeEnergyCurves:
    """Diabatic free-energy curves along the charging coordinate zeta.

    At each zeta the solvent is equilibrated to the charge
    q_R + (q_P - q_R) zeta. G_R is the energy of the reactant charge and G_P
    that of the product charge in that frozen solvent, in kcal/mol, with
    G_R(0) = 0 and G_P(1) = overpotential.

    gap = G_R - G_P is the difference of these referenced curves. It equals
    the vertical energy gap E(reactant) - E(product) in the frozen solvent
    minus a constant (the free-energy difference between the two equilibria
    plus the overpotential), so center it before comparing with raw MD gaps.
    """

    zeta: np.ndarray
    G_R: np.ndarray
    G_P: np.ndarray
    gap: np.ndarray
    charge: np.ndarray
