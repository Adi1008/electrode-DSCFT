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
    """One solvent state: its free energy, terms, and local fields on the grid.

    energy_terms_kcal_mol sums to energy_kcal_mol; the field term includes the
    vacuum reference (metadata['vacuum_reference_kcal_mol']), which the local
    g_* densities do not.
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
            object.__setattr__(self, "volume_fractions", VolumeFractionAccessor(self.volume_fractions))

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
        """Volume in Angstrom^3 of each grid node (trapezoid weight times volume element, axisymmetric)."""
        parameters = self.grid["parameters"]
        length = parameters["f"] * parameters["a_tilde"] * 1e10
        return self.grid["metric_factor"] * _trapezoid_weights(self.grid) * 2 * np.pi * length**3

    @property
    def equilibrium_displacement(self) -> np.ndarray:
        """|D| in C/m^2 of the charge the solvent equilibrated to (the frozen-at charge for P|R)."""
        a_tilde = self.grid["parameters"]["a_tilde"]
        reduced = self.fields["eps_eq"] * self.fields["equilibrium_field_magnitude"]
        return reduced * constants.E / (4 * np.pi * a_tilde**2)

    @property
    def equilibrium_field_V_per_A(self) -> np.ndarray:
        """Local |E| in V/Angstrom that the (frozen) orientations equilibrated to."""
        a_tilde = self.grid["parameters"]["a_tilde"]
        e0 = constants.E / (4 * np.pi * constants.EPSILON_0 * a_tilde**2)
        return self.fields["equilibrium_field_magnitude"] * e0 * 1e-10

    def alignment(self, solvent) -> np.ndarray:
        """Mean dipole alignment <cos theta> of a solvent (object or name) in the equilibrium field."""
        from electrode_DSCFT import physics

        return physics.dipole_alignment(self._solvent(solvent), self.equilibrium_field_V_per_A, self.metadata["temperature"])

    def surface_average(self, solvent) -> float:
        """Area-averaged volume fraction of a solvent (object or name) on the cavity surface.

        The surface is the first sigma column, with area element sin(tau)/(cosh(sigma_1) - cos(tau))^2.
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
    """Return |D_R - D_P| in C/m^2 on state's grid: the field of delta_q = q_R - q_P and its image."""
    from electrode_DSCFT import physics

    kappa = state.metadata["image_coefficient"]
    D_x, D_z = physics._calculate_displacement_fields([delta_q, kappa * delta_q], state.grid)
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
    """Integrate a density, a function of |D_R - D_P| alone, over spheres around the ion.

    Gauss-Legendre in cos(theta) over each sphere of radius radius + r_minus_a; the part
    inside the electrode is left out.
    """
    D_sorted, w_sorted = _density_versus_displacement(np.ravel(D_nodes), np.ravel(density_nodes))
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
    """lambda = G(P|R) - G(P) for ions = (reactant, product), in kcal/mol.

    frozen is the P|R state and product the P state; terms + cavity_term +
    bulk_remainder = total. With one cavity, node_contributions splits lambda over
    the grid nodes and linear_node_contributions is the linear-response partner on
    the same nodes. With different cavities (cavity='per_state') these are None and
    cavity_term is the work of resizing the cavity. In bulk, the grid ends at a
    distant wall and bulk_remainder is the linear lambda beyond it.
    """

    ions: tuple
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
        """d(lambda)/dr in kcal/mol/Angstrom over spheres a distance r_minus_a from the cavity surface."""
        return self._shell(self.density(), r_minus_a)

    def linear_shell_profile(self, r_minus_a) -> np.ndarray:
        """Return the linear-response partner of shell_profile."""
        return self._shell(self.linear_density(), r_minus_a)

    def _shell(self, density, r_minus_a):
        if any(s.surface_gamma_kcal != 0.0 for s in self.frozen.metadata["solvents"]):
            raise ValueError("With a surface potential the density is not a function of |D| alone.")
        delta_q = self.ions[0].charge - self.ions[1].charge
        metadata = self.frozen.metadata
        return _shell_integral(
            _delta_displacement(self.frozen, delta_q), density, r_minus_a, self.frozen.cavity_radius,
            metadata["distance_to_electrode"], metadata["image_coefficient"], delta_q,
        )

    def density(self) -> np.ndarray:
        """Local lambda density in kcal/mol/Angstrom^3; NaN where a node has no volume."""
        return _per_volume(self._pointwise("node_contributions"), self.frozen.node_volumes)

    def linear_density(self) -> np.ndarray:
        """Linear-response density on the same nodes."""
        return _per_volume(self._pointwise("linear_node_contributions"), self.frozen.node_volumes)

    def _pointwise(self, name):
        values = getattr(self, name)
        if values is None:
            raise ValueError("P|R and P were solved in different cavities, so their grids do not match point by point.")
        return values


@dataclass(frozen=True)
class FreeEnergyCurves:
    """Diabatic curves along zeta: the solvent equilibrates to q_R + (q_P - q_R) zeta.

    G_R and G_P are the reactant and product charges in that frozen solvent, in kcal/mol,
    with G_R(0) = 0 and G_P(1) = overpotential. gap = G_R - G_P is the vertical energy gap
    minus a constant, so center it before comparing with raw MD gaps.
    """

    zeta: np.ndarray
    G_R: np.ndarray
    G_P: np.ndarray
    gap: np.ndarray
    charge: np.ndarray
