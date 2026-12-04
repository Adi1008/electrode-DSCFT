"""A redox couple in a solvent near an electrode, and the quantities it defines.

Define the components first, then the system, then ask for quantities:

    water = components.Solvent("water")
    fe3 = components.Ion(charge=3, radius=3.31)
    fe2 = components.Ion(charge=2, radius=3.31)
    system = System([water], [1.0], reactant=fe3, product=fe2, distance=5.0)
    rx = system.reorganization()

States are labeled as in the manuscript: R and P are the solvent equilibrated
to the reactant and product charge, and P|R is the product charge in the
reactant's frozen composition and orientation, with the electronic
polarization relaxed.
"""

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Literal, Optional, Union

import numpy as np

from electrode_DSCFT import components, constants, physics
from electrode_DSCFT.results import (
    _D_UNIT,
    FreeEnergyCurves,
    Reorganization,
    SolvationResult,
    _delta_displacement,
    _density_versus_displacement,
    _trapezoid_weights,
)

CAVITY_CONVENTIONS = ("product", "per_state")

# A bulk system is solved with a wall without an image this many cavity radii
# from the ion; beyond it the response is linear and is added analytically.
BULK_WALL_RADII = 50

# saturation_radius reads the local density near a wall without an image this
# far from the ion (Angstrom), where the solvent near the ion is bulk-like and
# the grid resolves the inner shell finely.
SHELL_WALL_DISTANCE = 20.0


def _in_cavity(ion: components.Ion, radius: float) -> components.Ion:
    """Return ion, or an ion of the same charge in a cavity of the given radius."""
    if ion.radius_angstroms == radius:
        return ion
    return components.Ion(
        charge=ion.charge, radius=radius, name=f"{ion.name}_in_{radius:g}A_cavity"
    )


@dataclass(frozen=True)
class System:
    """A reactant and product ion in a solvent near an electrode.

    distance is from the ion center to the electrode plane in Angstrom, or
    None for bulk solution without an electrode. image_charge_factor is -1
    for a grounded metal and 0 for a wall without an image charge. grid is N
    for an N x N bispherical grid or (sigma_points, tau_points).

    cavity sets the cavity of a nonequilibrium state when the reactant and
    product radii differ. With 'product' (the default), the cavity follows
    the charge present and only the solvent is frozen, so P|R and P share
    the product cavity. With 'per_state', the cavity stays with the frozen
    solvent, as in Zhuang and Wang, so P|R keeps the reactant cavity. With
    equal radii the two conventions are identical.
    """

    solvents: Sequence[components.Solvent]
    volume_fractions: Sequence[float]
    reactant: components.Ion
    product: components.Ion
    distance: Optional[float]
    image_charge_factor: float = -1.0
    temperature: float = constants.DEFAULT_TEMP
    grid: Union[int, tuple[int, int]] = 100
    cavity: Literal["product", "per_state"] = "product"
    surface_length: Optional[float] = None

    def __post_init__(self) -> None:
        """Store sequences as tuples and validate every field."""
        object.__setattr__(self, "solvents", tuple(self.solvents))
        physics._validate_volume_fractions(self.volume_fractions, self.solvents)
        object.__setattr__(
            self, "volume_fractions", tuple(float(x) for x in self.volume_fractions)
        )
        object.__setattr__(
            self,
            "image_charge_factor",
            physics._validate_image_charge_factor(self.image_charge_factor),
        )
        if self.cavity not in CAVITY_CONVENTIONS:
            raise ValueError(f"cavity must be one of {CAVITY_CONVENTIONS}.")
        object.__setattr__(self, "grid", self._normalized_grid(self.grid))
        if (
            not isinstance(self.temperature, Real)
            or not math.isfinite(self.temperature)
            or self.temperature <= 0
        ):
            raise ValueError("temperature must be finite and positive.")
        if self.distance is None:
            if self._has_surface_potential():
                raise ValueError("A bulk system cannot have a surface potential.")
            return
        if not isinstance(self.distance, Real) or not math.isfinite(self.distance):
            raise ValueError("distance must be a finite number or None.")
        object.__setattr__(self, "distance", float(self.distance))
        largest = max(self.reactant.radius_angstroms, self.product.radius_angstroms)
        if self.distance <= largest:
            raise ValueError(
                f"distance ({self.distance:g} A) must exceed the cavity "
                f"radius ({largest:g} A)."
            )

    @staticmethod
    def _normalized_grid(grid) -> tuple[int, int]:
        points = (grid, grid) if isinstance(grid, Integral) else tuple(grid)
        if len(points) != 2 or not all(
            isinstance(n, Integral) and not isinstance(n, bool) and n >= 3
            for n in points
        ):
            raise ValueError(
                "grid must be an integer N >= 3 or a pair (sigma_points, tau_points)."
            )
        return int(points[0]), int(points[1])

    def replace(self, **changes) -> "System":
        """Return a copy with the given fields changed, validated again."""
        return dataclasses.replace(self, **changes)

    def reversed(self) -> "System":
        """Return the same system with reactant and product swapped."""
        return self.replace(reactant=self.product, product=self.reactant)

    def bulk_permittivities(self) -> tuple[float, float]:
        """Return the zero-field (eps_inf, eps_s) of the bulk mixture."""
        return physics.bulk_dielectric_constants(
            self.solvents, self.volume_fractions, self.temperature
        )

    def linear_response(self) -> float:
        """Return the analytic linear-response lambda in kcal/mol.

        The transferred charge is product.charge - reactant.charge, in the
        product cavity, at this distance and image factor (or in bulk for
        distance=None), with the model's own bulk permittivities.
        """
        eps_inf, eps_s = self.bulk_permittivities()
        return float(
            physics.linear_response_lambda(
                self.product.charge - self.reactant.charge,
                self.product.radius_angstroms,
                self.distance,
                self.image_charge_factor,
                eps_inf,
                eps_s,
            )
        )

    def equilibrium(self, ion: components.Ion) -> SolvationResult:
        """Return the solvent equilibrated to ion, in ion's cavity."""
        if self.distance is None:
            state = self._bulk_wall().equilibrium(ion)
            remainder = self._equilibrium_remainder(ion.charge, state.cavity_radius)
            return self._with_remainder(state, remainder)
        result = physics._calculate_fields(self._setup(ion), "equilibrium", ion)
        return self._tag(result)

    def nonequilibrium(
        self, ion: components.Ion, *, frozen_at: components.Ion
    ) -> SolvationResult:
        """Return the charge of ion in the frozen solvent of frozen_at.

        The composition and orientation are those of the equilibrium state
        around frozen_at, and the electronic polarization relaxes to ion.
        The cavity is ion's under cavity='product' and frozen_at's under
        cavity='per_state'.
        """
        if self.distance is None:
            state = self._bulk_wall().nonequilibrium(ion, frozen_at=frozen_at)
            radius = state.cavity_radius
            remainder = self._equilibrium_remainder(
                ion.charge, radius
            ) + self._frozen_remainder(ion.charge - frozen_at.charge, radius)
            return self._with_remainder(state, remainder)
        if self.cavity == "per_state":
            setup = self._setup(frozen_at)
            result = physics._calculate_fields(setup, "nonequilibrium", frozen_at, ion)
        else:
            setup = self._setup(ion)
            frozen_ion = _in_cavity(frozen_at, ion.radius_angstroms)
            result = physics._calculate_fields(setup, "nonequilibrium", frozen_ion, ion)
        return self._tag(result, frozen_at=frozen_at)

    def reorganization(self) -> Reorganization:
        """Return lambda = G(P|R) - G(P) for reactant -> product.

        For oxidation, use system.reversed().reorganization().
        """
        if self.distance is None:
            return self._bulk_reorganization()
        reactant, product = self.reactant, self.product
        shared = reactant.radius_angstroms == product.radius_angstroms
        if self.cavity == "per_state" and not shared:
            frozen = self.nonequilibrium(product, frozen_at=reactant)
            final = self.equilibrium(product)
        else:
            # Both states sit in the product cavity, so they share one setup.
            setup = self._setup(product)
            frozen_ion = _in_cavity(reactant, product.radius_angstroms)
            frozen = self._tag(
                physics._calculate_fields(setup, "nonequilibrium", frozen_ion, product),
                frozen_at=reactant,
            )
            final = self._tag(physics._calculate_fields(setup, "equilibrium", product))
            shared = True

        terms = {
            name: frozen.energy_terms_kcal_mol[name]
            - final.energy_terms_kcal_mol[name]
            for name in physics.FREE_ENERGY_TERMS
        }
        cavity_term = 0.0 if shared else self._cavity_work()
        total = frozen.energy_kcal_mol - final.energy_kcal_mol + cavity_term

        pointwise = {}
        if shared:
            kcal_beta = constants.calculate_kcalbeta(self.temperature)
            nodes = (
                (frozen.fields["g_local"] - final.fields["g_local"])
                * _trapezoid_weights(frozen.grid)
                / kcal_beta
            )
            delta_D = _delta_displacement(frozen, reactant.charge - product.charge)
            linear = self._linear_density(delta_D) * frozen.node_volumes
            pointwise = dict(
                node_contributions=nodes,
                linear_node_contributions=linear,
                linear_total=float(linear.sum()),
            )

        return Reorganization(
            system=self,
            total=float(total),
            terms=terms,
            frozen=frozen,
            product=final,
            cavity_term=float(cavity_term),
            **pointwise,
        )

    def free_energy_curves(self, zeta, overpotential: float = 0.0) -> FreeEnergyCurves:
        """Return the diabatic free-energy curves G_R and G_P along zeta.

        At each zeta the solvent equilibrates to q_R + (q_P - q_R) zeta. Each
        curve keeps the cavity of its own ion: G_R the reactant's and G_P
        the product's. G_R(0) = 0 and G_P(1) = overpotential (kcal/mol),
        whichever zeta are sampled.
        """
        reactant, product = self.reactant, self.product
        if (
            self.cavity == "per_state"
            and reactant.radius_angstroms != product.radius_angstroms
        ):
            raise ValueError(
                "cavity='per_state' has no free-energy curves for different radii: "
                "a solvent frozen at an intermediate charge has no defined cavity."
            )
        geometry = self._bulk_wall() if self.distance is None else self
        zeta = np.atleast_1d(np.asarray(zeta, dtype=float))
        charges = reactant.charge + (product.charge - reactant.charge) * zeta
        curves = []
        for ion in (reactant, product):
            setup = geometry._setup(ion)
            reference = physics._calculate_fields(
                setup, "equilibrium", ion
            ).energy_kcal_mol
            values = np.zeros(zeta.size)
            for i, charge in enumerate(charges):
                frozen_at = components.Ion(charge=charge, radius=ion.radius_angstroms)
                values[i] = (
                    physics._calculate_fields(
                        setup, "nonequilibrium", frozen_at, ion
                    ).energy_kcal_mol
                    - reference
                )
                if self.distance is None:
                    values[i] += self._frozen_remainder(
                        ion.charge - charge, ion.radius_angstroms
                    )
            curves.append(values)
        G_R, G_P = curves[0], curves[1] + overpotential
        return FreeEnergyCurves(
            zeta=zeta, G_R=G_R, G_P=G_P, gap=G_R - G_P, charge=charges
        )

    def saturation_radius(self, threshold: float = 0.1) -> Optional[float]:
        """Return r_shell in Angstrom, or None when the ion has no saturated shell.

        r_shell is the radius of the region around the ion in bulk where the
        radial contribution to lambda lies more than threshold below linear
        response. It ignores this system's distance and image factor: the
        local density is read near a wall without an image SHELL_WALL_DISTANCE
        from the ion, as a function of |D_R - D_P|, and the onset is converted
        to the radius where the ion's bulk field reaches it.
        """
        if self._has_surface_potential():
            raise ValueError("r_shell requires a solvent without a surface potential.")
        rx = self.replace(
            distance=SHELL_WALL_DISTANCE, image_charge_factor=0.0
        ).reorganization()
        delta_q = self.reactant.charge - self.product.charge
        D_sorted, w_sorted = _density_versus_displacement(
            _delta_displacement(rx.frozen, delta_q).ravel(), rx.density().ravel()
        )
        D_curve = np.geomspace(D_sorted[0], D_sorted[-1], 2000)
        density_curve = np.interp(np.log(D_curve), np.log(D_sorted), w_sorted)
        below = density_curve < (1 - threshold) * self._linear_density(D_curve)
        if not below.any():
            return None
        D_onset = float(D_curve[np.argmax(below)])
        return float(np.sqrt(abs(delta_q) * _D_UNIT / D_onset))

    def _has_surface_potential(self) -> bool:
        return any(s.surface_gamma_kcal != 0.0 for s in self.solvents)

    def _setup(self, cavity_ion: components.Ion):
        sigma_points, tau_points = self.grid
        return physics._make_cavity_setup(
            self.solvents,
            cavity_ion,
            list(self.volume_fractions),
            self.distance,
            sigma_points,
            tau_points,
            self.image_charge_factor,
            self.temperature,
            self.surface_length,
        )

    def _tag(self, result: SolvationResult, frozen_at=None) -> SolvationResult:
        metadata = {**result.metadata, "cavity": self.cavity}
        if frozen_at is not None:
            metadata["frozen_at"] = frozen_at
        return dataclasses.replace(result, metadata=metadata)

    def _cavity_work(self) -> float:
        """Return p_bulk (V_R - V_P) in kcal/mol, with p_bulk = kT sum_s phi_s / v_s."""
        number_density = sum(
            phi / s.molecular_volume_A3
            for phi, s in zip(self.volume_fractions, self.solvents)
        )
        pressure = number_density / constants.calculate_kcalbeta(self.temperature)
        volume = (
            4
            * np.pi
            / 3
            * (self.reactant.radius_angstroms**3 - self.product.radius_angstroms**3)
        )
        return float(pressure * volume)

    def _linear_density(self, delta_D) -> np.ndarray:
        """Return (1/eps_inf - 1/eps_s) |D_R - D_P|^2 / (2 eps0) in kcal/mol/Angstrom^3.

        delta_D is |D_R - D_P| in C/m^2.
        """
        eps_inf, eps_s = self.bulk_permittivities()
        j_to_kcal_mol = constants.calculate_beta(
            self.temperature
        ) / constants.calculate_kcalbeta(self.temperature)
        return (
            (1 / eps_inf - 1 / eps_s)
            * np.asarray(delta_D) ** 2
            / (2 * constants.EPSILON_0)
            * j_to_kcal_mol
            * 1e-30
        )

    # Bulk systems: a distant wall plus the linear response beyond it.

    def _bulk_wall_distance(self) -> float:
        largest = max(self.reactant.radius_angstroms, self.product.radius_angstroms)
        return BULK_WALL_RADII * largest

    def _bulk_wall(self) -> "System":
        return self.replace(
            distance=self._bulk_wall_distance(), image_charge_factor=0.0
        )

    def _equilibrium_remainder(self, charge: float, radius: float) -> float:
        """Linear solvation energy beyond the bulk wall, -(1 - 1/eps_s) G_ref(outside)."""
        _, eps_s = self.bulk_permittivities()
        outside = physics.vacuum_reference_energy(
            charge, radius, None
        ) - physics.vacuum_reference_energy(
            charge, radius, self._bulk_wall_distance(), 0.0
        )
        return float(-(1 - 1 / eps_s) * outside)

    def _frozen_remainder(self, delta_q: float, radius: float) -> float:
        """Linear reorganization energy beyond the bulk wall for a charge change delta_q."""
        eps_inf, eps_s = self.bulk_permittivities()
        return float(
            physics.linear_response_lambda(delta_q, radius, None, 0.0, eps_inf, eps_s)
            - physics.linear_response_lambda(
                delta_q, radius, self._bulk_wall_distance(), 0.0, eps_inf, eps_s
            )
        )

    def _with_remainder(
        self, state: SolvationResult, remainder: float
    ) -> SolvationResult:
        terms = {
            **state.energy_terms_kcal_mol,
            "bulk_remainder": remainder,
        }
        metadata = {
            **state.metadata,
            "distance_to_bulk_wall": state.metadata["distance_to_electrode"],
            "bulk_remainder_kcal_mol": remainder,
        }
        return dataclasses.replace(
            state,
            energy_kcal_mol=state.energy_kcal_mol + remainder,
            energy_terms_kcal_mol=terms,
            metadata=metadata,
        )

    def _bulk_reorganization(self) -> Reorganization:
        rx = self._bulk_wall().reorganization()
        radius = rx.frozen.cavity_radius
        product = self.product
        delta_q = product.charge - self.reactant.charge
        frozen_remainder = self._equilibrium_remainder(
            product.charge, radius
        ) + self._frozen_remainder(delta_q, radius)
        product_remainder = self._equilibrium_remainder(
            product.charge, product.radius_angstroms
        )
        # With one cavity the equilibrium parts cancel exactly, leaving the
        # linear lambda of the region beyond the wall.
        remainder = (
            self._equilibrium_remainder(product.charge, radius) - product_remainder
        ) + self._frozen_remainder(delta_q, radius)
        return dataclasses.replace(
            rx,
            system=self,
            total=rx.total + remainder,
            frozen=self._with_remainder(rx.frozen, frozen_remainder),
            product=self._with_remainder(rx.product, product_remainder),
            bulk_remainder=remainder,
            linear_total=(
                None if rx.linear_total is None else rx.linear_total + remainder
            ),
        )
