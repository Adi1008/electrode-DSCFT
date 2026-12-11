"""Solvents, mixtures, and ions, from the library or with custom properties."""

from collections.abc import Mapping
from pathlib import Path
from typing import Optional, Union

import yaml

from electrode_DSCFT import constants

_DATA_DIR = Path(__file__).parent / "data"


def _load_yaml(filename):
    filepath = _DATA_DIR / filename
    if filepath.exists():
        with open(filepath) as f:
            return yaml.safe_load(f)
    return {}


SOLVENT_DATA = _load_yaml("solvents.yaml").get("solvents", {})
ION_DATA = _load_yaml("ions.yaml").get("ions", {})


def print_available_solvents(include_details: bool = False):
    """List the library solvents: dipole moment (D), molecular volume and polarizability (Angstrom^3)."""
    print("Available solvents: " + ", ".join(sorted(SOLVENT_DATA)))
    if include_details:
        for name, d in sorted(SOLVENT_DATA.items()):
            print(f"{name:<12} | dipole: {d['dipole_moment']:<6.3f} | volume: {d['molecular_volume']:<8.2f} "
                  f"| polarizability: {d['polarizability']:<8.3f}")


def print_available_ions(include_details: bool = False):
    """List the library ions: charge (e) and radius (Angstrom)."""
    print("Available ions: " + ", ".join(sorted(ION_DATA)))
    if include_details:
        for name, d in sorted(ION_DATA.items()):
            print(f"{name:<12} | charge: {d['charge']:<d} | radius: {d['radius']:.3f} A")


class Solvent:
    """A library solvent, Solvent("water"), or a custom one.

    Custom: Solvent(name=..., dipole_moment=..., molecular_volume=..., polarizability=...)
    in D and Angstrom^3. surface_gamma (kcal/mol) and surface_length (Angstrom) set an
    optional short-range wall potential.
    """

    def __init__(self, id: Optional[str] = None, **kwargs):
        if id:
            if id.lower() not in SOLVENT_DATA:
                raise ValueError(f"Unknown solvent: {id}")
            data, self.name = SOLVENT_DATA[id.lower()], id
        else:
            data, self.name = kwargs, kwargs.get("name", "custom")
        self.dipole_moment_D = data["dipole_moment"]
        self.molecular_volume_A3 = data["molecular_volume"]
        self.polarizability_A3 = data["polarizability"]
        self.surface_gamma_kcal = float(kwargs.get("surface_gamma", 0.0))
        length = kwargs.get("surface_length")
        self.surface_length_angstrom = float(length) if length is not None else None

    @classmethod
    def from_permittivities(cls, eps_inf, eps_s, dipole_density, temperature=constants.DEFAULT_TEMP, name=None):
        """Return the model liquid with bulk (eps_inf, eps_s) and dipole density mu/v in D/Angstrom^3.

        eps_inf - 1 scales as alpha/v and eps_s - eps_inf as mu^2/(v T), so the two
        permittivities and mu/v fix mu, v, and alpha.
        """
        if not (eps_s > eps_inf >= 1.0) or not dipole_density > 0.0:
            raise ValueError("Require eps_s > eps_inf >= 1 and dipole_density > 0.")
        # Unit coefficients from a probe with mu = 1 D and v = alpha = 1 Angstrom^3.
        probe = cls(dipole_moment=1.0, molecular_volume=1.0, polarizability=1.0)
        unit_inf, unit_s = probe.permittivities(temperature)
        dipole = (eps_s - eps_inf) / ((unit_s - unit_inf) * dipole_density)
        volume = dipole / dipole_density
        return cls(
            name=name if name is not None else f"{dipole_density:g}",
            dipole_moment=dipole,
            molecular_volume=volume,
            polarizability=(eps_inf - 1.0) * volume / (unit_inf - 1.0),
        )

    @property
    def dipole_moment_si(self):
        return self.dipole_moment_D * 3.336e-30

    @property
    def molecular_volume_si(self):
        return self.molecular_volume_A3 * 1e-30

    @property
    def polarizability_si(self):
        return self.polarizability_A3 * 1e-39 / 8.988

    def permittivities(self, temperature=constants.DEFAULT_TEMP) -> tuple[float, float]:
        """Return the bulk (eps_inf, eps_s) of the pure liquid at zero field."""
        from electrode_DSCFT import physics

        return physics.bulk_dielectric_constants([self], [1.0], temperature)

    def __repr__(self):
        return (f"Solvent(name='{self.name}', dipole_moment={self.dipole_moment_D} D, "
                f"molecular_volume={self.molecular_volume_A3} Å³, polarizability={self.polarizability_A3} Å³)")


class Mixture:
    """Solvents and their bulk volume fractions, e.g. Mixture({water: 0.3, methanol: 0.7}).

    The fractions must sum to 1; a solvent may have fraction 0.
    """

    def __init__(self, volume_fractions: Mapping[Solvent, float]):
        from electrode_DSCFT import physics

        self.solvents = tuple(volume_fractions)
        self.volume_fractions = tuple(float(x) for x in volume_fractions.values())
        if not all(isinstance(s, Solvent) for s in self.solvents):
            raise TypeError("Mixture keys must be Solvent objects.")
        physics._validate_volume_fractions(self.volume_fractions, self.solvents)

    def permittivities(self, temperature=constants.DEFAULT_TEMP) -> tuple[float, float]:
        """Return the bulk (eps_inf, eps_s) of the mixture at zero field."""
        from electrode_DSCFT import physics

        return physics.bulk_dielectric_constants(self.solvents, self.volume_fractions, temperature)

    def __repr__(self):
        parts = ", ".join(f"{s.name}: {x:g}" for s, x in zip(self.solvents, self.volume_fractions))
        return f"Mixture({{{parts}}})"


def _composition(solvent: Union[Solvent, Mixture]):
    """Return (solvents, volume_fractions) of a Solvent or a Mixture."""
    if isinstance(solvent, Mixture):
        return solvent.solvents, solvent.volume_fractions
    if isinstance(solvent, Solvent):
        return (solvent,), (1.0,)
    raise TypeError("solvent must be a Solvent or a Mixture.")


class Ion:
    """A library ion, Ion("fe2hydrated"), or a custom one, Ion(charge=..., radius=...) in e and Angstrom."""

    def __init__(self, id: Optional[str] = None, **kwargs):
        if id:
            if id.lower() not in ION_DATA:
                raise ValueError(f"Unknown ion: {id}")
            data, self.name = ION_DATA[id.lower()], id.lower()
        else:
            data, self.name = kwargs, kwargs.get("name", "custom")
        self.charge = data["charge"]
        self.radius_angstroms = data["radius"]

    @property
    def radius_si(self):
        return self.radius_angstroms * 1e-10

    def __repr__(self):
        return f"Ion(name='{self.name}', charge={self.charge}, radius={self.radius_angstroms} Å)"
