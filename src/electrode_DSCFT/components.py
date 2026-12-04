"""Solvent and Ion classes with library lookup and custom properties."""

from pathlib import Path
from typing import Optional

import yaml

# Load data files once at module level
_DATA_DIR = Path(__file__).parent / "data"


def _load_yaml(filename):
    filepath = _DATA_DIR / filename
    if filepath.exists():
        with open(filepath) as f:
            return yaml.safe_load(f)
    return {}


SOLVENT_DATA = _load_yaml("solvents.yaml").get("solvents", {})
ION_DATA = _load_yaml("ions.yaml").get("ions", {})


def _print_catalog(
    title,
    data,
    include_details,
    *,
    detail_title=None,
    units_line=None,
    separator_len=0,
    detail_row=None,
    detail_note=None,
    trailing_note=None,
):
    print(
        title + "\n" + "=" * len(title) + "\n" + ", ".join(sorted(data.keys())) + "\n"
    )

    if include_details:
        if detail_title:
            print(detail_title + "\n" + "=" * len(detail_title))
        if units_line is not None:
            if separator_len:
                print(units_line + "\n" + "-" * separator_len)
            else:
                print(units_line)
        if detail_row:
            for name in sorted(data.keys()):
                detail_row(name, data[name])
        print()
        if detail_note:
            print(detail_note)

    if trailing_note:
        print(trailing_note)


def print_available_solvents(include_details: bool = False):
    """List all available solvents in the library."""

    def _row(name, data):
        print(f"{name:<12} | ", end="")
        print(f"dipole: {data['dipole_moment']:<6.3f} | ", end="")
        print(f"volume: {data['molecular_volume']:<8.2f} | ", end="")
        print(f"polarizability: {data['polarizability']:<8.3f}")

    _print_catalog(
        "Available Solvents",
        SOLVENT_DATA,
        include_details,
        detail_title="Detailed Solvent Properties",
        units_line="Units: dipole_moment (Debye), molecular_volume (Å³), polarizability (Å³)",
        separator_len=80,
        detail_row=_row,
        trailing_note="Note: you can create custom solvents by passing properties as keyword arguments to the Solvent class.\nFor example: custom_solvent = Solvent(name='custom_solvent', dipole_moment=2.5, molecular_volume=50.0, polarizability=3.0)\n",
    )


def print_available_ions(include_details: bool = False):
    """List all available ions in the library."""

    def _row(name, data):
        print(f"{name:<12} | ", end="")
        print(f"charge: {data['charge']:<d} | ", end="")
        print(f"radius: {data['radius']:.3f} Å")

    _print_catalog(
        "Available Ions",
        ION_DATA,
        include_details,
        detail_title="Detailed Ion Properties",
        units_line="Units: charge (e), radius (Å)",
        separator_len=50,
        detail_row=_row,
        detail_note="Note: you can create custom ions by passing properties as keyword arguments to the Ion class.\nFor example: custom_ion = Ion(name='custom_ion', charge=1, radius=1.0)\n",
    )


class Solvent:
    """Solvent with library lookup or custom properties."""

    def __init__(self, id: Optional[str] = None, **kwargs):
        """Initialize Solvent either from library ID or custom properties."""
        surface_gamma = kwargs.get("surface_gamma", 0.0)
        surface_length = kwargs.get("surface_length", None)
        if id:
            # Load from library
            if id.lower() not in SOLVENT_DATA:
                raise ValueError(f"Unknown solvent: {id}")
            data = SOLVENT_DATA[id.lower()]
            self._name = id
            self._dipole_moment = data["dipole_moment"]  # Debye
            self._molecular_volume = data["molecular_volume"]  # Angstrom^3
            self._polarizability = data["polarizability"]  # Angstrom^3
        else:
            # Custom solvent
            self._name = kwargs.get("name", "custom")
            self._dipole_moment = kwargs["dipole_moment"]
            self._molecular_volume = kwargs["molecular_volume"]
            self._polarizability = kwargs["polarizability"]

        self._surface_gamma_kcal = float(surface_gamma)
        self._surface_length_angstrom = (
            float(surface_length) if surface_length is not None else None
        )

    @classmethod
    def from_permittivities(
        cls,
        eps_inf: float,
        eps_s: float,
        dipole_density: float,
        temperature: float = 298.15,
        name: Optional[str] = None,
    ) -> "Solvent":
        """Return the model liquid with bulk (eps_inf, eps_s) and dipole density mu/v.

        dipole_density is in D/Angstrom^3. In the model, eps_inf - 1 is
        proportional to alpha/v and eps_s - eps_inf to mu^2/(v T), so fixing
        both permittivities and mu/v fixes mu, v, and alpha. The coefficients
        come from physics.bulk_dielectric_constants, so the conventions match
        the solver's.
        """
        from electrode_DSCFT import physics

        if not (eps_s > eps_inf >= 1.0) or not dipole_density > 0.0:
            raise ValueError("Require eps_s > eps_inf >= 1 and dipole_density > 0.")
        # Unit coefficients from a probe with mu = 1 D and v = alpha = 1 Angstrom^3.
        probe = cls(
            name="probe", dipole_moment=1.0, molecular_volume=1.0, polarizability=1.0
        )
        unit_inf, unit_s = physics.bulk_dielectric_constants(
            [probe], [1.0], temperature
        )
        dipole = (eps_s - eps_inf) / ((unit_s - unit_inf) * dipole_density)
        volume = dipole / dipole_density
        polarizability = (eps_inf - 1.0) * volume / (unit_inf - 1.0)
        return cls(
            name=name if name is not None else f"{dipole_density:g}",
            dipole_moment=dipole,
            molecular_volume=volume,
            polarizability=polarizability,
        )

    @property
    def name(self):
        """Return the name of the solvent."""
        return self._name

    @property
    def dipole_moment_D(self):
        """Dipole moment in Debye."""
        return self._dipole_moment

    @property
    def molecular_volume_A3(self):
        """Volume in Å³."""
        return self._molecular_volume

    @property
    def polarizability_A3(self):
        """Polarizability in Å³."""
        return self._polarizability

    @property
    def dipole_moment_si(self):
        """Dipole moment in C*m."""
        return self._dipole_moment * 3.336e-30

    @property
    def molecular_volume_si(self):
        """Volume in m^3."""
        return self._molecular_volume * 1e-30

    @property
    def polarizability_si(self):
        """Polarizability in F*m^2."""
        return self._polarizability * 1e-39 / 8.988

    @property
    def surface_gamma_kcal(self) -> float:
        """Short-range surface-field strength in kcal/mol."""
        return self._surface_gamma_kcal

    @property
    def surface_length_angstrom(self) -> Optional[float]:
        """Surface-field decay length in Å."""
        return self._surface_length_angstrom

    def __repr__(self):
        """Return a string representation of the Solvent object."""
        return (
            f"Solvent(name='{self.name}', dipole_moment={self.dipole_moment_D} D, "
            f"molecular_volume={self.molecular_volume_A3} Å³, "
            f"polarizability={self.polarizability_A3} Å³)"
        )


class Ion:
    """Ion with library lookup or custom properties."""

    def __init__(self, id: Optional[str] = None, **kwargs):
        """Initialize Ion either from library ID or custom properties."""
        if id:
            # Load from library
            if id.lower() not in ION_DATA:
                raise ValueError(f"Unknown ion: {id}")
            data = ION_DATA[id.lower()]
            self._name = id.lower()
            self._charge = data["charge"]
            self._radius = data["radius"]  # Å
        else:
            # Custom ion
            self._name = kwargs.get("name", "custom")
            self._charge = kwargs["charge"]
            self._radius = kwargs["radius"]

    @property
    def name(self):
        """Return the name of the ion."""
        return self._name

    @property
    def radius_angstroms(self):
        """Return the radius in Å."""
        return self._radius

    @property
    def radius_si(self):
        """Return the radius in meters."""
        return self._radius * 1e-10

    @property
    def charge(self):
        """Return the charge of the ion, in units of the elementary charge (e.g., +1, -1, +2)."""
        return self._charge

    def __repr__(self):
        """Return a string representation of the Ion object."""
        return f"Ion(name='{self.name}', charge={self.charge}, radius={self.radius_angstroms} Å)"
