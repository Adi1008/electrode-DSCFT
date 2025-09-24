import yaml
from pathlib import Path
from typing import Optional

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


class Solvent:
    """Solvent with library lookup or custom properties"""
    
    def __init__(self, id: Optional[str] = None, **kwargs):
        if id:
            # Load from library
            if id.lower() not in SOLVENT_DATA:
                raise ValueError(f"Unknown solvent: {id}")
            data = SOLVENT_DATA[id.lower()]
            self._name = id
            self._dipole_moment = data["dipole_moment"]  # Debye
            self._molecular_volume = data["molecular_volume"]  # Angstrom^3
            self._polarizability = data["polarizability"]  # Angstrom^3
            self._dielectric_constant = data.get("dielectric_constant")
        else:
            # Custom solvent
            self._name = kwargs.get("name", "custom")
            self._dipole_moment = kwargs["dipole_moment"]
            self._molecular_volume = kwargs["molecular_volume"]
            self._polarizability = kwargs["polarizability"]
            self._dielectric_constant = kwargs.get("dielectric_constant")

    @property
    def name(self):
        """Return the name of the solvent."""
        return self._name
    
    @property
    def dipole_moment_si(self):
        """Dipole moment in C*m"""
        return self._dipole_moment * 3.336e-30

    @property
    def molecular_volume_si(self):
        """Volume in m^3"""
        return self._molecular_volume * 1e-30
    
    @property
    def polarizability_si(self):
        """Polarizability in F*m^2"""
        return self._polarizability * 1e-39 / 8.988


class Ion:
    """Ion with library lookup or custom properties"""
    
    def __init__(self, id: Optional[str] = None, **kwargs):
        if id:
            # Load from library
            if id.lower() not in ION_DATA:
                raise ValueError(f"Unknown ion: {id}")
            data = ION_DATA[id.lower()]
            self._name = id.lower()
            self._charge = data["charge"]
            self._radius = data["radius"]  # Angstroms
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
    def radius_si(self):
        """Return the radius in meters"""
        return self._radius * 1e-10
    
    @property
    def charge(self):
        """Return the charge of the ion, in units of the elementary charge (i.e., +1, -1, +2, etc.)"""
        return self._charge
    
    def __repr__(self):
        return f"Ion(name='{self.name}', charge={self.charge}, radius={self.radius} Å)"