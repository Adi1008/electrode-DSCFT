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
            self.name = id
            self.dipole_moment = data["dipole_moment"]  # Debye
            self.molecular_volume = data["molecular_volume"]  # Angstrom^3
            self.polarizability = data["polarizability"]  # Angstrom^3
            self.dielectric_constant = data.get("dielectric_constant")
        else:
            # Custom solvent
            self.name = kwargs.get("name", "custom")
            self.dipole_moment = kwargs["dipole_moment"]
            self.molecular_volume = kwargs["molecular_volume"]
            self.polarizability = kwargs["polarizability"]
            self.dielectric_constant = kwargs.get("dielectric_constant")
    
    @property
    def dipole_moment_si(self):
        """Dipole moment in C*m"""
        return self.dipole_moment * 3.336e-30
    
    @property
    def molecular_volume_si(self):
        """Volume in m^3"""
        return self.molecular_volume * 1e-30
    
    @property
    def polarizability_si(self):
        """Polarizability in F*m^2"""
        return self.polarizability * 1e-39 / 8.988


class Ion:
    """Ion with library lookup or custom properties"""
    
    def __init__(self, id: Optional[str] = None, **kwargs):
        if id:
            # Load from library
            if id.lower() not in ION_DATA:
                raise ValueError(f"Unknown ion: {id}")
            data = ION_DATA[id.lower()]
            self.name = id
            self.charge = data["charge"]
            self.radius = data["radius"]  # Angstroms
        else:
            # Custom ion
            self.name = kwargs.get("name", "custom")
            self.charge = kwargs["charge"]
            self.radius = kwargs["radius"]
    
    @property
    def radius_m(self):
        """Radius in meters"""
        return self.radius * 1e-10