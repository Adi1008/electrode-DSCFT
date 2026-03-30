"""Result objects for electrode-DSCFT calculations."""

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

import numpy as np


@dataclass(frozen=True)
class SolvationResult:
    """Standardized container for a solvation-state calculation."""

    kind: Literal["equilibrium", "nonequilibrium"]
    energy_kcal_mol: float
    grid: Mapping[str, Any]
    fields: Mapping[str, np.ndarray]
    volume_fractions: Mapping[str, np.ndarray]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def field(self, name: str) -> np.ndarray:
        """Return a named field grid."""
        return self.fields[name]

    def volume_fraction(self, solvent: str) -> np.ndarray:
        """Return the local volume-fraction grid for a solvent."""
        return self.volume_fractions[solvent]
