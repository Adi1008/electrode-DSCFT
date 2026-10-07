"""Result objects for electrode-DSCFT calculations."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Union

import numpy as np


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

    energy_contributions_kcal_mol sums directly to energy_kcal_mol: the
    'field' term includes the vacuum reference stored in metadata as
    'vacuum_reference_kcal_mol'. Local g_field_local and g_local grids are
    metric-weighted densities before that analytic vacuum subtraction.
    """

    kind: Literal["equilibrium", "nonequilibrium"]
    energy_kcal_mol: float
    grid: Mapping[str, Any]
    fields: Mapping[str, np.ndarray]
    volume_fractions: Mapping[str, np.ndarray]
    energy_contributions_kcal_mol: Mapping[str, float] = field(default_factory=dict)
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
