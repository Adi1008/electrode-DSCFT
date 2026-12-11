# test_components.py
import pytest
from unittest.mock import patch, mock_open
from electrode_DSCFT import physics
from electrode_DSCFT.components import Ion, Mixture, Solvent, _composition, _load_yaml
import numpy as np


class TestLoadYaml:
    """Test the YAML loading functionality"""

    def test_load_yaml_file_exists(self):
        """Test loading a YAML file when it exists"""
        mock_yaml_content = "test:\n  key: value"
        mock_data = {"test": {"key": "value"}}

        with patch("pathlib.Path.exists", return_value=True):
            with patch("builtins.open", mock_open(read_data=mock_yaml_content)):
                with patch("yaml.safe_load", return_value=mock_data):
                    result = _load_yaml("test.yaml")
                    assert result == mock_data

    def test_load_yaml_file_not_exists(self):
        """Test loading a YAML file when it doesn't exist"""
        with patch("pathlib.Path.exists", return_value=False):
            result = _load_yaml("nonexistent.yaml")
            assert result == {}


class TestSolvent:
    """Test the Solvent class"""

    def test_create_solvent_from_library(self):
        """Test creating a solvent from the library"""
        solvent = Solvent(id="water")
        assert solvent.name == "water"
        assert solvent.dipole_moment_D == 1.85
        assert solvent.molecular_volume_A3 == 30.0
        assert solvent.polarizability_A3 == 1.45

    def test_create_solvent_from_library_case_insensitive(self):
        """Test that solvent ID is case-insensitive"""
        solvent1 = Solvent(id="WATER")
        solvent2 = Solvent(id="Water")
        solvent3 = Solvent(id="water")

        assert (
            solvent1.dipole_moment_si
            == solvent2.dipole_moment_si
            == solvent3.dipole_moment_si
        )
        assert (
            solvent1.molecular_volume_si
            == solvent2.molecular_volume_si
            == solvent3.molecular_volume_si
        )
        assert (
            solvent1.polarizability_si
            == solvent2.polarizability_si
            == solvent3.polarizability_si
        )

    def test_create_solvent_unknown_id(self):
        """Test creating a solvent with an unknown ID raises error"""
        with pytest.raises(ValueError, match="Unknown solvent: unknown_solvent"):
            Solvent(id="unknown_solvent")

    def test_create_custom_solvent(self):
        """Test creating a custom solvent with kwargs"""
        solvent = Solvent(
            name="custom_solvent",
            dipole_moment=2.5,
            molecular_volume=50.0,
            polarizability=3.0,
        )
        assert solvent.name == "custom_solvent"
        assert solvent.dipole_moment_D == 2.5
        assert solvent.molecular_volume_A3 == 50.0
        assert solvent.polarizability_A3 == 3.0

    def test_create_custom_solvent_minimal(self):
        """Test creating a custom solvent with minimal required kwargs"""
        solvent = Solvent(dipole_moment=2.5, molecular_volume=50.0, polarizability=3.0)
        assert solvent.name == "custom"  # Default name
        assert solvent.dipole_moment_D == 2.5
        assert solvent.molecular_volume_A3 == 50.0
        assert solvent.polarizability_A3 == 3.0

    def test_solvent_surface_defaults(self):
        """Test default surface-field parameters"""
        solvent = Solvent(id="water")
        assert solvent.surface_gamma_kcal == 0.0
        assert solvent.surface_length_angstrom is None

    def test_solvent_surface_custom_values(self):
        """Test custom surface-field parameters"""
        solvent = Solvent("water", surface_gamma=-0.5, surface_length=3.0)
        assert solvent.surface_gamma_kcal == -0.5
        assert solvent.surface_length_angstrom == 3.0

    def test_solvent_dipole_moment_si_conversion(self):
        """Test conversion of dipole moment to SI units"""
        solvent = Solvent(id="water")
        expected = 1.85 * 3.336e-30
        assert np.allclose(solvent.dipole_moment_si, expected, rtol=1e-8)

    def test_solvent_molecular_volume_si_conversion(self):
        """Test conversion of molecular volume to SI units"""
        solvent = Solvent(id="water")
        expected = 30.0 * 1e-30
        assert np.isclose(solvent.molecular_volume_si, expected, rtol=1e-8)

    def test_solvent_polarizability_si_conversion(self):
        """Test conversion of polarizability to SI units"""
        solvent = Solvent(id="water")
        expected = 1.45 * 1e-39 / 8.988
        assert np.isclose(solvent.polarizability_si, expected, rtol=1e-8)


class TestIon:
    """Test the Ion class"""

    def test_create_ion_from_library(self):
        """Test creating an ion from the library"""
        ion = Ion(id="li1")
        assert ion.name == "li1"
        assert ion.charge == 1
        assert ion.radius_angstroms == 0.90

    def test_create_ion_from_library_case_insensitive(self):
        """Test that ion ID is case-insensitive"""
        ion1 = Ion(id="FE2")
        ion2 = Ion(id="Fe2")
        ion3 = Ion(id="fe2")

        assert ion1.charge == ion2.charge == ion3.charge
        assert ion1.radius_angstroms == ion2.radius_angstroms == ion3.radius_angstroms

    def test_create_ion_unknown_id(self):
        """Test creating an ion with an unknown ID raises error"""
        with pytest.raises(ValueError, match="Unknown ion: unknown_ion"):
            Ion(id="unknown_ion")

    def test_create_custom_ion(self):
        """Test creating a custom ion with kwargs"""
        ion = Ion(name="custom_ion", charge=2, radius=1.5)
        assert ion.name == "custom_ion"
        assert ion.charge == 2
        assert ion.radius_angstroms == 1.5

    def test_create_custom_ion_minimal(self):
        """Test creating a custom ion with minimal required kwargs"""
        ion = Ion(charge=-1, radius=2.0)
        assert ion.name == "custom"  # Default name
        assert ion.charge == -1
        assert ion.radius_angstroms == 2.0

    def test_ion_radius_si_conversion(self):
        """Test conversion of radius to meters"""
        ion = Ion(id="li1")
        expected = 0.90 * 1e-10
        assert np.allclose(ion.radius_si, expected, rtol=1e-8)


class TestMixture:
    """Mixtures pair each solvent with its bulk volume fraction."""

    def test_mixture_keeps_order_and_fractions(self):
        water, meoh = Solvent("water"), Solvent("meoh")
        mixture = Mixture({water: 0.3, meoh: 0.7})
        assert mixture.solvents == (water, meoh)
        assert mixture.volume_fractions == (0.3, 0.7)
        assert repr(mixture) == "Mixture({water: 0.3, meoh: 0.7})"

    def test_composition_of_pure_solvent_and_mixture(self):
        water, meoh = Solvent("water"), Solvent("meoh")
        assert _composition(water) == ((water,), (1.0,))
        assert _composition(Mixture({water: 0.3, meoh: 0.7})) == ((water, meoh), (0.3, 0.7))

    def test_permittivities_match_the_bulk_formula(self):
        water, meoh = Solvent("water"), Solvent("meoh")
        mixture = Mixture({water: 0.3, meoh: 0.7})
        assert water.permittivities(310.0) == physics.bulk_dielectric_constants([water], [1.0], 310.0)
        assert mixture.permittivities(310.0) == physics.bulk_dielectric_constants(
            [water, meoh], [0.3, 0.7], 310.0
        )


class TestIntegration:
    """Integration tests for various scenarios"""

    def test_create_multiple_solvents(self):
        """Test creating multiple solvents doesn't interfere with each other"""
        water = Solvent(id="water")
        dmso = Solvent(id="dmso")
        custom = Solvent(dipole_moment=3.0, molecular_volume=100.0, polarizability=5.0)

        assert water.dipole_moment_D == 1.85
        assert dmso.dipole_moment_D == 3.96
        assert custom.dipole_moment_D == 3.0

    def test_create_multiple_ions(self):
        """Test creating multiple ions doesn't interfere with each other"""
        li1 = Ion(id="li1")
        fe2 = Ion(id="fe2")
        custom = Ion(charge=4, radius=2.5)

        assert li1.charge == 1
        assert fe2.charge == 2
        assert custom.charge == 4


class TestValidation:
    """Test parameter validation"""

    def test_custom_solvent_missing_required_params(self):
        """Test that creating a custom solvent without required params raises error"""
        with pytest.raises(KeyError):
            Solvent(molecular_volume=50.0, polarizability=3.0)  # Missing dipole_moment

        with pytest.raises(KeyError):
            Solvent(dipole_moment=2.5, polarizability=3.0)  # Missing molecular_volume

        with pytest.raises(KeyError):
            Solvent(dipole_moment=2.5, molecular_volume=50.0)  # Missing polarizability

    def test_custom_ion_missing_required_params(self):
        """Test that creating a custom ion without required params raises error"""
        with pytest.raises(KeyError):
            Ion(radius=1.5)  # Missing charge

        with pytest.raises(KeyError):
            Ion(charge=2)  # Missing radius


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
