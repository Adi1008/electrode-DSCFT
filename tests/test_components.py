# test_components.py
import pytest
import yaml
from pathlib import Path
from unittest.mock import patch, mock_open, MagicMock
from electrode_DSCFT.components import Solvent, Ion, _load_yaml, SOLVENT_DATA, ION_DATA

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
        assert solvent.dipole_moment == 1.85
        assert solvent.molecular_volume == 30.0
        assert solvent.polarizability == 1.45
    
    def test_create_solvent_from_library_case_insensitive(self):
        """Test that solvent ID is case-insensitive"""
        solvent1 = Solvent(id="WATER")
        solvent2 = Solvent(id="Water")
        solvent3 = Solvent(id="water")
        
        assert solvent1.dipole_moment == solvent2.dipole_moment == solvent3.dipole_moment
        assert solvent1.molecular_volume == solvent2.molecular_volume == solvent3.molecular_volume
    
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
            dielectric_constant=80.0
        )
        assert solvent.name == "custom_solvent"
        assert solvent.dipole_moment == 2.5
        assert solvent.molecular_volume == 50.0
        assert solvent.polarizability == 3.0
        assert solvent.dielectric_constant == 80.0
    
    def test_create_custom_solvent_minimal(self):
        """Test creating a custom solvent with minimal required kwargs"""
        solvent = Solvent(
            dipole_moment=2.5,
            molecular_volume=50.0,
            polarizability=3.0
        )
        assert solvent.name == "custom"  # Default name
        assert solvent.dipole_moment == 2.5
        assert solvent.molecular_volume == 50.0
        assert solvent.polarizability == 3.0
        assert solvent.dielectric_constant is None
    
    def test_solvent_dipole_moment_si_conversion(self):
        """Test conversion of dipole moment to SI units"""
        solvent = Solvent(id="water")
        expected = 1.85 * 3.336e-30
        assert abs(solvent.dipole_moment_si - expected) < 1e-35
    
    def test_solvent_molecular_volume_si_conversion(self):
        """Test conversion of molecular volume to SI units"""
        solvent = Solvent(id="water")
        expected = 30.0 * 1e-30
        assert abs(solvent.molecular_volume_si - expected) < 1e-35
    
    def test_solvent_polarizability_si_conversion(self):
        """Test conversion of polarizability to SI units"""
        solvent = Solvent(id="water")
        expected = 1.45 * 1e-39 / 8.988
        assert abs(solvent.polarizability_si - expected) < 1e-50
    
    def test_all_library_solvents(self):
        """Test that all solvents in the library can be loaded"""
        solvent_ids = ["water", "meoh", "dmso", "mecn", "2propanol", "pyridine"]
        for sid in solvent_ids:
            solvent = Solvent(id=sid)
            assert solvent.name == sid
            assert solvent.dipole_moment > 0
            assert solvent.molecular_volume > 0
            assert solvent.polarizability > 0


class TestIon:
    """Test the Ion class"""
    
    def test_create_ion_from_library(self):
        """Test creating an ion from the library"""
        ion = Ion(id="li1")
        assert ion.name == "li1"
        assert ion.charge == 1
        assert ion.radius == 0.90
    
    def test_create_ion_from_library_case_insensitive(self):
        """Test that ion ID is case-insensitive"""
        ion1 = Ion(id="FE2")
        ion2 = Ion(id="Fe2")
        ion3 = Ion(id="fe2")
        
        assert ion1.charge == ion2.charge == ion3.charge
        assert ion1.radius == ion2.radius == ion3.radius
    
    def test_create_ion_unknown_id(self):
        """Test creating an ion with an unknown ID raises error"""
        with pytest.raises(ValueError, match="Unknown ion: unknown_ion"):
            Ion(id="unknown_ion")
    
    def test_create_custom_ion(self):
        """Test creating a custom ion with kwargs"""
        ion = Ion(
            name="custom_ion",
            charge=2,
            radius=1.5
        )
        assert ion.name == "custom_ion"
        assert ion.charge == 2
        assert ion.radius == 1.5
    
    def test_create_custom_ion_minimal(self):
        """Test creating a custom ion with minimal required kwargs"""
        ion = Ion(
            charge=-1,
            radius=2.0
        )
        assert ion.name == "custom"  # Default name
        assert ion.charge == -1
        assert ion.radius == 2.0
    
    def test_ion_radius_m_conversion(self):
        """Test conversion of radius to meters"""
        ion = Ion(id="li1")
        expected = 0.90 * 1e-10
        assert abs(ion.radius_m - expected) < 1e-15
    
    def test_all_library_ions(self):
        """Test that all ions in the library can be loaded"""
        ion_ids = ["ag1", "li0", "li1", "fe2", "fe2hydrated", "fe3", "fe3hydrated"]
        for iid in ion_ids:
            ion = Ion(id=iid)
            assert ion.name == iid
            assert isinstance(ion.charge, int)
            assert ion.radius > 0
    
    def test_ion_with_zero_charge(self):
        """Test that neutral species (charge=0) can be created"""
        ion = Ion(id="li0")
        assert ion.charge == 0
        assert ion.radius == 1.45
    
    def test_ion_with_high_charge(self):
        """Test ions with high charges"""
        ion = Ion(id="fe3")
        assert ion.charge == 3
        assert ion.radius == 0.785


class TestIntegration:
    """Integration tests for various scenarios"""
    
    def test_create_multiple_solvents(self):
        """Test creating multiple solvents doesn't interfere with each other"""
        water = Solvent(id="water")
        dmso = Solvent(id="dmso")
        custom = Solvent(dipole_moment=3.0, molecular_volume=100.0, polarizability=5.0)
        
        assert water.dipole_moment == 1.85
        assert dmso.dipole_moment == 3.96
        assert custom.dipole_moment == 3.0
    
    def test_create_multiple_ions(self):
        """Test creating multiple ions doesn't interfere with each other"""
        li1 = Ion(id="li1")
        fe2 = Ion(id="fe2")
        custom = Ion(charge=4, radius=2.5)
        
        assert li1.charge == 1
        assert fe2.charge == 2
        assert custom.charge == 4
    
    def test_hydrated_vs_non_hydrated_ions(self):
        """Test that hydrated ions have larger radii than non-hydrated"""
        fe2 = Ion(id="fe2")
        fe2_hydrated = Ion(id="fe2hydrated")
        
        assert fe2_hydrated.radius > fe2.radius
        assert fe2_hydrated.charge == fe2.charge
        
        fe3 = Ion(id="fe3")
        fe3_hydrated = Ion(id="fe3hydrated")
        
        assert fe3_hydrated.radius > fe3.radius
        assert fe3_hydrated.charge == fe3.charge


# Optional: Test for missing required parameters when creating custom objects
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