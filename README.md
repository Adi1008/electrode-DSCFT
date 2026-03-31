# electrode-DSCFT

This package applies the dipolar self-consistent field theory (DSCFT) framework [Refs. 1-3] developed by Zhen-Gang Wang's group to charge transfer reactions at electrodes.

## Key Features

`electrode-DSCFT` solves the equations of dipolar self-consistent field theory to calculate:

- **Solvation free energies** (ΔG<sub>solv</sub>) for ions near metallic electrodes in pure or mixed solvents
- **Reorganization energies** (λ) for electron transfer reactions
- **Free energy curves** (G-curves) along electron transfer reaction coordinates

Additional features include:

- Pre-built library of common solvents (water, methanol, DMSO, acetonitrile, etc.) and ions (Li⁺, Fe²⁺/³⁺, etc.)
- Support for mixed solvent systems that have different affinities (attractive or repulsive) for the electrode surface
- Temperature-dependent calculations
- Anisotropic dielectric tensor calculations
- Comprehensive visualization tools for fields

## Installation

### Requirements

- Python ≥ 3.10
- numpy, scipy, matplotlib, tqdm, pyyaml

### Install from source

```bash
git clone <repository-url>
cd electrode-DSCFT
pip install -e .
```

Or using `uv`:

```bash
uv pip install -e .
```

## Quick Start

### Example 1: Calculate solvation energy for Li⁺ in water near electrode

```python
from electrode_DSCFT import physics, components

# Define the system
ion = components.Ion("li1")  # Li+ ion
solvent = components.Solvent("water")
bulk_volume_fractions = [1.0]  # Pure water
distance = 3.0  # Distance from ion center to electrode surface (Angstroms)

# Calculate equilibrium solvation free energy
G_solv, grid, fields = physics.calculate_equilibrium_fields(
    solvents=[solvent],
    ion=ion,
    bulk_volume_fractions=bulk_volume_fractions,
    d=distance,
    sigma_points=40,
    tau_points=40,
    image_charge_alpha=-1.0,
    temperature=298.15  # Kelvin
)

print(f"Solvation free energy: {G_solv:.2f} kcal/mol")
```

### Example 2: Calculate reorganization energy for Fe²⁺/Fe³⁺ in mixed solvent

```python
from electrode_DSCFT import physics, components

# Define initial and final states
ionR = components.Ion("fe3")  # Fe3+ (reactant)
ionP = components.Ion("fe2")  # Fe2+ (product)

# Mixed solvent: 50% water, 50% acetonitrile
solvents = [components.Solvent("water"), components.Solvent("mecn")]
volume_fractions = [0.5, 0.5]

# Calculate reorganization energy
lambda_reorg, G_N, G_P = physics.calculate_reorganization_energy(
    solvents=solvents,
    ionR=ionR,
    ionP=ionP,
    bulk_volume_fractions=volume_fractions,
    d=5.0,  # Angstroms
    image_charge_alpha=-1.0
)

print(f"Reorganization energy: {lambda_reorg:.2f} kcal/mol")
```

### Example 3: Visualize dielectric fields

```python
from electrode_DSCFT import physics, components, plotting

# Calculate fields (as in Example 1)
ion = components.Ion("li1")
solvent = components.Solvent("water")
equilibrium_result = physics.calculate_equilibrium_fields(
    solvents=[solvent],
    ion=ion,
    bulk_volume_fractions=[1.0],
    d=3.0
)

# Plot dielectric constant
fig = plotting.plot_fields(
    grid=equilibrium_result.grid,
    field_values=equilibrium_result.fields["eps_eq"],
    title="Static Dielectric Constant",
    colorbar_label=r'$\varepsilon$',
    show_image_charge=True
)
fig.savefig("dielectric_constant.png", dpi=300, bbox_inches='tight')

# Plot dielectric anisotropy
fig2 = plotting.plot_dielectric_anisotropy(
    equilibrium_result,
    show_field_direction=True
)
fig2.savefig("dielectric_anisotropy.png", dpi=300, bbox_inches='tight')

# Plot all, one, or a selected subset of local volume fractions
vf_all = plotting.plot_volume_fractions(
    equilibrium_result.grid,
    equilibrium_result.volume_fractions,
)
vf_water = plotting.plot_volume_fractions(
    equilibrium_result.grid,
    equilibrium_result.volume_fractions("water"),
)
vf_subset = plotting.plot_volume_fractions(
    equilibrium_result.grid,
    equilibrium_result.volume_fractions(["water", "meoh"]),
)
```

## Available Components

### View available solvents and ions

```python
from electrode_DSCFT import components

# List all available solvents
components.print_available_solvents(include_details=True)

# List all available ions
components.print_available_ions(include_details=True)
```

**Current library includes:**

- **Solvents**: water, methanol (meoh), DMSO (dmso), acetonitrile (mecn), 2-propanol, pyridine
- **Ions**: Ag⁺, Li⁰, Li⁺, Fe²⁺, Fe³⁺, Am³⁺, Am⁴⁺ (including hydrated variants)

### Create custom components

```python
# Custom solvent
custom_solvent = components.Solvent(
    name="my_solvent",
    dipole_moment=2.5,      # Debye
    molecular_volume=50.0,  # Angstrom^3
    polarizability=3.0      # Angstrom^3
)

# Custom ion
custom_ion = components.Ion(
    name="my_ion",
    charge=2,      # Elementary charges
    radius=1.5     # Angstroms
)
```

## Documentation

### Main Functions

- `calculate_equilibrium_fields()` - Compute equilibrium solvation fields and free energy
- `calculate_nonequilibrium_fields()` - Compute non-equilibrium fields for electron transfer
- `calculate_reorganization_energy()` - Calculate reorganization energy (λ = G_N - G_P)
- `calculate_g_curves()` - Generate free energy curves along reaction coordinate

## Testing

Run the test suite:

```bash
pytest tests/
```

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## Contact

Please feel free to reach out with any questions, suggestions, or feedback any time at <aditya.shah@stanford.edu>.

## Acknowledgments

Special thanks to Bilin Zhuang, Leonardo Coello Escalante, Ethan Abraham, Junghyun Yoon, and Daniel Markiewitz for advice and thoughtful discussions.

## References

1. Nakamura *et al.* (2012) [[link]](https://doi.org/10.1103/PhysRevLett.109.257802)
2. Zhuang *et al.* (2015) [[link]](https://doi.org/10.1063/1.4936586)
3. Zhuang *et al.* (2016) [[link]](https://doi.org/10.1021/acs.jpcb.6b03295)
