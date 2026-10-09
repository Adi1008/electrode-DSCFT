# electrode-DSCFT

This package applies the dipolar self-consistent field theory (DSCFT) framework [Refs. 1-3] developed by Zhen-Gang Wang's group to charge transfer reactions at electrodes.

## Key Features

`electrode-DSCFT` uses dipolar self-consistent field theory to calculate:

- **Solvation free energies** for ions near metallic electrodes in pure or mixed solvents
- **Reorganization energies** (λ) for electron transfer reactions
- **Free energy curves** (G-curves) along electron transfer reaction coordinates

Additional features include:

- Pre-built library of common solvents (water, methanol, DMSO, acetonitrile, etc.) and ions (Li⁺, Fe²⁺/³⁺, etc.), with the ability to define custom components
- Support for mixed solvent systems that have different affinities (attractive or repulsive) for the electrode surface
- Temperature-dependent calculations
- Anisotropic dielectric tensor calculations
- Comprehensive visualization tools for fields

## Installation

### Requirements

- Python ≥ 3.11 (the project environment uses Python 3.13)
- numpy, scipy, matplotlib, tqdm, pyyaml

### Install from source

```bash
git clone <repository-url>
cd electrode-DSCFT
pip install -e .
```

Or using `uv`:

```bash
uv sync --locked
```

The Python pin and lockfile select a compatible SciPy build. On recent macOS
versions, the previous Python 3.10 / SciPy 1.15.3 environment can fail during
import with a `_spropack` / `__thread_bss` binary-loader error, before any DSCFT
code runs ([upstream report](https://github.com/scipy/scipy/issues/25635)).
Run the `uv` command above to rebuild an older environment using the
project's Python version, then restart any notebook kernels using it.

## Notation and field names

The manuscript uses `psi_or` and `psi_el` for electrostatic potentials,
`Z_or,s` for the orientational partition factor, and `kappa_im` for the image
coefficient: `q_image = kappa_im * q`. The API parameter is
`image_charge_factor` (`-1` for a grounded metal, `0` for no image response).
Molecular polarizability retains `alpha`; solvent volume fractions retain
`varphi` in the manuscript. Free-energy names are unchanged.

The numerical solver works with **scaled electric-field magnitudes**, not
potential differences. `field_magnitude` means `|E| / E0`, where
`E0 = e / (4*pi*epsilon_0*a_tilde**2)` and `a_tilde` is the length scale in
`result.grid["parameters"]`, in meters. The returned fields are
`equilibrium_field_magnitude` and, for nonequilibrium states,
`electronic_field_magnitude`. Signed `grad_psi_or_*` and `grad_psi_el_*`
variables inside the solver are potential-gradient components, so their
negatives are electric-field components. `log_z_or` holds `log(Z_or,s)`.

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
result = physics.calculate_equilibrium_fields(
    solvents=[solvent],
    ion=ion,
    bulk_volume_fractions=bulk_volume_fractions,
    distance_to_electrode=distance,
    sigma_points=100,
    tau_points=100,
    image_charge_factor=-1.0,
    temperature=298.15,  # Kelvin
)

print(f"Solvation free energy: {result.energy_kcal_mol:.2f} kcal/mol")
print(result.energy_contributions_kcal_mol)
```

The returned `SolvationResult` separates the total into `translation`, `mixing`,
`orientational`, `polarization`, `field`, and `surface` contributions. They sum
directly to `energy_kcal_mol`:

$$G_{\rm solv}=G_{\rm t}+G_{\rm m}+G_{\rm or}+G_{\rm p}+G_{\rm field}+G_{\rm surf}.$$

The electronic polarization term is the nonnegative harmonic cost of deforming
molecular electron clouds,

$$G_{\rm p}=\frac{\epsilon_0}{2}\int_{\mathcal S}\chi_{\rm el}|E_{\rm el}|^2\,dV
=\frac12\int_{\mathcal S}\sum_s n_s\alpha_s|E_{\rm el}|^2\,dV
=\int_{\mathcal S}\sum_s n_s\frac{|p_s|^2}{2\alpha_s}\,dV,$$

where $n_s=\varphi_s/v_s$, $\epsilon_0\chi_{\rm el}=\sum_s n_s\alpha_s$, and
$p_s=\alpha_s E_{\rm el}$. A species with zero polarizability contributes zero.
This term does not include the full electrostatic benefit of inducing dipoles.
The excess electrostatic field term is

$$G_{\rm field}=\frac{\epsilon_0}{2}\int_{\mathcal S}|E_{\rm el}|^2\,dV-G_{\rm ref}.$$

Here $E_{\rm el}$ is the solvent-screened field, including permanent and induced
polarization and the electrode geometry, not the unscreened vacuum field.
Thus $G_{\rm p}+G_{\rm field}=G_{\rm el}-G_{\rm ref}$ in the former convention.
The translation, mixing, and orientational definitions, integration domain,
solvent references, prescribed-displacement approximation, and total energies
are unchanged. Surface affinity retains its neutral-solvent background subtraction.

The old `electronic` and `reference` contribution keys are replaced by
`polarization` and `field`. The vacuum reference is available for diagnostics as
`result.metadata["vacuum_reference_kcal_mol"]`; do not subtract it again.
Local metric-weighted fields include `g_polarization_local`, `g_field_local`,
and `g_surface_local`. The `g_field_local` and summed `g_local` grids are
**before** the analytic vacuum subtraction, which is applied after integration.

The vacuum reference is `physics.vacuum_reference_energy(charge, radius,
distance, image_charge_factor)`, which includes the finite-cavity image-field
correction.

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
lambda_reorg, G_N, G_P, lambda_components = physics.calculate_reorganization_energy(
    solvents=solvents,
    ion_reactant=ionR,
    ion_product=ionP,
    bulk_volume_fractions=volume_fractions,
    distance_to_electrode=5.0,  # Angstroms
    image_charge_factor=-1.0,
    return_components=True,
)

print(f"Reorganization energy: {lambda_reorg:.2f} kcal/mol")
print(lambda_components)
```

By default the function still returns `(lambda_reorg, G_N, G_P)`.
With `return_components=True`, the fourth item contains the signed differences
$\lambda_i=G_i(P|R)-G_i(P|P)$, which sum to the total reorganization energy.
This includes `polarization` and `field` (and `surface` when present).
In $P|R$, the product charge acts on the frozen reactant composition and
permanent-dipole orientations, while electronic polarization relaxes.
Each term uses the composition and electronic field of its own state.
Both states use the product cavity by default, so the common vacuum reference
cancels in `field`. Although each state's polarization energy is nonnegative,
individual lambda contributions can have either sign; they are coupled
contributions to a free-energy difference, not independent positive relaxation costs.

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
    distance_to_electrode=3.0
)

# Plot dielectric constant
fig = plotting.plot_fields(
    equilibrium_result,
    equilibrium_result.fields["eps_eq"],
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
    equilibrium_result,
)
vf_water = plotting.plot_volume_fractions(
    equilibrium_result,
    equilibrium_result.volume_fractions("water"),
    show_field_direction=True,
)
vf_subset = plotting.plot_volume_fractions(
    equilibrium_result,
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

### Analytic references

- `bulk_dielectric_constants()` - Zero-field optical and static permittivities of the bulk mixture
- `vacuum_reference_energy()` - Vacuum field energy G_ref of the ion and its image
- `linear_response_lambda()` - Reorganization energy of a uniform linear dielectric (Marcus limit)

## Testing

### Grid convergence benchmark

To measure solvation-energy convergence and wall time for a 50:50
water/acetonitrile mixture around a +1 ion near a metallic electrode:

```bash
MPLCONFIGDIR=/tmp/dscft-mpl XDG_CACHE_HOME=/tmp/dscft-cache .venv/bin/python explorations/grid_convergence/grid_convergence.py --rectangular
MPLCONFIGDIR=/tmp/dscft-mpl XDG_CACHE_HOME=/tmp/dscft-cache .venv/bin/python explorations/grid_convergence/plot_grid_convergence.py
```

The default sweep covers 15×15 through 400×400 using the production solver.
Results, timings, numerical checks, a CSV table, a methods report, and PNG/PDF/SVG
plots are saved under `explorations/grid_convergence/` (ignored by Git).
The runner checkpoints each solve and resumes matching results. Use `--output`
for a separate run, and pass that directory to the plotter with `--input`.
The report distinguishes total-energy convergence from convergence of individual
energy contributions and estimates the remaining error of the finest grid.

### Unit tests

Run the test suite:

```bash
uv run --locked python -m pytest
```

To run only the surface-reference checks:

```bash
uv run --locked python -m pytest tests/test_physics.py -k surface
```

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## Contact

Please feel free to reach out with any questions, suggestions, or feedback any time at <aditya.shah@stanford.edu>.

## Acknowledgments

Special thanks to Bilin Zhuang, Leonardo Coello Escalante, Ethan Abraham, Junghyun Yoon, and Daniel Markiewitz for advice and thoughtful discussions.

## References

1. Nakamura *et al.* (2012) [[doi]](https://doi.org/10.1103/PhysRevLett.109.257802)
2. Zhuang *et al.* (2015) [[doi]](https://doi.org/10.1063/1.4936586)
3. Zhuang *et al.* (2016) [[doi]](https://doi.org/10.1021/acs.jpcb.6b03295)
