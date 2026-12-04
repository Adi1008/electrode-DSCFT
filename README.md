# electrode-DSCFT

This package applies the dipolar self-consistent field theory (DSCFT) framework [Refs. 1-3] developed by Zhen-Gang Wang's group to electron transfer reactions at electrodes.

## Reproducing the manuscript figures

The commands below use [uv](https://docs.astral.sh/uv/), a Python package manager. To
install it on macOS or Linux, run

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows, run

```bash
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

With an existing Python, `pip install uv` also works. Open a new terminal afterwards so that
`uv` is on the path. Then run:

```bash
git clone https://github.com/Adi1008/electrode-DSCFT.git
cd electrode-DSCFT
uv run python paper_figures/manuscript_figures.py
uv run python paper_figures/benchmarks.py
```

On the first call, `uv` installs Python 3.13 and the locked dependencies into `.venv/`.
The first script is a marimo notebook run as a script. It saves every computed figure in the
manuscript, including the appendix figures, as a PDF in `paper_figures/output/`, together
with `numbers.txt`, the table of every number the manuscript quotes from the calculations.
The first run takes about 15 minutes; later runs reuse the data cached in
`paper_figures/cache/`. The second script recomputes the literature benchmarks of the
appendix (Zhuang and Wang 2015 and 2016) and writes `paper_figures/output/benchmarks.txt`.
To open the notebook interactively, run `uv run marimo edit paper_figures/manuscript_figures.py`.
If XeLaTeX is installed, the figure text is typeset with it, as in the manuscript; otherwise
matplotlib's own fonts are used.

The only inputs besides the package are the files in `paper_figures/data/`: the MD
reorganization energies, energy gaps, box heights, and system table (molecule counts and
electrode separations), the MD snapshot image, and the points read off Fig. 2 of Zhuang and
Wang (2016). Each file's header states its source.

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

Python ≥ 3.11 is required (the `uv` environment uses Python 3.13), with numpy, scipy,
matplotlib, tqdm, pyyaml, and marimo (for the figure notebook).

```bash
git clone https://github.com/Adi1008/electrode-DSCFT.git
cd electrode-DSCFT
uv sync --locked
```

`uv sync` also installs the development tools (pytest, ruff). With pip, use
`pip install -e .` and run the figure notebook with
`python paper_figures/manuscript_figures.py`.

## Quick Start

### Example 1: Reorganization energy of Fe³⁺/Fe²⁺ near a metal electrode

Define the components first, then the `System`:

```python
from electrode_DSCFT import System, components

water = components.Solvent("water")
fe3 = components.Ion("fe3hydrated")  # reactant, radius 3.18 A
fe2 = components.Ion("fe2hydrated")  # product, radius 3.31 A

system = System(
    solvents=[water],
    volume_fractions=[1.0],
    reactant=fe3,
    product=fe2,
    distance=5.0,              # Angstrom, ion center to electrode; None for bulk
    image_charge_factor=-1.0,  # -1 grounded metal, 0 wall without an image
    temperature=298.15,        # K
    grid=100,                  # N x N bispherical grid
)

rx = system.reorganization()   # lambda = G(P|R) - G(P), kcal/mol
print(f"lambda = {rx.total:.2f} kcal/mol, linear response {rx.linear_total:.2f} kcal/mol")
print(rx.terms)
```

`rx.terms` holds the signed differences $\lambda_i=G_i(P|R)-G_i(P)$, which sum to
`rx.total`. In $P|R$, the product charge acts on the frozen reactant composition and
permanent-dipole orientations, while electronic polarization relaxes. Each term uses the
composition and electronic field of its own state. Both states use the product cavity by
default (here the Fe²⁺ cavity, although the two radii differ), so the common vacuum
reference cancels in `field`. Although each state's
polarization energy is nonnegative, individual lambda terms can have either sign;
they are coupled terms of a free-energy difference, not independent positive
relaxation costs. `rx.linear_total` is the linear-response value on the same grid.

### Example 2: Solvation free energies of the solvent states

```python
reactant = system.equilibrium(fe3)                  # R, in the Fe3+ cavity
product = system.equilibrium(fe2)                   # P
frozen = system.nonequilibrium(fe2, frozen_at=fe3)  # P|R

print(f"G(R) = {reactant.energy_kcal_mol:.2f} kcal/mol")
print(reactant.energy_terms_kcal_mol)
print(f"G(P|R) - G(P) = {frozen.energy_kcal_mol - product.energy_kcal_mol:.2f} kcal/mol")
```

Each state is a `SolvationResult` with the total solvation free energy, its terms, and the local fields,
permittivities, and compositions on the grid.

### Example 3: Mixtures, distance, and bulk

`replace` returns a copy of the system with any field changed:

```python
import numpy as np

methanol = components.Solvent("meoh")
mixture = system.replace(solvents=[water, methanol], volume_fractions=[0.3, 0.7])

for d in [4.0, 6.0, 10.0]:
    print(d, mixture.replace(distance=d).reorganization().total)

bulk = system.replace(distance=None)
print(bulk.reorganization().total, bulk.linear_response())

print(system.saturation_radius())  # r_shell in Angstrom

curves = system.free_energy_curves(np.linspace(-0.5, 1.5, 21))
print(curves.G_R, curves.G_P)
```

### Example 4: Visualize local fields

```python
from electrode_DSCFT import plotting

result = mixture.equilibrium(fe3)

fig = plotting.plot_fields(
    result,
    result.fields["eps_eq"],
    title="Static Dielectric Constant",
    colorbar_label=r"$\varepsilon$",
    show_image_charge=True,
)
fig.savefig("dielectric_constant.png", dpi=300, bbox_inches="tight")

fig2 = plotting.plot_dielectric_anisotropy(result, show_field_direction=True)
fig2.savefig("dielectric_anisotropy.png", dpi=300, bbox_inches="tight")

# Plot all, one, or a selected subset of local volume fractions
vf_all = plotting.plot_volume_fractions(result)
vf_water = plotting.plot_volume_fractions(
    result, result.volume_fractions("water"), show_field_direction=True
)
vf_subset = plotting.plot_volume_fractions(
    result, result.volume_fractions(["water", "meoh"])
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
from electrode_DSCFT import components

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

### The `System` API

A `System` holds the solvents, their bulk volume fractions, the reactant and product
ions, the distance to the electrode, the image-charge factor, the temperature, and the grid.

- `system.equilibrium(ion)` and `system.nonequilibrium(ion, frozen_at=...)` return the
  solvent states R, P, and P|R as `SolvationResult`s, with local fields, permittivities,
  compositions, `node_volumes`, `alignment(solvent)`, and `surface_average(solvent)`.
- `system.reorganization()` returns a `Reorganization` with the total and its signed
  terms, both states (`frozen` is P|R, `product` is P), the contribution of every
  grid node, the linear-response partner on the same grid, and `shell_profile()` /
  `linear_shell_profile()` for d(lambda)/dr around the ion.
- `system.free_energy_curves(zeta)` gives the diabatic curves G_R and G_P,
  `system.saturation_radius()` the radius of the saturated shell, and
  `system.linear_response()` the analytic linear-response lambda.
- `system.replace(...)` changes any field (distance, composition, ions, grid), and
  `system.reversed()` swaps reactant and product.
- With `cavity="product"` (default), both states use the product cavity when the radii
  differ; `cavity="per_state"` keeps the frozen solvent's cavity, as in Zhuang and Wang.

### Functional drivers

- `calculate_equilibrium_fields()` - Compute equilibrium solvation fields and free energy
- `calculate_nonequilibrium_fields()` - Compute non-equilibrium fields for electron transfer
- `calculate_reorganization_energy()` - Calculate reorganization energy (λ = G(P|R) - G(P))
- `calculate_g_curves()` - Generate free energy curves along reaction coordinate

## Testing

### Unit tests

Run the test suite:

```bash
uv run --locked python -m pytest
```

To run only the surface-reference checks:

```bash
uv run --locked python -m pytest tests/test_physics.py -k surface
```

## License

This code is released under the MIT License; see [LICENSE](LICENSE).

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## Contact

Please feel free to reach out with any questions, suggestions, or feedback any time at <aditya.shah@stanford.edu>.

## Acknowledgments

It is a pleasure to thank Leonardo Coello Escalante, Ethan Abraham, Daniel Markiewitz,
Junghyun Yoon, Prof. [David T. Limmer](https://chemistry.berkeley.edu/people/david-limmer),
Prof. [Martin Z. Bazant](https://cheme.mit.edu/profile/martin-z-bazant/), and
Prof. [Bilin Zhuang](https://www.hmc.edu/chemistry/faculty-staff/zhuang/) for helpful advice
and discussions. We especially appreciate Leonardo's guidance on setting up the molecular
dynamics simulations used to compute the reorganization free energies in the manuscript.
A.S. also thanks Chetan Chilkunda for introducing him to OpenMM and helping him learn to use it.

The molecular dynamics simulations in this work were performed on the
[Sherlock](https://www.sherlock.stanford.edu/) cluster. We also thank Stanford University and
[Stanford Research Computing](https://srcc.stanford.edu/) for providing these computational
resources and support. A.S. is grateful for support from the NSF Graduate Research Fellowship
under Grant No. DGE-2146755, the Stanford Graduate Fellowship, and the Chevron Fellowship in
Energy.

## References

1. Nakamura *et al.* (2012) [[doi]](https://doi.org/10.1103/PhysRevLett.109.257802)
2. Zhuang *et al.* (2015) [[doi]](https://doi.org/10.1063/1.4936586)
3. Zhuang *et al.* (2016) [[doi]](https://doi.org/10.1021/acs.jpcb.6b03295)
