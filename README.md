# electrode-DSCFT

This package applies the dipolar self-consistent field theory (DSCFT) framework [Refs. 1-3] developed by Zhen-Gang Wang's group to electron transfer reactions at electrodes.

## Reproducing the manuscript figures

The commands below use [uv](https://docs.astral.sh/uv/), a Python package manager. Run the following in your terminal:

```bash
git clone https://github.com/Adi1008/electrode-DSCFT.git
cd electrode-DSCFT
uv run python paper_figures/manuscript_figures.py
uv run python paper_figures/benchmarks.py
```

The first script is a marimo notebook run as a script. It reproduces every computed figure in the
manuscript, including the appendix figures.
These are saved as PDFs in `paper_figures/output/`, together
with `numbers.txt`, which lists the numbers the manuscript quotes from the figure calculations.
The first run takes about 15 minutes; later runs reuse the data cached in
`paper_figures/cache/`.

The second script recomputes the literature benchmarks of the
appendix (Zhuang and Wang 2015 and 2016) and writes `paper_figures/output/benchmarks.txt`.

The only inputs besides the package are the files in `paper_figures/data/`, which contain the MD
reorganization energies, energy gaps, box heights, and system table (molecule counts and
electrode separations), the MD snapshot image, and the points read off Fig. 2 of Zhuang and
Wang (2016). `gap_timeseries.csv.gz` also holds the raw MD energy gaps, every 1 ps sample of all 180
simulations, so the MD estimates can be refit.

## Installation

Python ≥ 3.11 is required (the `uv` environment uses Python 3.13).

```bash
git clone https://github.com/Adi1008/electrode-DSCFT.git
cd electrode-DSCFT
uv sync --locked
```

`uv sync` also installs the development tools (pytest, ruff). With pip, use `pip install -e .`.

To use the package in another project without cloning, add it from GitHub:

```bash
uv add git+https://github.com/Adi1008/electrode-DSCFT
```

## Quick Start

### Example 1: Reorganization energy of Fe³⁺/Fe²⁺ near a metal electrode

```python
import electrode_DSCFT as dscft

water = dscft.Solvent("water")
fe3 = dscft.Ion("fe3hydrated")  # reactant, radius 3.18 A
fe2 = dscft.Ion("fe2hydrated")  # product, radius 3.31 A

# lambda = G(P|R) - G(P) in kcal/mol, 5 A from a grounded metal
reorg = dscft.reorganization(fe3, fe2, water, distance=5.0)
print(f"lambda = {reorg.total:.2f} kcal/mol, linear response {reorg.linear_total:.2f} kcal/mol")
print(reorg.terms)
```

`distance` is from the ion center to the electrode plane in Å, or `None` for bulk solution.
The defaults are the manuscript's conditions: a grounded metal (`image_coefficient=-1`),
`temperature=300` K, and a 200 × 200 bispherical grid (`grid=200`). Both states of λ sit in
the product cavity, so λ does not depend on the reactant radius.
`reorg.terms` holds $\lambda_i=G_i^{\mathrm{P|R}}-G_i^{\mathrm{P}}$ for the translation, mixing,
orientation, polarization, and field terms, which sum to `reorg.total`. `reorg.linear_total` is the
linear-response value on the same grid.

### Example 2: Solvation free energies of the solvent states

```python
reactant = dscft.equilibrium(fe3, water, distance=5.0)                  # R, in the Fe3+ cavity
product = dscft.equilibrium(fe2, water, distance=5.0)                   # P
frozen = dscft.nonequilibrium(fe2, water, frozen_at=fe3, distance=5.0)  # P|R

print(reactant.energy_kcal_mol, reactant.energy_terms_kcal_mol)
print(frozen.energy_kcal_mol - product.energy_kcal_mol)  # equals reorg.total
```

Each state is a `SolvationResult` with the total solvation free energy, its terms, and the local fields,
permittivities, and compositions on the grid.

### Example 3: Mixtures, the electrode, and bulk

```python
import numpy as np

methanol = dscft.Solvent("meoh")
mixture = dscft.Mixture({water: 0.3, methanol: 0.7})  # bulk volume fractions

for d in [4.0, 6.0, 10.0]:
    print(d, dscft.reorganization(fe3, fe2, mixture, distance=d).total)

wall = dscft.reorganization(fe3, fe2, water, distance=5.0, image_coefficient=0.0)  # no image charge
oxidation = dscft.reorganization(fe2, fe3, water, distance=5.0)                    # swap the ions
bulk = dscft.reorganization(fe3, fe2, water, distance=None)

print(dscft.linear_response(fe3, fe2, water, distance=None))  # analytic linear response
print(dscft.saturation_radius(fe3, fe2, water))               # r_shell in Angstrom
print(water.permittivities(), mixture.permittivities())       # bulk (eps_inf, eps_s)

curves = dscft.free_energy_curves(fe3, fe2, water, np.linspace(-0.5, 1.5, 21), distance=5.0)
```

### Example 4: Plot local fields

```python
from electrode_DSCFT import plotting

result = dscft.equilibrium(fe3, mixture, distance=5.0)
plotting.plot_fields(result, result.fields["eps_eq"], colorbar_label=r"$\varepsilon$").savefig("eps.png")
plotting.plot_dielectric_anisotropy(result).savefig("anisotropy.png")
plotting.plot_volume_fractions(result).savefig("volume_fractions.png")  # one panel per solvent
```

## Components

`components.print_available_solvents()` and `components.print_available_ions()` list the library:
water, methanol (`meoh`), DMSO (`dmso`), acetonitrile (`mecn`), 2-propanol, and pyridine; Ag⁺, Li⁰,
Li⁺, Fe²⁺, Fe³⁺, Am³⁺, and Am⁴⁺, including hydrated variants. Custom components:

```python
custom_solvent = dscft.Solvent(name="my_solvent", dipole_moment=2.5, molecular_volume=50.0, polarizability=3.0)  # D, A^3, A^3
model_liquid = dscft.Solvent.from_permittivities(eps_inf=1.8, eps_s=8.0, dipole_density=0.06)  # mu/v in D/A^3
custom_ion = dscft.Ion(name="my_ion", charge=2, radius=1.5)  # e, A
```

## Documentation

Every function takes the ions first, then the solvent (a `Solvent` or a `Mixture`), then
keyword settings: `distance` (required; `None` for bulk), `image_coefficient` (κ_im: -1 for a
grounded metal, 0 for a wall without an image), `temperature`, and `grid`.

- `reorganization(reactant, product, solvent, distance=...)` returns a `Reorganization`: the total
  and its terms, both states (`frozen` is P|R, `product` is P), each grid node's contribution and its
  linear-response partner, and `shell_profile()` for d(lambda)/dr around the ion.
- `equilibrium(ion, solvent, distance=...)` and `nonequilibrium(ion, solvent, frozen_at=..., distance=...)`
  return the states R, P, and P|R as `SolvationResult`s.
- `free_energy_curves(reactant, product, solvent, zeta, distance=...)` gives the diabatic curves
  G_R and G_P, each in its own ion's cavity.
- `saturation_radius(reactant, product, solvent)` gives the radius of the saturated shell in bulk.
- `linear_response(reactant, product, solvent, distance=...)` gives the analytic linear-response lambda.
- `cavity="product"` (default) puts P|R and P in the product cavity when the radii differ;
  `cavity="per_state"` keeps the frozen solvent's cavity, as in Zhuang and Wang.

## Testing

```bash
uv run --locked python -m pytest
```

## License

This code is released under the MIT License; see [LICENSE](LICENSE).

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
