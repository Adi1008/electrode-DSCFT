"""Literature benchmarks quoted in the appendix (cavity convention and literature benchmarks).

Run from the repository root:
    uv run python paper_figures/benchmarks.py

Zhuang and Wang give each charge state its own cavity and treat a two-ion
self-exchange: donor and acceptor in one solvent, with no electrode. With that
convention and geometry, this script recomputes
  - the 14 bare-ion entries of Table I of Zhuang and Wang, J. Chem. Phys. 143,
    224502 (2015), in water, and
  - nine points read off Fig. 2 of Zhuang and Wang, J. Phys. Chem. B 120, 6373
    (2016), in three solvent mixtures (paper_figures/data/zhuang_wang_2016_fig2.csv),
and writes the comparison to paper_figures/output/benchmarks.txt.

The two-ion geometry is not part of the package's public functions, so this script
builds its own bispherical grid around both ions and calls the package's local
solver directly. The solver, the prescribed displacement field, and the energy
expressions are the ones every manuscript figure uses.
"""

import csv
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from electrode_DSCFT import components, constants, physics

HERE = Path(__file__).resolve().parent
TEMPERATURE = 298.15  # K, as in Zhuang and Wang
GRID = 320  # points along each bispherical coordinate

# Table I of the 2015 paper: (case, donor radius, acceptor radius, separation (A),
# donor charge, published lambda (kcal/mol)); donor and acceptor exchange one electron.
TABLE_2015 = [
    ("Fe hs", 0.92, 0.785, 5.25, 2, 81.4),
    ("Fe ls", 0.75, 0.69, 5.25, 2, 57.2),
    ("Co hs", 0.885, 0.75, 6.6, 2, 90.9),
    ("Co ls", 0.79, 0.685, 6.6, 2, 87.1),
    ("Mn hs", 0.97, 0.785, 5.36, 2, 101.0),
    ("Mn ls", 0.81, 0.72, 5.36, 2, 70.4),
    ("V", 0.93, 0.78, 5.33, 2, 88.3),
    ("Cr", 0.94, 0.755, 5.32, 2, 106.0),
    ("Ru", 0.87, 0.82, 6.5, 2, 46.3),
    ("Ce", 1.15, 1.01, 7.36, 3, 75.6),
    ("Pu", 1.14, 1.0, 7.24, 3, 76.3),
    ("Pa", 1.16, 1.04, 7.34, 3, 65.7),
    ("U", 1.165, 1.03, 7.3, 3, 71.7),
    ("Am", 1.115, 0.99, 7.22, 3, 71.6),
]
# The 2016 paper: Fe2+/Fe3+ at 5.5 A, with methanol of volume 67.2 A^3 (its Table 1).
RADII_2016, SEPARATION_2016 = (0.92, 0.785), 5.5
SOLVENTS_2016 = {
    "water": components.Solvent("water"),
    "meoh": components.Solvent(
        name="meoh", dipole_moment=1.7, molecular_volume=67.2, polarizability=3.29
    ),
    "2propanol": components.Solvent("2propanol"),
    "pyridine": components.Solvent("pyridine"),
    "dmso": components.Solvent("dmso"),
}


def two_ion_grid(radius_d, radius_a, separation, points):
    """Bispherical grid over all space outside the donor (z > 0) and acceptor spheres.

    Lengths are in units of the harmonic-mean radius a_tilde; the keys are the
    ones the local solver reads.
    """
    a_tilde = 2 * radius_d * radius_a / (radius_d + radius_a)
    sigma_d = np.arccosh(
        (radius_d**2 - radius_a**2 + separation**2) / (2 * radius_d * separation)
    )
    sigma_a = -np.arccosh(
        (radius_a**2 - radius_d**2 + separation**2) / (2 * radius_a * separation)
    )
    f = radius_d * np.sinh(sigma_d) / a_tilde
    sigma_vals = np.linspace(sigma_a, sigma_d, points)
    tau_vals = np.linspace(0.0, np.pi, points)
    assert np.min(np.abs(sigma_vals)) > 1e-9  # sigma = tau = 0 is the point at infinity
    sigma, tau = np.meshgrid(sigma_vals, tau_vals)
    denominator = np.cosh(sigma) - np.cos(tau)
    x = f * np.sin(tau) / denominator
    z = f * np.sinh(sigma) / denominator
    z_d, z_a = f / np.tanh(sigma_d), f / np.tanh(sigma_a)
    return {
        "a_tilde": a_tilde * 1e-10,
        "f": f,
        "shape": sigma.shape,
        "x": x,
        "dz_d": z - z_d,
        "dz_a": z - z_a,
        "r_d": np.hypot(x, z - z_d),
        "r_a": np.hypot(x, z - z_a),
        "metric_factor": np.sin(tau) / denominator**3,
        "sigma_gap": sigma_vals[1] - sigma_vals[0],
        "tau_gap": tau_vals[1] - tau_vals[0],
    }


def displacement(grid, charge_d, charge_a):
    """Superposed point-charge displacement field of the two ions (reduced units)."""
    return {
        "D_x": charge_d * grid["x"] / grid["r_d"] ** 3
        + charge_a * grid["x"] / grid["r_a"] ** 3,
        "D_z": charge_d * grid["dz_d"] / grid["r_d"] ** 3
        + charge_a * grid["dz_a"] / grid["r_a"] ** 3,
    }


def self_exchange_lambda(solvents, fractions, radii, separation, charges, points=GRID):
    """Return lambda = G(P|R) - G(R) in kcal/mol with Zhuang and Wang's cavity convention.

    The product state interchanges the two species, so by reflection symmetry
    G(P) in the product cavities equals G(R) in the reactant cavities. The total
    excluded volume is the same in both states, so the neutral-solvent background
    cancels. The vacuum field energy of the charges present is subtracted locally.
    """
    grid = two_ion_grid(*radii, separation, points)
    alpha, volumes, dipoles = physics._make_solvent_arrays(solvents)
    bulk = np.asarray(fractions, dtype=float)
    csts = physics._calculate_constants(
        alpha, volumes, dipoles, grid["f"], grid["a_tilde"], bulk @ volumes, TEMPERATURE
    )
    reactant, product = displacement(grid, *charges), displacement(grid, *charges[::-1])
    equilibrium = physics._calculate_equilibrium_fields_array(
        csts, bulk, reactant, grid
    )
    frozen = physics._calculate_nonequilibrium_fields_array(
        csts,
        reactant,
        product,
        equilibrium["chi_or"],
        equilibrium["chi_el"],
        equilibrium["field_magnitude"],
        equilibrium["local_volume_fractions"],
        bulk,
        grid,
    )

    def density(result, field):
        vacuum = (
            0.5
            * csts["g_coeff"]
            * (field["D_x"] ** 2 + field["D_z"] ** 2)
            * grid["metric_factor"]
        )
        return (
            sum(result["free_energy_terms"].values()).reshape(grid["shape"])
            - vacuum
        )

    difference = density(frozen, product) - density(equilibrium, reactant)
    integral = (
        trapezoid(trapezoid(difference, axis=0), axis=0)
        * grid["sigma_gap"]
        * grid["tau_gap"]
    )
    return float(integral / constants.calculate_kcalbeta(TEMPERATURE))


def main():
    """Compute every benchmark and write paper_figures/output/benchmarks.txt."""
    lines = [
        f"Zhuang and Wang benchmarks: two-ion self-exchange, per-state cavities, T = {TEMPERATURE} K, "
        f"{GRID} x {GRID} grid. lambda in kcal/mol.",
        "",
    ]
    lines.append("Table I of Zhuang and Wang (2015), water:")
    deviations_2015 = []
    for case, a_d, a_a, separation, q, published in TABLE_2015:
        lam = self_exchange_lambda(
            [components.Solvent("water")], [1.0], (a_d, a_a), separation, (q, q + 1)
        )
        deviations_2015.append(100 * (lam - published) / published)
        lines.append(
            f"  {case:6s} published {published:6.1f}  DSCFT {lam:7.2f}  {deviations_2015[-1]:+.2f}%"
        )
        print(lines[-1], flush=True)
    lines += [
        f"  largest |deviation| {max(map(abs, deviations_2015)):.2f}% (published values have 3 significant "
        "figures)",
        "",
    ]

    lines.append(
        "Fig. 2 of Zhuang and Wang (2016), read off the figure (+-0.25 kcal/mol):"
    )
    deviations_2016 = []
    with (HERE / "data" / "zhuang_wang_2016_fig2.csv").open() as handle:
        for row in csv.DictReader(line for line in handle if not line.startswith("#")):
            first, second = (SOLVENTS_2016[name] for name in row["pair"].split("_"))
            x = float(row["x_A"])
            # Mole fractions to volume fractions.
            fractions = np.array([x, 1 - x]) * [
                first.molecular_volume_A3,
                second.molecular_volume_A3,
            ]
            fractions /= fractions.sum()
            lam = self_exchange_lambda(
                [first, second], fractions, RADII_2016, SEPARATION_2016, (2, 3)
            )
            published = float(row["lambda_kcal_mol"])
            deviations_2016.append(100 * (lam - published) / published)
            lines.append(
                f"  {row['pair']:18s} x_A = {x:.1f}  read {published:6.2f}  DSCFT {lam:6.2f}  "
                f"{deviations_2016[-1]:+.2f}%"
            )
            print(lines[-1], flush=True)
    lines.append(f"  largest |deviation| {max(map(abs, deviations_2016)):.2f}%")

    output = HERE / "output"
    output.mkdir(exist_ok=True)
    (output / "benchmarks.txt").write_text("\n".join(lines) + "\n")
    print(f"Wrote {output / 'benchmarks.txt'}")


if __name__ == "__main__":
    main()
