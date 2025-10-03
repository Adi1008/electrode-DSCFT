import marimo

__generated_with = "0.16.3"
app = marimo.App(width="medium")


@app.cell
def _():
    from electrode_DSCFT import physics, components, plotting
    import matplotlib.pyplot as plt
    import numpy as np
    return components, physics, plotting, plt


@app.cell
def _(components):
    components.print_available_solvents(include_details=True)
    components.print_available_ions(include_details=True)
    return


@app.cell
def _():
    SIGMA_POINTS = 100
    TAU_POINTS = 100
    return SIGMA_POINTS, TAU_POINTS


@app.cell
def _(components):
    ion_R = components.Ion('li1')
    ion_P = components.Ion('li0')
    solvent1 = components.Solvent("water")
    solvent2 = components.Solvent("dmso")
    solvent3 = components.Solvent("meoh")
    solvent4 = components.Solvent("mecn")
    solvent5 = components.Solvent("pyridine")
    solvent6 = components.Solvent("2propanol")
    solvents = [solvent1, solvent2, solvent3, solvent4, solvent5, solvent6]
    volume_fractions = [0.1, 0.18, 0.18, 0.18, 0.18, 0.18]
    distance_to_electrode = 2.5  # in Angstroms
    return distance_to_electrode, ion_P, ion_R, solvents, volume_fractions


@app.cell
def _(
    SIGMA_POINTS,
    TAU_POINTS,
    distance_to_electrode,
    ion_R,
    physics,
    solvents,
    volume_fractions,
):
    G_solv, grid, fields = physics.calculate_equilibrium_fields(solvents, ion_R, volume_fractions, distance_to_electrode, sigma_points=SIGMA_POINTS, tau_points=TAU_POINTS, include_image_charge=True)
    return fields, grid


@app.cell
def _(fields, grid, plotting, plt):
    fig = plotting.plot_volume_fractions(
        grid=grid,
        field_values=fields["volume_fractions"],
        cmap="viridis",
        show_image_charge=False)

    plt.show()
    return


@app.cell
def _(
    SIGMA_POINTS,
    TAU_POINTS,
    distance_to_electrode,
    ion_P,
    ion_R,
    physics,
    solvents,
    volume_fractions,
):
    reorganization_energy, G_N, G_P = physics.calculate_reorganization_energy(solvents, ion_R, ion_P, volume_fractions, distance_to_electrode, sigma_points=SIGMA_POINTS, tau_points=TAU_POINTS, include_image_charge=True)
    return


@app.cell
def _(
    SIGMA_POINTS,
    TAU_POINTS,
    distance_to_electrode,
    ion_P,
    ion_R,
    physics,
    solvents,
    volume_fractions,
):
    reorganization_energy_wo_image_charge, G_N_woic, G_P_woic = physics.calculate_reorganization_energy(solvents, ion_R, ion_P, volume_fractions, distance_to_electrode, sigma_points=SIGMA_POINTS, tau_points=TAU_POINTS, include_image_charge=False)
    return


if __name__ == "__main__":
    app.run()
