import marimo

__generated_with = "0.20.4"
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
    solvent2 = components.Solvent("2propanol")
    solvent3 = components.Solvent("meoh")
    solvent4 = components.Solvent("mecn")
    solvent5 = components.Solvent("pyridine")
    solvents = [solvent1, solvent2, solvent3, solvent4, solvent5]
    volume_fractions = [0.4, 0.15, 0.15, 0.15, 0.15]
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
    equilibrium_result = physics.calculate_equilibrium_fields(
        solvents,
        ion_R,
        volume_fractions,
        distance_to_electrode,
        sigma_points=SIGMA_POINTS,
        tau_points=TAU_POINTS,
    )
    return (equilibrium_result,)


@app.cell
def _(equilibrium_result, plotting, plt):
    volume_fraction_fig = plotting.plot_volume_fractions(
        equilibrium_result.grid,
        equilibrium_result.volume_fractions,
        cmap="viridis",
        show_image_charge=False,
    )

    plt.show()
    return


@app.cell
def _(equilibrium_result, plotting, plt):
    water_volume_fraction_fig = plotting.plot_volume_fractions(
        equilibrium_result.grid,
        equilibrium_result.volume_fractions("water"),
        cmap="viridis",
        show_image_charge=False,
    )
    plt.show()
    return


@app.cell
def _(equilibrium_result, plotting, plt):
    selected_volume_fraction_fig = plotting.plot_volume_fractions(
        equilibrium_result.grid,
        equilibrium_result.volume_fractions(["water", "meoh"]),
        cmap="viridis",
        show_image_charge=False,
    )
    plt.show()
    return


@app.cell
def _(equilibrium_result, plotting, plt):
    dielectric_constant_fig = plotting.plot_fields(
        grid=equilibrium_result.grid,
        field_values=equilibrium_result.fields["eps_eq"],
        cmap="viridis",
        title=r"$\varepsilon$",
    )

    plt.show()
    return


@app.cell
def _(equilibrium_result, plotting, plt):
    dielectric_anisotropy_fig = plotting.plot_dielectric_anisotropy(
        equilibrium_result,
        cmap="RdBu",
        show_field_direction=True,
        quiver_spacing=8,
        quiver_scale=25,
    )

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
    reorganization_energy, g_noneq, g_eq = physics.calculate_reorganization_energy(
        solvents,
        ion_R,
        ion_P,
        volume_fractions,
        distance_to_electrode,
        sigma_points=SIGMA_POINTS,
        tau_points=TAU_POINTS,
    )
    return


if __name__ == "__main__":
    app.run()
