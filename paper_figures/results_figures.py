import marimo

__generated_with = "0.21.1"
app = marimo.App(width="medium")

with app.setup:
    # Shared imports, parameters, and plotting conventions.
    import os
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "dscft-mpl"))
    if Path("/Library/TeX/texbin").is_dir():
        os.environ["PATH"] = "/Library/TeX/texbin" + os.pathsep + os.environ["PATH"]

    import marimo as mo
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import Normalize
    from matplotlib.patches import Circle, Rectangle
    from scipy.integrate import trapezoid

    from electrode_DSCFT import components, constants, physics

    HERE = Path(__file__).resolve().parent
    OUTPUT = HERE / "output"
    DATA = HERE / "data"

    # Conditions shared by every figure.
    TEMPERATURE = 300.0  # K
    RADIUS = 3.31  # Angstrom, common (product) cavity of Fe3+/Fe2+
    DISTANCE = 5.0  # Angstrom, ion center to electrode plane
    METAL = -1.0  # image-charge factor kappa_im of a grounded metal
    WALL = 0.0  # a solvent-excluding wall without an image charge
    GRID = 200  # bispherical grid points along sigma and tau (pure solvents)
    MIXTURE_GRID = 160  # mixtures; within 0.002 kcal/mol of a 300-point grid
    FINE_GRID = 1000  # local-density histograms in Fig. 3

    WATER = dict(name="water", dipole_moment=1.85, molecular_volume=30.0, polarizability=1.45)
    METHANOL = dict(name="methanol", dipole_moment=1.70, molecular_volume=67.3, polarizability=3.29)
    COMPONENTS = ("translation", "mixing", "orientational", "polarization", "field")

    # Unit conversions.
    E_CHARGE = constants.E
    EPS0 = constants.EPSILON_0
    D_UNIT = E_CHARGE / (4 * np.pi * 1e-20)  # C/m^2 of q/r^2, q in e, r in Angstrom
    DEBYE_PER_A3 = constants.DEBYE_TO_CM / 1e-30  # C/m^2 in one D/Angstrom^3
    KCAL_BETA = constants.calculate_kcalbeta(TEMPERATURE)  # 1/(RT) in mol/kcal
    # J -> kcal/mol with the solver's own convention, beta / kcal_beta.
    J_TO_KCAL_MOL = constants.calculate_beta(TEMPERATURE) / KCAL_BETA
    BORN_KCAL_A = physics._COULOMB_ENERGY_KCAL_ANGSTROM  # e^2/(4 pi eps0 * 1 Angstrom)

    # Charge states and reduction curves (each reduction colored by its reactant).
    CHARGE_COLORS = {1: "#0072B2", 2: "#E69F00", 3: "#009E73", 4: "#D55E00"}
    # Signed energy decompositions.
    COMPONENT_COLORS = {
        "total": "#000000",
        "translation": "#D55E00",
        "mixing": "#E69F00",
        "orientational": "#009E73",
        "polarization": "#0072B2",
        "field": "#B5609E",
    }
    COMPONENT_LABELS = {
        "total": r"$\lambda$",
        "translation": r"$\lambda_{\mathrm{t}}$",
        "mixing": r"$\lambda_{\mathrm{m}}$",
        "orientational": r"$\lambda_{\mathrm{or}}$",
        "polarization": r"$\lambda_{\mathrm{p}}$",
        "field": r"$\lambda_{\mathrm{field}}$",
    }
    CAPACITY_BLUES = ["#45A2D3", "#2383BA", "#126398", "#083C70"]
    CONTRAST_GREENS = ["#8FD1B4", "#4FB28B", "#1E8761", "#0A573B"]
    LINEAR = dict(color="black", linestyle=(0, (5, 3)), linewidth=1.2)
    BASELINE = dict(color="0.82", linewidth=0.6, zorder=0)
    TOTAL_WIDTH = 1.9
    COMPONENT_WIDTH = 1.3
    COMPONENT_DASH = (0, (4.5, 2.2))
    LABEL_SIZE = 7.5
    FIG_WIDTH = 7.0  # inches, REVTeX two-column text width


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Results figures for the electrode-DSCFT manuscript

    This notebook regenerates the five consolidated Results figures from the
    `electrode_DSCFT` package. Every reorganization energy, local field,
    composition, and energy density comes from the package's public solver
    functions:

    - `physics.calculate_reorganization_energy` for $\lambda=G^{\mathrm{P|R}}-G^{\mathrm P}$ and its signed components,
    - `physics.calculate_equilibrium_fields` and `physics.calculate_nonequilibrium_fields` for the
      local fields, permittivities, compositions, and free-energy densities on the solver grid,
    - `physics.bulk_dielectric_constants` and `physics.linear_response_lambda` for the
      controlled linear references.

    **Run it** from the repository root with `uv run marimo edit paper_figures/results_figures.py`
    (interactive) or `uv run python paper_figures/results_figures.py` (script). A full run takes a
    few minutes. PDF and PNG files are written to `paper_figures/output/`. Text is typeset with
    XeLaTeX in CMU Serif when both are installed; otherwise matplotlib's Computer Modern mathtext is used.

    **Conventions.** $T=300$ K. Model water has $\bar\mu=1.85$ D, $v=30$ Å$^3$, and
    $\alpha=1.45$ Å$^3$. Unless stated otherwise, $\lambda$ is the directional reduction energy
    $G^{\mathrm{P|R}}-G^{\mathrm P}$: the reactant's composition and orientation are frozen, and the
    electronic polarization relaxes at the product charge. Both states use the common cavity of
    radius $a$. Every DSCFT calculation uses the prescribed-displacement approximation: $\mathbf D$
    is the superposition of the ion and image point-charge fields, and the constitutive relations
    are solved locally. Linear references use the model's own bulk permittivities and the same
    solvent-accessible geometry as DSCFT.
    """)
    return


@app.function
def use_manuscript_style():
    """Typeset text with XeLaTeX in CMU Serif, or fall back to mathtext.

    Saved figures use the pgf backend so that every label is set by LaTeX.
    Without XeLaTeX and the CM Unicode fonts, the figures are still produced
    with matplotlib's Computer Modern mathtext, and a message is printed.
    """
    base = {
        "font.size": 8,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.4,
        "lines.solid_capstyle": "butt",
        "lines.dash_capstyle": "butt",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "axes.labelpad": 2.5,
        "legend.frameon": False,
        "axes.unicode_minus": False,
        "font.family": "serif",
        "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "savefig.dpi": 600,
    }
    font_path = ""
    if shutil.which("xelatex") and shutil.which("kpsewhich"):
        font_path = subprocess.run(
            ["kpsewhich", "cmunrm.otf"], capture_output=True, text=True
        ).stdout.strip()
    mpl.rcParams.update(base)
    if not font_path:
        print("XeLaTeX or the CM Unicode fonts were not found; using mathtext.")
        mpl.rcParams["pgf.texsystem"] = "pdflatex"
        return "mathtext"
    font_dir = Path(font_path).parent.as_posix() + "/"
    mpl.rcParams.update(
        {
            "pgf.texsystem": "xelatex",
            "pgf.rcfonts": False,
            "pgf.preamble": (
                r"\usepackage{fontspec}\usepackage{amsmath}"
                + r"\setmainfont{cmunrm.otf}[Path={"
                + font_dir
                + r"},ItalicFont=cmunti.otf,BoldFont=cmunbx.otf,BoldItalicFont=cmunbi.otf]"
            ),
        }
    )
    return "xelatex"


@app.function
def save_figure(fig, stem):
    """Write PDF and PNG copies to OUTPUT and return the PNG path."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pdf, png = OUTPUT / f"{stem}.pdf", OUTPUT / f"{stem}.png"
    if mpl.rcParams["pgf.texsystem"] == "xelatex":
        fig.savefig(pdf, backend="pgf")
        # Rasterize the typeset PDF so the preview matches the manuscript.
        subprocess.run(
            ["pdftocairo", "-png", "-r", "220", "-singlefile", str(pdf), str(png.with_suffix(""))],
            check=True,
        )
    else:
        fig.savefig(pdf)
        fig.savefig(png, dpi=220)
    return png


@app.function
def new_figure(height, boxes):
    """Create a figure of width FIG_WIDTH and add axes at boxes given in inches.

    Each box is (left, bottom, width, height) measured from the lower left.
    """
    fig = plt.figure(figsize=(FIG_WIDTH, height))
    axes = [
        fig.add_axes([l / FIG_WIDTH, b / height, w / FIG_WIDTH, h / height])
        for l, b, w, h in boxes
    ]
    return fig, axes


@app.function
def three_panels(height=2.25, bottom=0.42, size=1.62, lefts=(0.5, 2.88, 5.24), width=1.7):
    """Figure with three square-ish panels in a row."""
    return new_figure(height, [(left, bottom, width, size) for left in lefts])


@app.function
def panel_label(ax, letter, x=-0.27, y=1.02):
    """Place a panel label (a), (b), ... at the upper left of an axis."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="left", va="bottom", fontsize=9)


@app.function
def label(ax, x, y, text, color="black", **kwargs):
    """Direct label in data coordinates, colored like its curve."""
    kwargs.setdefault("ha", "left")
    kwargs.setdefault("va", "center")
    kwargs.setdefault("fontsize", LABEL_SIZE)
    return ax.text(x, y, text, color=color, **kwargs)


@app.function
def solvent(name, dipole_moment, molecular_volume, polarizability):
    """Custom solvent: dipole in D, volume and polarizability in Angstrom^3."""
    return components.Solvent(
        name=name,
        dipole_moment=dipole_moment,
        molecular_volume=molecular_volume,
        polarizability=polarizability,
    )


@app.function
def ion(charge, radius=RADIUS):
    """Ion of a given charge (in e) and cavity radius (in Angstrom)."""
    return components.Ion(charge=charge, radius=radius, name=f"ion{charge:+g}")


@app.function
def bulk_permittivities(solvents, fractions):
    """The model's weak-field bulk (eps_inf, eps_s); not fitted to experiment."""
    return physics.bulk_dielectric_constants(solvents, list(fractions), TEMPERATURE)


@app.function
def reorganization(solvents, fractions, q_reactant, q_product, distance=DISTANCE,
                   kappa=METAL, radius=RADIUS, grid=GRID):
    """Directional reorganization energy G(P|R) - G(P) and its components (kcal/mol)."""
    lam, _, _, parts = physics.calculate_reorganization_energy(
        solvents,
        ion(q_reactant, radius),
        ion(q_product, radius),
        list(fractions),
        float(distance),
        sigma_points=grid,
        tau_points=grid,
        image_charge_factor=kappa,
        temperature=TEMPERATURE,
    )
    out = {name: parts[name] for name in COMPONENTS}
    out["total"] = lam
    return out


@app.function
def equilibrium(solvents, fractions, charge, distance=DISTANCE, kappa=METAL,
                radius=RADIUS, grid=GRID):
    """Equilibrium solvent state around one charge (a SolvationResult)."""
    return physics.calculate_equilibrium_fields(
        solvents,
        ion(charge, radius),
        list(fractions),
        float(distance),
        sigma_points=grid,
        tau_points=grid,
        image_charge_factor=kappa,
        temperature=TEMPERATURE,
    )


@app.function
def frozen(solvents, fractions, q_reactant, q_product, distance=DISTANCE, kappa=METAL,
           radius=RADIUS, grid=GRID):
    """State P|R: product charge in the reactant's frozen composition and orientation."""
    return physics.calculate_nonequilibrium_fields(
        solvents,
        ion(q_reactant, radius),
        ion(q_product, radius),
        list(fractions),
        float(distance),
        sigma_points=grid,
        tau_points=grid,
        image_charge_factor=kappa,
        temperature=TEMPERATURE,
    )


@app.function
def reorganization_states(solvents, fractions, q_reactant, q_product, **kwargs):
    """Assemble lambda = G(P|R) - G(P) from the two solver states.

    Return the signed components (kcal/mol), the P|R result (which carries the
    reactant's equilibrium composition), and the P result.
    """
    state_pr = frozen(solvents, fractions, q_reactant, q_product, **kwargs)
    state_p = equilibrium(solvents, fractions, q_product, **kwargs)
    parts = {
        name: state_pr.energy_contributions_kcal_mol[name]
        - state_p.energy_contributions_kcal_mol[name]
        for name in COMPONENTS
    }
    parts["total"] = state_pr.energy_kcal_mol - state_p.energy_kcal_mol
    return parts, state_pr, state_p


@app.function
def bulk_linear_lambda(delta_q, eps_inf, eps_s, radius=RADIUS):
    """Bulk (Born-Marcus) limit of physics.linear_response_lambda, d -> infinity."""
    return 0.5 * BORN_KCAL_A * delta_q**2 * (1 / eps_inf - 1 / eps_s) / radius


@app.function
def bulk_reorganization(solvents, fractions, q_reactant, q_product, radius=RADIUS):
    """Bulk DSCFT lambda, with no electrode.

    The solver always includes an electrode plane, so place a no-image wall
    50 cavity radii away. Beyond it the field is weak and the response
    linear, so adding back the linear reorganization energy of the excluded
    half-space recovers the bulk value (within 0.002 kcal/mol of an
    ion-centered quadrature for water).
    """
    far = 50 * radius
    eps_inf, eps_s = bulk_permittivities(solvents, fractions)
    delta_q = q_product - q_reactant
    wall = reorganization(solvents, fractions, q_reactant, q_product, distance=far,
                          kappa=WALL, radius=radius, grid=400)["total"]
    half_space = bulk_linear_lambda(delta_q, eps_inf, eps_s, radius) - physics.linear_response_lambda(
        delta_q, radius, far, WALL, eps_inf, eps_s
    )
    return wall + half_space


@app.function
def trapezoid_weights(result):
    """Trapezoid weights in (tau, sigma) used by the solver's own integration."""
    g = result.grid
    n_tau, n_sigma = g["sigma"].shape
    w_tau = np.full(n_tau, abs(g["tau_gap"]))
    w_sigma = np.full(n_sigma, abs(g["sigma_gap"]))
    w_tau[[0, -1]] *= 0.5
    w_sigma[[0, -1]] *= 0.5
    return np.outer(w_tau, w_sigma)


@app.function
def grid_volumes(result):
    """Volume (Angstrom^3) represented by each grid node, axisymmetry included."""
    p = result.grid["parameters"]
    length = p["f"] * p["a_tilde"] * 1e10
    return result.grid["metric_factor"] * trapezoid_weights(result) * 2 * np.pi * length**3


@app.function
def displacement(result):
    """|D| in C/m^2 for the charge the solvent equilibrated to, from D = eps0 eps_r E."""
    a_tilde = result.grid["parameters"]["a_tilde"]
    reduced = result.fields["eps_eq"] * result.fields["equilibrium_field_magnitude"]
    return reduced * E_CHARGE / (4 * np.pi * a_tilde**2)


@app.function
def field_V_per_A(result):
    """Equilibrium local field |E| in V/Angstrom."""
    a_tilde = result.grid["parameters"]["a_tilde"]
    reduced = result.fields["equilibrium_field_magnitude"]
    return reduced * E_CHARGE / (4 * np.pi * EPS0 * a_tilde**2) * 1e-10


@app.function
def langevin(x):
    """Mean alignment <cos theta> = coth(x) - 1/x, with its small-x series."""
    x = np.asarray(x, dtype=float)
    small = np.abs(x) < 1e-3
    safe = np.where(small, 1.0, x)
    return np.where(small, x / 3 - x**3 / 45, 1 / np.tanh(safe) - 1 / safe)


@app.function
def cavity_surface_average(result, name):
    """Area-averaged volume fraction of one solvent just outside the cavity.

    The cavity surface is the grid's first sigma column. On that sphere the
    area element is proportional to sin(tau)/(cosh(sigma_1) - cos(tau))^2.
    """
    tau = result.grid["tau"][:, 0]
    sigma1 = result.grid["parameters"]["sigma1"]
    area = np.sin(tau) / (np.cosh(sigma1) - np.cos(tau)) ** 2
    return float(trapezoid(area * result.volume_fractions[name][:, 0], tau) / trapezoid(area, tau))


@app.function
def local_reorganization(state_pr, state_p):
    """Local reorganization free energy f(P|R) - f(P) on the solver grid.

    Return the energy density (kcal/mol/Angstrom^3; NaN on the two grid
    edges where the volume element vanishes) and each node's contribution to
    lambda (kcal/mol), which sum to the solver's lambda.
    """
    difference = state_pr.fields["g_local"] - state_p.fields["g_local"]
    contributions = difference * trapezoid_weights(state_pr) / KCAL_BETA
    volume = grid_volumes(state_pr)
    with np.errstate(divide="ignore", invalid="ignore"):
        density = np.where(volume > 0, contributions / volume, np.nan)
    return density, contributions


@app.function
def linear_density(D_reactant, charge_ratio, eps_inf, eps_s):
    """Linear-response density (1/eps_inf - 1/eps_s)|D_R - D_P|^2/(2 eps0), kcal/mol/A^3.

    D_reactant is in C/m^2, and D_P = charge_ratio * D_R in the prescribed field.
    """
    delta = (1 - charge_ratio) * np.asarray(D_reactant, dtype=float)
    return (1 / eps_inf - 1 / eps_s) * delta**2 / (2 * EPS0) * J_TO_KCAL_MOL * 1e-30


@app.cell
def _():
    style = use_manuscript_style()
    return (style,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Figure 1. Vary the ion: alignment, saturation, and reorganization

    (a) $\varepsilon_{\mathrm r}=|\mathbf D|/(\varepsilon_0|\mathbf E|)$, the constitutive ratio (not the
    differential response), around a $+3$ ion with $a=3.31$ Å at $d=5$ Å from a metal.
    (b) Mean dipole alignment with the local field along the outward normal ray drawn in (a).
    (c) $\lambda$ versus cavity radius at $d=5$ Å, with the common geometry-matched linear response.
    """)
    return


@app.function
def compute_figure1():
    water = [solvent(**WATER)]
    eps_inf, eps_s = bulk_permittivities(water, [1.0])

    # (a) Equilibrium around +3 near the metal, on the solver's own grid.
    state = equilibrium(water, [1.0], 3, grid=400)
    response_map = dict(x=state.grid["x"], z=state.grid["z"], eps_r=state.fields["eps_eq"])

    # (b) The grid row tau = 0 is the outward normal ray above the cavity.
    rays = {}
    for q in (1, 2, 3, 4):
        s = equilibrium(water, [1.0], q, grid=400)
        xi = water[0].dipole_moment_si * field_V_per_A(s)[-1] * 1e10 / (constants.K_B * TEMPERATURE)
        rays[q] = (s.grid["z"][-1] - DISTANCE - RADIUS, langevin(xi))

    # (c) Reorganization versus cavity radius for four reductions.
    radii = np.linspace(1.0, 4.8, 39)
    lam = {
        q: np.array([reorganization(water, [1.0], q, q - 1, radius=a)["total"] for a in radii])
        for q in mo.status.progress_bar((1, 2, 3, 4), title="Fig. 1(c)")
    }
    linear = np.array(
        [physics.linear_response_lambda(1, a, DISTANCE, METAL, eps_inf, eps_s) for a in radii]
    )
    return dict(eps=(eps_inf, eps_s), map=response_map, rays=rays, radii=radii, lam=lam,
                linear=linear)


@app.function
def plot_figure1(data):
    fig, (ax_a, ax_b, ax_c) = new_figure(
        2.25, [(0.42, 0.42, 1.62, 1.62), (2.98, 0.42, 1.72, 1.62), (5.2, 0.42, 1.72, 1.62)]
    )
    cax = fig.add_axes([2.1 / FIG_WIDTH, 0.42 / 2.25, 0.07 / FIG_WIDTH, 1.62 / 2.25])
    eps_inf, eps_s = data["eps"]

    # (a) Response map, mirrored about the ion axis (the problem is axisymmetric).
    m = data["map"]
    norm = Normalize(vmin=eps_inf, vmax=eps_s)
    for sign in (1, -1):
        mesh = ax_a.pcolormesh(sign * m["x"], m["z"], m["eps_r"], shading="gouraud",
                               cmap="viridis", norm=norm, rasterized=True)
    ax_a.add_patch(Rectangle((-20, -5), 40, 5, color="0.55", lw=0))
    ax_a.add_patch(Circle((0, DISTANCE), RADIUS, facecolor="white", edgecolor="black", lw=0.6))
    ax_a.text(0, DISTANCE, r"$+3$", ha="center", va="center", fontsize=8)
    ax_a.text(0, -1.0, "metal", ha="center", va="center", fontsize=7, color="white")
    ax_a.annotate("", xy=(0, 16.6), xytext=(0, DISTANCE + RADIUS),
                  arrowprops=dict(arrowstyle="-|>", color="white", lw=0.9, shrinkA=0, shrinkB=0,
                                  linestyle=(0, (3, 2)), mutation_scale=7))
    ax_a.text(0.5, 14.8, "(b)", color="white", fontsize=7, ha="left", va="center")
    ax_a.set(xlim=(-9, 9), ylim=(-2, 17.5), aspect="equal")
    ax_a.set_xlabel(r"parallel, $x$ [Å]")
    ax_a.set_ylabel(r"normal, $z$ [Å]")
    ax_a.set_xticks([-8, -4, 0, 4, 8])
    ax_a.set_yticks([0, 4, 8, 12, 16])
    bar = fig.colorbar(mesh, cax=cax)
    bar.set_ticks([2, 4, 6, 8, 10, 12])
    bar.ax.tick_params(direction="out", length=2, width=0.5, labelsize=7, right=True)
    bar.outline.set_linewidth(0.5)
    bar.set_label(r"$\varepsilon_{\mathrm{r}}=|\mathbf{D}|/(\varepsilon_0|\mathbf{E}|)$", labelpad=2)

    # (b) Alignment along the outward ray.
    ax_b.axhline(0, color="0.55", lw=0.7)
    ax_b.axhline(1, color="0.55", lw=0.7, ls=(0, (2, 2)))
    label(ax_b, 7.8, 0.94, "perfect alignment", "0.4", ha="right", va="top")
    label(ax_b, 0.15, 0.03, r"neutral, $q=0$", "0.4", ha="left", va="bottom")
    for q, (r, align) in data["rays"].items():
        keep = r <= 8.2
        ax_b.plot(r[keep], align[keep], color=CHARGE_COLORS[q])
        # Inline label on the curve, staggered along r - a.
        x = {1: 0.9, 2: 1.9, 3: 2.9, 4: 3.9}[q]
        label(ax_b, x, np.interp(x, r, align), rf"$+{q}$", CHARGE_COLORS[q], ha="center",
              bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax_b.set(xlim=(0, 8), ylim=(-0.05, 1.05))
    ax_b.set_xlabel(r"$r-a$ [Å]")
    ax_b.set_ylabel(r"$\langle\cos\theta\rangle$")

    # (c) Reorganization versus radius.
    radii = data["radii"]
    ax_c.plot(radii, data["linear"], **LINEAR)
    for q, values in data["lam"].items():
        ax_c.plot(radii, values, color=CHARGE_COLORS[q])
        text = rf"$+{q}\to{q - 1:+d}$".replace("+0", "0")
        if q == 4:  # below its curve, clear of +3 -> +2
            label(ax_c, 1.1, values[0] - 0.9, text, CHARGE_COLORS[q], va="top")
        else:
            label(ax_c, 1.1, values[0] + 0.9, text, CHARGE_COLORS[q], va="bottom")
    label(ax_c, 3.15, 30.5, "linear response", "black", va="bottom")
    ax_c.set(xlim=(1, 4.8), ylim=(0, 48))
    ax_c.set_xlabel(r"$a$ [Å]")
    ax_c.set_ylabel(r"$\lambda$ [kcal/mol]")

    for ax, letter in zip((ax_a, ax_b, ax_c), "abc"):
        panel_label(ax, letter, x=-0.3 if letter == "a" else -0.27)
    return fig


@app.cell
def _():
    figure1 = compute_figure1()
    return (figure1,)


@app.cell
def _(figure1, style):
    _fig = plot_figure1(figure1)
    _png = save_figure(_fig, "fig_results_ion")
    plt.close(_fig)
    mo.image(src=str(_png), width=900)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Figure 2. Vary the solvent: identical permittivities, different capacities

    Four model liquids share $\varepsilon_\infty=1.8$ and $\varepsilon_{\mathrm s}=8$ but differ in the
    dipole density $\bar\mu/v$, which is the saturated orientational polarization.
    (a) Pure-solvent constitutive law $P_{\mathrm{or}}=(\bar\mu/v)\,L(\beta\bar\mu E)$.
    (b) $\lambda(d)$ for $+3\to+2$, $a=3.31$ Å, metal.
    """)
    return


@app.function
def capacity_solvent(capacity, eps_inf=1.8, eps_s=8.0):
    """Model liquid with bulk eps_inf, eps_s and dipole density mu/v (D/Angstrom^3).

    In this model eps_inf - 1 is proportional to alpha/v and eps_s - eps_inf to
    mu^2/v, so fixing both permittivities and mu/v fixes mu, v, and alpha.
    Unit coefficients are read from the package so conventions cannot drift.
    """
    probe = solvent("probe", 1.0, 1.0, 1.0)  # mu = 1 D, v = alpha = 1 Angstrom^3
    unit_inf, unit_s = bulk_permittivities([probe], [1.0])
    mu = (eps_s - eps_inf) / ((unit_s - unit_inf) * capacity)
    volume = mu / capacity
    alpha = (eps_inf - 1) * volume / (unit_inf - 1)
    result = solvent(f"{capacity:.2f}", mu, volume, alpha)
    np.testing.assert_allclose(bulk_permittivities([result], [1.0]), [eps_inf, eps_s], rtol=1e-12)
    return result


@app.function
def compute_figure2():
    capacities = (0.04, 0.06, 0.08, 0.10)
    liquids = [capacity_solvent(c) for c in capacities]
    eps_inf, eps_s = 1.8, 8.0

    # (a) Saturating constitutive law and its infinite-capacity linear limit.
    E = np.geomspace(1e-3, 10, 600)  # V/Angstrom
    beta = constants.calculate_beta(TEMPERATURE)
    polarization = [
        c * langevin(beta * s.dipole_moment_si * E * 1e10) for c, s in zip(capacities, liquids)
    ]
    linear_polarization = EPS0 * (eps_s - eps_inf) * E * 1e10 / DEBYE_PER_A3

    # (b) Reorganization versus electrode distance.
    distances = np.linspace(3.6, 30.0, 67)
    lam = [
        np.array([reorganization([s], [1.0], 3, 2, distance=d)["total"] for d in distances])
        for s in mo.status.progress_bar(liquids, title="Fig. 2(b)")
    ]
    linear = np.array(
        [physics.linear_response_lambda(1, RADIUS, d, METAL, eps_inf, eps_s) for d in distances]
    )
    parameters = [(s.dipole_moment_D, s.molecular_volume_A3, s.polarizability_A3) for s in liquids]
    return dict(capacities=capacities, parameters=parameters, E=E, P=polarization,
                P_linear=linear_polarization, distances=distances, lam=lam, linear=linear)


@app.function
def plot_figure2(data):
    fig, (ax_a, ax_b) = new_figure(2.3, [(0.55, 0.42, 2.7, 1.7), (4.0, 0.42, 2.55, 1.7)])
    caps = data["capacities"]

    ax_a.plot(data["E"], data["P_linear"], **LINEAR)
    for c, color, P in zip(caps, CAPACITY_BLUES, data["P"]):
        ax_a.plot(data["E"], P, color=color)
        label(ax_a, 9.0, c + 0.0035, f"{c:.2f}", color, ha="right", va="bottom")
    label(ax_a, 0.36, 0.103, r"$\bar\mu/v\to\infty$ (linear)", "black", ha="right", va="center")
    label(ax_a, 9.0, 0.1155, r"$\bar\mu/v$", "0.3", ha="right", va="center")
    ax_a.set_xscale("log")
    ax_a.set(xlim=(1e-3, 10), ylim=(0, 0.124))
    ax_a.set_xlabel(r"$E$ [V/Å]")
    ax_a.set_ylabel(r"$P_{\mathrm{or}}$ [D Å$^{-3}$]")

    d = data["distances"]
    ax_b.plot(d, data["linear"], **LINEAR)
    label(ax_b, 15.5, np.interp(15.5, d, data["linear"]) + 0.35, "linear response", "black",
          ha="center", va="bottom")
    # Direct labels beyond the right edge; nudge the two closest apart.
    nudge = {0.10: 0.3, 0.08: -0.25}
    for c, color, lam in zip(caps, CAPACITY_BLUES, data["lam"]):
        ax_b.plot(d, lam, color=color)
        label(ax_b, 30.6, lam[-1] + nudge.get(c, 0.0), f"{c:.2f}", color, clip_on=False)
    label(ax_b, 30.6, data["linear"][-1] + 0.9, r"$\bar\mu/v$", "0.3", clip_on=False)
    ax_b.set(xlim=(3, 30), ylim=(4.5, 22))
    ax_b.set_xlabel(r"$d$ [Å]")
    ax_b.set_ylabel(r"$\lambda$ [kcal/mol]")

    panel_label(ax_a, "a", x=-0.19)
    panel_label(ax_b, "b", x=-0.19)
    return fig


@app.cell
def _():
    figure2 = compute_figure2()
    return (figure2,)


@app.cell
def _(figure2, style):
    _fig = plot_figure2(figure2)
    _png = save_figure(_fig, "fig_results_capacity")
    plt.close(_fig)
    mo.image(src=str(_png), width=900)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Figure 3. How the electrode changes reorganization

    Model water, $+3\to+2$, $a=3.31$ Å.
    (a) Sequential comparison: bulk linear response, bulk DSCFT, a no-image wall ($\kappa_{\rm im}=0$),
    and the metal ($\kappa_{\rm im}=-1$). The shaded gaps are successive comparisons, not additive mechanisms.
    (b) Local reorganization cost density $w_\lambda/v=f^{\mathrm{P|R}}-f^{\mathrm P}$. With a prescribed
    $\mathbf D$ it depends on position only through $|\mathbf D_{\mathrm R}|$, so one curve serves every geometry.
    (c) Energy-weighted distribution of $|\mathbf D_{\mathrm R}|$: contribution to $\lambda$ per decade of
    $|\mathbf D_{\mathrm R}|$. Each curve integrates over $\log_{10}|\mathbf D_{\mathrm R}|$ to its own $\lambda$.
    """)
    return


@app.function
def compute_figure3():
    water = [solvent(**WATER)]
    eps_inf, eps_s = bulk_permittivities(water, [1.0])
    ratio = 2 / 3  # q_P / q_R

    # (a) Sequential comparison versus d/a.
    d_over_a = np.linspace(1.1, 6.0, 50)
    lam = {
        name: np.array([reorganization(water, [1.0], 3, 2, distance=x * RADIUS, kappa=kappa)["total"]
                        for x in d_over_a])
        for name, kappa in (("wall", WALL), ("metal", METAL))
    }
    bulk = bulk_reorganization(water, [1.0], 3, 2)
    bulk_linear = bulk_linear_lambda(1, eps_inf, eps_s)

    # (b), (c) Local densities on a fine grid at d/a = 2.
    local = {}
    for name, kappa in (("wall", WALL), ("metal", METAL)):
        kw = dict(distance=2 * RADIUS, kappa=kappa, grid=FINE_GRID)
        state_pr = frozen(water, [1.0], 3, 2, **kw)
        state_p = equilibrium(water, [1.0], 2, **kw)
        density, contributions = local_reorganization(state_pr, state_p)
        local[name] = dict(D=displacement(state_pr), density=density, contributions=contributions,
                           lam=float(contributions.sum()))

    # The density is one function of |D_R|; read it off the metal-grid points.
    D, w = local["metal"]["D"].ravel(), local["metal"]["density"].ravel()
    ok = np.isfinite(w) & (D > 0)
    D_sorted, index = np.unique(D[ok], return_index=True)
    D_curve = np.geomspace(D_sorted[0], D_sorted[-1], 1000)
    density_curve = np.interp(np.log(D_curve), np.log(D_sorted), w[ok][index])
    linear_curve = linear_density(D_curve, ratio, eps_inf, eps_s)

    # Per-decade distributions. Wall and metal: histogram of node contributions.
    width = 0.02
    edges = np.arange(np.floor(np.log10(D_sorted[0])), np.log10(D_sorted[-1]) + width, width)
    centers = 0.5 * (edges[1:] + edges[:-1])
    per_decade = {}
    for name in ("wall", "metal"):
        values = local[name]
        keep = values["D"] > 0
        hist, _ = np.histogram(np.log10(values["D"][keep]), edges, weights=values["contributions"][keep])
        per_decade[name] = hist / width
    # Bulk: density times the volume per decade, dV/dlog10|D| = 2 pi ln(10) r^3.
    D_bulk_surface = 3 * D_UNIT / RADIUS**2
    D_bins = 10**centers
    r = np.sqrt(3 * D_UNIT / D_bins)
    bulk_density = np.interp(np.log(D_bins), np.log(D_curve), density_curve)
    per_decade["bulk"] = np.where(D_bins <= D_bulk_surface, bulk_density * 2 * np.pi * np.log(10) * r**3, 0.0)

    return dict(eps=(eps_inf, eps_s), d_over_a=d_over_a, lam=lam, bulk=bulk, bulk_linear=bulk_linear,
                D_curve=D_curve, density_curve=density_curve, linear_curve=linear_curve,
                log_D=centers, per_decade=per_decade,
                local_lam={k: v["lam"] for k, v in local.items()})


@app.function
def plot_figure3(data):
    fig, (ax_a, ax_b, ax_c) = three_panels(lefts=(0.5, 2.92, 5.24), width=1.66)
    green = CHARGE_COLORS[3]
    styles = {
        "bulk": dict(color=green, linestyle=(0, (1, 1.6)), linewidth=1.5),
        "wall": dict(color=green, linestyle=(0, (5, 1.5, 1, 1.5)), linewidth=1.3),
        "metal": dict(color=green, linestyle="-", linewidth=1.5),
    }

    # (a) Sequential comparison.
    x = data["d_over_a"]
    bulk_lin, bulk, wall, metal = data["bulk_linear"], data["bulk"], data["lam"]["wall"], data["lam"]["metal"]
    shade = dict(lw=0, zorder=0)
    ax_a.fill_between(x, bulk, bulk_lin, color="0.93", **shade)
    ax_a.fill_between(x, wall, bulk, color="#DDEFE8", **shade)
    ax_a.fill_between(x, metal, wall, color="#BFE3D5", **shade)
    ax_a.axhline(bulk_lin, label="linear, bulk", **LINEAR)
    ax_a.axhline(bulk, label="DSCFT, bulk", **styles["bulk"])
    ax_a.plot(x, wall, label=r"wall, $\kappa_{\mathrm{im}}=0$", **styles["wall"])
    ax_a.plot(x, metal, label=r"metal, $\kappa_{\mathrm{im}}=-1$", **styles["metal"])
    ax_a.axvline(2, color="0.45", lw=0.6, ls=(0, (1, 1.5)), zorder=1)
    label(ax_a, 2.08, 9.1, r"$d/a=2$", "0.35", va="bottom")
    # Name each shaded gap where it is widest.
    xg = 2.9
    wall_g, metal_g = np.interp(xg, x, wall), np.interp(xg, x, metal)
    gap = dict(fontsize=7, ha="center", style="italic")
    label(ax_a, xg, (bulk + bulk_lin) / 2, "saturation", "0.35", **gap)
    label(ax_a, xg, (bulk + wall_g) / 2, "exclusion", "0.35", **gap)
    label(ax_a, xg, (wall_g + metal_g) / 2, "image", "0.35", **gap)
    ax_a.legend(loc="lower right", handlelength=2.4, labelcolor=["black", green, green, green],
                borderaxespad=0.3, labelspacing=0.3)
    ax_a.set(xlim=(1.1, 6), ylim=(9, 29.5))
    ax_a.set_xlabel(r"$d/a$")
    ax_a.set_ylabel(r"$\lambda$ [kcal/mol]")

    # (b) Local cost density versus reactant displacement.
    D = data["D_curve"]
    ax_b.plot(D, data["density_curve"], color=green, lw=1.5, label="DSCFT")
    ax_b.plot(D, data["linear_curve"], label="linear response", **LINEAR)
    peak = np.max(data["density_curve"])
    ax_b.legend(loc="upper left", handlelength=2.4, labelcolor=[green, "black"], borderaxespad=0.4)
    ax_b.set_xscale("log")
    ax_b.set(xlim=(1e-4, 0.5), ylim=(0, 1.25 * peak))
    ax_b.set_xlabel(r"$|\mathbf{D}_{\mathrm{R}}|$ [C/m$^2$]")
    ax_b.set_ylabel(r"$w_\lambda/v$ [kcal mol$^{-1}$ Å$^{-3}$]")

    # (c) Contributions to lambda per decade of |D_R|.
    x = 10 ** data["log_D"]
    for name, text in (("bulk", "bulk"), ("wall", r"wall, $\kappa_{\mathrm{im}}=0$"),
                       ("metal", r"metal, $\kappa_{\mathrm{im}}=-1$")):
        ax_c.plot(x, data["per_decade"][name], label=text, **styles[name])
    ax_c.legend(loc="upper left", handlelength=2.4, labelcolor=green, borderaxespad=0.4)
    ax_c.set_xscale("log")
    ax_c.set(xlim=(1e-4, 0.5), ylim=(0, 25))
    ax_c.set_xlabel(r"$|\mathbf{D}_{\mathrm{R}}|$ [C/m$^2$]")
    ax_c.set_ylabel(r"$\mathrm{d}\lambda/\mathrm{d}\log_{10}|\mathbf{D}_{\mathrm{R}}|$ [kcal/mol]")

    for ax, letter in zip((ax_a, ax_b, ax_c), "abc"):
        panel_label(ax, letter)
    return fig


@app.cell
def _():
    figure3 = compute_figure3()
    return (figure3,)


@app.cell
def _(figure3, style):
    _fig = plot_figure3(figure3)
    _png = save_figure(_fig, "fig_results_electrode")
    plt.close(_fig)
    mo.image(src=str(_png), width=900)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Figure 4. Nonpolar mixtures: composition-only reorganization

    $\bar\mu_{\rm A}=\bar\mu_{\rm B}=0$, $v_{\rm A}=v_{\rm B}=70$ Å$^3$, $\alpha_{\rm B}=4$ Å$^3$;
    $+3\to+2$, $a=3.31$ Å, $d=5$ Å, metal.
    (a) $\lambda$ for five polarizability contrasts. (b) Cavity-surface A fraction in the R and P
    equilibria at $\alpha_{\rm A}/\alpha_{\rm B}=1.1$. (c) Signed components at the same contrast,
    with endpoint guides whose prefactors come from the pure-solvent fields alone.
    """)
    return


@app.function
def nonpolar_pair(ratio):
    """Solvents A and B with no permanent dipole, equal volumes, alpha_A/alpha_B = ratio."""
    return [solvent("A", 0.0, 70.0, 4.0 * ratio), solvent("B", 0.0, 70.0, 4.0)]


@app.function
def endpoint_prefactor(pair, pure, q_reactant=3, q_product=2):
    """Prefactor of lambda_m at a pure-solvent endpoint, from the pure fields alone.

    Near pure B (pure='B'): lambda_m -> C0 phi_A with h(u) = u e^u - e^u + 1.
    Near pure A (pure='A'): lambda_m -> C1 (1 - phi_A), h(u) = 1 - (1 + u) e^-u.
    Here u = beta (alpha_A - alpha_B) E^2 / 2 at the pure solvent's equilibrium
    field E, and C = (RT/v) * integral of [h(u_R) - h(u_P)] over the solvent.
    """
    fractions = [0.0, 1.0] if pure == "B" else [1.0, 0.0]
    h = (lambda u: u * np.exp(u) - np.exp(u) + 1) if pure == "B" else (lambda u: 1 - (1 + u) * np.exp(-u))
    beta = constants.calculate_beta(TEMPERATURE)
    delta_alpha = pair[0].polarizability_si - pair[1].polarizability_si
    states = [equilibrium(pair, fractions, q, grid=400) for q in (q_reactant, q_product)]
    u = [0.5 * beta * delta_alpha * (field_V_per_A(s) * 1e10) ** 2 for s in states]
    volume = grid_volumes(states[0])
    return float(np.sum((h(u[0]) - h(u[1])) * volume) / (KCAL_BETA * pair[0].molecular_volume_A3))


@app.function
def compute_figure4():
    ratios = (1.0, 1.05, 1.10, 1.15, 1.20)
    phi = np.r_[0.0, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, np.linspace(0.1, 1.0, 19)]
    lam = {}
    for ratio in mo.status.progress_bar(ratios, title="Fig. 4(a)"):
        pair = nonpolar_pair(ratio)
        if ratio == 1.10:
            # Keep the R and P states at this contrast for panels (b) and (c).
            parts, surface_R, surface_P = [], [], []
            for x in phi:
                p, state_pr, state_p = reorganization_states(pair, [x, 1 - x], 3, 2, grid=MIXTURE_GRID)
                parts.append(p)
                surface_R.append(cavity_surface_average(state_pr, "A"))
                surface_P.append(cavity_surface_average(state_p, "A"))
            lam[ratio] = np.array([p["total"] for p in parts])
            decomposition = {k: np.array([p[k] for p in parts]) for k in (*COMPONENTS, "total")}
        else:
            lam[ratio] = np.array(
                [reorganization(pair, [x, 1 - x], 3, 2, grid=MIXTURE_GRID)["total"] for x in phi]
            )
    pair = nonpolar_pair(1.10)
    guides = dict(C0=endpoint_prefactor(pair, "B"), C1=endpoint_prefactor(pair, "A"))
    return dict(ratios=ratios, phi=phi, lam=lam, surface_R=np.array(surface_R),
                surface_P=np.array(surface_P), decomposition=decomposition, guides=guides)


@app.function
def plot_figure4(data):
    fig, (ax_a, ax_b, ax_c) = three_panels(lefts=(0.52, 2.9, 5.24), width=1.68)
    phi = data["phi"]
    fine = np.linspace(0, 1, 401)

    def smooth(values):
        # Monotone cubic interpolation between computed compositions.
        from scipy.interpolate import PchipInterpolator
        return PchipInterpolator(phi, values)(fine)

    # (a) Total reorganization for five contrasts.
    ax_a.axhline(0, **BASELINE)
    for ratio, color in zip(data["ratios"], ["#B3B3B3", *CONTRAST_GREENS]):
        style = dict(color=color, ls=(0, (4, 2)), lw=1.2) if ratio == 1.0 else dict(color=color)
        ax_a.plot(fine, smooth(data["lam"][ratio]), **style)
    for ratio, color in zip(data["ratios"][1:], CONTRAST_GREENS):
        values = smooth(data["lam"][ratio])
        i = np.argmax(values)
        label(ax_a, fine[i] + 0.03, values[i] + 0.012, f"{ratio:.2f}", color, ha="left", va="bottom")
    label(ax_a, 0.03, -0.022, r"$1.00$, homogeneous linear", "0.5", ha="left", va="top")
    label(ax_a, 0.98, 0.665, r"$\alpha_{\mathrm{A}}/\alpha_{\mathrm{B}}$", "0.3", ha="right", va="top")
    ax_a.set(xlim=(0, 1), ylim=(-0.08, 0.7))
    ax_a.set_xlabel(r"$\varphi_{\mathrm{A}}^{\infty}$")
    ax_a.set_ylabel(r"$\lambda$ [kcal/mol]")

    # (b) Preferential solvation at the cavity surface.
    ax_b.plot([0, 1], [0, 1], color="0.6", lw=0.8, ls=(0, (1, 1.5)))
    ax_b.plot(fine, smooth(data["surface_R"]), color=CHARGE_COLORS[3])
    ax_b.plot(fine, smooth(data["surface_P"]), color=CHARGE_COLORS[2])
    label(ax_b, 0.2, 0.75, r"$+3$", CHARGE_COLORS[3])
    label(ax_b, 0.33, 0.6, r"$+2$", CHARGE_COLORS[2])
    label(ax_b, 0.6, 0.53, "bulk", "0.5", rotation=45, rotation_mode="anchor", va="bottom")
    ax_b.set(xlim=(0, 1), ylim=(0, 1), aspect="auto")
    ax_b.set_xlabel(r"$\varphi_{\mathrm{A}}^{\infty}$")
    ax_b.set_ylabel(r"$\langle\varphi_{\mathrm{A}}\rangle_{\mathrm{surface}}$")

    # (c) Signed contributions and endpoint guides.
    dec = data["decomposition"]
    ax_c.axhline(0, **BASELINE)
    for name in ("mixing", "polarization", "field"):
        ax_c.plot(fine, smooth(dec[name]), color=COMPONENT_COLORS[name], ls=COMPONENT_DASH,
                  lw=COMPONENT_WIDTH)
    ax_c.plot(fine, smooth(dec["total"]), color="black", lw=TOTAL_WIDTH)
    C0, C1 = data["guides"]["C0"], data["guides"]["C1"]
    near0 = np.linspace(0, 0.03, 30)
    near1 = np.linspace(0.6, 1, 50)
    mix = COMPONENT_COLORS["mixing"]
    guide = dict(color=mix, lw=0.9, ls=(0, (1, 1.2)))
    ax_c.plot(near0, C0 * near0, **guide)
    ax_c.plot(near1, C1 * np.log(1 / near1), **guide)
    label(ax_c, 0.015, 0.64, r"$\propto\varphi_{\mathrm{A}}^{\infty}$", mix)
    label(ax_c, 0.99, 0.62, r"$\propto\ln(1/\varphi_{\mathrm{A}}^{\infty})$", mix, ha="right")
    label(ax_c, 0.38, 0.6, COMPONENT_LABELS["mixing"], mix, va="bottom")
    label(ax_c, 0.62, 0.17, COMPONENT_LABELS["total"], "black", va="bottom")
    label(ax_c, 0.35, 0.025, COMPONENT_LABELS["polarization"], COMPONENT_COLORS["polarization"], va="top")
    label(ax_c, 0.2, -0.43, COMPONENT_LABELS["field"], COMPONENT_COLORS["field"], va="top", ha="center")
    label(ax_c, 0.97, -0.5, r"$\lambda_{\mathrm{t}}=\lambda_{\mathrm{or}}=0$", "0.35", ha="right")
    ax_c.set(xlim=(0, 1), ylim=(-0.56, 0.8))
    ax_c.set_xlabel(r"$\varphi_{\mathrm{A}}^{\infty}$")
    ax_c.set_ylabel(r"contribution [kcal/mol]")

    for ax, letter in zip((ax_a, ax_b, ax_c), "abc"):
        panel_label(ax, letter)
    return fig


@app.cell
def _():
    figure4 = compute_figure4()
    return (figure4,)


@app.cell
def _(figure4, style):
    _fig = plot_figure4(figure4)
    _png = save_figure(_fig, "fig_results_nonpolar")
    plt.close(_fig)
    mo.image(src=str(_png), width=900)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Figure 5. Water–methanol: preferential hydration and comparison with MD

    Fe$^{3+}$/Fe$^{2+}$ with $a=3.31$ Å, $d=5$ Å, metal. Methanol has $\bar\mu=1.70$ D,
    $v=67.3$ Å$^3$, and $\alpha=3.29$ Å$^3$.
    (a) $f(\varphi_w)=[\lambda(\varphi_w)-\lambda(0)]/[\lambda(1)-\lambda(0)]$ for the DSCFT symmetric
    directional mean, the homogeneous BLDC interpolation, and MD.
    (b) Cavity-surface water fraction around Fe$^{3+}$ and Fe$^{2+}$.
    (c) Signed components of $\lambda$ for Fe$^{3+}\to$Fe$^{2+}$.
    """)
    return


@app.function
def bldc_shape(phi_w):
    """Normalized homogeneous BLDC interpolation (Zhuang and Wang 2016, Eqs. 23-25).

    Clausius-Mossotti mixing for eps_inf and Onsager mixing for eps_s, with
    published (eps_inf, eps_s) = (1.78, 80.1) for water and (1.77, 33.0) for methanol.
    """
    phi_w = np.asarray(phi_w, dtype=float)
    eps_inf = np.array([1.77, 1.78])  # methanol, water
    eps_s = np.array([33.0, 80.1])
    cm = (1 - phi_w) * (eps_inf[0] - 1) / (eps_inf[0] + 2) + phi_w * (eps_inf[1] - 1) / (eps_inf[1] + 2)
    mix_inf = (1 + 2 * cm) / (1 - cm)
    onsager = (eps_s - 1) * (2 * eps_s + 1) / eps_s
    u = (1 - phi_w) * onsager[0] + phi_w * onsager[1]
    mix_s = (u + 1 + np.sqrt((u + 1) ** 2 + 8)) / 4
    pekar = 1 / mix_inf - 1 / mix_s
    ends = 1 / eps_inf - 1 / eps_s
    return (pekar - ends[0]) / (ends[1] - ends[0])


@app.function
def read_md():
    """MD reorganization energies and their normalized shape (see the file header)."""
    text = (DATA / "md_fe_water_methanol.csv").read_text().splitlines()
    rows = [line.split(",") for line in text if line and not line.startswith("#")]
    values = np.array(rows[1:], dtype=float)
    return {name: values[:, i] for i, name in enumerate(rows[0])}


@app.function
def compute_figure5():
    pair = [solvent(**WATER), solvent(**METHANOL)]
    phi = np.unique(np.r_[0.0, np.geomspace(1e-9, 1e-2, 29), np.linspace(0.02, 1.0, 50)])
    reduction, oxidation, surface3, surface2 = [], [], [], []
    for x in mo.status.progress_bar(phi, title="Fig. 5"):
        fractions = [x, 1 - x]
        red, state_32, state_2 = reorganization_states(pair, fractions, 3, 2, grid=MIXTURE_GRID)
        ox, _, _ = reorganization_states(pair, fractions, 2, 3, grid=MIXTURE_GRID)
        reduction.append(red)
        oxidation.append(ox["total"])
        surface3.append(cavity_surface_average(state_32, "water"))  # Fe3+ equilibrium
        surface2.append(cavity_surface_average(state_2, "water"))  # Fe2+ equilibrium
    reduction = {k: np.array([r[k] for r in reduction]) for k in (*COMPONENTS, "total")}
    symmetric = 0.5 * (reduction["total"] + np.array(oxidation))
    f_dscft = (symmetric - symmetric[0]) / (symmetric[-1] - symmetric[0])
    md = read_md()
    return dict(phi=phi, reduction=reduction, oxidation=np.array(oxidation), symmetric=symmetric,
                f_dscft=f_dscft, surface3=np.array(surface3), surface2=np.array(surface2), md=md)


@app.function
def broken_log_axes(fig, box, height, split=0.2, gap=0.06):
    """A narrow linear axis for phi_w = 0 beside a logarithmic axis, sharing y."""
    left, bottom, width, h = box
    ax0 = fig.add_axes([left / FIG_WIDTH, bottom / height, split / FIG_WIDTH, h / height])
    ax1 = fig.add_axes([(left + split + gap) / FIG_WIDTH, bottom / height,
                        (width - split - gap) / FIG_WIDTH, h / height], sharey=ax0)
    ax0.set_xlim(-1, 1)
    ax0.set_xticks([0])
    ax0.set_xticklabels(["0"])
    ax0.spines["right"].set_visible(False)
    ax0.tick_params(right=False, top=False, which="both")
    ax0.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax1.spines["left"].set_visible(False)
    ax1.tick_params(left=False, labelleft=False, which="both")
    ax1.set_xscale("log")
    # Diagonal break marks.
    mark = dict(color="black", lw=0.6, clip_on=False)
    for ax, x in ((ax0, 1), (ax1, 0)):
        for y in (0, 1):
            ax.plot([x - 0.04 * (0.4 if ax is ax1 else 1.6), x + 0.04 * (0.4 if ax is ax1 else 1.6)],
                    [y - 0.025, y + 0.025], transform=ax.transAxes, **mark)
    return ax0, ax1


@app.function
def plot_figure5(data):
    height = 2.25
    fig, (ax_a,) = new_figure(height, [(0.5, 0.42, 1.7, 1.62)])
    ax_b0, ax_b = broken_log_axes(fig, (2.9, 0.42, 1.68, 1.62), height)
    ax_c0, ax_c = broken_log_axes(fig, (5.24, 0.42, 1.68, 1.62), height)
    phi = data["phi"]
    log = phi > 0

    # (a) Normalized composition dependence.
    md = data["md"]
    grid = np.linspace(0, 1, 501)
    ax_a.plot(grid, bldc_shape(grid), **LINEAR)
    ax_a.plot(phi, data["f_dscft"], color=CHARGE_COLORS[3], lw=1.5)
    ax_a.errorbar(md["phi_w"], md["f"], yerr=md["f_se"], fmt="o", ms=3.2, mfc="white", mec="black",
                  mew=0.8, ecolor="black", elinewidth=0.7, capsize=1.5, zorder=5)
    label(ax_a, 0.1, 1.04, "DSCFT", CHARGE_COLORS[3], va="bottom")
    label(ax_a, 0.085, 0.69, "MD", "black", va="center")
    label(ax_a, 0.5, 0.6, "BLDC", "black", va="center")
    ax_a.set(xlim=(0, 1), ylim=(0, 1.13))
    ax_a.set_xlabel(r"$\varphi_w$")
    ax_a.set_ylabel(r"$f(\varphi_w)$")

    log_ticks = dict(xticks=[1e-7, 1e-4, 1e-1], xlim=(1e-9, 1))

    # (b) Preferential hydration at the cavity surface (pure methanol at left).
    ax_b0.plot([0], [data["surface3"][0]], "o", ms=3, color=CHARGE_COLORS[3], zorder=4, clip_on=False)
    ax_b0.plot([0], [data["surface2"][0]], "s", ms=2.6, color=CHARGE_COLORS[2], zorder=5, clip_on=False)
    ax_b.plot(phi[log], phi[log], color="0.6", lw=0.8, ls=(0, (1, 1.5)))
    ax_b.plot(phi[log], data["surface3"][log], color=CHARGE_COLORS[3])
    ax_b.plot(phi[log], data["surface2"][log], color=CHARGE_COLORS[2])
    label(ax_b, 2e-8, 0.42, r"Fe$^{3+}$", CHARGE_COLORS[3], ha="right")
    label(ax_b, 3e-5, 0.42, r"Fe$^{2+}$", CHARGE_COLORS[2], ha="left")
    label(ax_b, 0.06, 0.12, "bulk", "0.5", ha="right")
    ax_b.set(ylim=(-0.02, 1.02), **log_ticks)
    ax_b0.set_ylabel(r"$\langle\varphi_w\rangle_{\mathrm{surface}}$")
    ax_b.set_xlabel(r"$\varphi_w$", labelpad=2.5)

    # (c) Signed contributions, Fe3+ -> Fe2+.
    red = data["reduction"]
    for ax in (ax_c0, ax_c):
        ax.axhline(0, **BASELINE)
    for name in COMPONENTS:
        kw = dict(color=COMPONENT_COLORS[name], ls=COMPONENT_DASH, lw=COMPONENT_WIDTH)
        ax_c.plot(phi[log], red[name][log], **kw)
        ax_c0.plot([0], [red[name][0]], "o", ms=2.8, color=COMPONENT_COLORS[name], zorder=4)
    ax_c.plot(phi[log], red["total"][log], color="black", lw=TOTAL_WIDTH)
    ax_c0.plot([0], [red["total"][0]], "o", ms=3.2, color="black", zorder=5)
    # Positive components labeled above their curves, negative ones below.
    positions = {"orientational": (2e-9, 10.6, "bottom"), "total": (2e-9, 6.0, "bottom"),
                 "mixing": (3e-5, 3.0, "center"), "translation": (4e-3, -0.9, "bottom"),
                 "polarization": (1.5e-6, -3.15, "center"), "field": (3e-4, -7.5, "top")}
    for name, (x, y, va) in positions.items():
        label(ax_c, x, y, COMPONENT_LABELS[name], COMPONENT_COLORS[name], va=va)
    ax_c.set(ylim=(-8.7, 14.5), **log_ticks)
    ax_c0.set_ylabel("contribution [kcal/mol]")
    ax_c.set_xlabel(r"$\varphi_w$", labelpad=2.5)

    panel_label(ax_a, "a")
    panel_label(ax_b0, "b", x=-1.98)
    panel_label(ax_c0, "c", x=-1.98)
    return fig


@app.cell
def _():
    figure5 = compute_figure5()
    return (figure5,)


@app.cell
def _(figure5, style):
    _fig = plot_figure5(figure5)
    _png = save_figure(_fig, "fig_results_water_methanol")
    plt.close(_fig)
    mo.image(src=str(_png), width=900)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Checks and numbers quoted in the text
    """)
    return


@app.cell
def _(figure1, figure2, figure3, figure4, figure5):
    water = [solvent(**WATER)]

    # Assembling lambda from the two solver states reproduces the packaged driver.
    pair = [solvent(**WATER), solvent(**METHANOL)]
    direct = reorganization(pair, [0.3, 0.7], 3, 2, grid=MIXTURE_GRID)["total"]
    assembled = reorganization_states(pair, [0.3, 0.7], 3, 2, grid=MIXTURE_GRID)[0]["total"]
    # Grid convergence near contact (a = 4.8 A at d = 5 A) and for a mixture.
    contact = [reorganization(water, [1.0], 4, 3, radius=4.8, grid=n)["total"] for n in (GRID, 400)]
    mixture = [reorganization(pair, [1e-4, 1 - 1e-4], 3, 2, grid=n)["total"] for n in (MIXTURE_GRID, 300)]
    # Histograms and the bulk distribution integrate to their lambdas.
    width = figure3["log_D"][1] - figure3["log_D"][0]
    sums = {k: float(np.sum(v) * width) for k, v in figure3["per_decade"].items()}
    i2 = np.argmin(np.abs(figure3["d_over_a"] - 2))
    # Endpoint guides against the computed mixing curve.
    dec, phi = figure4["decomposition"], figure4["phi"]
    g = figure4["guides"]
    rows = {
        "model water (eps_inf, eps_s)": "%.3f, %.2f" % bulk_permittivities(water, [1.0]),
        "two-state lambda minus driver lambda [kcal/mol]": f"{assembled - direct:.1e}",
        "contact case, grid 200 vs 400 [kcal/mol]": f"{contact[0]:.4f} vs {contact[1]:.4f}",
        "water/methanol 1e-4, grid 160 vs 300 [kcal/mol]": f"{mixture[0]:.4f} vs {mixture[1]:.4f}",
        "bulk linear, bulk DSCFT [kcal/mol]": f"{figure3['bulk_linear']:.2f}, {figure3['bulk']:.2f}",
        "wall, metal at d/a = 2 (fine grid) [kcal/mol]": f"{figure3['local_lam']['wall']:.3f}, {figure3['local_lam']['metal']:.3f}",
        "wall, metal at d/a = 2 (sweep grid) [kcal/mol]": f"{figure3['lam']['wall'][i2]:.3f}, {figure3['lam']['metal'][i2]:.3f} (d/a = {figure3['d_over_a'][i2]:.2f})",
        "per-decade integrals: bulk, wall, metal [kcal/mol]": f"{sums['bulk']:.3f}, {sums['wall']:.3f}, {sums['metal']:.3f}",
        "C0, C1 [kcal/mol]": f"{g['C0']:.4f}, {g['C1']:.4f}",
        "lambda_m/(C0 phi) at phi = 0.0025": f"{dec['mixing'][1] / (g['C0'] * phi[1]):.4f}",
        "lambda_m/(C1 ln(1/phi)) at phi = 0.95": f"{np.interp(0.95, phi, dec['mixing']) / (g['C1'] * np.log(1 / 0.95)):.4f}",
        "Fig. 4 peak lambda_m, phi at peak": f"{dec['mixing'].max():.3f}, {phi[np.argmax(dec['mixing'])]:.3f}",
        "Fe lambda red (MeOH, water) [kcal/mol]": f"{figure5['reduction']['total'][0]:.2f}, {figure5['reduction']['total'][-1]:.2f}",
        "Fe lambda symmetric (MeOH, water) [kcal/mol]": f"{figure5['symmetric'][0]:.2f}, {figure5['symmetric'][-1]:.2f}",
        "f at phi_w = 0.05: DSCFT, BLDC, MD": f"{np.interp(0.05, figure5['phi'], figure5['f_dscft']):.3f}, {bldc_shape(0.05):.3f}, {figure5['md']['f'][1]:.3f}",
        "capacity liquids (mu [D], v [A^3], alpha [A^3])": "; ".join("%.2f, %.1f, %.2f" % p for p in figure2["parameters"]),
    }
    mo.md("\n".join(["| quantity | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows.items()]))
    return


if __name__ == "__main__":
    app.run()
