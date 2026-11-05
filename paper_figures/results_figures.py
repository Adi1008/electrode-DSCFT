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
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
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
    FINE_GRID = 1000  # local reorganization maps and densities in Fig. 3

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
        "total": "total",
        "translation": r"$\lambda_{\mathrm{t}}$",
        "mixing": r"$\lambda_{\mathrm{m}}$",
        "orientational": r"$\lambda_{\mathrm{or}}$",
        "polarization": r"$\lambda_{\mathrm{p}}$",
        "field": r"$\lambda_{\mathrm{field}}$",
    }
    # Ordered parameter families: one hue each, darker for larger values.
    CAPACITY_BLUES = ["#6BB6DE", "#3A95CB", "#1B74B0", "#0D548E", "#08306B"]
    CONTRAST_GREENS = ["#8FD1B4", "#4FB28B", "#1E8761", "#0A573B"]
    # Local reorganization maps: white through orange to brown.
    W_LAMBDA_CMAP = LinearSegmentedColormap.from_list(
        "w_lambda",
        [(0.0, "#FFFFFF"), (0.3, "#FBE3CC"), (0.6, "#F0A05A"), (0.82, "#C8560E"), (1.0, "#3B1600")],
    )
    IMAGE_TINT = "#F8DCC4"  # light orange, the image gap in Fig. 3(a), as in the maps
    W_CONTOUR = 0.01  # k_BT per molecule; the contour of strongly contributing solvent in Fig. 3
    ELECTRODE_GRAY = "0.45"
    ELECTRODE_WIDTH = 0.6  # drawn thickness of the electrode in maps, in units of a
    LINEAR = dict(color="black", linestyle=(0, (5, 3)), linewidth=1.2)
    BASELINE = dict(color="0.82", linewidth=0.6, zorder=0)
    TOTAL_WIDTH = 1.9
    COMPONENT_WIDTH = 1.3
    COMPONENT_DASH = (0, (4.5, 2.2))
    LABEL_SIZE = 7.5
    LABEL_GAP = 3.0  # points between a direct label and the curve it names
    FIG_WIDTH = 7.0  # inches, REVTeX two-column text width
    FIG_HEIGHT = 2.42  # inches, every one-row figure
    PANEL_BOTTOM, PANEL_HEIGHT = 0.45, 1.75  # inches


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Results figures for the electrode-DSCFT manuscript

    This notebook regenerates the five consolidated Results figures from the
    `electrode_DSCFT` package. Figures 1 to 5 here are, in order, the manuscript figures
    labeled `fig:res_ion`, `fig:res_capacity`, `fig:res_electrode`, `fig:res_nonpolar`, and
    `fig:res_water_methanol`. Every reorganization energy, local field,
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
def three_panels(width=1.7, gap=0.66, left=0.52):
    """Figure with three equal panels in a row, separated by equal gaps (inches)."""
    lefts = [left + i * (width + gap) for i in range(3)]
    return new_figure(FIG_HEIGHT, [(x, PANEL_BOTTOM, width, PANEL_HEIGHT) for x in lefts])


@app.function
def panel_label(ax, letter, inset=0.46):
    """Panel label (a), (b), ... placed `inset` inches left of the axis, above its top."""
    box = ax.get_position()
    x = -inset / (box.width * FIG_WIDTH)
    ax.text(x, 1.0 + 0.05 / (box.height * FIG_HEIGHT), f"({letter})", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=9)


@app.function
def label(ax, x, y, text, color="black", **kwargs):
    """Free-standing text in data coordinates (headers, notes)."""
    kwargs.setdefault("ha", "left")
    kwargs.setdefault("va", "center")
    kwargs.setdefault("fontsize", LABEL_SIZE)
    return ax.text(x, y, text, color=color, **kwargs)


@app.function
def curve_label(ax, x, y, text, color="black", side="above", gap=LABEL_GAP, **kwargs):
    """Name a curve: anchor at its point (x, y) and offset the text by `gap` points.

    The offset is in points, not data units, so every label sits the same
    distance from its curve whatever the axis scale. `side` says where the
    text goes relative to the point: above, below, left, right, or a
    corner such as 'above left'.
    """
    vertical = {"above": (1, "bottom"), "below": (-1, "top")}
    horizontal = {"left": (-1, "right"), "right": (1, "left")}
    words = side.split()
    sy, va = next((vertical[w] for w in words if w in vertical), (0, "center"))
    sx, ha = next((horizontal[w] for w in words if w in horizontal), (0, "center"))
    scale = gap / np.hypot(sx, sy) if (sx or sy) else 0.0
    kwargs.setdefault("ha", ha)
    kwargs.setdefault("va", va)
    kwargs.setdefault("fontsize", LABEL_SIZE)
    return ax.annotate(text, (x, y), xytext=(sx * scale, sy * scale), textcoords="offset points",
                       color=color, annotation_clip=False, **kwargs)


@app.function
def on_curve(x, xs, ys):
    """The point of the curve (xs, ys) at abscissa x."""
    return x, float(np.interp(x, xs, ys))


@app.function
def electrode(ax, name, ylim):
    """Draw the electrode (z < 0) in a map, labeled vertically; maps use units of a.

    Every map shows the same thickness, ELECTRODE_WIDTH, so the panels match.
    """
    ax.add_patch(Rectangle((-10, -100), 10, 200, color=ELECTRODE_GRAY, lw=0, zorder=2))
    y = ylim[0] + 0.22 * (ylim[1] - ylim[0])
    ax.text(-ELECTRODE_WIDTH / 2, y, name, ha="center", va="center", fontsize=7, color="white",
            rotation=90, zorder=4)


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

    (a) $\varepsilon_{\mathrm r}/\varepsilon_{\mathrm s}$, where
    $\varepsilon_{\mathrm r}=|\mathbf D|/(\varepsilon_0|\mathbf E|)$ is the constitutive ratio (not the
    differential response), around a $+3$ ion with $a=3.31$ Å at $d=5$ Å from a metal (left).
    The color scale starts at $\varepsilon_\infty/\varepsilon_{\mathrm s}$, the value once the dipoles are fully aligned.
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
    h, b = PANEL_HEIGHT, PANEL_BOTTOM
    fig, (ax_a, ax_b, ax_c) = new_figure(
        FIG_HEIGHT, [(0.42, b, h, h), (3.0, b, 1.62, h), (5.28, b, 1.62, h)]
    )
    cax = fig.add_axes([(0.42 + h + 0.06) / FIG_WIDTH, b / FIG_HEIGHT, 0.07 / FIG_WIDTH, h / FIG_HEIGHT])
    eps_inf, eps_s = data["eps"]

    # (a) Response map in units of a, electrode on the left, mirrored about the
    # ion axis (the problem is axisymmetric).
    m = data["map"]
    z, x, d = m["z"] / RADIUS, m["x"] / RADIUS, DISTANCE / RADIUS
    norm = Normalize(vmin=eps_inf / eps_s, vmax=1.0)
    for sign in (1, -1):
        mesh = ax_a.pcolormesh(z, sign * x, m["eps_r"] / eps_s, shading="gouraud",
                               cmap="viridis", norm=norm, rasterized=True)
    electrode(ax_a, "metal", ylim=(-2.95, 2.95))
    ax_a.add_patch(Circle((d, 0), 1, facecolor="white", edgecolor="black", lw=0.6, zorder=3))
    ax_a.text(d, 0, r"$+3$", ha="center", va="center", fontsize=8, zorder=4)
    ray_end = d + 1 + 8 / RADIUS  # the 8 Angstrom ray of panel (b)
    ax_a.annotate("", xy=(ray_end, 0), xytext=(d + 1, 0),
                  arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9, shrinkA=0, shrinkB=0,
                                  linestyle=(0, (3, 2)), mutation_scale=7))
    curve_label(ax_a, ray_end - 0.1, 0.0, "(b)", side="above", fontsize=7, gap=4)
    ax_a.set(xlim=(-ELECTRODE_WIDTH, 5.3), ylim=(-2.95, 2.95), aspect="equal")
    ax_a.set_xlabel(r"$z/a$")
    ax_a.set_ylabel(r"$x/a$")
    ax_a.set_xticks([0, 1, 2, 3, 4, 5])
    ax_a.set_yticks([-2, -1, 0, 1, 2])
    bar = fig.colorbar(mesh, cax=cax)
    bar.set_ticks([0.25, 0.5, 0.75, 1.0])
    bar.set_ticklabels(["0.25", "0.5", "0.75", "1"])
    bar.ax.tick_params(direction="out", length=2, width=0.5, labelsize=7, right=True)
    bar.outline.set_linewidth(0.5)
    bar.ax.set_title(r"$\varepsilon_{\mathrm{r}}/\varepsilon_{\mathrm{s}}$", fontsize=8, pad=4, loc="left")

    # (b) Alignment along the outward ray, labels in one row at <cos theta> = 0.3.
    ax_b.axhline(0, color="0.55", lw=0.7)
    ax_b.axhline(1, color="0.55", lw=0.7, ls=(0, (2, 2)))
    curve_label(ax_b, 7.6, 1.0, "perfect alignment", "0.4", side="below", ha="right")
    curve_label(ax_b, 0.25, 0.0, r"neutral, $q=0$", "0.4", side="below", ha="left")
    row = 0.3
    for q, (r, align) in data["rays"].items():
        keep = r <= 8.2
        ax_b.plot(r[keep], align[keep], color=CHARGE_COLORS[q])
        x_row = r[np.argmax(align < row)]  # where this curve crosses the label row
        label(ax_b, x_row, row, rf"$+{q}$", CHARGE_COLORS[q], ha="center",
              bbox=dict(facecolor="white", edgecolor="none", pad=0.25))
    ax_b.set(xlim=(0, 8), ylim=(-0.16, 1.06))
    ax_b.set_xlabel(r"$r-a$ (Å)")
    ax_b.set_ylabel(r"$\langle\cos\theta\rangle$")

    # (c) Reorganization versus radius.
    radii = data["radii"]
    ax_c.plot(radii, data["linear"], **LINEAR)
    for q, values in data["lam"].items():
        ax_c.plot(radii, values, color=CHARGE_COLORS[q])
        text = rf"$+{q}\to{q - 1:+d}$".replace("+0", "0")
        # All four labels start at a = 1.16 A. The +1 -> 0 label goes below its
        # falling curve (the linear curve is above it), placed by the curve's height
        # at a = 2 A, just past the label's right end, so the whole label clears the
        # curve; +4 -> +3 goes below its curve, clear of +3 -> +2.
        x_anchor = 2.0 if q == 1 else 1.16
        side = "below" if q in (1, 4) else "above"
        curve_label(ax_c, 1.16, np.interp(x_anchor, radii, values), text, CHARGE_COLORS[q],
                    side=side, ha="left")
    curve_label(ax_c, *on_curve(2.2, radii, data["linear"]), "linear response", side="above right")
    ax_c.set(xlim=(1, 4.8), ylim=(0, 48))
    ax_c.set_xlabel(r"$a$ (Å)")
    ax_c.set_ylabel(r"$\lambda$ (kcal/mol)")

    for ax, letter in zip((ax_a, ax_b, ax_c), "abc"):
        panel_label(ax, letter, inset=0.42 if letter == "a" else 0.46)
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

    Five model liquids share $\varepsilon_\infty=1.8$ and $\varepsilon_{\mathrm s}=8$ but differ in the
    dipole density $\bar\mu/v$, which is the saturated orientational polarization. The values double
    from $0.10$ to $1.60$ C/m$^2$ ($0.03$ to $0.48$ D Å$^{-3}$). Real solvents lie near the low end
    (gas-phase dipole over molar volume: methanol $0.084$, DMSO $0.11$, acetonitrile $0.15$,
    model water $0.21$ C/m$^2$); the larger
    values are fictitious liquids that approach the linear limit.
    (a) Pure-solvent constitutive law $P_{\mathrm{or}}=(\bar\mu/v)\,L(\beta\bar\mu E)$, on log axes.
    (b) $\lambda$ versus $d/a$ for $+3\to+2$, $a=3.31$ Å, metal.
    One legend serves both panels. Linear response is the limit $\bar\mu/v\to\infty$ at fixed
    permittivities: the dipoles become smaller and more numerous, so aligning them takes an ever
    stronger field.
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
    capacities = (0.03, 0.06, 0.12, 0.24, 0.48)  # doubling, D/Angstrom^3
    liquids = [capacity_solvent(c) for c in capacities]
    eps_inf, eps_s = 1.8, 8.0

    # (a) Saturating constitutive law and its infinite-capacity linear limit.
    E = np.geomspace(1e-3, 10, 600)  # V/Angstrom
    beta = constants.calculate_beta(TEMPERATURE)
    polarization = [
        c * DEBYE_PER_A3 * langevin(beta * s.dipole_moment_si * E * 1e10)
        for c, s in zip(capacities, liquids)
    ]
    linear_polarization = EPS0 * (eps_s - eps_inf) * E * 1e10  # C/m^2

    # (b) Reorganization versus electrode distance.
    d_over_a = np.linspace(1.1, 9.0, 80)
    distances = d_over_a * RADIUS
    lam = [
        np.array([reorganization([s], [1.0], 3, 2, distance=d)["total"] for d in distances])
        for s in mo.status.progress_bar(liquids, title="Fig. 2(b)")
    ]
    linear = np.array(
        [physics.linear_response_lambda(1, RADIUS, d, METAL, eps_inf, eps_s) for d in distances]
    )
    parameters = [(s.dipole_moment_D, s.molecular_volume_A3, s.polarizability_A3) for s in liquids]
    return dict(capacities=capacities, parameters=parameters, E=E, P=polarization,
                P_linear=linear_polarization, d_over_a=d_over_a, lam=lam, linear=linear)


@app.function
def plot_figure2(data):
    b, h = PANEL_BOTTOM, PANEL_HEIGHT
    fig, (ax_a, ax_b) = new_figure(FIG_HEIGHT, [(0.55, b, 2.7, h), (4.05, b, 2.85, h)])
    caps = data["capacities"]

    # (a) On log axes the linear limit is a straight line, each liquid leaves it
    # near beta*mu*E ~ 1, and the doubling capacities are evenly spaced plateaus.
    # The linear limit is drawn on top so the converging liquids do not hide it.
    linear_line = ax_a.plot(data["E"], data["P_linear"], zorder=3, **LINEAR)[0]
    lines = [ax_a.plot(data["E"], P, color=color)[0] for color, P in zip(CAPACITY_BLUES, data["P"])]
    # One legend for both panels (the colors are the same liquids), ordered as the curves.
    ax_a.legend(
        [linear_line, *lines[::-1]],
        [r"$\infty$ (linear)", *[f"{c * DEBYE_PER_A3:.2f}" for c in caps[::-1]]],
        title=r"$\bar\mu/v$ (C/m$^2$)", loc="upper left", alignment="left", handlelength=2.2,
        borderaxespad=0.6, labelspacing=0.25, title_fontsize=7.5,
    )
    ax_a.set(xscale="log", yscale="log", xlim=(1e-3, 10), ylim=(1e-4 * DEBYE_PER_A3, 3 * DEBYE_PER_A3))
    ax_a.set_xlabel(r"$E$ (V/Å)")
    ax_a.set_ylabel(r"$P_{\mathrm{or}}$ (C/m$^2$)")

    x = data["d_over_a"]
    ax_b.plot(x, data["linear"], zorder=3, **LINEAR)
    for color, lam in zip(CAPACITY_BLUES, data["lam"]):
        ax_b.plot(x, lam, color=color)
    ax_b.set(xlim=(1, 9), ylim=(3, 22), yticks=[5, 10, 15, 20])
    ax_b.set_xlabel(r"$d/a$")
    ax_b.set_ylabel(r"$\lambda$ (kcal/mol)")

    panel_label(ax_a, "a", inset=0.52)
    panel_label(ax_b, "b", inset=0.52)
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
    (b), (c) Local reorganization free energy per solvent molecule,
    $w_\lambda=v\,[f^{\mathrm{P|R}}-f^{\mathrm P}]$, at $d=2a$ next to the wall and the metal, with field
    lines of the transferred charge (and its image). Inside the dashed contour each molecule
    contributes more than $0.01\,k_{\mathrm B}T$; the image pulls this region in and removes most of the
    weak tail beyond it. The checks cell also splits $\lambda$ at the $|\mathbf D_{\mathrm R}|$ where the
    local response falls 10% below linear response (with a prescribed $\mathbf D$, $w_\lambda$ depends on
    position only through $|\mathbf D_{\mathrm R}|$).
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

    # (b), (c) Local reorganization on a fine grid at d/a = 2.
    local = {}
    for name, kappa in (("wall", WALL), ("metal", METAL)):
        kw = dict(distance=2 * RADIUS, kappa=kappa, grid=FINE_GRID)
        state_pr = frozen(water, [1.0], 3, 2, **kw)
        state_p = equilibrium(water, [1.0], 2, **kw)
        density, contributions = local_reorganization(state_pr, state_p)
        local[name] = dict(z=state_pr.grid["z"], x=state_pr.grid["x"], D=displacement(state_pr),
                           density=density, contributions=contributions, lam=float(contributions.sum()))

    # The density is one function of |D_R|; read it off the metal-grid points.
    D, w = local["metal"]["D"].ravel(), local["metal"]["density"].ravel()
    ok = np.isfinite(w) & (D > 0)
    D_sorted, index = np.unique(D[ok], return_index=True)
    D_curve = np.geomspace(D_sorted[0], D_sorted[-1], 1000)
    density_curve = np.interp(np.log(D_curve), np.log(D_sorted), w[ok][index])
    linear_curve = linear_density(D_curve, ratio, eps_inf, eps_s)

    # Onset of nonlinearity: the |D_R| above which the local density is more
    # than 10% below linear response. In bulk this is a sphere of radius r_onset.
    D_onset = float(D_curve[np.argmax(density_curve < 0.9 * linear_curve)])
    r_onset = float(np.sqrt(3 * D_UNIT / D_onset))  # Angstrom, +3 ion

    # Split each lambda into the solvent inside (|D_R| > D_onset) and outside the contour.
    split = {}
    for name in ("wall", "metal"):
        v = local[name]
        inside = float(v["contributions"][v["D"] > D_onset].sum())
        split[name] = (inside, v["lam"] - inside)
    # Bulk: integrate the density over the shell where |D_R| > D, dV = 2 pi r^3 dln|D_R|.
    def bulk_inside(D_min):
        D_shell = np.geomspace(D_min, 3 * D_UNIT / RADIUS**2, 2000)
        r_shell = np.sqrt(3 * D_UNIT / D_shell)
        w_shell = np.interp(np.log(D_shell), np.log(D_curve), density_curve)
        return float(trapezoid(w_shell * 2 * np.pi * r_shell**3, np.log(D_shell)))

    split["bulk"] = (bulk_inside(D_onset), bulk - bulk_inside(D_onset))

    # w_lambda per molecule in k_BT. Split lambda at the contour w_lambda = W_CONTOUR,
    # drawn in the maps, and record how far that contour reaches.
    v_water = water[0].molecular_volume_A3
    w_curve = density_curve * v_water * KCAL_BETA
    D_contour = float(D_curve[np.argmax(w_curve > W_CONTOUR)])
    contour = {"bulk": (bulk_inside(D_contour), bulk - bulk_inside(D_contour),
                        float(np.sqrt(3 * D_UNIT / D_contour)) / RADIUS)}
    maps = {}
    for name, values in local.items():
        w_kT = values["density"] * v_water * KCAL_BETA
        w_kT[-1] = w_kT[-2]  # the outward axis row, where the volume element vanishes
        strong = w_kT > W_CONTOUR
        inside = float(values["contributions"][strong].sum())
        reach = float(values["x"][strong].max()) / RADIUS  # sideways extent, units of a
        contour[name] = (inside, values["lam"] - inside, reach)
        # Every other node is plenty for plotting.
        maps[name] = {k: values[k][::2, ::2] for k in ("z", "x")}
        maps[name]["w_kT"] = w_kT[::2, ::2]

    return dict(eps=(eps_inf, eps_s), d_over_a=d_over_a, lam=lam, bulk=bulk, bulk_linear=bulk_linear,
                D_curve=D_curve, density_curve=density_curve, linear_curve=linear_curve,
                D_onset=D_onset, r_onset=r_onset, split=split, contour=contour, maps=maps,
                v=v_water, local_lam={k: v["lam"] for k, v in local.items()})


@app.function
def field_lines(ax, d, kappa, extent, color="0.3", linewidth=0.35, angles=range(15, 180, 15)):
    """Field lines of a charge at z = d and its image kappa*q at z = -d (units of a).

    In the meridian plane, the field lines of charges on the z axis are
    contours of the flux function cos(theta_1) + kappa cos(theta_2), where
    theta_i is measured from the +z axis at charge i. The line that leaves the
    charge at angle theta_0 has the level cos(theta_0) + kappa. The axis
    itself is drawn as a straight line.
    """
    z0, z1, x0, x1 = extent
    Z, X = np.meshgrid(np.linspace(z0, z1, 800), np.linspace(x0, x1, 800))
    with np.errstate(divide="ignore", invalid="ignore"):
        psi = (Z - d) / np.hypot(Z - d, X) + kappa * (Z + d) / np.hypot(Z + d, X)
    levels = np.sort(np.cos(np.deg2rad(list(angles))) + kappa)
    ax.contour(Z, X, psi, levels=levels, colors=color, linewidths=linewidth, linestyles="solid")
    for segment in ([z0, d - 1], [d + 1, z1]):
        ax.plot(segment, [0, 0], color=color, linewidth=linewidth)


@app.function
def plot_reorganization_map(ax, m, kappa, norm, extent):
    """One panel of Fig. 3: w_lambda map, field lines, and the W_CONTOUR contour."""
    d = 2.0  # ion center at d = 2a
    z, x = m["z"] / RADIUS, m["x"] / RADIUS
    for sign in (1, -1):
        mesh = ax.pcolormesh(z, sign * x, m["w_kT"], shading="gouraud", cmap=W_LAMBDA_CMAP,
                             norm=norm, rasterized=True)
        ax.contour(z, sign * x, m["w_kT"], levels=[W_CONTOUR], colors="black", linewidths=0.9,
                   linestyles=[(0, (3, 2))])
    field_lines(ax, d, kappa, (0, extent[1], extent[2], extent[3]))
    electrode(ax, "metal" if kappa else "wall", extent[2:])
    ax.add_patch(Circle((d, 0), 1, facecolor="white", edgecolor="black", lw=0.6, zorder=3))
    ax.text(d, 0, r"$\Delta q$", ha="center", va="center", fontsize=8, zorder=4)
    ax.text(0.95, 0.96, rf"$\kappa_{{\mathrm{{im}}}}={kappa:g}$", transform=ax.transAxes, ha="right",
            va="top", fontsize=7.5, zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2))
    ax.set(xlim=extent[:2], ylim=extent[2:], aspect="equal")
    ax.set_xticks([0, 2, 4, 6])
    ax.set_yticks([-4, -2, 0, 2, 4])
    ax.set_xlabel(r"$z/a$")
    ax.set_ylabel(r"$x/a$")
    return mesh


@app.function
def plot_figure3(data):
    # Maps keep a = 1 aspect; equal gaps between all three panels.
    extent = (-ELECTRODE_WIDTH, 7.0, -4.6, 4.6)
    h, b, gap = PANEL_HEIGHT, PANEL_BOTTOM, 0.62
    w_map = h * (extent[1] - extent[0]) / (extent[3] - extent[2])
    left_b = 0.52 + 1.7 + gap
    left_c = left_b + w_map + gap
    fig, (ax_a, ax_b, ax_c) = new_figure(
        FIG_HEIGHT, [(0.52, b, 1.7, h), (left_b, b, w_map, h), (left_c, b, w_map, h)]
    )
    cax = fig.add_axes([(left_c + w_map + 0.08) / FIG_WIDTH, b / FIG_HEIGHT, 0.07 / FIG_WIDTH,
                        h / FIG_HEIGHT])
    styles = {
        "bulk": dict(color="black", linestyle=(0, (1, 1.6)), linewidth=1.5),
        "wall": dict(color="black", linestyle=(0, (5, 1.5, 1, 1.5)), linewidth=1.3),
        "metal": dict(color="black", linestyle="-", linewidth=1.5),
    }

    # (a) Sequential comparison. Gray gaps for saturation and the wall; the
    # image gap is tinted like the maps, which show where it comes from.
    x = data["d_over_a"]
    bulk_lin, bulk, wall, metal = data["bulk_linear"], data["bulk"], data["lam"]["wall"], data["lam"]["metal"]
    shade = dict(lw=0, zorder=0)
    ax_a.fill_between(x, bulk, bulk_lin, color="0.93", **shade)
    ax_a.fill_between(x, wall, bulk, color="0.85", **shade)
    ax_a.fill_between(x, metal, wall, color=IMAGE_TINT, **shade)
    ax_a.axhline(bulk_lin, label="linear, bulk", **LINEAR)
    ax_a.axhline(bulk, label="DSCFT, bulk", **styles["bulk"])
    ax_a.plot(x, wall, label=r"wall, $\kappa_{\mathrm{im}}=0$", **styles["wall"])
    ax_a.plot(x, metal, label=r"metal, $\kappa_{\mathrm{im}}=-1$", **styles["metal"])
    ax_a.axvline(2, color="0.45", lw=0.6, ls=(0, (1, 1.5)), zorder=1)
    curve_label(ax_a, 2, 5.6, r"$d/a=2$", "0.35", side="left", va="bottom", rotation=90, fontsize=7)
    ax_a.legend(loc="lower right", handlelength=2.4, borderaxespad=0.6, labelspacing=0.4,
                handletextpad=0.6)
    ax_a.set(xlim=(1.1, 6), ylim=(5, 29.5))
    ax_a.set_xlabel(r"$d/a$")
    ax_a.set_ylabel(r"$\lambda$ (kcal/mol)")
    # Name each gap just right of d/a = 2, along its midline: the wall and image
    # gaps narrow and rise, so their labels follow them (angle in display space).
    flat = np.ones_like(x)
    for text, upper, lower in (("saturation", bulk_lin * flat, bulk * flat),
                               ("wall", bulk * flat, wall), ("image", wall, metal)):
        mid = (upper + lower) / 2
        x0, x1 = 2.0, 2.6
        p0, p1 = ax_a.transData.transform([(x0, np.interp(x0, x, mid)), (x1, np.interp(x1, x, mid))])
        angle = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
        ax_a.annotate(text, (x0, np.interp(x0, x, mid)), xytext=(4, 0), textcoords="offset points",
                      rotation=angle, rotation_mode="anchor", ha="left", va="center", fontsize=7,
                      color="0.3")

    # (b), (c) Local reorganization per molecule next to the wall and the metal.
    norm = LogNorm(vmin=1e-3, vmax=1.0)
    for ax, name, kappa in ((ax_b, "wall", WALL), (ax_c, "metal", METAL)):
        mesh = plot_reorganization_map(ax, data["maps"][name], kappa, norm, extent)
    bar = fig.colorbar(mesh, cax=cax)
    bar.ax.tick_params(direction="out", length=2, width=0.5, labelsize=7, right=True, which="both")
    bar.ax.tick_params(which="minor", length=1.2)
    bar.outline.set_linewidth(0.5)
    bar.set_label(r"$w_\lambda$ ($k_{\mathrm{B}}T$)", labelpad=2)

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
    equilibria at $\alpha_{\rm A}/\alpha_{\rm B}=1.1$; the shaded mismatch is the composition change
    the solvent must make on reduction. (c) Signed components at the same contrast,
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
    fig, (ax_a, ax_b, ax_c) = three_panels()
    phi = data["phi"]
    fine = np.linspace(0, 1, 401)

    def smooth(values):
        # Monotone cubic interpolation between computed compositions.
        from scipy.interpolate import PchipInterpolator
        return PchipInterpolator(phi, values)(fine)

    # (a) Total reorganization for five contrasts; each label just above-right of its peak.
    ax_a.axhline(0, **BASELINE)
    for ratio, color in zip(data["ratios"], ["#B3B3B3", *CONTRAST_GREENS]):
        style = dict(color=color, ls=(0, (4, 2)), lw=1.2) if ratio == 1.0 else dict(color=color)
        ax_a.plot(fine, smooth(data["lam"][ratio]), **style)
    for ratio, color in zip(data["ratios"][1:], CONTRAST_GREENS):
        values = smooth(data["lam"][ratio])
        i = np.argmax(values)
        # Above each peak; the two sharpest peaks take the label up-right, clear of the axis
        # and of the next curve's rising edge.
        side = "above right" if ratio >= 1.15 else "above"
        curve_label(ax_a, fine[i], values[i], f"{ratio:.2f}", color, side=side)
    curve_label(ax_a, 0.05, 0.0, r"$1.00$, homogeneous linear", "0.5", side="below", ha="left")
    label(ax_a, 0.96, 0.725, r"$\alpha_{\mathrm{A}}/\alpha_{\mathrm{B}}$", "0.3", ha="right", va="top")
    ax_a.set(xlim=(0, 1), ylim=(-0.15, 0.77))
    ax_a.set_xlabel(r"$\varphi_{\mathrm{A}}^{\infty}$")
    ax_a.set_ylabel(r"$\lambda$ (kcal/mol)")

    # (b) Preferential solvation at the cavity surface; the shading is the mismatch.
    surface_R, surface_P = smooth(data["surface_R"]), smooth(data["surface_P"])
    ax_b.fill_between(fine, surface_P, surface_R, color="0.9", lw=0, zorder=0)
    ax_b.plot([0, 1], [0, 1], color="0.6", lw=0.8, ls=(0, (1, 1.5)))
    ax_b.plot(fine, surface_R, color=CHARGE_COLORS[3])
    ax_b.plot(fine, surface_P, color=CHARGE_COLORS[2])
    # Rising curves: +3 up-left of its curve, +2 down-right, both facing open space.
    curve_label(ax_b, *on_curve(0.2, fine, surface_R), r"$+3$", CHARGE_COLORS[3], side="above left")
    curve_label(ax_b, *on_curve(0.45, fine, surface_P), r"$+2$", CHARGE_COLORS[2], side="below right")
    ax_b.set(xlim=(0, 1), ylim=(0, 1), aspect="auto")
    # "bulk" runs along the diagonal, just below it (angle measured on screen).
    p0, p1 = ax_b.transData.transform([(0, 0), (1, 1)])
    angle = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
    ax_b.annotate("bulk", (0.78, 0.78), xytext=(2.1, -2.1), textcoords="offset points", rotation=angle,
                  rotation_mode="anchor", ha="center", va="top", fontsize=LABEL_SIZE, color="0.5")
    ax_b.set_xlabel(r"$\varphi_{\mathrm{A}}^{\infty}$")
    ax_b.set_ylabel(r"$\langle\varphi_{\mathrm{A}}\rangle_{\mathrm{surface}}$")

    # (c) Signed contributions and endpoint guides (lambda_t = lambda_or = 0 here).
    dec = {k: smooth(v) for k, v in data["decomposition"].items()}
    ax_c.axhline(0, **BASELINE)
    for name in ("mixing", "polarization", "field"):
        ax_c.plot(fine, dec[name], color=COMPONENT_COLORS[name], ls=COMPONENT_DASH,
                  lw=COMPONENT_WIDTH)
    ax_c.plot(fine, dec["total"], color="black", lw=TOTAL_WIDTH)
    C0, C1 = data["guides"]["C0"], data["guides"]["C1"]
    near0 = np.linspace(0, 0.042, 30)
    near1 = np.linspace(0.6, 1, 50)
    mix = COMPONENT_COLORS["mixing"]
    guide = dict(color=mix, lw=0.9, ls=(0, (1, 1.2)))
    ax_c.plot(near0, C0 * near0, **guide)
    ax_c.plot(near1, C1 * np.log(1 / near1), **guide)
    # Each guide label sits at the open end of its guide.
    curve_label(ax_c, near0[-1], C0 * near0[-1], r"$\propto\varphi_{\mathrm{A}}^{\infty}$", mix,
                side="above right")
    curve_label(ax_c, near1[0], C1 * np.log(1 / near1[0]), r"$\propto\ln(1/\varphi_{\mathrm{A}}^{\infty})$",
                mix, side="above right")
    curve_label(ax_c, *on_curve(0.4, fine, dec["mixing"]), COMPONENT_LABELS["mixing"], mix,
                side="above right")
    curve_label(ax_c, *on_curve(0.45, fine, dec["total"]), COMPONENT_LABELS["total"], "black",
                side="above right")
    # lambda_p hugs the zero line; its label sits just below it, on a white box over the line.
    curve_label(ax_c, *on_curve(0.6, fine, dec["polarization"]), COMPONENT_LABELS["polarization"],
                COMPONENT_COLORS["polarization"], side="below",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.25))
    curve_label(ax_c, *on_curve(0.2, fine, dec["field"]), COMPONENT_LABELS["field"],
                COMPONENT_COLORS["field"], side="below")
    ax_c.set(xlim=(0, 1), ylim=(-0.62, 0.84))
    ax_c.set_xlabel(r"$\varphi_{\mathrm{A}}^{\infty}$")
    ax_c.set_ylabel(r"$\lambda$ (kcal/mol)")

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
    ## Figure 5. Water–methanol: comparison with MD and the composition of $\lambda$

    Fe$^{3+}$/Fe$^{2+}$ with $a=3.31$ Å, $d=5$ Å, metal. Methanol has $\bar\mu=1.70$ D,
    $v=67.3$ Å$^3$, and $\alpha=3.29$ Å$^3$.
    (a) MD snapshots from `paper_figures/data/md_snapshot.png`: the simulation cell, the electrode
    surface beneath the ion, and the Fe$^{3+}$ first solvation shell. The image is scaled to the panel
    width at its own aspect ratio; without the file a placeholder is drawn.
    (b) $f(\varphi_{\mathrm w}^{\infty})=[\lambda(\varphi_{\mathrm w}^{\infty})-\lambda(0)]/[\lambda(1)-\lambda(0)]$ for the DSCFT symmetric
    directional mean, the homogeneous BLDC interpolation, and MD.
    (c) Signed components of $\lambda$ for Fe$^{3+}\to$Fe$^{2+}$, from pure methanol. Below
    $\varphi_{\mathrm w}^{\infty}\approx0.01$ the components change over many decades of $\varphi_{\mathrm w}^{\infty}$, which a linear
    axis shows as a nearly vertical rise at the left edge.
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
    # Quarter-decade steps below 1% water, where the reactant shell hydrates.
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
def plot_figure5(data):
    fig, (ax_a, ax_b, ax_c) = three_panels()
    phi = data["phi"]

    # (a) MD snapshots, or a placeholder until the image exists.
    snapshot = DATA / "md_snapshot.png"
    if snapshot.exists():
        # The image has no tick labels, so it also takes the room they use in the other
        # panels: it starts at the panel-label column, and its top and right edges line up
        # with the plot frames. The height follows from the image's aspect ratio.
        image = plt.imread(snapshot)[..., :3]
        left, right, top = 0.06, ax_a.get_position().x1 * FIG_WIDTH, PANEL_BOTTOM + PANEL_HEIGHT
        height = (right - left) * image.shape[0] / image.shape[1]
        ax_a.set_position([left / FIG_WIDTH, (top - height) / FIG_HEIGHT,
                           (right - left) / FIG_WIDTH, height / FIG_HEIGHT])
        ax_a.imshow(image)
        ax_a.set_axis_off()
    else:
        ax_a.set(xticks=[], yticks=[])
        for spine in ax_a.spines.values():
            spine.set(color="0.6", linestyle=(0, (3, 2)))
        ax_a.text(0.5, 0.5, "MD snapshots\n(placeholder)", transform=ax_a.transAxes, ha="center",
                  va="center", color="0.45", fontsize=8)

    # (b) Normalized composition dependence: DSCFT solid, BLDC (a linear model) dashed, MD points.
    md = data["md"]
    grid = np.linspace(0, 1, 501)
    ax_b.plot(grid, bldc_shape(grid), **LINEAR)
    ax_b.plot(phi, data["f_dscft"], color="black", lw=1.5)
    ax_b.errorbar(md["phi_w"], md["f"], yerr=md["f_se"], fmt="o", ms=3.2, mfc="white", mec="black",
                  mew=0.8, ecolor="black", elinewidth=0.7, capsize=1.5, zorder=5)
    curve_label(ax_b, *on_curve(0.3, phi, data["f_dscft"]), "DSCFT", side="above")
    curve_label(ax_b, md["phi_w"][1], md["f"][1], "MD", side="right", gap=5)
    curve_label(ax_b, *on_curve(0.45, grid, bldc_shape(grid)), "BLDC", side="below right")
    ax_b.set(xlim=(0, 1), ylim=(0, 1.13))
    ax_b.set_xlabel(r"$\varphi_{\mathrm{w}}^{\infty}$")
    ax_b.set_ylabel(r"$f(\varphi_{\mathrm{w}}^{\infty})$")

    # (c) Signed contributions, Fe3+ -> Fe2+, from pure methanol. Below phi_w ~ 0.01
    # the components change over many decades, which shows as a nearly vertical rise.
    red = data["reduction"]
    ax_c.axhline(0, **BASELINE)
    for name in COMPONENTS:
        ax_c.plot(phi, red[name], color=COMPONENT_COLORS[name], ls=COMPONENT_DASH, lw=COMPONENT_WIDTH)
    ax_c.plot(phi, red["total"], color="black", lw=TOTAL_WIDTH)
    # Positive components labeled above their curves, negative ones below.
    sides = {"total": (0.75, "above"), "orientational": (0.75, "below"), "mixing": (0.45, "above right"),
             "translation": (0.4, "below"), "polarization": (0.32, "above left"),
             "field": (0.1, "below right")}
    for name, (x, side) in sides.items():
        # lambda_p lies just under the zero line; its label sits on a white box over that line.
        box = dict(facecolor="white", edgecolor="none", pad=0.25) if name == "polarization" else None
        curve_label(ax_c, *on_curve(x, phi, red[name]), COMPONENT_LABELS[name], COMPONENT_COLORS[name],
                    side=side, bbox=box)
    ax_c.set(xlim=(-0.02, 1.02), ylim=(-7.5, 16), xticks=np.linspace(0, 1, 6), yticks=[-5, 0, 5, 10, 15])
    ax_c.set_xlabel(r"$\varphi_{\mathrm{w}}^{\infty}$")
    ax_c.set_ylabel(r"$\lambda$ (kcal/mol)")

    # The snapshot already starts in the panel-label column, so its label needs no inset.
    panel_label(ax_a, "a", inset=0.0 if snapshot.exists() else 0.46)
    panel_label(ax_b, "b")
    panel_label(ax_c, "c")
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
    # Fig. 1(a): constitutive ratio on the cavity surface, relative to eps_s.
    eps_inf_w, eps_s_w = figure1["eps"]
    surface_ratio = figure1["map"]["eps_r"][:, 0] / eps_s_w
    # Fig. 2: lambda at d = 5 A, the rise to d = 9a, and the approach to linear response.
    caps = figure2["capacities"]
    lam5 = [reorganization([capacity_solvent(c)], [1.0], 3, 2, distance=DISTANCE)["total"] for c in caps]
    lam9 = [reorganization([capacity_solvent(c)], [1.0], 3, 2, distance=9 * RADIUS)["total"] for c in caps]
    lin5, lin9 = (physics.linear_response_lambda(1, RADIUS, d, METAL, 1.8, 8.0) for d in (DISTANCE, 9 * RADIUS))
    # Fig. 3: where the local response turns nonlinear, and what lies inside each contour.
    split, contour = figure3["split"], figure3["contour"]
    w_kT = figure3["density_curve"] * figure3["v"] * KCAL_BETA
    D_contact = 3 * D_UNIT / RADIUS**2  # bulk cavity surface
    D_metal_gap = 3 * D_UNIT * 2 / (2 * RADIUS) ** 2  # electrode surface on the axis, d = 2a, metal
    i2 = np.argmin(np.abs(figure3["d_over_a"] - 2))
    # Fig. 5: components over the composition range of the MD simulations.
    red5, phi5 = figure5["reduction"], figure5["phi"]

    def at(x, name):
        return float(np.interp(x, phi5, red5[name]))
    # Endpoint guides against the computed mixing curve.
    dec, phi = figure4["decomposition"], figure4["phi"]
    g = figure4["guides"]
    rows = {
        "model water (eps_inf, eps_s)": "%.3f, %.2f" % bulk_permittivities(water, [1.0]),
        "two-state lambda minus driver lambda [kcal/mol]": f"{assembled - direct:.1e}",
        "contact case, grid 200 vs 400 [kcal/mol]": f"{contact[0]:.4f} vs {contact[1]:.4f}",
        "water/methanol 1e-4, grid 160 vs 300 [kcal/mol]": f"{mixture[0]:.4f} vs {mixture[1]:.4f}",
        "Fig. 1: eps_inf/eps_s; eps_r/eps_s on the cavity surface (min, max)": f"{eps_inf_w / eps_s_w:.3f}; {surface_ratio.min():.3f}, {surface_ratio.max():.3f}",
        "Fig. 2: lambda at d = 5 A per mu/v, and linear [kcal/mol]": ", ".join(f"{x:.2f}" for x in lam5) + f"; {lin5:.2f}",
        "Fig. 2: rise from d = 5 A to 9a per mu/v, and linear [kcal/mol]": ", ".join(f"{b - a:.2f}" for a, b in zip(lam5, lam9)) + f"; {lin9 - lin5:.2f}",
        "Fig. 2: lambda_lin - lambda at d = 5 A per mu/v [kcal/mol]": ", ".join(f"{lin5 - x:.3f}" for x in lam5),
        "bulk linear, bulk DSCFT [kcal/mol]": f"{figure3['bulk_linear']:.2f}, {figure3['bulk']:.2f}",
        "wall, metal at d/a = 2 (fine grid) [kcal/mol]": f"{figure3['local_lam']['wall']:.3f}, {figure3['local_lam']['metal']:.3f}",
        "wall, metal at d/a = 2 (sweep grid) [kcal/mol]": f"{figure3['lam']['wall'][i2]:.3f}, {figure3['lam']['metal'][i2]:.3f} (d/a = {figure3['d_over_a'][i2]:.2f})",
        "Fig. 3: D_R magnitude at 10% below linear [C/m^2], bulk radius [a]": f"{figure3['D_onset']:.3f}, {figure3['r_onset'] / RADIUS:.2f}",
        "Fig. 3: inside that contour: bulk, wall, metal [kcal/mol]": ", ".join(f"{split[k][0]:.2f}" for k in ("bulk", "wall", "metal")),
        "Fig. 3: outside that contour: bulk, wall, metal [kcal/mol]": ", ".join(f"{split[k][1]:.2f}" for k in ("bulk", "wall", "metal")),
        "Fig. 3: peak w_lambda [kT] at D_R magnitude [C/m^2]": f"{np.nanmax(w_kT):.2f} at {figure3['D_curve'][np.nanargmax(w_kT)]:.3f}",
        "Fig. 3: w_lambda at the bulk cavity surface [kT], D_R magnitude there": f"{np.interp(D_contact, figure3['D_curve'], w_kT):.2f}, {D_contact:.3f}",
        "Fig. 3: D_R magnitude on the metal surface between ion and electrode, d = 2a": f"{D_metal_gap:.3f}",
        "Fig. 3: inside w > 0.01 kT: bulk, wall, metal [kcal/mol]": ", ".join(f"{contour[k][0]:.2f}" for k in ("bulk", "wall", "metal")),
        "Fig. 3: outside w > 0.01 kT: bulk, wall, metal [kcal/mol]": ", ".join(f"{contour[k][1]:.2f}" for k in ("bulk", "wall", "metal")),
        "Fig. 3: reach of w > 0.01 kT [a]: bulk radius, wall and metal sideways": ", ".join(f"{contour[k][2]:.2f}" for k in ("bulk", "wall", "metal")),
        "C0, C1 [kcal/mol]": f"{g['C0']:.4f}, {g['C1']:.4f}",
        "lambda_m/(C0 phi) at phi = 0.0025": f"{dec['mixing'][1] / (g['C0'] * phi[1]):.4f}",
        "lambda_m/(C1 ln(1/phi)) at phi = 0.95": f"{np.interp(0.95, phi, dec['mixing']) / (g['C1'] * np.log(1 / 0.95)):.4f}",
        "Fig. 4 peak lambda_m, phi at peak": f"{dec['mixing'].max():.3f}, {phi[np.argmax(dec['mixing'])]:.3f}",
        "Fe lambda red (MeOH, water) [kcal/mol]": f"{figure5['reduction']['total'][0]:.2f}, {figure5['reduction']['total'][-1]:.2f}",
        "Fe lambda symmetric (MeOH, water) [kcal/mol]": f"{figure5['symmetric'][0]:.2f}, {figure5['symmetric'][-1]:.2f}",
        "f at phi_w = 0.05: DSCFT, BLDC, MD": f"{np.interp(0.05, figure5['phi'], figure5['f_dscft']):.3f}, {bldc_shape(0.05):.3f}, {figure5['md']['f'][1]:.3f}",
        "Fe red at phi_w = 0.01: total, mixing [kcal/mol]": f"{at(0.01, 'total'):.2f}, {at(0.01, 'mixing'):.2f}",
        "Fe red at phi_w = 0.05: total, mix, or, p + field, t": f"{at(0.05, 'total'):.2f}, {at(0.05, 'mixing'):.2f}, {at(0.05, 'orientational'):.2f}, {at(0.05, 'polarization') + at(0.05, 'field'):.2f}, {at(0.05, 'translation'):.2f}",
        "Fe red at phi_w = 1: total, mix, or, p + field, t": f"{at(1, 'total'):.2f}, {at(1, 'mixing'):.2f}, {at(1, 'orientational'):.2f}, {at(1, 'polarization') + at(1, 'field'):.2f}, {at(1, 'translation'):.2f}",
        "Fe red: min lambda_t, phi_w there": f"{red5['translation'].min():.2f}, {phi5[np.argmin(red5['translation'])]:.3f}",
        "surface water at phi_w = 0.01: Fe3+, Fe2+": f"{np.interp(0.01, phi5, figure5['surface3']):.3f}, {np.interp(0.01, phi5, figure5['surface2']):.3f}",
        "capacity liquids (mu [D], v [A^3], alpha [A^3])": "; ".join("%.2f, %.1f, %.2f" % p for p in figure2["parameters"]),
    }
    mo.md("\n".join(["| quantity | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows.items()]))
    return


if __name__ == "__main__":
    app.run()
