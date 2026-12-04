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
    # Figures are only saved, never shown in a window. Agg keeps each figure at its exact size; a GUI
    # backend such as macOS's can round the size to whole screen pixels.
    os.environ.setdefault("MPLBACKEND", "Agg")
    if Path("/Library/TeX/texbin").is_dir():
        os.environ["PATH"] = "/Library/TeX/texbin" + os.pathsep + os.environ["PATH"]

    import marimo as mo
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm, to_rgb
    from matplotlib.patches import Circle, Rectangle
    from scipy.integrate import trapezoid
    from scipy.interpolate import PchipInterpolator

    from electrode_DSCFT import System, components, constants, physics

    HERE = Path(__file__).resolve().parent
    OUTPUT = HERE / "output"
    DATA = HERE / "data"
    CACHE = HERE / "cache"  # computed figure data, reused while its inputs are unchanged (gitignored)

    # Conditions shared by every figure.
    TEMPERATURE = 300.0  # K
    RADIUS = 3.31  # Angstrom, common (product) cavity of Fe3+/Fe2+
    DISTANCE = 5.0  # Angstrom, ion center to electrode plane
    D_MAX = 20.0  # Angstrom, the far end of every lambda(d) axis
    METAL = -1.0  # image-charge factor kappa_im of a grounded metal
    WALL = 0.0  # a solvent-excluding wall without an image charge
    GRID = 200  # bispherical grid points along sigma and tau (pure solvents)
    MIXTURE_GRID = 160  # mixtures; within 0.002 kcal/mol of a 300-point grid
    SHELL_GRID = 600  # Fig. 2(c): nodes that sample the local density versus |D_R|
    # Appendix grid convergence: N x N grids, the curves of panels (c) and (d), and the compositions
    # whose N = 160 errors the appendix quotes.
    CONVERGENCE_GRIDS = (10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 300, 400, 600, 800)
    CONVERGENCE_FRACTIONS = (0.0, 0.01, 0.1, 0.5, 1.0)
    CONVERGENCE_D_OVER_A = (1.03, 1.1, 1.2, 1.5, 4.0)
    CONVERGENCE_TABLE_FRACTIONS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
                                   0.95, 1.0)

    # Components, and the reference system: Fe3+ -> Fe2+ in model water near a grounded metal.
    WATER = components.Solvent("water")  # mu = 1.85 D, v = 30 A^3, alpha = 1.45 A^3
    METHANOL = components.Solvent("meoh")  # mu = 1.70 D, v = 67.3 A^3, alpha = 3.29 A^3
    FE3 = components.Ion(charge=3, radius=RADIUS)
    FE2 = components.Ion(charge=2, radius=RADIUS)
    FE_IN_WATER = System([WATER], [1.0], reactant=FE3, product=FE2, distance=DISTANCE,
                         image_charge_factor=METAL, temperature=TEMPERATURE, grid=GRID)
    TERMS = ("translation", "mixing", "orientational", "polarization", "field")

    # Unit conversions.
    D_UNIT = constants.E / (4 * np.pi * 1e-20)  # C/m^2 of q/r^2, q in e, r in Angstrom
    DEBYE_PER_A3 = constants.DEBYE_TO_CM / 1e-30  # C/m^2 in one D/Angstrom^3
    KCAL_BETA = constants.calculate_kcalbeta(TEMPERATURE)  # 1/(RT) in mol/kcal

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
    SHELL_XMAX = 6.0  # Fig. 2(c): largest distance from the cavity surface, Angstrom
    # Figs. 3 and 4: the image drop and where DSCFT departs from linear response.
    IMAGE_COLOR = "#C8560E"  # the image excess on the side facing the metal
    PARTIAL_IMAGES = (-0.75, -0.5, -0.25)  # Fig. 3(c): image-charge factors between the metal and the wall
    DEPARTURE_TOL = 0.02  # Figs. 3 and 4: a drop "departs" when |DSCFT/linear - 1| reaches 2%
    ELECTRODE_D_AXIS = 15.0  # Fig. 3: far end of every d axis, Angstrom
    BAND_LABEL_X = 4.2  # Fig. 3(a): shared left edge of the band labels, Angstrom
    DROP_COLORS = {"wall": "0.55", "image": IMAGE_COLOR, "total": "black"}  # wall, image, and electrode drops
    DEPARTURE_CAPACITIES = (0.03, 0.06, 0.12, 0.24)  # Fig. 4(a): the Fig. 2 liquids, D/Angstrom^3
    ELECTRODE_GRAY = "0.45"
    ELECTRODE_WIDTH = 2.0  # drawn thickness of the electrode in maps, Angstrom
    # Line widths by role, shared by every figure in the manuscript (points).
    FRAME_WIDTH = 0.7  # axes frames, colorbar outlines, major ticks
    CURVE_WIDTH = 1.5  # main solid curves: DSCFT, parameter families, charge states
    DASH_WIDTH = 1.3  # dashed and dotted model curves: linear response, terms, bulk, wall
    THIN_WIDTH = 0.6  # reference lines, guides, baselines, labeled contours, error bars, outlines
    FINE_WIDTH = 0.35  # field lines
    LINEAR = dict(color="black", linestyle=(0, (5, 3)), linewidth=DASH_WIDTH)
    REFERENCE = dict(color="0.55", linewidth=THIN_WIDTH, linestyle=(0, (1, 1.5)))  # markers and slope guides
    BASELINE = dict(color="0.82", linewidth=THIN_WIDTH, zorder=0)
    NOTE_GRAY = "0.4"  # annotation text
    TOTAL_WIDTH = 1.9
    COMPONENT_WIDTH = DASH_WIDTH
    COMPONENT_DASH = (0, (4.5, 2.2))
    LABEL_SIZE = 7.5
    LABEL_GAP = 3.0  # points between a direct label and the curve it names
    FIG_WIDTH = 7.0  # inches, REVTeX two-column text width
    FIG_HEIGHT = 2.42  # inches, every one-row figure
    SINGLE_COLUMN_WIDTH = 246.0 / 72.27  # inches, REVTeX column width
    PANEL_BOTTOM, PANEL_HEIGHT = 0.45, 1.75  # inches


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Figures for the electrode-DSCFT manuscript

    This notebook regenerates every computed figure of the manuscript from the `electrode_DSCFT`
    package: the six Results figures and the two appendix figures. Figures 1 to 6 here are, in order,
    the manuscript figures labeled `fig:res_ion`, `fig:res_capacity`, `fig:res_electrode_image`,
    `fig:res_electrode_departure`, `fig:res_nonpolar`, and `fig:res_water_methanol` with `fig:res_md_wells`;
    the appendix figures are `fig:app_convergence` and `fig:md_volume_equilibration`. The last cell
    tabulates every number the text quotes from these calculations and writes it to
    `paper_figures/output/numbers.txt`. The literature benchmarks of the appendix are in
    `paper_figures/benchmarks.py`. Each figure sets up its
    solvents and ions, builds a `System` (composition, distance, image factor, grid), and asks the
    package for every reorganization energy, local field, composition, and energy density:

    - `system.reorganization()` for $\lambda=G^{\mathrm{P|R}}-G^{\mathrm P}$, its signed terms, both states,
      the contribution of each grid node, and the linear-response partner on the same grid,
    - `system.equilibrium(ion)` for local fields, permittivities, alignment, and compositions,
    - `system.replace(distance=None)` for bulk, `system.saturation_radius()` for $r_{\rm shell}$,
      `system.free_energy_curves(zeta)` for the diabatic curves, and `system.linear_response()` and
      `physics.mixing_rule_permittivities` for the analytic linear references.

    **Run it** from the repository root with `uv run marimo edit paper_figures/manuscript_figures.py`
    (interactive) or `uv run python paper_figures/manuscript_figures.py` (script). A full run takes a
    quarter of an hour the first time. Each figure's computed data is then saved in `paper_figures/cache/`
    and reused until the code or data it depends on changes, so restyling a figure only re-plots it;
    delete that folder to force a full recompute. PDF and PNG files are written to `paper_figures/output/`. Text is typeset with
    XeLaTeX when it is installed, and with matplotlib's default fonts otherwise.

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
    """Set the figure style; typeset text with XeLaTeX in CMU Serif when available.

    With XeLaTeX, saved PDFs use the pgf backend so that every label is set by
    LaTeX, as in the manuscript. Otherwise matplotlib's default fonts are used.
    """
    base = {
        "font.size": 8,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.linewidth": FRAME_WIDTH,
        "lines.linewidth": CURVE_WIDTH,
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
        "xtick.major.width": FRAME_WIDTH,
        "ytick.major.width": FRAME_WIDTH,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "axes.labelpad": 2.5,
        "legend.frameon": False,
        "savefig.dpi": 600,
    }
    font_path = ""
    if shutil.which("xelatex") and shutil.which("kpsewhich"):
        font_path = subprocess.run(
            ["kpsewhich", "cmunrm.otf"], capture_output=True, text=True
        ).stdout.strip()
    mpl.rcParams.update(base)
    if not font_path:
        mpl.rcParams["pgf.texsystem"] = "pdflatex"
        return "default"
    font_dir = Path(font_path).parent.as_posix() + "/"
    # Label placement measures text with matplotlib, so give it the font LaTeX uses.
    mpl.font_manager.fontManager.addfont(font_path)
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["CMU Serif"],
            "mathtext.fontset": "cm",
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
        if shutil.which("pdftocairo"):
            # Rasterize the typeset PDF so the preview matches the manuscript.
            subprocess.run(
                ["pdftocairo", "-png", "-r", "220", "-singlefile", str(pdf), str(png.with_suffix(""))],
                check=True,
            )
        else:
            # Without Poppler, matplotlib renders the PNG preview itself.
            fig.savefig(png, dpi=220)
    else:
        fig.savefig(pdf)
        fig.savefig(png, dpi=220)
    return png


@app.function
def cached(compute, *args):
    """compute(*args), saved in CACHE and reused while nothing it depends on has changed.

    The key hashes the source of compute and of every notebook function and setup
    constant it reaches by name, the electrode_DSCFT package source, the files in
    DATA, and the arguments. Plotting functions are not reached from the compute
    functions, so changing a figure's style reuses its saved data.
    """
    import ast
    import hashlib
    import pickle

    source = Path(__file__).read_text()
    definitions = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            definitions[node.name] = ast.get_source_segment(source, node)
        elif isinstance(node, ast.With):  # the setup block
            for statement in node.body:
                targets = statement.targets if isinstance(statement, ast.Assign) else []
                for name in (n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)):
                    definitions[name] = ast.get_source_segment(source, statement)
    reached, stack = set(), [compute.__name__]
    while stack:
        name = stack.pop()
        if name in reached or name not in definitions:
            continue
        reached.add(name)
        stack += [n.id for n in ast.walk(ast.parse(definitions[name])) if isinstance(n, ast.Name)]
    digest = hashlib.sha256()
    for name in sorted(reached):
        digest.update(definitions[name].encode())
    for path in sorted(Path(physics.__file__).parent.glob("*.py")) + sorted(DATA.glob("*")):
        digest.update(path.name.encode() + path.read_bytes())
    digest.update(pickle.dumps(args))
    path = CACHE / f"{compute.__name__}-{digest.hexdigest()[:16]}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    value = compute(*args)
    CACHE.mkdir(parents=True, exist_ok=True)
    for stale in CACHE.glob(f"{compute.__name__}-*.pkl"):
        stale.unlink()
    path.write_bytes(pickle.dumps(value))
    return value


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
def three_panels(width=1.67, gap=0.66, left=0.52):
    """Figure with three equal panels in a row, separated by equal gaps (inches)."""
    lefts = [left + i * (width + gap) for i in range(3)]
    return new_figure(FIG_HEIGHT, [(x, PANEL_BOTTOM, width, PANEL_HEIGHT) for x in lefts])


@app.function
def panel_label(ax, letter, inset=0.46):
    """Panel label (a), (b), ... placed `inset` inches left of the axis, above its top."""
    box = ax.get_position()
    x = -inset / (box.width * FIG_WIDTH)
    height = ax.figure.get_figheight()
    ax.text(x, 1.0 + 0.05 / (box.height * height), f"({letter})", transform=ax.transAxes,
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
    """Draw the electrode (z < 0) in a map, labeled vertically; maps use Angstrom.

    Every map shows the same thickness, ELECTRODE_WIDTH, so the panels match.
    """
    ax.add_patch(Rectangle((-10, -100), 10, 200, color=ELECTRODE_GRAY, lw=0, zorder=2))
    y = ylim[0] + 0.22 * (ylim[1] - ylim[0])
    ax.text(-ELECTRODE_WIDTH / 2, y, name, ha="center", va="center", fontsize=LABEL_SIZE, color="white",
            rotation=90, zorder=4)


@app.function
def couple(q_reactant, q_product, radius=RADIUS):
    """Reactant and product ions of the given charges (e) in one cavity of radius (Angstrom)."""
    return dict(reactant=components.Ion(charge=q_reactant, radius=radius),
                product=components.Ion(charge=q_product, radius=radius))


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
    The lower half shows $(\varepsilon_\parallel-\varepsilon_\perp)/\varepsilon_{\mathrm s}$, the in-plane ($xx$) minus
    normal ($zz$) static permittivity, with field lines. It equals
    $(\varepsilon_{\mathrm T}-\varepsilon_{\mathrm L})\cos 2\theta$, where the transverse and longitudinal responses use
    $P/E$ and $\mathrm dP/\mathrm dE$ and $\theta$ is the field's angle from the electrode normal. Saturation makes
    $\varepsilon_{\mathrm L}<\varepsilon_{\mathrm T}$, so the sign follows the field direction: positive where the field is
    normal to the electrode, negative where it runs parallel. This anisotropy is field-induced, not interfacial layering.
    (b) Mean dipole alignment with the local field along the outward normal ray drawn in (a).
    (c) $\lambda$ versus cavity radius at $d=5$ Å, with the common geometry-matched linear response.
    """)
    return


@app.function
def compute_figure1():
    water = FE_IN_WATER.replace(grid=400)

    # (a) Equilibrium around +3 near the metal, on the solver's own grid: the
    # scalar eps_r and the static tensor's in-plane (xx) and normal (zz) parts.
    state = water.equilibrium(FE3)
    response_map = dict(x=state.x, z=state.z, eps_r=state.fields["eps_eq"],
                        eps_par=state.fields["eps_par_eq"], eps_perp=state.fields["eps_perp_eq"])

    # (b) The grid row tau = 0 is the outward normal ray above the cavity.
    rays = {}
    for q in (1, 2, 3, 4):
        s = water.equilibrium(components.Ion(charge=q, radius=RADIUS))
        rays[q] = (s.z[-1] - DISTANCE - RADIUS, s.alignment(WATER)[-1])

    # (c) Reorganization versus cavity radius for four reductions.
    radii = np.linspace(1.0, 4.8, 39)
    lam = {
        q: np.array([FE_IN_WATER.replace(**couple(q, q - 1, a)).reorganization().total for a in radii])
        for q in mo.status.progress_bar((1, 2, 3, 4), title="Fig. 1(c)")
    }
    linear = np.array([FE_IN_WATER.replace(**couple(1, 0, a)).linear_response() for a in radii])
    return dict(eps=FE_IN_WATER.bulk_permittivities(), map=response_map, rays=rays, radii=radii,
                lam=lam, linear=linear)


@app.function
def plot_figure1(data):
    h, b = PANEL_HEIGHT, PANEL_BOTTOM
    left_a = 0.48
    # The map ends at z = 15 A, so its colorbar labels keep the same clearance from (b)'s axis
    # label as (b)'s frame keeps from (c)'s; (b) sits where those two gaps are equal.
    xlim, ylim = (-ELECTRODE_WIDTH, 15.0), (-9.75, 9.75)
    w_map = h * (xlim[1] - xlim[0]) / (ylim[1] - ylim[0])
    fig, (ax_a, ax_b, ax_c) = new_figure(
        FIG_HEIGHT, [(left_a, b, w_map, h), (3.29, b, 1.5, h), (5.40, b, 1.5, h)]
    )
    eps_inf, eps_s = data["eps"]

    # (a) Response maps in Angstrom, electrode on the left. The problem is
    # axisymmetric, so the two halves show two quantities: saturation above
    # the ion axis, anisotropy below, with the field lines that set its sign.
    m = data["map"]
    z, x, d = m["z"], m["x"], DISTANCE
    top = ax_a.pcolormesh(z, x, m["eps_r"] / eps_s, shading="gouraud", cmap="viridis",
                          norm=Normalize(vmin=eps_inf / eps_s, vmax=1.0), rasterized=True)
    anisotropy = (m["eps_par"] - m["eps_perp"]) / eps_s
    span = np.ceil(np.nanmax(np.abs(anisotropy)) * 20) / 20  # rounded up to 0.05
    bottom = ax_a.pcolormesh(z, -x, anisotropy, shading="gouraud", cmap="RdBu",
                             norm=TwoSlopeNorm(vcenter=0.0, vmin=-span, vmax=span), rasterized=True)
    field_lines(ax_a, d, METAL, (0, xlim[1], ylim[0], 0), color="0.25", axis=False)
    electrode(ax_a, "metal", ylim=ylim)
    ax_a.add_patch(Circle((d, 0), RADIUS, facecolor="white", edgecolor="black", lw=THIN_WIDTH, zorder=3))
    ax_a.text(d, 0, r"$+3$", ha="center", va="center", fontsize=LABEL_SIZE, zorder=4)
    # The ray of panel (b) runs 8 A from the cavity surface; the arrow marks its direction
    # and stops just inside the frame.
    ray_end = min(d + RADIUS + 8, xlim[1] - 0.4)
    divider = dict(color="0.3", lw=THIN_WIDTH, ls=(0, (2, 1.5)), zorder=2)
    ax_a.plot([0, d - RADIUS], [0, 0], **divider)
    if ray_end < xlim[1]:
        ax_a.plot([ray_end, xlim[1]], [0, 0], **divider)
    ax_a.annotate("", xy=(ray_end, 0), xytext=(d + RADIUS, 0),
                  arrowprops=dict(arrowstyle="-|>", color="black", lw=THIN_WIDTH, shrinkA=0, shrinkB=0,
                                  linestyle=(0, (3, 2)), mutation_scale=7), zorder=4)
    curve_label(ax_a, ray_end, 0.0, "(b)", side="above", ha="right", gap=4)  # ends at the arrow tip
    ax_a.set(xlim=xlim, ylim=ylim, aspect="equal")
    ax_a.set_xlabel(r"$z$ (Å)")
    ax_a.set_ylabel(r"$x$ (Å)")
    ax_a.set_xticks([0, 5, 10, 15])
    ax_a.set_yticks([-8, -4, 0, 4, 8])

    # One colorbar beside each half.
    bar_left, bar_gap = left_a + w_map + 0.06, 0.10
    bar_height = (h - bar_gap) / 2
    tick = np.floor(span * 10) / 10
    for mesh, bottom_in, ticks, labels, title in (
        (top, b + bar_height + bar_gap, [0.25, 0.5, 0.75, 1.0], ["0.25", "0.5", "0.75", "1"],
         r"$\varepsilon_{\mathrm{r}}/\varepsilon_{\mathrm{s}}$"),
        (bottom, b, [-tick, 0, tick], [f"{-tick:g}".replace("-", "\u2212"), "0", f"{tick:g}"],
         r"$(\varepsilon_{\parallel}-\varepsilon_{\perp})/\varepsilon_{\mathrm{s}}$"),
    ):
        cax = fig.add_axes([bar_left / FIG_WIDTH, bottom_in / FIG_HEIGHT, 0.07 / FIG_WIDTH,
                            bar_height / FIG_HEIGHT])
        bar = fig.colorbar(mesh, cax=cax)
        bar.set_ticks(ticks)
        bar.set_ticklabels(labels)
        bar.ax.tick_params(direction="out", length=2, width=FRAME_WIDTH, labelsize=8, right=True)
        bar.outline.set_linewidth(FRAME_WIDTH)
        bar.set_label(title, labelpad=3)

    # (b) Alignment along the outward ray, labels in one row at <cos theta> = 0.3.
    ax_b.axhline(0, color="0.55", lw=THIN_WIDTH)
    ax_b.axhline(1, **REFERENCE)
    curve_label(ax_b, 7.6, 1.0, "perfect alignment", NOTE_GRAY, side="below", ha="right")
    curve_label(ax_b, 0.25, 0.0, r"neutral, $q=0$", NOTE_GRAY, side="below", ha="left")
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
                    side=side, ha="left", gap=LABEL_GAP + 3 if q == 1 else LABEL_GAP)
    curve_label(ax_c, *on_curve(2.2, radii, data["linear"]), "linear response", side="above right")
    ax_c.set(xlim=(1, 4.8), ylim=(0, 48))
    ax_c.set_xlabel(r"$a$ (Å)")
    ax_c.set_ylabel(r"$\lambda$ (kcal/mol)")

    for ax, letter in zip((ax_a, ax_b, ax_c), "abc"):
        panel_label(ax, letter, inset=0.42 if letter == "a" else 0.46)
    return fig


@app.cell
def _():
    figure1 = cached(compute_figure1)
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
    dipole density $\bar\mu/v$, which is the saturated orientational polarization. The values double
    from $0.1$ to $0.8$ C/m$^2$ ($0.03$ to $0.24$ D Å$^{-3}$). Real solvents lie near the low end
    (gas-phase dipole over molar volume: methanol $0.084$, DMSO $0.11$, acetonitrile $0.15$,
    model water $0.21$ C/m$^2$); the larger
    values are fictitious liquids that approach the linear limit.
    (a) Pure-solvent constitutive law $P_{\mathrm{or}}=(\bar\mu/v)\,L(\beta\bar\mu E)$, on log axes.
    (b) $\lambda$ versus $d$ for $+3\to+2$, $a=3.31$ Å, metal.
    (c) $\lambda$ per spherical shell of radius $r$ around the ion, $\mathrm d\lambda/\mathrm dr$,
    versus distance from the cavity surface $r-a$ (as in Fig. 1(b)), at $d=5$ Å from the metal.
    Each curve integrates to its value in (b) at $d=5$ Å.
    Beyond $r=d$ part of each shell lies inside the electrode, so every curve has a kink there,
    the linear one included.
    One legend serves all panels. Linear response is the limit $\bar\mu/v\to\infty$ at fixed
    permittivities: the dipoles become smaller and more numerous, so aligning them takes an ever
    stronger field.
    """)
    return


@app.function
def compute_figure2():
    capacities = (0.03, 0.06, 0.12, 0.24)  # doubling, D/Angstrom^3
    eps_inf, eps_s = 1.8, 8.0
    liquids = [components.Solvent.from_permittivities(eps_inf, eps_s, c, TEMPERATURE) for c in capacities]

    # (a) Saturating constitutive law and its infinite-capacity linear limit.
    E = np.geomspace(1e-3, 10, 600)  # V/Angstrom
    polarization = [physics.orientational_polarization(s, E, TEMPERATURE) for s in liquids]
    linear_polarization = constants.EPSILON_0 * (eps_s - eps_inf) * E * 1e10  # C/m^2

    # (b) Reorganization versus electrode distance.
    # Angstrom, from just off contact (1.03a, as in the other lambda(d) sweeps) out to 9a.
    distances = np.r_[1.03, np.linspace(1.1, 9.0, 80)] * RADIUS
    lam = [
        np.array([FE_IN_WATER.replace(solvents=[s], distance=d).reorganization().total for d in distances])
        for s in mo.status.progress_bar(liquids, title="Fig. 2(b)")
    ]
    linear = np.array(
        [FE_IN_WATER.replace(solvents=[liquids[0]], distance=d).linear_response() for d in distances]
    )
    # (c) lambda per shell around the ion at d = 5 A from the metal.
    r_minus_a = np.linspace(0.0, SHELL_XMAX, 401)  # Angstrom from the cavity surface
    shells, shell_checks = [], []
    for s in mo.status.progress_bar(liquids, title="Fig. 2(c)"):
        rx = FE_IN_WATER.replace(solvents=[s], grid=SHELL_GRID).reorganization()
        shells.append(rx.shell_profile(r_minus_a))
        # Check: the plotted shells hold the solver's lambda from nodes inside r = a + SHELL_XMAX.
        r_nodes = np.hypot(rx.frozen.x, rx.frozen.z - DISTANCE)
        shell_checks.append((trapezoid(shells[-1], r_minus_a),
                             float(rx.node_contributions[r_nodes <= RADIUS + SHELL_XMAX].sum()),
                             float(rx.node_contributions.sum())))
    shell_linear = rx.linear_shell_profile(r_minus_a)  # the same for every liquid
    parameters = [(s.dipole_moment_D, s.molecular_volume_A3, s.polarizability_A3) for s in liquids]
    return dict(capacities=capacities, parameters=parameters, E=E, P=polarization,
                P_linear=linear_polarization, d=distances, lam=lam, linear=linear,
                r_minus_a=r_minus_a, shells=shells, shell_linear=shell_linear, shell_checks=shell_checks)


@app.function
def plot_figure2(data):
    fig, (ax_a, ax_b, ax_c) = three_panels()
    caps = data["capacities"]

    # (a) On log axes the linear limit is a straight line, each liquid leaves it
    # near beta*mu*E ~ 1, and the doubling capacities are evenly spaced plateaus.
    # The linear limit is drawn on top so the converging liquids do not hide it.
    # The liquids are slightly transparent so the dashed linear limit shows where they overlap it.
    blue = dict(alpha=0.75)
    linear_line = ax_a.plot(data["E"], data["P_linear"], zorder=3, **LINEAR)[0]
    lines = [ax_a.plot(data["E"], P, color=color, **blue)[0] for color, P in zip(CAPACITY_BLUES, data["P"])]
    # Slope-1 guide below the curves: P_or is proportional to E at weak field.
    E_guide = np.array([1.5e-2, 1.5e-1])
    P_guide = np.interp(E_guide, data["E"], data["P_linear"]) / 4
    ax_a.plot(E_guide, P_guide, zorder=1, **REFERENCE)
    curve_label(ax_a, np.sqrt(E_guide.prod()), np.sqrt(P_guide.prod()), r"$\propto E$", NOTE_GRAY,
                side="below right")
    # One legend for all panels (the colors are the same liquids), ordered as the curves.
    ax_a.legend(
        [linear_line, *lines[::-1]],
        [r"$\infty$ (linear response)", *[f"{round(c * DEBYE_PER_A3, 1):g}" for c in caps[::-1]]],
        title=r"$\bar\mu/v$ (C/m$^2$)", loc="upper left", alignment="left", handlelength=1.3,
        handletextpad=0.45, borderaxespad=0.7, labelspacing=0.2, title_fontsize=LABEL_SIZE, fontsize=LABEL_SIZE,
    )
    ax_a.set(xscale="log", yscale="log", xlim=(1e-2, 10), ylim=(1e-3, 10 * DEBYE_PER_A3))
    ax_a.set_xticks([1e-2, 1e-1, 1, 10])
    ax_a.set_xlabel(r"$E$ (V/Å)")
    ax_a.set_ylabel(r"$P_{\mathrm{or}}$ (C/m$^2$)")

    x = data["d"]
    ax_b.plot(x, data["linear"], zorder=3, **LINEAR)
    for color, lam in zip(CAPACITY_BLUES, data["lam"]):
        ax_b.plot(x, lam, color=color, **blue)
    ax_b.set(xlim=(x[0], D_MAX), ylim=(3, 22), xticks=[5, 10, 15, 20], yticks=[5, 10, 15, 20])
    ax_b.set_xlabel(r"$d$ (Å)")
    ax_b.set_ylabel(r"$\lambda$ (kcal/mol)")

    # (c) Distance from the cavity surface in Angstrom, as in Fig. 1(b).
    r = data["r_minus_a"]
    ax_c.plot(r, data["shell_linear"], zorder=3, **LINEAR)
    for color, shell in zip(CAPACITY_BLUES, data["shells"]):
        ax_c.plot(r, shell, color=color, **blue)
    contact = DISTANCE - RADIUS
    ax_c.axvline(contact, zorder=1, **REFERENCE)
    ax_c.annotate(r"$r=d$", (contact, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -5),
                  textcoords="offset points", ha="left", va="top", fontsize=LABEL_SIZE, color=NOTE_GRAY)
    ax_c.set(xlim=(0, SHELL_XMAX), ylim=(0, 7.3), xticks=[0, 2, 4, 6], yticks=[0, 2, 4, 6])
    ax_c.set_xlabel(r"$r-a$ (Å)")
    ax_c.set_ylabel(r"$\mathrm{d}\lambda/\mathrm{d}r$ (kcal/mol/Å)")

    for ax, letter in zip((ax_a, ax_b, ax_c), "abc"):
        panel_label(ax, letter)
    return fig


@app.cell
def _():
    figure2 = cached(compute_figure2)
    return (figure2,)


@app.cell
def _(figure2, style):
    _fig = plot_figure2(figure2)
    _png = save_figure(_fig, "fig_results_capacity")
    plt.close(_fig)
    mo.image(src=str(_png), width=900)
    return


@app.function
def field_lines(ax, d, kappa, extent, color="0.3", linewidth=FINE_WIDTH, angles=range(15, 180, 15),
                axis=True, radius=RADIUS, gaps=(), gap_pad=1.6):
    """Field lines of a charge at z = d and its image kappa*q at z = -d (Angstrom).

    In the meridian plane, the field lines of charges on the z axis are
    contours of the flux function cos(theta_1) + kappa cos(theta_2), where
    theta_i is measured from the +z axis at charge i. The line that leaves the
    charge at angle theta_0 has the level cos(theta_0) + kappa. The axis
    itself is drawn as a straight line unless axis is False. Lines stop
    gap_pad points short of each text artist in gaps (e.g. contour labels);
    the axis limits and aspect must be final before the call.
    """
    z0, z1, x0, x1 = extent
    Z, X = np.meshgrid(np.linspace(z0, z1, 900), np.linspace(x0, x1, 900))
    with np.errstate(divide="ignore", invalid="ignore"):
        psi = (Z - d) / np.hypot(Z - d, X) + kappa * (Z + d) / np.hypot(Z + d, X)
    levels = np.sort(np.cos(np.deg2rad(list(angles))) + kappa)
    ax.contour(Z, X, hide_under(ax, Z, X, psi, gaps, gap_pad), levels=levels, colors=color,
               linewidths=linewidth, linestyles="solid")
    if not axis:
        return
    zz = np.linspace(z0, z1, 2000)
    zz = zz[(zz < d - radius) | (zz > d + radius)]
    zz = hide_under(ax, zz[None, :], np.zeros((1, zz.size)), zz[None, :], gaps, gap_pad)[0]
    ax.plot(zz, np.zeros_like(zz), color=color, linewidth=linewidth)


@app.function
def hide_under(ax, Z, X, F, texts, pad=1.6):
    """F with NaN under each (possibly rotated) text artist, widened by pad points."""
    F = np.array(F, dtype=float)
    if not len(texts):
        return F
    renderer = ax.figure.canvas.get_renderer()
    px = ax.figure.dpi / 72.0
    P = ax.transData.transform(np.column_stack([Z.ravel(), X.ravel()]))
    hide = np.zeros(len(P), bool)
    for t in texts:
        rotation = t.get_rotation()
        t.set_rotation(0)
        box = t.get_window_extent(renderer)
        t.set_rotation(rotation)
        c = ax.transData.transform(t.get_position())
        a = np.radians(rotation)
        u = (P[:, 0] - c[0]) * np.cos(a) + (P[:, 1] - c[1]) * np.sin(a)
        v = -(P[:, 0] - c[0]) * np.sin(a) + (P[:, 1] - c[1]) * np.cos(a)
        hide |= (np.abs(u) < box.width / 2 + pad * px) & (np.abs(v) < box.height / 2 + pad * px)
    F.ravel()[hide] = np.nan
    return F


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Figure 3. How the electrode departs from linear response in water

    Model water, $+3\to+2$, $a=3.31$ Å. Drops in $\lambda$ caused by the electrode, with the second argument
    $\kappa_{\rm im}$: the wall drop $\Delta\lambda^{\rm wall}=\lambda(\infty)-\lambda(d,0)$, the image drop
    $\Delta\lambda^{\rm image}=\lambda(d,0)-\lambda(d,-1)$, and the electrode drop
    $\Delta\lambda=\Delta\lambda^{\rm wall}+\Delta\lambda^{\rm image}$.
    (a) $\lambda$ versus $d$, stacked from the top: linear response in bulk (dashed), DSCFT in bulk $\lambda(\infty)$
    (gray dotted), next to the wall $\lambda(d,0)$ (orange), and next to the metal $\lambda(d,-1)$ (black). The bands
    between them are the saturation in bulk, $\Delta\lambda^{\rm wall}$ (gray), and $\Delta\lambda^{\rm image}$ (orange);
    each line has the color of the band below it. Band labels share one left edge and are centred between their
    two lines by the true (diagonal) distance to each.
    (b) Each drop over its linear-response value; dots mark the first 2% departure coming in from far away.
    (c) $\lambda/\lambda_{\rm lin}$ versus $d$ for $\kappa_{\rm im}=-1$ (metal, thick black), $-0.75$, $-0.5$,
    $-0.25$, and $0$ (wall, gray), colored from orange to gray, with the bulk value dotted. The ratio follows the
    share $s$ of $\lambda_{\rm lin}$ that comes from the saturated shell ($|\mathbf r-\mathbf r_{\rm ion}|<r_{\rm shell}$);
    the cell computes $s$ for every curve and a straight-line fit of $\lambda/\lambda_{\rm lin}$ against $s$.
    Every $d$ axis runs from contact to 15 Å.

    Linear references are summed over the same grid as DSCFT (`linear_total` of each reorganization). The grid error is
    largest for $\kappa_{\rm im}=0$ (first order in $1/N$) and cancels in the ratios. The bulk reference is a wall
    $50a$ away plus the analytic linear remainder; on the default grid it leaves the wall ratio about 0.0015 below 1
    at 20 Å, far below the 2% threshold. Absolute image drops quoted in the text use the ratio times the exact
    linear drop from `system.linear_response()`.
    """)
    return


@app.function
def image_drops(system, distance):
    """Wall and metal lambda, their same-grid linear partners, and the node-by-node image excess (kcal/mol).

    Returns (lam, lin, facing, far): lam and lin map 'wall'/'metal' to DSCFT and linear-response
    lambda summed over the same grid; facing and far are the DSCFT-minus-linear image drop of the
    solvent with z < d (between the ion center and the metal) and z > d.
    """
    metal = system.replace(distance=distance, image_charge_factor=METAL).reorganization()
    wall = system.replace(distance=distance, image_charge_factor=WALL).reorganization()
    lam = {"wall": wall.total, "metal": metal.total}
    lin = {"wall": wall.linear_total, "metal": metal.linear_total}
    excess = ((wall.node_contributions - wall.linear_node_contributions)
              - (metal.node_contributions - metal.linear_node_contributions))
    z = wall.frozen.z
    return lam, lin, float(excess[z < distance].sum()), float(excess[z >= distance].sum())


@app.function
def shell_share(system, distance, kappa, r_shell):
    """DSCFT and same-grid linear lambda (kcal/mol), and the share of the linear one from r < r_shell."""
    rx = system.replace(distance=distance, image_charge_factor=kappa).reorganization()
    inside = np.hypot(rx.frozen.z - distance, rx.frozen.x) < r_shell
    return rx.total, rx.linear_total, float(np.nan_to_num(rx.linear_node_contributions)[inside].sum()) / rx.linear_total


@app.function
def bulk_density_curve(system):
    """Local reorganization density (kcal/mol/Angstrom^3) versus |D_R| (C/m^2) around the ion in bulk.

    Read off the grid near a wall 20 A away, where the solvent near the ion is bulk-like, as
    system.saturation_radius() does.
    """
    rx = system.replace(distance=20.0, image_charge_factor=WALL).reorganization()
    D, w = rx.frozen.equilibrium_displacement.ravel(), rx.density().ravel()
    ok = np.isfinite(w) & (D > 0)
    D_sorted, index = np.unique(D[ok], return_index=True)
    D_curve = np.geomspace(D_sorted[0], D_sorted[-1], 2000)
    return D_curve, np.interp(np.log(D_curve), np.log(D_sorted), w[ok][index])


@app.function
def departure_distance(d, ratio, tolerance=DEPARTURE_TOL):
    """Largest d (Angstrom) at which |ratio - 1| reaches the tolerance, coming in from far away."""
    fine = np.linspace(d[0], d[-1], 20000)
    off = np.abs(PchipInterpolator(d, ratio - 1)(fine)) >= tolerance
    return float(fine[np.nonzero(off)[0].max()]) if off.any() else np.nan


@app.function
def ratio_peak(d, ratio):
    """Distance (Angstrom) and height of the maximum, from a cubic spline through the dense points."""
    from scipy.interpolate import CubicSpline

    i = int(np.argmax(ratio))
    window = slice(max(i - 6, 0), i + 7)
    spline = CubicSpline(d[window], ratio[window])
    fine = np.linspace(d[window][0], d[window][-1], 4000)
    j = int(np.argmax(spline(fine)))
    return float(fine[j]), float(spline(fine)[j])


@app.function
def compute_figure3():
    water = FE_IN_WATER
    eps_inf, eps_s = water.bulk_permittivities()

    # (a), (b) Wall, image, and electrode drops versus d (Angstrom), 0.1 A apart near the electrode.
    distances = np.round(np.r_[1.03 * RADIUS, np.arange(3.5, 6.01, 0.1), np.arange(6.4, 8.01, 0.4),
                               np.arange(9.0, 14.01, 1.0), 16.0, 18.0, D_MAX], 3)
    rows = [image_drops(water, x) for x in mo.status.progress_bar(distances, title="Fig. 3(a, b)")]
    lam = {k: np.array([r[0][k] for r in rows]) for k in ("wall", "metal")}
    lin = {k: np.array([r[1][k] for r in rows]) for k in ("wall", "metal")}
    facing, far_side = np.array([r[2] for r in rows]), np.array([r[3] for r in rows])
    in_bulk = water.replace(distance=None).reorganization()
    bulk, bulk_lin = in_bulk.total, in_bulk.linear_total
    drops = {"wall": (bulk - lam["wall"], bulk_lin - lin["wall"]),
             "image": (lam["wall"] - lam["metal"], lin["wall"] - lin["metal"]),
             "total": (bulk - lam["metal"], bulk_lin - lin["metal"])}
    ratio = {k: dscft / linear for k, (dscft, linear) in drops.items()}
    excess = {k: dscft - linear for k, (dscft, linear) in drops.items()}
    exact = {name: np.array([water.replace(distance=x, image_charge_factor=kappa).linear_response()
                             for x in distances])
             for name, kappa in (("wall", WALL), ("metal", METAL))}

    # The inner shell, from the local density versus |D_R|.
    r_onset = water.saturation_radius()
    D_onset = 3 * D_UNIT / r_onset**2
    D_curve, density_curve = bulk_density_curve(water)

    def bulk_inside(D_min):
        """Bulk lambda from solvent with |D_R| > D_min, dV = 2 pi r^3 dln|D_R|."""
        D_shell = np.geomspace(D_min, 3 * D_UNIT / RADIUS**2, 2000)
        r_shell = np.sqrt(3 * D_UNIT / D_shell)
        w_shell = np.interp(np.log(D_shell), np.log(D_curve), density_curve)
        return float(trapezoid(w_shell * 2 * np.pi * r_shell**3, np.log(D_shell)))

    v = WATER.molecular_volume_A3

    # (c) lambda over linear response from the metal to the wall, and the share s of lambda_lin
    # from the saturated shell. In bulk s = 1 - a/r_shell, since linear lambda goes as 1/a - 1/r.
    kappas = (METAL, *PARTIAL_IMAGES, WALL)
    rows = {k: np.array([shell_share(water, x, k, r_onset) for x in distances])
            for k in mo.status.progress_bar(kappas, title="Fig. 3(c)")}
    family = {k: rows[k][:, 0] / rows[k][:, 1] for k in kappas}
    share = {k: rows[k][:, 2] for k in kappas}
    s_all = np.r_[[1 - RADIUS / r_onset], np.concatenate([share[k] for k in kappas])]
    f_all = np.r_[[bulk / bulk_lin], np.concatenate([family[k] for k in kappas])]
    slope, intercept = np.polyfit(s_all, f_all, 1)
    collapse = dict(intercept=float(intercept), slope=float(slope),
                    rms=float(np.sqrt(np.mean((f_all - intercept - slope * s_all) ** 2))))

    return dict(eps=(eps_inf, eps_s), d=distances, lam=lam, lin=lin, exact=exact, bulk=bulk, bulk_lin=bulk_lin,
                family=family, share=share, bulk_share=1 - RADIUS / r_onset, collapse=collapse,
                bulk_linear=water.replace(distance=None).linear_response(), ratio=ratio, excess=excess,
                facing=facing, far=far_side,
                departure={k: departure_distance(distances, y) for k, y in ratio.items()},
                peak={k: ratio_peak(distances, ratio[k]) for k in ("image", "total")},
                D_onset=D_onset, r_onset=r_onset, D_curve=D_curve, density_curve=density_curve, v=v,
                split_bulk=(bulk_inside(D_onset), bulk - bulk_inside(D_onset)))


@app.function
def stroke_distance(ax, text, line):
    """Shortest distance (pt) from a text's box to the edge of a line's stroke."""
    pt = 72 / ax.figure.dpi
    box = np.array(text.get_window_extent().extents) * pt
    xy = ax.transData.transform(np.column_stack(line.get_data())) * pt
    dx = np.maximum(np.maximum(box[0] - xy[:, 0], 0), xy[:, 0] - box[2])
    dy = np.maximum(np.maximum(box[1] - xy[:, 1], 0), xy[:, 1] - box[3])
    return float(np.hypot(dx, dy).min() - line.get_linewidth() / 2)


@app.function
def band_label(ax, x, text, color, lower, upper, steps=8):
    """Label a band between two lines, left edge at x, equally far from both lines.

    The text starts midway between the lines at x and is moved vertically until its shortest
    (diagonal) distances to the two strokes match, so a label over a steep band clears both.
    """
    fig = ax.figure
    y0 = 0.5 * (np.interp(x, *lower.get_data()) + np.interp(x, *upper.get_data()))
    item = label(ax, x, y0, text, color)
    to_data = np.ptp(ax.get_ylim()) / (72 * ax.get_window_extent().height / fig.dpi)
    for _ in range(steps):
        fig.canvas.draw()
        below, above = stroke_distance(ax, item, lower), stroke_distance(ax, item, upper)
        item.set_position((x, item.get_position()[1] + 0.5 * (above - below) * to_data))
    return item


@app.function
def plot_figure3(data):
    fig, (ax_a, ax_b, ax_c) = three_panels()
    x, d_max = data["d"], ELECTRODE_D_AXIS
    ticks = [5, 10, 15]

    # (a) lambda versus d, stacked: saturation in bulk, then the wall and image drops.
    # Colour marks only the drops (bands); every DSCFT line is black, told apart by style:
    # bulk dotted, wall thin, metal thick. The saturation band is left white.
    fine = np.linspace(x[0], d_max, 800)
    linear_bulk, bulk = data["bulk_linear"], data["bulk"]
    wall = PchipInterpolator(x, data["lam"]["wall"])(fine)
    metal = PchipInterpolator(x, data["lam"]["metal"])(fine)
    ax_a.fill_between(fine, wall, bulk, color=DROP_COLORS["wall"], alpha=0.25, lw=0, zorder=0)
    ax_a.fill_between(fine, metal, wall, color=IMAGE_COLOR, alpha=0.18, lw=0, zorder=0)
    lines = {
        "linear": ax_a.plot(fine, np.full_like(fine, linear_bulk), zorder=2, **LINEAR)[0],
        "bulk": ax_a.plot(fine, np.full_like(fine, bulk), color="black", ls=(0, (1, 1.5)),
                          lw=CURVE_WIDTH, zorder=2)[0],
        "wall": ax_a.plot(fine, wall, color="black", lw=1.5 * THIN_WIDTH, zorder=3)[0],
        "metal": ax_a.plot(fine, metal, color="black", lw=TOTAL_WIDTH, zorder=3)[0],
    }
    ax_a.set(xlim=(x[0], d_max), ylim=(0.0, 28.4), xticks=ticks, yticks=[0, 5, 10, 15, 20, 25])
    ax_a.set_xlabel(r"$d$ (Å)")
    ax_a.set_ylabel(r"$\lambda$ (kcal/mol)")
    for text, color, lower, upper in (("saturation", "black", "bulk", "linear"),
                                      ("wall", "0.4", "wall", "bulk"),
                                      ("image", IMAGE_COLOR, "metal", "wall")):
        band_label(ax_a, BAND_LABEL_X, text, color, lines[lower], lines[upper])

    # (b) Wall, image, and electrode drops over linear response; dots at the 2% departures.
    fine = np.linspace(x[0], d_max, 800)
    ax_b.axhline(1, zorder=1, **LINEAR)
    places = {"image": (8.0, "above right"), "total": (7.0, "below left"), "wall": (6.0, "below right")}
    for key in ("wall", "image", "total"):
        y = PchipInterpolator(x, data["ratio"][key])(fine)
        ax_b.plot(fine, y, color=DROP_COLORS[key], lw=TOTAL_WIDTH if key == "total" else CURVE_WIDTH, zorder=3)
        dep = data["departure"][key]
        ax_b.plot(dep, np.interp(dep, fine, y), "o", ms=3.2, color=DROP_COLORS[key], mec="white", mew=0.5,
                  zorder=4)
        at, side = places[key]
        curve_label(ax_b, *on_curve(at, fine, y), key, DROP_COLORS[key], side=side,
                    gap={"image": 4.0, "total": 3.0, "wall": 4.5}[key])
    ax_b.set(xlim=(x[0], d_max), ylim=(0.94, 1.2), xticks=ticks)
    ax_b.set_xlabel(r"$d$ (Å)")
    ax_b.set_ylabel(r"$\Delta\lambda/\Delta\lambda_{\mathrm{lin}}$")

    # (c) lambda over linear response from the metal (thick black) to the wall (gray); the partial
    # images mix the image orange into the wall gray. The curves converge away from contact and
    # rise steeply near it, so only the two ends are labeled; the caption gives the order between.
    def image_color(kappa):
        return tuple(-kappa * np.array(to_rgb(IMAGE_COLOR)) + (1 + kappa) * np.array(to_rgb(DROP_COLORS["wall"])))

    bulk_ratio = data["bulk"] / data["bulk_lin"]
    ax_c.plot(fine, np.full_like(fine, bulk_ratio), color="black", ls=(0, (1, 1.5)), lw=CURVE_WIDTH, zorder=2)
    label(ax_c, 11.6, bulk_ratio + 0.006, "bulk", va="bottom")
    places = {METAL: (6.0, "below right", r"$\kappa_{\rm im}=-1$", 3.5), WALL: (4.35, "above", r"$0$", 4.6)}
    for kappa, ratio in data["family"].items():
        y = PchipInterpolator(x, ratio)(fine)
        color = "black" if kappa == METAL else image_color(kappa)
        ax_c.plot(fine, y, color=color, lw=TOTAL_WIDTH if kappa == METAL else CURVE_WIDTH, zorder=3)
        if kappa in places:
            at, side, text, gap = places[kappa]
            curve_label(ax_c, *on_curve(at, fine, y), text, color, side=side, gap=gap)
    ax_c.set(xlim=(x[0], d_max), ylim=(0.62, 0.86), xticks=ticks, yticks=[0.65, 0.7, 0.75, 0.8, 0.85])
    ax_c.set_xlabel(r"$d$ (Å)")
    ax_c.set_ylabel(r"$\lambda/\lambda_{\mathrm{lin}}$")

    for ax, letter in zip((ax_a, ax_b, ax_c), "abc"):
        panel_label(ax, letter)
    return fig


@app.cell
def _():
    figure3 = cached(compute_figure3)
    return (figure3,)


@app.cell
def _(figure3, style):
    _fig = plot_figure3(figure3)
    _png = save_figure(_fig, "fig_results_electrode_water")
    plt.close(_fig)
    mo.image(src=str(_png), width=900)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Figure 4. The shell radius sets where the electrode departs

    $+3\to+2$ unless stated, $a=3.31$ Å, drops as in Fig. 3.
    (a) Electrode drop over linear response, $\Delta\lambda/\Delta\lambda_{\rm lin}$, in model water,
    $+1\to0$ to $+4\to+3$.
    (b) The same for $+3\to+2$ in the Fig. 2 liquids
    ($\varepsilon_\infty=1.8$, $\varepsilon_{\rm s}=8$, $\bar\mu/v=0.1$ to $0.8$ C/m$^2$).
    (c) The distance at which each ratio first departs from 1 by 2%, coming in from far away, against $r_{\rm shell}$
    (Fig. 3), for every system with an inner shell; the $0.8$ C/m$^2$ liquid and $+1\to0$ have none. Dotted lines are
    least-squares fits through the origin. The wall ratio of the two thinnest shells never reaches 2%: their
    departure would lie at $d<a$ (shaded). Each sweep runs to 40 Å, so every 2% crossing is bracketed.
    """)
    return


@app.function
def compute_figure4():
    systems = {
        f"cap{c:g}": FE_IN_WATER.replace(
            solvents=[components.Solvent.from_permittivities(1.8, 8.0, c, TEMPERATURE)])
        for c in DEPARTURE_CAPACITIES
    }
    systems.update({f"water{q}": FE_IN_WATER.replace(**couple(q, q - 1)) for q in (1, 2, 3, 4)})
    distances = np.round(np.r_[1.03 * RADIUS, np.arange(3.6, 8.01, 0.2), np.arange(9.0, 14.01, 1.0),
                               16.0, 18.0, 20.0, 22.0, 25.0, 28.0, 32.0, 36.0, 40.0], 3)
    out = {}
    for name, system in mo.status.progress_bar(list(systems.items()), title="Fig. 4"):
        rows = [image_drops(system, x) for x in distances]
        lam = {k: np.array([row[0][k] for row in rows]) for k in ("wall", "metal")}
        lin = {k: np.array([row[1][k] for row in rows]) for k in ("wall", "metal")}
        in_bulk = system.replace(distance=None).reorganization()
        bulk, bulk_lin = in_bulk.total, in_bulk.linear_total
        ratio = {"wall": (bulk - lam["wall"]) / (bulk_lin - lin["wall"]),
                 "image": (lam["wall"] - lam["metal"]) / (lin["wall"] - lin["metal"]),
                 "total": (bulk - lam["metal"]) / (bulk_lin - lin["metal"])}
        r_shell = system.saturation_radius()
        out[name] = dict(d=distances, ratio=ratio, r_shell=np.inf if r_shell is None else r_shell,
                         departure={k: departure_distance(distances, y) for k, y in ratio.items()},
                         peak={k: ratio_peak(distances, ratio[k]) for k in ("image", "total")})
    shells = [k for k, v in out.items() if np.isfinite(v["r_shell"])]
    fits = {}
    for key in ("wall", "image", "total"):
        pairs = [(out[k]["r_shell"], out[k]["departure"][key]) for k in shells if np.isfinite(out[k]["departure"][key])]
        r, y = np.array(pairs).T
        fits[key] = float(np.sum(r * y) / np.sum(r**2))
    tail = float(np.median([(out[k]["ratio"]["image"][-1] - 1) * (distances[-1] / out[k]["r_shell"]) ** 3
                            for k in shells]))
    return dict(systems=out, shells=shells, fits=fits, tail=tail)


@app.function
def plot_figure4(data):
    fig, (ax_a, ax_b, ax_c) = three_panels()
    S = data["systems"]
    caps = [f"cap{c:g}" for c in DEPARTURE_CAPACITIES]
    charges = ["water1", "water2", "water3", "water4"]
    colors = {**dict(zip(caps, CAPACITY_BLUES)), **{f"water{q}": CHARGE_COLORS[q] for q in (1, 2, 3, 4)}}

    def ratio_panel(ax, names, labels):
        ax.axhline(1, zorder=1, **LINEAR)
        for name, text in zip(names, labels):
            d, y = S[name]["d"], S[name]["ratio"]["total"]
            fine = np.linspace(d[0], D_MAX, 800)
            ax.plot(fine, PchipInterpolator(d, y)(fine), color=colors[name], zorder=3, label=text)
        ax.set(xlim=(S[names[0]]["d"][0], D_MAX), ylim=(0.8, 1.1), xticks=[5, 10, 15, 20],
               yticks=[0.8, 0.9, 1.0, 1.1])
        ax.set_xlabel(r"$d$ (Å)")

    def legend(ax, title):
        # Highest value on top, as in Fig. 2.
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], loc="lower right", title=title, title_fontsize=LABEL_SIZE,
                  handlelength=1.6, borderaxespad=0.7, labelspacing=0.25, handletextpad=0.5)

    # (a) Reactant charge in water; (b) dipole density at fixed permittivities.
    ratio_panel(ax_a, charges, [r"$+1\to0$", r"$+2\to+1$", r"$+3\to+2$", r"$+4\to+3$"])
    legend(ax_a, "water")
    ax_a.set_ylabel(r"$\Delta\lambda/\Delta\lambda_{\mathrm{lin}}$")
    ratio_panel(ax_b, caps, [f"{round(c * DEBYE_PER_A3, 1):g}" for c in DEPARTURE_CAPACITIES])
    legend(ax_b, r"$\bar\mu/v$ (C/m$^2$)")

    # (c) Departure distances of the wall, image, and electrode drops versus r_shell.
    xlim, ylim = (3.4, 8.2), (0.0, 16.5)
    xx = np.linspace(*xlim, 10)
    ax_c.axhspan(0, RADIUS, color="0.94", lw=0, zorder=0)
    label(ax_c, xlim[1] - 0.25, RADIUS / 2, r"$d<a$", NOTE_GRAY, ha="right")
    places = {"image": (4.6, "above left"), "total": (6.9, "below right"), "wall": (7.0, "above left")}
    for key in ("image", "total", "wall"):
        k = data["fits"][key]
        ax_c.plot(xx, k * xx, color=DROP_COLORS[key], lw=THIN_WIDTH, ls=(0, (1, 1.5)), zorder=1)
        for name in caps + charges:
            y = S[name]["departure"][key]
            if name in data["shells"] and np.isfinite(y):
                water_like = name in charges
                ax_c.plot(S[name]["r_shell"], y, "s" if water_like else "o", color=DROP_COLORS[key], ms=3.6,
                          mfc="white" if water_like else DROP_COLORS[key], zorder=3)
        at, side = places[key]
        curve_label(ax_c, at, k * at, key, DROP_COLORS[key], side=side, gap=4.0)
    ax_c.set(xlim=xlim, ylim=ylim, xticks=[4, 5, 6, 7, 8], yticks=[0, 5, 10, 15])
    ax_c.set_xlabel(r"$r_{\mathrm{shell}}$ (Å)")
    ax_c.set_ylabel("departure distance (Å)")

    for ax, letter in zip((ax_a, ax_b, ax_c), "abc"):
        panel_label(ax, letter)
    return fig


@app.cell
def _():
    figure4 = cached(compute_figure4)
    return (figure4,)


@app.cell
def _(figure4, style):
    _fig = plot_figure4(figure4)
    _png = save_figure(_fig, "fig_results_electrode_shell")
    plt.close(_fig)
    mo.image(src=str(_png), width=900)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Figure 5. Nonpolar mixtures: composition-only reorganization

    $\bar\mu_{\rm A}=\bar\mu_{\rm B}=0$, $v_{\rm A}=v_{\rm B}=70$ Å$^3$, $\alpha_{\rm B}=4$ Å$^3$;
    $+3\to+2$, $a=3.31$ Å, $d=5$ Å, metal.
    (a) $\lambda$ for five polarizability contrasts. (b) Cavity-surface A fraction in the R and P
    equilibria at $\alpha_{\rm A}/\alpha_{\rm B}=1.1$; the shaded mismatch is the composition change
    the solvent must make on reduction. (c) Signed terms at the same contrast,
    with endpoint guides whose prefactors come from the pure-solvent fields alone.
    """)
    return


@app.function
def nonpolar_pair(ratio):
    """Solvents A and B with no permanent dipole, equal volumes, alpha_A/alpha_B = ratio."""
    return [components.Solvent(name="A", dipole_moment=0.0, molecular_volume=70.0, polarizability=4.0 * ratio),
            components.Solvent(name="B", dipole_moment=0.0, molecular_volume=70.0, polarizability=4.0)]


@app.function
def endpoint_prefactor(pair, pure):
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
    system = FE_IN_WATER.replace(solvents=pair, volume_fractions=fractions, grid=400)
    states = [system.equilibrium(ion) for ion in (FE3, FE2)]
    u = [0.5 * beta * delta_alpha * (s.equilibrium_field_V_per_A * 1e10) ** 2 for s in states]
    return float(np.sum((h(u[0]) - h(u[1])) * states[0].node_volumes)
                 / (KCAL_BETA * pair[0].molecular_volume_A3))


@app.function
def compute_figure5():
    ratios = (1.0, 1.05, 1.10, 1.15, 1.20)
    phi = np.r_[0.0, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, np.linspace(0.1, 1.0, 19)]
    lam = {}
    for ratio in mo.status.progress_bar(ratios, title="Fig. 5(a)"):
        mixture = FE_IN_WATER.replace(solvents=nonpolar_pair(ratio), volume_fractions=[0.5, 0.5],
                                      grid=MIXTURE_GRID)
        reorganizations = [mixture.replace(volume_fractions=[x, 1 - x]).reorganization() for x in phi]
        lam[ratio] = np.array([rx.total for rx in reorganizations])
        if ratio == 1.10:
            # Keep this contrast's terms and surface compositions for panels (b) and (c).
            decomposition = {k: np.array([rx.terms[k] for rx in reorganizations]) for k in TERMS}
            decomposition["total"] = lam[ratio]
            surface_R = np.array([rx.frozen.surface_average("A") for rx in reorganizations])
            surface_P = np.array([rx.product.surface_average("A") for rx in reorganizations])
    pair = nonpolar_pair(1.10)
    guides = dict(C0=endpoint_prefactor(pair, "B"), C1=endpoint_prefactor(pair, "A"))
    return dict(ratios=ratios, phi=phi, lam=lam, surface_R=surface_R,
                surface_P=surface_P, decomposition=decomposition, guides=guides)


@app.function
def plot_figure5(data):
    fig, (ax_a, ax_b, ax_c) = three_panels()
    phi = data["phi"]
    fine = np.linspace(0, 1, 401)

    def smooth(values):
        # Monotone cubic interpolation between computed compositions.
        from scipy.interpolate import PchipInterpolator
        return PchipInterpolator(phi, values)(fine)

    # (a) Total reorganization for five contrasts; each label just above-right of its peak.
    ax_a.axhline(0, **BASELINE)
    # alpha_A = alpha_B is the linear-response reference (lambda_lin = 0), drawn in its usual style.
    for ratio, color in zip(data["ratios"], [None, *CONTRAST_GREENS]):
        style = LINEAR if ratio == 1.0 else dict(color=color)
        ax_a.plot(fine, smooth(data["lam"][ratio]), **style)
    for ratio, color in zip(data["ratios"][1:], CONTRAST_GREENS):
        values = smooth(data["lam"][ratio])
        i = np.argmax(values)
        # Above each peak; the two sharpest peaks take the label up-right, clear of the axis
        # and of the next curve's rising edge.
        side = "above right" if ratio >= 1.15 else "above"
        curve_label(ax_a, fine[i], values[i], f"{ratio:.2f}", color, side=side)
    curve_label(ax_a, 0.05, 0.0, r"$1.00$, linear response", side="below", ha="left")
    label(ax_a, 0.96, 0.725, r"$\alpha_{\mathrm{A}}/\alpha_{\mathrm{B}}$", NOTE_GRAY, ha="right", va="top")
    ax_a.set(xlim=(0, 1), ylim=(-0.15, 0.77))
    ax_a.set_xlabel(r"$\varphi_{\mathrm{A}}^{\infty}$")
    ax_a.set_ylabel(r"$\lambda$ (kcal/mol)")

    # (b) Preferential solvation at the cavity surface; the shading is the mismatch.
    surface_R, surface_P = smooth(data["surface_R"]), smooth(data["surface_P"])
    ax_b.fill_between(fine, surface_P, surface_R, color="0.9", lw=0, zorder=0)
    ax_b.plot([0, 1], [0, 1], **REFERENCE)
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
                  rotation_mode="anchor", ha="center", va="top", fontsize=LABEL_SIZE, color=NOTE_GRAY)
    ax_b.set_xlabel(r"$\varphi_{\mathrm{A}}^{\infty}$")
    ax_b.set_ylabel(r"$\langle\varphi_{\mathrm{A}}\rangle_{\mathrm{surface}}$")

    # (c) Signed terms and endpoint guides (lambda_t = lambda_or = 0 here).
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
    guide = {**REFERENCE, "color": mix}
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
    figure5 = cached(compute_figure5)
    return (figure5,)


@app.cell
def _(figure5, style):
    _fig = plot_figure5(figure5)
    _png = save_figure(_fig, "fig_results_nonpolar")
    plt.close(_fig)
    mo.image(src=str(_png), width=900)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Figure 6. Water–methanol: comparison with MD and the composition of $\lambda$

    Drawn as two one-row figures, `fig_results_water_methanol` with (a)-(c) below and
    `fig_results_methanol_wells` with (d)-(f) below, labeled (a)-(c) in that figure.

    Fe$^{3+}$/Fe$^{2+}$ with $a=3.31$ Å, $d=5$ Å, metal. Methanol has $\bar\mu=1.70$ D,
    $v=67.3$ Å$^3$, and $\alpha=3.29$ Å$^3$.
    (a) MD snapshots from `paper_figures/data/md_snapshot.png`: the simulation cell, the electrode
    surface beneath the ion, and the Fe$^{3+}$ first solvation shell. The image fills the plot-frame
    height at its own aspect ratio, right-aligned with the frame; without the file a placeholder is drawn.
    (b) $f(\varphi_{\mathrm w}^{\infty})=[\lambda(\varphi_{\mathrm w}^{\infty})-\lambda(0)]/[\lambda(1)-\lambda(0)]$ for the DSCFT symmetric
    directional mean, linear response of a homogeneous mixture (Clausius-Mossotti and Onsager mixing
    rules applied to the DSCFT permittivities of the pure liquids), and MD.
    (c) Signed terms of $\lambda$ for Fe$^{3+}\to$Fe$^{2+}$, from pure methanol. Below
    $\varphi_{\mathrm w}^{\infty}\approx0.01$ the terms change over many decades of $\varphi_{\mathrm w}^{\infty}$, which a linear
    axis shows as a nearly vertical rise at the left edge.
    (d)-(f) Pure methanol, gap $\Delta E=E(\mathrm{Fe}^{3+})-E(\mathrm{Fe}^{2+})$ as in the manuscript.
    (d) Free-energy wells $G/k_{\mathrm B}T=-\ln P(\Delta E)$ of the two charge states against
    $\delta\Delta E/\sqrt{2k_{\mathrm B}T\lambda}$, each method on its own $\lambda$; linear response is $x^2/2$.
    MD: endpoint-window histograms from `paper_figures/data/md_fe_methanol_gap.csv`, 0.125-sigma bins,
    three replicas. DSCFT: `system.free_energy_curves` with the solvent charge from 4.5 to 1.0 (141 points).
    (e) The wells minus the linear-response well. (f) Variance estimate $\beta\langle(\delta\Delta E)^2\rangle_\xi/2\lambda$
    in the five charging windows; for DSCFT $|d\Delta E/d\zeta|/2\lambda$, the inverse curvature of the wells.
    """)
    return


@app.function
def mixing_rule_shape(phi_w):
    """Normalized linear-response lambda of a homogeneous water-methanol mixture.

    Clausius-Mossotti mixing for eps_inf and Onsager mixing for eps_s (Zhuang and
    Wang 2016, Eqs. 23-25), applied to the DSCFT bulk permittivities of pure water
    and pure methanol. Normalizing removes the geometry factor of lambda_lin, so
    only the Pekar factor 1/eps_inf - 1/eps_s remains.
    """
    phi_w = np.asarray(phi_w, dtype=float)
    ends = [physics.bulk_dielectric_constants([s], [1.0], TEMPERATURE) for s in (METHANOL, WATER)]
    eps_inf, eps_s = (np.array(v) for v in zip(*ends))  # methanol, water
    mix_inf, mix_s = physics.mixing_rule_permittivities(eps_inf, eps_s, np.stack([1 - phi_w, phi_w], axis=-1))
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
def read_md_gap():
    """Pure-methanol MD energy gaps (see the file header): window statistics and endpoint histograms.

    Returns windows[(replica, xi)] = (mean, std, var) and hist[(replica, xi)] = (z, density),
    with the manuscript gap DeltaE = E(Fe3+) - E(Fe2+) and ion charge (2 + xi) e.
    """
    windows, hist = {}, {}
    text = (DATA / "md_fe_methanol_gap.csv").read_text().splitlines()
    for line in text:
        if not line or line.startswith("#") or line.startswith("kind"):
            continue
        kind, replica, xi, z, density, mean, std, var = line.split(",")
        key = (int(replica), float(xi))
        if kind == "window":
            windows[key] = (float(mean), float(std), float(var))
        else:
            hist.setdefault(key, []).append((float(z), float(density)))
    hist = {k: tuple(np.array(sorted(v)).T) for k, v in hist.items()}
    return dict(windows=windows, hist=hist)


@app.function
def md_gap_wells(gap, lam, xmax=3.0):
    """MD free-energy wells -ln P in the two endpoint windows on the axis dDeltaE/sqrt(2 kT lambda).

    Each replica's histogram is converted with its own standard deviation, recentred at the vertex
    of a quadratic fitted within 2.5 kT of its minimum, and the three replicas are averaged bin by
    bin (mean and standard error). lambda is the MD slope estimate for the same liquid.
    """
    width = np.sqrt(2 * lam / KCAL_BETA)
    wells = {}
    for xi, state in ((1.0, "Fe3"), (0.0, "Fe2")):
        xs, ys = [], []
        for replica in (1, 2, 3):
            z, density = gap["hist"][(replica, xi)]
            x = z * gap["windows"][(replica, xi)][1] / width
            with np.errstate(divide="ignore"):
                y = -np.log(density)
            near = np.isfinite(y) & (y < np.min(y[np.isfinite(y)]) + 2.5)
            c = np.polyfit(x[near], y[near], 2)
            x0 = -c[1] / (2 * c[0])
            xs.append(x - x0)
            ys.append(y - np.polyval(c, x0))
        xs, ys = np.array(xs), np.array(ys)
        keep = np.all(np.isfinite(ys), axis=0) & (np.abs(xs.mean(0)) <= xmax)
        wells[state] = (xs.mean(0)[keep], ys.mean(0)[keep], ys.std(0, ddof=1)[keep] / np.sqrt(3))
    return wells


@app.function
def md_gap_variance(gap, lam):
    """Variance estimate beta <(dDeltaE)^2>_xi / 2 in each window, divided by lambda (mean and SE)."""
    xi = np.array(sorted({k[1] for k in gap["windows"]}))
    ratio = np.array([[gap["windows"][(r, x)][2] * KCAL_BETA / 2 / lam for r in (1, 2, 3)] for x in xi])
    return 2 + xi, ratio.mean(1), ratio.std(1, ddof=1) / np.sqrt(3)


@app.function
def dscft_gap_wells(zeta, g3, g2):
    """DSCFT diabatic wells along the manuscript gap, and the variance estimate along the charging path.

    At each zeta the solvent is equilibrated to charge 3 - zeta; g3 and g2 are the Fe3+ and Fe2+ free
    energies in that frozen solvent (zero at their own equilibria), so DeltaE = g3 - g2. Along this
    path dG/dDeltaE equals the coupling parameter, so the curvature of either well is
    1/|dDeltaE/dzeta| and the variance estimate is beta <(dDeltaE)^2>/2 = |dDeltaE/dzeta|/2.
    """
    gap = g3 - g2
    lam = 0.5 * (np.interp(1.0, zeta, g3) + np.interp(0.0, zeta, g2))
    width = np.sqrt(2 * lam / KCAL_BETA)
    x3 = (gap - np.interp(0.0, zeta, gap)) / width
    x2 = (gap - np.interp(1.0, zeta, gap)) / width
    charge = 3 - zeta
    ratio = np.abs(np.gradient(gap, zeta)) / (2 * lam)
    on_path = (charge <= 3 + 1e-9) & (charge >= 2 - 1e-9)
    return dict(x3=x3, y3=g3 * KCAL_BETA, x2=x2, y2=g2 * KCAL_BETA, lam=lam, charge=charge[on_path],
                ratio=ratio[on_path])


@app.function
def compute_figure6():
    water_methanol = FE_IN_WATER.replace(solvents=[WATER, METHANOL], volume_fractions=[0.5, 0.5],
                                         grid=MIXTURE_GRID)
    # Quarter-decade steps below 1% water, where the reactant shell hydrates.
    phi = np.unique(np.r_[0.0, np.geomspace(1e-9, 1e-2, 29), np.linspace(0.02, 1.0, 50)])
    reduction, oxidation, surface3, surface2 = [], [], [], []
    for x in mo.status.progress_bar(phi, title="Fig. 6"):
        mixture = water_methanol.replace(volume_fractions=[x, 1 - x])
        red = mixture.reorganization()
        reduction.append({**red.terms, "total": red.total})
        oxidation.append(mixture.reversed().reorganization().total)
        surface3.append(red.frozen.surface_average(WATER))  # Fe3+ equilibrium composition
        surface2.append(red.product.surface_average(WATER))  # Fe2+ equilibrium composition
    reduction = {k: np.array([r[k] for r in reduction]) for k in (*TERMS, "total")}
    symmetric = 0.5 * (reduction["total"] + np.array(oxidation))
    f_dscft = (symmetric - symmetric[0]) / (symmetric[-1] - symmetric[0])
    md = read_md()
    # (d)-(f): pure-methanol diabatic wells. The solvent charge runs from 4.5 to 1.0 so that both
    # sides of each well reach three linear-response widths on the gap axis.
    curves = FE_IN_WATER.replace(solvents=[METHANOL]).free_energy_curves(np.linspace(-1.5, 2.0, 141))
    gap = read_md_gap()
    return dict(phi=phi, reduction=reduction, oxidation=np.array(oxidation), symmetric=symmetric,
                f_dscft=f_dscft, surface3=np.array(surface3), surface2=np.array(surface2), md=md,
                wells=dscft_gap_wells(curves.zeta, curves.G_R, curves.G_P), md_gap=gap)


@app.function
def plot_figure6(data):
    """Two one-row figures: (a)-(c) the composition comparison, then (a)-(c) the pure-methanol wells.

    Inside this function the second figure's panels keep the names ax_d, ax_e, ax_f.
    """
    fig, (ax_a, ax_b, ax_c) = three_panels()
    fig_wells, (ax_d, ax_e, ax_f) = three_panels()
    height = fig.get_figheight()
    phi = data["phi"]
    frame_left = ax_a.get_position().x0  # plot-frame column, before the image widens (a)

    # (a) MD snapshots, or a placeholder until the image exists.
    snapshot = DATA / "md_snapshot.png"
    if snapshot.exists():
        # The image fills the plot frame's height, so its top, bottom, and right edges line up
        # with the frames of (b) and (c). Its width follows from the
        # aspect ratio, and it extends left of the frame into the tick-label room.
        image = plt.imread(snapshot)[..., :3]
        frame = ax_a.get_position()
        right, tall = frame.x1 * FIG_WIDTH, frame.height * height
        left = right - tall * image.shape[1] / image.shape[0]
        ax_a.set_position([left / FIG_WIDTH, frame.y0, (right - left) / FIG_WIDTH, frame.height])
        ax_a.imshow(image)
        ax_a.set_axis_off()
    else:
        ax_a.set(xticks=[], yticks=[])
        for spine in ax_a.spines.values():
            spine.set(color="0.6", linestyle=(0, (3, 2)))
        ax_a.text(0.5, 0.5, "MD snapshots\n(placeholder)", transform=ax_a.transAxes, ha="center",
                  va="center", color="0.45", fontsize=8)

    from matplotlib.colors import to_rgb
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    # MD points: the same open ring in every panel, with semi-transparent error bars of its color.
    def ring(color):
        return dict(ls="none", marker="o", ms=3.4, mfc="none", mec=(*to_rgb(color), 0.8), mew=THIN_WIDTH)

    def md_points(ax, x, y, err, color, **kwargs):
        ax.errorbar(x, y, yerr=err, ecolor=(*to_rgb(color), 0.45), elinewidth=THIN_WIDTH, capsize=0,
                    **ring(color), **kwargs)

    # (b) Normalized composition dependence: DSCFT solid (navy, the only colored curve here),
    # linear response with mixing rules dashed, MD points.
    md = data["md"]
    grid = np.linspace(0, 1, 501)
    linear = mixing_rule_shape(grid)
    navy = plt.cm.Blues(0.95)
    ax_b.plot(grid, linear, **LINEAR, zorder=2)
    ax_b.plot(phi, data["f_dscft"], color=navy, zorder=3)
    md_points(ax_b, md["phi_w"], md["f"], md["f_se"], "black", zorder=5)
    curve_label(ax_b, *on_curve(0.3, phi, data["f_dscft"]), "DSCFT", navy, side="above")
    curve_label(ax_b, md["phi_w"][1], md["f"][1], "MD", side="right", gap=5)
    curve_label(ax_b, *on_curve(0.45, grid, linear), "linear response", side="below right")
    # (b) and (c) share a margin at both ends, so the steep rise near phi_w = 0 clears the frame.
    ax_b.set(xlim=(-0.02, 1.02), ylim=(0, 1.13), xticks=np.linspace(0, 1, 6))
    ax_b.set_xlabel(r"$\varphi_{\mathrm{w}}^{\infty}$")
    ax_b.set_ylabel(r"Normalized $\lambda$")

    # (c) Signed terms, Fe3+ -> Fe2+, from pure methanol. Below phi_w ~ 0.01
    # the terms change over many decades, which shows as a nearly vertical rise.
    red = data["reduction"]
    ax_c.axhline(0, **BASELINE)
    for name in TERMS:
        ax_c.plot(phi, red[name], color=COMPONENT_COLORS[name], ls=COMPONENT_DASH, lw=COMPONENT_WIDTH)
    ax_c.plot(phi, red["total"], color="black", lw=TOTAL_WIDTH)
    # Positive terms labeled above their curves, negative ones below.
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

    # Second figure, (d)-(f) here: pure methanol, the free-energy wells of the two charge states along the energy gap,
    # each method measured in its own linear-response width sqrt(2 kT lambda). MD markers are
    # thin open rings drawn under the curves; every 0.125-sigma histogram bin is shown.
    dscft, gap = data["wells"], data["md_gap"]
    lam_md = float(md["lambda_kcal_mol"][0])  # pure methanol
    md_wells = md_gap_wells(gap, lam_md)
    x = np.linspace(-3.0, 3.0, 301)
    colors = {"3": CHARGE_COLORS[3], "2": CHARGE_COLORS[2]}

    def dscft_well(k):
        order = np.argsort(dscft["x" + k])
        return np.interp(x, dscft["x" + k][order], dscft["y" + k][order])

    # (d) The wells themselves, with the linear-response parabola x^2/2 common to every linear model.
    ax_d.plot(x, x**2 / 2, **LINEAR, zorder=4)
    for k in "32":
        xm, ym, _ = md_wells["Fe" + k]
        ax_d.plot(xm, ym, zorder=3, **ring(colors[k]))
        ax_d.plot(x, dscft_well(k), color=colors[k], zorder=6)
    ax_d.set(xlim=(-3.3, 3.3), ylim=(0, 6), xticks=[-3, 0, 3], yticks=[0, 2, 4, 6])
    ax_d.set_xlabel(r"$\delta\Delta E/\sqrt{2k_{\mathrm{B}}T\lambda}$")
    ax_d.set_ylabel(r"$G/k_{\mathrm{B}}T=-\ln P(\Delta E)$")
    key = [Line2D([], [], color="black"), Line2D([], [], **ring("black")), Line2D([], [], **LINEAR)]
    ax_d.legend(key, ["DSCFT", "MD", "linear response"], loc="upper center", frameon=False, fontsize=LABEL_SIZE,
                handlelength=2.0, borderaxespad=0.6, labelspacing=0.3)
    # Fe3+ inside its steep left branch, Fe2+ outside its shallow right branch.
    left, right = x < 0, x > 0
    curve_label(ax_d, float(np.interp(3.5, dscft_well("3")[left][::-1], x[left][::-1])), 3.5, r"Fe$^{3+}$",
                colors["3"], side="right", gap=5)
    curve_label(ax_d, float(np.interp(1.1, dscft_well("2")[right], x[right])), 1.1, r"Fe$^{2+}$", colors["2"],
                side="below right", gap=7)

    # (e) The same wells minus the linear-response parabola, G_lin/kT = x^2/2.
    ax_e.plot([-3.0, 3.0], [0, 0], **LINEAR, zorder=4)
    for k in "32":
        xm, ym, se = md_wells["Fe" + k]
        md_points(ax_e, xm, ym - xm**2 / 2, se, colors[k], zorder=3)
        ax_e.plot(x, dscft_well(k) - x**2 / 2, color=colors[k], zorder=6)
    ax_e.set(xlim=(-3.3, 3.3), ylim=(-1.2, 1.5), xticks=[-3, 0, 3])
    ax_e.set_xlabel(r"$\delta\Delta E/\sqrt{2k_{\mathrm{B}}T\lambda}$")
    ax_e.set_ylabel(r"$(G-G_{\mathrm{lin}})/k_{\mathrm{B}}T$")
    x3, x2 = -2.25, 2.3
    curve_label(ax_e, x3, float(np.interp(x3, x, dscft_well("3"))) - x3**2 / 2, r"Fe$^{3+}$", colors["3"],
                side="above right", gap=6)
    curve_label(ax_e, x2, float(np.interp(x2, x, dscft_well("2"))) - x2**2 / 2, r"Fe$^{2+}$", colors["2"],
                side="below left", gap=5)

    # (f) The variance estimate in each charging window, in units of lambda; colors run from
    # Fe3+ (green, q = 3) to Fe2+ (orange, q = 2).
    c3, c2 = np.array(to_rgb(colors["3"])), np.array(to_rgb(colors["2"]))

    def mix(q):
        t = np.clip(3 - q, 0, 1)
        return tuple((1 - t) * c3 + t * c2)

    ax_f.axhline(1, **LINEAR, zorder=2)
    q, r = dscft["charge"], dscft["ratio"]
    segments = np.stack([np.column_stack([q[:-1], r[:-1]]), np.column_stack([q[1:], r[1:]])], axis=1)
    ax_f.add_collection(LineCollection(segments, colors=[mix(v) for v in 0.5 * (q[:-1] + q[1:])],
                                       linewidth=CURVE_WIDTH, zorder=5))
    qm, rm, se = md_gap_variance(gap, lam_md)
    for qq, rr, ee in zip(qm, rm, se):
        md_points(ax_f, [qq], [rr], [ee], mix(qq), zorder=4)
    ax_f.set(xlim=(3.04, 1.96), ylim=(0.78, 1.25), xticks=[3, 2.75, 2.5, 2.25, 2])
    ax_f.set_xticklabels(["3", "2.75", "2.5", "2.25", "2"])
    ax_f.set_xlabel(r"ion charge $q_\xi$ ($e$)")
    ax_f.set_ylabel(r"$\beta\langle(\delta\Delta E)^2\rangle_\xi/2\lambda$")
    i3, i2 = int(np.argmax(qm)), int(np.argmin(qm))
    ax_f.annotate(r"Fe$^{3+}$", (qm[i3], rm[i3]), xytext=(2, 8), textcoords="offset points", color=colors["3"],
                  ha="left", va="bottom", fontsize=LABEL_SIZE)
    ax_f.annotate(r"Fe$^{2+}$", (qm[i2], rm[i2] - se[i2]), xytext=(-1, -5), textcoords="offset points",
                  color=colors["2"], ha="right", va="top", fontsize=LABEL_SIZE)

    # Label (a) stays 0.46 inches left of the plot-frame column, as in the other figures.
    panel_label(ax_a, "a", inset=0.46 - (frame_left - ax_a.get_position().x0) * FIG_WIDTH)
    for ax, letter in zip((ax_b, ax_c, ax_d, ax_e, ax_f), "bcabc"):
        panel_label(ax, letter)
    return fig, fig_wells


@app.cell
def _():
    figure6 = cached(compute_figure6)
    return (figure6,)


@app.cell
def _(figure6, style):
    _figs = plot_figure6(figure6)
    _pngs = [save_figure(_f, _stem) for _f, _stem in
             zip(_figs, ("fig_results_water_methanol", "fig_results_methanol_wells"))]
    for _f in _figs:
        plt.close(_f)
    mo.vstack([mo.image(src=str(_p), width=900) for _p in _pngs])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Appendix figures

    **Grid convergence** (`fig_appendix_convergence_compact`). Fe$^{3+}\to$Fe$^{2+}$, $a=3.31$ Å, metal,
    $T=300$ K, on $N\times N$ grids from 10 to 800. For $\lambda$ and each term, $\lambda(\infty)$ is the
    least-squares fit of $\lambda(N)=\lambda(\infty)+c/(N-1)^2$ to $N=400$, 600, and 800.
    (a) $\lambda$ and its terms over their own $\lambda(\infty)$, equal-volume water-methanol at $d=5$ Å.
    (b) Their relative errors, with an $N^{-2}$ guide. (c) Relative error of $\lambda$ at $d=5$ Å for several
    water volume fractions. (d) Relative error in pure water for several $d$. Gray bands: $N=160$ and 200.
    The errors at $N=160$ (every composition) and $N=200$ (every distance) quoted in the appendix use the
    Richardson value from $N=400$ and 800 as $\lambda(\infty)$.

    **Volume equilibration** (`fig_md_volume_equilibration`). The 36 z-only NPT runs of the V3 MD set in
    `paper_figures/data/md_fe_npt_box_height.csv.gz`: each run's cell volume over its own mean during
    1.5-3 ns (gray), every 1 ps sample, colored by $\varphi_{\rm w}^{\infty}$.
    """)
    return


@app.function
def compute_convergence():
    grids = CONVERGENCE_GRIDS
    mixture = FE_IN_WATER.replace(solvents=[WATER, METHANOL], volume_fractions=[0.5, 0.5])

    def composition(phi):
        """Water-methanol at d = 5 A; the endpoints are the pure liquids."""
        if phi == 1.0:
            return FE_IN_WATER
        if phi == 0.0:
            return FE_IN_WATER.replace(solvents=[METHANOL])
        return mixture.replace(volume_fractions=[phi, 1 - phi])

    solved = {}

    def solve(key, system, n):
        """lambda and its terms on an N x N grid, each system and grid solved once."""
        if (key, n) not in solved:
            rx = system.replace(grid=n).reorganization()
            solved[(key, n)] = {"total": rx.total, **{k: rx.terms[k] for k in TERMS}}
        return solved[(key, n)]

    # (a), (b) The equal-volume mixture: lambda and every term.
    terms = {k: np.array([solve(("phi", 0.5), mixture, n)[k] for n in grids]) for k in ("total", *TERMS)}
    # (c), (d) lambda versus N for several compositions and distances.
    phi_curves = {
        phi: np.array([solve(("phi", phi), composition(phi), n)["total"] for n in grids])
        for phi in mo.status.progress_bar(CONVERGENCE_FRACTIONS, title="Convergence (c)")
    }
    d_curves = {
        x: np.array([solve(("d", x), FE_IN_WATER.replace(distance=x * RADIUS), n)["total"] for n in grids])
        for x in mo.status.progress_bar(CONVERGENCE_D_OVER_A, title="Convergence (d)")
    }
    # Numbers quoted in the appendix: every composition at N = 160 and every distance at N = 200.
    at160 = {phi: [solve(("phi", phi), composition(phi), n)["total"] for n in (160, 400, 800)]
             for phi in mo.status.progress_bar(CONVERGENCE_TABLE_FRACTIONS, title="Convergence, N = 160")}
    at200 = {x: [solve(("d", x), FE_IN_WATER.replace(distance=x * RADIUS), n)["total"] for n in (200, 400, 800)]
             for x in CONVERGENCE_D_OVER_A}
    return dict(grids=np.array(grids), terms=terms, phi_curves=phi_curves, d_curves=d_curves,
                at160=at160, at200=at200)


@app.function
def extrapolate_grid(grids, values):
    """lambda(infinity) from lambda(N) = lambda(inf) + c/(N-1)^2 fitted to the three finest grids."""
    h2 = 1.0 / (np.asarray(grids[-3:], dtype=float) - 1.0) ** 2
    return np.polyfit(h2, values[-3:], 1)[1]


@app.function
def richardson_error(values):
    """1 - lambda(N)/lambda(inf) for values = (lambda(N), lambda(400), lambda(800)); Richardson from 400, 800."""
    r2 = (799.0 / 399.0) ** 2
    limit = (r2 * values[2] - values[1]) / (r2 - 1.0)
    return 1.0 - values[0] / limit


@app.function
def plot_convergence(data):
    from matplotlib.lines import Line2D

    grids = data["grids"]
    order = ("total", "orientational", "mixing", "translation", "field", "polarization")
    used = (MIXTURE_GRID, GRID)  # default grids of mixtures and pure solvents
    purples = ["#C9B3DC", "#A988C7", "#8A60B0", "#6B3F96", "#4E2479", "#30104F"]
    dash_phase = dict(orientational=0.0, mixing=2.2, translation=4.4, field=0.0, polarization=3.3)

    def style(name):
        """Total solid and wide, terms dashed, as in the Results decompositions."""
        if name == "total":
            return dict(color="black", lw=TOTAL_WIDTH, zorder=2)
        # Curves that coincide get staggered dashes, so every color shows along the shared line.
        return dict(color=COMPONENT_COLORS[name], lw=COMPONENT_WIDTH, ls=(dash_phase[name], (2.2, 4.4)),
                    zorder=3)

    w, left, wa, gap, joint = 1.38, 0.52, 1.45, 0.62, 0.1
    lefts = [left, left + wa + gap]
    lefts += [lefts[1] + w + joint, lefts[1] + 2 * (w + joint)]
    boxes = [(x, PANEL_BOTTOM, wi, PANEL_HEIGHT) for x, wi in zip(lefts, [wa, w, w, w])]
    fig, (ax_a, ax_b, ax_c, ax_d) = new_figure(FIG_HEIGHT, boxes)

    # (a) every plateau, each relative to its converged value.
    ratios = {name: data["terms"][name] / extrapolate_grid(grids, data["terms"][name]) for name in order}
    ax_a.axvspan(*used, color="0.9", lw=0, zorder=0)
    ax_a.axhline(1.0, **BASELINE)
    for name in order:
        ax_a.plot(grids, ratios[name], **style(name))
    ax_a.set(xlim=(0, 400), xticks=[0, 100, 200, 300, 400], ylim=(0.945, 1.025),
             xlabel=r"$N$", ylabel=r"$\lambda(N)/\lambda(\infty)$")
    # Legend handles without the staggered dash phases.
    handles = [Line2D([], [], **{**style(n), "ls": "-" if n == "total" else (0, (2.2, 2.2))}) for n in order]
    ax_a.legend(handles, [COMPONENT_LABELS[n] for n in order], loc="lower right",
                handlelength=1.8, labelspacing=0.25, borderaxespad=0.7)

    # (b) every relative error, log-log.
    for name in order:
        ax_b.loglog(grids, np.abs(ratios[name] - 1.0), **style(name))
    guide = np.array([30.0, 600.0])
    ax_b.loglog(guide, 12.0 / guide**2, **REFERENCE)
    mid = np.sqrt(guide[0] * guide[-1])
    curve_label(ax_b, mid, 12.0 / mid**2, r"$\propto N^{-2}$", color=NOTE_GRAY, side="above right", gap=4.0)

    # (c) composition and (d) distance: one curve per system on (b)'s axes.
    families = (
        (ax_c, data["phi_curves"], CAPACITY_BLUES, r"$\varphi_{\mathrm{w}}^{\infty}$", lambda v: f"{v:g}",
         "upper right"),
        (ax_d, data["d_curves"], purples[::-1], r"$d$ (Å)", lambda v: f"{v * RADIUS:.1f}", "lower left"),
    )
    for ax, curves, colors, title, text, corner in families:
        for (value, y), color in zip(curves.items(), colors):
            ax.loglog(grids, np.abs(y / extrapolate_grid(grids, y) - 1.0), color=color, lw=CURVE_WIDTH,
                      label=text(value))
        # Each legend sits in the corner its curves leave empty.
        ax.legend(title=title, loc=corner, handlelength=1.0, handletextpad=0.5, labelspacing=0.2,
                  borderaxespad=0.65)
        ax.tick_params(labelleft=False)

    for ax in (ax_b, ax_c, ax_d):
        ax.axvspan(*used, color="0.9", lw=0, zorder=0)
        ax.set(xlim=(8, 1000), ylim=(4e-7, 1.5), xlabel=r"$N$")
        ax.set_yticks([1e-6, 1e-4, 1e-2, 1])
        # Label 10 and 100 only, so labels of neighboring panels never meet.
        ax.set_xticks([10, 100, 1000], ["10", "100", ""])
    ax_b.set_ylabel(r"$|\lambda(N)/\lambda(\infty)-1|$")
    for ax, letter in zip((ax_a, ax_b, ax_c, ax_d), "abcd"):
        panel_label(ax, letter, inset=0.0 if letter in "cd" else 0.46)
    return fig


@app.cell
def _():
    figure_convergence = cached(compute_convergence)
    return (figure_convergence,)


@app.cell
def _(figure_convergence, style):
    _fig = plot_convergence(figure_convergence)
    _png = save_figure(_fig, "fig_appendix_convergence_compact")
    plt.close(_fig)
    mo.image(src=str(_png), width=900)
    return


@app.function
def compute_md_volume():
    """Each NPT run's cell volume over its own mean during 1.5-3 ns (see the data file header)."""
    import csv
    import gzip

    columns = {}
    with gzip.open(DATA / "md_fe_npt_box_height.csv.gz", "rt") as handle:
        for row in csv.DictReader(line for line in handle if not line.startswith("#")):
            run = columns.setdefault(row["run"], (float(row["phi_w"]), [], []))
            run[1].append(float(row["t_ps"]))
            run[2].append(float(row["Lz_nm"]))
    runs = []
    for name, (phi, t_ps, height) in columns.items():
        t_ps, height = np.array(t_ps), np.array(height)
        assert np.array_equal(t_ps, np.arange(1, 3001))
        # The lateral area is fixed, so V/<V> = Lz/<Lz>; the mean is over 1501-3000 ps.
        runs.append((name, phi, t_ps / 1000, height / height[t_ps > 1500].mean()))
    assert len(runs) == 36 and len({phi for _, phi, _, _ in runs}) == 12
    return runs


@app.function
def plot_md_volume(runs):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import AutoMinorLocator, FormatStrFormatter, MultipleLocator

    fig = plt.figure(figsize=(SINGLE_COLUMN_WIDTH, 2.30))
    ax = fig.add_axes([0.155, 0.175, 0.68, 0.715])
    ax.axvspan(1.5, 3.0, color="0.9", lw=0, zorder=0)
    # The phi_w ramp of the convergence figure: light methanol, dark water. Every replica is its own line,
    # with all 3000 samples and no smoothing, drawn in shuffled order so neither endpoint is always on top.
    cmap = LinearSegmentedColormap.from_list("composition", CAPACITY_BLUES)
    norm = Normalize(0, 1)
    for index in np.random.default_rng(42).permutation(len(runs)):
        _, phi, t_ns, normalized = runs[index]
        ax.plot(t_ns, normalized, color=cmap(norm(phi)), alpha=0.32, lw=0.36, solid_capstyle="butt", zorder=2)
    ax.axhline(1, color="0.20", lw=THIN_WIDTH, ls=(0, (4, 3)), zorder=3)
    # 40 ps of padding keeps the first samples off the left spine.
    ax.set(xlim=(-0.04, 3), ylim=(0.97, 1.17), xlabel=r"Equilibration time (ns)",
           ylabel=r"Normalized volume, $V/\langle V\rangle$")
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    cax = fig.add_axes([0.865, 0.175, 0.024, 0.715])
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="vertical",
                            ticks=[0, 0.5, 1])
    colorbar.ax.tick_params(labelsize=8, length=2, width=FRAME_WIDTH, pad=2)
    colorbar.outline.set_linewidth(FRAME_WIDTH)
    cax.set_title(r"$\varphi_{\rm w}^{\infty}$", fontsize=9, pad=7)
    return fig


@app.cell
def _():
    figure_md_volume = compute_md_volume()
    return (figure_md_volume,)


@app.cell
def _(figure_md_volume, style):
    _fig = plot_md_volume(figure_md_volume)
    _png = save_figure(_fig, "fig_md_volume_equilibration")
    plt.close(_fig)
    mo.image(src=str(_png), width=450)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Checks and numbers quoted in the text
    """)
    return


@app.cell
def _(figure1, figure2, figure3, figure4, figure5, figure6, figure_convergence):
    # The System reproduces the package's functional driver.
    pair = FE_IN_WATER.replace(solvents=[WATER, METHANOL], volume_fractions=[0.3, 0.7], grid=MIXTURE_GRID)
    direct = physics.calculate_reorganization_energy(
        [WATER, METHANOL], FE3, FE2, [0.3, 0.7], DISTANCE, sigma_points=MIXTURE_GRID,
        tau_points=MIXTURE_GRID, image_charge_factor=METAL, temperature=TEMPERATURE)[0]
    assembled = pair.reorganization().total
    # Grid convergence near contact (a = 4.8 A at d = 5 A) and for a mixture.
    contact = [FE_IN_WATER.replace(**couple(4, 3, 4.8), grid=n).reorganization().total for n in (GRID, 400)]
    mixture = [pair.replace(volume_fractions=[1e-4, 1 - 1e-4], grid=n).reorganization().total
               for n in (MIXTURE_GRID, 300)]
    # Fig. 1(a): constitutive ratio on the cavity surface, relative to eps_s.
    eps_inf_w, eps_s_w = figure1["eps"]
    surface_ratio = figure1["map"]["eps_r"][:, 0] / eps_s_w
    # Fig. 2: lambda at d = 5 A, the rise to the end of the sweep (d = 9a = 29.8 A), and the approach to linear response.
    caps = figure2["capacities"]
    liquids = [FE_IN_WATER.replace(solvents=[components.Solvent.from_permittivities(1.8, 8.0, c, TEMPERATURE)])
               for c in caps]
    lam5 = [liquid.reorganization().total for liquid in liquids]
    lam9 = [liquid.replace(distance=9 * RADIUS).reorganization().total for liquid in liquids]
    lin5, lin9 = (liquids[0].replace(distance=d).linear_response() for d in (DISTANCE, 9 * RADIUS))
    # Fig. 2(c): how much of each liquid's gap below linear response lies near the cavity.
    r_c = figure2["r_minus_a"]

    def deficit_inside(shell, x_max):
        gap = figure2["shell_linear"] - shell
        inside = r_c <= x_max
        return trapezoid(gap[inside], r_c[inside]) / trapezoid(gap, r_c)
    # Figs. 3 and 4: the inner shell, the wall, image, and electrode drops, and the departure distances.
    w_kT = figure3["density_curve"] * figure3["v"] * KCAL_BETA
    D_contact = 3 * D_UNIT / RADIUS**2  # bulk cavity surface
    f3d, f3 = figure3["d"], figure3
    i5 = int(np.argmin(np.abs(f3d - DISTANCE)))
    exact5 = float(f3["exact"]["wall"][i5] - f3["exact"]["metal"][i5])
    f4 = figure4["systems"]
    # Fig. 6: terms over the composition range of the MD simulations.
    red5, phi5 = figure6["reduction"], figure6["phi"]

    def at(x, name):
        return float(np.interp(x, phi5, red5[name]))
    # Endpoint guides against the computed mixing curve.
    dec, phi = figure5["decomposition"], figure5["phi"]
    g = figure5["guides"]
    rows = {
        "model water (eps_inf, eps_s)": "%.3f, %.2f" % FE_IN_WATER.bulk_permittivities(),
        "System lambda minus driver lambda [kcal/mol]": f"{assembled - direct:.1e}",
        "contact case, grid 200 vs 400 [kcal/mol]": f"{contact[0]:.4f} vs {contact[1]:.4f}",
        "water/methanol 1e-4, grid 160 vs 300 [kcal/mol]": f"{mixture[0]:.4f} vs {mixture[1]:.4f}",
        "Fig. 1: eps_inf/eps_s; eps_r/eps_s on the cavity surface (min, max)": f"{eps_inf_w / eps_s_w:.3f}; {surface_ratio.min():.3f}, {surface_ratio.max():.3f}",
        "Fig. 1(a): max |eps_par - eps_perp|/eps_s; on the cavity surface": "%.3f; %.3f" % (
            np.nanmax(np.abs(figure1["map"]["eps_par"] - figure1["map"]["eps_perp"])) / eps_s_w,
            np.nanmax(np.abs(figure1["map"]["eps_par"] - figure1["map"]["eps_perp"])[:, 0]) / eps_s_w),
        "Fig. 2: lambda at d = 5 A per mu/v, and linear [kcal/mol]": ", ".join(f"{x:.2f}" for x in lam5) + f"; {lin5:.2f}",
        "Fig. 2: rise from d = 5 A to 29.8 A per mu/v, and linear [kcal/mol]": ", ".join(f"{b - a:.2f}" for a, b in zip(lam5, lam9)) + f"; {lin9 - lin5:.2f}",
        "Fig. 2: lambda_lin - lambda at d = 5 A per mu/v [kcal/mol]": ", ".join(f"{lin5 - x:.3f}" for x in lam5),
        "Fig. 2(c): plotted shells vs solver nodes inside them, and solver total [kcal/mol]": "; ".join(
            f"{a:.3f} vs {b:.3f} ({c:.3f})" for a, b, c in figure2["shell_checks"]),
        "Fig. 2(c): linear, plotted shells [kcal/mol]": f"{trapezoid(figure2['shell_linear'], r_c):.3f}",
        "Fig. 2(c): share of the plotted gap inside r = d, per mu/v": ", ".join(
            f"{deficit_inside(s, DISTANCE - RADIUS):.2f}" for s in figure2["shells"]),
        "Fig. 2(c): share of the plotted gap within 3 A of the cavity, per mu/v": ", ".join(
            f"{deficit_inside(s, 3.0):.2f}" for s in figure2["shells"]),
        "Fig. 2(c): peak r - a of each shell profile [A]": ", ".join(
            f"{r_c[np.argmax(s)]:.2f}" for s in figure2["shells"]),
        "Fig. 2(c): r - a beyond which each curve is within 5% of linear [A]": ", ".join(
            f"{r_c[np.where(np.abs(figure2['shell_linear'] - s) > 0.05 * figure2['shell_linear'])[0].max()] if (np.abs(figure2['shell_linear'] - s) > 0.05 * figure2['shell_linear']).any() else 0.0:.2f}"
            for s in figure2["shells"]),
        "Fig. 2(c): cavity-surface shell over its linear value, per mu/v": ", ".join(
            f"{s[0] / figure2['shell_linear'][0]:.3f}" for s in figure2["shells"]),
        "bulk linear, bulk DSCFT [kcal/mol]": f"{f3['bulk_linear']:.2f}, {f3['bulk']:.2f}",
        "Fig. 3: D_R magnitude at 10% below linear [C/m^2], r_shell [A]": f"{f3['D_onset']:.3f}, {f3['r_onset']:.2f}",
        "Fig. 3: bulk lambda inside, outside r_shell [kcal/mol]": f"{f3['split_bulk'][0]:.2f}, {f3['split_bulk'][1]:.2f}",
        "Fig. 3: peak w_lambda [kT] at D_R magnitude [C/m^2]": f"{np.nanmax(w_kT):.2f} at {f3['D_curve'][np.nanargmax(w_kT)]:.3f}",
        "Fig. 3: D_R magnitude at the bulk cavity surface [C/m^2]": f"{D_contact:.3f}",
        "Fig. 3: wall, metal lambda at d = 5 A [kcal/mol]": f"{f3['lam']['wall'][i5]:.2f}, {f3['lam']['metal'][i5]:.2f} (d = {f3d[i5]:.2f} A)",
        "Fig. 3: image drop at d = 5 A, DSCFT (ratio x exact) and exact linear [kcal/mol]": f"{f3['ratio']['image'][i5] * exact5:.2f}, {exact5:.2f}",
        "Fig. 3(b): 2% departure of wall, image, total [A]": ", ".join(f"{f3['departure'][k]:.2f}" for k in ("wall", "image", "total")),
        "Fig. 3(b): peak height, d there [A] for image, total": "; ".join(f"{f3['peak'][k][1]:.3f}, {f3['peak'][k][0]:.2f}" for k in ("image", "total")),
        "Fig. 3(b): wall, image, total ratio at the closest d": ", ".join(f"{f3['ratio'][k][0]:.3f}" for k in ("wall", "image", "total")) + f" (d = {f3d[0]:.2f} A)",
        "Fig. 3 text: wall, near side, far side, total excess at d = 4 A [kcal/mol]": (lambda i: f"{f3['excess']['wall'][i]:+.2f}, {f3['facing'][i]:+.2f}, {f3['far'][i]:+.2f}, {f3['excess']['total'][i]:+.2f}")(int(np.argmin(np.abs(f3d - 4.0)))),
        "Fig. 3 text: same at d = 5 A [kcal/mol]": f"{f3['excess']['wall'][i5]:+.2f}, {f3['facing'][i5]:+.2f}, {f3['far'][i5]:+.2f}, {f3['excess']['total'][i5]:+.2f}",
        "Fig. 3 text: same at the closest d [kcal/mol]": f"{f3['excess']['wall'][0]:+.2f}, {f3['facing'][0]:+.2f}, {f3['far'][0]:+.2f}, {f3['excess']['total'][0]:+.2f}",
        "Fig. 3 text: total minus (wall + near + far), max over d [kcal/mol]": f"{np.max(np.abs(f3['excess']['total'] - f3['excess']['wall'] - f3['facing'] - f3['far'])):.1e}",
        "Fig. 3(c): lambda/lambda_lin in bulk; metal at closest d, 5 A, 15 A; wall at the same": f"{f3['bulk'] / f3['bulk_lin']:.3f}; " + "; ".join(", ".join(f"{np.interp(x, f3d, f3['family'][k]):.3f}" for x in (f3d[0], DISTANCE, 15.0)) for k in (METAL, WALL)),
        "Fig. 3(c): lambda/lambda_lin at d = 5 A per kappa_im": ", ".join(f"{k:+.2f} {np.interp(DISTANCE, f3d, y):.3f}" for k, y in f3["family"].items()),
        "Fig. 3(c): lambda_lin - lambda in bulk; metal, wall at 5 A [kcal/mol]": f"{f3['bulk_lin'] - f3['bulk']:.2f}; {f3['lin']['metal'][i5] - f3['lam']['metal'][i5]:.2f}, {f3['lin']['wall'][i5] - f3['lam']['wall'][i5]:.2f}",
        "Fig. 3(c): shell share of lambda_lin in bulk; metal, wall at 5 A": f"{f3['bulk_share']:.3f}; {f3['share'][METAL][i5]:.3f}, {f3['share'][WALL][i5]:.3f}",
        "Fig. 3(c): fit lambda/lambda_lin = intercept + slope * share (rms), all kappa_im and d": "{intercept:.3f} + {slope:.3f} s (rms {rms:.4f})".format(**f3["collapse"]),
        "Fig. 4(c): r_shell; departure of wall, image, total [A] per system": "; ".join(
            f"{k} {v['r_shell']:.2f}: " + ", ".join(f"{v['departure'][q]:.2f}" for q in ("wall", "image", "total")) for k, v in f4.items()),
        "Fig. 4: total ratio at the closest d, and its peak height, per system": "; ".join(
            f"{k} {v['ratio']['total'][0]:.3f}, {v['peak']['total'][1]:.3f}" for k, v in f4.items()),
        "Fig. 4: image ratio peak height per system": ", ".join(f"{k} {v['peak']['image'][1]:.3f}" for k, v in f4.items()),
        "Fig. 4(c): fits through the origin, wall, image, total / r_shell": ", ".join(f"{figure4['fits'][k]:.3f}" for k in ("wall", "image", "total")),
        "Fig. 4: tail constant (image ratio - 1)(d / r_shell)^3 at 40 A (median)": f"{figure4['tail']:.3f}",
        "C0, C1 [kcal/mol]": f"{g['C0']:.4f}, {g['C1']:.4f}",
        "lambda_m/(C0 phi) at phi = 0.0025": f"{dec['mixing'][1] / (g['C0'] * phi[1]):.4f}",
        "lambda_m/(C1 ln(1/phi)) at phi = 0.95": f"{np.interp(0.95, phi, dec['mixing']) / (g['C1'] * np.log(1 / 0.95)):.4f}",
        "Fig. 5 peak lambda_m, phi at peak": f"{dec['mixing'].max():.3f}, {phi[np.argmax(dec['mixing'])]:.3f}",
        "Fe lambda red (MeOH, water) [kcal/mol]": f"{figure6['reduction']['total'][0]:.2f}, {figure6['reduction']['total'][-1]:.2f}",
        "Fe lambda symmetric (MeOH, water) [kcal/mol]": f"{figure6['symmetric'][0]:.2f}, {figure6['symmetric'][-1]:.2f}",
        "f at phi_w = 0.05: DSCFT, linear response, MD": f"{np.interp(0.05, figure6['phi'], figure6['f_dscft']):.3f}, {mixing_rule_shape(0.05):.3f}, {figure6['md']['f'][1]:.3f}",
        "Fe red at phi_w = 0.01: total, mixing [kcal/mol]": f"{at(0.01, 'total'):.2f}, {at(0.01, 'mixing'):.2f}",
        "Fe red at phi_w = 0.05: total, mix, or, p + field, t": f"{at(0.05, 'total'):.2f}, {at(0.05, 'mixing'):.2f}, {at(0.05, 'orientational'):.2f}, {at(0.05, 'polarization') + at(0.05, 'field'):.2f}, {at(0.05, 'translation'):.2f}",
        "Fe red at phi_w = 1: total, mix, or, p + field, t": f"{at(1, 'total'):.2f}, {at(1, 'mixing'):.2f}, {at(1, 'orientational'):.2f}, {at(1, 'polarization') + at(1, 'field'):.2f}, {at(1, 'translation'):.2f}",
        "Fe red: min lambda_t, phi_w there": f"{red5['translation'].min():.2f}, {phi5[np.argmin(red5['translation'])]:.3f}",
        "surface water at phi_w = 0.01: Fe3+, Fe2+": f"{np.interp(0.01, phi5, figure6['surface3']):.3f}, {np.interp(0.01, phi5, figure6['surface2']):.3f}",
        "MeOH variance estimate / lambda, q = 3 to 2: MD": ", ".join(f"{v:.3f}" for v in md_gap_variance(figure6["md_gap"], figure6["md"]["lambda_kcal_mol"][0])[1][::-1]),
        "MeOH variance estimate / lambda at q = 3, 2: DSCFT": f"{np.interp(3, figure6['wells']['charge'][::-1], figure6['wells']['ratio'][::-1]):.3f}, {np.interp(2, figure6['wells']['charge'][::-1], figure6['wells']['ratio'][::-1]):.3f}",
        "MeOH (G - G_lin)/kT at x = -3, +3, DSCFT Fe3+ / Fe2+": "; ".join(
            ", ".join(f"{np.interp(s, np.sort(figure6['wells']['x' + k]), figure6['wells']['y' + k][np.argsort(figure6['wells']['x' + k])]) - 4.5:.2f}" for s in (-3, 3))
            for k in "32"),
        "capacity liquids (mu [D], v [A^3], alpha [A^3])": "; ".join("%.2f, %.1f, %.2f" % p for p in figure2["parameters"]),
    }

    # Appendix: grid convergence.
    conv, grids = figure_convergence, figure_convergence["grids"]
    fine = grids[-3:]
    fit_residual = max(
        np.max(np.abs(np.polyval(np.polyfit(1 / (fine - 1.0) ** 2, y[-3:], 1), 1 / (fine - 1.0) ** 2) - y[-3:]))
        for y in conv["terms"].values())
    ratio = {k: y / extrapolate_grid(grids, y) for k, y in conv["terms"].items()}
    at_n = lambda n: max(abs(r[list(grids).index(n)] - 1) for r in ratio.values())  # noqa: E731
    err160 = {phi: abs(richardson_error(v)) for phi, v in conv["at160"].items()}
    mixtures = [e for phi, e in err160.items() if 0 < phi < 1]
    # Appendix: per-state cavities for bare Fe in water (cavity-convention section).
    bare = FE_IN_WATER.replace(reactant=components.Ion(charge=3, radius=0.785),
                               product=components.Ion(charge=2, radius=0.92), cavity="per_state", grid=160)
    rows |= {
        "Appendix: largest fit residual at N = 400, 600, 800 [kcal/mol]": f"{fit_residual:.1e}",
        "Appendix: |lambda(800)/lambda(inf) - 1| [%]": f"{100 * abs(ratio['total'][-1] - 1):.4f}",
        "Appendix: largest |ratio - 1| over lambda and terms at N = 10, 200 [%]": f"{100 * at_n(10):.2f}, {100 * at_n(200):.4f}",
        "Appendix: N = 160 error of lambda, mixtures (min, max), pure methanol, pure water [%]": (
            f"{100 * min(mixtures):.3f}, {100 * max(mixtures):.3f}, {100 * err160[0.0]:.3f}, {100 * err160[1.0]:.3f}"),
        "Appendix: N = 200 error of lambda in water at d = " + ", ".join(
            f"{x * RADIUS:.1f}" for x in sorted(conv["at200"], reverse=True)) + " A [%]": ", ".join(
            f"{100 * abs(richardson_error(conv['at200'][x])):.3f}" for x in sorted(conv["at200"], reverse=True)),
        "Appendix: per-state cavities, bare Fe in water, reduction, oxidation [kcal/mol]": (
            f"{bare.reorganization().total:.1f}, {bare.reversed().reorganization().total:.1f}"),
    }
    # The same table as text, for checking the manuscript without opening the notebook.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    width = max(len(k) for k in rows)
    (OUTPUT / "numbers.txt").write_text("".join(f"{k:<{width}}  {v}\n" for k, v in rows.items()))
    mo.md("\n".join(["| quantity | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows.items()]))
    return


if __name__ == "__main__":
    app.run()
