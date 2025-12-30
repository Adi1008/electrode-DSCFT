# src/electrode_DSCFT/plotting.py

from typing import Dict, Optional, Tuple, Union
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib import colors, rc
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Ellipse
from matplotlib.collections import PatchCollection
import matplotlib.gridspec as gridspec
import numpy as np

ArrayLike = Union[np.ndarray, "np.typing.NDArray[np.floating]"]

def _calculate_electrode_height(grid: Dict[str, np.ndarray], show_image_charge: bool) -> float:
    """Decide how tall to draw the electrode region below z=0."""
    if grid.get('ion2_charge', 0) != 0 and show_image_charge:
        return abs(2 * grid['ion2_center_z'])
    return 2.0

def _add_ions(ax, grid: Dict[str, np.ndarray], show_image_charge: bool):
    ion1 = plt.Circle(
        (0, grid['ion1_center_z']),
        grid['ion1_radius'] * 1e10,
        facecolor='lightgray',
        edgecolor='black',
        linewidth=0.5,
    )
    ax.add_artist(ion1)

    if grid.get('ion2_charge', 0) != 0 and show_image_charge:
        ion2 = plt.Circle(
            (0, grid['ion2_center_z']),
            grid['ion2_radius'] * 1e10,
            facecolor='dimgray',
            edgecolor='white',
            linewidth=0.5,
            linestyle='dashed',
        )
        ax.add_artist(ion2)

def _setup_axes_bounds(ax, x_range, y_range, electrode_height):
    if x_range:
        ax.set_xbound(*x_range)
    else:
        ax.set_xbound(0, 6)

    if y_range:
        ax.set_ybound(*y_range)
    else:
        ax.set_ybound(-electrode_height, 10)

    ax.set_aspect('equal')
    ax.grid(False)
    # Electrode (gray) below z=0
    x_upper = ax.get_xbound()[1] if x_range is None else x_range[1]
    ax.add_patch(plt.Rectangle((0, -electrode_height), x_upper, electrode_height, color='gray'))

def _triangulation_from_grid(grid: Dict[str, np.ndarray]) -> mtri.Triangulation:
    X = grid['x'].ravel()
    Z = grid['z'].ravel()
    return mtri.Triangulation(X, Z)

def _norm_levels_ticks_from_data(
    values: ArrayLike,
    num_levels: int,
    fixed_range: Optional[Tuple[float, float]] = None,
) -> Tuple[colors.Normalize, np.ndarray, np.ndarray, float, float, bool]:
    """
    Compute a Normalize, levels, ticks for contouring and detect constant fields.
    If `fixed_range` is provided (vmin, vmax), it is used directly (good for volume fractions 0..1).
    Returns: norm, levels, ticks, vmin, vmax, is_constant
    """
    v = np.asarray(values).ravel()
    
    # Check if the DATA is constant, independent of the fixed_range
    data_min, data_max = float(np.min(v)), float(np.max(v))
    is_constant = np.isclose(data_max, data_min)

    if fixed_range is not None:
        vmin, vmax = fixed_range
    else:
        vmin, vmax = data_min, data_max
        # If no fixed range and data is constant, pad the range slightly 
        # so contourf has an interval
        if is_constant:
            eps = max(1e-12, abs(vmin) * 1e-12 + 1e-12)
            vmax = vmin + eps

    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    levels = np.linspace(vmin, vmax, num_levels)
    ticks = np.linspace(vmin, vmax, 6)
    return norm, levels, ticks, vmin, vmax, is_constant

def plot_fields(
    grid: Dict[str, np.ndarray],
    field_values: Union[ArrayLike, Dict[str, ArrayLike]],
    *,
    title: Optional[str] = None,
    cmap: str = 'viridis',
    num_levels: int = 200,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    colorbar_label: Optional[str] = None,
    show_image_charge: bool = False,
    fixed_range: Optional[Tuple[float, float]] = None,
    panel_wspace: float = 0.20,
    cbar_width_ratio: float = 0.08,
) -> plt.Figure:
    """
    General-purpose plotter for fields on the bispherical grid.

    - If `field_values` is a dict of {name: array}, plots each field side by side with a shared colorbar.
      *Uses a GridSpec with an explicit colorbar column so the colorbar height matches the axes exactly.*
      The spacing between panels equals the spacing between the rightmost panel and the colorbar
      (controlled by `panel_wspace`).

    - If `field_values` is a single array, plots a single panel.

    - `fixed_range=(vmin, vmax)` forces a specific color range (e.g., (0,1) for volume fractions).

    Parameters (new)
    ----------------
    panel_wspace : float
        GridSpec wspace (same between all adjacent columns).
    cbar_width_ratio : float
        Relative width of the colorbar column compared to each plot column.
        Typical range: 0.05–0.15 (bigger = thicker colorbar).
    """
    rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
    rc('text', usetex=True)

    electrode_height = _calculate_electrode_height(grid, show_image_charge)
    triang = _triangulation_from_grid(grid)

    # ---------- MULTI-FIELD ----------
    if isinstance(field_values, dict):
        names = list(field_values.keys())
        n = len(names)

        # Build a figure with an explicit "colorbar column" so the colorbar height
        # exactly matches the axes height.
        fig = plt.figure(figsize=(max(2.4 * n, 3.0), 4), constrained_layout=False)

        # IMPORTANT: Use shared y (sharey) AND hide redundant y tick labels,
        # so internal spacing looks consistent and clean.
        gs = gridspec.GridSpec(
            1, n + 1,
            figure=fig,
            width_ratios=[1.0] * n + [float(cbar_width_ratio)],
            wspace=float(panel_wspace),
        )

        # First axis created normally; all others share its y-axis
        axs = [fig.add_subplot(gs[0, 0])]
        for i in range(1, n):
            axs.append(fig.add_subplot(gs[0, i], sharey=axs[0]))

        # Colorbar axis in its own column (same row => same height)
        cax = fig.add_subplot(gs[0, n])

        # For a shared colorbar, we must share the same norm.
        if fixed_range is not None:
            vmin, vmax = fixed_range
            norm = colors.Normalize(vmin=vmin, vmax=vmax)
            levels = np.linspace(vmin, vmax, num_levels)
            ticks = np.linspace(vmin, vmax, 6)
        else:
            all_vals = np.concatenate([np.asarray(field_values[k]).ravel() for k in names])
            norm, levels, ticks, vmin, vmax, _ = _norm_levels_ticks_from_data(
                all_vals, num_levels, fixed_range=None
            )

        # Draw each panel.
        last_mappable = None
        for idx, (ax, name) in enumerate(zip(axs, names)):
            V = np.asarray(field_values[name]).ravel()
            is_const = np.isclose(np.max(V), np.min(V))

            if is_const:
                m = ax.tripcolor(triang, V, cmap=cmap, norm=norm, shading='flat')
            else:
                m = ax.tricontourf(triang, V, levels=levels, cmap=cmap, norm=norm)

            last_mappable = m

            ax.set_title(str(name))
            ax.set_xlabel(r'$x$ [$\mathrm{\AA}$]')
            if idx == 0:
                ax.set_ylabel(r'$z$ [$\mathrm{\AA}$]')
            else:
                # Hide redundant y tick labels (keep ticks aligned via sharey)
                ax.tick_params(labelleft=False)

            _setup_axes_bounds(ax, x_range, y_range, electrode_height)
            _add_ions(ax, grid, show_image_charge)

        # Shared colorbar, thicker controllable via cbar_width_ratio
        sm = ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_ticks(ticks)
        if colorbar_label:
            cbar.set_label(colorbar_label)

        # Put ticks/label on the right, and remove any "boxy" cax frame feel
        cax.yaxis.set_ticks_position('right')
        cax.yaxis.set_label_position('right')

        # Title handling
        if title:
            fig.suptitle(title)
            fig.subplots_adjust(top=0.88)

        return fig

    # ---------- SINGLE-FIELD ----------
    else:
        fig, ax = plt.subplots(figsize=(5, 4))
        V = np.asarray(field_values).ravel()
        norm, levels, ticks, vmin, vmax, is_constant = _norm_levels_ticks_from_data(
            V, num_levels, fixed_range=fixed_range
        )

        if is_constant:
            m = ax.tripcolor(triang, V, cmap=cmap, norm=norm, shading='flat')
        else:
            m = ax.tricontourf(triang, V, levels=levels, cmap=cmap, norm=norm)

        cbar = fig.colorbar(m, ax=ax)
        cbar.set_ticks(ticks)
        if colorbar_label:
            cbar.set_label(colorbar_label)

        ax.set_xlabel(r'$x$ [$\mathrm{\AA}$]')
        ax.set_ylabel(r'$z$ [$\mathrm{\AA}$]')

        _setup_axes_bounds(ax, x_range, y_range, electrode_height)
        _add_ions(ax, grid, show_image_charge)

        if title:
            ax.set_title(title)

        fig.tight_layout()
        return fig

def plot_volume_fractions(
    grid: Dict[str, np.ndarray],
    field_values: Union[ArrayLike, Dict[str, ArrayLike]],
    title: Optional[str] = None,
    cmap: str = 'viridis',
    num_levels: int = 200,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    colorbar_label: Optional[str] = None,
    show_image_charge: bool = False,
) -> plt.Figure:
    """
    Thin wrapper specialized for volume fractions ∈ [0,1].
    Ensures a shared fixed color range (0,1) and robust behavior for constant fields.
    """
    return plot_fields(
        grid,
        field_values,
        title=title,
        cmap=cmap,
        num_levels=num_levels,
        x_range=x_range,
        y_range=y_range,
        colorbar_label=colorbar_label,
        show_image_charge=show_image_charge,
        fixed_range=(0.0, 1.0),
    )

def plot_dielectric_tensor(
    grid: Dict[str, np.ndarray],
    fields: Dict[str, np.ndarray],
    *,
    cmap: str = 'viridis',
    num_levels: int = 200,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    show_image_charge: bool = False,
    colorbar_label: Optional[str] = None,
) -> plt.Figure:
    """
    Plot parallel and perpendicular dielectric constant components side by side.
    
    Uses a shared colorbar scaled to the full range of both components.
    
    Parameters
    ----------
    grid : dict
        Grid dictionary from calculate_equilibrium_fields
    fields : dict
        Fields dictionary from calculate_equilibrium_fields (must contain
        'eps_parallel' and 'eps_perp')
    cmap : str
        Colormap name (default: 'viridis')
    num_levels : int
        Number of contour levels
    x_range, y_range : tuple, optional
        Axis limits
    show_image_charge : bool
        Whether to show the image charge below the electrode
    colorbar_label : str, optional
        Label for the colorbar
        
    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    tensor_fields = {
        r'$\varepsilon_{\parallel}$': fields["epsParEq"],
        r'$\varepsilon_{\perp}$': fields["epsPerpEq"],
    }
    
    return plot_fields(
        grid,
        tensor_fields,
        cmap=cmap,
        num_levels=num_levels,
        x_range=x_range,
        y_range=y_range,
        colorbar_label=colorbar_label,
        show_image_charge=show_image_charge,
    )


def plot_dielectric_anisotropy(
    grid: Dict[str, np.ndarray],
    fields: Dict[str, np.ndarray],
    *,
    cmap: str = 'RdBu_r',
    num_levels: int = 200,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    show_image_charge: bool = False,
    show_field_direction: bool = True,
    quiver_spacing: int = 5,
    quiver_scale: float = 25,
) -> plt.Figure:
    """
    Plot dielectric anisotropy (ε_∥ - ε_⊥) with optional field direction arrows.
    
    Positive values indicate preferential screening along the field direction.
    A diverging colormap centered at zero is used by default.
    
    Parameters
    ----------
    grid : dict
        Grid dictionary from calculate_equilibrium_fields
    fields : dict
        Fields dictionary (must contain 'eps_parallel', 'eps_perp', 
        'fieldDirX', 'fieldDirZ')
    cmap : str
        Colormap name (default: 'RdBu_r', a diverging colormap)
    num_levels : int
        Number of contour levels
    x_range, y_range : tuple, optional
        Axis limits
    show_image_charge : bool
        Whether to show the image charge
    show_field_direction : bool
        If True, overlay quiver arrows showing local field direction
    quiver_spacing : int
        Subsample factor for quiver arrows (default: 5)
    quiver_scale : float
        Scale factor for quiver arrows
        
    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
    rc('text', usetex=True)
    
    # Use pre-computed anisotropy if available, otherwise compute
    if 'eps_anisotropy' in fields:
        anisotropy = fields['eps_anisotropy']
    else:
        anisotropy = fields["epsParEq"] - fields["epsPerpEq"]
    
    fig, ax = plt.subplots(figsize=(5, 4))
    electrode_height = _calculate_electrode_height(grid, show_image_charge)
    triang = _triangulation_from_grid(grid)
    
    # Symmetric colorbar around zero for diverging colormap
    vmax = np.max(np.abs(anisotropy))
    if vmax < 1e-10:
        vmax = 1.0  # Avoid issues with zero range
    
    norm = colors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    levels = np.linspace(-vmax, vmax, num_levels)
    
    V = anisotropy.ravel()
    is_const = np.isclose(np.max(V), np.min(V))
    
    if is_const:
        m = ax.tripcolor(triang, V, cmap=cmap, norm=norm, shading='flat')
    else:
        m = ax.tricontourf(triang, V, levels=levels, cmap=cmap, norm=norm)
    
    cbar = fig.colorbar(m, ax=ax)
    # cbar.set_label(r'$\varepsilon_{\parallel} - \varepsilon_{\perp}$')
    # Set symmetric ticks centered at 0, rounded to one decimal place
    tick_max = np.round(vmax, 1)
    ticks = np.linspace(-tick_max, tick_max, 7)
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f'{t:.1f}' for t in ticks])
    
    # Add field direction quiver plot
    if show_field_direction and 'fieldDirX' in fields and 'fieldDirZ' in fields:
        x_sub = grid['x'][::quiver_spacing, ::quiver_spacing]
        z_sub = grid['z'][::quiver_spacing, ::quiver_spacing]
        fx = fields['fieldDirX'][::quiver_spacing, ::quiver_spacing]
        fz = fields['fieldDirZ'][::quiver_spacing, ::quiver_spacing]
        
        # Only plot where field magnitude is significant
        mag = np.sqrt(fx**2 + fz**2)
        mask = mag > 0.1
        
        ax.quiver(x_sub[mask], z_sub[mask], fx[mask], fz[mask], 
                  color='black', alpha=0.5, scale=quiver_scale, width=0.003)
    
    ax.set_xlabel(r'$x$ [$\mathrm{\AA}$]')
    ax.set_ylabel(r'$z$ [$\mathrm{\AA}$]')
    ax.set_title(r'$\Delta\varepsilon = \varepsilon_{\parallel} - \varepsilon_{\perp}$')
    
    _setup_axes_bounds(ax, x_range, y_range, electrode_height)
    _add_ions(ax, grid, show_image_charge)
    
    fig.tight_layout()
    return fig


def plot_dielectric_electrode_frame(
    grid: Dict[str, np.ndarray],
    fields: Dict[str, np.ndarray],
    *,
    cmap: str = 'viridis',
    num_levels: int = 200,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    show_image_charge: bool = False,
    colorbar_label: Optional[str] = None,
) -> plt.Figure:
    """
    Plot dielectric tensor components in the electrode reference frame.
    
    Components are:
    - ε_zz: normal to electrode surface (along z)
    - ε_xx: parallel to electrode surface (along x)
    
    These are computed by rotating the field-frame tensor (ε_∥, ε_⊥) into
    the lab frame using the local field direction.
    
    Parameters
    ----------
    grid : dict
        Grid dictionary from calculate_equilibrium_fields
    fields : dict
        Fields dictionary (must contain 'eps_parallel', 'eps_perp', 
        'fieldDirX', 'fieldDirZ')
    cmap : str
        Colormap name
    num_levels : int
        Number of contour levels
    x_range, y_range : tuple, optional
        Axis limits
    show_image_charge : bool
        Whether to show the image charge
    colorbar_label : str, optional
        Label for the colorbar
        
    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    eps_par = fields["epsParEq"]
    eps_perp = fields["epsPerpEq"]
    dir_z = fields['fieldDirZ']  # cos(θ) where θ is angle from z-axis
    dir_x = fields['fieldDirX']  # sin(θ) in the xz-plane
    
    # Transform to electrode frame
    # ε_zz = ε_∥ cos²θ + ε_⊥ sin²θ
    # ε_xx = ε_∥ sin²θ + ε_⊥ cos²θ
    cos2 = dir_z**2
    sin2 = dir_x**2
    
    eps_zz = eps_par * cos2 + eps_perp * sin2  # Normal to electrode
    eps_xx = eps_par * sin2 + eps_perp * cos2  # Parallel to electrode
    
    tensor_fields = {
        r'$\varepsilon_{\perp}$ (normal)': eps_zz,
        r'$\varepsilon_{\parallel}$ (parallel)': eps_xx,
    }
    
    return plot_fields(
        grid,
        tensor_fields,
        title="Dielectric Tensor in Electrode Frame",
        cmap=cmap,
        num_levels=num_levels,
        x_range=x_range,
        y_range=y_range,
        colorbar_label=colorbar_label or r'$\varepsilon$',
        show_image_charge=show_image_charge,
    )


def plot_dielectric_ellipses(
    grid: Dict[str, np.ndarray],
    fields: Dict[str, np.ndarray],
    *,
    spacing: int = 8,
    scale: float = 0.3,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    show_image_charge: bool = False,
    cmap: str = 'coolwarm',
    anisotropy_range: Tuple[float, float] = (0.9, 1.1),
    mode: str = "field",
    use_cross_term: bool = True,
) -> plt.Figure:
    """
    Visualize dielectric tensor as ellipses.

    Parameters
    ----------
    mode : {"field", "electrode"}
        - "field": ellipse axes correspond to (along-field, perp-to-field)
          Uses eps_field_parallel = 1 + chiElEq + chiOrParEq
               eps_field_perp     = 1 + chiElEq + chiOrEq
          and rotates ellipses along local field direction (fieldDirX/Z).
        - "electrode": ellipse axes correspond to (x parallel to electrode, z normal).
          Uses epsParEq (= eps_xx) and epsPerpEq (= eps_zz) with no rotation.

    use_cross_term : bool
        Only relevant if mode == "electrode".
        If True and fields contains epsXZEq, use the 2x2 tensor eigenvectors/eigenvalues
        so ellipses reflect the principal axes of [[eps_xx, eps_xz],[eps_xz, eps_zz]].
        If False, ignore epsXZEq and align ellipses with x,z axes.
    """
    rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
    rc('text', usetex=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    electrode_height = _calculate_electrode_height(grid, show_image_charge)

    # Subsample points
    x_pts = grid['x'][::spacing, ::spacing].ravel()
    z_pts = grid['z'][::spacing, ::spacing].ravel()

    ellipses = []
    colors_list = []

    if mode == "field":
        # --- Requires: chiElEq, chiOrEq (perp), chiOrParEq (parallel), fieldDirX/Z ---
        chi_el = fields["chiElEq"][::spacing, ::spacing].ravel()
        chi_perp = fields["chiOrEq"][::spacing, ::spacing].ravel()
        chi_par = fields["chiOrParEq"][::spacing, ::spacing].ravel()

        # Field-frame eigenvalues (principal permittivities)
        eps_par = 1.0 + chi_el + chi_par
        eps_perp = 1.0 + chi_el + chi_perp

        # Direction of the local field (unit vector)
        dir_x = fields["fieldDirX"][::spacing, ::spacing].ravel()
        dir_z = fields["fieldDirZ"][::spacing, ::spacing].ravel()

        for i in range(len(x_pts)):
            if eps_par[i] < 1.0 or eps_perp[i] < 1.0:
                continue

            # ellipse axes ~ 1/sqrt(eps) (inverse screening)
            a = scale / np.sqrt(eps_par[i])   # along field
            b = scale / np.sqrt(eps_perp[i])  # perpendicular to field

            # angle of field direction in x-z plane
            angle = np.degrees(np.arctan2(dir_z[i], dir_x[i]))

            ellipses.append(Ellipse((x_pts[i], z_pts[i]), 2*a, 2*b, angle=angle))

            ratio = eps_par[i] / eps_perp[i] if eps_perp[i] > 0 else 1.0
            colors_list.append(ratio)

        title = "Dielectric Ellipses (field frame: along/perp to local field)"

    elif mode == "electrode":
        # --- Requires: epsParEq (=eps_xx), epsPerpEq (=eps_zz); optionally epsXZEq ---
        eps_xx = fields["epsParEq"][::spacing, ::spacing].ravel()
        eps_zz = fields["epsPerpEq"][::spacing, ::spacing].ravel()

        have_xz = use_cross_term and ("epsXZEq" in fields)
        eps_xz = fields["epsXZEq"][::spacing, ::spacing].ravel() if have_xz else None

        for i in range(len(x_pts)):
            if eps_xx[i] < 1.0 or eps_zz[i] < 1.0:
                continue

            if have_xz:
                # Build 2x2 tensor and take principal axes
                A = np.array([[eps_xx[i], eps_xz[i]],
                              [eps_xz[i], eps_zz[i]]], dtype=float)

                # Eigen-decomposition (symmetric)
                w, v = np.linalg.eigh(A)  # w sorted ascending
                # Convert principal eps -> ellipse radii
                # smaller ellipse radius = stronger screening = larger eps
                # widths correspond to 1/sqrt(eps)
                eps1, eps2 = float(w[0]), float(w[1])
                if eps1 <= 0 or eps2 <= 0:
                    continue

                # Major axis corresponds to smaller eps (larger 1/sqrt(eps))
                # We'll map: a = 1/sqrt(eps_small), b = 1/sqrt(eps_large)
                eps_small, eps_large = (eps1, eps2) if eps1 <= eps2 else (eps2, eps1)
                a = scale / np.sqrt(eps_small)
                b = scale / np.sqrt(eps_large)

                # Eigenvector for eps_small gives direction of major axis in x-z plane
                vec = v[:, 0] if eps1 <= eps2 else v[:, 1]
                angle = np.degrees(np.arctan2(vec[1], vec[0]))

                ellipses.append(Ellipse((x_pts[i], z_pts[i]), 2*a, 2*b, angle=angle))

                ratio = eps_large / eps_small if eps_small > 0 else 1.0
                colors_list.append(ratio)
            else:
                # No cross-term: axes aligned with electrode basis (x horizontal, z vertical)
                a = scale / np.sqrt(eps_xx[i])  # along x (parallel to electrode)
                b = scale / np.sqrt(eps_zz[i])  # along z (normal)
                ellipses.append(Ellipse((x_pts[i], z_pts[i]), 2*a, 2*b, angle=0.0))

                ratio = eps_xx[i] / eps_zz[i] if eps_zz[i] > 0 else 1.0
                colors_list.append(ratio)

        title = "Dielectric Ellipses (electrode frame: x parallel, z normal)"

    else:
        raise ValueError(f"Unknown mode={mode!r}. Use 'field' or 'electrode'.")

    if ellipses:
        collection = PatchCollection(ellipses, cmap=cmap, alpha=0.7, linewidth=0.0)
        collection.set_array(np.array(colors_list))
        collection.set_clim(*anisotropy_range)
        ax.add_collection(collection)

        cbar = fig.colorbar(collection, ax=ax)
        if mode == "field":
            cbar.set_label(r'$\varepsilon_{\parallel}^{(n)} / \varepsilon_{\perp}^{(n)}$')
        else:
            cbar.set_label(r'Anisotropy ratio')

    ax.set_xlabel(r'$x$ [$\mathrm{\AA}$]')
    ax.set_ylabel(r'$z$ [$\mathrm{\AA}$]')
    ax.set_title(title)

    _setup_axes_bounds(ax, x_range, y_range, electrode_height)
    _add_ions(ax, grid, show_image_charge)

    fig.tight_layout()
    return fig

def plot_susceptibility_tensor(
    grid: Dict[str, np.ndarray],
    fields: Dict[str, np.ndarray],
    *,
    cmap: str = 'plasma',
    num_levels: int = 200,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    show_image_charge: bool = False,
) -> plt.Figure:
    """
    Plot orientational susceptibility tensor components (χ^or_∥ and χ^or_⊥).
    
    This shows the anisotropic orientational response of dipoles to the electric field,
    separate from the isotropic electronic contribution.
    
    Parameters
    ----------
    grid : dict
        Grid dictionary from calculate_equilibrium_fields
    fields : dict
        Fields dictionary (must contain 'chiOrParEq' and 'chiOrEq')
    cmap : str
        Colormap name (default: 'plasma')
    num_levels : int
        Number of contour levels
    x_range, y_range : tuple, optional
        Axis limits
    show_image_charge : bool
        Whether to show the image charge
        
    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    tensor_fields = {
        r'$\chi^{\mathrm{or}}_\parallel$': fields['chiOrParEq'],
        r'$\chi^{\mathrm{or}}_\perp$': fields['chiOrEq'],
    }
    
    return plot_fields(
        grid,
        tensor_fields,
        title="Orientational Susceptibility Tensor",
        cmap=cmap,
        num_levels=num_levels,
        x_range=x_range,
        y_range=y_range,
        colorbar_label=r'$\chi^{\mathrm{or}}$',
        show_image_charge=show_image_charge,
    )