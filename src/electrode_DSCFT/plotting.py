# src/electrode_DSCFT/plotting.py

from typing import Dict, Optional, Tuple, Union
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib import colors, rc
from matplotlib.cm import ScalarMappable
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
) -> plt.Figure:
    """
    General-purpose plotter for fields on the bispherical grid.
    - If `field_values` is a dict of {name: array}, plots each field side by side with a shared colorbar.
    - If `field_values` is a single array, plots a single panel.
    - `fixed_range=(vmin, vmax)` forces a specific color range (e.g., (0,1) for volume fractions).
    """
    rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
    rc('text', usetex=True)

    electrode_height = _calculate_electrode_height(grid, show_image_charge)
    triang = _triangulation_from_grid(grid)

    # ---------- MULTI-FIELD ----------
    if isinstance(field_values, dict):
        names = list(field_values.keys())
        n = len(names)
        fig, axs = plt.subplots(
            1, n,
            figsize=(max(2.4 * n, 3.0), 4),
            sharey=True,
            constrained_layout=True
        )
        if n == 1:
            axs = [axs]

        # For a shared colorbar, we must share the same norm.
        # Use all data to compute a global range if fixed_range not provided.
        if fixed_range is not None:
            vmin, vmax = fixed_range
            norm = colors.Normalize(vmin=vmin, vmax=vmax)
            levels = np.linspace(vmin, vmax, num_levels)
            ticks = np.linspace(vmin, vmax, 6)
        else:
            all_vals = np.concatenate([np.asarray(field_values[k]).ravel() for k in names])
            norm, levels, ticks, vmin, vmax, is_const_global = _norm_levels_ticks_from_data(
                all_vals, num_levels, fixed_range=None
            )

        # Draw each panel.
        # Handle constant fields robustly.
        mappables = []
        for ax, name in zip(axs, names):
            V = np.asarray(field_values[name]).ravel()
            # Detect const per-field
            is_const = np.isclose(np.max(V), np.min(V))
            if is_const:
                # `tripcolor` handles constants without the "no levels" warning.
                m = ax.tripcolor(triang, V, cmap=cmap, norm=norm, shading='flat')
            else:
                m = ax.tricontourf(triang, V, levels=levels, cmap=cmap, norm=norm)

            ax.set_title(str(name))
            ax.set_xlabel(r'$x$ (Å)')
            if ax is axs[0]:
                ax.set_ylabel(r'$z$ (Å)')

            _setup_axes_bounds(ax, x_range, y_range, electrode_height)
            _add_ions(ax, grid, show_image_charge)
            mappables.append(m)

        # One shared colorbar
        sm = ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])  # dummy for colorbar
        cbar = fig.colorbar(sm, ax=axs, location='right', pad=0.02)
        cbar.set_ticks(ticks)
        if colorbar_label:
            cbar.set_label(colorbar_label)

        if title:
            fig.suptitle(title, y=1.02)
        return fig

    # ---------- SINGLE-FIELD ----------
    else:
        fig, ax = plt.subplots(figsize=(5, 4))
        V = np.asarray(field_values).ravel()
        norm, levels, ticks, vmin, vmax, is_constant = _norm_levels_ticks_from_data(
            V, num_levels, fixed_range=fixed_range
        )

        # If data is constant (even if fixed_range is not), use tripcolor
        if is_constant:
            # Avoid "No contour levels were found" by using tripcolor.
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