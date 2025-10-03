# src/electrode_DSCFT/plotting.py

from typing import Dict, Optional, Tuple
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib import colors, rc
from matplotlib.cm import ScalarMappable
import numpy as np

def plot_volume_fractions(
    grid: Dict[str, np.ndarray],
    field_values,
    title: str = None,
    cmap: str = 'viridis',
    num_levels: int = 200,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    colorbar_label: Optional[str] = None,
    show_image_charge: bool = False
):
    """
    Plot a field on the bispherical grid. If `field_values` is a dict of
    {name: array}, plot each field side by side with a single shared colorbar.
    Returns the matplotlib Figure.
    """

    rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
    rc('text', usetex=True)
    
    if grid['ion2_charge'] != 0 and show_image_charge:
        electrode_height = abs(2*grid['ion2_center_z'])
    else:
        electrode_height = 2

    def _add_ions(ax):
        ion1 = plt.Circle((0, grid['ion1_center_z']), grid['ion1_radius']*1e10, facecolor='lightgray', edgecolor='black', linewidth=0.5)
        ax.add_artist(ion1)
    
        if grid['ion2_charge'] != 0 and show_image_charge:
            ion2 = plt.Circle((0, grid['ion2_center_z']), grid['ion2_radius']*1e10, facecolor='dimgray', edgecolor='white', linewidth=0.5, linestyle='dashed')
            ax.add_artist(ion2)

    X = grid['x'].ravel()
    Z = grid['z'].ravel()

    # ---------- MULTI-FIELD ----------
    if isinstance(field_values, dict):
        names = list(field_values.keys())
        n = len(names)

        norm = colors.Normalize(vmin=0, vmax=1)
        levels = np.linspace(0, 1, num_levels, endpoint=True)
        ticks = np.linspace(0, 1, 6)

        fig, axs = plt.subplots(
            1, n, 
            figsize=(2.4*n, 4),
            sharey=True, 
            constrained_layout=True
        )
        if n == 1:
            axs = [axs]

        triang = mtri.Triangulation(X, Z)

        for ax, name in zip(axs, names):
            V = np.asarray(field_values[name]).ravel()
            ax.tricontourf(triang, V, levels=levels, cmap=cmap, norm=norm, vmin=0, vmax=1)

            ax.set_title(str(name))
            ax.set_xlabel(r'$x$ (Å)')
            if ax is axs[0]:
                ax.set_ylabel(r'$z$ (Å)')

            if x_range: ax.set_xbound(*x_range)
            else: ax.set_xbound(0, 6)
            if y_range: ax.set_ybound(*y_range)
            else: ax.set_ybound(-electrode_height, 10)

            ax.set_aspect('equal'); ax.grid(False)

            ax.add_patch(plt.Rectangle((0, -electrode_height), 10, electrode_height, color='gray'))
            _add_ions(ax)

        # One shared colorbar based on shared norm + cmap
        sm = ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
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
        norm = colors.Normalize(vmin=0, vmax=1)
        levels = np.linspace(0, 1, num_levels, endpoint=True)
        ticks = np.linspace(0, 1, 6)

        triang = mtri.Triangulation(X, Z)
        cs = ax.tricontourf(triang, V, levels=levels, cmap=cmap, norm=norm, vmin=0, vmax=1)
        cbar = fig.colorbar(cs, ax=ax)
        cbar.set_ticks(ticks)
        if colorbar_label:
            cbar.set_label(colorbar_label)

        ax.set_xlabel(r'$x$ (Å)'); ax.set_ylabel(r'$z$ (Å)')
        if x_range: ax.set_xbound(*x_range)
        else: ax.set_xbound(0, 6)
        if y_range: ax.set_ybound(*y_range)
        else: ax.set_ybound(-electrode_height, 10)
        ax.set_aspect('equal'); ax.grid(False)
        ax.add_patch(plt.Rectangle((0, -electrode_height), 10, electrode_height, color='gray'))
        _add_ions(ax)

        if title:
            ax.set_title(title)
        return fig
    
def plot_field(
    grid: Dict[str, np.ndarray],
    field_values,
    title: str = None,
    cmap: str = 'viridis',
    num_levels: int = 200,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    colorbar_label: Optional[str] = None,
    show_image_charge: bool = False
):
    """
    Plot a field on the bispherical grid. If `field_values` is a dict of
    {name: array}, plot each field side by side with a single shared colorbar.
    Returns the matplotlib Figure.
    """

    rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
    rc('text', usetex=True)
    
    if grid['ion2_charge'] != 0 and show_image_charge:
        electrode_height = abs(2*grid['ion2_center_z'])
    else:
        electrode_height = 2

    def _add_ions(ax):
        ion1 = plt.Circle((0, grid['ion1_center_z']), grid['ion1_radius']*1e10, facecolor='lightgray', edgecolor='black', linewidth=0.5)
        ax.add_artist(ion1)
    
        if grid['ion2_charge'] != 0 and show_image_charge:
            ion2 = plt.Circle((0, grid['ion2_center_z']), grid['ion2_radius']*1e10, facecolor='dimgray', edgecolor='white', linewidth=0.5, linestyle='dashed')
            ax.add_artist(ion2)

    X = grid['x'].ravel()
    Z = grid['z'].ravel()
    
    # calculate vmin and vmax
    vmin = np.min(field_values)
    vmax = np.max(field_values)

    fig, ax = plt.subplots(figsize=(5, 4))
    V = np.asarray(field_values).ravel()
    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    levels = np.linspace(vmin, vmax, num_levels)
    ticks = np.linspace(vmin, vmax, 6)

    triang = mtri.Triangulation(X, Z)
    cs = ax.tricontourf(triang, V, levels=levels, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(cs, ax=ax)
    cbar.set_ticks(ticks)
    if colorbar_label:
        cbar.set_label(colorbar_label)

    ax.set_xlabel(r'$x$ (Å)'); ax.set_ylabel(r'$z$ (Å)')
    if x_range: ax.set_xbound(*x_range)
    else: ax.set_xbound(0, 6)
    if y_range: ax.set_ybound(*y_range)
    else: ax.set_ybound(-electrode_height, 10)
    ax.set_aspect('equal'); ax.grid(False)
    ax.add_patch(plt.Rectangle((0, -electrode_height), 10, electrode_height, color='gray'))
    _add_ions(ax)

    if title:
        ax.set_title(title)
    return fig