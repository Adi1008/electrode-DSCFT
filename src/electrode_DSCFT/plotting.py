"""Maps of local fields on the bispherical grid."""

from collections.abc import Mapping
from types import MethodType

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib import colors
from matplotlib.cm import ScalarMappable
from matplotlib.text import Text

from electrode_DSCFT.results import SolvationResult


def _transform_coords(x, z, electrode_position):
    """Rotate (x, z) so the electrode sits at the bottom, top, left, or right."""
    x, z = np.asarray(x, dtype=float), np.asarray(z, dtype=float)
    rotations = {"bottom": (x, z), "top": (-x, -z), "left": (z, -x), "right": (-z, x)}
    if electrode_position not in rotations:
        raise ValueError("electrode_position must be one of: 'bottom', 'top', 'left', 'right'")
    return rotations[electrode_position]


def _transform_bounds(x_lower, x_upper, z_lower, z_upper, electrode_position):
    xs = np.array([x_lower, x_lower, x_upper, x_upper], dtype=float)
    zs = np.array([z_lower, z_upper, z_lower, z_upper], dtype=float)
    xt, zt = _transform_coords(xs, zs, electrode_position)
    return float(np.min(xt)), float(np.max(xt)), float(np.min(zt)), float(np.max(zt))


def _physical_bounds(x_range, y_range, electrode_height, full):
    x_lower, x_upper = x_range or ((-6, 6) if full else (0, 6))
    y_lower, y_upper = y_range or (-electrode_height, 10)
    return x_lower, x_upper, y_lower, y_upper


def _should_flip_sign_for_key(name):
    """Return True for x components, which change sign when mirrored."""
    if name is None:
        return False
    label = str(name).lower()
    return (
        "dirx" in label
        or "_x" in label
        or (label.endswith("x") and label[:1] in {"d", "e", "j", "v", "u", "n", "m"})
    )


def _symmetric_fixed_range(values, minimum_half_span=1.0):
    vmax = float(np.max(np.abs(np.asarray(values, dtype=float))))
    if not np.isfinite(vmax) or vmax < 1e-10:
        vmax = float(minimum_half_span)
    return -vmax, vmax


def _color_scale(values, num_levels, fixed_range=None):
    """Return (norm, levels, ticks), padding a constant field so contourf has an interval."""
    v = np.asarray(values).ravel()
    vmin, vmax = float(np.min(v)), float(np.max(v))
    if fixed_range is not None:
        vmin, vmax = fixed_range
    elif np.isclose(vmax, vmin):
        vmax = vmin + max(1e-12, abs(vmin) * 1e-12 + 1e-12)
    return colors.Normalize(vmin=vmin, vmax=vmax), np.linspace(vmin, vmax, num_levels), np.linspace(vmin, vmax, 6)


def _draw_scalar_panel(ax, triang, values, *, cmap, norm, levels):
    if np.isclose(np.max(values), np.min(values)):
        return ax.tripcolor(triang, values, cmap=cmap, norm=norm, shading="flat")
    # tricontourf leaves values exactly on the top level blank, so keep them just inside.
    values = np.clip(values, levels[0], np.nextafter(levels[-1], -np.inf))
    return ax.tricontourf(triang, values, levels=levels, cmap=cmap, norm=norm)


def _decorate(ax, grid, fields, *, x_range, y_range, electrode_height, full, electrode_position,
              show_image_charge, show_field_direction, quiver_spacing, quiver_scale):
    """Set the bounds and draw the electrode, the ions, and optionally the field direction."""
    x_lower, x_upper, z_lower, z_upper = _physical_bounds(x_range, y_range, electrode_height, full)
    px_lower, px_upper, pz_lower, pz_upper = _transform_bounds(x_lower, x_upper, z_lower, z_upper, electrode_position)
    ax.set_xbound(px_lower, px_upper)
    ax.set_ybound(pz_lower, pz_upper)
    ax.set_aspect("equal")
    ax.grid(False)
    ex_lower, ex_upper, ez_lower, ez_upper = _transform_bounds(
        x_lower, x_upper, -electrode_height, 0.0, electrode_position
    )
    ax.add_patch(plt.Rectangle((ex_lower, ez_lower), ex_upper - ex_lower, ez_upper - ez_lower, color="gray"))

    show_image = grid.get("ion2_charge", 0) != 0 and show_image_charge
    for center, radius, face, edge, style, shown in (
        ("ion1_center_z", "ion1_radius", "lightgray", "black", "solid", True),
        ("ion2_center_z", "ion2_radius", "dimgray", "white", "dashed", show_image),
    ):
        if shown:
            cx, cz = _transform_coords(0.0, grid[center], electrode_position)
            ax.add_artist(plt.Circle((float(cx), float(cz)), grid[radius] * 1e10, facecolor=face,
                                     edgecolor=edge, linewidth=0.5, linestyle=style))

    if show_field_direction:
        if "field_dir_x" not in fields or "field_dir_z" not in fields:
            raise ValueError("show_field_direction=True needs 'field_dir_x' and 'field_dir_z' in result.fields.")
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        step = slice(None, None, quiver_spacing)
        x, z, fx, fz = (np.asarray(a, dtype=float)[step, step]
                        for a in (grid["x"], grid["z"], fields["field_dir_x"], fields["field_dir_z"]))
        if full:
            mirror = x > 0
            x, z, fx, fz = (np.concatenate([a.ravel(), s * a[mirror]]) for a, s in ((x, -1), (z, 1), (fx, -1), (fz, 1)))
        else:
            x, z, fx, fz = (a.ravel() for a in (x, z, fx, fz))
        x, z = _transform_coords(x, z, electrode_position)
        fx, fz = _transform_coords(fx, fz, electrode_position)
        keep = np.hypot(fx, fz) > 0.1
        ax.quiver(x[keep], z[keep], fx[keep], fz[keep], color="black", alpha=0.5, scale=quiver_scale, width=0.003)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)


def _align_colorbar_height(fig, ax, cax):
    fig.canvas.draw()
    ax_pos, cax_pos = ax.get_position(), cax.get_position()
    cax.set_position([cax_pos.x0, ax_pos.y0, cax_pos.width, ax_pos.height])


def _set_text_size(fig, size):
    for text in fig.findobj(match=Text):
        text.set_fontsize(size)
    for ax in fig.axes:
        ax.tick_params(labelsize=size)
        ax.xaxis.get_offset_text().set_fontsize(size)
        ax.yaxis.get_offset_text().set_fontsize(size)
    fig.canvas.draw_idle()
    return fig


def plot_fields(
    result: SolvationResult,
    field_values=None,
    *,
    title=None,
    cmap="viridis",
    num_levels=200,
    x_range=None,
    y_range=None,
    colorbar_label=None,
    show_image_charge=False,
    show_field_direction=False,
    quiver_spacing=5,
    quiver_scale=25,
    full=False,
    electrode_position="bottom",
    fixed_range=None,
    panel_wspace=0.20,
    cbar_width_ratio=0.08,
) -> plt.Figure:
    """Plot one field, or a mapping of named fields side by side with a shared colorbar.

    fixed_range pins the color scale, full=True mirrors the half grid, electrode_position
    rotates the view, and show_field_direction overlays the direction of D. The figure has
    a set_text_size(size) method.
    """
    grid, fields = result.grid, result.fields
    field_values = fields if field_values is None else field_values
    electrode_position = str(electrode_position).lower()
    electrode_height = abs(2 * grid["ion2_center_z"]) if grid.get("ion2_charge", 0) != 0 and show_image_charge else 2.0

    X, Z = grid["x"].ravel(), grid["z"].ravel()
    mirror = X > 0 if full else None
    if full:
        X, Z = np.concatenate([X, -X[mirror]]), np.concatenate([Z, Z[mirror]])
    triang = mtri.Triangulation(*_transform_coords(X, Z, electrode_position))

    is_multi = isinstance(field_values, Mapping)
    single_flip = _should_flip_sign_for_key(title) or _should_flip_sign_for_key(colorbar_label)
    panels = []
    for name, values in (field_values.items() if is_multi else [(None, field_values)]):
        values = np.asarray(values).ravel()
        if full:
            flip = single_flip if name is None else _should_flip_sign_for_key(name)
            values = np.concatenate([values, -values[mirror] if flip else values[mirror]])
        panels.append((name, values))
    norm, levels, ticks = _color_scale(np.concatenate([v for _, v in panels]), num_levels, fixed_range)

    in_x = r"$x$ [$\mathrm{\AA}$]"
    in_z = r"$z$ [$\mathrm{\AA}$]"
    xlabel, ylabel = (in_z, in_x) if electrode_position in {"left", "right"} else (in_x, in_z)
    decorate = dict(
        x_range=x_range, y_range=y_range, electrode_height=electrode_height, full=full,
        electrode_position=electrode_position, show_image_charge=show_image_charge,
        show_field_direction=show_field_direction, quiver_spacing=quiver_spacing, quiver_scale=quiver_scale,
    )

    if not is_multi:
        fig, ax = plt.subplots(figsize=(5, 4))
        cbar = fig.colorbar(_draw_scalar_panel(ax, triang, panels[0][1], cmap=cmap, norm=norm, levels=levels), ax=ax)
        cbar.set_ticks(ticks)
        if colorbar_label:
            cbar.set_label(colorbar_label)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        _decorate(ax, grid, fields, **decorate)
        if title:
            ax.set_title(title)
        fig.tight_layout()
        _align_colorbar_height(fig, ax, cbar.ax)
    else:
        n = len(panels)
        px_lower, px_upper, pz_lower, pz_upper = _transform_bounds(
            *_physical_bounds(x_range, y_range, electrode_height, full), electrode_position
        )
        y_span = abs(pz_upper - pz_lower)
        data_ratio = abs(px_upper - px_lower) / y_span if y_span > 0 else 1.0
        fig_height, fig_width = 4.0, max(2.4 * n, 3.0)
        ncols, gaps = n + 1, n
        base_axes_width = fig_width / (1 + panel_wspace * gaps / ncols)
        gap_target = panel_wspace * base_axes_width / ncols
        cbar_target = base_axes_width * cbar_width_ratio / (n + cbar_width_ratio)
        if full or electrode_position != "bottom":
            panel_width = fig_height * data_ratio
            axes_width = panel_width * n + cbar_target
            fig_width = axes_width + gap_target * gaps
            cbar_width_ratio = cbar_target / panel_width if panel_width > 0 else cbar_width_ratio
            panel_wspace = gap_target * ncols / axes_width if axes_width > 0 else panel_wspace

        fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=False)
        gs = gridspec.GridSpec(1, ncols, figure=fig, width_ratios=[1.0] * n + [cbar_width_ratio], wspace=panel_wspace)
        axs = [fig.add_subplot(gs[0, 0])]
        axs += [fig.add_subplot(gs[0, i], sharey=axs[0]) for i in range(1, n)]
        cax = fig.add_subplot(gs[0, n])
        for i, (ax, (name, values)) in enumerate(zip(axs, panels)):
            _draw_scalar_panel(ax, triang, values, cmap=cmap, norm=norm, levels=levels)
            if name is not None:
                ax.set_title(str(name))
            ax.set_xlabel(xlabel)
            if i == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            _decorate(ax, grid, fields, **decorate)
        mappable = ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array([])
        cbar = fig.colorbar(mappable, cax=cax)
        cbar.set_ticks(ticks)
        if colorbar_label:
            cbar.set_label(colorbar_label)
        cax.yaxis.set_ticks_position("right")
        cax.yaxis.set_label_position("right")
        if title:
            fig.suptitle(title)
            fig.subplots_adjust(top=0.88)
        _align_colorbar_height(fig, axs[0], cax)
    fig.set_text_size = MethodType(_set_text_size, fig)
    return fig


def plot_volume_fractions(result: SolvationResult, volume_fraction_values=None, **kwargs) -> plt.Figure:
    """Plot one or more local volume fractions (all solvents by default) on a 0-1 scale."""
    if volume_fraction_values is None:
        volume_fraction_values = result.volume_fractions
    return plot_fields(result, volume_fraction_values, fixed_range=(0.0, 1.0), **kwargs)


def plot_dielectric_anisotropy(result: SolvationResult, **kwargs) -> plt.Figure:
    """Plot eps_par - eps_perp on a symmetric scale, with field-direction arrows by default."""
    anisotropy = result.fields["eps_par_eq"] - result.fields["eps_perp_eq"]
    anisotropy_range = _symmetric_fixed_range(anisotropy)
    kwargs.setdefault("cmap", "RdBu_r")
    kwargs.setdefault("show_field_direction", True)
    kwargs.setdefault("title", r"$\Delta \varepsilon = \varepsilon_{\parallel} - \varepsilon_{\perp}$")
    fig = plot_fields(result, anisotropy, fixed_range=anisotropy_range, **kwargs)
    if len(fig.axes) > 1:
        fig.axes[-1].set_yticks(np.linspace(*anisotropy_range, 7))
    return fig
