"""Plotting utilities for common electrode-DSCFT results."""

from collections.abc import Mapping
from types import MethodType
from typing import Dict, Optional, Tuple, Union

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib import colors, rc
from matplotlib.cm import ScalarMappable
from matplotlib.text import Text

from electrode_DSCFT.results import SolvationResult

ArrayLike = Union[np.ndarray, "np.typing.NDArray[np.floating]"]


def _calculate_electrode_height(
    grid: Dict[str, np.ndarray], show_image_charge: bool
) -> float:
    """Decide how tall to draw the electrode region below z=0."""
    if grid.get("ion2_charge", 0) != 0 and show_image_charge:
        return abs(2 * grid["ion2_center_z"])
    return 2.0


def _transform_coords(
    x: ArrayLike,
    z: ArrayLike,
    electrode_position: str,
) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    z = np.asarray(z, dtype=float)
    electrode_position = str(electrode_position).lower()
    if electrode_position == "bottom":
        return x, z
    if electrode_position == "top":
        return -x, -z
    if electrode_position == "left":
        return z, -x
    if electrode_position == "right":
        return -z, x
    raise ValueError(
        "electrode_position must be one of: 'bottom', 'top', 'left', 'right'"
    )


def _axis_labels(electrode_position: str) -> Tuple[str, str]:
    electrode_position = str(electrode_position).lower()
    if electrode_position in {"left", "right"}:
        return (r"$z$ [$\mathrm{\AA}$]", r"$x$ [$\mathrm{\AA}$]")
    return (r"$x$ [$\mathrm{\AA}$]", r"$z$ [$\mathrm{\AA}$]")


def _add_ions(
    ax,
    grid: Dict[str, np.ndarray],
    show_image_charge: bool,
    electrode_position: str = "bottom",
):
    ion1_x, ion1_z = _transform_coords(0.0, grid["ion1_center_z"], electrode_position)
    ion1 = plt.Circle(
        (float(ion1_x), float(ion1_z)),
        grid["ion1_radius"] * 1e10,
        facecolor="lightgray",
        edgecolor="black",
        linewidth=0.5,
    )
    ax.add_artist(ion1)

    if grid.get("ion2_charge", 0) != 0 and show_image_charge:
        ion2_x, ion2_z = _transform_coords(
            0.0, grid["ion2_center_z"], electrode_position
        )
        ion2 = plt.Circle(
            (float(ion2_x), float(ion2_z)),
            grid["ion2_radius"] * 1e10,
            facecolor="dimgray",
            edgecolor="white",
            linewidth=0.5,
            linestyle="dashed",
        )
        ax.add_artist(ion2)


def _resolve_physical_bounds(
    x_range: Optional[Tuple[float, float]],
    y_range: Optional[Tuple[float, float]],
    electrode_height: float,
    full: bool,
) -> Tuple[float, float, float, float]:
    if x_range:
        x_lower, x_upper = x_range
    else:
        x_lower, x_upper = (-6, 6) if full else (0, 6)

    if y_range:
        y_lower, y_upper = y_range
    else:
        y_lower, y_upper = (-electrode_height, 10)

    return x_lower, x_upper, y_lower, y_upper


def _transform_bounds(
    x_lower: float,
    x_upper: float,
    z_lower: float,
    z_upper: float,
    electrode_position: str,
) -> Tuple[float, float, float, float]:
    xs = np.array([x_lower, x_lower, x_upper, x_upper], dtype=float)
    zs = np.array([z_lower, z_upper, z_lower, z_upper], dtype=float)
    xt, zt = _transform_coords(xs, zs, electrode_position)
    return float(np.min(xt)), float(np.max(xt)), float(np.min(zt)), float(np.max(zt))


def _setup_axes_bounds(
    ax,
    x_range,
    y_range,
    electrode_height,
    full: bool = False,
    electrode_position: str = "bottom",
):
    x_lower, x_upper, z_lower, z_upper = _resolve_physical_bounds(
        x_range, y_range, electrode_height, full
    )
    plot_x_lower, plot_x_upper, plot_z_lower, plot_z_upper = _transform_bounds(
        x_lower, x_upper, z_lower, z_upper, electrode_position
    )
    ax.set_xbound(plot_x_lower, plot_x_upper)
    ax.set_ybound(plot_z_lower, plot_z_upper)

    ax.set_aspect("equal")
    ax.grid(False)
    # Electrode (gray) below z=0
    e_x_lower, e_x_upper, e_z_lower, e_z_upper = _transform_bounds(
        x_lower, x_upper, -electrode_height, 0.0, electrode_position
    )
    ax.add_patch(
        plt.Rectangle(
            (e_x_lower, e_z_lower),
            e_x_upper - e_x_lower,
            e_z_upper - e_z_lower,
            color="gray",
        )
    )


def _triangulation_from_grid(
    grid: Dict[str, np.ndarray],
    electrode_position: str = "bottom",
) -> mtri.Triangulation:
    X = grid["x"].ravel()
    Z = grid["z"].ravel()
    Xt, Zt = _transform_coords(X, Z, electrode_position)
    return mtri.Triangulation(Xt, Zt)


def _full_triangulation_from_grid(
    grid: Dict[str, np.ndarray],
    electrode_position: str = "bottom",
) -> Tuple[mtri.Triangulation, np.ndarray]:
    X = grid["x"].ravel()
    Z = grid["z"].ravel()
    mirror_mask = X > 0
    X_full = np.concatenate([X, -X[mirror_mask]])
    Z_full = np.concatenate([Z, Z[mirror_mask]])
    Xt, Zt = _transform_coords(X_full, Z_full, electrode_position)
    return mtri.Triangulation(Xt, Zt), mirror_mask


def _mirror_values(
    values: ArrayLike, mirror_mask: np.ndarray, *, flip_sign: bool = False
) -> np.ndarray:
    V = np.asarray(values).ravel()
    mirrored = -V[mirror_mask] if flip_sign else V[mirror_mask]
    return np.concatenate([V, mirrored])


def _should_flip_sign_for_key(name: Optional[str]) -> bool:
    if name is None:
        return False
    label = str(name).lower()
    if "fielddirx" in label or "dirx" in label:
        return True
    if "_x" in label or r"\_x" in label:
        return True
    if label.endswith("x") and label[:1] in {"d", "e", "j", "v", "u", "n", "m"}:
        return True
    return False


def _symmetric_fixed_range(
    values: ArrayLike, *, minimum_half_span: float = 1.0
) -> Tuple[float, float]:
    """Return a symmetric (vmin, vmax) range centered on zero."""
    vmax = float(np.max(np.abs(np.asarray(values, dtype=float))))
    if not np.isfinite(vmax) or vmax < 1e-10:
        vmax = float(minimum_half_span)
    return -vmax, vmax


def _prepare_field_direction_quiver(
    grid: Dict[str, np.ndarray],
    fields: Dict[str, np.ndarray],
    *,
    quiver_spacing: int,
    full: bool = False,
    electrode_position: str = "bottom",
    magnitude_threshold: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return transformed quiver coordinates/components in plot coordinates."""
    x = np.asarray(grid["x"], dtype=float)[::quiver_spacing, ::quiver_spacing]
    z = np.asarray(grid["z"], dtype=float)[::quiver_spacing, ::quiver_spacing]
    fx = np.asarray(fields["field_dir_x"], dtype=float)[
        ::quiver_spacing, ::quiver_spacing
    ]
    fz = np.asarray(fields["field_dir_z"], dtype=float)[
        ::quiver_spacing, ::quiver_spacing
    ]

    if full:
        mirror_mask = x > 0
        x = np.concatenate([x.ravel(), -x[mirror_mask]])
        z = np.concatenate([z.ravel(), z[mirror_mask]])
        fx = np.concatenate([fx.ravel(), -fx[mirror_mask]])
        fz = np.concatenate([fz.ravel(), fz[mirror_mask]])
    else:
        x = x.ravel()
        z = z.ravel()
        fx = fx.ravel()
        fz = fz.ravel()

    x_plot, z_plot = _transform_coords(x, z, electrode_position)
    fx_plot, fz_plot = _transform_coords(fx, fz, electrode_position)

    mask = np.hypot(fx_plot, fz_plot) > magnitude_threshold
    return x_plot[mask], z_plot[mask], fx_plot[mask], fz_plot[mask]


def _norm_levels_ticks_from_data(
    values: ArrayLike,
    num_levels: int,
    fixed_range: Optional[Tuple[float, float]] = None,
) -> Tuple[colors.Normalize, np.ndarray, np.ndarray, float, float, bool]:
    """Compute a Normalize, levels, ticks for contouring and detect constant fields.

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


def _normalize_field_panels(
    field_values: Union[ArrayLike, Mapping[str, ArrayLike]]
) -> Tuple[list[Tuple[Optional[str], ArrayLike]], bool]:
    if isinstance(field_values, Mapping):
        return list(field_values.items()), True
    return [(None, field_values)], False


def _prepare_panel_values(
    panels: list[Tuple[Optional[str], ArrayLike]],
    *,
    full: bool,
    mirror_mask: Optional[np.ndarray],
    single_flip_sign: bool = False,
) -> list[Tuple[Optional[str], np.ndarray]]:
    prepared = []
    for name, values in panels:
        flip_sign = single_flip_sign if name is None else _should_flip_sign_for_key(name)
        prepared.append(
            (
                name,
                _mirror_values(values, mirror_mask, flip_sign=flip_sign)
                if full
                else np.asarray(values).ravel(),
            )
        )
    return prepared


def _shared_color_scale(
    panels: list[Tuple[Optional[str], np.ndarray]],
    num_levels: int,
    fixed_range: Optional[Tuple[float, float]],
) -> Tuple[colors.Normalize, np.ndarray, np.ndarray]:
    norm, levels, ticks, *_ = _norm_levels_ticks_from_data(
        np.concatenate([values for _, values in panels]),
        num_levels,
        fixed_range=fixed_range,
    )
    return norm, levels, ticks


def _draw_scalar_panel(
    ax,
    triang: mtri.Triangulation,
    values: np.ndarray,
    *,
    cmap: str,
    norm: colors.Normalize,
    levels: np.ndarray,
):
    if np.isclose(np.max(values), np.min(values)):
        return ax.tripcolor(triang, values, cmap=cmap, norm=norm, shading="flat")
    # tricontourf fills levels[i] <= z < levels[i + 1], so it leaves blank any
    # region that sits exactly on the top level, such as a volume fraction that
    # rounds to 1 next to the ion. Keep the values inside the half-open range.
    values = np.clip(values, levels[0], np.nextafter(levels[-1], -np.inf))
    return ax.tricontourf(triang, values, levels=levels, cmap=cmap, norm=norm)


def _apply_symmetric_colorbar_ticks(
    fig: plt.Figure, value_range: Tuple[float, float], num_ticks: int = 7
):
    if len(fig.axes) > 1:
        fig.axes[-1].set_yticks(np.linspace(*value_range, num_ticks))


def _align_colorbar_height(fig: plt.Figure, ax, cax):
    """Match the colorbar height to the active axes height after equal-aspect layout."""
    fig.canvas.draw()
    ax_pos = ax.get_position()
    cax_pos = cax.get_position()
    cax.set_position([cax_pos.x0, ax_pos.y0, cax_pos.width, ax_pos.height])


def _set_text_size(fig: plt.Figure, size: float) -> plt.Figure:
    for text in fig.findobj(match=Text):
        text.set_fontsize(size)
    for ax in fig.axes:
        ax.tick_params(labelsize=size)
        ax.xaxis.get_offset_text().set_fontsize(size)
        ax.yaxis.get_offset_text().set_fontsize(size)
    fig.canvas.draw_idle()
    return fig


def _attach_text_size_method(fig: plt.Figure) -> plt.Figure:
    fig.set_text_size = MethodType(_set_text_size, fig)
    return fig


def _add_field_direction_quiver(
    ax,
    grid: Dict[str, np.ndarray],
    field_direction: Optional[Mapping[str, ArrayLike]],
    *,
    show_field_direction: bool,
    quiver_spacing: int,
    quiver_scale: float,
    full: bool,
    electrode_position: str,
):
    if not show_field_direction:
        return
    if field_direction is None:
        raise ValueError(
            "field_direction must be provided when show_field_direction=True; "
            "pass a mapping containing 'field_dir_x' and 'field_dir_z' "
            "(for example, equilibrium_result.fields)."
        )
    if "field_dir_x" not in field_direction or "field_dir_z" not in field_direction:
        raise ValueError(
            "field_direction must contain 'field_dir_x' and 'field_dir_z' when "
            "show_field_direction=True."
        )

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x_sub, z_sub, fx, fz = _prepare_field_direction_quiver(
        grid,
        field_direction,
        quiver_spacing=quiver_spacing,
        full=full,
        electrode_position=electrode_position,
    )
    ax.quiver(
        x_sub,
        z_sub,
        fx,
        fz,
        color="black",
        alpha=0.5,
        scale=quiver_scale,
        width=0.003,
    )
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)


def plot_fields(
    result: SolvationResult,
    field_values: Optional[Union[ArrayLike, Mapping[str, ArrayLike]]] = None,
    *,
    title: Optional[str] = None,
    cmap: str = "viridis",
    num_levels: int = 200,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    colorbar_label: Optional[str] = None,
    show_image_charge: bool = False,
    show_field_direction: bool = False,
    quiver_spacing: int = 5,
    quiver_scale: float = 25,
    full: bool = False,
    electrode_position: str = "bottom",
    fixed_range: Optional[Tuple[float, float]] = None,
    panel_wspace: float = 0.20,
    cbar_width_ratio: float = 0.08,
) -> plt.Figure:
    """Plot one field or a named mapping of fields on the bispherical grid.

    The first argument is a result object; its grid is used internally.
    Mappings are shown side by side with a shared colorbar. Use `fixed_range`
    to pin the color scale, `full=True` to mirror the right-half grid,
    `electrode_position` to rotate the rendered view, and
    `show_field_direction=True` to overlay quivers from `result.fields`.
    The returned figure has a `set_text_size(size)` convenience method.
    """
    grid = result.grid
    field_values = result.fields if field_values is None else field_values
    field_direction = result.fields

    rc("font", **{"family": "serif", "serif": ["Computer Modern"]})
    rc("text", usetex=True)
    electrode_position = str(electrode_position).lower()
    electrode_height = _calculate_electrode_height(grid, show_image_charge)
    panels, is_multi = _normalize_field_panels(field_values)
    single_flip_sign = _should_flip_sign_for_key(title) or _should_flip_sign_for_key(
        colorbar_label
    )

    if full:
        triang, mirror_mask = _full_triangulation_from_grid(grid, electrode_position)
    else:
        triang = _triangulation_from_grid(grid, electrode_position)
        mirror_mask = None

    xlabel, ylabel = _axis_labels(electrode_position)
    panels = _prepare_panel_values(
        panels,
        full=full,
        mirror_mask=mirror_mask,
        single_flip_sign=single_flip_sign,
    )
    norm, levels, ticks = _shared_color_scale(panels, num_levels, fixed_range)

    if is_multi:
        n = len(panels)
        x_lower, x_upper, z_lower, z_upper = _resolve_physical_bounds(
            x_range, y_range, electrode_height, full
        )
        plot_x_lower, plot_x_upper, plot_z_lower, plot_z_upper = _transform_bounds(
            x_lower, x_upper, z_lower, z_upper, electrode_position
        )
        x_span = abs(plot_x_upper - plot_x_lower)
        y_span = abs(plot_z_upper - plot_z_lower)
        data_ratio = x_span / y_span if y_span > 0 else 1.0
        fig_height = 4.0
        fig_width_base = max(2.4 * n, 3.0)
        ncols = n + 1
        gaps = ncols - 1
        ratio_sum_base = n + float(cbar_width_ratio)
        base_axes_width = fig_width_base / (1 + float(panel_wspace) * gaps / ncols)
        gap_target = float(panel_wspace) * base_axes_width / ncols
        cbar_target = base_axes_width * float(cbar_width_ratio) / ratio_sum_base

        needs_adjust = full or electrode_position != "bottom"
        if needs_adjust:
            panel_width = fig_height * data_ratio
            axes_width = panel_width * n + cbar_target
            fig_width = axes_width + gap_target * gaps
            cbar_ratio_use = (
                cbar_target / panel_width
                if panel_width > 0
                else float(cbar_width_ratio)
            )
            panel_wspace_use = (
                gap_target * ncols / axes_width
                if axes_width > 0
                else float(panel_wspace)
            )
        else:
            fig_width = fig_width_base
            cbar_ratio_use = float(cbar_width_ratio)
            panel_wspace_use = float(panel_wspace)

        fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=False)
        gs = gridspec.GridSpec(
            1,
            n + 1,
            figure=fig,
            width_ratios=[1.0] * n + [float(cbar_ratio_use)],
            wspace=panel_wspace_use,
        )
        axs = [fig.add_subplot(gs[0, 0])]
        for i in range(1, n):
            axs.append(fig.add_subplot(gs[0, i], sharey=axs[0]))
        cax = fig.add_subplot(gs[0, n])
        for idx, (ax, (name, values)) in enumerate(zip(axs, panels)):
            _draw_scalar_panel(ax, triang, values, cmap=cmap, norm=norm, levels=levels)
            if name is not None:
                ax.set_title(str(name))
            ax.set_xlabel(xlabel)
            if idx == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(labelleft=False)
            _setup_axes_bounds(
                ax,
                x_range,
                y_range,
                electrode_height,
                full=full,
                electrode_position=electrode_position,
            )
            _add_ions(
                ax, grid, show_image_charge, electrode_position=electrode_position
            )
            _add_field_direction_quiver(
                ax,
                grid,
                field_direction,
                show_field_direction=show_field_direction,
                quiver_spacing=quiver_spacing,
                quiver_scale=quiver_scale,
                full=full,
                electrode_position=electrode_position,
            )

        sm = ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_ticks(ticks)
        if colorbar_label:
            cbar.set_label(colorbar_label)
        cax.yaxis.set_ticks_position("right")
        cax.yaxis.set_label_position("right")
        if title:
            fig.suptitle(title)
            fig.subplots_adjust(top=0.88)
        _align_colorbar_height(fig, axs[0], cax)
        return _attach_text_size_method(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    _, values = panels[0]
    m = _draw_scalar_panel(ax, triang, values, cmap=cmap, norm=norm, levels=levels)
    cbar = fig.colorbar(m, ax=ax)
    cbar.set_ticks(ticks)
    if colorbar_label:
        cbar.set_label(colorbar_label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _setup_axes_bounds(
        ax,
        x_range,
        y_range,
        electrode_height,
        full=full,
        electrode_position=electrode_position,
    )
    _add_ions(ax, grid, show_image_charge, electrode_position=electrode_position)
    _add_field_direction_quiver(
        ax,
        grid,
        field_direction,
        show_field_direction=show_field_direction,
        quiver_spacing=quiver_spacing,
        quiver_scale=quiver_scale,
        full=full,
        electrode_position=electrode_position,
    )
    if title:
        ax.set_title(title)
    fig.tight_layout()
    _align_colorbar_height(fig, ax, cbar.ax)
    return _attach_text_size_method(fig)


def plot_volume_fractions(
    result: SolvationResult,
    volume_fraction_values: Optional[Union[ArrayLike, Mapping[str, ArrayLike]]] = None,
    title: Optional[str] = None,
    cmap: str = "viridis",
    num_levels: int = 200,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    colorbar_label: Optional[str] = None,
    show_image_charge: bool = False,
    show_field_direction: bool = False,
    quiver_spacing: int = 5,
    quiver_scale: float = 25,
    full: bool = False,
    electrode_position: str = "bottom",
) -> plt.Figure:
    """Plot one or more volume-fraction fields from a result object."""
    volume_fraction_values = (
        result.volume_fractions
        if volume_fraction_values is None
        else volume_fraction_values
    )

    return plot_fields(
        result,
        volume_fraction_values,
        title=title,
        cmap=cmap,
        num_levels=num_levels,
        x_range=x_range,
        y_range=y_range,
        colorbar_label=colorbar_label,
        show_image_charge=show_image_charge,
        show_field_direction=show_field_direction,
        quiver_spacing=quiver_spacing,
        quiver_scale=quiver_scale,
        full=full,
        electrode_position=electrode_position,
        fixed_range=(0.0, 1.0),
    )


def plot_dielectric_tensor(
    result: SolvationResult,
    *,
    cmap: str = "viridis",
    num_levels: int = 200,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    show_image_charge: bool = False,
    show_field_direction: bool = False,
    quiver_spacing: int = 5,
    quiver_scale: float = 25,
    colorbar_label: Optional[str] = None,
    full: bool = False,
    electrode_position: str = "bottom",
) -> plt.Figure:
    """Plot dielectric components parallel and normal to the electrode."""
    return plot_fields(
        result,
        {
            r"$\varepsilon_{\parallel}$": result.fields["eps_par_eq"],
            r"$\varepsilon_{\perp}$": result.fields["eps_perp_eq"],
        },
        show_field_direction=show_field_direction,
        quiver_spacing=quiver_spacing,
        quiver_scale=quiver_scale,
        cmap=cmap,
        num_levels=num_levels,
        x_range=x_range,
        y_range=y_range,
        colorbar_label=colorbar_label,
        show_image_charge=show_image_charge,
        full=full,
        electrode_position=electrode_position,
    )


def plot_dielectric_anisotropy(
    result: SolvationResult,
    *,
    cmap: str = "RdBu_r",
    num_levels: int = 200,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    show_image_charge: bool = False,
    show_field_direction: bool = True,
    quiver_spacing: int = 5,
    quiver_scale: float = 25,
    title: Optional[str] = (
        r"$\Delta \varepsilon = \varepsilon_{\parallel} - \varepsilon_{\perp}$"
    ),
    colorbar_label: Optional[str] = None,
    full: bool = False,
    electrode_position: str = "bottom",
) -> plt.Figure:
    """Plot $\\Delta\\varepsilon = \\varepsilon_\\parallel - \\varepsilon_\\perp$ with optional field-direction arrows."""
    anisotropy = result.fields["eps_par_eq"] - result.fields["eps_perp_eq"]
    anisotropy_range = _symmetric_fixed_range(anisotropy)

    fig = plot_fields(
        result,
        anisotropy,
        title=title,
        cmap=cmap,
        num_levels=num_levels,
        x_range=x_range,
        y_range=y_range,
        colorbar_label=colorbar_label,
        show_image_charge=show_image_charge,
        show_field_direction=show_field_direction,
        quiver_spacing=quiver_spacing,
        quiver_scale=quiver_scale,
        full=full,
        electrode_position=electrode_position,
        fixed_range=anisotropy_range,
    )
    _apply_symmetric_colorbar_ticks(fig, anisotropy_range)
    return fig


def plot_dielectric_electrode_frame(
    result: SolvationResult,
    *,
    cmap: str = "viridis",
    num_levels: int = 200,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    show_image_charge: bool = False,
    show_field_direction: bool = False,
    quiver_spacing: int = 5,
    quiver_scale: float = 25,
    colorbar_label: Optional[str] = None,
    full: bool = False,
    electrode_position: str = "bottom",
) -> plt.Figure:
    """Plot the stored electrode-frame tensor components without rotating twice."""
    return plot_fields(
        result,
        {
            r"$\varepsilon_{\perp}$ (normal)": result.fields["eps_perp_eq"],
            r"$\varepsilon_{\parallel}$ (parallel)": result.fields["eps_par_eq"],
        },
        show_field_direction=show_field_direction,
        quiver_spacing=quiver_spacing,
        quiver_scale=quiver_scale,
        title="Dielectric Tensor in Electrode Frame",
        cmap=cmap,
        num_levels=num_levels,
        x_range=x_range,
        y_range=y_range,
        colorbar_label=colorbar_label or r"$\varepsilon$",
        show_image_charge=show_image_charge,
        full=full,
        electrode_position=electrode_position,
    )
